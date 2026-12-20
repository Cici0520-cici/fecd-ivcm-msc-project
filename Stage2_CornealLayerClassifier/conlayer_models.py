"""Shared Stage 2 models for MAE pretraining and corneal layer classification.

Callers supply floating-point RGB tensors shaped [B, 3, image_size, image_size].
Image decoding and consistent input normalization belong to the data pipeline.
Importing this module does not start training or download weights. Supervised
ImageNet weights are requested only by initialization="imagenet". Official MAE
weights are supplied separately through load_imagenet_mae_encoder().

The MAE uses masked pixel MSE with within-patch target normalization. Its
encoder and decoder use fixed 2D sin/cos
positions during pretraining. The classifier uses CLS pooling and learns its
position embeddings during supervised fine-tuning. These are explicit design
choices for the ConLayer adaptation, not a complete reproduction of that repo.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch
from torch import nn
from torchvision import models


PATCH_SIZE = 16
ENCODER_DIM = 768
ENCODER_DEPTH = 12
ENCODER_HEADS = 12


def _validate_image_size(image_size: int) -> None:
    if not isinstance(image_size, int) or image_size <= 0 or image_size % PATCH_SIZE:
        raise ValueError("image_size must be a positive integer divisible by 16.")


def _validate_images(images: torch.Tensor, image_size: int) -> None:
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, image_size, image_size):
        raise ValueError(
            f"Expected [B, 3, {image_size}, {image_size}], got {tuple(images.shape)}."
        )
    if images.shape[0] == 0 or not images.is_floating_point():
        raise ValueError("Images must be a nonempty batch of floating-point tensors.")


def _sincos_positions(grid_size: int, embedding_dim: int) -> torch.Tensor:
    """Return [1, 1 + grid_size**2, D], with a zero position for CLS."""
    if embedding_dim <= 0 or embedding_dim % 4:
        raise ValueError("Sin/cos embedding dimension must be positive and divisible by 4.")
    coordinates = torch.arange(grid_size, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    frequencies = torch.arange(embedding_dim // 4, dtype=torch.float32)
    frequencies = 10000.0 ** (-frequencies / (embedding_dim // 4))
    x_angles = grid_x.reshape(-1, 1) * frequencies
    y_angles = grid_y.reshape(-1, 1) * frequencies
    patches = torch.cat(
        [x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()], dim=1
    )
    return torch.cat([torch.zeros(1, embedding_dim), patches], dim=0).unsqueeze(0)


class ViTEncoder(nn.Module):
    """ViT-B/16 feature extractor with full-image and visible-patch paths.

    The registered components retain torchvision's encoder parameter names.
    Both MAE and classification register this whole object as ``encoder``;
    patch projection, CLS and position embeddings therefore migrate together.
    """

    def __init__(self, image_size: int = 224, initialization: str = "random") -> None:
        super().__init__()
        _validate_image_size(image_size)
        if initialization not in ("random", "imagenet"):
            raise ValueError("initialization must be 'random' or 'imagenet'.")
        if initialization == "imagenet":
            if image_size != 224:
                raise ValueError("ImageNet ViT-B/16 initialization requires image_size=224.")
            backbone = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            backbone = models.vit_b_16(weights=None, image_size=image_size, num_classes=1)

        self.image_size = image_size
        self.patch_size = PATCH_SIZE
        self.num_patches = (image_size // PATCH_SIZE) ** 2
        self.hidden_dim = ENCODER_DIM
        self.conv_proj = backbone.conv_proj
        self.class_token = backbone.class_token
        self.encoder = backbone.encoder

    def get_config(self) -> Dict[str, Any]:
        return {
            "architecture": "vit_b_16",
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "in_channels": 3,
            "hidden_dim": self.hidden_dim,
            "depth": ENCODER_DEPTH,
            "num_heads": ENCODER_HEADS,
        }

    def _patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        _validate_images(images, self.image_size)
        # Non-overlapping projection: no masked patch can influence a visible one.
        return self.conv_proj(images).flatten(2).transpose(1, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode all patches; return CLS followed by patch features."""
        patches = self._patch_tokens(images)
        cls = self.class_token.expand(images.shape[0], -1, -1)
        return self.encoder(torch.cat([cls, patches], dim=1))

    def forward_masked(
        self, images: torch.Tensor, mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return visible features, an original-order mask and inverse permutation.

        True in the [B, N] mask means removed. CLS is never masked. Positions
        are assigned before sampling, so visible patches keep their locations.
        """
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("MAE mask_ratio must be strictly between 0 and 1.")
        keep_count = int(self.num_patches * (1.0 - mask_ratio))
        if not 0 < keep_count < self.num_patches:
            raise ValueError("Masking must leave at least one visible and one removed patch.")

        patches = self._patch_tokens(images) + self.encoder.pos_embedding[:, 1:]
        batch_size, patch_count, feature_dim = patches.shape
        shuffled_indices = torch.rand(batch_size, patch_count, device=patches.device).argsort(dim=1)
        restore_indices = shuffled_indices.argsort(dim=1)
        visible_indices = shuffled_indices[:, :keep_count]
        visible = patches.gather(1, visible_indices.unsqueeze(-1).expand(-1, -1, feature_dim))

        shuffled_mask = torch.ones(batch_size, patch_count, dtype=torch.bool, device=patches.device)
        shuffled_mask[:, :keep_count] = False
        mask = shuffled_mask.gather(1, restore_indices)
        cls = (self.class_token + self.encoder.pos_embedding[:, :1]).expand(batch_size, -1, -1)
        tokens = torch.cat([cls, visible], dim=1)
        # Positions are already added. Calling the full encoder here would add
        # its full-length position tensor again to a shorter visible sequence.
        latent = self.encoder.ln(self.encoder.layers(self.encoder.dropout(tokens)))
        return latent, mask, restore_indices


class ViTClassifier(nn.Module):
    """Full-image CLS classification with a trainable ViT encoder."""

    def __init__(
        self, num_classes: int = 4, image_size: int = 224, initialization: str = "random"
    ) -> None:
        super().__init__()
        if not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        self.encoder = ViTEncoder(image_size, initialization)
        self.head = nn.Linear(ENCODER_DIM, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return [B, num_classes] logits; softmax belongs to evaluation."""
        return self.head(self.encoder(images)[:, 0])


class MAEOutput(NamedTuple):
    loss: torch.Tensor
    prediction: torch.Tensor
    mask: torch.Tensor


def _initialize_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MaskedAutoencoder(nn.Module):
    """ViT-B/16 MAE, with CHW pixels flattened within each predicted patch.

    At 224 pixels the output is [B, 196, 768]. With a 75% mask only 49
    patches (plus CLS) pass through encoder attention. Reconstruction targets
    are normalized within each patch by default; predictions share that scale.
    """

    def __init__(
        self,
        image_size: int = 224,
        mask_ratio: float = 0.75,
        decoder_embed_dim: int = 256,
        decoder_depth: int = 8,
        decoder_num_heads: int = 8,
        norm_pix_loss: bool = True,
    ) -> None:
        super().__init__()
        _validate_image_size(image_size)
        patch_count = (image_size // PATCH_SIZE) ** 2
        if not 0.0 < mask_ratio < 1.0 or not 0 < int(patch_count * (1.0 - mask_ratio)) < patch_count:
            raise ValueError("mask_ratio must leave at least one visible and one removed patch.")
        if (
            not isinstance(decoder_embed_dim, int)
            or decoder_embed_dim <= 0
            or decoder_embed_dim % 4
            or not isinstance(decoder_num_heads, int)
            or decoder_num_heads <= 0
            or decoder_embed_dim % decoder_num_heads
            or not isinstance(decoder_depth, int)
            or decoder_depth <= 0
        ):
            raise ValueError("Decoder dimensions, depth and head count must be positive and compatible.")

        self.encoder = ViTEncoder(image_size, initialization="random")
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_depth = decoder_depth
        self.decoder_num_heads = decoder_num_heads
        self.decoder_embed = nn.Linear(ENCODER_DIM, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, decoder_embed_dim))
        self.register_buffer(
            "decoder_pos_embedding", _sincos_positions(image_size // PATCH_SIZE, decoder_embed_dim)
        )
        self.decoder_blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d_model=decoder_embed_dim,
                    nhead=decoder_num_heads,
                    dim_feedforward=decoder_embed_dim * 4,
                    dropout=0.0,
                    activation="gelu",
                    layer_norm_eps=1e-6,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(decoder_embed_dim, 3 * PATCH_SIZE**2)

        self.apply(_initialize_linear)
        nn.init.xavier_uniform_(self.encoder.conv_proj.weight.flatten(1))
        nn.init.zeros_(self.encoder.conv_proj.bias)
        nn.init.normal_(self.encoder.class_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        with torch.no_grad():
            self.encoder.encoder.pos_embedding.copy_(
                _sincos_positions(image_size // PATCH_SIZE, ENCODER_DIM)
            )
        self.encoder.encoder.pos_embedding.requires_grad_(False)

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] -> [B, N, 3*16*16], with row-major patch order."""
        _validate_images(images, self.encoder.image_size)
        batch_size = images.shape[0]
        grid = self.encoder.image_size // PATCH_SIZE
        return (
            images.reshape(batch_size, 3, grid, PATCH_SIZE, grid, PATCH_SIZE)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch_size, grid * grid, 3 * PATCH_SIZE**2)
        )

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """Invert patchify; normalized predictions still need target de-normalization."""
        expected = (self.encoder.num_patches, 3 * PATCH_SIZE**2)
        if patches.ndim != 3 or tuple(patches.shape[1:]) != expected:
            raise ValueError(f"Expected [B, {expected[0]}, {expected[1]}] patches.")
        grid = self.encoder.image_size // PATCH_SIZE
        return (
            patches.reshape(patches.shape[0], grid, grid, 3, PATCH_SIZE, PATCH_SIZE)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(patches.shape[0], 3, self.encoder.image_size, self.encoder.image_size)
        )

    def _decode(self, latent: torch.Tensor, restore_indices: torch.Tensor) -> torch.Tensor:
        tokens = self.decoder_embed(latent)
        batch_size, _, feature_dim = tokens.shape
        missing_count = self.encoder.num_patches - (tokens.shape[1] - 1)
        missing = self.mask_token.expand(batch_size, missing_count, -1)
        shuffled_patches = torch.cat([tokens[:, 1:], missing], dim=1)
        patches = shuffled_patches.gather(
            1, restore_indices.unsqueeze(-1).expand(-1, -1, feature_dim)
        )
        tokens = torch.cat([tokens[:, :1], patches], dim=1) + self.decoder_pos_embedding
        tokens = self.decoder_norm(self.decoder_blocks(tokens))
        return self.decoder_pred(tokens[:, 1:])

    def forward(self, images: torch.Tensor, mask_ratio: Optional[float] = None) -> MAEOutput:
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, restore_indices = self.encoder.forward_masked(images, ratio)
        prediction = self._decode(latent, restore_indices)
        # Calculate targets and MSE in float32 even when the caller uses AMP.
        target = self.patchify(images).detach().float()
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            variance = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / torch.sqrt(variance + 1e-6)
        per_patch_loss = (prediction.float() - target).square().mean(dim=-1)
        loss = (per_patch_loss * mask).sum() / mask.sum()
        return MAEOutput(loss, prediction, mask)

    def encoder_checkpoint(self) -> Dict[str, Any]:
        """Native transfer payload; callers can add training state before saving.

        As with state_dict(), the returned tensors reference current parameters.
        Save immediately or deep-copy the payload when retaining it in memory.
        """
        return {
            "checkpoint_type": "conlayer_mae_encoder",
            "format_version": 1,
            "encoder_config": self.encoder.get_config(),
            "encoder_state_dict": self.encoder.state_dict(),
            "pretraining_config": {
                "mask_ratio": self.mask_ratio,
                "norm_pix_loss": self.norm_pix_loss,
                "decoder_embed_dim": self.decoder_embed_dim,
                "decoder_depth": self.decoder_depth,
                "decoder_num_heads": self.decoder_num_heads,
                "position_embedding": "fixed_2d_sincos",
                "pixel_order": "CHW",
                "loss": "masked_pixel_mse",
            },
        }


def build_classifier(
    architecture: str = "resnet18",
    num_classes: int = 4,
    image_size: int = 224,
    initialization: str = "random",
) -> nn.Module:
    """Build random/ImageNet classifiers; apply MAE weights separately.

    The ResNet18 path retains torchvision's original state-dict layout, so it
    can load existing ConLayer checkpoints. No weights download is the default.
    """
    if not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError("num_classes must be a positive integer.")
    if initialization not in ("random", "imagenet"):
        raise ValueError("Use 'random' or 'imagenet'; load MAE weights with load_mae_encoder().")
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if initialization == "imagenet" else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "vit_b_16":
        return ViTClassifier(num_classes, image_size, initialization)
    raise ValueError(f"Unknown architecture {architecture!r}; use 'resnet18' or 'vit_b_16'.")


def build_mae(
    image_size: int = 224,
    mask_ratio: float = 0.75,
    decoder_embed_dim: int = 256,
    decoder_depth: int = 8,
    decoder_num_heads: int = 8,
    norm_pix_loss: bool = True,
) -> MaskedAutoencoder:
    return MaskedAutoencoder(
        image_size, mask_ratio, decoder_embed_dim, decoder_depth, decoder_num_heads, norm_pix_loss
    )


def load_mae_encoder(classifier: nn.Module, checkpoint: Mapping) -> Dict[str, Any]:
    """Strictly load a native encoder payload into a ViTClassifier.

    The caller loads the checkpoint mapping; this function performs no file I/O.
    Metadata, keys and all tensor shapes are validated before any parameters
    change. The classification head is untouched. Upstream Fourier checkpoints
    and prefixed DDP state dicts are not silently treated as native checkpoints.
    """
    if not isinstance(classifier, ViTClassifier):
        raise TypeError("MAE transfer requires a ViTClassifier.")
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be an already-loaded mapping.")
    if checkpoint.get("checkpoint_type") != "conlayer_mae_encoder" or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a native ConLayer MAE encoder checkpoint (format_version=1).")

    expected_config = classifier.encoder.get_config()
    if checkpoint.get("encoder_config") != expected_config:
        raise ValueError(
            f"Encoder configuration mismatch: expected {expected_config}, "
            f"got {checkpoint.get('encoder_config')}."
        )
    source = checkpoint.get("encoder_state_dict")
    if not isinstance(source, Mapping):
        raise ValueError("Checkpoint must contain an encoder_state_dict mapping.")
    expected = classifier.encoder.state_dict()
    missing = sorted(set(expected) - set(source))
    unexpected = sorted(set(source) - set(expected))
    if missing or unexpected:
        raise ValueError(f"Encoder key mismatch: missing={missing}, unexpected={unexpected}.")
    for key, target in expected.items():
        value = source[key]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape:
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
            raise ValueError(f"Encoder tensor {key!r}: expected {tuple(target.shape)}, got {shape}.")

    classifier.encoder.load_state_dict(source, strict=True)
    return {
        "encoder_config": expected_config,
        "loaded_keys": list(expected),
        "missing_keys": [],
        "unexpected_keys": [],
    }


def load_imagenet_mae_encoder(model: nn.Module, checkpoint: Mapping) -> Dict[str, Any]:
    """Load the official facebookresearch/mae ViT-Base pretraining encoder.

    Every source tensor must map to exactly one native encoder tensor. Validate
    the complete mapping before changing the model. A classifier's head and an
    MAE's decoder are untouched. Call after construction: MAE construction
    initializes its encoder, including fixed positions, before this transfer.
    """
    if not isinstance(model, (ViTClassifier, MaskedAutoencoder)) or model.encoder.image_size != 224:
        raise ValueError("ImageNet MAE requires a 224-pixel ViT-B/16 classifier or MAE.")
    if not isinstance(checkpoint, Mapping) or set(checkpoint) != {"model"}:
        raise ValueError("Expected the official pretraining checkpoint with a single 'model' entry.")
    source = checkpoint["model"]
    if not isinstance(source, Mapping):
        raise ValueError("The checkpoint 'model' entry must be a parameter mapping.")
    mapping = {"cls_token": "class_token", "pos_embed": "encoder.pos_embedding",
               "patch_embed.proj.weight": "conv_proj.weight",
               "patch_embed.proj.bias": "conv_proj.bias",
               "norm.weight": "encoder.ln.weight", "norm.bias": "encoder.ln.bias"}
    suffixes = {
        "norm1.weight": "ln_1.weight", "norm1.bias": "ln_1.bias",
        "attn.qkv.weight": "self_attention.in_proj_weight",
        "attn.qkv.bias": "self_attention.in_proj_bias",
        "attn.proj.weight": "self_attention.out_proj.weight",
        "attn.proj.bias": "self_attention.out_proj.bias",
        "norm2.weight": "ln_2.weight", "norm2.bias": "ln_2.bias",
        "mlp.fc1.weight": "mlp.0.weight", "mlp.fc1.bias": "mlp.0.bias",
        "mlp.fc2.weight": "mlp.3.weight", "mlp.fc2.bias": "mlp.3.bias",
    }
    for layer in range(12):
        for upstream, native in suffixes.items():
            mapping[f"blocks.{layer}.{upstream}"] = f"encoder.layers.encoder_layer_{layer}.{native}"
    expected = model.encoder.state_dict()
    if set(source) != set(mapping) or set(mapping.values()) != set(expected):
        raise ValueError(f"Encoder key mismatch: source missing={sorted(set(mapping)-set(source))}, "
                         f"source extra={sorted(set(source)-set(mapping))}, "
                         f"target missing={sorted(set(expected)-set(mapping.values()))}.")
    converted = {}
    for source_name, target_name in mapping.items():
        value = source[source_name]
        if not isinstance(value, torch.Tensor) or value.shape != expected[target_name].shape:
            raise ValueError(f"Shape mismatch: {source_name} -> {target_name}.")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Non-finite source tensor: {source_name}.")
        converted[target_name] = value
    model.encoder.load_state_dict(converted, strict=True)
    return {"loaded_parameter_keys": len(converted), "missing_keys": [], "unexpected_keys": []}
