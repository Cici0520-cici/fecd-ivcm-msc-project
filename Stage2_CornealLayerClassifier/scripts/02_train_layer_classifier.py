"""Train patient-separated ResNet18/ViT corneal layer classifiers.

MAE initialization uses the native encoder.pth and its sibling training
checkpoint to verify the pretraining split and weight provenance. Test images
are evaluated only with --evaluate-test. --smoke-test uses at most two images
per class from train/val, never test, and is not a model-quality experiment.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath, PureWindowsPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.example.json"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SELECTION_RULE = "argmax_endothelium_and_probability_at_least_threshold"


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8-sig") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LayerDataset:
    def __init__(self, manifest, raw_image_root, class_to_idx, transform=None):
        self.rows = manifest.to_dict("records") if hasattr(manifest, "to_dict") else list(manifest)
        self.raw_image_root = Path(raw_image_root).resolve()
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        from PIL import Image

        row = self.rows[idx]
        image_path = self.raw_image_root / row["image_path"]
        try:
            resolved = image_path.resolve(strict=True)
            resolved.relative_to(self.raw_image_root)
            with Image.open(resolved) as source:
                image = source.convert("RGB")
                image.load()
        except Exception as error:
            raise RuntimeError(f"Failed to decode layer image within raw_image_root: {image_path}") from error

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[row["label_name"]]
        return image, label


def build_model(num_classes, architecture="resnet18", initialization="imagenet", image_size=224):
    # Keep the original build_model(num_classes) ResNet interface available.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from conlayer_models import build_classifier

    return build_classifier(architecture, num_classes, image_size, initialization)


def run_eval(model, dataloader, device):
    import numpy as np
    import torch
    from tqdm import tqdm

    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            if not torch.isfinite(probs).all().item():
                raise RuntimeError("Non-finite classification probabilities during evaluation.")
            preds = torch.argmax(probs, dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def scan_endothelium_threshold(y_true, probs, endothelium_idx, target_precision):
    import numpy as np

    true_positive_class = y_true == endothelium_idx
    endothelium_probs = probs[:, endothelium_idx]
    predicted_endothelium = probs.argmax(axis=1) == endothelium_idx
    candidates = []

    for threshold in np.linspace(0.0, 1.0, 1001):
        threshold = round(float(threshold), 3)
        predicted_positive = predicted_endothelium & (endothelium_probs >= threshold)
        predicted_count = int(predicted_positive.sum())
        if predicted_count == 0:
            continue

        tp = int((predicted_positive & true_positive_class).sum())
        fp = int((predicted_positive & ~true_positive_class).sum())
        fn = int((~predicted_positive & true_positive_class).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        candidates.append(
            {
                "threshold": threshold,
                "precision": float(precision),
                "recall": float(recall),
                "predicted_count": predicted_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    if not candidates:
        return {
            "threshold": 1.0,
            "precision": 0.0,
            "recall": 0.0,
            "predicted_count": 0,
            "tp": 0,
            "fp": 0,
            "fn": int(true_positive_class.sum()),
            "target_precision_met": False,
        }

    passing = [item for item in candidates if item["precision"] >= target_precision]
    if passing:
        best = sorted(passing, key=lambda x: (x["recall"], x["precision"], -x["threshold"]), reverse=True)[0]
        best["target_precision_met"] = True
        return best

    best = sorted(candidates, key=lambda x: (x["precision"], x["recall"], -x["threshold"]), reverse=True)[0]
    best["target_precision_met"] = False
    return best


def save_json(data, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temporary, path)


def save_checkpoint(payload, path):
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--manifest-dir", required=True,
                        help="Existing patient-level manifests; relative paths resolve under output_dir.")
    parser.add_argument("--run-name", required=True, help="A new experiment name; existing runs are protected.")
    parser.add_argument("--architecture", choices=("resnet18", "vit_b_16"), default=None)
    parser.add_argument("--initialization", choices=("random", "imagenet", "mae", "imagenet_mae"), default=None)
    parser.add_argument("--mae-checkpoint", type=Path, default=None)
    parser.add_argument("--imagenet-mae-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="One short epoch, at most two train/val images per class, no test evaluation.")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate test images once after model/threshold selection; use for final runs.")
    return parser.parse_args(argv)


def resolve_settings(config, args):
    model = dict(config.get("model", {}))
    model["architecture"] = args.architecture or model.get("architecture", "resnet18")
    model["initialization"] = args.initialization or model.get("initialization", "imagenet")
    checkpoint = args.mae_checkpoint if args.mae_checkpoint is not None else model.get("mae_checkpoint")
    if model["architecture"] not in ("resnet18", "vit_b_16"):
        raise ValueError("architecture must be resnet18 or vit_b_16.")
    if model["initialization"] not in ("random", "imagenet", "mae", "imagenet_mae"):
        raise ValueError("initialization must be random, imagenet, mae or imagenet_mae.")
    imagenet_mae_checkpoint = args.imagenet_mae_checkpoint
    if model["initialization"] == "imagenet_mae":
        if model["architecture"] != "vit_b_16" or not imagenet_mae_checkpoint or checkpoint:
            raise ValueError("ImageNet MAE requires vit_b_16, --imagenet-mae-checkpoint and no --mae-checkpoint.")
        model["imagenet_mae_checkpoint"] = str(imagenet_mae_checkpoint.expanduser().resolve(strict=True))
    elif imagenet_mae_checkpoint:
        raise ValueError("--imagenet-mae-checkpoint requires initialization=imagenet_mae.")
    if model["initialization"] == "mae":
        if model["architecture"] != "vit_b_16" or not checkpoint:
            raise ValueError("MAE initialization requires vit_b_16 and --mae-checkpoint.")
        model["mae_checkpoint"] = str(Path(checkpoint).expanduser().resolve())
    else:
        if checkpoint:
            raise ValueError("mae-checkpoint is only valid with initialization=mae.")
        model["mae_checkpoint"] = None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        raise ValueError("run-name must be a single name using letters, digits, _, - or .")
    if args.smoke_test and (args.evaluate_test or args.epochs is not None):
        raise ValueError("smoke-test cannot be combined with evaluate-test or epochs.")

    settings = dict(config["training"])
    settings.update(optimizer="adam", warmup_epochs=0, amp=False)
    if model["architecture"] == "vit_b_16":
        settings.update(num_epochs=None, warmup_epochs=5, amp=True)
        settings.update(config.get("vit_finetuning", {}))
        settings["optimizer"] = "adamw"
    for value, key in ((args.epochs, "num_epochs"), (args.batch_size, "batch_size"),
                       (args.num_workers, "num_workers"), (args.learning_rate, "learning_rate"),
                       (args.weight_decay, "weight_decay"), (args.warmup_epochs, "warmup_epochs")):
        if value is not None:
            settings[key] = value
    if args.smoke_test:
        settings.update(num_epochs=1, warmup_epochs=0)
        settings["batch_size"] = args.batch_size if args.batch_size is not None else 2
        settings["num_workers"] = args.num_workers if args.num_workers is not None else 0
    if settings.get("num_epochs") is None:
        raise ValueError("Choose --epochs for ViT fine-tuning, or use --smoke-test.")
    for key in ("seed", "image_size", "batch_size", "num_workers", "num_epochs", "warmup_epochs"):
        minimum = 0 if key in ("seed", "num_workers", "warmup_epochs") else 1
        if type(settings.get(key)) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}.")
    if settings["seed"] >= 2**32 or settings["warmup_epochs"] >= settings["num_epochs"]:
        raise ValueError("seed must be < 2**32 and warmup_epochs smaller than num_epochs.")
    if model["architecture"] == "resnet18" and settings["warmup_epochs"]:
        raise ValueError("The ResNet baseline uses constant LR; warmup_epochs must be 0.")
    if model["architecture"] == "vit_b_16" and settings["image_size"] % 16:
        raise ValueError("ViT image_size must be divisible by 16.")
    if model["architecture"] == "vit_b_16" and model["initialization"] in ("imagenet", "imagenet_mae") and settings["image_size"] != 224:
        raise ValueError("ImageNet ViT initialization requires image_size=224.")
    for key in ("learning_rate", "weight_decay", "endothelium_precision_target"):
        if type(settings.get(key)) not in (int, float) or not math.isfinite(settings[key]):
            raise ValueError(f"{key} must be a finite number.")
    if settings["learning_rate"] <= 0 or settings["weight_decay"] < 0:
        raise ValueError("learning_rate must be positive; weight_decay must be nonnegative.")
    if not 0 < settings["endothelium_precision_target"] <= 1 or type(settings["amp"]) is not bool:
        raise ValueError("Precision target must be in (0, 1] and amp must be boolean.")
    settings["amp"] = settings["amp"] and not args.no_amp
    return model, settings


def load_manifests(manifest_dir, class_names):
    frames, summary = {}, {}
    for split in ("train", "val", "test"):
        path = manifest_dir / f"{split}_layers.csv"
        content = path.read_bytes()
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not {"image_path", "patient_id", "label_name"}.issubset(columns):
            raise ValueError(f"{path} requires unique image_path, patient_id and label_name columns.")
        rows, seen = [], set()
        for line, row in enumerate(reader, start=2):
            image = (row.get("image_path") or "").strip().replace("\\", "/")
            relative = PurePosixPath(image)
            if (not image or str(relative) == "." or relative.is_absolute()
                    or PureWindowsPath(image).drive or ".." in relative.parts or "\x00" in image):
                raise ValueError(f"Invalid relative image_path in {path}, row {line}.")
            patient = (row.get("patient_id") or "").strip()
            label = (row.get("label_name") or "").strip()
            if not patient or patient.casefold() in ("nan", "none", "null") or label not in class_names:
                raise ValueError(f"Missing patient_id or unknown label_name in {path}, row {line}.")
            key = os.path.normcase(str(relative))
            if key in seen:
                raise ValueError(f"Duplicate image_path in {path}, row {line}.")
            seen.add(key)
            rows.append({"image_path": str(relative), "patient_id": patient, "label_name": label})
        if not rows:
            raise ValueError(f"Empty split: {path}.")
        frames[split] = rows
        summary[split] = {"images": len(rows), "patients": len({r["patient_id"] for r in rows}),
                          "sha256": hashlib.sha256(content).hexdigest()}
    for left, right in combinations(frames, 2):
        for column in ("patient_id", "image_path"):
            normalize = os.path.normcase if column == "image_path" else str
            if {normalize(r[column]) for r in frames[left]} & {normalize(r[column]) for r in frames[right]}:
                raise ValueError(f"Patient split overlap: {left}/{right} in {column}.")
    return frames, summary


def select_smoke_rows(rows, class_names):
    return [row for name in class_names for row in [r for r in rows if r["label_name"] == name][:2]]


def validate_output_directories(checkpoint_dir, report_dir):
    for path in (checkpoint_dir, report_dir):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run already exists: {path}. Choose a new run-name.")


def validate_mae_context(encoder, training, manifests, raw_root, preprocessing, smoke_test):
    if encoder.get("checkpoint_type") != "conlayer_mae_encoder" or encoder.get("format_version") != 1:
        raise ValueError("Expected a native ConLayer encoder checkpoint.")
    if training.get("checkpoint_type") != "conlayer_mae_training" or training.get("format_version") != 1:
        raise ValueError("Expected the paired native latest_checkpoint.pth.")
    info, spec = encoder.get("training_info", {}), training.get("run_spec", {})
    mode = info.get("mode")
    if mode not in ("smoke", "pretraining") or mode != spec.get("mode"):
        raise ValueError("Unknown or inconsistent MAE run mode.")
    if mode == "smoke" and not smoke_test:
        raise ValueError("A smoke MAE checkpoint is only permitted with --smoke-test.")
    completed, steps = info.get("completed_epochs"), info.get("global_step")
    if type(completed) is not int or completed <= 0 or type(steps) is not int or steps <= 0:
        raise ValueError("MAE checkpoint has no completed training epoch.")
    if (info.get("run_name") != spec.get("run_name") or completed != training.get("completed_epochs")
            or steps != training.get("global_step")):
        raise ValueError("Encoder and latest checkpoint belong to different saved states.")
    if info.get("initialization_source") != spec.get("initialization_source"):
        raise ValueError("Encoder and training checkpoint have different pretraining initialization sources.")
    if spec.get("manifests") != manifests or spec.get("raw_image_root") != str(raw_root):
        raise ValueError("MAE pretraining data differs from this patient split or raw_image_root.")
    for key in ("mode", "image_size", "mean", "std"):
        if info.get("preprocessing", {}).get(key) != preprocessing[key]:
            raise ValueError(f"MAE input preprocessing differs in {key}.")
    return info


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_mae(model, checkpoint_path, manifests, raw_root, preprocessing, smoke_test):
    import torch
    from conlayer_models import load_mae_encoder

    path = Path(checkpoint_path)
    encoder = torch.load(path, map_location="cpu", weights_only=True)
    # Map the larger native training checkpoint; unused optimizer tensors stay on disk.
    paired = torch.load(path.with_name("latest_checkpoint.pth"), map_location="cpu", weights_only=True, mmap=True)
    info = validate_mae_context(encoder, paired, manifests, raw_root, preprocessing, smoke_test)
    for key, value in encoder.get("encoder_state_dict", {}).items():
        paired_value = paired.get("model_state_dict", {}).get("encoder." + key)
        if not isinstance(value, torch.Tensor) or not isinstance(paired_value, torch.Tensor) or not torch.equal(value, paired_value):
            raise ValueError(f"Encoder export does not match the paired training checkpoint: {key}.")
    report = load_mae_encoder(model, encoder)
    return {"checkpoint": str(path), "sha256": file_sha256(path), "training_info": info,
            "pretraining_initialization": paired["run_spec"].get("initialization_source", {"type": "random"}),
            "pretraining_config": encoder.get("pretraining_config"),
            "manifests": paired["run_spec"]["manifests"],
            "loaded_parameter_keys": len(report["loaded_keys"]),
            "missing_keys": report["missing_keys"], "unexpected_keys": report["unexpected_keys"]}


def initialize_imagenet_mae(model, checkpoint_path):
    import torch
    from conlayer_models import load_imagenet_mae_encoder

    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    report = load_imagenet_mae_encoder(model, checkpoint)
    return {"type": "imagenet_mae", "source": "facebookresearch/mae ViT-Base pre-trained checkpoint",
            "checkpoint": str(path), "sha256": file_sha256(path), **report}


def learning_rate_at(progress, settings):
    base = settings["learning_rate"]
    if settings["optimizer"] == "adam":
        return base
    warmup, total = settings["warmup_epochs"], settings["num_epochs"]
    if warmup and progress < warmup:
        return base * progress / warmup
    fraction = min(1.0, max(0.0, (progress - warmup) / (total - warmup)))
    return base * 0.5 * (1.0 + math.cos(math.pi * fraction))


def seed_worker(worker_id):
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def git_provenance():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def classification_metrics(y_true, y_pred, class_names):
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "report": classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                        zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(class_names)},
    }


def resolve_manifest_dir(output_dir, manifest_dir_arg):
    if not manifest_dir_arg:
        return output_dir / "data" / "manifests"

    manifest_dir = Path(manifest_dir_arg)
    if manifest_dir.is_absolute():
        return manifest_dir
    return output_dir / manifest_dir


def main(argv=None):
    args = parse_args(argv)
    config, paths, profile_name = load_config(args.config, args.profile)
    model_cfg, train_cfg = resolve_settings(config, args)
    labels = config["layer_labels"]
    if set(labels) != {"0", "1", "2", "3"}:
        raise ValueError("This classifier requires four class IDs, 0 through 3.")
    class_names = [labels[str(i)] for i in range(4)]
    if set(class_names) != {"Epithelium", "Nerve", "Stroma", "Endothelium"}:
        raise ValueError("The four corneal layer names must be unique and include Endothelium.")
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    endothelium_idx = class_to_idx["Endothelium"]

    output_dir = Path(paths["output_dir"]).expanduser().resolve()
    manifest_dir = resolve_manifest_dir(output_dir, args.manifest_dir).expanduser().resolve()
    frames, manifest_summary = load_manifests(manifest_dir, class_names)
    class_counts = Counter(row["label_name"] for row in frames["train"])
    if any(class_counts[name] == 0 for name in class_names):
        raise ValueError("The training split must contain all four classes.")
    raw_root = Path(paths["raw_image_root"]).expanduser().resolve()
    if not raw_root.is_dir():
        raise ValueError(f"raw_image_root does not exist: {raw_root}")
    checkpoint_dir = output_dir / "checkpoints" / args.run_name
    report_dir = output_dir / "reports" / args.run_name
    validate_output_directories(checkpoint_dir, report_dir)

    import torch
    from torch import nn, optim
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from tqdm import tqdm

    set_seed(train_cfg["seed"])
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use one CUDA device or cpu.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; check the environment or explicitly use --device cpu.")
        device = torch.device("cuda", device.index if device.index is not None else 0)
        if device.index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device: {device}")
    train_cfg["amp"] = train_cfg["amp"] and device.type == "cuda"
    image_size = train_cfg["image_size"]
    preprocessing = {"mode": "RGB", "image_size": image_size, "mean": list(MEAN), "std": list(STD),
                     "resize": "bilinear", "horizontal_flip_probability": 0.5,
                     "vertical_flip_probability": 0.5, "rotation_degrees": 10}
    model = build_model(len(class_names), model_cfg["architecture"],
                        "random" if model_cfg["initialization"] in ("mae", "imagenet_mae") else model_cfg["initialization"],
                        image_size)
    if model_cfg["architecture"] == "vit_b_16":
        # Match the new head across random/ImageNet/MAE encoder comparisons.
        set_seed(train_cfg["seed"])
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)
    initialization_source = {"type": model_cfg["initialization"]}
    if model_cfg["initialization"] == "mae":
        initialization_source.update(initialize_mae(
            model, model_cfg["mae_checkpoint"], manifest_summary, raw_root, preprocessing, args.smoke_test))
    elif model_cfg["initialization"] == "imagenet_mae":
        initialization_source = initialize_imagenet_mae(model, model_cfg["imagenet_mae_checkpoint"])
    model = model.to(device)
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Classification fine-tuning must update both encoder and head.")

    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((image_size, image_size)), transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(), transforms.RandomRotation(degrees=10),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ]),
        "eval": transforms.Compose([
            transforms.Resize((image_size, image_size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ]),
    }
    active_splits = ["train", "val"] + (["test"] if args.evaluate_test else [])
    selected = {split: select_smoke_rows(frames[split], class_names) if args.smoke_test else frames[split]
                for split in active_splits}
    datasets = {split: LayerDataset(selected[split], raw_root, class_to_idx,
                                    data_transforms["train" if split == "train" else "eval"])
                for split in active_splits}
    dataloaders = {
        split: DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=(split == "train"),
                          num_workers=train_cfg["num_workers"], pin_memory=(device.type == "cuda"),
                          worker_init_fn=seed_worker,
                          generator=torch.Generator().manual_seed(train_cfg["seed"] + index),
                          persistent_workers=False, drop_last=False)
        for index, (split, dataset) in enumerate(datasets.items())
    }
    class_weights = [len(frames["train"]) / (len(class_names) * class_counts[name]) for name in class_names]
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    if train_cfg["optimizer"] == "adam":
        optimizer = optim.Adam(model.parameters(), lr=train_cfg["learning_rate"],
                               weight_decay=train_cfg["weight_decay"])
    else:
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
        optimizer = optim.AdamW(
            [{"params": decay, "weight_decay": train_cfg["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=train_cfg["learning_rate"], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["amp"])
    mode = "smoke" if args.smoke_test else "supervised"
    run_metadata = {
        "mode": mode, "model": model_cfg, "training": train_cfg,
        "manifest_dir": str(manifest_dir), "manifests": manifest_summary,
        "images_used": {split: len(dataset) for split, dataset in datasets.items()},
        "raw_image_root": str(raw_root), "preprocessing": preprocessing,
        "initialization_source": initialization_source, "provenance": git_provenance(),
        "selection_metric": "validation_accuracy", "endothelium_selection_rule": SELECTION_RULE,
        "optimizer_betas": [0.9, 0.999], "lr_scaling": "none",
        "head_initialization": "truncated_normal_std_0.02" if model_cfg["architecture"] == "vit_b_16" else "linear_default",
        "versions": {"torch": str(torch.__version__)},
        "source_sha256": {"trainer": file_sha256(Path(__file__)),
                          "models": file_sha256(PROJECT_ROOT / "conlayer_models.py")},
    }
    # Create only new named output directories, after initialization has validated.
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    save_json({"run": run_metadata, "config": config}, report_dir / "run_config.json")
    print(f"Mode: {mode}; device: {device}; AMP: {train_cfg['amp']}", flush=True)
    print(f"Architecture: {model_cfg['architecture']}; initialization: {model_cfg['initialization']}", flush=True)
    print(f"Manifest images: { {k: v['images'] for k, v in manifest_summary.items()} }", flush=True)
    print(f"Images used: {run_metadata['images_used']}; test evaluation: {args.evaluate_test}", flush=True)
    print(f"Checkpoint directory: {checkpoint_dir}", flush=True)

    best_state, best_val_acc, best_epoch = None, -1.0, None
    history = []
    # Initialization must not change the augmentation RNG sequence between model choices.
    set_seed(train_cfg["seed"])
    for epoch in range(train_cfg["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{train_cfg['num_epochs']}", flush=True)
        for phase in ("train", "val"):
            model.train(phase == "train")
            running_loss, loss_weight, running_corrects = 0.0, 0.0, 0
            for batch_index, (inputs, targets) in enumerate(tqdm(dataloaders[phase], desc=phase)):
                inputs, targets = inputs.to(device), targets.to(device)
                if phase == "train":
                    lr = learning_rate_at(epoch + batch_index / len(dataloaders["train"]), train_cfg)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == "train"):
                    with torch.autocast(device_type=device.type, enabled=train_cfg["amp"]):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"Non-finite {phase} loss at epoch {epoch + 1}.")
                    if phase == "train":
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                batch_weight = class_weights_tensor[targets].sum().item()
                running_loss += loss.detach().item() * batch_weight
                loss_weight += batch_weight
                running_corrects += (outputs.detach().argmax(dim=1) == targets).sum().item()
            epoch_loss = running_loss / loss_weight
            epoch_acc = running_corrects / len(datasets[phase])
            history.append({"epoch": epoch + 1, "phase": phase, "loss": epoch_loss,
                            "accuracy": epoch_acc, "learning_rate": optimizer.param_groups[0]["lr"]})
            print(f"{phase} loss: {epoch_loss:.4f} acc: {epoch_acc:.4f}", flush=True)
            if phase == "val" and epoch_acc > best_val_acc:
                best_val_acc, best_epoch = epoch_acc, epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                print(f"New best validation accuracy: {best_val_acc:.4f}", flush=True)

    model.load_state_dict(best_state, strict=True)
    val_true, val_pred, val_probs = run_eval(model, dataloaders["val"], device)
    validation = classification_metrics(val_true, val_pred, class_names)
    threshold_info = scan_endothelium_threshold(
        val_true, val_probs, endothelium_idx, train_cfg["endothelium_precision_target"])
    threshold_info["selection_rule"] = SELECTION_RULE
    metrics = {
        "profile": profile_name, "run_name": args.run_name, "mode": mode,
        "architecture": model_cfg["architecture"], "initialization": model_cfg["initialization"],
        "manifest_dir": str(manifest_dir), "run": run_metadata,
        "best_val_accuracy": best_val_acc, "best_epoch": best_epoch,
        "class_to_idx": class_to_idx, "idx_to_class": idx_to_class,
        "endothelium_threshold": threshold_info, "validation": validation,
        "test_evaluated": False, "test_report": None, "test_confusion_matrix": None,
        "test_per_class": None, "history": history,
    }
    payload = {
        "checkpoint_type": "conlayer_classifier", "format_version": 1,
        "architecture": model_cfg["architecture"], "initialization": model_cfg["initialization"],
        "model_config": {"architecture": model_cfg["architecture"], "num_classes": len(class_names),
                         "image_size": image_size, "pooling": "cls" if model_cfg["architecture"] == "vit_b_16" else "avg"},
        "mode": mode, "model_state_dict": best_state,
        "class_to_idx": class_to_idx, "idx_to_class": idx_to_class,
        "best_val_accuracy": best_val_acc, "best_epoch": best_epoch,
        "endothelium_threshold": threshold_info["threshold"],
        "endothelium_threshold_info": threshold_info, "image_size": image_size,
        "normalization": {"mean": list(MEAN), "std": list(STD)},
        "initialization_source": initialization_source, "training_config": train_cfg,
        "run_metadata": run_metadata, "config": config, "test_evaluated": False,
    }
    checkpoint_path = checkpoint_dir / "best_layer_classifier.pth"
    # Preserve the trained model even if a later optional test-image read fails.
    save_checkpoint(payload, checkpoint_path)
    save_json(metrics, report_dir / "stage2_training_metrics.json")
    reports = {"val": validation["confusion_matrix"]}
    if args.evaluate_test:
        test_true, test_pred, _ = run_eval(model, dataloaders["test"], device)
        test = classification_metrics(test_true, test_pred, class_names)
        metrics.update(test_evaluated=True, test_report=test["report"],
                       test_confusion_matrix=test["confusion_matrix"], test_per_class=test["per_class"])
        payload["test_evaluated"] = True
        save_checkpoint(payload, checkpoint_path)
        save_json(metrics, report_dir / "stage2_training_metrics.json")
        reports["test"] = test["confusion_matrix"]
    for split, matrix in reports.items():
        with (report_dir / f"stage2_{split}_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([""] + class_names)
            writer.writerows([name] + row for name, row in zip(class_names, matrix))
    print(f"\nTraining complete ({mode}). Saved checkpoint: {checkpoint_path}", flush=True)
    print(f"Saved metrics: {report_dir / 'stage2_training_metrics.json'}", flush=True)
    print(f"Validation-selected Endothelium threshold: {threshold_info}", flush=True)


if __name__ == "__main__":
    main()
