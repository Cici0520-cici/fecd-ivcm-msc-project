"""Metadata checks locally; real transfer/backprop checks with Jackpot's weights.

CONLAYER_IMAGENET_MAE_CHECKPOINT=/path/to/mae_pretrain_vit_base.pth \
    python -B -m unittest discover -s Stage2_CornealLayerClassifier/tests -v
"""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trainer = load_script("mae_trainer", "19_pretrain_mae.py")
classifier_trainer = load_script("classifier_trainer", "02_train_layer_classifier.py")


class InitializationMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = json.loads((PROJECT_ROOT / "config.example.json").read_text(encoding="utf-8-sig"))
        self.source = self.root / "initial.pth"
        self.source.write_bytes(b"metadata checks do not deserialize this placeholder")

    def settings(self, *arguments):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        args = trainer.parse_args(["--config", str(path), "--manifest-dir", str(self.root),
                                   "--run-name", "metadata_test", *arguments])
        return trainer.load_settings(args)[3]

    def test_random_default_and_imagenet_source_are_distinct(self):
        self.assertEqual(self.settings()["initialization"], "random")
        source = trainer.initialize_pretraining(object(), self.settings())
        self.assertEqual(source, {"type": "random", "decoder_initialization": "random"})
        with self.assertRaisesRegex(ValueError, "requires --imagenet-mae-checkpoint"):
            self.settings("--initialization", "imagenet_mae")
        with self.assertRaisesRegex(ValueError, "requires initialization=imagenet_mae"):
            self.settings("--imagenet-mae-checkpoint", str(self.source))

    def test_imagenet_requires_existing_source_and_224_pixels(self):
        arguments = ("--initialization", "imagenet_mae", "--imagenet-mae-checkpoint", str(self.source))
        settings = self.settings(*arguments)
        self.assertEqual(settings["imagenet_mae_checkpoint"], str(self.source.resolve()))
        self.config["mae_pretraining"]["image_size"] = 256
        with self.assertRaisesRegex(ValueError, "image_size=224"):
            self.settings(*arguments)
        self.config["mae_pretraining"]["image_size"] = 224
        self.source.unlink()
        with self.assertRaises(FileNotFoundError):
            self.settings(*arguments)

    def test_resume_retains_source_without_reading_initial_file_or_touching_model(self):
        self.source.unlink()
        settings = self.settings("--initialization", "imagenet_mae", "--imagenet-mae-checkpoint",
                                 str(self.source), "--resume")
        source = {"type": "imagenet_mae", "sha256": "a" * 64, "checkpoint": str(self.source)}
        saved = {"run_spec": {"initialization_source": source}}
        # An object with no encoder is intentional: the resume path must not
        # initialize any model parameter or open the now missing source file.
        result = trainer.initialize_pretraining(object(), settings, saved)
        self.assertEqual(result, source)
        self.assertIsNot(result, source)
        with self.assertRaisesRegex(ValueError, "initialization does not match"):
            trainer.initialize_pretraining(object(), {"initialization": "random"}, saved)

    def test_only_training_rows_are_returned_for_pretraining(self):
        for split in ("train", "val", "test"):
            (self.root / f"{split}_layers.csv").write_text(
                f"image_path,patient_id,label_name\n{split}.png,{split}_patient,Nerve\n")
        rows, summary = trainer.read_manifests(self.root)
        self.assertEqual(rows, [{"image_path": "train.png", "patient_id": "train_patient"}])
        self.assertEqual(set(summary), {"train", "val", "test"})

    def test_resume_rejects_changed_initialization_provenance(self):
        spec = {"mode": "pretraining", "settings": {"num_epochs": 800, "milestone_epochs": [100]},
                "source_sha256": {"trainer": "unchanged", "models": "unchanged"},
                "initialization_source": {"type": "imagenet_mae", "sha256": "a" * 64}}
        checkpoint = {"checkpoint_type": "conlayer_mae_training", "format_version": 1,
                      "completed_epochs": 1, "history": [{}], "run_spec": spec,
                      "model_state_dict": {}, "optimizer_state_dict": {}, "scaler_state_dict": {},
                      "rng_state": {}, "global_step": 1}
        self.assertEqual(trainer.validate_resume(checkpoint, copy.deepcopy(spec)), 1)
        changed = copy.deepcopy(spec)
        changed["initialization_source"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Resume training settings"):
            trainer.validate_resume(checkpoint, changed)

    def test_classifier_checks_and_preserves_pretraining_source(self):
        source = {"type": "imagenet_mae", "sha256": "a" * 64}
        preprocessing = {"mode": "RGB", "image_size": 224, "mean": [0.1] * 3, "std": [0.2] * 3}
        info = {"mode": "pretraining", "run_name": "ivcm", "completed_epochs": 100,
                "global_step": 4500, "preprocessing": preprocessing, "initialization_source": source}
        encoder = {"checkpoint_type": "conlayer_mae_encoder", "format_version": 1,
                   "training_info": info}
        training = {"checkpoint_type": "conlayer_mae_training", "format_version": 1,
                    "completed_epochs": 100, "global_step": 4500,
                    "run_spec": {"mode": "pretraining", "run_name": "ivcm", "manifests": {},
                                 "raw_image_root": str(self.root), "initialization_source": copy.deepcopy(source)}}
        checked = classifier_trainer.validate_mae_context(encoder, training, {}, self.root, preprocessing, False)
        self.assertEqual(checked["initialization_source"], source)
        training["run_spec"]["initialization_source"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different pretraining initialization"):
            classifier_trainer.validate_mae_context(encoder, training, {}, self.root, preprocessing, False)
        # Older native exports had no initialization field; they remain usable.
        del info["initialization_source"]
        del training["run_spec"]["initialization_source"]
        classifier_trainer.validate_mae_context(encoder, training, {}, self.root, preprocessing, False)


@unittest.skipUnless(os.environ.get("CONLAYER_IMAGENET_MAE_CHECKPOINT"),
                     "Set CONLAYER_IMAGENET_MAE_CHECKPOINT on Jackpot for the real tensor checks")
class OfficialCheckpointTests(unittest.TestCase):
    def test_transfer_backward_and_native_classifier_export(self):
        import torch

        sys.path.insert(0, str(PROJECT_ROOT))
        from conlayer_models import build_mae, build_classifier, load_mae_encoder, load_imagenet_mae_encoder

        torch.set_num_threads(2)
        torch.manual_seed(42)
        path = Path(os.environ["CONLAYER_IMAGENET_MAE_CHECKPOINT"]).expanduser().resolve(strict=True)
        model = build_mae()
        decoder_before = {name: value.clone() for name, value in model.state_dict().items()
                          if not name.startswith("encoder.")}
        source = trainer.initialize_pretraining(model, {"initialization": "imagenet_mae",
                                                        "imagenet_mae_checkpoint": str(path)})
        self.assertEqual(source["loaded_parameter_keys"], 150)
        self.assertEqual(source["missing_keys"], [])
        self.assertEqual(source["unexpected_keys"], [])
        self.assertEqual(source["decoder_initialization"], "random")
        for name, value in decoder_before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
        del decoder_before
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        official = checkpoint["model"]
        self.assertTrue(torch.equal(model.encoder.conv_proj.weight, official["patch_embed.proj.weight"]))
        self.assertTrue(torch.equal(model.encoder.encoder.pos_embedding, official["pos_embed"]))
        self.assertTrue(torch.equal(model.encoder.encoder.layers[0].self_attention.in_proj_weight,
                                    official["blocks.0.attn.qkv.weight"]))
        self.assertFalse(model.encoder.encoder.pos_embedding.requires_grad)
        before = model.encoder.conv_proj.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        output = model(torch.randn(1, 3, 224, 224))
        self.assertEqual(tuple(output.prediction.shape), (1, 196, 768))
        self.assertEqual(int(output.mask.sum()), 147)
        self.assertTrue(torch.isfinite(output.loss).item())
        output.loss.backward()
        for parameter in (model.encoder.conv_proj.weight, model.decoder_pred.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.encoder.conv_proj.weight))
        model.zero_grad(set_to_none=True)
        del output, optimizer, before
        classifier = build_classifier("vit_b_16")
        head_before = classifier.head.weight.detach().clone()
        # Existing direct ImageNet MAE classification path must still work.
        load_imagenet_mae_encoder(classifier, checkpoint)
        self.assertTrue(torch.equal(head_before, classifier.head.weight))
        load_mae_encoder(classifier, model.encoder_checkpoint())
        for name, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, classifier.encoder.state_dict()[name]), name)
        self.assertTrue(torch.equal(head_before, classifier.head.weight))
        classifier.eval()
        with torch.inference_mode():
            logits = classifier(torch.randn(1, 3, 224, 224))
        self.assertEqual(tuple(logits.shape), (1, 4))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()
