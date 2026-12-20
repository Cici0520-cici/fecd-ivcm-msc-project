"""Single-device MAE pretraining on an existing patient-level training split.

--manifest-dir and --run-name are mandatory. Validation/test CSVs are read only
to check split separation; their images and labels are never used for training.
The configured epoch budget can be overridden with --epochs; --smoke-test
runs at most two small batches. Formal runs retain configured milestones.
When pause_at_milestones is enabled, each invocation stops after the next
milestone is safely saved. Use the original command plus --resume to continue.
Resume restores the last completed epoch, not a partially completed epoch.
Future review milestones may be added on resume with unchanged training settings.
The original run_config.json is retained; resume changes are recorded in the
checkpoint and training_history.json.

Use --initialization imagenet_mae and --imagenet-mae-checkpoint for additional
IVCM MAE pretraining from the official ViT-Base encoder. The decoder starts
randomly. Resume restores this run's model/optimizer/RNG, without reloading the
original ImageNet file; its identity is retained in every checkpoint.

PyTorch imports are delayed so --help and metadata checks work without a local
ML installation. This script does not install packages or download weights.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path, PurePosixPath, PureWindowsPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.example.json"
SPLITS = ("train", "val", "test")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# Reviewed predecessor: only checkpoint/review bookkeeping changes in this
# revision; model construction, numerical training loop and LR/RNG are unchanged.
COMPATIBLE_REVIEW_TRAINERS = {
    "7c6af520aa3c6befbd067c80d9278b3ec047b2cd00ca8e06b458f85b44af1bc3",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--manifest-dir", type=Path, required=True,
                        help="Existing directory containing train/val/test_layers.csv.")
    parser.add_argument("--run-name", required=True, help="A new experiment directory name.")
    parser.add_argument("--initialization", choices=("random", "imagenet_mae"), default=None)
    parser.add_argument("--imagenet-mae-checkpoint", type=Path, default=None,
                        help="Official mae_pretrain_vit_base.pth; encoder only, decoder stays random.")
    parser.add_argument("--epochs", type=int, default=None, help="Explicit training budget.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda:0", help="One CUDA device, or cpu.")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="At most two batches; default batch size 2, workers 0, warmup 0.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume with identical training settings; future review milestones may be added.")
    return parser.parse_args(argv)


def load_settings(args):
    with args.config.open(encoding="utf-8-sig") as handle:
        config = json.load(handle)
    profile = args.profile or config.get("active_profile", "linux")
    if profile not in config.get("profiles", {}):
        raise ValueError(f"Unknown profile: {profile!r}.")
    paths = config["profiles"][profile]
    for key in ("raw_image_root", "output_dir"):
        if not isinstance(paths.get(key), str) or not paths[key].strip():
            raise ValueError(f"Profile must provide {key}.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        raise ValueError("run-name must be a single name using letters, digits, _, - or .")
    if args.smoke_test and (args.resume or args.epochs is not None):
        raise ValueError("smoke-test cannot be combined with resume or epochs.")

    settings = dict(config.get("mae_pretraining", {}))
    settings["initialization"] = args.initialization or settings.get("initialization", "random")
    initial_checkpoint = (args.imagenet_mae_checkpoint if args.imagenet_mae_checkpoint is not None
                          else settings.get("imagenet_mae_checkpoint"))
    if settings["initialization"] not in ("random", "imagenet_mae"):
        raise ValueError("MAE initialization must be random or imagenet_mae.")
    if settings["initialization"] == "imagenet_mae":
        if not initial_checkpoint:
            raise ValueError("ImageNet MAE initialization requires --imagenet-mae-checkpoint.")
        initial_checkpoint = Path(initial_checkpoint).expanduser().resolve()
        if not args.resume and not initial_checkpoint.is_file():
            raise FileNotFoundError(f"ImageNet MAE checkpoint not found: {initial_checkpoint}")
        settings["imagenet_mae_checkpoint"] = str(initial_checkpoint)
    else:
        if initial_checkpoint:
            raise ValueError("--imagenet-mae-checkpoint requires initialization=imagenet_mae.")
        settings["imagenet_mae_checkpoint"] = None
    for argument, key in ((args.epochs, "num_epochs"), (args.batch_size, "batch_size"),
                          (args.num_workers, "num_workers"), (args.warmup_epochs, "warmup_epochs")):
        if argument is not None:
            settings[key] = argument
    if args.smoke_test:
        settings.update(num_epochs=1, warmup_epochs=0, milestone_epochs=[], pause_at_milestones=False)
        settings["batch_size"] = args.batch_size if args.batch_size is not None else 2
        settings["num_workers"] = args.num_workers if args.num_workers is not None else 0
    if settings.get("num_epochs") is None:
        raise ValueError("Choose --epochs before training, or use --smoke-test for a short check.")
    for key in ("seed", "image_size", "batch_size", "num_workers", "num_epochs", "warmup_epochs"):
        value = settings.get(key)
        minimum = 0 if key in ("seed", "num_workers", "warmup_epochs") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"mae_pretraining.{key} must be an integer >= {minimum}.")
    if settings["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32 for NumPy seeding.")
    if settings["image_size"] % 16 or (settings["image_size"] // 16) ** 2 < 2:
        raise ValueError("image_size must be divisible by 16 and contain at least two patches.")
    if settings["initialization"] == "imagenet_mae" and settings["image_size"] != 224:
        raise ValueError("The official ImageNet MAE ViT-Base checkpoint requires image_size=224.")
    if settings["warmup_epochs"] >= settings["num_epochs"]:
        raise ValueError("warmup-epochs must be smaller than epochs; use 0 for a short pilot.")
    milestones = settings.get("milestone_epochs", [])
    if not isinstance(milestones, list) or any(
        type(epoch) is not int or not 0 < epoch <= settings["num_epochs"] for epoch in milestones
    ) or len(set(milestones)) != len(milestones):
        raise ValueError("milestone_epochs must be a list of unique positive epochs within the training budget.")
    settings["milestone_epochs"] = sorted(milestones)
    settings.setdefault("pause_at_milestones", False)
    if type(settings["pause_at_milestones"]) is not bool:
        raise ValueError("mae_pretraining.pause_at_milestones must be true or false.")
    for key in ("learning_rate", "weight_decay", "mask_ratio"):
        value = settings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"mae_pretraining.{key} must be a finite number.")
    if settings["learning_rate"] <= 0 or settings["weight_decay"] < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative.")
    patch_count = (settings["image_size"] // 16) ** 2
    if not 0 < settings["mask_ratio"] < 1 or not 0 < int(patch_count * (1 - settings["mask_ratio"])) < patch_count:
        raise ValueError("mask_ratio must leave both visible and removed patches.")
    if type(settings.get("amp")) is not bool:
        raise ValueError("mae_pretraining.amp must be true or false.")
    settings["amp"] = settings["amp"] and not args.no_amp
    return config, paths, profile, settings


def canonical_image_path(value):
    text = value.strip().replace("\\", "/")
    path = PurePosixPath(text)
    if (not text or str(path) == "." or path.is_absolute()
            or PureWindowsPath(text).drive or ".." in path.parts or "\x00" in text):
        raise ValueError(f"Expected a relative image path within raw_image_root, got {value!r}.")
    return str(path)


def read_manifests(manifest_dir):
    """Validate CSV metadata only; do not open or probe any source image."""
    frames, summaries = {}, {}
    for split in SPLITS:
        path = manifest_dir / f"{split}_layers.csv"
        # Parse the same bytes that are fingerprinted for subsequent resume checks.
        content = path.read_bytes()
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate column names in {path}.")
        if not {"image_path", "patient_id"}.issubset(columns):
            raise ValueError(f"{path} must contain image_path and patient_id columns.")
        rows, seen = [], set()
        for line_number, row in enumerate(reader, start=2):
            patient = (row.get("patient_id") or "").strip()
            image = canonical_image_path(row.get("image_path") or "")
            if not patient or patient.casefold() in ("nan", "none", "null"):
                raise ValueError(f"Empty patient_id in {path}, row {line_number}.")
            image_key = os.path.normcase(image)
            if image_key in seen:
                raise ValueError(f"Duplicate image_path in {path}, row {line_number}: {image}")
            seen.add(image_key)
            rows.append({"image_path": image, "patient_id": patient})
        if not rows:
            raise ValueError(f"Empty split: {path}.")
        frames[split] = rows
        summaries[split] = {
            "images": len(rows),
            "patients": len({row["patient_id"] for row in rows}),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    for left, right in combinations(SPLITS, 2):
        for column in ("patient_id", "image_path"):
            # Windows image paths are case-insensitive; Linux retains case.
            normalize = os.path.normcase if column == "image_path" else str
            overlap = {normalize(row[column]) for row in frames[left]} & {
                normalize(row[column]) for row in frames[right]
            }
            if overlap:
                raise ValueError(f"{left}/{right} overlap in {column}: {sorted(overlap)[:5]}")
    return frames["train"], summaries


class MAEImageDataset:
    """Map-style Dataset; only training image paths enter this object."""

    def __init__(self, rows, raw_image_root, transform):
        self.rows = rows
        self.raw_image_root = Path(raw_image_root).resolve()
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image

        path = self.raw_image_root / self.rows[index]["image_path"]
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(self.raw_image_root)
            with Image.open(resolved) as source:
                image = source.convert("RGB")
                image.load()
        except Exception as error:
            raise RuntimeError(f"Failed to decode training image within raw_image_root: {path}") from error
        return self.transform(image)


def learning_rate_at(progress, settings):
    """Direct LR (no implicit batch-size scaling), warmup then cosine to zero."""
    warmup, total = settings["warmup_epochs"], settings["num_epochs"]
    base = settings["learning_rate"]
    if warmup and progress < warmup:
        return base * progress / warmup
    fraction = min(1.0, max(0.0, (progress - warmup) / (total - warmup)))
    return base * 0.5 * (1.0 + math.cos(math.pi * fraction))


def stage_end_epoch(start_epoch, settings, mode):
    """Choose the next review point without changing the full LR schedule.

    A resume explicitly continues past milestones already completed, including
    one whose checkpoint was written just before an interrupted pause.
    """
    total = settings["num_epochs"]
    if mode == "pretraining" and settings["pause_at_milestones"]:
        return next((epoch for epoch in settings["milestone_epochs"] if start_epoch < epoch < total), total)
    return total


def checkpoint_status(completed_epochs, total_epochs, stage_target_epoch):
    if completed_epochs == total_epochs:
        return "training_complete"
    if completed_epochs == stage_target_epoch:
        return "paused_for_evaluation"
    return "checkpoint_saved"


def validate_run_directory(run_dir, resume):
    if resume:
        if run_dir.is_symlink() or not (run_dir / "checkpoints" / "latest_checkpoint.pth").is_file():
            raise ValueError("resume requires this run's existing latest_checkpoint.pth.")
    elif run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"Run already exists: {run_dir}. Choose a new name or explicitly resume.")


def write_json_atomic(data, path):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def save_torch_atomic(payload, path):
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def initialize_pretraining(model, settings, resume_checkpoint=None):
    """Transfer only a fresh run's encoder; resume never reads the source file."""
    if resume_checkpoint is not None:
        source = resume_checkpoint.get("run_spec", {}).get("initialization_source")
        if not isinstance(source, dict) or source.get("type") != settings["initialization"]:
            raise ValueError("Resume checkpoint initialization does not match the requested MAE experiment.")
        return copy.deepcopy(source)
    if settings["initialization"] == "random":
        return {"type": "random", "decoder_initialization": "random"}

    import torch
    from conlayer_models import load_imagenet_mae_encoder

    path = Path(settings["imagenet_mae_checkpoint"])
    # Hash and load the same open file; the source checkpoint is read-only.
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        handle.seek(0)
        checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
    report = load_imagenet_mae_encoder(model, checkpoint)
    return {"type": "imagenet_mae", "source": "facebookresearch/mae ViT-Base pre-trained checkpoint",
            "checkpoint": str(path), "sha256": digest.hexdigest(),
            "decoder_initialization": "random", **report}


def configure_logger(run_dir):
    logger = logging.getLogger("conlayer.mae_pretraining")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s UTC | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    formatter.converter = time.gmtime
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(run_dir / "reports" / "train.log", mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def preserve_milestone(run_dir, completed_epochs, global_step, run_spec, resume_events=()):
    """Publish an immutable encoder/training pair compatible with the classifier.

    The normal latest pair is authoritative. A milestone directory becomes
    visible under its final name only after both file copies have completed.
    Interrupted hidden staging directories are preserved rather than deleted.
    """
    if run_spec["mode"] != "pretraining" or completed_epochs not in run_spec["settings"]["milestone_epochs"]:
        return None
    target = run_dir / "milestones" / f"epoch_{completed_epochs:04d}"
    record = {"completed_epochs": completed_epochs, "global_step": global_step, "run_spec": run_spec}
    filenames = ("encoder.pth", "latest_checkpoint.pth")
    if target.exists() or target.is_symlink():
        marker = target / "milestone.json"
        # Keep a pre-extension snapshot byte-for-byte intact when resuming at
        # its boundary. Its original spec is part of the validated resume audit.
        accepted_records = [record] + [
            {"completed_epochs": completed_epochs, "global_step": global_step,
             "run_spec": event["previous_run_spec"]}
            for event in resume_events
            if event["completed_epochs"] == completed_epochs and event["global_step"] == global_step
        ]
        if (target.is_symlink() or not marker.is_file()
                or json.loads(marker.read_text(encoding="utf-8")) not in accepted_records
                or not all((target / "checkpoints" / name).is_file() for name in filenames)):
            raise FileExistsError(f"An incompatible or incomplete milestone already exists: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".epoch_{completed_epochs:04d}_", dir=target.parent))
    (staging / "checkpoints").mkdir()
    for name in filenames:
        shutil.copyfile(run_dir / "checkpoints" / name, staging / "checkpoints" / name)
    write_json_atomic(record, staging / "milestone.json")
    os.rename(staging, target)
    return target


def estimate_remaining_seconds(history, total_epochs, checkpoint_seconds):
    # Discard the first epoch's startup cost once more measurements exist.
    recent = history[1:] if len(history) > 1 else history
    seconds = [row["training_seconds"] for row in recent[-5:] if "training_seconds" in row]
    if not seconds:
        return None
    return max(0, total_epochs - len(history)) * (sum(seconds) / len(seconds) + checkpoint_seconds)


def format_duration(seconds):
    if seconds is None:
        return "not yet measured"
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h {(seconds % 3600) // 60}m {seconds % 60}s"


def seed_worker(worker_id):
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng(generator, device):
    import numpy as np
    import torch

    numpy_state = np.random.get_state()
    # Basic Python types / tensors remain loadable with weights_only=True.
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                  int(numpy_state[3]), float(numpy_state[4])],
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, generator, device):
    import numpy as np
    import torch

    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
                         numpy_state[2], numpy_state[3], numpy_state[4]))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def git_provenance():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def compatible_review_extension(previous, current, completed_epochs):
    """Allow future milestone additions, never a change to the training task.

    Trainer-source changes are accepted only from the explicitly reviewed
    predecessor above. All other spec fields, including model source, numerical
    settings, data fingerprints, runtime and pause policy, must still match.
    """
    if previous.get("mode") != "pretraining" or current.get("mode") != "pretraining":
        return False
    if any(not isinstance(spec.get(key), dict)
           for spec in (previous, current) for key in ("settings", "source_sha256")):
        return False
    before, after = copy.deepcopy(previous), copy.deepcopy(current)
    old_settings, new_settings = before.get("settings", {}), after.get("settings", {})
    old_milestones = old_settings.pop("milestone_epochs", None)
    new_milestones = new_settings.pop("milestone_epochs", None)
    if any(not isinstance(values, list) or any(type(epoch) is not int for epoch in values)
           or len(set(values)) != len(values) for values in (old_milestones, new_milestones)):
        return False
    old_points, new_points = set(old_milestones), set(new_milestones)
    total = new_settings.get("num_epochs", 0)
    if (type(total) is not int or total <= 0 or not old_points.issubset(new_points)
            or any(not 0 < epoch <= total for epoch in new_points)
            or any(epoch <= completed_epochs for epoch in new_points - old_points)):
        return False
    old_sources, new_sources = before.get("source_sha256", {}), after.get("source_sha256", {})
    old_trainer, new_trainer = old_sources.get("trainer"), new_sources.get("trainer")
    if not isinstance(old_trainer, str) or not isinstance(new_trainer, str):
        return False
    if old_trainer != new_trainer and old_trainer not in COMPATIBLE_REVIEW_TRAINERS:
        return False
    old_sources["trainer"] = new_trainer
    return before == after


def validate_resume(checkpoint, run_spec):
    if checkpoint.get("checkpoint_type") != "conlayer_mae_training" or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a native MAE training checkpoint (format_version=1).")
    completed = checkpoint.get("completed_epochs")
    if type(completed) is not int or not 0 < completed <= run_spec["settings"]["num_epochs"]:
        raise ValueError("Invalid completed_epochs in checkpoint.")
    if len(checkpoint.get("history", [])) != completed:
        raise ValueError("Checkpoint history does not match completed_epochs.")
    for key in ("model_state_dict", "optimizer_state_dict", "scaler_state_dict", "rng_state", "global_step"):
        if key not in checkpoint:
            raise ValueError(f"Incomplete training checkpoint: missing {key}.")
    previous = checkpoint.get("run_spec")
    if (not isinstance(previous, dict)
            or (previous != run_spec and not compatible_review_extension(previous, run_spec, completed))):
        raise ValueError("Resume training settings, data, runtime or source changed, or review milestones were "
                         "removed/added in the past. Keep the original training setup; only future review "
                         "additions and a reviewed compatible trainer update are allowed.")
    events = checkpoint.get("resume_events", [])
    if not isinstance(events, list) or any(
        not isinstance(event, dict) or not {"completed_epochs", "global_step", "previous_run_spec"}.issubset(event)
        or type(event["completed_epochs"]) is not int or not 0 < event["completed_epochs"] <= completed
        or type(event["global_step"]) is not int or event["global_step"] <= 0
        or not isinstance(event["previous_run_spec"], dict)
        for event in events
    ):
        raise ValueError("Invalid resume_events in checkpoint.")
    return completed


def main(argv=None):
    args = parse_args(argv)
    config, paths, profile, settings = load_settings(args)
    manifest_dir = args.manifest_dir.expanduser().resolve()
    train_rows, manifest_summary = read_manifests(manifest_dir)
    raw_root = Path(paths["raw_image_root"]).expanduser().resolve()
    run_dir = Path(paths["output_dir"]).expanduser().resolve() / "pretraining" / args.run_name
    validate_run_directory(run_dir, args.resume)
    if not raw_root.is_dir():
        raise ValueError(f"raw_image_root does not exist: {raw_root}")

    import numpy as np
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from torchvision import transforms

    # Numbered entry points live in scripts; reusable model code lives in Stage2.
    sys.path.insert(0, str(PROJECT_ROOT))
    from conlayer_models import build_mae

    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("This entry supports one CUDA device or cpu.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the Jackpot environment or explicitly choose --device cpu.")
        device = torch.device("cuda", device.index if device.index is not None else 0)
        if device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {device}")
    settings["amp"] = settings["amp"] and device.type == "cuda"
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    generator = torch.Generator().manual_seed(settings["seed"])

    preprocessing = {
        "mode": "RGB", "image_size": settings["image_size"],
        "resize": "bilinear", "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5, "rotation_degrees": 10,
        "mean": list(MEAN), "std": list(STD),
    }
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(run_dir / "checkpoints" / "latest_checkpoint.pth",
                                map_location="cpu", weights_only=True)
    # Build first, then transfer: the constructor must never overwrite loaded
    # weights or reset the official position embeddings to native positions.
    model = build_mae(image_size=settings["image_size"], mask_ratio=settings["mask_ratio"])
    initialization_source = initialize_pretraining(model, settings, checkpoint)
    run_spec = {
        "run_name": args.run_name, "mode": "smoke" if args.smoke_test else "pretraining",
        "profile": profile, "raw_image_root": str(raw_root), "manifest_dir": str(manifest_dir),
        "settings": settings, "manifests": manifest_summary, "preprocessing": preprocessing,
        "initialization_source": initialization_source,
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.95], "lr_scaling": "none",
                      "weight_decay_excludes": "bias_and_1d_parameters"},
        "schedule": "per_batch_linear_warmup_then_cosine", "device": str(device),
        "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__)},
        "source_sha256": {
            "trainer": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "models": hashlib.sha256((PROJECT_ROOT / "conlayer_models.py").read_bytes()).hexdigest(),
        },
    }
    provenance = git_provenance()
    start_epoch = 0
    resume_events = []
    if args.resume:
        start_epoch = validate_resume(checkpoint, run_spec)
        resume_events = copy.deepcopy(checkpoint.get("resume_events", []))
        if checkpoint["run_spec"] != run_spec:
            resume_events.append({
                "completed_epochs": start_epoch, "global_step": checkpoint["global_step"],
                "previous_run_spec": copy.deepcopy(checkpoint["run_spec"]),
                "updated_run_spec": copy.deepcopy(run_spec),
                "reason": "compatible_review_plan_update",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            })

    transform = transforms.Compose([
        transforms.Resize((settings["image_size"], settings["image_size"])),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=10), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    selected_rows = train_rows[:2 * settings["batch_size"]] if args.smoke_test else train_rows
    dataset = MAEImageDataset(selected_rows, raw_root, transform)
    dataloader = DataLoader(
        dataset, batch_size=settings["batch_size"], shuffle=True,
        num_workers=settings["num_workers"], pin_memory=device.type == "cuda",
        drop_last=False, worker_init_fn=seed_worker, generator=generator, persistent_workers=False,
    )
    model = model.to(device)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": settings["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=settings["learning_rate"], betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"])
    global_step, history = 0, []
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        global_step, history = checkpoint["global_step"], checkpoint["history"]
        restore_rng(checkpoint["rng_state"], generator, device)
        del checkpoint

    if not args.resume:
        # Atomic directory creation prevents accidentally starting over an existing run.
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "checkpoints").mkdir()
        (run_dir / "reports").mkdir()
        write_json_atomic({"run_spec": run_spec, "provenance": provenance,
                           "config": config}, run_dir / "reports" / "run_config.json")

    logger = configure_logger(run_dir)
    stage_target_epoch = stage_end_epoch(start_epoch, settings, run_spec["mode"])
    logger.info(f"Mode: {run_spec['mode']}; device: {device}; AMP: {settings['amp']}")
    logger.info(f"Encoder initialization: {initialization_source}")
    logger.info(f"Manifest counts (images/patients): {manifest_summary}")
    logger.info(f"Training images in this run: {len(dataset)}; labels ignored")
    logger.info(f"Output: {run_dir}; completed epochs: {start_epoch}")
    logger.info(f"Direct learning rate: {settings['learning_rate']}; no batch-size scaling")
    logger.info(f"Epoch budget: {settings['num_epochs']}; batch size: {settings['batch_size']}; "
                f"milestones: {settings['milestone_epochs']}")
    logger.info(f"This invocation ends after completed epoch {stage_target_epoch}/{settings['num_epochs']}; "
                f"pause for evaluation: {stage_target_epoch < settings['num_epochs']}")
    if args.resume and resume_events and resume_events[-1]["completed_epochs"] == start_epoch:
        previous_points = resume_events[-1]["previous_run_spec"]["settings"]["milestone_epochs"]
        logger.info(f"Compatible review plan: {previous_points} -> {settings['milestone_epochs']}; "
                    "original numerical training settings and completed history retained")

    def save_epoch(completed_epochs):
        save_started = time.perf_counter()
        training_info = {
            "run_name": args.run_name, "mode": run_spec["mode"],
            "completed_epochs": completed_epochs, "global_step": global_step,
            "preprocessing": preprocessing, "provenance": provenance,
            "initialization_source": initialization_source,
            "resume_events": resume_events,
        }
        encoder_payload = model.encoder_checkpoint()
        encoder_payload["training_info"] = training_info
        save_torch_atomic(encoder_payload, run_dir / "checkpoints" / "encoder.pth")
        payload = {
            "checkpoint_type": "conlayer_mae_training", "format_version": 1,
            "run_spec": run_spec, "completed_epochs": completed_epochs,
            "global_step": global_step, "history": history, "provenance": provenance,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(), "rng_state": capture_rng(generator, device),
            "resume_events": resume_events,
        }
        # latest is authoritative if interruption occurs between the two file replacements.
        save_torch_atomic(payload, run_dir / "checkpoints" / "latest_checkpoint.pth")
        checkpoint_seconds = time.perf_counter() - save_started
        milestone_started = time.perf_counter()
        milestone = preserve_milestone(run_dir, completed_epochs, global_step, run_spec, resume_events)
        milestone_seconds = time.perf_counter() - milestone_started
        if milestone is not None:
            logger.info(f"Milestone retained: {milestone}")
        remaining = estimate_remaining_seconds(history, settings["num_epochs"], checkpoint_seconds)
        stage_remaining = estimate_remaining_seconds(history, stage_target_epoch, checkpoint_seconds)
        progress = {
            "mode": run_spec["mode"], "completed_epochs": completed_epochs,
            "total_epochs": settings["num_epochs"], "global_step": global_step, "history": history,
            "stage_target_epoch": stage_target_epoch,
            "active_milestone_epochs": settings["milestone_epochs"], "resume_events": resume_events,
            "initialization_source": initialization_source,
            "last_epoch_training_seconds": history[-1].get("training_seconds"),
            "last_checkpoint_seconds": checkpoint_seconds, "last_milestone_seconds": milestone_seconds,
            "estimated_remaining_seconds": remaining, "estimated_remaining": format_duration(remaining),
            "estimated_seconds_to_stage_end": stage_remaining,
            "estimated_time_to_stage_end": format_duration(stage_remaining),
            "checkpoint_status": checkpoint_status(completed_epochs, settings["num_epochs"], stage_target_epoch),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(progress, run_dir / "reports" / "training_history.json")
        return progress

    if args.resume:
        # Restore the exported encoder and any missing milestone from authoritative
        # latest state, including a crash between last epoch's file replacements.
        save_epoch(start_epoch)
        logger.info(f"Restored completed epoch {start_epoch}; continuing from its saved state")

    for epoch in range(start_epoch, stage_target_epoch):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum, image_count = 0.0, 0
        for batch_index, images in enumerate(dataloader):
            lr = learning_rate_at(epoch + batch_index / len(dataloader), settings)
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = images.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=settings["amp"]):
                output = model(images)
                loss = output.loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_index + 1}.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = images.shape[0]
            loss_sum += loss.detach().item() * batch_size
            image_count += batch_size
            global_step += 1
            if batch_index == 0 or (batch_index + 1) % 20 == 0:
                logger.info(f"Epoch {epoch + 1}/{settings['num_epochs']} batch {batch_index + 1}/{len(dataloader)} "
                            f"loss={loss.item():.6f} lr={lr:.8g}")
        history.append({"epoch": epoch + 1, "mode": run_spec["mode"], "images": image_count,
                        "batches": len(dataloader), "mean_loss": loss_sum / image_count,
                        "last_learning_rate": lr, "training_seconds": time.perf_counter() - epoch_started})
        progress = save_epoch(epoch + 1)
        logger.info(f"Saved completed epoch {epoch + 1}; mean loss={loss_sum / image_count:.6f}; "
                    f"epoch incl. save={format_duration(time.perf_counter() - epoch_started)}; "
                    f"estimated to stage end={progress['estimated_time_to_stage_end']}; "
                    f"estimated to full budget={progress['estimated_remaining']}")

    if stage_target_epoch < settings["num_epochs"]:
        logger.info(f"Paused for evaluation after completed epoch {stage_target_epoch}/{settings['num_epochs']}. "
                    "Checkpoints and milestone are saved; the training process is exiting normally. "
                    "After evaluation, use the original command plus --resume to continue.")
        return
    logger.info(f"Finished {run_spec['mode']} run. Encoder: {run_dir / 'checkpoints' / 'encoder.pth'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.getLogger("conlayer.mae_pretraining").warning(
            "Interrupted. Resume, if needed, from the latest completed epoch with the original settings.")
        raise
    except Exception:
        logging.getLogger("conlayer.mae_pretraining").exception("MAE pretraining failed")
        raise
