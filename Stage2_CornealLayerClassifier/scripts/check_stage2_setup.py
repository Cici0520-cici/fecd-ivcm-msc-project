"""Check Stage 2 inputs."""

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter


sys.dont_write_bytecode = True
STAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STAGE_ROOT.parent
SPLITS = ("train", "val", "test")


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, passed, message):
        self.failures += not passed
        print(f"[{'PASS' if passed else 'FAIL'}] {message}", flush=True)


def image_path(image_root, value):
    # Match the training/inference loader, including absolute manifest paths.
    return Path(os.path.join(str(image_root), value)).resolve()


def read_manifest(path, labels, patient_column="patient_id"):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = {"image_path", "label_id", "label_name", patient_column}
        if len(fields) != len(set(fields)):
            raise ValueError("CSV contains duplicate column names")
        if not required.issubset(fields):
            raise ValueError(f"Missing columns: {', '.join(sorted(required - set(fields)))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest has no records")

    for index, row in enumerate(rows, 1):
        patient = (row.get(patient_column) or "").strip()
        if patient.lower() in {"", "nan", "none", "null", "<na>"}:
            raise ValueError(f"Record {index}: missing patient ID")
        if not (row.get("image_path") or "").strip():
            raise ValueError(f"Record {index}: missing image path")
        try:
            label_number = float(row["label_id"])
            if not math.isfinite(label_number) or not label_number.is_integer():
                raise ValueError
            label_id = str(int(label_number))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Record {index}: invalid label ID") from None
        if label_id not in labels or row.get("label_name") != labels[label_id]:
            raise ValueError(f"Record {index}: label ID/name does not match the configuration")
    return rows


def check_output_dir(output, protected_roots):
    output = output.resolve()
    for root in protected_roots:
        root = root.resolve()
        if output == root or root in output.parents:
            raise ValueError(f"Output is inside an input/reference directory: {root}")
    ancestor = output
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError("The existing output directory/parent is not accessible for writing")


def decode_image(path):
    from PIL import Image

    with Image.open(path) as image:
        image.convert("RGB").load()


def show_environment():
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    for package in ("torch", "torchvision", "pandas", "numpy", "Pillow", "scikit-learn", "tqdm"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        print(f"Installed package: {package}={version}")
    for arguments in (("branch", "--show-current"), ("rev-parse", "HEAD")):
        try:
            result = subprocess.run(
                ["git", "-C", str(REPO_ROOT), *arguments],
                check=True, capture_output=True, text=True,
            )
            print(f"Git {' '.join(arguments)}: {result.stdout.strip()}")
        except (OSError, subprocess.CalledProcessError):
            print("Git version information is unavailable")


def check_splits(manifest_dir, image_root, labels, patient_column, report):
    frames = {}
    patients = {}
    images = {}
    for split in SPLITS:
        manifest = manifest_dir / f"{split}_layers.csv"
        try:
            rows = read_manifest(manifest, labels, patient_column)
            fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
        except (OSError, ValueError, csv.Error) as error:
            report.check(False, f"{split} manifest: {error}")
            continue
        frames[split] = rows
        patients[split] = {row[patient_column].strip() for row in rows}
        paths = []
        failures = []
        for index, row in enumerate(rows, 1):
            try:
                paths.append((index, image_path(image_root, row["image_path"])))
            except (OSError, ValueError, RuntimeError) as error:
                failures.append((index, type(error).__name__))
        images[split] = {path for _, path in paths}
        counts = dict(sorted(Counter(row["label_name"] for row in rows).items()))
        print(f"{split}: images={len(rows)}, patients={len(patients[split])}, classes={counts}")
        print(f"{split} manifest SHA256: {fingerprint}")
        report.check(len(paths) == len(images[split]), f"{split}: no repeated image paths")

        for index, path in paths:
            try:
                decode_image(path)
            except Exception as error:
                failures.append((index, type(error).__name__))
        report.check(not failures, f"{split}: decoded {len(rows) - len(failures)}/{len(rows)} images")
        for index, reason in failures[:5]:
            print(f"  Failed record {index}: {reason}")

    for left, right in itertools.combinations(SPLITS, 2):
        if left not in frames or right not in frames:
            continue
        patient_overlap = len(patients[left] & patients[right])
        image_overlap = len(images[left] & images[right])
        report.check(patient_overlap == 0, f"{left}/{right}: overlapping patients={patient_overlap}")
        report.check(image_overlap == 0, f"{left}/{right}: overlapping image paths={image_overlap}")
    return frames


def check_model(config_path, profile, config, paths, frames, checkpoint_path, samples, require_cuda):
    source = STAGE_ROOT / "scripts" / "03_run_endothelium_inference.py"
    spec = importlib.util.spec_from_file_location("stage2_inference_check", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_config(config_path, profile)
    print(f"Inference implementation: {source}")

    checkpoint = module.torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    expected = {name: int(index) for index, name in config["layer_labels"].items()}
    if checkpoint["class_to_idx"] != expected:
        raise ValueError("Checkpoint class mapping differs from the configuration")
    if require_cuda and not module.torch.cuda.is_available():
        raise ValueError("CUDA is required but unavailable")
    device = module.torch.device("cuda" if module.torch.cuda.is_available() else "cpu")
    print(f"Model device: {device}")
    if device.type == "cuda":
        print(f"GPU: {module.torch.cuda.get_device_name(0)}")

    model = module.build_model(len(expected))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()
    size = int(checkpoint.get("image_size", config["training"]["image_size"]))
    transform = module.transforms.Compose([
        module.transforms.Resize((size, size)),
        module.transforms.ToTensor(),
        module.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    for split in SPLITS:
        subset = module.pd.DataFrame(frames[split][:samples])
        dataset = module.InferenceDataset(subset, paths["raw_image_root"], transform)
        batch = module.torch.stack([dataset[index][0] for index in range(len(dataset))])
        with module.torch.inference_mode():
            output = model(batch.to(device))
        if tuple(output.shape) != (len(dataset), len(expected)):
            raise ValueError(f"{split}: unexpected model output shape")
        if not module.torch.isfinite(output).all().item():
            raise ValueError(f"{split}: model output contains non-finite values")
        print(f"{split}: inference passed for {len(dataset)} images; no accuracy evaluation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE_ROOT / "config.json")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--manifest-dir", type=Path, required=True,
                        help="Existing patient-level split directory; independent of output_dir")
    parser.add_argument("--patient-column", default="patient_id")
    parser.add_argument("--reference-project", type=Path, default=Path("/home/schen/FECD_Project"),
                        help="Original project directory that must not receive new outputs")
    parser.add_argument("--checkpoint", type=Path,
                        help="Optionally load an existing checkpoint and run a few predictions")
    parser.add_argument("--samples", type=int, default=5, help="Inference samples per split (default: 5)")
    parser.add_argument("--require-cuda", action="store_true", help="Require a GPU for the optional model check")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.require_cuda and args.checkpoint is None:
        parser.error("--require-cuda requires --checkpoint")

    print(f"Setup checker: {Path(__file__).resolve()}")
    show_environment()
    report = Report()
    try:
        with args.config.open(encoding="utf-8-sig") as handle:
            config = json.load(handle)
        profile = args.profile or config.get("active_profile", "linux")
        paths = config["profiles"][profile]
        labels = config["layer_labels"]
        if (not isinstance(labels, dict)
                or set(labels) != {"0", "1", "2", "3"}
                or not all(isinstance(name, str) and name.strip() for name in labels.values())
                or len(set(labels.values())) != 4):
            raise ValueError("Expected four distinct classes with IDs 0, 1, 2, 3")
        image_root = Path(paths["raw_image_root"])
        output = Path(paths["output_dir"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        report.check(False, f"Configuration: {error}")
        return 1
    print(f"Config: {args.config.resolve()} (profile: {profile})")
    print(f"Image root: {image_root}")
    print(f"Manifest directory: {args.manifest_dir.resolve()}")
    print(f"Planned experiment output: {output}")
    report.check(image_root.is_dir(), "Image root exists")
    try:
        protected = [args.reference_project, image_root, args.manifest_dir]
        if args.checkpoint:
            protected.append(args.checkpoint.parent)
        check_output_dir(output, protected)
        report.check(True, "Output is separate from reference inputs; existing parent has write permission")
    except (OSError, ValueError, RuntimeError) as error:
        report.check(False, f"Output directory: {error}")

    try:
        import PIL.Image
    except ImportError:
        report.check(False, "Pillow is required to check image decoding")
        return 1
    frames = check_splits(args.manifest_dir, image_root, labels, args.patient_column, report)
    if args.checkpoint and report.failures == 0:
        try:
            check_model(args.config, profile, config, paths, frames, args.checkpoint,
                        args.samples, args.require_cuda)
            report.check(True, "Existing checkpoint loaded and sample predictions completed")
        except Exception as error:
            report.check(False, f"Model check: {type(error).__name__}: {error}")
    elif args.checkpoint:
        print("Model check skipped because input/configuration checks failed")
    else:
        print("Model loading and inference were not requested (use --checkpoint)")
    if report.failures:
        print(f"Setup check failed: {report.failures} failed checks")
        return 1
    print("Setup checks passed. Training and classification accuracy have not been evaluated.")
    print("Original batch-label CSVs are only needed if you rebuild the existing manifests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
