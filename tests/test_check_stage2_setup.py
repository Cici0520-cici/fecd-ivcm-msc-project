import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


SCRIPT = (Path(__file__).resolve().parents[1] / "Stage2_CornealLayerClassifier"
          / "scripts" / "check_stage2_setup.py")
spec = importlib.util.spec_from_file_location("setup_checker", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
LABELS = {"0": "Epithelium", "1": "Nerve", "2": "Stroma", "3": "Endothelium"}
FIELDS = ("image_path", "label_id", "label_name", "patient_id")


class SetupCheckTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.images = self.root / "images"
        self.manifests = self.root / "manifests"
        self.images.mkdir()
        self.manifests.mkdir()
        self.rows = {}
        for index, split in enumerate(checker.SPLITS):
            Image.new("RGB", (12, 12), (index * 50, 100, 200)).save(self.images / f"{split}.png")
            self.rows[split] = [{
                "image_path": f"{split}.png", "label_id": "3",
                "label_name": "Endothelium", "patient_id": f"{index + 1:03}",
            }]
            self.write_split(split)

    def write_split(self, split, fields=FIELDS):
        path = self.manifests / f"{split}_layers.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows[split])
        return path

    def run_split_checks(self):
        report = checker.Report()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            checker.check_splits(self.manifests, self.images, LABELS, "patient_id", report)
        return report.failures, output.getvalue()

    def test_patient_ids_keep_leading_zeros(self):
        rows = checker.read_manifest(self.manifests / "train_layers.csv", LABELS)
        self.assertEqual(rows[0]["patient_id"], "001")

    def test_missing_columns_and_empty_manifests_fail(self):
        for fields, rows in ((FIELDS[:-1], self.rows["train"]), (FIELDS, [])):
            with self.subTest(fields=fields, rows=rows):
                self.rows["train"] = rows
                path = self.write_split("train", fields)
                with self.assertRaises(ValueError):
                    checker.read_manifest(path, LABELS)

    def test_invalid_records_fail(self):
        for field, value in (("patient_id", " "), ("image_path", ""),
                             ("label_id", "3.5"), ("label_id", "nan"),
                             ("label_name", "Stroma")):
            with self.subTest(field=field, value=value):
                row = dict(self.rows["val"][0])
                row[field] = value
                self.rows["train"] = [row]
                path = self.write_split("train")
                with self.assertRaises(ValueError):
                    checker.read_manifest(path, LABELS)

    def test_patient_overlap_is_reported(self):
        self.rows["val"][0]["patient_id"] = "001"
        self.write_split("val")
        failures, output = self.run_split_checks()
        self.assertGreater(failures, 0)
        self.assertIn("train/val: overlapping patients=1", output)

    def test_equivalent_image_paths_are_reported(self):
        self.rows["val"][0]["image_path"] = "./train.png"
        self.write_split("val")
        failures, output = self.run_split_checks()
        self.assertGreater(failures, 0)
        self.assertIn("train/val: overlapping image paths=1", output)

    def test_same_basename_in_different_directories_is_allowed(self):
        for split in checker.SPLITS:
            folder = self.images / split
            folder.mkdir()
            Image.new("RGB", (12, 12)).save(folder / "same.png")
            self.rows[split][0]["image_path"] = f"{split}/same.png"
            self.write_split(split)
        failures, _ = self.run_split_checks()
        self.assertEqual(failures, 0)

    def test_invalid_path_is_reported_without_aborting(self):
        # Inject NUL after serialization; some csv writers reject it themselves.
        path = self.manifests / "train_layers.csv"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("train.png", "invalid\x00.png"), encoding="utf-8")
        failures, output = self.run_split_checks()
        self.assertGreater(failures, 0)
        # A CSV reader may reject NUL before image-path validation can run.
        self.assertIn("[FAIL] train", output)
        self.assertIn("[PASS] val: decoded 1/1 images", output)
        self.assertIn("[PASS] test: decoded 1/1 images", output)

    def test_missing_and_truncated_images_fail(self):
        missing = self.images / "train.png"
        missing.unlink()
        failures, output = self.run_split_checks()
        self.assertGreater(failures, 0)
        self.assertIn("FileNotFoundError", output)

        path = self.images / "val.png"
        Image.effect_noise((128, 128), 100).convert("RGB").save(path)
        original = path.read_bytes()
        path.write_bytes(original[:len(original) // 2])
        with self.assertRaises(OSError):
            checker.decode_image(path)

    def test_original_output_and_symlink_are_rejected(self):
        reference = self.root / "reference"
        reference.mkdir()
        link = self.root / "alias"
        link.symlink_to(reference, target_is_directory=True)
        for output in (reference, reference / "new_run", link / "new_run"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                checker.check_output_dir(output, [reference])

    def test_unrelated_output_passes_without_being_created(self):
        output = self.root / "experiments" / "new_run"
        checker.check_output_dir(output, [self.images, self.manifests])
        self.assertFalse(output.exists())

    def test_absolute_image_path_matches_loader_behavior(self):
        path = self.images / "train.png"
        self.assertEqual(checker.image_path(Path("/unused/root"), str(path)), path.resolve())

    def test_help_works_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(SCRIPT), "--help"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--manifest-dir", result.stdout)

    def test_successful_cli_keeps_inputs_and_output_untouched(self):
        output_dir = self.root / "experiments"
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps({
            "active_profile": "linux", "layer_labels": LABELS,
            "profiles": {"linux": {
                "raw_image_root": str(self.images), "output_dir": str(output_dir),
            }},
        }), encoding="utf-8")
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()):
            result = checker.main([
                "--config", str(config_path), "--manifest-dir", str(self.manifests),
                "--reference-project", str(self.root / "reference"),
            ])
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(result, 0)
        self.assertEqual(before, after)
        self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()
