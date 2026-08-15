import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def safe_name(value):
    text = str(value)
    keep = []
    for char in text:
        if char.isalnum() or char in ("-", "_", "."):
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep)


def zip_directory(source_dir, zip_path):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(source_dir))


def infer_source_path(row, raw_image_root):
    if "source_full_path" in row and pd.notna(row["source_full_path"]):
        return Path(str(row["source_full_path"]))
    if "image_path" not in row or pd.isna(row["image_path"]):
        raise ValueError("CSV input must contain image_path or source_full_path.")

    image_path = Path(str(row["image_path"]))
    if image_path.is_absolute():
        return image_path
    return Path(raw_image_root) / image_path


def collect_from_csv(input_csv, raw_image_root):
    df = pd.read_csv(input_csv)
    rows = []
    for i, row in df.reset_index(drop=True).iterrows():
        src = infer_source_path(row, raw_image_root)
        original_name = src.name
        stem = Path(original_name).stem
        suffix = Path(original_name).suffix or ".png"

        prefix = f"{i + 1:04d}"
        if "p_endothelium" in row and pd.notna(row["p_endothelium"]):
            score = f"{float(row['p_endothelium']):.3f}".replace(".", "p")
            dst_name = f"{prefix}_pEndo_{score}_{safe_name(stem)}{suffix}"
        else:
            dst_name = f"{prefix}_{safe_name(stem)}{suffix}"

        rows.append(
            {
                "source_path": src,
                "package_filename": dst_name,
                **row.to_dict(),
            }
        )
    return rows


def collect_from_dir(input_dir):
    input_dir = Path(input_dir)
    image_paths = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    rows = []
    for i, src in enumerate(image_paths):
        rows.append(
            {
                "source_path": src,
                "package_filename": f"{i + 1:04d}_{safe_name(src.name)}",
                "image_path": str(src),
            }
        )
    return rows


def write_readme(package_dir, package_name, labels, task_description):
    label_text = "\n".join(f"- {label}" for label in labels)
    readme = f"""Folder-based QC task: {package_name}

Task:
{task_description}

Instructions:
1. Open the folder named 00_images_to_sort.
2. Review each image.
3. Move each image into exactly one of the label folders:
{label_text}
4. After all images have been moved, zip the whole folder and send it back.

Please do not rename the image files.
"""
    (package_dir / "README_INSTRUCTIONS.txt").write_text(readme, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Prepare a folder-drag QC package for image-level review.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--input-csv", default=None, help="CSV containing image_path/source_full_path")
    parser.add_argument("--input-dir", default=None, help="Folder of images to package")
    parser.add_argument("--output-name", required=True, help="Output package name")
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Label folders to create, for example Endothelium Not_Endothelium Uncertain_or_Unusable",
    )
    parser.add_argument(
        "--task-description",
        default="Please classify each image by moving it into the most appropriate label folder.",
    )
    args = parser.parse_args()

    if bool(args.input_csv) == bool(args.input_dir):
        raise ValueError("Provide exactly one of --input-csv or --input-dir.")

    _, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    review_root = output_dir / "data" / "folder_qc_packages"
    package_dir = review_root / args.output_name
    images_dir = package_dir / "00_images_to_sort"

    if package_dir.exists():
        shutil.rmtree(package_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    for label in args.labels:
        label_dir = package_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        (label_dir / "MOVE_IMAGES_HERE.txt").write_text(
            f"Move images for label '{label}' into this folder.\n",
            encoding="utf-8",
        )

    if args.input_csv:
        rows = collect_from_csv(Path(args.input_csv), paths["raw_image_root"])
    else:
        rows = collect_from_dir(Path(args.input_dir))

    records = []
    missing = []
    for row in rows:
        src = Path(row["source_path"])
        dst = images_dir / row["package_filename"]
        record = dict(row)
        record["source_path"] = str(src)
        record["package_path"] = str(dst)
        record["file_found"] = src.exists()

        if src.exists():
            shutil.copy2(src, dst)
        else:
            missing.append(str(src))
        records.append(record)

    manifest_path = package_dir / "qc_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    write_readme(package_dir, args.output_name, args.labels, args.task_description)

    zip_path = review_root / f"{args.output_name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    zip_directory(package_dir, zip_path)

    print(f"Profile: {profile_name}")
    print(f"Package: {package_dir}")
    print(f"Images copied: {len(rows) - len(missing)}")
    print(f"Missing images: {len(missing)}")
    print(f"Manifest: {manifest_path}")
    print(f"Zip: {zip_path}")

    if missing:
        missing_path = package_dir / "missing_images.txt"
        missing_path.write_text("\n".join(missing), encoding="utf-8")
        raise RuntimeError(f"Some images were missing. See: {missing_path}")


if __name__ == "__main__":
    main()
