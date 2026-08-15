import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def safe_stem(value):
    text = str(value)
    keep = []
    for char in text:
        if char.isalnum() or char in ("-", "_", "."):
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep)


def make_export_filename(index, row):
    original_name = os.path.basename(str(row["image_path"]))
    stem = Path(original_name).stem
    suffix = Path(original_name).suffix or ".png"
    review_group = safe_stem(row.get("review_group", "review"))
    p_endothelium = row.get("p_endothelium", None)

    if pd.notna(p_endothelium):
        score = f"{float(p_endothelium):.3f}".replace(".", "p")
        return f"{index:04d}_{review_group}_pEndo_{score}_{safe_stem(stem)}{suffix}"

    return f"{index:04d}_{review_group}_{safe_stem(stem)}{suffix}"


def zip_directory(source_dir, zip_path):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(source_dir))


def main():
    parser = argparse.ArgumentParser(description="Export Stage2 review images into a folder and zip file.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument(
        "--input-csv",
        default=None,
        help="Review CSV to export. Defaults to data/predictions/stage2_endothelium_review_sample.csv",
    )
    parser.add_argument(
        "--output-name",
        default="stage2_endothelium_review_sample",
        help="Name for the output folder and zip file.",
    )
    parser.add_argument(
        "--include-all-columns",
        action="store_true",
        help="Keep all CSV columns in export_manifest.csv.",
    )
    parser.add_argument(
        "--review-group",
        default=None,
        help="Optional filter for the review_group column, for example high_conf_endothelium.",
    )
    args = parser.parse_args()

    _, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    raw_image_root = paths["raw_image_root"]

    input_csv = (
        Path(args.input_csv)
        if args.input_csv
        else output_dir / "data" / "predictions" / "stage2_endothelium_review_sample.csv"
    )
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    export_root = output_dir / "data" / "review_uploads" / args.output_name
    image_dir = export_root / "images"
    export_root.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    if "image_path" not in df.columns:
        raise ValueError("Input CSV must contain an 'image_path' column.")
    if args.review_group:
        if "review_group" not in df.columns:
            raise ValueError("--review-group was set, but the input CSV has no 'review_group' column.")
        df = df[df["review_group"] == args.review_group].copy()
        if df.empty:
            raise RuntimeError(f"No rows found with review_group == '{args.review_group}'.")

    records = []
    copied = 0
    missing = 0

    print(f"Profile: {profile_name}")
    print(f"Input CSV: {input_csv}")
    print(f"Images to export: {len(df)}")
    print(f"Destination: {image_dir}")

    for index, row in df.reset_index(drop=True).iterrows():
        rel_path = str(row["image_path"])
        src_path = Path(raw_image_root) / rel_path
        export_filename = make_export_filename(index + 1, row)
        dst_path = image_dir / export_filename

        record = row.to_dict() if args.include_all_columns else {
            "image_path": rel_path,
            "review_group": row.get("review_group", ""),
            "predicted_layer": row.get("predicted_layer", ""),
            "p_endothelium": row.get("p_endothelium", ""),
        }
        record.update(
            {
                "export_filename": export_filename,
                "source_full_path": str(src_path),
                "export_full_path": str(dst_path),
                "file_found": src_path.exists(),
            }
        )

        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            copied += 1
        else:
            missing += 1

        records.append(record)

    manifest_path = export_root / "export_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)

    zip_path = output_dir / "data" / "review_uploads" / f"{args.output_name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    zip_directory(image_dir, zip_path)

    print("Export complete.")
    print(f"Copied images: {copied}")
    print(f"Missing images: {missing}")
    print(f"Export manifest: {manifest_path}")
    print(f"Zip file: {zip_path}")

    if missing:
        print("Some images were missing. Check export_manifest.csv where file_found is False.")


if __name__ == "__main__":
    main()
