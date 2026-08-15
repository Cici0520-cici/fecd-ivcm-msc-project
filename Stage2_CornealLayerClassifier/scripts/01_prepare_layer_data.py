import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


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


def ensure_columns(df, required, source_name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def absolute_image_path(raw_image_root, relative_path):
    return os.path.join(raw_image_root, str(relative_path))


def path_exists(raw_image_root, relative_path):
    return os.path.exists(absolute_image_path(raw_image_root, relative_path))


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage2 corneal layer manifests.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--check-files", action="store_true", help="Check whether image files exist")
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    train_cfg = config["training"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    output_dir = Path(paths["output_dir"])
    data_dir = output_dir / "data"
    manifest_dir = data_dir / "manifests"
    report_dir = output_dir / "reports"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    label_map = {int(k): v for k, v in config["layer_labels"].items()}
    raw_image_root = paths["raw_image_root"]

    print(f"Profile: {profile_name}")
    print("Loading deduped source-of-truth CSV...")
    df_deduped = pd.read_csv(paths["deduped_csv_path"])
    ensure_columns(df_deduped, ["image_path"], "deduped CSV")
    df_deduped = df_deduped.copy()
    df_deduped["filename"] = df_deduped["image_path"].apply(os.path.basename)

    duplicated_filenames = int(df_deduped["filename"].duplicated().sum())
    if duplicated_filenames:
        print(f"Warning: {duplicated_filenames} duplicated filenames found in deduped CSV.")
        df_deduped = df_deduped.drop_duplicates(subset=["filename"], keep="first")

    source_lookup = df_deduped[["filename", "image_path"]].rename(
        columns={"image_path": "source_image_path"}
    )

    print("Loading labeled batch CSV files...")
    labeled_frames = []
    for csv_path in paths["label_csv_files"]:
        df = pd.read_csv(csv_path)
        ensure_columns(df, ["image_path", "label_id"], csv_path)
        df["label_source_csv"] = csv_path
        labeled_frames.append(df)

    df_labels = pd.concat(labeled_frames, ignore_index=True)
    df_labels = df_labels.copy()
    df_labels["label_id"] = pd.to_numeric(df_labels["label_id"], errors="coerce")
    df_labels = df_labels.dropna(subset=["label_id"])
    df_labels["label_id"] = df_labels["label_id"].astype(int)
    df_labels["filename"] = df_labels["image_path"].apply(os.path.basename)

    df_layers = df_labels[df_labels["label_id"].isin(label_map.keys())].copy()
    df_layers["label_name"] = df_layers["label_id"].map(label_map)

    df_layers = df_layers.merge(source_lookup, on="filename", how="inner")
    df_layers["image_path"] = df_layers["source_image_path"]
    df_layers = df_layers.drop(columns=["source_image_path"])
    df_layers = df_layers.drop_duplicates(subset=["image_path", "label_id"])

    if df_layers.empty:
        raise RuntimeError("No Stage2 layer samples were found after filtering labels 0-3.")

    if args.check_files:
        print("Checking image file existence. This can take a little while...")
        df_layers["file_exists"] = df_layers["image_path"].apply(
            lambda p: path_exists(raw_image_root, p)
        )
        missing_count = int((~df_layers["file_exists"]).sum())
        if missing_count:
            missing_path = report_dir / "missing_layer_images.csv"
            df_layers.loc[~df_layers["file_exists"]].to_csv(missing_path, index=False)
            print(f"Warning: {missing_count} images are missing. Details: {missing_path}")
        df_layers = df_layers[df_layers["file_exists"]].drop(columns=["file_exists"])

    train_ratio = float(train_cfg["train_ratio"])
    val_ratio = float(train_cfg["val_ratio"])
    test_ratio = float(train_cfg["test_ratio"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_df, temp_df = train_test_split(
        df_layers,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=df_layers["label_name"],
    )
    val_size_within_temp = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_size_within_temp),
        random_state=seed,
        stratify=temp_df["label_name"],
    )

    cols = ["image_path", "filename", "label_id", "label_name", "label_source_csv"]
    split_frames = {
        "train": train_df[cols].reset_index(drop=True),
        "val": val_df[cols].reset_index(drop=True),
        "test": test_df[cols].reset_index(drop=True),
    }

    for split_name, split_df in split_frames.items():
        split_path = manifest_dir / f"{split_name}_layers.csv"
        split_df.to_csv(split_path, index=False)
        print(f"Saved {split_name}: {len(split_df)} rows -> {split_path}")

    all_paths = pd.concat(
        [df.assign(split=name) for name, df in split_frames.items()],
        ignore_index=True,
    )
    duplicate_split_paths = int(all_paths["image_path"].duplicated().sum())

    class_counts = pd.concat(
        [
            df["label_name"].value_counts().rename(name)
            for name, df in split_frames.items()
        ],
        axis=1,
    ).fillna(0).astype(int)
    class_counts.to_csv(report_dir / "stage2_layer_class_counts.csv")

    report = {
        "profile": profile_name,
        "total_layer_samples": int(len(df_layers)),
        "duplicated_filenames_in_deduped_csv": duplicated_filenames,
        "duplicate_image_paths_across_splits": duplicate_split_paths,
        "splits": {name: int(len(df)) for name, df in split_frames.items()},
        "class_counts": class_counts.to_dict(),
        "checked_files": bool(args.check_files),
    }
    with open(report_dir / "stage2_prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if duplicate_split_paths:
        raise RuntimeError("Duplicate image paths were found across train/val/test splits.")

    print("Stage2 manifest preparation complete.")


if __name__ == "__main__":
    main()
