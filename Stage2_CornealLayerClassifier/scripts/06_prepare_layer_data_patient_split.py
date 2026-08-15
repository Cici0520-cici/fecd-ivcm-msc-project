import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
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


def ensure_columns(df, required, source_name):
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def normalize_columns(df):
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_layer_dataframe(paths, label_map, patient_column):
    df_deduped = normalize_columns(pd.read_csv(paths["deduped_csv_path"]))
    ensure_columns(df_deduped, ["image_path", patient_column], "deduped CSV")
    df_deduped["filename"] = df_deduped["image_path"].apply(os.path.basename)
    df_deduped = df_deduped.drop_duplicates(subset=["filename"], keep="first")

    source_cols = ["filename", "image_path", patient_column]
    if "image_laterality" in df_deduped.columns:
        source_cols.append("image_laterality")
    source_lookup = df_deduped[source_cols].rename(columns={"image_path": "source_image_path"})

    labeled_frames = []
    for csv_path in paths["label_csv_files"]:
        df = normalize_columns(pd.read_csv(csv_path))
        ensure_columns(df, ["image_path", "label_id"], csv_path)
        df["label_source_csv"] = csv_path
        labeled_frames.append(df)

    df_labels = pd.concat(labeled_frames, ignore_index=True)
    df_labels["label_id"] = pd.to_numeric(df_labels["label_id"], errors="coerce")
    df_labels = df_labels.dropna(subset=["label_id"])
    df_labels["label_id"] = df_labels["label_id"].astype(int)
    df_labels["filename"] = df_labels["image_path"].apply(os.path.basename)

    df_layers = df_labels[df_labels["label_id"].isin(label_map.keys())].copy()
    df_layers["label_name"] = df_layers["label_id"].map(label_map)
    df_layers = df_layers.merge(source_lookup, on="filename", how="inner")
    df_layers["image_path"] = df_layers["source_image_path"]
    df_layers = df_layers.drop(columns=["source_image_path"])
    df_layers = df_layers.dropna(subset=[patient_column])
    df_layers[patient_column] = df_layers[patient_column].astype(str)
    df_layers = df_layers.drop_duplicates(subset=["image_path", "label_id"])

    if df_layers.empty:
        raise RuntimeError("No Stage2 layer samples were found after filtering labels 0-3.")

    return df_layers


def score_assignment(current_counts, target_counts):
    score = 0.0
    for split_name in target_counts:
        target = target_counts[split_name]
        current = current_counts[split_name]
        score += float((((current - target) ** 2) / (target + 1.0)).sum())
    return score


def greedy_patient_split(df_layers, patient_column, class_names, ratios, seed):
    group_counts = (
        df_layers.groupby([patient_column, "label_name"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=class_names, fill_value=0)
    )
    group_counts["total"] = group_counts.sum(axis=1)

    rng = random.Random(seed)
    patient_ids = list(group_counts.index)
    rng.shuffle(patient_ids)
    patient_ids = sorted(patient_ids, key=lambda pid: int(group_counts.loc[pid, "total"]), reverse=True)

    overall = group_counts[class_names].sum()
    target_counts = {
        split_name: overall * ratio
        for split_name, ratio in ratios.items()
    }
    current_counts = {
        split_name: pd.Series(0.0, index=class_names)
        for split_name in ratios
    }
    assignments = {split_name: [] for split_name in ratios}

    for patient_id in patient_ids:
        patient_vector = group_counts.loc[patient_id, class_names].astype(float)
        best_split = None
        best_score = None

        for split_name in ratios:
            trial_counts = {name: counts.copy() for name, counts in current_counts.items()}
            trial_counts[split_name] = trial_counts[split_name] + patient_vector
            score = score_assignment(trial_counts, target_counts)

            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name

        assignments[best_split].append(patient_id)
        current_counts[best_split] = current_counts[best_split] + patient_vector

    return assignments


def split_dataframe(df_layers, patient_column, assignments):
    split_frames = {}
    for split_name, patient_ids in assignments.items():
        split_frames[split_name] = (
            df_layers[df_layers[patient_column].isin(patient_ids)]
            .copy()
            .reset_index(drop=True)
        )
    return split_frames


def validate_patient_overlap(split_frames, patient_column):
    split_patients = {
        split: set(df[patient_column].dropna().astype(str))
        for split, df in split_frames.items()
    }
    overlaps = {}
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlaps[f"{left}_vs_{right}"] = sorted(split_patients[left].intersection(split_patients[right]))
    return overlaps


def main():
    parser = argparse.ArgumentParser(description="Prepare Stage2 patient-level corneal layer manifests.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--patient-column", default="patient_id", help="Patient ID column in deduped metadata")
    parser.add_argument("--output-subdir", default="manifests_patient_level", help="Subfolder under data/")
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    train_cfg = config["training"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    label_map = {int(k): v for k, v in config["layer_labels"].items()}
    class_names = [label_map[i] for i in sorted(label_map)]
    output_dir = Path(paths["output_dir"])
    manifest_dir = output_dir / "data" / args.output_subdir
    report_dir = output_dir / "reports" / "patient_level"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"Profile: {profile_name}")
    print(f"Patient column: {args.patient_column}")
    print("Loading labelled layer data with patient metadata...")
    df_layers = load_layer_dataframe(paths, label_map, args.patient_column)

    ratios = {
        "train": float(train_cfg["train_ratio"]),
        "val": float(train_cfg["val_ratio"]),
        "test": float(train_cfg["test_ratio"]),
    }
    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    assignments = greedy_patient_split(df_layers, args.patient_column, class_names, ratios, seed)
    split_frames = split_dataframe(df_layers, args.patient_column, assignments)
    overlaps = validate_patient_overlap(split_frames, args.patient_column)
    overlap_counts = {key: len(value) for key, value in overlaps.items()}

    if any(overlap_counts.values()):
        raise RuntimeError(f"Patient overlap was found across splits: {overlap_counts}")

    base_cols = ["image_path", "filename", "label_id", "label_name", args.patient_column, "label_source_csv"]
    if "image_laterality" in df_layers.columns:
        base_cols.insert(5, "image_laterality")

    for split_name, split_df in split_frames.items():
        path = manifest_dir / f"{split_name}_layers.csv"
        split_df[base_cols].to_csv(path, index=False)
        print(
            f"Saved {split_name}: {len(split_df)} images, "
            f"{split_df[args.patient_column].nunique()} patients -> {path}"
        )

    class_counts = pd.concat(
        [
            df["label_name"].value_counts().reindex(class_names).fillna(0).astype(int).rename(split)
            for split, df in split_frames.items()
        ],
        axis=1,
    )
    patient_counts = pd.Series(
        {split: int(df[args.patient_column].nunique()) for split, df in split_frames.items()},
        name="unique_patients",
    )

    class_counts.to_csv(report_dir / "stage2_patient_level_class_counts.csv")
    patient_counts.to_csv(report_dir / "stage2_patient_level_patient_counts.csv")

    report = {
        "profile": profile_name,
        "patient_column": args.patient_column,
        "manifest_dir": str(manifest_dir),
        "total_images": int(len(df_layers)),
        "total_patients": int(df_layers[args.patient_column].nunique()),
        "splits": {
            split: {
                "images": int(len(df)),
                "patients": int(df[args.patient_column].nunique()),
            }
            for split, df in split_frames.items()
        },
        "class_counts": class_counts.to_dict(),
        "patient_overlap_counts": overlap_counts,
    }
    (report_dir / "stage2_patient_level_prepare_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("Patient-level manifest preparation complete.")
    print(f"Patient overlap counts: {overlap_counts}")
    print(f"Saved report: {report_dir / 'stage2_patient_level_prepare_report.json'}")


if __name__ == "__main__":
    main()
