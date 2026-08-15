import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

PATIENT_COLUMN_CANDIDATES = [
    "patient_id",
    "patient",
    "subject_id",
    "subject",
    "participant_id",
    "participant",
    "person_id",
    "person",
    "pat_id",
    "pid",
    "anon_id",
    "anonymous_id",
    "study_id",
    "study_subject_id",
    "record_id",
]

EYE_COLUMN_CANDIDATES = [
    "eye",
    "laterality",
    "side",
    "eye_side",
    "image_laterality",
]


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def normalize_columns(df):
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def find_column(df, candidates, user_column=None):
    if user_column:
        if user_column not in df.columns:
            raise ValueError(f"Column '{user_column}' was not found. Available columns: {list(df.columns)}")
        return user_column

    lower_to_original = {col.lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]
    return None


def merge_metadata(images_df, metadata_df):
    if "image_path" not in images_df.columns:
        raise ValueError("Input image CSV must contain an 'image_path' column.")
    if "image_path" not in metadata_df.columns:
        raise ValueError("Metadata CSV must contain an 'image_path' column.")

    metadata_cols = [
        col for col in metadata_df.columns
        if col != "image_path" and col not in images_df.columns
    ]
    if not metadata_cols:
        return images_df.copy()
    return images_df.merge(metadata_df[["image_path"] + metadata_cols], on="image_path", how="left")


def summarize_distribution(df, patient_col, eye_col=None):
    total_images = int(len(df))
    missing_patient = int(df[patient_col].isna().sum())
    patient_counts = (
        df.dropna(subset=[patient_col])
        .groupby(patient_col)
        .size()
        .sort_values(ascending=False)
        .rename("image_count")
        .reset_index()
    )

    summary = {
        "total_images": total_images,
        "patient_column": patient_col,
        "unique_patients": int(patient_counts[patient_col].nunique()),
        "missing_patient_id_rows": missing_patient,
        "min_images_per_patient": int(patient_counts["image_count"].min()) if len(patient_counts) else 0,
        "median_images_per_patient": float(patient_counts["image_count"].median()) if len(patient_counts) else 0.0,
        "mean_images_per_patient": float(patient_counts["image_count"].mean()) if len(patient_counts) else 0.0,
        "max_images_per_patient": int(patient_counts["image_count"].max()) if len(patient_counts) else 0,
        "top_10_patients": patient_counts.head(10).to_dict(orient="records"),
    }

    if eye_col and eye_col in df.columns:
        patient_eye = (
            df.dropna(subset=[patient_col])
            .assign(patient_eye=lambda x: x[patient_col].astype(str) + "_" + x[eye_col].astype(str))
        )
        summary["eye_column"] = eye_col
        summary["unique_patient_eye_units"] = int(patient_eye["patient_eye"].nunique())

    return summary, patient_counts


def analyze_split_overlap(manifest_dir, metadata_df, patient_col):
    split_patients = {}
    split_counts = {}

    for split in ["train", "val", "test"]:
        path = manifest_dir / f"{split}_layers.csv"
        if not path.exists():
            continue
        split_df = normalize_columns(pd.read_csv(path))
        merged = merge_metadata(split_df, metadata_df)
        split_patients[split] = set(merged[patient_col].dropna().astype(str))
        split_counts[split] = {
            "images": int(len(merged)),
            "patients": int(len(split_patients[split])),
        }

    overlaps = {}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in pairs:
        if left in split_patients and right in split_patients:
            overlaps[f"{left}_vs_{right}"] = sorted(split_patients[left].intersection(split_patients[right]))

    return {
        "split_counts": split_counts,
        "overlap_counts": {key: len(value) for key, value in overlaps.items()},
        "overlap_patients": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze patient distribution for Stage2 outputs.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument(
        "--input-csv",
        default=None,
        help="CSV to analyze. Defaults to data/predictions/stage2_endothelium_high_conf.csv",
    )
    parser.add_argument("--patient-column", default=None, help="Explicit patient ID column in metadata CSV")
    parser.add_argument("--eye-column", default=None, help="Explicit eye/laterality column in metadata CSV")
    args = parser.parse_args()

    _, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    input_csv = (
        Path(args.input_csv)
        if args.input_csv
        else output_dir / "data" / "predictions" / "stage2_endothelium_high_conf.csv"
    )

    images_df = normalize_columns(pd.read_csv(input_csv))
    metadata_df = normalize_columns(pd.read_csv(paths["deduped_csv_path"]))

    patient_col = find_column(metadata_df, PATIENT_COLUMN_CANDIDATES, args.patient_column)
    eye_col = find_column(metadata_df, EYE_COLUMN_CANDIDATES, args.eye_column)

    if not patient_col:
        columns_path = report_dir / "metadata_columns_for_patient_id_check.txt"
        columns_path.write_text("\n".join(metadata_df.columns), encoding="utf-8")
        print("Could not auto-detect a patient ID column.")
        print(f"Metadata columns were saved to: {columns_path}")
        print("Re-run with: --patient-column YOUR_COLUMN_NAME")
        return

    merged = merge_metadata(images_df, metadata_df)
    summary, patient_counts = summarize_distribution(merged, patient_col, eye_col)
    split_overlap = analyze_split_overlap(output_dir / "data" / "manifests", metadata_df, patient_col)

    report = {
        "profile": profile_name,
        "input_csv": str(input_csv),
        "distribution": summary,
        "stage2_split_patient_overlap": split_overlap,
        "note": "If patient overlap exists across train/val/test, the current accuracy is image-level, not patient-level.",
    }

    summary_path = report_dir / "stage2_high_conf_endothelium_patient_distribution.json"
    counts_path = report_dir / "stage2_high_conf_endothelium_patient_counts.csv"
    merged_path = report_dir / "stage2_high_conf_endothelium_with_patient_metadata.csv"

    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    patient_counts.to_csv(counts_path, index=False)
    merged.to_csv(merged_path, index=False)

    print(f"Profile: {profile_name}")
    print(f"Input CSV: {input_csv}")
    print(f"Patient column: {patient_col}")
    if eye_col:
        print(f"Eye/laterality column: {eye_col}")
    print(f"Total images: {summary['total_images']}")
    print(f"Unique patients: {summary['unique_patients']}")
    print(f"Median images per patient: {summary['median_images_per_patient']:.1f}")
    print(f"Mean images per patient: {summary['mean_images_per_patient']:.1f}")
    print(f"Max images from one patient: {summary['max_images_per_patient']}")
    print(f"Patient overlap counts across train/val/test: {split_overlap['overlap_counts']}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved patient counts: {counts_path}")
    print(f"Saved merged metadata: {merged_path}")


if __name__ == "__main__":
    main()
