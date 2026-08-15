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
    "inferred_laterality",
]


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    return config, config["profiles"][profile_name], profile_name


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
        raise ValueError("Predictions CSV must contain an image_path column.")
    if "image_path" not in metadata_df.columns:
        raise ValueError("Metadata CSV must contain an image_path column.")

    metadata_cols = [
        col for col in metadata_df.columns
        if col != "image_path" and col not in images_df.columns
    ]
    if not metadata_cols:
        return images_df.copy()
    return images_df.merge(metadata_df[["image_path"] + metadata_cols], on="image_path", how="left")


def summarize_patients(df, patient_col, eye_col=None):
    if not patient_col or patient_col not in df.columns:
        return None, pd.DataFrame()

    nonmissing = df.dropna(subset=[patient_col]).copy()
    patient_counts = (
        nonmissing.groupby(patient_col)
        .size()
        .sort_values(ascending=False)
        .rename("image_count")
        .reset_index()
    )

    summary = {
        "patient_column": patient_col,
        "total_images": int(len(df)),
        "missing_patient_id_rows": int(df[patient_col].isna().sum()),
        "unique_patients": int(patient_counts[patient_col].nunique()),
        "min_images_per_patient": int(patient_counts["image_count"].min()) if len(patient_counts) else 0,
        "median_images_per_patient": float(patient_counts["image_count"].median()) if len(patient_counts) else 0.0,
        "mean_images_per_patient": float(patient_counts["image_count"].mean()) if len(patient_counts) else 0.0,
        "max_images_per_patient": int(patient_counts["image_count"].max()) if len(patient_counts) else 0,
        "top_10_patients": patient_counts.head(10).to_dict(orient="records"),
    }

    if eye_col and eye_col in df.columns:
        patient_eye = nonmissing.assign(
            patient_eye=lambda x: x[patient_col].astype(str) + "_" + x[eye_col].astype(str)
        )
        summary["eye_column"] = eye_col
        summary["unique_patient_eye_units"] = int(patient_eye["patient_eye"].nunique())

    return summary, patient_counts


def main():
    parser = argparse.ArgumentParser(
        description="Create the final conservative Endothelium pool using predicted_layer and p_endothelium."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument(
        "--predictions-csv",
        default=None,
        help="All-layer predictions CSV. Defaults to data/predictions/stage2_all_layer_predictions.csv",
    )
    parser.add_argument("--threshold", type=float, default=0.997, help="Final p_endothelium threshold")
    parser.add_argument("--output-prefix", default=None, help="Output file prefix")
    parser.add_argument("--patient-column", default=None, help="Explicit patient ID column in metadata")
    parser.add_argument("--eye-column", default=None, help="Explicit eye/laterality column in metadata")
    parser.add_argument("--sample-size", type=int, default=200, help="Random sample size for downstream planning")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample")
    args = parser.parse_args()

    _, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    predictions_csv = (
        Path(args.predictions_csv)
        if args.predictions_csv
        else output_dir / "data" / "predictions" / "stage2_all_layer_predictions.csv"
    )
    final_dir = output_dir / "data" / "final_endothelium_pool"
    final_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.output_prefix or f"stage2_endothelium_p{str(args.threshold).replace('.', '')}"

    predictions = normalize_columns(pd.read_csv(predictions_csv))
    required = {"image_path", "predicted_layer", "p_endothelium"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions CSV is missing required columns: {missing}")

    predictions["p_endothelium"] = pd.to_numeric(predictions["p_endothelium"], errors="coerce")
    predicted_endothelium = predictions[predictions["predicted_layer"] == "Endothelium"].copy()
    final_pool = predictions[
        (predictions["predicted_layer"] == "Endothelium")
        & (predictions["p_endothelium"] >= args.threshold)
    ].copy()
    final_pool = final_pool.sort_values("p_endothelium", ascending=False).reset_index(drop=True)

    metadata_path = Path(paths["deduped_csv_path"])
    patient_summary = None
    patient_counts = pd.DataFrame()
    final_with_metadata = final_pool.copy()
    patient_col = None
    eye_col = None
    if metadata_path.exists():
        metadata = normalize_columns(pd.read_csv(metadata_path))
        final_with_metadata = merge_metadata(final_pool, metadata)
        patient_col = find_column(metadata, PATIENT_COLUMN_CANDIDATES, args.patient_column)
        eye_col = find_column(metadata, EYE_COLUMN_CANDIDATES, args.eye_column)
        patient_summary, patient_counts = summarize_patients(final_with_metadata, patient_col, eye_col)

    final_csv = final_dir / f"{prefix}_final_pool.csv"
    metadata_csv = final_dir / f"{prefix}_final_pool_with_metadata.csv"
    patient_counts_csv = final_dir / f"{prefix}_patient_counts.csv"
    sample_csv = final_dir / f"{prefix}_pixel_annotation_planning_sample.csv"
    summary_json = final_dir / f"{prefix}_summary.json"

    final_pool.to_csv(final_csv, index=False)
    final_with_metadata.to_csv(metadata_csv, index=False)
    if not patient_counts.empty:
        patient_counts.to_csv(patient_counts_csv, index=False)

    sample_n = min(args.sample_size, len(final_with_metadata))
    if sample_n:
        final_with_metadata.sample(n=sample_n, random_state=args.seed).to_csv(sample_csv, index=False)
    else:
        pd.DataFrame().to_csv(sample_csv, index=False)

    summary = {
        "profile": profile_name,
        "predictions_csv": str(predictions_csv),
        "threshold": args.threshold,
        "total_stage1_clean_images": int(len(predictions)),
        "predicted_endothelium_count": int(len(predicted_endothelium)),
        "final_pool_count": int(len(final_pool)),
        "patient_summary": patient_summary,
        "outputs": {
            "final_pool": str(final_csv),
            "final_pool_with_metadata": str(metadata_csv),
            "patient_counts": str(patient_counts_csv) if not patient_counts.empty else None,
            "pixel_annotation_planning_sample": str(sample_csv),
            "summary": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Final Endothelium pool created.")
    print(f"Profile: {profile_name}")
    print(f"Predictions CSV: {predictions_csv}")
    print(f"Threshold: p_endothelium >= {args.threshold}")
    print(f"Total Stage1 clean images: {len(predictions)}")
    print(f"Predicted Endothelium before threshold: {len(predicted_endothelium)}")
    print(f"Final pool count: {len(final_pool)}")
    if patient_summary:
        print(f"Unique patients: {patient_summary['unique_patients']}")
        print(f"Median images/patient: {patient_summary['median_images_per_patient']:.1f}")
        print(f"Mean images/patient: {patient_summary['mean_images_per_patient']:.1f}")
        print(f"Max images from one patient: {patient_summary['max_images_per_patient']}")
        if "unique_patient_eye_units" in patient_summary:
            print(f"Unique patient-eye units: {patient_summary['unique_patient_eye_units']}")
    else:
        print("Patient summary unavailable. Check metadata path or pass --patient-column.")
    print(f"Saved final pool: {final_csv}")
    print(f"Saved metadata pool: {metadata_csv}")
    print(f"Saved sample: {sample_csv}")
    print(f"Saved summary: {summary_json}")


if __name__ == "__main__":
    main()
