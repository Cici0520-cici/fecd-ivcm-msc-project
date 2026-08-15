import argparse
import json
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


def load_split(manifest_dir, split_name, patient_column):
    path = manifest_dir / f"{split_name}_layers.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")

    df = pd.read_csv(path)
    if patient_column not in df.columns:
        raise ValueError(f"{path} does not contain patient column '{patient_column}'")
    if "label_name" not in df.columns:
        raise ValueError(f"{path} does not contain required column 'label_name'")

    df = df.copy()
    df["split"] = split_name
    df[patient_column] = df[patient_column].astype(str)
    return df


def patient_distribution(df, patient_column):
    label_counts = (
        df.groupby([patient_column, "label_name"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    total_counts = df.groupby(patient_column).size().rename("image_count").reset_index()
    out = total_counts.merge(label_counts, on=patient_column, how="left")
    out = out.sort_values("image_count", ascending=False).reset_index(drop=True)
    return out


def summarize_split(df, patient_dist):
    counts = patient_dist["image_count"]
    return {
        "images": int(len(df)),
        "patients": int(df["patient_id"].nunique()) if "patient_id" in df.columns else int(patient_dist.shape[0]),
        "min_images_per_patient": int(counts.min()) if len(counts) else 0,
        "median_images_per_patient": float(counts.median()) if len(counts) else 0.0,
        "mean_images_per_patient": float(counts.mean()) if len(counts) else 0.0,
        "max_images_per_patient": int(counts.max()) if len(counts) else 0,
        "top_patient_image_count": int(counts.iloc[0]) if len(counts) else 0,
        "top_patient_fraction_of_split": float(counts.iloc[0] / len(df)) if len(counts) and len(df) else 0.0,
        "class_counts": df["label_name"].value_counts().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze patient distribution in patient-level split manifests.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--patient-column", default="patient_id", help="Patient ID column in manifests")
    parser.add_argument(
        "--manifest-dir",
        default="data/manifests_patient_level",
        help="Patient-level manifest directory. Relative paths are resolved under output_dir.",
    )
    args = parser.parse_args()

    _, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    manifest_dir = Path(args.manifest_dir)
    if not manifest_dir.is_absolute():
        manifest_dir = output_dir / manifest_dir

    report_dir = output_dir / "reports" / "patient_level"
    report_dir.mkdir(parents=True, exist_ok=True)

    split_frames = {
        split: load_split(manifest_dir, split, args.patient_column)
        for split in ["train", "val", "test"]
    }

    all_patient_rows = []
    summary = {
        "profile": profile_name,
        "manifest_dir": str(manifest_dir),
        "patient_column": args.patient_column,
        "splits": {},
        "patient_overlap_counts": {},
    }

    for split, df in split_frames.items():
        dist = patient_distribution(df, args.patient_column)
        dist.insert(0, "split", split)
        dist["fraction_of_split"] = dist["image_count"] / len(df)
        all_patient_rows.append(dist)
        summary["splits"][split] = summarize_split(df, dist)
        summary["splits"][split]["top_10_patients"] = dist.head(10).to_dict(orient="records")

    split_patients = {
        split: set(df[args.patient_column].dropna().astype(str))
        for split, df in split_frames.items()
    }
    overlap_patients = {}
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        key = f"{left}_vs_{right}"
        overlap = sorted(split_patients[left].intersection(split_patients[right]))
        summary["patient_overlap_counts"][key] = len(overlap)
        overlap_patients[key] = overlap
    summary["patient_overlap_patients"] = overlap_patients

    patient_distribution_df = pd.concat(all_patient_rows, ignore_index=True)
    patient_distribution_path = report_dir / "stage2_patient_level_per_patient_distribution.csv"
    summary_path = report_dir / "stage2_patient_level_split_distribution_summary.json"

    patient_distribution_df.to_csv(patient_distribution_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Profile: {profile_name}")
    print(f"Manifest dir: {manifest_dir}")
    print(f"Patient column: {args.patient_column}")
    print("")
    for split, values in summary["splits"].items():
        print(
            f"{split}: {values['images']} images, {values['patients']} patients, "
            f"median {values['median_images_per_patient']:.1f} images/patient, "
            f"mean {values['mean_images_per_patient']:.1f}, "
            f"max {values['max_images_per_patient']} "
            f"({values['top_patient_fraction_of_split'] * 100:.1f}% of split)"
        )
    print("")
    print(f"Patient overlap counts: {summary['patient_overlap_counts']}")
    print(f"Saved per-patient table: {patient_distribution_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
