import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix


CLASS_NAMES = ["Epithelium", "Nerve", "Stroma", "Endothelium"]


def clean_group_value(value):
    if pd.isna(value):
        return "unknown"
    return str(value)


def summarize_group(df, group_cols):
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: clean_group_value(value) for col, value in zip(group_cols, keys)}
        row.update(
            {
                "n_images": int(len(group)),
                "n_patients": int(group["patient_folder"].nunique()) if "patient_folder" in group.columns else None,
                "accuracy": float(group["is_correct"].mean()) if len(group) else 0.0,
            }
        )
        for cls in CLASS_NAMES:
            row[f"true_{cls}"] = int((group["true_layer"] == cls).sum())
            row[f"pred_{cls}"] = int((group["predicted_layer"] == cls).sum())
        rows.append(row)

    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def save_confusion(df, output_dir, name):
    y_true = df["true_layer"].tolist()
    y_pred = df["predicted_layer"].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(output_dir / f"{name}_confusion_matrix.csv")


def main():
    parser = argparse.ArgumentParser(description="Summarize external validation cohort and subgroup performance.")
    parser.add_argument(
        "--predictions-csv",
        required=True,
        help="Predictions CSV from 10_run_external_labeled_layer_validation.py",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to the predictions CSV parent folder.",
    )
    parser.add_argument("--output-prefix", default="ivcm2025_hrt2_hrt3", help="Output filename prefix")
    args = parser.parse_args()

    predictions_csv = Path(args.predictions_csv)
    output_dir = Path(args.output_dir) if args.output_dir else predictions_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(predictions_csv)
    required = {"device", "disease", "patient_folder", "true_layer", "predicted_layer", "is_correct"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in predictions CSV: {missing}")

    df["is_correct"] = df["is_correct"].astype(bool)
    for col in ["device", "disease", "patient_folder"]:
        df[col] = df[col].fillna("unknown").astype(str)

    # Folders named "summary" are aggregate folders, not disease categories.
    disease_df = df[df["disease"].str.lower() != "summary"].copy()

    disease_summary = summarize_group(disease_df, ["disease"])
    device_summary = summarize_group(df, ["device"])
    device_disease_summary = summarize_group(disease_df, ["device", "disease"])
    patient_summary = summarize_group(df, ["device", "disease", "patient_folder"])

    disease_summary.to_csv(output_dir / f"{args.output_prefix}_cohort_by_disease.csv", index=False)
    device_summary.to_csv(output_dir / f"{args.output_prefix}_cohort_by_device.csv", index=False)
    device_disease_summary.to_csv(output_dir / f"{args.output_prefix}_cohort_by_device_disease.csv", index=False)
    patient_summary.to_csv(output_dir / f"{args.output_prefix}_cohort_by_patient.csv", index=False)

    save_confusion(df, output_dir, f"{args.output_prefix}_overall")
    for device, device_df in df.groupby("device"):
        save_confusion(device_df, output_dir, f"{args.output_prefix}_{device}")

    print("External cohort summary complete.")
    print("")
    print("By disease:")
    print(disease_summary[["disease", "n_patients", "n_images", "accuracy"]].to_string(index=False))
    print("")
    print("By device:")
    print(device_summary[["device", "n_patients", "n_images", "accuracy"]].to_string(index=False))
    print("")
    print("By device and disease:")
    print(device_disease_summary[["device", "disease", "n_patients", "n_images", "accuracy"]].to_string(index=False))
    print("")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
