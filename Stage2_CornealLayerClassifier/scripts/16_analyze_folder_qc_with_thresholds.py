import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_LABELS = ["Endothelium", "Not_Endothelium", "Uncertain_or_Unusable"]


def unpack_if_needed(path):
    input_path = Path(path)
    if input_path.is_dir():
        return input_path, None

    if input_path.suffix.lower() != ".zip":
        raise ValueError(f"Input must be a folder or zip file: {input_path}")

    temp_dir = Path(tempfile.mkdtemp(prefix="folder_qc_"))
    with zipfile.ZipFile(input_path, "r") as zf:
        zf.extractall(temp_dir)
    return temp_dir, temp_dir


def find_manifest(qc_root, explicit_manifest=None):
    if explicit_manifest:
        manifest = Path(explicit_manifest)
        if not manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest}")
        return manifest

    candidates = [
        p for p in Path(qc_root).rglob("qc_manifest.csv")
        if "__MACOSX" not in p.parts
    ]
    if not candidates:
        raise FileNotFoundError(
            "Could not find qc_manifest.csv. Provide it with --manifest-csv."
        )
    if len(candidates) > 1:
        print("Warning: multiple qc_manifest.csv files found. Using the first one:")
        for candidate in candidates:
            print(f"  {candidate}")
    return candidates[0]


def collect_qc_labels(qc_root, labels):
    rows = []
    root = Path(qc_root)
    for label in labels:
        for label_dir in root.rglob(label):
            if "__MACOSX" in label_dir.parts or not label_dir.is_dir():
                continue
            for image_path in sorted(label_dir.rglob("*")):
                if not image_path.is_file():
                    continue
                if image_path.name.startswith("._"):
                    continue
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rows.append(
                    {
                        "package_filename": image_path.name,
                        "qc_label": label,
                        "qc_path": str(image_path),
                    }
                )

    qc_df = pd.DataFrame(rows)
    if qc_df.empty:
        raise RuntimeError("No labelled image files found in the QC package.")

    duplicates = qc_df["package_filename"].duplicated(keep=False)
    if duplicates.any():
        dupes = qc_df.loc[duplicates, ["package_filename", "qc_label", "qc_path"]]
        raise RuntimeError(
            "Some files appear in more than one label folder:\n"
            + dupes.to_string(index=False)
        )

    return qc_df


def compute_basic_summary(qc_df, labels):
    counts = qc_df["qc_label"].value_counts().reindex(labels).fillna(0).astype(int)
    n_total = int(counts.sum())
    n_endo = int(counts.get("Endothelium", 0))
    n_not = int(counts.get("Not_Endothelium", 0))
    n_uncertain = int(counts.get("Uncertain_or_Unusable", 0))
    n_clear = n_endo + n_not

    return {
        "n_total": n_total,
        "counts": {label: int(counts.get(label, 0)) for label in labels},
        "overall_endothelium_confirmation": n_endo / n_total if n_total else None,
        "clear_case_endothelium_confirmation": n_endo / n_clear if n_clear else None,
        "uncertain_or_unusable_rate": n_uncertain / n_total if n_total else None,
    }


def scan_thresholds(merged_df):
    if "p_endothelium" not in merged_df.columns:
        return pd.DataFrame()

    scored = merged_df.copy()
    scored["p_endothelium"] = pd.to_numeric(scored["p_endothelium"], errors="coerce")
    scored = scored.dropna(subset=["p_endothelium"])
    if scored.empty:
        return pd.DataFrame()

    thresholds = sorted(set([round(x / 1000, 3) for x in range(900, 1000)] + [0.99, 0.995, 0.999]))
    rows = []
    for threshold in thresholds:
        subset = scored[scored["p_endothelium"] >= threshold]
        n_total = len(subset)
        n_endo = int((subset["qc_label"] == "Endothelium").sum())
        n_not = int((subset["qc_label"] == "Not_Endothelium").sum())
        n_uncertain = int((subset["qc_label"] == "Uncertain_or_Unusable").sum())
        n_clear = n_endo + n_not

        rows.append(
            {
                "threshold": threshold,
                "n_total": n_total,
                "n_endothelium": n_endo,
                "n_not_endothelium": n_not,
                "n_uncertain_or_unusable": n_uncertain,
                "overall_endothelium_confirmation": n_endo / n_total if n_total else None,
                "clear_case_endothelium_confirmation": n_endo / n_clear if n_clear else None,
                "uncertain_or_unusable_rate": n_uncertain / n_total if n_total else None,
            }
        )

    return pd.DataFrame(rows)


def format_percent(value):
    if value is None or pd.isna(value):
        return "NA"
    return f"{value * 100:.2f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Merge folder-based QC labels with the package manifest and scan p_endothelium thresholds."
    )
    parser.add_argument("--qc-path", required=True, help="Returned QC folder or zip file")
    parser.add_argument("--manifest-csv", default=None, help="Optional original qc_manifest.csv")
    parser.add_argument("--output-dir", required=True, help="Directory for output CSV/JSON files")
    parser.add_argument("--output-prefix", default="folder_qc_threshold_analysis")
    parser.add_argument("--target-clear-confirmation", type=float, default=0.95)
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS)
    args = parser.parse_args()

    qc_root, temp_dir = unpack_if_needed(args.qc_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        manifest_path = find_manifest(qc_root, args.manifest_csv)
        manifest_df = pd.read_csv(manifest_path)
        qc_df = collect_qc_labels(qc_root, args.labels)
        summary = compute_basic_summary(qc_df, args.labels)

        if "package_filename" not in manifest_df.columns:
            raise ValueError("Manifest must contain a package_filename column.")

        merged_df = manifest_df.merge(qc_df, on="package_filename", how="left")
        missing_qc = merged_df["qc_label"].isna().sum()
        extra_qc = sorted(set(qc_df["package_filename"]) - set(manifest_df["package_filename"]))
        threshold_df = scan_thresholds(merged_df.dropna(subset=["qc_label"]))

        labelled_csv = output_dir / f"{args.output_prefix}_labelled_images.csv"
        threshold_csv = output_dir / f"{args.output_prefix}_threshold_scan.csv"
        summary_json = output_dir / f"{args.output_prefix}_summary.json"

        merged_df.to_csv(labelled_csv, index=False)
        if not threshold_df.empty:
            threshold_df.to_csv(threshold_csv, index=False)

        recommended = None
        if not threshold_df.empty:
            eligible = threshold_df[
                (threshold_df["clear_case_endothelium_confirmation"] >= args.target_clear_confirmation)
                & (threshold_df["n_total"] > 0)
            ].sort_values(["n_total", "threshold"], ascending=[False, True])
            if not eligible.empty:
                recommended = eligible.iloc[0].to_dict()

        payload = {
            "qc_path": str(args.qc_path),
            "manifest_csv": str(manifest_path),
            "labels": args.labels,
            "summary": summary,
            "missing_manifest_rows_without_qc_label": int(missing_qc),
            "extra_qc_files_not_in_manifest": extra_qc,
            "target_clear_confirmation": args.target_clear_confirmation,
            "recommended_threshold": recommended,
            "outputs": {
                "labelled_images": str(labelled_csv),
                "threshold_scan": str(threshold_csv) if not threshold_df.empty else None,
                "summary": str(summary_json),
            },
        }
        summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print("QC analysis complete.")
        print(f"Manifest rows: {len(manifest_df)}")
        print(f"Labelled QC images: {summary['n_total']}")
        print(f"Missing QC labels in manifest: {missing_qc}")
        print(f"Extra QC files not in manifest: {len(extra_qc)}")
        print("")
        print("QC counts:")
        for label, count in summary["counts"].items():
            print(f"  {label}: {count}")
        print("")
        print(f"Overall Endothelium confirmation: {format_percent(summary['overall_endothelium_confirmation'])}")
        print(f"Clear-case Endothelium confirmation: {format_percent(summary['clear_case_endothelium_confirmation'])}")
        print(f"Uncertain/unusable rate: {format_percent(summary['uncertain_or_unusable_rate'])}")

        if threshold_df.empty:
            print("\nNo p_endothelium column found, so threshold scan was skipped.")
        elif recommended:
            print("\nRecommended threshold meeting target:")
            print(
                f"  p_endothelium >= {recommended['threshold']:.3f}: "
                f"clear-case confirmation {format_percent(recommended['clear_case_endothelium_confirmation'])}, "
                f"n_total {int(recommended['n_total'])}, "
                f"uncertain/unusable {int(recommended['n_uncertain_or_unusable'])}"
            )
        else:
            best = threshold_df.sort_values(
                ["clear_case_endothelium_confirmation", "n_total"],
                ascending=[False, False],
            ).iloc[0]
            print("\nNo threshold reached the target clear-case confirmation.")
            print(
                f"Best observed threshold: p_endothelium >= {best['threshold']:.3f}: "
                f"clear-case confirmation {format_percent(best['clear_case_endothelium_confirmation'])}, "
                f"n_total {int(best['n_total'])}"
            )

        print("")
        print(f"Saved labelled CSV: {labelled_csv}")
        if not threshold_df.empty:
            print(f"Saved threshold scan: {threshold_csv}")
        print(f"Saved summary: {summary_json}")
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
