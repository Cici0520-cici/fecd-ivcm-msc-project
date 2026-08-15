import argparse
from pathlib import Path

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description="Count results from a returned folder-based QC package.")
    parser.add_argument("--qc-dir", required=True, help="Returned unzipped QC folder")
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Label folders to count",
    )
    parser.add_argument("--output-csv", default=None, help="Optional detailed output CSV")
    args = parser.parse_args()

    qc_dir = Path(args.qc_dir)
    rows = []
    for label in args.labels:
        label_dir = qc_dir / label
        if not label_dir.exists():
            print(f"Warning: missing label folder {label_dir}")
            continue
        for path in sorted(label_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"filename": path.name, "label": label, "path": str(path)})

    df = pd.DataFrame(rows)
    counts = df["label"].value_counts().reindex(args.labels).fillna(0).astype(int)
    print("QC result counts:")
    for label, count in counts.items():
        print(f"{label}: {count}")
    print(f"Total labelled images: {int(counts.sum())}")

    if args.output_csv:
        df.to_csv(args.output_csv, index=False)
        print(f"Saved detailed labels: {args.output_csv}")


if __name__ == "__main__":
    main()
