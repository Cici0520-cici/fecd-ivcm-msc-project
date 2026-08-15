from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pydicom
from pydicom.dataset import Dataset

RAW_METADATA_CSV = Path("/media/pontikos_nas2/MSc/For_full_dataset/raw_series_laterality_full.csv")
IMAGE_METADATA_CSV = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_full.csv")
OUTPUT_CSV = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_with_time_full.csv")
SECONDARY_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.7"
PRIVATE_TIME_TAG = (0x0051, 0x1016)
TIME_THRESHOLD = timedelta(minutes=5)


def parse_timestamp(text: str) -> Optional[datetime]:
    text = text.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def load_raw_times() -> Dict[str, Dict[str, List[datetime]]]:
    raw_map: Dict[str, Dict[str, List[datetime]]] = {}
    per_series: Dict[Tuple[str, str], bool] = {}
    with RAW_METADATA_CSV.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            study = row["study_instance_uid"]
            series = row["series_instance_uid"]
            laterality = row["image_laterality"]
            timestamp = parse_timestamp(row["private_acquisition_timestamp"])
            if not laterality or laterality not in {"R", "L"} or timestamp is None:
                continue
            key = (study, series)
            if key in per_series:
                continue
            per_series[key] = True
            raw_map.setdefault(study, {}).setdefault(laterality, []).append(timestamp)

    for study in raw_map:
        for lat in raw_map[study]:
            raw_map[study][lat].sort()
    return raw_map


def iter_secondary_dicom_paths() -> Iterable[Tuple[str, Path]]:
    with IMAGE_METADATA_CSV.open() as f:
        reader = csv.DictReader(f)
        seen = set()
        for row in reader:
            dicom_rel = row["dicom_relative_path"]
            if not dicom_rel:
                continue
            if dicom_rel in seen:
                continue
            seen.add(dicom_rel)
            dicom_path = Path("/home/sliu/Data/IVCM/IVCMbatch1") / Path(dicom_rel)
            yield dicom_rel, dicom_path


def classify_secondary_captures(raw_times: Dict[str, Dict[str, List[datetime]]]) -> Dict[str, str]:
    result: Dict[str, str] = {}

    for dicom_rel, dicom_path in iter_secondary_dicom_paths():
        try:
            ds: Dataset = pydicom.dcmread(str(dicom_path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        sop_class = getattr(ds, "SOPClassUID", "")
        if sop_class != SECONDARY_SOP_CLASS:
            continue
        study_uid = ds.get("StudyInstanceUID")
        series_uid = ds.get("SeriesInstanceUID")
        if study_uid not in raw_times:
            result[dicom_rel] = "Unknown"
            continue

        private_elem = ds.get(PRIVATE_TIME_TAG)
        timestamp = None
        if private_elem is not None:
            timestamp = parse_timestamp(str(private_elem.value))
        if timestamp is None:
            series_time = ds.get("SeriesTime")
            series_date = ds.get("SeriesDate") or ds.get("StudyDate")
            if series_time and series_date:
                timestamp = parse_timestamp(str(series_date) + str(series_time).split(".")[0])
        if timestamp is None:
            result[dicom_rel] = "Unknown"
            continue

        side_diffs: Dict[str, timedelta] = {}
        for side, times in raw_times[study_uid].items():
            if not times:
                continue
            diff = min(abs(timestamp - t) for t in times)
            side_diffs[side] = diff

        if not side_diffs:
            result[dicom_rel] = "Unknown"
            continue

        best_side = min(side_diffs, key=side_diffs.get)
        best_diff = side_diffs[best_side]
        other_sides = [side for side in side_diffs if side != best_side]
        if other_sides:
            second_diff = min(side_diffs[side] for side in other_sides)
            if abs(best_diff - second_diff) < timedelta(seconds=10):
                result[dicom_rel] = "Ambiguous"
                continue

        if best_diff <= TIME_THRESHOLD:
            result[dicom_rel] = best_side
        else:
            result[dicom_rel] = "Unknown"

    return result


def write_augmented_csv(assignments: Dict[str, str]) -> None:
    with IMAGE_METADATA_CSV.open() as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "time_inferred_laterality" not in fieldnames:
            fieldnames = list(fieldnames) + ["time_inferred_laterality"]
        rows = []
        for row in reader:
            dicom_rel = row["dicom_relative_path"]
            if dicom_rel in assignments:
                row["time_inferred_laterality"] = assignments[dicom_rel]
            else:
                row["time_inferred_laterality"] = ""
            rows.append(row)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    raw_times = load_raw_times()
    assignments = classify_secondary_captures(raw_times)
    write_augmented_csv(assignments)
    summary = {}
    for value in assignments.values():
        summary[value] = summary.get(value, 0) + 1
    print("Assignments summary:", summary)
    print(f"Augmented metadata written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
