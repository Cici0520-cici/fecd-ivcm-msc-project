from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import pydicom
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.tag import Tag
from pydicom.valuerep import PersonName


INPUT_ROOT = Path("/media/pontikos_nas2/MSc/IVCMALL05112025")
DICOM_ROOT = INPUT_ROOT / "DICOM"
OUTPUT_PATH = Path("/media/pontikos_nas2/MSc/For_full_dataset/raw_series_laterality_full.csv")
RAW_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.66"
PRIVATE_TIME_TAG = Tag(0x0051, 0x1016)

FIELDNAMES = (
    "dicom_relative_path",
    "patient_id",
    "patient_name",
    "patient_birth_date",
    "patient_sex",
    "issuer_of_patient_id",
    "accession_number",
    "study_description",
    "series_description",
    "modality",
    "study_instance_uid",
    "series_instance_uid",
    "sop_instance_uid",
    "study_date",
    "study_time",
    "series_date",
    "series_time",
    "acquisition_date",
    "acquisition_time",
    "acquisition_datetime",
    "instance_number",
    "image_laterality",
    "private_acquisition_timestamp",
    "file_size_bytes",
)


def to_str(value: Optional[object]) -> str:
    if value is None:
        return ""
    if isinstance(value, PersonName):
        return str(value).strip()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip()
        except Exception:
            return ""
    return str(value).strip()


def iter_dicom_paths(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            yield Path(dirpath) / fname


def collect_metadata(ds: Dataset, dicom_path: Path) -> Dict[str, str]:
    private_elem = ds.get(PRIVATE_TIME_TAG)
    private_ts = to_str(private_elem.value) if private_elem is not None else ""

    metadata: Dict[str, str] = {
        "dicom_relative_path": str(dicom_path.relative_to(INPUT_ROOT)),
        "patient_id": to_str(ds.get("PatientID")),
        "patient_name": to_str(ds.get("PatientName")),
        "patient_birth_date": to_str(ds.get("PatientBirthDate")),
        "patient_sex": to_str(ds.get("PatientSex")),
        "issuer_of_patient_id": to_str(ds.get("IssuerOfPatientID")),
        "accession_number": to_str(ds.get("AccessionNumber")),
        "study_description": to_str(ds.get("StudyDescription")),
        "series_description": to_str(ds.get("SeriesDescription")),
        "modality": to_str(ds.get("Modality")),
        "study_instance_uid": to_str(ds.get("StudyInstanceUID")),
        "series_instance_uid": to_str(ds.get("SeriesInstanceUID")),
        "sop_instance_uid": to_str(ds.get("SOPInstanceUID")),
        "study_date": to_str(ds.get("StudyDate")),
        "study_time": to_str(ds.get("StudyTime")),
        "series_date": to_str(ds.get("SeriesDate")),
        "series_time": to_str(ds.get("SeriesTime")),
        "acquisition_date": to_str(ds.get("AcquisitionDate")),
        "acquisition_time": to_str(ds.get("AcquisitionTime")),
        "acquisition_datetime": to_str(ds.get("AcquisitionDateTime")),
        "instance_number": to_str(ds.get("InstanceNumber")),
        "image_laterality": to_str(ds.get("ImageLaterality") or ds.get("Laterality")),
        "private_acquisition_timestamp": private_ts,
        "file_size_bytes": str(dicom_path.stat().st_size),
    }
    return metadata


def main() -> None:
    rows = []
    total = 0
    kept = 0

    for path in iter_dicom_paths(DICOM_ROOT):
        total += 1
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except (InvalidDicomError, FileNotFoundError, PermissionError):
            continue
        if to_str(ds.get("SOPClassUID")) != RAW_SOP_CLASS:
            continue
        rows.append(collect_metadata(ds, path))
        kept += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Scanned {total} DICOM files, captured {kept} raw-series entries.")
    print(f"Metadata written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
