from __future__ import annotations

import csv
import hashlib
import io
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.tag import Tag
from pydicom.valuerep import PersonName
from PIL import Image
import imagehash  

INPUT_ROOT = Path("/media/pontikos_nas2/MSc/IVCMALL05112025")
DICOM_ROOT = INPUT_ROOT / "DICOM"
OUTPUT_ROOT = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_images_metadata_full")
METADATA_CSV = Path("/media/pontikos_nas2/MSc/For_full_dataset/ivcm_image_metadata_full.csv")

PRIVATE_TAGS: Sequence[Tag] = (Tag(0x0051, 0x1013), Tag(0x0051, 0x1023))
LABEL_MARKERS: Sequence[Tuple[bytes, str, str]] = (
    (b"RMDbData", "RMDbData", "R"),
    (b"LMDbData", "LMDbData", "L"),
    (b"MDbData", "MDbData", "Unknown"),
)

FIELDNAMES: Sequence[str] = (
    "image_path",
    "image_type",
    "source_tag",
    "source_index",
    "private_marker",
    "private_eye_hint",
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
    "content_date",
    "content_time",
    "acquisition_date",
    "acquisition_time",
    "acquisition_datetime",
    "instance_number",
    "image_laterality",
    "inferred_laterality",
    "hash_sha256",
    "hash_phash",
    "hash_dhash",
)


def iter_dicom_files(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            yield Path(dirpath) / fname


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


def infer_laterality(ds: Dataset) -> str:
    for field in ("ImageLaterality", "Laterality"):
        if field in ds and to_str(ds.get(field)):
            return to_str(ds.get(field))

    presence: set[str] = set()
    text_chunks: List[bytes] = []
    for tag in PRIVATE_TAGS:
        if tag in ds:
            value = ds[tag].value
            if isinstance(value, (bytes, bytearray)):
                for marker, _, hint in LABEL_MARKERS:
                    if marker in value:
                        presence.add(hint)
                text_chunks.append(bytes(value))

    hints = {hint for hint in presence if hint in {"R", "L"}}
    if hints == {"R"}:
        return "R"
    if hints == {"L"}:
        return "L"
    if hints == {"R", "L"}:
        return "Both"

    if text_chunks:
        text = b" ".join(text_chunks).decode("latin1", errors="ignore")
        if " OD" in text and " OS" not in text:
            return "R"
        if " OS" in text and " OD" not in text:
            return "L"

    return "Unknown"


def collect_base_metadata(ds: Dataset, dicom_path: Path) -> Dict[str, str]:
    metadata = {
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
        "content_date": to_str(ds.get("ContentDate")),
        "content_time": to_str(ds.get("ContentTime")),
        "acquisition_date": to_str(ds.get("AcquisitionDate")),
        "acquisition_time": to_str(ds.get("AcquisitionTime")),
        "acquisition_datetime": to_str(ds.get("AcquisitionDateTime")),
        "instance_number": to_str(ds.get("InstanceNumber")),
        "image_laterality": to_str(ds.get("ImageLaterality") or ds.get("Laterality")),
    }
    metadata["inferred_laterality"] = infer_laterality(ds)
    return metadata


def normalise_pixel_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    arr -= arr.min()
    max_val = arr.max()
    if max_val > 0:
        arr *= 255.0 / max_val
    return arr.astype(np.uint8)


def save_pixel_images(
    ds: Dataset, out_dir: Path, base_name: str
) -> List[Tuple[str, Dict[str, str]]]:
    if "PixelData" not in ds:
        return []

    try:
        arr = ds.pixel_array
    except Exception:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Tuple[str, Dict[str, str]]] = []

    if arr.ndim == 2:
        img = Image.fromarray(normalise_pixel_array(arr))
        filename = f"{base_name}_pixel.png"
        filepath = out_dir / filename
        
        img.save(filepath)

        hash_phash = str(imagehash.phash(img))
        hash_dhash = str(imagehash.dhash(img))
        with open(filepath, 'rb') as f_img:
            img_bytes = f_img.read()
        hash_sha256 = hashlib.sha256(img_bytes).hexdigest()
        

        results.append(
            (filename, {
                "image_type": "pixel", 
                "source_tag": "PixelData", 
                "source_index": "0",
               
                "hash_sha256": hash_sha256,
                "hash_phash": hash_phash,
                "hash_dhash": hash_dhash,
            })
        )
    elif arr.ndim == 3:
        if arr.shape[0] == ds.get("NumberOfFrames", arr.shape[0]):
            frames = arr
        else:
            frames = np.moveaxis(arr, -1, 0)
        for idx, frame in enumerate(frames):
            img = Image.fromarray(normalise_pixel_array(frame))
            filename = f"{base_name}_pixel_frame{idx:03d}.png"
            filepath = out_dir / filename
            
            img.save(filepath)

            
            hash_phash = str(imagehash.phash(img))
            hash_dhash = str(imagehash.dhash(img))
            with open(filepath, 'rb') as f_img:
                img_bytes = f_img.read()
            hash_sha256 = hashlib.sha256(img_bytes).hexdigest()
            

            results.append(
                (
                    filename,
                    {
                        "image_type": "pixel",
                        "source_tag": "PixelData",
                        "source_index": str(idx),
                        
                        "hash_sha256": hash_sha256,
                        "hash_phash": hash_phash,
                        "hash_dhash": hash_dhash,
                    },
                )
            )
    return results


def extract_jpegs_from_bytes(data: bytes) -> List[Tuple[int, int, bytes]]:
    images: List[Tuple[int, int, bytes]] = []
    start_code = b"\xff\xd8"
    end_code = b"\xff\xd9"
    idx = 0
    counter = 0
    while True:
        start = data.find(start_code, idx)
        if start == -1:
            break
        end = data.find(end_code, start + 2)
        if end == -1:
            break
        jpeg = data[start : end + 2]
        images.append((counter, start, jpeg))
        counter += 1
        idx = end + 2
    return images


def marker_positions(data: bytes) -> List[Tuple[int, str, str]]:
    positions: List[Tuple[int, str, str]] = []
    for marker, label, hint in LABEL_MARKERS:
        search = 0
        while True:
            idx = data.find(marker, search)
            if idx == -1:
                break
            positions.append((idx, label, hint))
            search = idx + 1
    positions.sort(key=lambda item: item[0])
    return positions


def label_for_offset(positions: List[Tuple[int, str, str]], offset: int) -> Tuple[str, str]:
    current = ("", "Unknown")
    last_known = ("", "Unknown")
    for pos, label, hint in positions:
        if pos > offset:
            break
        current = (label, hint)
        if hint in {"R", "L"}:
            last_known = (label, hint)
    return last_known if last_known[1] != "Unknown" else current


def save_private_images(
    ds: Dataset, out_dir: Path, base_name: str
) -> List[Tuple[str, Dict[str, str]]]:
    results: List[Tuple[str, Dict[str, str]]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for elem in ds.iterall():
        if elem.VR not in {"OB", "OW", "UN", "OF"}:
            continue
        value = elem.value
        if not isinstance(value, (bytes, bytearray)):
            continue
        data = bytes(value)
        positions = marker_positions(data)
        seen_hashes: set[str] = set()

        for idx, offset, jpeg_bytes in extract_jpegs_from_bytes(data):
            digest = hashlib.sha1(jpeg_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            try:
                img = Image.open(io.BytesIO(jpeg_bytes))
            except Exception:
                continue
            tag = Tag(elem.tag)
            label, hint = label_for_offset(positions, offset)
            filename = f"{base_name}_tag{tag.group:04x}{tag.element:04x}_img{idx:03d}.png"
            filepath = out_dir / filename
            
            img.save(filepath)

            
            hash_phash = str(imagehash.phash(img))
            hash_dhash = str(imagehash.dhash(img))
            with open(filepath, 'rb') as f_img:
                img_bytes = f_img.read()
            hash_sha256 = hashlib.sha256(img_bytes).hexdigest()
            

            results.append(
                (
                    filename,
                    {
                        "image_type": "private_jpeg",
                        "source_tag": f"{tag.group:04x},{tag.element:04x}",
                        "source_index": str(idx),
                        "private_marker": label,
                        "private_eye_hint": hint,
                       
                        "hash_sha256": hash_sha256,
                        "hash_phash": hash_phash,
                        "hash_dhash": hash_dhash,
                    },
                )
            )
    return results


def process_dicom_file(dicom_path: Path) -> List[Dict[str, str]]:
    try:
        ds = pydicom.dcmread(str(dicom_path), force=True)
    except (InvalidDicomError, FileNotFoundError, PermissionError):
        return []

    relative_dir = dicom_path.parent.relative_to(INPUT_ROOT)
    out_dir = OUTPUT_ROOT / relative_dir
    base_name = dicom_path.stem
    base_metadata = collect_base_metadata(ds, dicom_path)

    rows: List[Dict[str, str]] = []
    pixel_results = save_pixel_images(ds, out_dir, base_name)
    private_results = save_private_images(ds, out_dir, base_name)

    for filename, extra in pixel_results + private_results:
        row = {field: "" for field in FIELDNAMES}
        row.update(base_metadata)
        row.update(extra)
        row["image_path"] = str((out_dir / filename).relative_to(OUTPUT_ROOT))
        rows.append(row)

    return rows


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    metadata_rows: List[Dict[str, str]] = []
    total_files = 0

    print("Starting DICOM processing... This may take several hours.") 

    for dicom_file in iter_dicom_files(DICOM_ROOT):
        total_files += 1
        if total_files % 1000 == 0: 
            print(f"Processed {total_files} DICOM files...")
        metadata_rows.extend(process_dicom_file(dicom_file))

    print(f"Total DICOM files processed: {total_files}") 
    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with METADATA_CSV.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in metadata_rows:
            writer.writerow(row)

    print(
        f"Successfully extracted {len(metadata_rows)} images with metadata into {OUTPUT_ROOT}."
    )
    print(f"Metadata CSV (with hashes) is saved to: {METADATA_CSV}")


if __name__ == "__main__":
    main()