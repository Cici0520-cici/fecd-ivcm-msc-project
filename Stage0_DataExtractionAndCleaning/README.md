# Stage0 Data Extraction and Cleaning

This stage converts the original DICOM image library into PNG images and metadata tables, then removes exact and near-duplicate images.

## Scripts

1. `01_extract_ivcm_images.py`
   - Extracts pixel images and embedded private JPEG images from DICOM files.
   - Saves image-level metadata including patient/study/series identifiers, laterality fields, and image hashes.

2. `02_extract_raw_series_metadata.py`
   - Extracts raw-series metadata including image laterality and private acquisition timestamp.

3. `03_infer_laterality_by_time.py`
   - Exploratory timestamp-based laterality inference.
   - Final p>=0.997 eye-level analysis mainly used conservative laterality propagation from direct/private DICOM evidence.

4. `04_deduplicate_images.py`
   - Removes exact duplicates using SHA-256 hashes.
   - Removes near-duplicates using perceptual hash distance.
   - Produces the final deduplicated manifest.

5. `05_create_patient_kfold_splits.py`
   - Early patient-level K-fold split utility.
   - Kept for reproducibility, but not the main Stage2 patient-level train/validation/test split script.

## Main Stage0 outputs

Full output CSVs are stored in the complete backup, not necessarily in this submission folder:

- `ivcm_image_metadata_full.csv`
- `ivcm_image_metadata_with_time_full.csv`
- `ivcm_image_metadata_with_time_full_DEDUPED.csv`
- `raw_series_laterality_full.csv`
- `removed_images_log.csv`
- `distribution_analysis.csv`
