# Stage 2: Corneal Layer Classifier and Endothelium Filter

This stage trains a four-class corneal layer classifier and uses it to select Endothelium images for downstream FECD/guttae analysis.

## Classes

- Epithelium
- Nerve
- Stroma
- Endothelium

## Main Scripts

- `01_prepare_layer_data.py`: prepare image-level layer classification manifests.
- `06_prepare_layer_data_patient_split.py`: prepare patient-level train/validation/test manifests.
- `02_train_layer_classifier.py`: train the ResNet18 four-class classifier.
- `03_run_endothelium_inference.py`: run inference on Stage 1 clean corneal images.
- `07_analyze_patient_level_split_distribution.py`: verify patient distribution and no patient overlap.
- `08_run_external_folder_inference.py`: validate on an external folder with known expected label, e.g. CornPro Nerve.
- `10_run_external_labeled_layer_validation.py`: validate on an externally labelled corneal layer dataset.
- `11_summarize_external_validation_cohort.py`: summarise external validation by device/disease/patient.
- `12_prepare_folder_qc_package.py`: create folder-based QC packages for clinical review.
- `13_count_folder_qc_results.py`: count returned folder QC labels.
- `16_analyze_folder_qc_with_thresholds.py`: merge QC labels with model probabilities and scan thresholds.
- `17_create_final_endothelium_pool.py`: create the final p_endothelium >= 0.997 Endothelium pool.

## Main Results

Selected result files are stored under:

- `selected_outputs/stage2_layer_classifier/`
- `selected_outputs/stage2_qc_final_pool/`
- `selected_outputs/external_validation/`
