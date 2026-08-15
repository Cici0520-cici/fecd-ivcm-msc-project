# FECD MSc Code Package

This folder contains the cleaned code package for the MSc project on automated IVCM corneal layer filtering and exploratory DINOv2 embedding analysis for FECD research.

The package is intentionally smaller than the full backup. It contains the final reproducible scripts and selected small outputs used for thesis reporting. Large raw image folders, Geti upload ZIP files, and archived exploratory work are stored separately in `../FECD_Complete_Backup/`.

## Project Stages

1. **Stage 0: Data extraction and cleaning**
   - Extract IVCM images and metadata from the original dataset.
   - Infer available laterality metadata.
   - Remove exact and near-duplicate images.

2. **Stage 1: Noise/retina filtering**
   - Train a binary classifier to separate clean corneal images from retina/noise/low-quality images.
   - Produce the high-confidence clean cornea manifest used by Stage 2.

3. **Stage 2: Corneal layer classification and Endothelium filtering**
   - Train a four-class corneal layer classifier: Epithelium, Nerve, Stroma, Endothelium.
   - Use patient-level train/validation/test splitting.
   - Run inference on Stage 1 clean corneal images.
   - Select the conservative p_endothelium >= 0.997 Endothelium pool.
   - Perform external validation and QC analysis.

4. **Stage 3: DINOv2 embedding analysis**
   - Extract DINOv2 image embeddings from the p997 Endothelium pool.
   - Generate UMAP/PCA visualisations.
   - Aggregate embeddings at patient and eye level.
   - Explore associations with Guttae grade and TCF4/genotype status.

## Folder Layout

- `Stage0_DataExtractionAndCleaning/`: Stage 0 extraction, metadata, laterality, deduplication scripts.
- `Stage1_NoiseFilter/`: Stage 1 binary clean-cornea/noise classifier scripts.
- `Stage2_CornealLayerClassifier/`: Stage 2 layer classifier, QC, external validation, and final Endothelium pool scripts.
- `Stage3_DINOv2EmbeddingAnalysis/`: DINOv2/ResNet embedding extraction and analysis scripts.
- `selected_outputs/`: Small result files and figures used for thesis reporting.
- `docs/`: Notes and handover material.

## Data Availability

The raw IVCM images and large ZIP packages are not included in this code package. They are stored in the full backup and/or the original NAS/Jackpot project paths. Most scripts use CSV manifests and absolute paths from the original server environment; paths should be updated before re-running on a new machine.

## Main Reported Outputs

- Stage 1 high-confidence clean cornea set: 19,340 images.
- Stage 2 patient-level corneal layer classifier test accuracy: 95.70%.
- Conservative p_endothelium >= 0.997 Endothelium pool: 2,006 images from 65 patients.
- Siraj QC of p997 sample: 199/200 anatomically Endothelium-related; 133/200 suitable for future guttae boundary annotation.
- CornPro external Nerve validation: 97.99%.
- External HRT2/HRT3 labelled layer validation: 89.67% after excluding summary folders.
- DINOv2 ViT-S/14 embeddings: 384-dimensional per-image embeddings with UMAP/clinical exploratory analyses.
