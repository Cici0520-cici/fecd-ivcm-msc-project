# Stage 3: DINOv2 Embedding Analysis

This stage extracts image embeddings from the conservative p_endothelium >= 0.997 Endothelium pool and explores image-level, eye-level, and patient-level representations.

## Main Scripts

- `18_extract_dinov2_embeddings.py`: extract 384-dimensional DINOv2 ViT-S/14 embeddings.
- `14_extract_resnet_embeddings.py`: extract ResNet18 penultimate-layer embeddings as a baseline.
- `15_analyze_resnet_embeddings.py`: generic embedding analysis script for PCA/t-SNE/nearest-neighbour examples. Despite the historical filename, it was updated to support generic embedding analysis.

## Main Outputs

Selected outputs are stored under:

- `selected_outputs/embedding_analysis/`
- `selected_outputs/clinical_umap/`

The full raw embedding deliverables are stored in the complete backup because they can be large.
