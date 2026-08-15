# Reproducibility Notes

- The code was developed and run mainly on the remote Jackpot Linux/GPU environment.
- Many original scripts contain absolute paths to `/home/schen/FECD_Project/` and `/media/pontikos_nas2/ShaneLiu/MSc/`.
- Before re-running, update paths in configuration files or command-line arguments.
- Raw IVCM images are not included in this submission package.
- The complete backup contains large datasets, QC ZIP files, model checkpoints, raw embeddings, and archived exploratory work.
- DINOv2 was loaded successfully via `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")`.
- DINOv3 was attempted but pretrained weight download was blocked by HTTP 403 in the available server environment, so DINOv2 was used for final exploratory embedding analysis.
