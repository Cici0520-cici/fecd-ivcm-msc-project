# Stage 1: Noise/Retina Filter

This stage trains and applies a binary classifier to separate clean corneal IVCM images from retina/noise/low-quality images.

## Label Mapping

- Clean cornea: Epithelium, Nerve, Stroma, Endothelium
- Noise/non-corneal: Retina, LowQuality

## Scripts

- `01_prepare_data_deduped.py`: prepare the binary training dataset from labelled data.
- `02_train_noise_filter.py`: train the Stage 1 binary classifier.
- `03_run_inference.py`: apply the trained classifier to the deduplicated full dataset and create the high-confidence clean cornea CSV.

## Key Output

The high-confidence clean cornea manifest is stored in:

`selected_outputs/stage1_noise_filter/pure_cornea_dataset_safe.csv`

This manifest was used as the input for Stage 2.
