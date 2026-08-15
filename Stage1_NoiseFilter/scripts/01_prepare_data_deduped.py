import os
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ================= Path configuration =================
# Four Geti-labelled batch CSV files.
CSV_FILES = [
    "/home/schen/data/processed/batch_1_dataset.csv",
    "/home/schen/data/processed/batch_2_dataset.csv",
    "/home/schen/data/processed/batch_3_dataset.csv",
    "/home/schen/data/processed/batch_4_dataset.csv",
]

# Deduplicated full-dataset manifest used as the source of truth.
DEDUPED_CSV_PATH = "/media/pontikos_nas2/ShaneLiu/MSc/For_full_dataset/ivcm_image_metadata_with_time_full_DEDUPED.csv"

# Root folder containing the extracted IVCM images.
RAW_IMAGE_ROOT = "/media/pontikos_nas2/ShaneLiu/MSc/For_full_dataset/ivcm_images_metadata_full"

# Output folder for ImageFolder-style PyTorch training data.
TARGET_BASE_DIR = "/home/schen/FECD_Project/Stage1_NoiseFilter/data"
# ======================================================


def map_label(label_id):
    """Map six/seven-class manual labels into the Stage 1 binary labels."""
    if label_id in [0, 1, 2, 3]:
        return "clean_cornea"
    if label_id in [4, 5]:
        return "noise_retina"
    return None


def copy_images(dataframe, split_name, valid_filenames_map):
    """Copy images into an ImageFolder-style train/val directory."""
    print(f"\nCopying images for split: {split_name}")
    success, missing = 0, 0

    for _, row in tqdm(dataframe.iterrows(), total=len(dataframe)):
        filename = row["filename"]
        label = row["binary_label"]

        nas_relative_path = valid_filenames_map[filename]
        src_path = os.path.join(RAW_IMAGE_ROOT, nas_relative_path)
        dst_dir = os.path.join(TARGET_BASE_DIR, split_name, label)
        dst_path = os.path.join(dst_dir, filename)
        os.makedirs(dst_dir, exist_ok=True)

        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            success += 1
        else:
            missing += 1

    print(f"{split_name} complete. Copied: {success}; missing: {missing}")


def main():
    print("1. Loading deduplicated full-dataset manifest...")
    df_deduped = pd.read_csv(DEDUPED_CSV_PATH)
    df_deduped["filename"] = df_deduped["image_path"].apply(os.path.basename)
    valid_filenames_map = dict(zip(df_deduped["filename"], df_deduped["image_path"]))
    print(f"Loaded {len(valid_filenames_map)} deduplicated valid image records.")

    print("\n2. Loading and merging labelled batch CSV files...")
    dfs = [pd.read_csv(csv) for csv in CSV_FILES]
    df_labels = pd.concat(dfs, ignore_index=True)
    df_labels["filename"] = df_labels["image_path"].apply(os.path.basename)
    print(f"Found {len(df_labels)} labelled records.")

    df_clean = df_labels[df_labels["filename"].isin(valid_filenames_map.keys())].copy()
    print(f"After deduplication filtering, {len(df_clean)} labelled images remain.")

    df_clean["binary_label"] = df_clean["label_id"].apply(map_label)
    df_clean = df_clean.dropna(subset=["binary_label"])

    print("\n3. Splitting train/validation data with an 80/20 stratified split...")
    train_df, val_df = train_test_split(
        df_clean,
        test_size=0.2,
        random_state=42,
        stratify=df_clean["binary_label"],
    )

    copy_images(train_df, "train", valid_filenames_map)
    copy_images(val_df, "val", valid_filenames_map)
    print("\nStage 1 data preparation complete.")


if __name__ == "__main__":
    main()
