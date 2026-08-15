import os

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ================= Inference configuration =================
DEDUPED_CSV_PATH = "/media/pontikos_nas2/ShaneLiu/MSc/For_full_dataset/ivcm_image_metadata_with_time_full_DEDUPED.csv"
RAW_IMAGE_ROOT = "/media/pontikos_nas2/ShaneLiu/MSc/For_full_dataset/ivcm_images_metadata_full"
MODEL_PATH = "/home/schen/FECD_Project/Stage1_NoiseFilter/best_noise_filter.pth"
OUTPUT_CLEAN_CSV = "/home/schen/FECD_Project/Stage1_NoiseFilter/pure_cornea_dataset_safe.csv"

BATCH_SIZE = 128
NUM_WORKERS = 8
NOISE_THRESHOLD = 0.95
NOISE_CLASS_INDEX = 1

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# ===========================================================


class IVCMDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.dataframe = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_rel_path = self.dataframe.iloc[idx]["image_path"]
        img_path = os.path.join(self.img_dir, img_rel_path)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224))

        if self.transform:
            image = self.transform(image)

        return image, img_rel_path


def main():
    print(f"Using device: {DEVICE}")
    print("1. Loading Stage 1 noise-filter model...")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    print("2. Loading deduplicated full-dataset manifest...")
    df = pd.read_csv(DEDUPED_CSV_PATH)
    print(f"Images to process: {len(df)}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = IVCMDataset(df, RAW_IMAGE_ROOT, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print(f"3. Running inference with noise threshold: {NOISE_THRESHOLD}")
    results = []

    with torch.no_grad():
        for inputs, paths in tqdm(dataloader, desc="Scanning images"):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            noise_probs = probs[:, NOISE_CLASS_INDEX].cpu().numpy()

            for path, prob in zip(paths, noise_probs):
                final_class = "noise_retina" if prob > NOISE_THRESHOLD else "clean_cornea"
                results.append({"image_path": path, "predicted_class": final_class})

    print("\n4. Saving clean-cornea manifest...")
    df_results = pd.DataFrame(results)
    df_final = pd.merge(df, df_results, on="image_path", how="left")

    df_pure_cornea = df_final[df_final["predicted_class"] == "clean_cornea"].copy()
    df_pure_cornea.drop(columns=["predicted_class"], inplace=True)
    os.makedirs(os.path.dirname(OUTPUT_CLEAN_CSV), exist_ok=True)
    df_pure_cornea.to_csv(OUTPUT_CLEAN_CSV, index=False)

    print("-" * 30)
    print("Stage 1 filtering complete.")
    print(f"Threshold: {NOISE_THRESHOLD}")
    print(f"Remaining clean corneal images: {len(df_pure_cornea)}")
    print(f"Saved CSV: {OUTPUT_CLEAN_CSV}")


if __name__ == "__main__":
    main()
