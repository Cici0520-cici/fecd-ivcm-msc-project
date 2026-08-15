import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


class ImageDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))
        return self.transform(image), idx


def main():
    parser = argparse.ArgumentParser(description="Extract DINOv2 embeddings from an image CSV.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--model-name", default="dinov2_vits14")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if "image_path" not in df.columns:
        raise ValueError("Input CSV must contain image_path column with absolute image paths.")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading DINOv2:", args.model_name)
    model = torch.hub.load("facebookresearch/dinov2", args.model_name)
    model = model.to(device)
    model.eval()

    dataset = ImageDataset(df, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    embeddings = []
    indices = []

    with torch.no_grad():
        for images, idx in tqdm(loader, desc="Extracting DINOv2 embeddings"):
            images = images.to(device)
            feats = model(images)

            if isinstance(feats, dict):
                feats = feats.get("x_norm_clstoken", None)
                if feats is None:
                    raise RuntimeError("Could not find x_norm_clstoken in DINOv2 output dict.")

            feats = feats.detach().cpu().numpy()
            embeddings.append(feats)
            indices.extend(idx.numpy().tolist())

    emb = np.vstack(embeddings)
    emb_cols = [f"emb_{i:03d}" for i in range(emb.shape[1])]
    emb_df = pd.DataFrame(emb, columns=emb_cols)

    out_df = df.iloc[indices].reset_index(drop=True).copy()
    out_df = pd.concat([out_df, emb_df], axis=1)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    print("DINOv2 embedding extraction complete.")
    print("Input rows:", len(df))
    print("Embedding shape:", emb.shape)
    print("Saved:", output_csv)


if __name__ == "__main__":
    main()

