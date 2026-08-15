import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def normalize_idx_to_class(idx_to_class):
    return {int(k): v for k, v in idx_to_class.items()}


def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class EmbeddingDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image_path = row["image_path"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        return self.transform(image), image_path


def main():
    parser = argparse.ArgumentParser(description="Extract 512D ResNet18 embeddings from a predictions CSV.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--input-csv", required=True, help="CSV containing an image_path column")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Model checkpoint. Defaults to checkpoints/patient_level/best_layer_classifier.pth",
    )
    parser.add_argument("--output-csv", default=None, help="Output embeddings CSV")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers")
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    embedding_dir = output_dir / "data" / "embedding_analysis"
    embedding_dir.mkdir(parents=True, exist_ok=True)

    input_csv = Path(args.input_csv)
    df = pd.read_csv(input_csv)
    if "image_path" not in df.columns:
        raise ValueError("Input CSV must contain an image_path column.")

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else output_dir / "checkpoints" / "patient_level" / "best_layer_classifier.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    idx_to_class = normalize_idx_to_class(checkpoint["idx_to_class"])
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    image_size = int(checkpoint.get("image_size", config["training"]["image_size"]))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    model = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    feature_extractor = nn.Sequential(*list(model.children())[:-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    dataset = EmbeddingDataset(df, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(config["inference"]["batch_size"]),
        shuffle=False,
        num_workers=args.num_workers if args.num_workers is not None else int(config["inference"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    embeddings = []
    paths_seen = []
    with torch.no_grad():
        for inputs, image_paths in tqdm(dataloader, desc="Extracting ResNet embeddings"):
            inputs = inputs.to(device)
            feats = feature_extractor(inputs).flatten(1).cpu().numpy()
            embeddings.append(feats)
            paths_seen.extend(list(image_paths))

    emb = np.vstack(embeddings)
    emb_cols = [f"emb_{i:03d}" for i in range(emb.shape[1])]
    emb_df = pd.DataFrame(emb, columns=emb_cols)

    # Keep original metadata columns before embeddings for easier analysis.
    out_df = df.reset_index(drop=True).copy()
    out_df = pd.concat([out_df, emb_df], axis=1)

    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else embedding_dir / f"{input_csv.stem}_resnet18_embeddings.csv"
    )
    out_df.to_csv(output_csv, index=False)

    print(f"Profile: {profile_name}")
    print(f"Device: {device}")
    print(f"Input rows: {len(df)}")
    print(f"Embedding shape: {emb.shape}")
    print(f"Saved embeddings: {output_csv}")


if __name__ == "__main__":
    main()
