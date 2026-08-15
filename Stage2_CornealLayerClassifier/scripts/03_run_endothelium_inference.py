import argparse
import json
import os
import random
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


class InferenceDataset(Dataset):
    def __init__(self, dataframe, raw_image_root, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.raw_image_root = raw_image_root
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        rel_path = str(row["image_path"])
        full_path = os.path.join(self.raw_image_root, rel_path)
        try:
            image = Image.open(full_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, rel_path


def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def normalize_idx_to_class(idx_to_class):
    return {int(k): v for k, v in idx_to_class.items()}


def main():
    parser = argparse.ArgumentParser(description="Run Stage2 Endothelium inference.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--checkpoint", default=None, help="Path to trained checkpoint")
    parser.add_argument("--threshold", type=float, default=None, help="Override Endothelium threshold")
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    data_dir = output_dir / "data"
    prediction_dir = data_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else output_dir / "checkpoints" / "best_layer_classifier.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = normalize_idx_to_class(checkpoint["idx_to_class"])
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    endothelium_idx = class_to_idx["Endothelium"]
    threshold = args.threshold
    if threshold is None:
        threshold = float(checkpoint.get("endothelium_threshold", 0.95))

    image_size = int(checkpoint.get("image_size", config["training"]["image_size"]))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    df = pd.read_csv(paths["stage1_clean_csv"])
    if "image_path" not in df.columns:
        raise ValueError("Stage1 clean CSV must contain an 'image_path' column.")

    dataset = InferenceDataset(df, paths["raw_image_root"], transform)
    dataloader = DataLoader(
        dataset,
        batch_size=int(config["inference"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["inference"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Profile: {profile_name}")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Endothelium threshold: {threshold}")
    print(f"Images to scan: {len(df)}")

    rows = []
    with torch.no_grad():
        for inputs, rel_paths in tqdm(dataloader, desc="Scanning Stage1 clean cornea"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            for rel_path, pred_idx, prob_row in zip(rel_paths, preds, probs):
                row = {
                    "image_path": rel_path,
                    "predicted_layer": idx_to_class[int(pred_idx)],
                    "p_epithelium": float(prob_row[class_to_idx["Epithelium"]]),
                    "p_nerve": float(prob_row[class_to_idx["Nerve"]]),
                    "p_stroma": float(prob_row[class_to_idx["Stroma"]]),
                    "p_endothelium": float(prob_row[endothelium_idx]),
                }
                row["is_high_conf_endothelium"] = bool(
                    row["predicted_layer"] == "Endothelium"
                    and row["p_endothelium"] >= threshold
                )
                rows.append(row)

    df_predictions = pd.DataFrame(rows)
    df_all = df.merge(df_predictions, on="image_path", how="left")
    df_high_conf = df_all[df_all["is_high_conf_endothelium"] == True].copy()
    df_other = df_all[df_all["is_high_conf_endothelium"] != True].copy()

    all_path = prediction_dir / "stage2_all_layer_predictions.csv"
    high_conf_path = prediction_dir / "stage2_endothelium_high_conf.csv"
    review_path = prediction_dir / "stage2_endothelium_review_sample.csv"
    summary_path = prediction_dir / "stage2_inference_summary.json"

    df_all.to_csv(all_path, index=False)
    df_high_conf.to_csv(high_conf_path, index=False)

    seed = int(config["training"]["seed"])
    random.seed(seed)
    high_n = min(int(config["inference"]["review_high_conf_count"]), len(df_high_conf))
    other_n = min(int(config["inference"]["review_other_count"]), len(df_other))

    review_parts = []
    if high_n:
        sample = df_high_conf.sample(n=high_n, random_state=seed).copy()
        sample["review_group"] = "high_conf_endothelium"
        review_parts.append(sample)
    if other_n:
        sample = df_other.sample(n=other_n, random_state=seed).copy()
        sample["review_group"] = "not_high_conf_endothelium"
        review_parts.append(sample)

    if review_parts:
        pd.concat(review_parts, ignore_index=True).to_csv(review_path, index=False)
    else:
        pd.DataFrame().to_csv(review_path, index=False)

    summary = {
        "profile": profile_name,
        "checkpoint": str(checkpoint_path),
        "threshold": threshold,
        "total_images": int(len(df_all)),
        "high_conf_endothelium_count": int(len(df_high_conf)),
        "review_high_conf_count": int(high_n),
        "review_other_count": int(other_n),
        "outputs": {
            "all_predictions": str(all_path),
            "high_conf_endothelium": str(high_conf_path),
            "review_sample": str(review_path),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Inference complete.")
    print(f"All predictions: {all_path}")
    print(f"High-conf Endothelium: {high_conf_path}")
    print(f"Review sample: {review_path}")
    print(f"High-conf Endothelium count: {len(df_high_conf)}")


if __name__ == "__main__":
    main()
