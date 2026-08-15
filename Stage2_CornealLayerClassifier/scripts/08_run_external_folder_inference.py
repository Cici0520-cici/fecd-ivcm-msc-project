import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


class ExternalImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, str(image_path)


def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def normalize_idx_to_class(idx_to_class):
    return {int(k): v for k, v in idx_to_class.items()}


def find_images(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    return sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def main():
    parser = argparse.ArgumentParser(description="Run Stage2 classifier on an external image folder.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--image-dir", required=True, help="Folder containing external images")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Model checkpoint. Defaults to checkpoints/patient_level/best_layer_classifier.pth",
    )
    parser.add_argument("--expected-label", default="Nerve", help="Known label for the external dataset")
    parser.add_argument("--output-name", default="cornpro_external_inference", help="Output file prefix")
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    output_dir = Path(paths["output_dir"])
    prediction_dir = output_dir / "data" / "external_validation"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else output_dir / "checkpoints" / "patient_level" / "best_layer_classifier.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = normalize_idx_to_class(checkpoint["idx_to_class"])
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    if args.expected_label not in class_to_idx:
        raise ValueError(f"Expected label '{args.expected_label}' not in classes: {class_names}")

    image_paths = find_images(args.image_dir)
    if not image_paths:
        raise RuntimeError(f"No images found under: {args.image_dir}")

    image_size = int(checkpoint.get("image_size", config["training"]["image_size"]))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = ExternalImageDataset(image_paths, transform)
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
    print(f"Image dir: {args.image_dir}")
    print(f"Images found: {len(image_paths)}")
    print(f"Expected label: {args.expected_label}")

    rows = []
    with torch.no_grad():
        for inputs, paths_batch in tqdm(dataloader, desc="External inference"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            for path, pred_idx, prob_row in zip(paths_batch, preds, probs):
                row = {
                    "image_path": path,
                    "predicted_layer": idx_to_class[int(pred_idx)],
                    "expected_label": args.expected_label,
                    "is_correct": idx_to_class[int(pred_idx)] == args.expected_label,
                }
                for class_name in class_names:
                    row[f"p_{class_name.lower()}"] = float(prob_row[class_to_idx[class_name]])
                rows.append(row)

    df = pd.DataFrame(rows)
    prediction_path = prediction_dir / f"{args.output_name}_predictions.csv"
    summary_path = prediction_dir / f"{args.output_name}_summary.json"
    df.to_csv(prediction_path, index=False)

    counts = df["predicted_layer"].value_counts().to_dict()
    correct = int(df["is_correct"].sum())
    total = int(len(df))
    summary = {
        "profile": profile_name,
        "checkpoint": str(checkpoint_path),
        "image_dir": str(args.image_dir),
        "expected_label": args.expected_label,
        "total_images": total,
        "correct_images": correct,
        "accuracy": float(correct / total) if total else 0.0,
        "predicted_layer_counts": counts,
        "prediction_csv": str(prediction_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("External validation complete.")
    print(f"Accuracy as {args.expected_label}: {correct}/{total} = {summary['accuracy'] * 100:.2f}%")
    print(f"Predicted layer counts: {counts}")
    print(f"Predictions: {prediction_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
