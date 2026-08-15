import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LAYER_MAP = {
    "epi": "Epithelium",
    "epithelium": "Epithelium",
    "nerve": "Nerve",
    "stroma": "Stroma",
    "endo": "Endothelium",
    "endothelium": "Endothelium",
}


def load_config(config_path, profile):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    profile_name = profile or config.get("active_profile", "linux")
    if profile_name not in config["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Available: {list(config['profiles'])}")

    paths = config["profiles"][profile_name]
    return config, paths, profile_name


def build_model(num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def normalize_idx_to_class(idx_to_class):
    return {int(k): v for k, v in idx_to_class.items()}


def discover_labeled_images(dataset_dir, include_summary):
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    rows = []
    skipped = []
    skipped_summary = []
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        rel_parts = path.relative_to(dataset_dir).parts
        if not include_summary and any(part.strip().lower() == "summary" for part in rel_parts[:-1]):
            skipped_summary.append(str(path))
            continue

        label_name = None
        label_folder = None
        for part in rel_parts[:-1]:
            normalized = part.strip().lower()
            if normalized in LAYER_MAP:
                label_name = LAYER_MAP[normalized]
                label_folder = part
                break

        if not label_name:
            skipped.append(str(path))
            continue

        # Expected layout: root/HRT2_or_HRT3/disease/patient/layer/image
        device = rel_parts[0] if len(rel_parts) >= 1 else ""
        disease = rel_parts[1] if len(rel_parts) >= 2 else ""
        patient = rel_parts[2] if len(rel_parts) >= 3 else ""

        rows.append(
            {
                "image_path": str(path),
                "relative_path": str(path.relative_to(dataset_dir)),
                "true_layer": label_name,
                "label_folder": label_folder,
                "device": device,
                "disease": disease,
                "patient_folder": patient,
            }
        )

    if not rows:
        raise RuntimeError(
            "No labeled images found. Expected layer folders named epi, nerve, stroma, or endo."
        )

    return pd.DataFrame(rows), skipped, skipped_summary


class LabeledExternalDataset(Dataset):
    def __init__(self, dataframe, class_to_idx, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.class_to_idx = class_to_idx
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

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[row["true_layer"]]
        return image, label, image_path


def add_group_accuracy(df, group_col):
    if group_col not in df.columns:
        return []
    rows = []
    for group_value, group_df in df.groupby(group_col):
        rows.append(
            {
                group_col: group_value,
                "n_images": int(len(group_df)),
                "accuracy": float(group_df["is_correct"].mean()) if len(group_df) else 0.0,
            }
        )
    return sorted(rows, key=lambda x: str(x[group_col]))


def main():
    parser = argparse.ArgumentParser(description="Run Stage2 validation on an external labeled layer dataset.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument("--dataset-dir", required=True, help="Extracted external dataset folder")
    parser.add_argument(
        "--include-summary-folders",
        action="store_true",
        help="Include folders named summary. By default they are excluded because they are dataset summary/aggregate folders, not disease categories.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Model checkpoint. Defaults to checkpoints/patient_level/best_layer_classifier.pth",
    )
    parser.add_argument("--output-name", default="ivcm2025_external_labeled", help="Output file prefix")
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

    df, skipped, skipped_summary = discover_labeled_images(args.dataset_dir, args.include_summary_folders)
    df = df[df["true_layer"].isin(class_names)].reset_index(drop=True)

    image_size = int(checkpoint.get("image_size", config["training"]["image_size"]))
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = LabeledExternalDataset(df, class_to_idx, transform)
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
    print(f"Dataset dir: {args.dataset_dir}")
    print(f"Labeled images found: {len(df)}")
    print(f"Skipped images without layer folder: {len(skipped)}")
    print(f"Skipped images under summary folders: {len(skipped_summary)}")
    print(f"Class counts: {df['true_layer'].value_counts().to_dict()}")

    rows = []
    with torch.no_grad():
        for inputs, labels, image_paths in tqdm(dataloader, desc="External labeled validation"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            for image_path, true_idx, pred_idx, prob_row in zip(image_paths, labels.numpy(), preds, probs):
                source_row = df[df["image_path"] == image_path].iloc[0].to_dict()
                pred_layer = idx_to_class[int(pred_idx)]
                true_layer = idx_to_class[int(true_idx)]
                out = {
                    **source_row,
                    "predicted_layer": pred_layer,
                    "is_correct": pred_layer == true_layer,
                }
                for class_name in class_names:
                    out[f"p_{class_name.lower()}"] = float(prob_row[class_to_idx[class_name]])
                rows.append(out)

    pred_df = pd.DataFrame(rows)
    y_true = [class_to_idx[x] for x in pred_df["true_layer"]]
    y_pred = [class_to_idx[x] for x in pred_df["predicted_layer"]]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    predictions_path = prediction_dir / f"{args.output_name}_predictions.csv"
    confusion_path = prediction_dir / f"{args.output_name}_confusion_matrix.csv"
    summary_path = prediction_dir / f"{args.output_name}_summary.json"
    skipped_path = prediction_dir / f"{args.output_name}_skipped_images.txt"
    skipped_summary_path = prediction_dir / f"{args.output_name}_skipped_summary_folder_images.txt"

    pred_df.to_csv(predictions_path, index=False)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(confusion_path)
    skipped_path.write_text("\n".join(skipped), encoding="utf-8")
    skipped_summary_path.write_text("\n".join(skipped_summary), encoding="utf-8")

    summary = {
        "profile": profile_name,
        "checkpoint": str(checkpoint_path),
        "dataset_dir": str(args.dataset_dir),
        "total_images": int(len(pred_df)),
        "overall_accuracy": float(pred_df["is_correct"].mean()) if len(pred_df) else 0.0,
        "class_counts": pred_df["true_layer"].value_counts().to_dict(),
        "predicted_layer_counts": pred_df["predicted_layer"].value_counts().to_dict(),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy_by_device": add_group_accuracy(pred_df, "device"),
        "accuracy_by_disease": add_group_accuracy(pred_df, "disease"),
        "n_skipped_images_without_layer_folder": len(skipped),
        "n_skipped_images_under_summary_folders": len(skipped_summary),
        "included_summary_folders": bool(args.include_summary_folders),
        "outputs": {
            "predictions": str(predictions_path),
            "confusion_matrix": str(confusion_path),
            "summary": str(summary_path),
            "skipped_images": str(skipped_path),
            "skipped_summary_folder_images": str(skipped_summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("External labeled validation complete.")
    print(f"Overall accuracy: {summary['overall_accuracy'] * 100:.2f}%")
    print(f"Predicted layer counts: {summary['predicted_layer_counts']}")
    print(f"Predictions: {predictions_path}")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
