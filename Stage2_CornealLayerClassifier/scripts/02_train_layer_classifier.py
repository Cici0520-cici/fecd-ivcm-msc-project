import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LayerDataset(Dataset):
    def __init__(self, manifest, raw_image_root, class_to_idx, transform=None):
        self.manifest = manifest.reset_index(drop=True)
        self.raw_image_root = raw_image_root
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        image_path = os.path.join(self.raw_image_root, str(row["image_path"]))
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[row["label_name"]]
        return image, label


def build_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def run_eval(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def scan_endothelium_threshold(y_true, probs, endothelium_idx, target_precision):
    true_positive_class = y_true == endothelium_idx
    endothelium_probs = probs[:, endothelium_idx]
    candidates = []

    for threshold in np.linspace(0.0, 1.0, 1001):
        predicted_positive = endothelium_probs >= threshold
        predicted_count = int(predicted_positive.sum())
        if predicted_count == 0:
            continue

        tp = int((predicted_positive & true_positive_class).sum())
        fp = int((predicted_positive & ~true_positive_class).sum())
        fn = int((~predicted_positive & true_positive_class).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        candidates.append(
            {
                "threshold": float(round(threshold, 3)),
                "precision": float(precision),
                "recall": float(recall),
                "predicted_count": predicted_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    if not candidates:
        return {
            "threshold": 1.0,
            "precision": 0.0,
            "recall": 0.0,
            "predicted_count": 0,
            "tp": 0,
            "fp": 0,
            "fn": int(true_positive_class.sum()),
            "target_precision_met": False,
        }

    passing = [item for item in candidates if item["precision"] >= target_precision]
    if passing:
        best = sorted(passing, key=lambda x: (x["recall"], x["precision"], -x["threshold"]), reverse=True)[0]
        best["target_precision_met"] = True
        return best

    best = sorted(candidates, key=lambda x: (x["precision"], x["recall"], -x["threshold"]), reverse=True)[0]
    best["target_precision_met"] = False
    return best


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def resolve_manifest_dir(output_dir, manifest_dir_arg):
    if not manifest_dir_arg:
        return output_dir / "data" / "manifests"

    manifest_dir = Path(manifest_dir_arg)
    if manifest_dir.is_absolute():
        return manifest_dir
    return output_dir / manifest_dir


def main():
    parser = argparse.ArgumentParser(description="Train Stage2 corneal layer classifier.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--profile", default=None, help="Config profile: linux or windows")
    parser.add_argument(
        "--manifest-dir",
        default=None,
        help="Manifest directory. Defaults to data/manifests. Relative paths are resolved under output_dir.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name. If set, checkpoints and reports are saved under subfolders with this name.",
    )
    args = parser.parse_args()

    config, paths, profile_name = load_config(args.config, args.profile)
    train_cfg = config["training"]
    set_seed(int(train_cfg["seed"]))

    output_dir = Path(paths["output_dir"])
    manifest_dir = resolve_manifest_dir(output_dir, args.manifest_dir)
    checkpoint_dir = output_dir / "checkpoints"
    report_dir = output_dir / "reports"
    if args.run_name:
        checkpoint_dir = checkpoint_dir / args.run_name
        report_dir = report_dir / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(manifest_dir / "train_layers.csv")
    val_df = pd.read_csv(manifest_dir / "val_layers.csv")
    test_df = pd.read_csv(manifest_dir / "test_layers.csv")

    class_names = [config["layer_labels"][str(i)] for i in sorted(map(int, config["layer_labels"].keys()))]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    endothelium_idx = class_to_idx["Endothelium"]

    image_size = int(train_cfg["image_size"])
    data_transforms = {
        "train": transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }

    datasets = {
        "train": LayerDataset(train_df, paths["raw_image_root"], class_to_idx, data_transforms["train"]),
        "val": LayerDataset(val_df, paths["raw_image_root"], class_to_idx, data_transforms["eval"]),
        "test": LayerDataset(test_df, paths["raw_image_root"], class_to_idx, data_transforms["eval"]),
    }
    dataloaders = {
        split: DataLoader(
            dataset,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=(split == "train"),
            num_workers=int(train_cfg["num_workers"]),
            pin_memory=torch.cuda.is_available(),
        )
        for split, dataset in datasets.items()
    }

    class_counts = train_df["label_name"].value_counts().reindex(class_names).fillna(0).astype(float)
    if (class_counts == 0).any():
        missing_classes = class_counts[class_counts == 0].index.tolist()
        raise RuntimeError(f"The training split has no samples for these classes: {missing_classes}")
    class_weights = class_counts.sum() / (len(class_names) * class_counts)
    class_weights_tensor = torch.tensor(class_weights.values, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Profile: {profile_name}")
    print(f"Device: {device}")
    print(f"Classes: {class_to_idx}")
    print(f"Manifest dir: {manifest_dir}")
    if args.run_name:
        print(f"Run name: {args.run_name}")
    print(f"Train/val/test: {len(train_df)} / {len(val_df)} / {len(test_df)}")

    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    history = []

    for epoch in range(int(train_cfg["num_epochs"])):
        print(f"\nEpoch {epoch + 1}/{train_cfg['num_epochs']}")
        print("-" * 20)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in tqdm(dataloaders[phase], desc=phase):
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = torch.argmax(outputs, dim=1)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += int((preds == labels).sum().item())

            epoch_loss = running_loss / len(datasets[phase])
            epoch_acc = running_corrects / len(datasets[phase])
            print(f"{phase} loss: {epoch_loss:.4f} acc: {epoch_acc:.4f}")
            history.append(
                {
                    "epoch": epoch + 1,
                    "phase": phase,
                    "loss": float(epoch_loss),
                    "accuracy": float(epoch_acc),
                }
            )

            if phase == "val" and epoch_acc > best_val_acc:
                best_val_acc = epoch_acc
                best_state = copy.deepcopy(model.state_dict())
                print(f"New best validation accuracy: {best_val_acc:.4f}")

    model.load_state_dict(best_state)

    val_true, val_pred, val_probs = run_eval(model, dataloaders["val"], device)
    test_true, test_pred, test_probs = run_eval(model, dataloaders["test"], device)

    target_precision = float(train_cfg["endothelium_precision_target"])
    threshold_info = scan_endothelium_threshold(
        y_true=val_true,
        probs=val_probs,
        endothelium_idx=endothelium_idx,
        target_precision=target_precision,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        test_true,
        test_pred,
        labels=list(range(len(class_names))),
        zero_division=0,
    )

    test_report = classification_report(
        test_true,
        test_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(test_true, test_pred, labels=list(range(len(class_names))))

    metrics = {
        "profile": profile_name,
        "run_name": args.run_name,
        "manifest_dir": str(manifest_dir),
        "best_val_accuracy": float(best_val_acc),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "endothelium_threshold": threshold_info,
        "test_report": test_report,
        "test_confusion_matrix": cm.tolist(),
        "test_per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(class_names))
        },
        "history": history,
    }

    checkpoint_path = checkpoint_dir / "best_layer_classifier.pth"
    torch.save(
        {
            "model_state_dict": best_state,
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "best_val_accuracy": float(best_val_acc),
            "endothelium_threshold": threshold_info["threshold"],
            "endothelium_threshold_info": threshold_info,
            "image_size": image_size,
            "config": config,
        },
        checkpoint_path,
    )

    save_json(metrics, report_dir / "stage2_training_metrics.json")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        report_dir / "stage2_test_confusion_matrix.csv"
    )

    print("\nTraining complete.")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved metrics: {report_dir / 'stage2_training_metrics.json'}")
    print(f"Selected Endothelium threshold: {threshold_info}")


if __name__ == "__main__":
    main()
