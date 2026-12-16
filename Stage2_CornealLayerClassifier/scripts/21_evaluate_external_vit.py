"""Evaluate a native ConLayer ViT checkpoint on labeled external HRT images."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from conlayer_models import build_classifier  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    dataset_dir = Path(args.dataset_dir).resolve(strict=True)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error("--output-dir must be empty or absent, to preserve previous results")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_type") != "conlayer_classifier" or checkpoint.get("architecture") != "vit_b_16":
        raise ValueError("Expected a native ConLayer ViT-B/16 classifier checkpoint")
    class_to_idx = {str(k): int(v) for k, v in checkpoint["class_to_idx"].items()}
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    if sorted(class_to_idx.values()) != list(range(len(class_names))):
        raise ValueError("Checkpoint class indices must be contiguous from zero")
    image_size = int(checkpoint["image_size"])
    normalization = checkpoint["normalization"]
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize(normalization["mean"], normalization["std"]),
    ])
    model = build_classifier("vit_b_16", len(class_names), image_size, "random")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    from importlib import import_module
    legacy = import_module("scripts.10_run_external_labeled_layer_validation")
    df, skipped, skipped_summary = legacy.discover_labeled_images(dataset_dir, False)
    unexpected = sorted(set(df["true_layer"]) - set(class_names))
    if unexpected:
        raise ValueError(f"External labels absent from checkpoint: {unexpected}")
    records = df.to_dict("records")
    if not records or set(r["device"].upper() for r in records) - {"HRT2", "HRT3"}:
        raise ValueError("Expected a dataset root containing HRT2/ and HRT3/ directories")
    if {r["device"].upper() for r in records} != {"HRT2", "HRT3"}:
        raise ValueError("Both HRT2 and HRT3 labeled images must be present")

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            tensors = []
            for row in batch:
                try:
                    with Image.open(row["image_path"]) as source:
                        image = source.convert("RGB")
                        image.load()
                    tensors.append(transform(image))
                except Exception as error:
                    raise RuntimeError(f"Cannot read external image: {row['image_path']}") from error
            probabilities = torch.softmax(model(torch.stack(tensors).to(device)), dim=1).cpu()
            for row, probability in zip(batch, probabilities):
                pred = class_names[int(probability.argmax())]
                predictions.append({**row, "predicted_layer": pred, "correct": pred == row["true_layer"],
                                    **{f"p_{name.lower()}": float(probability[class_to_idx[name]]) for name in class_names}})
            print(f"Evaluated {len(predictions)}/{len(records)}", flush=True)

    def metrics(rows):
        truth = [class_to_idx[r["true_layer"]] for r in rows]
        pred = [class_to_idx[r["predicted_layer"]] for r in rows]
        labels = list(range(len(class_names)))
        return {"images": len(rows), "accuracy": accuracy_score(truth, pred),
                "macro_f1": f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
                "confusion_matrix": confusion_matrix(truth, pred, labels=labels).tolist(),
                "classification_report": classification_report(truth, pred, labels=labels,
                    target_names=class_names, output_dict=True, zero_division=0)}

    groups = defaultdict(list)
    for row in predictions:
        groups[row["device"].upper()].append(row)
    results = {"checkpoint": str(checkpoint_path), "dataset_dir": str(dataset_dir),
               "class_order": class_names, "skipped_summary_images": len(skipped_summary),
               "skipped_unmapped_images": len(skipped),
               "overall": metrics(predictions),
               "by_device": {name: metrics(rows) for name, rows in sorted(groups.items())}}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "skipped_unmapped_images.txt").write_text("\n".join(skipped), encoding="utf-8")
    (output_dir / "skipped_summary_images.txt").write_text("\n".join(skipped_summary), encoding="utf-8")
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    for name, item in [("overall", results["overall"]), *results["by_device"].items()]:
        print(f"{name}: n={item['images']} accuracy={item['accuracy']:.4%} macro_f1={item['macro_f1']:.4%}")
    print(f"Skipped images outside the four classes: {len(skipped)}; under summary folders: {len(skipped_summary)}")
    print(f"Results: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
