from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from spikingjelly.activation_based import functional

PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from codex_v1.data.medmnist_data import build_medmnist_loaders, get_dataset_metadata
from codex_v1.data.optical_corruptions import SUPPORTED_CORRUPTIONS
from codex_v1.models.ann_baselines import build_ann_baseline
from codex_v1.models.hybrid_model import OpticalSpikingResNet
from codex_v1.utils.checkpoint import load_checkpoint
from codex_v1.utils.metrics import build_criterion, compute_classification_metrics, prepare_targets


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate robustness under optical corruptions.")
    parser.add_argument("--model-type", type=str, default="hybrid", choices=["hybrid", "resnet18", "resnet50"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default="pathmnist")
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-csv", type=str, default="robustness.csv")
    return parser.parse_args()


def build_model(args, metadata):
    if args.model_type == "hybrid":
        return OpticalSpikingResNet(
            input_channels=metadata.in_channels,
            num_classes=metadata.num_classes,
            time_steps=args.time_steps,
            optical_size=args.image_size,
        )
    return build_ann_baseline(args.model_type, metadata.num_classes, metadata.in_channels)


def evaluate_once(model, loader, criterion, task, device, is_hybrid: bool):
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            targets = prepare_targets(labels.to(device, non_blocking=True), task)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            all_logits.append(outputs.cpu())
            all_targets.append(targets.cpu())
            if is_hybrid:
                functional.reset_net(model)

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_classification_metrics(logits, targets, task)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    metadata = get_dataset_metadata(args.data, image_size=args.image_size)
    model = build_model(args, metadata).to(device)
    load_checkpoint(args.checkpoint, model, device=str(device))
    criterion = build_criterion(metadata.task)
    is_hybrid = args.model_type == "hybrid"

    rows = []
    for corruption_name in SUPPORTED_CORRUPTIONS:
        for severity in range(1, 6):
            _, _, _, test_loader = build_medmnist_loaders(
                data_flag=args.data,
                root=args.data_root,
                batch_size=args.batch_size,
                image_size=args.image_size,
                num_workers=args.num_workers,
                optics_augment_prob=0.0,
                corruption_name=corruption_name,
                corruption_severity=severity,
            )
            metrics = evaluate_once(model, test_loader, criterion, metadata.task, device, is_hybrid=is_hybrid)
            row = {"corruption": corruption_name, "severity": severity, **metrics}
            rows.append(row)
            print(
                f"{corruption_name:<14} severity={severity} "
                f"acc={metrics['acc']:.2f}% auc={metrics['auc']:.4f} loss={metrics['loss']:.4f}"
            )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["corruption", "severity", "acc", "auc", "loss"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
