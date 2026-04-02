from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from codex_v1.data.medmnist_data import build_medmnist_loaders, get_dataset_metadata
from codex_v1.models.ann_baselines import build_ann_baseline
from codex_v1.models.hybrid_model import OpticalSpikingResNet
from codex_v1.utils.checkpoint import load_checkpoint
from codex_v1.utils.energy import EnergyProfiler


def parse_args():
    parser = argparse.ArgumentParser(description="Compare ANN and hybrid SNN energy proxies.")
    parser.add_argument("--data", type=str, default="pathmnist")
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--hybrid-checkpoint", type=str, default="")
    parser.add_argument("--resnet18-checkpoint", type=str, default="")
    parser.add_argument("--resnet50-checkpoint", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-batches", type=int, default=3)
    parser.add_argument("--output-json", type=str, default="energy_report.json")
    return parser.parse_args()


def average_profile(model, loader, device, num_batches: int):
    profiler = EnergyProfiler(model)
    totals = {"mac_ops": 0.0, "ac_ops": 0.0, "total_energy_pj": 0.0}
    count = 0
    result = None
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        result = profiler.profile(images)
        for key in totals:
            totals[key] += float(result[key])
        count += 1
        if count >= num_batches:
            break
    for key in totals:
        totals[key] /= max(1, count)
    totals["notes"] = result["notes"] if result is not None else ""
    return totals


def build_models(metadata, args, device):
    models = {
        "hybrid": OpticalSpikingResNet(
            input_channels=metadata.in_channels,
            num_classes=metadata.num_classes,
            time_steps=args.time_steps,
            optical_size=args.image_size,
        ).to(device),
        "resnet18": build_ann_baseline("resnet18", metadata.num_classes, metadata.in_channels).to(device),
        "resnet50": build_ann_baseline("resnet50", metadata.num_classes, metadata.in_channels).to(device),
    }
    checkpoints = {
        "hybrid": args.hybrid_checkpoint,
        "resnet18": args.resnet18_checkpoint,
        "resnet50": args.resnet50_checkpoint,
    }
    for key, checkpoint in checkpoints.items():
        if checkpoint:
            load_checkpoint(checkpoint, models[key], device=str(device))
    return models


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    metadata = get_dataset_metadata(args.data, image_size=args.image_size)
    _, _, val_loader, _ = build_medmnist_loaders(
        data_flag=args.data,
        root=args.data_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        optics_augment_prob=0.0,
    )

    models = build_models(metadata, args, device)
    report = {}
    for name, model in models.items():
        profile = average_profile(model, val_loader, device, args.num_batches)
        report[name] = profile
        print(
            f"{name:<8} mac_ops={profile['mac_ops']:.3e} "
            f"ac_ops={profile['ac_ops']:.3e} total_energy_pj={profile['total_energy_pj']:.3e}"
        )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
