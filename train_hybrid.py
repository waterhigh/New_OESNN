from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.optim as optim
from spikingjelly.activation_based import functional

PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from codex_v1.data.medmnist_data import build_medmnist_loaders
from codex_v1.models.hybrid_model import OpticalSpikingResNet
from codex_v1.models.optical_frontend import MODE_PRESETS, OPTICAL_VARIANTS, ROUTING_STRATEGIES
from codex_v1.utils.checkpoint import load_checkpoint, save_checkpoint
from codex_v1.utils.metrics import build_criterion, compute_classification_metrics, prepare_targets
from codex_v1.utils.seed import seed_everything


def parse_int_sequence(value: str) -> Sequence[int]:
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the physics-guided optical SNN on MedMNIST.")
    parser.add_argument("--data", type=str, default="pathmnist")
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--optics-augment-prob", type=float, default=0.35)
    parser.add_argument("--output-dir", type=str, default="./outputs_hybrid")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--stage-channels", type=str, default="64,128,256,512")
    parser.add_argument("--blocks-per-stage", type=str, default="2,2,2,2")
    parser.add_argument("--head-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--optical-variant", type=str, default="full", choices=list(OPTICAL_VARIANTS))
    parser.add_argument("--mode-preset", type=str, default="full", choices=list(MODE_PRESETS))
    parser.add_argument("--routing-strategy", type=str, default="learned", choices=list(ROUTING_STRATEGIES))
    parser.add_argument("--disable-optical", action="store_true")
    parser.add_argument("--disable-raw-input", action="store_true")
    parser.add_argument("--freeze-w0", action="store_true")
    parser.add_argument("--freeze-gain", action="store_true")
    parser.add_argument("--disable-temporal-attention", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    return parser


def evaluate(model, loader, criterion, task, device):
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            targets = prepare_targets(labels.to(device, non_blocking=True), task)

            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            all_logits.append(outputs.detach().cpu())
            all_targets.append(targets.detach().cpu())
            functional.reset_net(model)

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_classification_metrics(logits, targets, task)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def build_model_from_args(args, num_classes: int, input_channels: int):
    stage_channels = parse_int_sequence(args.stage_channels)
    blocks_per_stage = parse_int_sequence(args.blocks_per_stage)
    return OpticalSpikingResNet(
        input_channels=input_channels,
        num_classes=num_classes,
        time_steps=args.time_steps,
        optical_size=args.image_size,
        stage_channels=stage_channels,
        blocks_per_stage=blocks_per_stage,
        head_dim=args.head_dim,
        dropout=args.dropout,
        enable_optical=not args.disable_optical,
        use_raw_input=not args.disable_raw_input,
        optical_variant=args.optical_variant,
        mode_preset=args.mode_preset,
        routing_strategy=args.routing_strategy,
        learnable_w0=not args.freeze_w0,
        learnable_gain=not args.freeze_gain,
        use_temporal_attention=not args.disable_temporal_attention,
    )


def main():
    args = build_argparser().parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        model = build_model_from_args(args, num_classes=9, input_channels=3).to(device)
        dummy = torch.rand(2, 3, args.image_size, args.image_size, device=device)
        logits, aux = model(dummy, return_aux=True)
        print("dry_run_logits_shape", tuple(logits.shape))
        print("dry_run_gate_shape", None if aux["mode_gates"] is None else tuple(aux["mode_gates"].shape))
        print("dry_run_w0", None if aux["w0"] is None else [round(float(v), 4) for v in aux["w0"]])
        print("dry_run_config", json.dumps(model.config_dict(), indent=2))
        functional.reset_net(model)
        return

    metadata, train_loader, val_loader, test_loader = build_medmnist_loaders(
        data_flag=args.data,
        root=args.data_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        optics_augment_prob=args.optics_augment_prob,
    )

    model = build_model_from_args(args, num_classes=metadata.num_classes, input_channels=metadata.in_channels).to(device)
    criterion = build_criterion(metadata.task)

    decay_params = []
    no_decay_params = []
    no_decay_names = model.no_weight_decay_param_names()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in no_decay_names:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer=optimizer, scheduler=scheduler, device=str(device))
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_acc = float(checkpoint.get("metrics", {}).get("acc", 0.0))

    history = []
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        all_logits = []
        all_targets = []

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            targets = prepare_targets(labels.to(device, non_blocking=True), metadata.task)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            all_logits.append(outputs.detach().cpu())
            all_targets.append(targets.detach().cpu())
            functional.reset_net(model)

        scheduler.step()

        train_logits = torch.cat(all_logits, dim=0)
        train_targets = torch.cat(all_targets, dim=0)
        train_metrics = compute_classification_metrics(train_logits, train_targets, metadata.task)
        train_metrics["loss"] = total_loss / max(1, len(train_loader))

        val_metrics = evaluate(model, val_loader, criterion, metadata.task, device)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        w0_values = None
        if model.optical_bank is not None:
            with torch.no_grad():
                w0_values = [round(float(v), 4) for v in model.optical_bank.positive_w0().detach().cpu()]
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss {train_metrics['loss']:.4f} Acc {train_metrics['acc']:.2f}% | "
            f"Val Loss {val_metrics['loss']:.4f} Acc {val_metrics['acc']:.2f}% AUC {val_metrics['auc']:.4f} | "
            f"w0 {w0_values}"
        )

        checkpoint_extra = {
            "history_length": len(history),
            "task": metadata.task,
            "model_config": model.config_dict(),
            "tag": args.tag,
        }
        if val_metrics["acc"] >= best_acc:
            best_acc = val_metrics["acc"]
            save_checkpoint(
                path=str(output_dir / "best_hybrid.pth"),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                extra=checkpoint_extra,
            )

        save_checkpoint(
            path=str(output_dir / "last_hybrid.pth"),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=val_metrics,
            extra=checkpoint_extra,
        )

    best_path = output_dir / "best_hybrid.pth"
    checkpoint = load_checkpoint(str(best_path), model, device=str(device))
    test_metrics = evaluate(model, test_loader, criterion, metadata.task, device)

    summary = {
        "best_checkpoint_metrics": checkpoint.get("metrics", {}),
        "test_metrics": test_metrics,
        "dataset": metadata.data_flag,
        "task": metadata.task,
        "time_steps": args.time_steps,
        "tag": args.tag,
        "model_config": model.config_dict(),
        "train_config": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "image_size": args.image_size,
            "num_workers": args.num_workers,
            "optics_augment_prob": args.optics_augment_prob,
            "seed": args.seed,
            "device": str(device),
        },
    }
    print(json.dumps(summary, indent=2))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
