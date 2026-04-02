from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.optim as optim

PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from codex_v1.data.medmnist_data import build_medmnist_loaders
from codex_v1.models.ann_baselines import build_ann_baseline
from codex_v1.utils.checkpoint import load_checkpoint, save_checkpoint
from codex_v1.utils.metrics import build_criterion, compute_classification_metrics, prepare_targets
from codex_v1.utils.seed import seed_everything


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ANN baselines on MedMNIST.")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50"])
    parser.add_argument("--data", type=str, default="pathmnist")
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="./outputs_ann")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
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

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = compute_classification_metrics(logits, targets, task)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def main():
    args = build_argparser().parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        model = build_ann_baseline(args.model, num_classes=9, in_channels=3).to(device)
        dummy = torch.rand(2, 3, args.image_size, args.image_size, device=device)
        logits = model(dummy)
        print("dry_run_logits_shape", tuple(logits.shape))
        return

    metadata, train_loader, val_loader, test_loader = build_medmnist_loaders(
        data_flag=args.data,
        root=args.data_root,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        optics_augment_prob=0.0,
    )
    model = build_ann_baseline(args.model, metadata.num_classes, metadata.in_channels).to(device)
    criterion = build_criterion(metadata.task)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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

        scheduler.step()

        train_logits = torch.cat(all_logits, dim=0)
        train_targets = torch.cat(all_targets, dim=0)
        train_metrics = compute_classification_metrics(train_logits, train_targets, metadata.task)
        train_metrics["loss"] = total_loss / max(1, len(train_loader))
        val_metrics = evaluate(model, val_loader, criterion, metadata.task, device)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss {train_metrics['loss']:.4f} Acc {train_metrics['acc']:.2f}% | "
            f"Val Loss {val_metrics['loss']:.4f} Acc {val_metrics['acc']:.2f}% AUC {val_metrics['auc']:.4f}"
        )

        if val_metrics["acc"] >= best_acc:
            best_acc = val_metrics["acc"]
            save_checkpoint(
                path=str(output_dir / f"best_{args.model}.pth"),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                extra={"task": metadata.task, "tag": args.tag},
            )

        save_checkpoint(
            path=str(output_dir / f"last_{args.model}.pth"),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=val_metrics,
            extra={"task": metadata.task, "tag": args.tag},
        )

    best_path = output_dir / f"best_{args.model}.pth"
    checkpoint = load_checkpoint(str(best_path), model, device=str(device))
    test_metrics = evaluate(model, test_loader, criterion, metadata.task, device)

    summary = {
        "best_checkpoint_metrics": checkpoint.get("metrics", {}),
        "test_metrics": test_metrics,
        "dataset": metadata.data_flag,
        "task": metadata.task,
        "model": args.model,
        "tag": args.tag,
        "train_config": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "image_size": args.image_size,
            "num_workers": args.num_workers,
            "seed": args.seed,
            "device": str(device),
        },
    }
    print(json.dumps(summary, indent=2))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
