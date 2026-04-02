from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-click PathMNIST experiment runner.")
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--experiment-root", type=str, default="./experiments/pathmnist_full")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hybrid-epochs", type=int, default=120)
    parser.add_argument("--hybrid-batch-size", type=int, default=128)
    parser.add_argument("--hybrid-lr", type=float, default=2e-3)
    parser.add_argument("--hybrid-weight-decay", type=float, default=1e-4)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--optics-augment-prob", type=float, default=0.35)
    parser.add_argument("--resnet18-epochs", type=int, default=120)
    parser.add_argument("--resnet18-batch-size", type=int, default=128)
    parser.add_argument("--resnet18-lr", type=float, default=1e-3)
    parser.add_argument("--resnet18-weight-decay", type=float, default=1e-4)
    parser.add_argument("--resnet50-epochs", type=int, default=120)
    parser.add_argument("--resnet50-batch-size", type=int, default=96)
    parser.add_argument("--resnet50-lr", type=float, default=1e-3)
    parser.add_argument("--resnet50-weight-decay", type=float, default=1e-4)
    parser.add_argument("--robustness-batch-size", type=int, default=128)
    parser.add_argument("--energy-batch-size", type=int, default=64)
    parser.add_argument("--energy-num-batches", type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--skip-energy", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-reeval", action="store_true")
    return parser.parse_args()


def run_command(label: str, cmd: List[str], cwd: Path) -> None:
    print(f"[RUN] {label}")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_robustness_summary(csv_path: Path) -> Dict[str, float]:
    per_corruption: Dict[str, List[float]] = {}
    worst_acc = None
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = row["corruption"]
            acc = float(row["acc"])
            per_corruption.setdefault(name, []).append(acc)
            worst_acc = acc if worst_acc is None else min(worst_acc, acc)

    summary: Dict[str, float] = {}
    for name, values in per_corruption.items():
        summary[f"{name}_mean_acc"] = sum(values) / len(values)

    blur_values = []
    for key in ("gaussian_blur", "defocus_blur"):
        if f"{key}_mean_acc" in summary:
            blur_values.append(summary[f"{key}_mean_acc"])
    summary["blur_mean_acc"] = sum(blur_values) / len(blur_values) if blur_values else 0.0
    summary["worst_case_acc"] = 0.0 if worst_acc is None else worst_acc
    return summary


def write_manifest(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_train_jobs(args: argparse.Namespace, script_dir: Path, experiment_root: Path) -> List[Dict]:
    return [
        {
            "name": "hybrid",
            "script": script_dir / "train_hybrid.py",
            "output_dir": experiment_root / "hybrid",
            "best_ckpt": experiment_root / "hybrid" / "best_hybrid.pth",
            "last_ckpt": experiment_root / "hybrid" / "last_hybrid.pth",
            "summary": experiment_root / "hybrid" / "summary.json",
            "cmd": [
                args.python_exe,
                str(script_dir / "train_hybrid.py"),
                "--data",
                "pathmnist",
                "--data-root",
                args.data_root,
                "--batch-size",
                str(args.hybrid_batch_size),
                "--epochs",
                str(args.hybrid_epochs),
                "--lr",
                str(args.hybrid_lr),
                "--weight-decay",
                str(args.hybrid_weight_decay),
                "--time-steps",
                str(args.time_steps),
                "--image-size",
                str(args.image_size),
                "--num-workers",
                str(args.num_workers),
                "--optics-augment-prob",
                str(args.optics_augment_prob),
                "--output-dir",
                str(experiment_root / "hybrid"),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
            ],
        },
        {
            "name": "resnet18",
            "script": script_dir / "train_baseline.py",
            "output_dir": experiment_root / "resnet18",
            "best_ckpt": experiment_root / "resnet18" / "best_resnet18.pth",
            "last_ckpt": experiment_root / "resnet18" / "last_resnet18.pth",
            "summary": experiment_root / "resnet18" / "summary.json",
            "cmd": [
                args.python_exe,
                str(script_dir / "train_baseline.py"),
                "--model",
                "resnet18",
                "--data",
                "pathmnist",
                "--data-root",
                args.data_root,
                "--batch-size",
                str(args.resnet18_batch_size),
                "--epochs",
                str(args.resnet18_epochs),
                "--lr",
                str(args.resnet18_lr),
                "--weight-decay",
                str(args.resnet18_weight_decay),
                "--image-size",
                str(args.image_size),
                "--num-workers",
                str(args.num_workers),
                "--output-dir",
                str(experiment_root / "resnet18"),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
            ],
        },
        {
            "name": "resnet50",
            "script": script_dir / "train_baseline.py",
            "output_dir": experiment_root / "resnet50",
            "best_ckpt": experiment_root / "resnet50" / "best_resnet50.pth",
            "last_ckpt": experiment_root / "resnet50" / "last_resnet50.pth",
            "summary": experiment_root / "resnet50" / "summary.json",
            "cmd": [
                args.python_exe,
                str(script_dir / "train_baseline.py"),
                "--model",
                "resnet50",
                "--data",
                "pathmnist",
                "--data-root",
                args.data_root,
                "--batch-size",
                str(args.resnet50_batch_size),
                "--epochs",
                str(args.resnet50_epochs),
                "--lr",
                str(args.resnet50_lr),
                "--weight-decay",
                str(args.resnet50_weight_decay),
                "--image-size",
                str(args.image_size),
                "--num-workers",
                str(args.num_workers),
                "--output-dir",
                str(experiment_root / "resnet50"),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
            ],
        },
    ]


def maybe_train(job: Dict, args: argparse.Namespace, cwd: Path) -> None:
    job["output_dir"].mkdir(parents=True, exist_ok=True)

    if not args.force_retrain and job["summary"].exists() and job["best_ckpt"].exists():
        print(f"[SKIP] {job['name']} already finished.")
        return

    cmd = list(job["cmd"])
    if not args.force_retrain and job["last_ckpt"].exists():
        cmd.extend(["--resume", str(job["last_ckpt"])])

    run_command(f"train::{job['name']}", cmd, cwd=cwd)


def maybe_evaluate_robustness(
    model_type: str,
    checkpoint: Path,
    output_csv: Path,
    args: argparse.Namespace,
    script_dir: Path,
    cwd: Path,
) -> None:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint for robustness evaluation: {checkpoint}")
    if not args.force_reeval and output_csv.exists():
        print(f"[SKIP] robustness::{model_type} already exists.")
        return

    cmd = [
        args.python_exe,
        str(script_dir / "evaluate_robustness.py"),
        "--model-type",
        model_type,
        "--checkpoint",
        str(checkpoint),
        "--data",
        "pathmnist",
        "--data-root",
        args.data_root,
        "--batch-size",
        str(args.robustness_batch_size),
        "--image-size",
        str(args.image_size),
        "--time-steps",
        str(args.time_steps),
        "--num-workers",
        str(args.num_workers),
        "--device",
        args.device,
        "--output-csv",
        str(output_csv),
    ]
    run_command(f"robustness::{model_type}", cmd, cwd=cwd)


def maybe_compare_energy(
    experiment_root: Path,
    output_json: Path,
    args: argparse.Namespace,
    script_dir: Path,
    cwd: Path,
) -> None:
    if not args.force_reeval and output_json.exists():
        print("[SKIP] energy report already exists.")
        return

    cmd = [
        args.python_exe,
        str(script_dir / "compare_energy.py"),
        "--data",
        "pathmnist",
        "--data-root",
        args.data_root,
        "--image-size",
        str(args.image_size),
        "--batch-size",
        str(args.energy_batch_size),
        "--time-steps",
        str(args.time_steps),
        "--num-workers",
        str(args.num_workers),
        "--hybrid-checkpoint",
        str(experiment_root / "hybrid" / "best_hybrid.pth"),
        "--resnet18-checkpoint",
        str(experiment_root / "resnet18" / "best_resnet18.pth"),
        "--resnet50-checkpoint",
        str(experiment_root / "resnet50" / "best_resnet50.pth"),
        "--device",
        args.device,
        "--num-batches",
        str(args.energy_num_batches),
        "--output-json",
        str(output_json),
    ]
    run_command("energy::compare", cmd, cwd=cwd)


def build_final_report(experiment_root: Path) -> Dict:
    reports_dir = experiment_root / "reports"
    comparison_rows = []

    energy_report = read_json(reports_dir / "energy_report.json") if (reports_dir / "energy_report.json").exists() else {}
    models = {
        "hybrid": {
            "summary": experiment_root / "hybrid" / "summary.json",
            "robustness": reports_dir / "hybrid_robustness.csv",
            "checkpoint": experiment_root / "hybrid" / "best_hybrid.pth",
        },
        "resnet18": {
            "summary": experiment_root / "resnet18" / "summary.json",
            "robustness": reports_dir / "resnet18_robustness.csv",
            "checkpoint": experiment_root / "resnet18" / "best_resnet18.pth",
        },
        "resnet50": {
            "summary": experiment_root / "resnet50" / "summary.json",
            "robustness": reports_dir / "resnet50_robustness.csv",
            "checkpoint": experiment_root / "resnet50" / "best_resnet50.pth",
        },
    }

    for name, meta in models.items():
        row = {
            "model": name,
            "checkpoint": str(meta["checkpoint"]),
        }

        if meta["summary"].exists():
            summary = read_json(meta["summary"])
            row["clean_test_acc"] = float(summary["test_metrics"]["acc"])
            row["clean_test_auc"] = float(summary["test_metrics"]["auc"])
            row["best_val_acc"] = float(summary["best_checkpoint_metrics"].get("acc", 0.0))
            row["best_val_auc"] = float(summary["best_checkpoint_metrics"].get("auc", 0.0))

        if meta["robustness"].exists():
            row.update(load_robustness_summary(meta["robustness"]))

        if name in energy_report:
            row["energy_total_pj"] = float(energy_report[name]["total_energy_pj"])
            row["energy_mac_ops"] = float(energy_report[name]["mac_ops"])
            row["energy_ac_ops"] = float(energy_report[name]["ac_ops"])

        comparison_rows.append(row)

    energy_baselines = {row["model"]: row.get("energy_total_pj") for row in comparison_rows}
    for row in comparison_rows:
        if row.get("energy_total_pj") and energy_baselines.get("resnet18"):
            row["energy_vs_resnet18"] = row["energy_total_pj"] / energy_baselines["resnet18"]
        if row.get("energy_total_pj") and energy_baselines.get("resnet50"):
            row["energy_vs_resnet50"] = row["energy_total_pj"] / energy_baselines["resnet50"]

    report = {"rows": comparison_rows, "energy_report": energy_report}

    if comparison_rows:
        headers = sorted({key for row in comparison_rows for key in row.keys()})
        csv_path = reports_dir / "pathmnist_comparison.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(comparison_rows)
        write_manifest(reports_dir / "pathmnist_comparison.json", report)

    return report


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    cwd = script_dir.parent
    experiment_root = Path(args.experiment_root).resolve()
    reports_dir = experiment_root / "reports"
    experiment_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "python_exe": args.python_exe,
        "data_root": str(Path(args.data_root).resolve()),
        "experiment_root": str(experiment_root),
        "device": args.device,
        "image_size": args.image_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "hybrid": {
            "epochs": args.hybrid_epochs,
            "batch_size": args.hybrid_batch_size,
            "lr": args.hybrid_lr,
            "weight_decay": args.hybrid_weight_decay,
            "time_steps": args.time_steps,
            "optics_augment_prob": args.optics_augment_prob,
        },
        "resnet18": {
            "epochs": args.resnet18_epochs,
            "batch_size": args.resnet18_batch_size,
            "lr": args.resnet18_lr,
            "weight_decay": args.resnet18_weight_decay,
        },
        "resnet50": {
            "epochs": args.resnet50_epochs,
            "batch_size": args.resnet50_batch_size,
            "lr": args.resnet50_lr,
            "weight_decay": args.resnet50_weight_decay,
        },
        "robustness": {"batch_size": args.robustness_batch_size},
        "energy": {"batch_size": args.energy_batch_size, "num_batches": args.energy_num_batches},
    }
    write_manifest(experiment_root / "experiment_config.json", manifest)

    jobs = build_train_jobs(args, script_dir, experiment_root)
    if not args.skip_train:
        for job in jobs:
            maybe_train(job, args, cwd=cwd)

    if not args.skip_robustness:
        maybe_evaluate_robustness(
            "hybrid",
            experiment_root / "hybrid" / "best_hybrid.pth",
            reports_dir / "hybrid_robustness.csv",
            args,
            script_dir,
            cwd,
        )
        maybe_evaluate_robustness(
            "resnet18",
            experiment_root / "resnet18" / "best_resnet18.pth",
            reports_dir / "resnet18_robustness.csv",
            args,
            script_dir,
            cwd,
        )
        maybe_evaluate_robustness(
            "resnet50",
            experiment_root / "resnet50" / "best_resnet50.pth",
            reports_dir / "resnet50_robustness.csv",
            args,
            script_dir,
            cwd,
        )

    if not args.skip_energy:
        maybe_compare_energy(
            experiment_root=experiment_root,
            output_json=reports_dir / "energy_report.json",
            args=args,
            script_dir=script_dir,
            cwd=cwd,
        )

    report = build_final_report(experiment_root)
    print("[DONE] PathMNIST suite completed.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
