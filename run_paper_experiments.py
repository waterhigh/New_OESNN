from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


GROUP_CHOICES = (
    "main",
    "seed_sweep",
    "optical_ablation",
    "temporal_ablation",
    "cross_dataset",
    "robustness",
    "energy",
    "all",
)


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def run_command(label: str, cmd: Sequence[str], cwd: Path) -> None:
    print(f"[RUN] {label}")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    subprocess.run(list(cmd), cwd=str(cwd), check=True)


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
    blur_keys = [key for key in ("gaussian_blur", "defocus_blur") if f"{key}_mean_acc" in summary]
    summary["blur_mean_acc"] = sum(summary[f"{key}_mean_acc"] for key in blur_keys) / max(1, len(blur_keys))
    summary["worst_case_acc"] = 0.0 if worst_acc is None else worst_acc
    return summary


def mean_std(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    if len(values) == 1:
        return {"mean": values[0], "std": 0.0}
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-grade experiment suite for optical SNN research.")
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--data-root", type=str, default="./medmnist_data")
    parser.add_argument("--experiment-root", type=str, default="./experiments/paper_suite")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--groups", type=str, default="main,robustness,energy")
    parser.add_argument("--main-dataset", type=str, default="pathmnist")
    parser.add_argument("--cross-datasets", type=str, default="bloodmnist,dermamnist,tissuemnist")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--hybrid-epochs", type=int, default=120)
    parser.add_argument("--resnet18-epochs", type=int, default=120)
    parser.add_argument("--resnet50-epochs", type=int, default=120)
    parser.add_argument("--hybrid-batch-size", type=int, default=128)
    parser.add_argument("--resnet18-batch-size", type=int, default=128)
    parser.add_argument("--resnet50-batch-size", type=int, default=96)
    parser.add_argument("--hybrid-lr", type=float, default=2e-3)
    parser.add_argument("--resnet18-lr", type=float, default=1e-3)
    parser.add_argument("--resnet50-lr", type=float, default=1e-3)
    parser.add_argument("--hybrid-weight-decay", type=float, default=1e-4)
    parser.add_argument("--resnet18-weight-decay", type=float, default=1e-4)
    parser.add_argument("--resnet50-weight-decay", type=float, default=1e-4)
    parser.add_argument("--time-steps", type=int, default=4)
    parser.add_argument("--optics-augment-prob", type=float, default=0.35)
    parser.add_argument("--robustness-batch-size", type=int, default=128)
    parser.add_argument("--energy-batch-size", type=int, default=64)
    parser.add_argument("--energy-num-batches", type=int, default=3)
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--dry-plan", action="store_true")
    return parser.parse_args()


def build_hybrid_train_cmd(
    args: argparse.Namespace,
    script_dir: Path,
    dataset: str,
    output_dir: Path,
    seed: int,
    tag: str,
    *,
    batch_size: int | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    time_steps: int | None = None,
    optics_augment_prob: float | None = None,
    extra_flags: Sequence[str] | None = None,
) -> List[str]:
    cmd = [
        args.python_exe,
        str(script_dir / "train_hybrid.py"),
        "--data",
        dataset,
        "--data-root",
        args.data_root,
        "--batch-size",
        str(batch_size or args.hybrid_batch_size),
        "--epochs",
        str(epochs or args.hybrid_epochs),
        "--lr",
        str(lr or args.hybrid_lr),
        "--weight-decay",
        str(weight_decay or args.hybrid_weight_decay),
        "--time-steps",
        str(time_steps or args.time_steps),
        "--image-size",
        str(args.image_size),
        "--num-workers",
        str(args.num_workers),
        "--optics-augment-prob",
        str(args.optics_augment_prob if optics_augment_prob is None else optics_augment_prob),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--tag",
        tag,
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    return cmd


def build_ann_train_cmd(
    args: argparse.Namespace,
    script_dir: Path,
    model_name: str,
    dataset: str,
    output_dir: Path,
    seed: int,
    tag: str,
    *,
    batch_size: int | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
) -> List[str]:
    if model_name == "resnet18":
        default_batch = args.resnet18_batch_size
        default_epochs = args.resnet18_epochs
        default_lr = args.resnet18_lr
        default_wd = args.resnet18_weight_decay
    elif model_name == "resnet50":
        default_batch = args.resnet50_batch_size
        default_epochs = args.resnet50_epochs
        default_lr = args.resnet50_lr
        default_wd = args.resnet50_weight_decay
    else:
        raise ValueError(f"Unsupported ANN model: {model_name}")

    return [
        args.python_exe,
        str(script_dir / "train_baseline.py"),
        "--model",
        model_name,
        "--data",
        dataset,
        "--data-root",
        args.data_root,
        "--batch-size",
        str(batch_size or default_batch),
        "--epochs",
        str(epochs or default_epochs),
        "--lr",
        str(lr or default_lr),
        "--weight-decay",
        str(weight_decay or default_wd),
        "--image-size",
        str(args.image_size),
        "--num-workers",
        str(args.num_workers),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--tag",
        tag,
    ]


def maybe_run_job(label: str, cmd: Sequence[str], output_dir: Path, summary_file: str, args: argparse.Namespace, cwd: Path):
    summary_path = output_dir / summary_file
    if args.skip_if_exists and summary_path.exists():
        print(f"[SKIP] {label} already exists.")
        return
    if args.dry_plan:
        print(f"[PLAN] {label}")
        print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    run_command(label, cmd, cwd=cwd)


def run_main_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    dataset = args.main_dataset
    seed = parse_int_csv(args.seeds)[0]
    jobs = [
        (
            "main::hybrid",
            build_hybrid_train_cmd(args, script_dir, dataset, root / "main" / "hybrid", seed, "main_hybrid"),
            root / "main" / "hybrid",
            "summary.json",
        ),
        (
            "main::resnet18",
            build_ann_train_cmd(args, script_dir, "resnet18", dataset, root / "main" / "resnet18", seed, "main_resnet18"),
            root / "main" / "resnet18",
            "summary.json",
        ),
        (
            "main::resnet50",
            build_ann_train_cmd(args, script_dir, "resnet50", dataset, root / "main" / "resnet50", seed, "main_resnet50"),
            root / "main" / "resnet50",
            "summary.json",
        ),
    ]
    for label, cmd, output_dir, summary_name in jobs:
        maybe_run_job(label, cmd, output_dir, summary_name, args, cwd)


def run_seed_sweep_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    dataset = args.main_dataset
    for seed in parse_int_csv(args.seeds):
        maybe_run_job(
            f"seed_sweep::hybrid::seed{seed}",
            build_hybrid_train_cmd(
                args,
                script_dir,
                dataset,
                root / "seed_sweep" / "hybrid" / f"seed_{seed}",
                seed,
                f"seed_sweep_hybrid_s{seed}",
            ),
            root / "seed_sweep" / "hybrid" / f"seed_{seed}",
            "summary.json",
            args,
            cwd,
        )
        maybe_run_job(
            f"seed_sweep::resnet18::seed{seed}",
            build_ann_train_cmd(
                args,
                script_dir,
                "resnet18",
                dataset,
                root / "seed_sweep" / "resnet18" / f"seed_{seed}",
                seed,
                f"seed_sweep_resnet18_s{seed}",
            ),
            root / "seed_sweep" / "resnet18" / f"seed_{seed}",
            "summary.json",
            args,
            cwd,
        )
        maybe_run_job(
            f"seed_sweep::resnet50::seed{seed}",
            build_ann_train_cmd(
                args,
                script_dir,
                "resnet50",
                dataset,
                root / "seed_sweep" / "resnet50" / f"seed_{seed}",
                seed,
                f"seed_sweep_resnet50_s{seed}",
            ),
            root / "seed_sweep" / "resnet50" / f"seed_{seed}",
            "summary.json",
            args,
            cwd,
        )


def run_optical_ablation_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    dataset = args.main_dataset
    seed = parse_int_csv(args.seeds)[0]
    ablations = [
        ("full", []),
        ("phase_only", ["--optical-variant", "phase_only"]),
        ("amplitude_only", ["--optical-variant", "amplitude_only"]),
        ("pure_snn", ["--disable-optical"]),
        ("optical_only", ["--disable-raw-input"]),
        ("fixed_router", ["--routing-strategy", "fixed"]),
        ("uniform_router", ["--routing-strategy", "uniform"]),
        ("fixed_w0", ["--freeze-w0"]),
        ("fixed_gain", ["--freeze-gain"]),
        ("no_temporal_attention", ["--disable-temporal-attention"]),
        ("minimal_modes", ["--mode-preset", "minimal"]),
        ("edge_only_modes", ["--mode-preset", "edge_only"]),
        ("texture_only_modes", ["--mode-preset", "texture_only"]),
    ]
    for name, flags in ablations:
        maybe_run_job(
            f"optical_ablation::{name}",
            build_hybrid_train_cmd(
                args,
                script_dir,
                dataset,
                root / "optical_ablation" / name,
                seed,
                f"optical_ablation_{name}",
                extra_flags=flags,
            ),
            root / "optical_ablation" / name,
            "summary.json",
            args,
            cwd,
        )


def run_temporal_ablation_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    dataset = args.main_dataset
    seed = parse_int_csv(args.seeds)[0]
    for time_steps in (1, 2, 4, 6):
        maybe_run_job(
            f"temporal_ablation::T{time_steps}",
            build_hybrid_train_cmd(
                args,
                script_dir,
                dataset,
                root / "temporal_ablation" / f"T{time_steps}",
                seed,
                f"temporal_ablation_T{time_steps}",
                time_steps=time_steps,
            ),
            root / "temporal_ablation" / f"T{time_steps}",
            "summary.json",
            args,
            cwd,
        )


def run_cross_dataset_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    seed = parse_int_csv(args.seeds)[0]
    for dataset in parse_csv(args.cross_datasets):
        maybe_run_job(
            f"cross_dataset::{dataset}::hybrid",
            build_hybrid_train_cmd(
                args,
                script_dir,
                dataset,
                root / "cross_dataset" / dataset / "hybrid",
                seed,
                f"cross_dataset_{dataset}_hybrid",
            ),
            root / "cross_dataset" / dataset / "hybrid",
            "summary.json",
            args,
            cwd,
        )
        maybe_run_job(
            f"cross_dataset::{dataset}::resnet18",
            build_ann_train_cmd(
                args,
                script_dir,
                "resnet18",
                dataset,
                root / "cross_dataset" / dataset / "resnet18",
                seed,
                f"cross_dataset_{dataset}_resnet18",
            ),
            root / "cross_dataset" / dataset / "resnet18",
            "summary.json",
            args,
            cwd,
        )


def maybe_eval_robustness(model_type: str, checkpoint: Path, output_csv: Path, args: argparse.Namespace, script_dir: Path, cwd: Path) -> None:
    if args.skip_if_exists and output_csv.exists():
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
        args.main_dataset,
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
    maybe_run_job(f"robustness::{model_type}", cmd, output_csv.parent, output_csv.name, args, cwd)


def run_robustness_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    maybe_eval_robustness(
        "hybrid",
        root / "main" / "hybrid" / "best_hybrid.pth",
        reports_dir / "main_hybrid_robustness.csv",
        args,
        script_dir,
        cwd,
    )
    maybe_eval_robustness(
        "resnet18",
        root / "main" / "resnet18" / "best_resnet18.pth",
        reports_dir / "main_resnet18_robustness.csv",
        args,
        script_dir,
        cwd,
    )
    maybe_eval_robustness(
        "resnet50",
        root / "main" / "resnet50" / "best_resnet50.pth",
        reports_dir / "main_resnet50_robustness.csv",
        args,
        script_dir,
        cwd,
    )


def run_energy_group(args: argparse.Namespace, script_dir: Path, root: Path, cwd: Path) -> None:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_json = reports_dir / "main_energy_report.json"
    cmd = [
        args.python_exe,
        str(script_dir / "compare_energy.py"),
        "--data",
        args.main_dataset,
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
        str(root / "main" / "hybrid" / "best_hybrid.pth"),
        "--resnet18-checkpoint",
        str(root / "main" / "resnet18" / "best_resnet18.pth"),
        "--resnet50-checkpoint",
        str(root / "main" / "resnet50" / "best_resnet50.pth"),
        "--device",
        args.device,
        "--num-batches",
        str(args.energy_num_batches),
        "--output-json",
        str(output_json),
    ]
    maybe_run_job("energy::main", cmd, reports_dir, output_json.name, args, cwd)


def summarize_main(root: Path) -> List[Dict]:
    reports_dir = root / "reports"
    energy = read_json(reports_dir / "main_energy_report.json") if (reports_dir / "main_energy_report.json").exists() else {}
    robustness_map = {
        "hybrid": reports_dir / "main_hybrid_robustness.csv",
        "resnet18": reports_dir / "main_resnet18_robustness.csv",
        "resnet50": reports_dir / "main_resnet50_robustness.csv",
    }
    rows = []
    for model_name, folder_name, ckpt_name in (
        ("hybrid", "hybrid", "best_hybrid.pth"),
        ("resnet18", "resnet18", "best_resnet18.pth"),
        ("resnet50", "resnet50", "best_resnet50.pth"),
    ):
        summary_path = root / "main" / folder_name / "summary.json"
        row = {"model": model_name, "checkpoint": str(root / "main" / folder_name / ckpt_name)}
        if summary_path.exists():
            summary = read_json(summary_path)
            row["clean_test_acc"] = float(summary["test_metrics"]["acc"])
            row["clean_test_auc"] = float(summary["test_metrics"]["auc"])
            row["best_val_acc"] = float(summary["best_checkpoint_metrics"].get("acc", 0.0))
            row["best_val_auc"] = float(summary["best_checkpoint_metrics"].get("auc", 0.0))
        if robustness_map[model_name].exists():
            row.update(load_robustness_summary(robustness_map[model_name]))
        if model_name in energy:
            row["energy_total_pj"] = float(energy[model_name]["total_energy_pj"])
            row["energy_mac_ops"] = float(energy[model_name]["mac_ops"])
            row["energy_ac_ops"] = float(energy[model_name]["ac_ops"])
        rows.append(row)
    return rows


def summarize_seed_sweep(root: Path) -> List[Dict]:
    rows = []
    for model_name in ("hybrid", "resnet18", "resnet50"):
        accs = []
        aucs = []
        for summary_path in sorted((root / "seed_sweep" / model_name).glob("seed_*/summary.json")):
            summary = read_json(summary_path)
            accs.append(float(summary["test_metrics"]["acc"]))
            aucs.append(float(summary["test_metrics"]["auc"]))
        if accs:
            row = {"model": model_name}
            row.update({f"test_acc_{k}": v for k, v in mean_std(accs).items()})
            row.update({f"test_auc_{k}": v for k, v in mean_std(aucs).items()})
            rows.append(row)
    return rows


def summarize_folder_of_summaries(folder: Path, key_name: str) -> List[Dict]:
    rows = []
    if not folder.exists():
        return rows
    for summary_path in sorted(folder.glob("*/summary.json")):
        summary = read_json(summary_path)
        row = {
            key_name: summary_path.parent.name,
            "test_acc": float(summary["test_metrics"]["acc"]),
            "test_auc": float(summary["test_metrics"]["auc"]),
            "best_val_acc": float(summary["best_checkpoint_metrics"].get("acc", 0.0)),
            "best_val_auc": float(summary["best_checkpoint_metrics"].get("auc", 0.0)),
        }
        row.update(summary.get("model_config", {}))
        rows.append(row)
    return rows


def summarize_cross_dataset(root: Path) -> List[Dict]:
    rows = []
    folder = root / "cross_dataset"
    if not folder.exists():
        return rows
    for dataset_dir in sorted(folder.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for model_name in ("hybrid", "resnet18"):
            summary_path = dataset_dir / model_name / "summary.json"
            if not summary_path.exists():
                continue
            summary = read_json(summary_path)
            rows.append(
                {
                    "dataset": dataset_dir.name,
                    "model": model_name,
                    "test_acc": float(summary["test_metrics"]["acc"]),
                    "test_auc": float(summary["test_metrics"]["auc"]),
                    "best_val_acc": float(summary["best_checkpoint_metrics"].get("acc", 0.0)),
                    "best_val_auc": float(summary["best_checkpoint_metrics"].get("auc", 0.0)),
                }
            )
    return rows


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(root: Path, args: argparse.Namespace) -> Dict:
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    main_rows = summarize_main(root)
    seed_rows = summarize_seed_sweep(root)
    optical_rows = summarize_folder_of_summaries(root / "optical_ablation", "ablation")
    temporal_rows = summarize_folder_of_summaries(root / "temporal_ablation", "setting")
    cross_rows = summarize_cross_dataset(root)

    write_csv(reports_dir / "paper_main_comparison.csv", main_rows)
    write_csv(reports_dir / "paper_seed_summary.csv", seed_rows)
    write_csv(reports_dir / "paper_optical_ablation.csv", optical_rows)
    write_csv(reports_dir / "paper_temporal_ablation.csv", temporal_rows)
    write_csv(reports_dir / "paper_cross_dataset.csv", cross_rows)

    report = {
        "groups": parse_csv(args.groups),
        "main": main_rows,
        "seed_sweep": seed_rows,
        "optical_ablation": optical_rows,
        "temporal_ablation": temporal_rows,
        "cross_dataset": cross_rows,
    }
    write_json(reports_dir / "paper_report.json", report)
    return report


def main() -> None:
    args = parse_args()
    groups = parse_csv(args.groups)
    if "all" in groups:
        groups = [group for group in GROUP_CHOICES if group not in {"all"}]

    script_dir = Path(__file__).resolve().parent
    cwd = script_dir.parent
    root = Path(args.experiment_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "python_exe": args.python_exe,
        "data_root": str(Path(args.data_root).resolve()),
        "experiment_root": str(root),
        "device": args.device,
        "image_size": args.image_size,
        "num_workers": args.num_workers,
        "groups": groups,
        "main_dataset": args.main_dataset,
        "cross_datasets": parse_csv(args.cross_datasets),
        "seeds": parse_int_csv(args.seeds),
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
    write_json(root / "paper_experiment_manifest.json", manifest)

    dispatch = {
        "main": run_main_group,
        "seed_sweep": run_seed_sweep_group,
        "optical_ablation": run_optical_ablation_group,
        "temporal_ablation": run_temporal_ablation_group,
        "cross_dataset": run_cross_dataset_group,
        "robustness": run_robustness_group,
        "energy": run_energy_group,
    }

    for group in groups:
        dispatch[group](args, script_dir, root, cwd)

    report = write_reports(root, args)
    print("[DONE] Paper experiment suite finished.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
