"""One-command runner for TPEC-VQC experiments."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from joblib import Parallel, delayed
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import collect_metrics, write_all_tables
from src.circuit import select_device
from src.config import ensure_project_structure, load_config, project_path
from src.data import prepare_iris, prepare_make_circles
from src.plotting import write_all_figures
from src.trainer import run_training
from src.triggers import matched_random_intervals
from src.utils import read_json, run_folder, run_is_completed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TPEC-VQC experiments")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--dataset", choices=["make_circles", "iris"], default=None)
    parser.add_argument("--device", default=None, help="Requested PennyLane device, e.g. lightning.qubit")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def mode_matrix(mode: str, cfg: dict[str, Any], dataset_filter: str | None) -> tuple[list[str], list[int], list[str], list[int], int]:
    if mode == "smoke":
        datasets = ["make_circles"]
        depths = [1]
        methods = ["none", "tpec"]
        seeds = [cfg["split"]["seeds"][0]]
        epochs = cfg["training"]["smoke_epochs"]
    elif mode == "pilot":
        datasets = ["make_circles"]
        depths = [1, 5]
        methods = ["none", "low_gradient", "tpec"]
        seeds = cfg["split"]["pilot_seeds"]
        epochs = cfg["training"]["epochs"]
    else:
        datasets = ["make_circles", "iris"]
        depths = cfg["circuit"]["depths"]
        methods = cfg["triggers"]["method_order"]
        seeds = cfg["split"]["seeds"]
        epochs = cfg["training"]["epochs"]
    if dataset_filter:
        datasets = [dataset_filter]
    return datasets, depths, methods, seeds, int(epochs)


def completed_tpec_intervals(dataset: str, depth: int, seed: int) -> list[tuple[int, int]]:
    path = run_folder(dataset, depth, seed, "tpec") / "metrics.json"
    if not path.exists():
        return []
    metrics = read_json(path)
    return [tuple(map(int, item)) for item in metrics.get("resource_metrics", {}).get("intervention_intervals", [])]


def run_one(
    dataset: str,
    depth: int,
    seed: int,
    method: str,
    cfg: dict[str, Any],
    device: str,
    force_data: bool,
    resume: bool,
) -> str:
    folder = run_folder(dataset, depth, seed, method)
    if resume and run_is_completed(folder):
        return "skipped"
    matched = None
    if method == "matched_random":
        tpec_intervals = completed_tpec_intervals(dataset, depth, seed)
        matched = matched_random_intervals(
            seed=seed,
            n_interventions=len(tpec_intervals),
            epochs=cfg["training"]["epochs"],
            duration=cfg["training"]["intervention_duration"],
            earliest_epoch=cfg["triggers"]["matched_random_start_epoch"],
            max_interventions=cfg["triggers"]["max_interventions_per_run"],
        )
    metrics = run_training(dataset, depth, seed, method, cfg, device, force_data, matched)
    return "completed" if metrics.get("status") == "completed" else "failed"


def main() -> int:
    args = parse_args()
    start = time.perf_counter()
    ensure_project_structure()
    cfg = load_config()
    cfg["runtime"]["fail_fast"] = bool(args.fail_fast)
    logger = setup_logging(project_path("outputs", "combined", "logs", "master.log"))
    selected_device = select_device(args.device, cfg)
    print(f"Selected device: {selected_device}")
    logger.info("Selected device: %s", selected_device)
    if args.analyze_only:
        tables = write_all_tables(cfg)
        write_all_figures(cfg)
        summary = tables.get("table_02_main_classification_results")
        print("Analyze-only completed.")
        if summary is not None and len(summary):
            cols = [c for c in ["dataset", "depth", "method", "test_balanced_accuracy_mean", "test_balanced_accuracy_std", "cumulative_shots_mean"] if c in summary]
            print(summary[cols].to_string(index=False))
        return 0
    prepare_make_circles(cfg, force=args.force_data)
    prepare_iris(cfg, force=args.force_data, logger=logger)
    datasets, depths, methods, seeds, epochs = mode_matrix(args.mode, cfg, args.dataset)
    cfg["training"]["epochs"] = epochs
    n_jobs = args.n_jobs or cfg["runtime"]["default_n_jobs"]
    completed = failed = skipped = 0
    combos = [(dataset, depth, seed) for dataset in datasets for depth in depths for seed in seeds]
    ordered_methods = [m for m in cfg["triggers"]["method_order"] if m in methods]
    for method in ordered_methods:
        tasks = [(dataset, depth, seed, method) for dataset, depth, seed in combos]
        if n_jobs > 1 and selected_device != "lightning.gpu":
            statuses = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(run_one)(dataset, depth, seed, method, cfg, selected_device, args.force_data, args.resume)
                for dataset, depth, seed, method in tqdm(tasks, desc=f"method={method}")
            )
        else:
            statuses = [
                run_one(dataset, depth, seed, method, cfg, selected_device, args.force_data, args.resume)
                for dataset, depth, seed, method in tqdm(tasks, desc=f"method={method}")
            ]
        completed += sum(status == "completed" for status in statuses)
        failed += sum(status == "failed" for status in statuses)
        skipped += sum(status == "skipped" for status in statuses)
        if failed and args.fail_fast:
            raise SystemExit(1)
    write_all_tables(cfg)
    write_all_figures(cfg)
    elapsed = time.perf_counter() - start
    metrics = collect_metrics()
    print("\nCompleted runs:", completed)
    print("Failed runs:", failed)
    print("Skipped runs:", skipped)
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Selected device:", selected_device)
    print("Output directory:", project_path("outputs"))
    if len(metrics):
        summary = metrics.groupby(["dataset", "depth", "method"], observed=True).agg(
            test_balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
            test_balanced_accuracy_std=("test_balanced_accuracy", "std"),
            warning_precision=("warning_precision", "mean"),
            warning_recall=("warning_recall", "mean"),
            median_lead_time=("median_lead_time", "median"),
            cumulative_shots_mean=("cumulative_shots", "mean"),
        ).reset_index()
        print(summary.to_string(index=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
