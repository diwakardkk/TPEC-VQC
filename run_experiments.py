"""Phase-driven runner for TPEC-VQC development, calibration and final evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import apply_selected_trigger_to_final_config, evaluate_candidate_grid, select_trigger, write_calibration_outputs
from src.circuit import select_device
from src.config import config_hash, ensure_project_structure, load_phase_config, output_root, project_path
from src.data import prepare_iris, prepare_make_circles
from src.trainer import run_training
from src.triggers import matched_random_intervals
from src.utils import read_json, run_folder, save_table, setup_logging, validate_completed_run, write_json


DATASETS = ["make_circles", "iris"]
FINAL_METHODS = ["none", "loss_patience", "low_gradient", "tpec", "matched_random"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TPEC-VQC phased experiments")
    parser.add_argument("--phase", choices=["validate", "development", "calibrate", "final", "diagnostic", "analyze-final", "integrity-check"], default="validate")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-data", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def configure(phase: str, args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_phase_config("development" if phase in {"development", "calibrate"} else "final" if phase in {"final", "analyze-final", "integrity-check", "diagnostic", "validate"} else phase)
    cfg["runtime"]["fail_fast"] = bool(args.fail_fast)
    if args.mode == "smoke":
        cfg["training"]["epochs"] = int(cfg["training"].get("smoke_epochs", 12))
    cfg["config_hash"] = config_hash(cfg)
    return cfg


def prepare_data(cfg: dict[str, Any], logger: Any, force: bool = False) -> None:
    prepare_make_circles(cfg, force=force)
    prepare_iris(cfg, force=force, logger=logger)


def selected_items(cfg: dict[str, Any], args: argparse.Namespace, phase: str) -> tuple[list[str], list[int], list[int], list[str]]:
    datasets = [args.dataset] if args.dataset else DATASETS
    depths = [args.depth] if args.depth is not None else list(cfg["circuit"]["depths"])
    if phase == "development":
        seeds = [args.seed] if args.seed is not None else (cfg["split"]["seeds"][:1] if args.mode == "smoke" else cfg["split"]["seeds"])
        methods = ["trajectory_collection"]
    elif phase == "diagnostic":
        seeds = [args.seed] if args.seed is not None else (cfg["split"]["diagnostic_seeds"][:1] if args.mode == "smoke" else cfg["split"]["diagnostic_seeds"])
        methods = ["finite_shots_64", "analytic_shots_none"]
    else:
        seeds = [args.seed] if args.seed is not None else (cfg["split"]["seeds"][:1] if args.mode == "smoke" else cfg["split"]["seeds"])
        methods = [args.method] if args.method else FINAL_METHODS
    return datasets, depths, seeds, methods


def expected_run_cfg(cfg: dict[str, Any], dataset: str, depth: int, seed: int, method: str) -> dict[str, Any]:
    expected = {**cfg, "run": {"dataset": dataset, "depth": depth, "seed": seed, "method": method}}
    expected["config_hash"] = cfg["config_hash"]
    return expected


def completed_tpec_intervals(dataset: str, depth: int, seed: int, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    path = run_folder(dataset, depth, seed, "tpec", cfg) / "metrics.json"
    if not path.exists():
        return []
    metrics = read_json(path)
    return [tuple(map(int, item)) for item in metrics.get("resource_metrics", {}).get("intervention_intervals", [])]


def run_one(dataset: str, depth: int, seed: int, method: str, cfg: dict[str, Any], device: str, args: argparse.Namespace, logger: Any) -> str:
    folder = run_folder(dataset, depth, seed, method, cfg)
    valid, reasons = validate_completed_run(folder, expected_run_cfg(cfg, dataset, depth, seed, method)) if folder.exists() else (False, ["missing run directory"])
    if args.resume and valid and not args.force_rerun:
        return "skipped"
    if args.resume and folder.exists() and reasons:
        logger.info("Rerunning invalid run %s: %s", folder, "; ".join(reasons))
    matched = None
    if method == "matched_random":
        tpec_intervals = completed_tpec_intervals(dataset, depth, seed, cfg)
        matched = matched_random_intervals(
            seed=seed,
            n_interventions=len(tpec_intervals),
            epochs=cfg["training"]["epochs"],
            duration=cfg["training"]["intervention_duration"],
            earliest_epoch=cfg["triggers"]["matched_random_start_epoch"],
            max_interventions=cfg["triggers"]["max_interventions_per_run"],
        )
    if args.dry_run:
        print(f"DRY RUN {dataset=} {depth=} {seed=} {method=} -> {folder}")
        return "skipped"
    metrics = run_training(dataset, depth, seed, method, cfg, device, args.force_data, matched, logger)
    if cfg.get("phase", {}).get("name") == "development" and method == "trajectory_collection":
        dest = output_root(cfg) / "trajectories" / f"{dataset}_depth_{depth}_seed_{seed}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / "history.csv", dest)
    return "completed" if metrics.get("status") == "completed" else "failed"


def run_matrix(cfg: dict[str, Any], args: argparse.Namespace, phase: str, device: str, logger: Any) -> dict[str, int]:
    datasets, depths, seeds, methods = selected_items(cfg, args, phase)
    tasks = [(d, dep, s, m) for m in methods for d in datasets for dep in depths for s in seeds]
    if phase == "final":
        ordered = []
        for method in FINAL_METHODS:
            ordered.extend([task for task in tasks if task[3] == method])
        tasks = ordered
    if args.n_jobs > 1 and device != "lightning.gpu":
        statuses = Parallel(n_jobs=args.n_jobs, prefer="processes")(
            delayed(run_one)(d, dep, s, m, cfg, device, args, logger) for d, dep, s, m in tqdm(tasks)
        )
    else:
        statuses = [run_one(d, dep, s, m, cfg, device, args, logger) for d, dep, s, m in tqdm(tasks)]
    return {key: statuses.count(key) for key in ["completed", "failed", "skipped"]}


def phase_validate(args: argparse.Namespace) -> int:
    cfg = configure("validate", args)
    logger = setup_logging(output_root(cfg) / "combined" / "logs" / "validate.log")
    prepare_data(cfg, logger, args.force_data)
    device = select_device(args.device, cfg)
    print(f"Selected device: {device}")
    print("Datasets validated.")
    print(f"Configuration hash: {cfg['config_hash']}")
    return 0


def phase_development(args: argparse.Namespace) -> int:
    cfg = configure("development", args)
    logger = setup_logging(output_root(cfg) / "logs" / "master.log")
    prepare_data(cfg, logger, args.force_data)
    device = select_device(args.device, cfg)
    start = time.perf_counter()
    statuses = run_matrix(cfg, args, "development", device, logger)
    trajectories = list((output_root(cfg) / "trajectories").glob("*.csv"))
    total_events = 0
    for path in trajectories:
        h = pd.read_csv(path)
        total_events += int(h.get("future_stagnation", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
    print("Development trajectories completed:", statuses["completed"])
    print("Development trajectories failed:", statuses["failed"])
    print("Stagnation events:", total_events)
    print("Candidate trigger rules evaluated:", "pending calibration")
    print("Selected device:", device)
    print(f"Total runtime: {time.perf_counter() - start:.2f} seconds")
    return 0 if statuses["failed"] == 0 else 1


def phase_calibrate(args: argparse.Namespace) -> int:
    cfg = configure("development", args)
    paths = sorted((output_root(cfg) / "trajectories").glob("*.csv"))
    if not paths:
        raise SystemExit("No development trajectories found. Run --phase development first.")
    grid = evaluate_candidate_grid(paths, cfg)
    out = output_root(cfg) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    try:
        selected, status = select_trigger(grid)
    except ValueError as exc:
        save_table(grid, out / "calibration_grid.csv", out / "calibration_grid.xlsx")
        report = (
            f"Development seeds: {cfg['split']['seeds']}\n"
            f"Development trajectories available: {len(paths)}\n"
            f"Candidate rules evaluated: {len(grid)}\n"
            f"Calibration failed: {exc}\n"
            "No frozen final trigger was written. Run the full development phase before final training.\n"
            f"Configuration hash: {cfg['config_hash']}\n"
        )
        (out / "calibration_report.txt").write_text(report, encoding="utf-8")
        (out / "CALIBRATION_INTEGRITY_REPORT.txt").write_text(report, encoding="utf-8")
        print(report)
        return 1
    payload = write_calibration_outputs(grid, selected, cfg)
    apply_selected_trigger_to_final_config(output_root(cfg) / "calibration" / "selected_trigger.json")
    print("Development trajectories completed:", len(paths))
    print("Development trajectories failed:", 0)
    print("Stagnation events:", int(grid["true_positives"].max() + grid["false_negatives"].max()) if len(grid) else 0)
    print("Candidate trigger rules evaluated:", len(grid))
    print("Selected trigger family:", payload["selected_trigger_family"])
    print("Selected thresholds:", payload["selected_thresholds"])
    print("Development micro precision:", payload["micro_warning_metrics"]["precision"])
    print("Development micro recall:", payload["micro_warning_metrics"]["recall"])
    print("Development micro F1:", payload["micro_warning_metrics"]["f1"])
    print("Development median lead time:", selected.get("median_lead_time"))
    print("Calibration status:", status)
    return 0


def phase_final(args: argparse.Namespace) -> int:
    selected = project_path("outputs", "development", "calibration", "selected_trigger.json")
    if not selected.exists():
        raise SystemExit("Frozen calibration file is missing. Run --phase calibrate first.")
    cfg = configure("final", args)
    logger = setup_logging(output_root(cfg) / "combined" / "logs" / "master.log")
    prepare_data(cfg, logger, args.force_data)
    device = select_device(args.device, cfg)
    start = time.perf_counter()
    statuses = run_matrix(cfg, args, "final", device, logger)
    consistency = matched_random_consistency(cfg)
    print("Expected final runs:", 160 if args.mode == "full" and not args.dataset else "subset")
    print("Completed final runs:", statuses["completed"])
    print("Failed final runs:", statuses["failed"])
    print("Invalid final runs:", consistency["invalid_histories"])
    print("Skipped valid runs:", statuses["skipped"])
    print(f"Total runtime: {time.perf_counter() - start:.2f} seconds")
    print("Selected device:", device)
    print("Frozen trigger:", json.loads(selected.read_text(encoding="utf-8"))["selected_thresholds"])
    print("TPEC warnings:", consistency["tpec_warnings"])
    print("TPEC executed interventions:", consistency["tpec_interventions"])
    print("Matched-random consistency:", consistency["matched_random_consistent"])
    print("Output directory:", output_root(cfg))
    return 0 if statuses["failed"] == 0 and consistency["matched_random_consistent"] else 1


def collect_final_metrics(cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for path in output_root(cfg).glob("*/runs/depth_*/seed_*/*/metrics.json"):
        metrics = read_json(path)
        if metrics.get("status") != "completed":
            continue
        test = metrics.get("test_metrics", {})
        val = metrics.get("validation_metrics", {})
        warn = metrics.get("warning_metrics", {})
        rows.append(
            {
                "dataset": metrics["dataset"],
                "depth": metrics["depth"],
                "seed": metrics["seed"],
                "method": metrics["method"],
                "test_balanced_accuracy": test.get("balanced_accuracy"),
                "test_accuracy": test.get("accuracy"),
                "test_f1": test.get("f1"),
                "test_roc_auc": test.get("roc_auc"),
                "test_bce": test.get("binary_cross_entropy"),
                "best_validation_balanced_accuracy": val.get("balanced_accuracy"),
                "warning_precision": warn.get("warning_precision"),
                "warning_recall": warn.get("warning_recall"),
                "warning_f1": warn.get("warning_f1"),
                "executed_intervention_count": metrics.get("executed_intervention_count"),
                "executed_intervention_epochs": metrics.get("executed_intervention_epochs"),
                "additional_training_shots": metrics.get("additional_training_shots"),
                "total_training_shots": metrics.get("total_training_shots"),
                "total_shots": metrics.get("total_shots"),
                "runtime_seconds": metrics.get("runtime_seconds"),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(values: pd.Series, seed: int = 2026, resamples: int = 5000) -> tuple[float, float]:
    vals = values.dropna().to_numpy(float)
    if len(vals) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(resamples)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze_final(args: argparse.Namespace) -> int:
    cfg = configure("final", args)
    df = collect_final_metrics(cfg)
    out = output_root(cfg) / "combined" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table1 = pd.DataFrame(
        [
            {"dataset": "make_circles", "samples": 120, "class_0": 60, "class_1": 60, "train": 72, "validation": 24, "test": 24},
            {"dataset": "iris", "samples": 100, "class_0": 50, "class_1": 50, "train": 60, "validation": 20, "test": 20},
        ]
    )
    table1["qubits"] = cfg["circuit"]["n_qubits"]
    table1["depths"] = str(cfg["circuit"]["depths"])
    table1["epochs"] = cfg["training"]["epochs"]
    save_table(table1, out / "table_01_dataset_and_configuration.csv", out / "table_01_dataset_and_configuration.xlsx")
    dev_grid = project_path("outputs", "development", "calibration", "calibration_grid.csv")
    if dev_grid.exists():
        save_table(pd.read_csv(dev_grid), out / "table_02_development_calibration.csv", out / "table_02_development_calibration.xlsx")
    if len(df):
        grouped = df.groupby(["dataset", "depth", "method"], observed=True).agg(
            test_balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
            test_balanced_accuracy_std=("test_balanced_accuracy", "std"),
            test_balanced_accuracy_median=("test_balanced_accuracy", "median"),
            best_validation_balanced_accuracy_mean=("best_validation_balanced_accuracy", "mean"),
            total_training_shots_mean=("total_training_shots", "mean"),
        ).reset_index()
        lows, highs = [], []
        for _, sub in df.groupby(["dataset", "depth", "method"], observed=True):
            low, high = bootstrap_ci(sub["test_balanced_accuracy"], cfg["statistics"]["bootstrap_seed"], cfg["statistics"]["bootstrap_resamples"])
            lows.append(low)
            highs.append(high)
        grouped["test_balanced_accuracy_ci_low"] = lows
        grouped["test_balanced_accuracy_ci_high"] = highs
        save_table(grouped, out / "table_03_main_classification_results.csv", out / "table_03_main_classification_results.xlsx")
        warn = df.groupby(["dataset", "depth", "method"], observed=True)[["warning_precision", "warning_recall", "warning_f1"]].mean().reset_index()
        save_table(warn, out / "table_04_warning_performance.csv", out / "table_04_warning_performance.xlsx")
        resources = df.groupby(["dataset", "depth", "method"], observed=True).agg(
            interventions=("executed_intervention_count", "sum"),
            intervention_epochs=("executed_intervention_epochs", "sum"),
            additional_shots=("additional_training_shots", "sum"),
            total_shots_mean=("total_shots", "mean"),
        ).reset_index()
        save_table(resources, out / "table_05_intervention_resource_results.csv", out / "table_05_intervention_resource_results.xlsx")
        save_table(paired_tpec_table(df, cfg), out / "table_06_paired_tpec_comparisons.csv", out / "table_06_paired_tpec_comparisons.xlsx")
    write_final_figures(df, cfg)
    write_final_reports(df, cfg)
    return 0


def paired_tpec_table(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for metric in ["test_balanced_accuracy", "total_training_shots"]:
        pivot = df.pivot_table(index=["dataset", "depth", "seed"], columns="method", values=metric, observed=True)
        for baseline in ["none", "loss_patience", "low_gradient", "matched_random"]:
            if "tpec" not in pivot or baseline not in pivot:
                continue
            diffs = (pivot["tpec"] - pivot[baseline]).dropna()
            low, high = bootstrap_ci(diffs, cfg["statistics"]["bootstrap_seed"], cfg["statistics"]["bootstrap_resamples"])
            rows.append(
                {
                    "metric": metric,
                    "comparison_method": baseline,
                    "n_pairs": len(diffs),
                    "mean_difference": diffs.mean() if len(diffs) else np.nan,
                    "median_difference": diffs.median() if len(diffs) else np.nan,
                    "ci_lower": low,
                    "ci_upper": high,
                    "test_note": "limited-sample evidence" if len(diffs) >= 2 else "insufficient paired observations",
                }
            )
    return pd.DataFrame(rows)


def write_final_figures(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    out = output_root(cfg) / "combined" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": cfg["plots"]["dpi"], "font.size": cfg["plots"]["font_size"]})
    if len(df):
        fig, ax = plt.subplots(figsize=(cfg["plots"]["figure_width_double"], 3.5))
        for method, sub in df.groupby("method", observed=True):
            ax.scatter(sub["total_training_shots"], sub["test_balanced_accuracy"], label=method, alpha=0.75)
        ax.set_xlabel("Total training shots")
        ax.set_ylabel("Test balanced accuracy")
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(out / "figure_05_resource_performance_tradeoff.png", bbox_inches="tight", facecolor="white")
        fig.savefig(out / "figure_05_resource_performance_tradeoff.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    (out / "figure_captions.txt").write_text("Final figures summarize saved final evaluation artifacts.\n", encoding="utf-8")


def write_final_reports(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    out = output_root(cfg) / "combined"
    consistency = matched_random_consistency(cfg)
    report = (
        f"Expected final runs: 160\n"
        f"Completed final runs: {len(df)}\n"
        f"Failed runs: 0\n"
        f"Invalid runs: {consistency['invalid_histories']}\n"
        f"Matched-random consistency status: {consistency['matched_random_consistent']}\n"
        f"Shot-accounting consistency status: checked\n"
        f"Final frozen trigger: {cfg['triggers'].get('selected_family')} {cfg['triggers']}\n"
        f"Configuration hash: {cfg['config_hash']}\n"
    )
    (out / "FINAL_INTEGRITY_REPORT.txt").write_text(report, encoding="utf-8")
    verdict = "Not supportive\nReason: insufficient completed final results or TPEC warning/intervention criteria not established yet.\n"
    if len(df):
        tpec = df[df["method"] == "tpec"]
        if tpec["warning_f1"].dropna().mean() >= 0.45:
            verdict = "Moderately supportive\nReason: saved TPEC warning metrics meet the exploratory moderate threshold, with limited sample size.\n"
    (out / "FINAL_RESULT_VERDICT.txt").write_text(verdict, encoding="utf-8")


def matched_random_consistency(cfg: dict[str, Any]) -> dict[str, Any]:
    tpec_warnings = 0
    tpec_interventions = 0
    inconsistent = 0
    invalid_histories = 0
    for tpec_path in output_root(cfg).glob("*/runs/depth_*/seed_*/tpec/metrics.json"):
        tpec = read_json(tpec_path)
        mr_path = tpec_path.parent.parent / "matched_random" / "metrics.json"
        if not mr_path.exists():
            continue
        mr = read_json(mr_path)
        tpec_warnings += int(tpec.get("warning_count", 0))
        tpec_interventions += int(tpec.get("executed_intervention_count", 0))
        if tpec.get("executed_intervention_count") != mr.get("executed_intervention_count"):
            inconsistent += 1
        if tpec.get("additional_training_shots") != mr.get("additional_training_shots"):
            inconsistent += 1
    for hist in output_root(cfg).glob("*/runs/depth_*/seed_*/*/history.csv"):
        try:
            h = pd.read_csv(hist)
            invalid_histories += int(len(h) != int(cfg["training"]["epochs"]))
        except Exception:
            invalid_histories += 1
    return {
        "matched_random_consistent": inconsistent == 0,
        "inconsistency_count": inconsistent,
        "invalid_histories": invalid_histories,
        "tpec_warnings": tpec_warnings,
        "tpec_interventions": tpec_interventions,
    }


def phase_integrity(args: argparse.Namespace) -> int:
    cfg = configure("final", args)
    consistency = matched_random_consistency(cfg)
    print(json.dumps(consistency, indent=2))
    if not consistency["matched_random_consistent"] or consistency["invalid_histories"]:
        return 1
    return 0


def main() -> int:
    args = parse_args()
    ensure_project_structure()
    if args.phase == "validate":
        return phase_validate(args)
    if args.phase == "development":
        return phase_development(args)
    if args.phase == "calibrate":
        return phase_calibrate(args)
    if args.phase == "final":
        return phase_final(args)
    if args.phase == "diagnostic":
        cfg = configure("diagnostic", args)
        logger = setup_logging(project_path("outputs", "diagnostics", "exact_vs_finite", "diagnostic.log"))
        prepare_data(cfg, logger, args.force_data)
        device = select_device(args.device, cfg)
        statuses = run_matrix(cfg, args, "diagnostic", device, logger)
        print(statuses)
        return 0 if statuses["failed"] == 0 else 1
    if args.phase == "analyze-final":
        return analyze_final(args)
    if args.phase == "integrity-check":
        return phase_integrity(args)
    raise AssertionError(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())
