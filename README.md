# TPEC-VQC Experiment Repository

This repository implements the core experiments for **TPEC-VQC: Trajectory Persistence Early-Warning Controller for Variational Quantum Classifiers**.

The code studies whether detrended lag-one autocorrelation of the finite-shot optimization trajectory, combined with low gradient magnitude, can warn about later VQC training stagnation. The implementation treats critical slowing down as inspiration for trajectory statistics only; it does not claim detection of a literal physical critical transition or a formal barren plateau.

## Setup

Use Python 3.11 or a compatible version.

```bash
cd critical_slowing_vqc
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PennyLane will prefer `lightning.qubit` when available and fall back to `default.qubit`. GPU support is optional; `lightning.gpu` is used only if installed and selectable.

## Commands

Smoke pipeline:

```bash
python run_experiments.py --mode smoke
```

Pilot experiment:

```bash
python run_experiments.py --mode pilot
```

Full experiment:

```bash
python run_experiments.py --mode full
```

Resume completed full experiment:

```bash
python run_experiments.py --mode full --resume
```

Dataset-specific run:

```bash
python run_experiments.py --mode full --dataset make_circles
python run_experiments.py --mode full --dataset iris
```

Device override:

```bash
python run_experiments.py --mode full --device lightning.qubit
```

Regenerate cached data:

```bash
python run_experiments.py --mode full --force-data
```

Recreate tables and figures from completed run files:

```bash
python run_experiments.py --analyze-only
```

CPU run-level parallelism:

```bash
python run_experiments.py --mode full --n-jobs 2
```

## Data

`make_circles` is generated locally with 120 samples and saved to `data/raw/make_circles_120.csv`.

Binary Iris is downloaded automatically from UCI:

```text
https://archive.ics.uci.edu/static/public/53/iris.zip
```

If UCI download fails, the code logs the event and uses `sklearn.datasets.load_iris()` as a fallback, saving the same processed binary CSV format at `data/processed/iris_binary_100.csv`.

## Outputs

All generated results are saved under `outputs/`.

Each run writes:

```text
outputs/<dataset>/runs/depth_<depth>/seed_<seed>/<method>/
```

with `history.csv`, `warnings.csv`, `stagnation_events.csv`, `metrics.json`, predictions, scaler metadata, and saved weights.

Aggregate CSV and XLSX tables are written to:

```text
outputs/combined/tables/
```

Final figures are written as 600 DPI PNG and PDF files to:

```text
outputs/combined/figures/
```

## Experiment Scale

Smoke mode runs 2 short runs. Pilot mode runs 18 runs. Full mode runs:

```text
2 datasets x 2 depths x 5 methods x 5 seeds = 100 runs
```

The circuit uses four qubits and finite shots. GPU is not required for this experiment.

## Troubleshooting

If `lightning.qubit` is unavailable, install or update PennyLane-Lightning:

```bash
pip install -U pennylane pennylane-lightning
```

If the selected device fails on a remote server, force the fallback:

```bash
python run_experiments.py --mode smoke --device default.qubit
```

If a run is interrupted, rerun with `--resume`. A run is skipped only when every mandatory file exists and `metrics.json` has `"status": "completed"`.

