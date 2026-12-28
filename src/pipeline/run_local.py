"""
Run the whole pipeline once on this machine: preprocess, train, evaluate, promote.

    python -m src.pipeline.run_local data/raw/hcmc_aqi.csv

No Airflow, Docker, DVC or Google Drive. Run it from the repository root.
"""
import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.pipeline.evaluate import compare_and_promote_model
from src.pipeline.preprocess import PROCESSED_DATA_PATH, run_preprocessing
from src.pipeline.train import EXPERIMENT_NAME, run_training

MODEL_NAME = "hcmc-aqi-predictor"
LIBRARIES = ["mlflow", "numpy", "pandas", "scikit-learn", "xgboost"]


def _git(*args: str) -> str | None:
    """Output of a git command, or None outside a git checkout."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_pipeline(raw_path: str, processed_path: str, tracking_uri: str, metrics_path: str) -> dict:
    data = run_preprocessing(raw_path, processed_path)
    run_id = run_training(tracking_uri, EXPERIMENT_NAME, processed_path)
    promoted = compare_and_promote_model(tracking_uri, MODEL_NAME, run_id)
    run = MlflowClient(tracking_uri=tracking_uri).get_run(run_id).data

    status = _git("status", "--porcelain")
    raw = Path(raw_path).read_bytes()
    result = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "raw_file": {"name": Path(raw_path).name, "bytes": len(raw), "md5": hashlib.md5(raw).hexdigest()},
        "data": data,
        "params": run.params,
        "metrics": run.metrics,
        "beats_baseline_lag1": run.metrics["rmse"] < run.metrics["baseline_lag1_rmse"],
        "beats_baseline_current": run.metrics["rmse"] < run.metrics["baseline_current_rmse"],
        "promoted": promoted,
        "run_id": run_id,
        "versions": {"python": platform.python_version()} | {name: version(name) for name in LIBRARIES},
    }
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Metrics written to {metrics_path}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess, train, evaluate and promote once, locally.")
    parser.add_argument("csv", help="raw hourly CSV file")
    parser.add_argument("--processed", default=PROCESSED_DATA_PATH)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--metrics", default="metrics.json")
    args = parser.parse_args(argv)
    run_pipeline(args.csv, args.processed, args.tracking_uri, args.metrics)


if __name__ == "__main__":
    main()
