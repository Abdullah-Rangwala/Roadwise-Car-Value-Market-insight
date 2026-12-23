"""Prefect workflow: load -> validate -> train -> (optional) drift check.

Run once:        python -m carprice.flow
Why Prefect?     retries, logging and a UI around plain Python functions, so
                 retraining is one command (or one schedule) instead of manual steps.
"""
from __future__ import annotations

from pathlib import Path

from prefect import flow, task

from . import monitor
from .data import load_data
from .train import train


@task(retries=2, retry_delay_seconds=5)
def load_and_validate(path: str | None):
    df = load_data(path)
    return len(df)


@task
def train_models(path: str | None):
    return train(path)


@task
def check_drift():
    try:
        return monitor.run()
    except (FileNotFoundError, ValueError) as e:
        print(f"[flow] drift check skipped: {e}")
        return None


@flow(name="retrain-used-car-model", log_prints=True)
def retrain(path: str | None = None):
    n_rows = load_and_validate(path)
    print(f"Validated {n_rows} rows")
    summary = train_models(path)
    drift = check_drift()
    print(f"Best model: {summary['best_model']} | RMSE {summary['rmse']:.3f} | "
          f"R2 {summary['r2']:.3f} | drift={None if drift is None else drift['dataset_drift']}")
    return summary


if __name__ == "__main__":
    retrain()
