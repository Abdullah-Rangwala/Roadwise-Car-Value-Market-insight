"""Train several models, track every run in MLflow, keep the best one."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .data import ROOT, load_data
from .features import build_preprocessor, split_xy

MODELS_DIR = ROOT / "models"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT = "used-car-price"
PRIMARY_METRIC = "mae"          # model selection metric (rupees)


def candidate_models(seed: int = 42) -> dict:
    """Baseline first, then progressively stronger models."""
    return {
        "ridge_baseline": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                               random_state=seed, n_jobs=-1),
        "xgboost": XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.05,
                                subsample=0.85, colsample_bytree=0.8,
                                random_state=seed, n_jobs=2),
        "lightgbm": LGBMRegressor(n_estimators=600, num_leaves=31, learning_rate=0.05,
                                  subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=seed, verbose=-1, n_jobs=2),
    }


def make_pipeline(regressor) -> Pipeline:
    # Predict log(price): prices are right-skewed and errors matter in relative terms.
    model = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def evaluate(pipe: Pipeline, X, y) -> dict:
    pred = pipe.predict(X)
    ape = np.abs(pred - y) / y
    return {
        "mae": float(mean_absolute_error(y, pred)),                 # rupees
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),        # rupees
        "r2": float(r2_score(y, pred)),
        "median_ape_pct": float(100 * np.median(ape)),              # typical % error
        "within_20pct": float(100 * np.mean(ape <= 0.20)),          # share of cars priced within +-20%
    }


def train(data_path: str | None = None, seed: int = 42, models_dir: Path = MODELS_DIR,
          tracking_uri: str = TRACKING_URI) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data(data_path)
    data_info = {k: v for k, v in df.attrs.items()}
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    results, best = {}, {PRIMARY_METRIC: float("inf")}
    for name, regressor in candidate_models(seed).items():
        with mlflow.start_run(run_name=name):
            pipe = make_pipeline(regressor)
            pipe.fit(X_train, y_train)
            metrics = evaluate(pipe, X_test, y_test)

            mlflow.log_param("model_type", name)
            mlflow.log_params({f"p_{k}": v for k, v in regressor.get_params().items()
                               if isinstance(v, (int, float, str, bool)) or v is None})
            mlflow.log_params({"n_train": len(X_train), "n_test": len(X_test),
                               "data_source": data_info.get("source"),
                               "duplicates_removed": data_info.get("rows_duplicates")})
            mlflow.log_metrics(metrics)
            # cloudpickle: models we trained ourselves, so loading is safe (MLflow's default
            # skops format refuses tree models as "untrusted types").
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

            results[name] = metrics
            print(f"[train] {name:15s} MAE=Rs{metrics['mae']:>9,.0f}  R2={metrics['r2']:.3f}  "
                  f"median error={metrics['median_ape_pct']:.1f}%  within20%={metrics['within_20pct']:.0f}%")
            if metrics[PRIMARY_METRIC] < best[PRIMARY_METRIC]:
                best = {"name": name, "pipe": pipe, **metrics}

    # Persist the winner + a reference sample (used later for drift detection)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipe"], models_dir / "model.joblib")
    X_train.to_csv(models_dir / "reference.csv", index=False)
    base = results["ridge_baseline"]
    summary = {
        "data": data_info,
        "n_train": len(X_train), "n_test": len(X_test),
        "best_model": best["name"],
        **{k: best[k] for k in ["mae", "rmse", "r2", "median_ape_pct", "within_20pct"]},
        "baseline_mae": base["mae"], "baseline_r2": base["r2"],
        "mae_improvement_over_baseline_pct": round(100 * (1 - best["mae"] / base["mae"]), 1),
        "all_results": results,
    }
    (models_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[train] best = {best['name']} "
          f"({summary['mae_improvement_over_baseline_pct']}% lower MAE than the Ridge baseline)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to car_details_v3.csv")
    args = ap.parse_args()
    train(args.data)
