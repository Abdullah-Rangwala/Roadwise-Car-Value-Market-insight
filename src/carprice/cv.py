"""5-fold cross-validation of every candidate model, plus a feature ablation.

A single train/test split can rank models by luck. CV gives a mean and a spread,
so you only claim "model A beats model B" when the gap is bigger than the noise.

Run:  python -m carprice.cv
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.model_selection import KFold, cross_validate

from .data import ROOT, load_data
from .features import CATEGORICAL, NUMERIC, build_preprocessor, split_xy
from .train import candidate_models, make_pipeline

SCORING = {"mae": "neg_mean_absolute_error", "r2": "r2"}


def run_cv(seed: int = 42, n_splits: int = 5) -> dict:
    X, y = split_xy(load_data())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {}
    for name, reg in candidate_models(seed).items():
        s = cross_validate(make_pipeline(reg), X, y, cv=kf, scoring=SCORING, n_jobs=1)
        mae = -s["test_mae"]
        out[name] = {"mae_mean": float(mae.mean()), "mae_std": float(mae.std()),
                     "r2_mean": float(s["test_r2"].mean()), "r2_std": float(s["test_r2"].std())}
        print(f"[cv] {name:15s} MAE=Rs{mae.mean():>9,.0f} +/- {mae.std():>6,.0f}   "
              f"R2={s['test_r2'].mean():.3f} +/- {s['test_r2'].std():.3f}")

    # Ablation: does the car_model feature (e.g. "Maruti Swift") actually help?
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = [c for c in CATEGORICAL if c != "car_model"]
    prep = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=15), cats)])
    pipe = make_pipeline(candidate_models(seed)["xgboost"])
    pipe.set_params(prep=prep)
    s = cross_validate(pipe, X, y, cv=kf, scoring=SCORING, n_jobs=1)
    mae = -s["test_mae"]
    out["xgboost_without_car_model"] = {"mae_mean": float(mae.mean()), "mae_std": float(mae.std()),
                                        "r2_mean": float(s["test_r2"].mean()), "r2_std": float(s["test_r2"].std())}
    print(f"[cv] xgboost WITHOUT car_model: MAE=Rs{mae.mean():,.0f} +/- {mae.std():,.0f}  R2={s['test_r2'].mean():.3f}")

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "cv_results.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_cv()
