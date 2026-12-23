"""Data drift monitoring.

Compares the data the model was trained on (models/reference.csv) with recent
production data (logs/predictions.csv) using statistical tests:
  * numeric features     -> two-sample Kolmogorov-Smirnov test
  * categorical features -> chi-square test on category counts
A feature is flagged as drifted when p-value < alpha.

This is a small, readable version of what tools like Evidently do. Once you
understand it, swapping in Evidently is a good "next step" for the project.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import ROOT
from .features import DRIFT_CATEGORICAL, DRIFT_NUMERIC

REFERENCE_PATH = ROOT / "models" / "reference.csv"
CURRENT_PATH = ROOT / "logs" / "predictions.csv"
REPORT_DIR = ROOT / "reports"


def _numeric_test(ref: pd.Series, cur: pd.Series) -> float:
    ref, cur = ref.dropna(), cur.dropna()          # optional API fields can be missing
    if len(ref) == 0 or len(cur) == 0:
        return 1.0
    return float(stats.ks_2samp(ref, cur).pvalue)


def _categorical_test(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()))
    table = np.array([[(ref == c).sum() for c in cats], [(cur == c).sum() for c in cats]])
    table = table[:, table.sum(axis=0) > 0]        # drop categories absent from both samples
    if table.shape[1] < 2:
        return 1.0
    return float(stats.chi2_contingency(table)[1])


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.01) -> dict:
    features = {}
    for col in DRIFT_NUMERIC:
        p = _numeric_test(reference[col], current[col])
        features[col] = {"test": "ks", "p_value": p, "drifted": p < alpha}
    for col in DRIFT_CATEGORICAL:
        p = _categorical_test(reference[col], current[col])
        features[col] = {"test": "chi2", "p_value": p, "drifted": p < alpha}
    drifted = [c for c, v in features.items() if v["drifted"]]
    return {
        "alpha": alpha,
        "n_reference": len(reference),
        "n_current": len(current),
        "drifted_features": drifted,
        "share_drifted": round(len(drifted) / len(features), 2),
        "dataset_drift": len(drifted) / len(features) >= 0.3,
        "features": features,
    }


def run(reference_path: Path = REFERENCE_PATH, current_path: Path = CURRENT_PATH,
        out_dir: Path = REPORT_DIR, min_rows: int = 30) -> dict:
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    if len(current) < min_rows:
        raise ValueError(f"Need at least {min_rows} logged predictions, have {len(current)}")
    report = detect_drift(reference, current)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_report.json").write_text(json.dumps(report, indent=2))
    rows = "".join(
        f"<tr style='background:{'#fdd' if v['drifted'] else '#dfd'}'><td>{k}</td><td>{v['test']}</td>"
        f"<td>{v['p_value']:.4g}</td><td>{'DRIFT' if v['drifted'] else 'ok'}</td></tr>"
        for k, v in report["features"].items())
    (out_dir / "drift_report.html").write_text(
        f"<h2>Drift report</h2><p>Dataset drift: <b>{report['dataset_drift']}</b> "
        f"({len(report['drifted_features'])} of {len(report['features'])} features; "
        f"{report['n_current']} recent requests vs {report['n_reference']} training rows)</p>"
        f"<table border=1 cellpadding=6><tr><th>feature</th><th>test</th><th>p-value</th><th>status</th></tr>{rows}</table>")
    print(f"[monitor] dataset_drift={report['dataset_drift']} drifted={report['drifted_features']}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(REFERENCE_PATH))
    ap.add_argument("--current", default=str(CURRENT_PATH))
    args = ap.parse_args()
    run(Path(args.reference), Path(args.current))
