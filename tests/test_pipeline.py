from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from carprice import api, monitor
from carprice.data import RAW_PATH, clean, generate_synthetic, load_data, parse_name, validate
from carprice.features import FEATURES, add_features, split_xy
from carprice.train import train

CAR = {
    "name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 60000,
    "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual", "owner": 1,
    "mileage": 23.4, "engine": 1248, "max_power": 74, "seats": 5,
}


def raw_rows():
    """Rows in the exact text format of the Kaggle file."""
    cols = ["name", "year", "selling_price", "km_driven", "fuel", "seller_type",
            "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]
    rows = [
        ["Maruti Swift Dzire VDI", 2014, 450000, 145500, "Diesel", "Individual", "Manual",
         "First Owner", "23.4 kmpl", "1248 CC", "74 bhp", "190Nm@ 2000rpm", 5.0],
        ["Land Rover Range Rover Sport", 2016, 5000000, 40000, "Diesel", "Dealer", "Automatic",
         "Second Owner", "12.0 kmpl", "2993 CC", "245 bhp", "600Nm", 5.0],
        ["Maruti Wagon R LXI CNG", 2012, 200000, 70000, "CNG", "Individual", "Manual",
         "Fourth & Above Owner", "26.6 km/kg", "998 CC", "58.2 bhp", None, 5.0],
        ["Old Missing Specs", 2010, 100000, 90000, "Petrol", "Individual", "Manual",
         "Test Drive Car", None, None, None, None, None],
        ["Maruti Swift Dzire VDI", 2014, 450000, 145500, "Diesel", "Individual", "Manual",
         "First Owner", "23.4 kmpl", "1248 CC", "74 bhp", "190Nm@ 2000rpm", 5.0],     # duplicate
        ["Bad Odometer", 2012, 100000, 2_360_457, "Petrol", "Individual", "Manual",
         "First Owner", "18 kmpl", "1000 CC", "60 bhp", None, 5.0],                    # implausible km
    ]
    return pd.DataFrame(rows, columns=cols)


# ---------- data cleaning ----------
def test_parse_name_handles_two_word_brands():
    assert parse_name("Maruti Swift Dzire VDI") == ("Maruti", "Maruti Swift")
    assert parse_name("Land Rover Range Rover Sport") == ("Land Rover", "Land Rover Range")
    assert parse_name("Ashok Leyland Stile") == ("Ashok Leyland", "Ashok Leyland Stile")


def test_clean_parses_real_formats_and_drops_bad_rows():
    df = clean(raw_rows())
    assert len(df) == 4                                  # 1 duplicate and 1 implausible-km row removed
    swift = df[df["name"] == "Maruti Swift Dzire VDI"].iloc[0]
    assert (swift["mileage"], swift["engine"], swift["max_power"]) == (23.4, 1248, 74)
    assert df.loc[df["brand"] == "Land Rover"].shape[0] == 1
    assert df.loc[df["name"] == "Old Missing Specs", "owner"].iloc[0] == 0
    assert df.loc[df["name"] == "Old Missing Specs", "mileage"].isna().all()   # kept; imputed later


def test_zero_specs_are_treated_as_missing():
    raw = raw_rows().iloc[[0]].copy()
    raw["mileage"] = "0.0 kmpl"
    assert clean(raw)["mileage"].isna().all()


def test_clean_requires_all_columns():
    with pytest.raises(ValueError):
        clean(raw_rows().drop(columns=["year"]))


def test_validate_rejects_bad_prices():
    df = generate_synthetic(n=50)
    df.loc[0, "selling_price"] = -1
    with pytest.raises(ValueError):
        validate(df)


def test_missing_file_fails_loudly_without_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_SYNTHETIC", raising=False)
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


@pytest.mark.skipif(not RAW_PATH.exists(), reason="real dataset not present")
def test_real_dataset_loads_clean():
    df = load_data()
    assert 6000 < len(df) < 8200
    assert not df.duplicated().any()
    assert df["km_driven"].max() <= 500_000
    assert set(df["owner"].unique()) <= {0, 1, 2, 3, 4}
    assert "Land Rover" in set(df["brand"])


# ---------- features ----------
def test_features_are_derived_correctly():
    out = add_features(pd.DataFrame([{**CAR, "brand": "Maruti", "car_model": "Maruti Swift"}]))
    assert out.loc[0, "car_age"] == 6                    # 2020 - 2014
    assert out.loc[0, "km_per_year"] == 60000 / 7


def test_split_xy_returns_expected_columns():
    X, y = split_xy(generate_synthetic(n=100))
    assert list(X.columns) == FEATURES and len(X) == len(y)


# ---------- training (small, fast: uses synthetic data purely to test the plumbing) ----------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("ALLOW_SYNTHETIC", "1")
    tmp = tmp_path_factory.mktemp("run")
    summary = train(str(tmp / "missing.csv"), models_dir=tmp / "models",
                    tracking_uri=f"sqlite:///{tmp / 'mlflow.db'}")
    yield summary, tmp / "models"
    mp.undo()


def test_training_selects_lowest_error_model(trained):
    # Synthetic data is nearly log-linear, so the baseline may legitimately win here; this test
    # checks the selection logic and sanity of the metrics, not that trees beat Ridge.
    # (Whether trees beat Ridge on the REAL data is measured by `python -m carprice.cv`.)
    summary, models_dir = trained
    assert summary["mae"] == min(r["mae"] for r in summary["all_results"].values())
    assert summary["mae"] <= summary["baseline_mae"]
    assert summary["r2"] > 0.8
    assert (models_dir / "model.joblib").exists() and (models_dir / "reference.csv").exists()


# ---------- API ----------
@pytest.fixture
def client(trained, tmp_path, monkeypatch):
    _, models_dir = trained
    monkeypatch.setattr(api, "MODEL_PATH", models_dir / "model.joblib")
    monkeypatch.setattr(api, "LOG_PATH", tmp_path / "predictions.csv")
    monkeypatch.setattr(api, "_model", None)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_positive_price(client):
    r = client.post("/predict", json=CAR)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price_inr"] > 0
    assert body["brand"] == "Maruti" and body["car_model"] == "Maruti Swift"


def test_predict_works_with_optional_specs_missing(client):
    minimal = {k: v for k, v in CAR.items() if k not in ("mileage", "engine", "max_power", "seats")}
    assert client.post("/predict", json=minimal).status_code == 200


def test_predict_handles_unseen_car_model(client):
    r = client.post("/predict", json={**CAR, "name": "Totally Newbrand X1"})
    assert r.status_code == 200


def test_predict_rejects_invalid_input(client):
    assert client.post("/predict", json={**CAR, "fuel": "Steam"}).status_code == 422
    assert client.post("/predict", json={**CAR, "km_driven": -5}).status_code == 422


def test_predictions_are_logged(client, tmp_path):
    client.post("/predict", json=CAR)
    assert (tmp_path / "predictions.csv").exists()


# ---------- drift monitor ----------
def test_no_drift_on_same_distribution():
    ref = split_xy(generate_synthetic(n=800, seed=1))[0]
    cur = split_xy(generate_synthetic(n=800, seed=2))[0]
    assert monitor.detect_drift(ref, cur)["dataset_drift"] is False


def test_drift_detected_on_shifted_distribution():
    ref = split_xy(generate_synthetic(n=800, seed=1))[0]
    cur = split_xy(generate_synthetic(n=800, seed=2, drift=True))[0]
    report = monitor.detect_drift(ref, cur)
    assert report["dataset_drift"] is True
    assert "car_age" in report["drifted_features"]


def test_drift_monitor_tolerates_missing_values():
    ref = split_xy(generate_synthetic(n=300, seed=1))[0]
    cur = split_xy(generate_synthetic(n=300, seed=2))[0]
    cur.loc[:100, "max_power"] = np.nan
    assert "features" in monitor.detect_drift(ref, cur)
