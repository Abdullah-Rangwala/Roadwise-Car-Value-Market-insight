"""Data loading, cleaning and validation for the CarDekho "Car details v3" dataset.

Kaggle: "Vehicle dataset from CarDekho" -> file `Car details v3.csv`.
Save it as data/raw/car_details_v3.csv.  Prices are in Indian rupees (INR).

Cleaning steps (each one fixes a real problem found in this file):
  1. drop exact duplicate rows   (~15% of rows are duplicates; if copies land in both
                                  train and test the score is inflated by memorisation)
  2. parse text numerics         ("23.4 kmpl", "1248 CC", "74 bhp" -> numbers)
  3. extract brand + car model   from the free-text `name` column
  4. map owner text to a number  ("First Owner" -> 1)
  5. drop implausible rows       (km_driven > 500,000 are data-entry errors)

Missing values (mileage/engine/max_power/seats) are NOT dropped here; they are
imputed inside the sklearn pipeline using training data only (see features.py).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "car_details_v3.csv"

RAW_COLUMNS = [
    "name", "year", "selling_price", "km_driven", "fuel", "seller_type",
    "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats",
]
CLEAN_COLUMNS = [
    "name", "brand", "car_model", "year", "km_driven", "fuel", "seller_type",
    "transmission", "owner", "mileage", "engine", "max_power", "seats", "selling_price",
]

OWNER_MAP = {
    "First Owner": 1, "Second Owner": 2, "Third Owner": 3,
    "Fourth & Above Owner": 4, "Test Drive Car": 0,
}
# Two-word brands that a naive "first word" split gets wrong
TWO_WORD_BRANDS = {"Land Rover": "Land Rover", "Ashok Leyland": "Ashok Leyland"}
MAX_KM = 500_000


def parse_name(name: str) -> tuple[str, str]:
    """'Maruti Swift Dzire VDI' -> ('Maruti', 'Maruti Swift').  Used by training AND the API."""
    name = " ".join(str(name).split())
    for brand in TWO_WORD_BRANDS:
        if name.startswith(brand):
            rest = name[len(brand):].split()
            return brand, f"{brand} {rest[0]}" if rest else brand
    parts = name.split()
    brand = parts[0] if parts else "Unknown"
    return brand, f"{brand} {parts[1]}" if len(parts) > 1 else brand


def _to_number(series: pd.Series) -> pd.Series:
    """'23.4 kmpl' -> 23.4 ; '1248 CC' -> 1248 ; missing stays NaN."""
    return pd.to_numeric(series.astype("string").str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns in raw data: {missing}")

    df = raw.drop_duplicates().copy()
    parsed = df["name"].map(parse_name)
    df["brand"] = parsed.str[0]
    df["car_model"] = parsed.str[1]
    for col in ["mileage", "engine", "max_power"]:
        # A value of 0 is a placeholder for "unknown" in this dataset (e.g. mileage "0.0 kmpl"),
        # not a real measurement, so treat it as missing and let the pipeline impute it.
        df[col] = _to_number(df[col]).replace(0, np.nan)
    df["owner"] = df["owner"].map(OWNER_MAP)
    df["seats"] = pd.to_numeric(df["seats"], errors="coerce")
    df = df[CLEAN_COLUMNS]
    return validate(df).reset_index(drop=True)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Fail loudly on bad data instead of training on garbage; drop implausible rows."""
    missing = [c for c in CLEAN_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df["owner"].isna().any():
        raise ValueError("Unknown owner value found")
    if (df["selling_price"] <= 0).any():
        raise ValueError("Prices must be positive")
    if (df["km_driven"] < 0).any():
        raise ValueError("km_driven cannot be negative")
    return df[df["km_driven"] <= MAX_KM]


def generate_synthetic(n: int = 1500, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """Synthetic data in the CLEANED schema. Only for tests/CI and demos of the plumbing.

    The real pipeline never uses it unless ALLOW_SYNTHETIC=1 is set explicitly.
    drift=True shifts the distribution (older, higher-mileage, more diesel cars).
    """
    rng = np.random.default_rng(seed)
    catalog = {
        "Maruti Swift": 5.5, "Maruti Alto": 3.5, "Hyundai i20": 7.0, "Hyundai Creta": 12.0,
        "Honda City": 10.0, "Toyota Innova": 17.0, "Tata Nexon": 9.0, "BMW 3": 42.0,
    }
    models = rng.choice(list(catalog), size=n)
    new_price = np.array([catalog[m] for m in models]) * 1e5 * rng.lognormal(0, 0.1, n)
    if drift:
        year = rng.integers(2003, 2013, n)
        km = np.clip(rng.normal(120_000, 40_000, n), 2_000, 450_000)
        fuel = rng.choice(["Petrol", "Diesel", "CNG"], n, p=[0.15, 0.8, 0.05])
    else:
        year = rng.integers(2005, 2021, n)
        km = np.clip(rng.normal(60_000, 30_000, n), 500, 450_000)
        fuel = rng.choice(["Petrol", "Diesel", "CNG"], n, p=[0.5, 0.47, 0.03])
    seller = rng.choice(["Individual", "Dealer", "Trustmark Dealer"], n, p=[0.8, 0.14, 0.06])
    trans = rng.choice(["Manual", "Automatic"], n, p=[0.87, 0.13])
    owner = rng.choice([1, 2, 3, 4], n, p=[0.65, 0.25, 0.08, 0.02])
    engine = np.round(rng.normal(1300, 300, n), 0).clip(700, 3000)
    power = (engine / 14 + rng.normal(0, 6, n)).clip(35, 250).round(1)

    value = new_price * np.exp(-0.11 * (2020 - year)) * np.exp(-km / 500_000)
    value *= np.where(fuel == "Diesel", 1.1, 1.0) * np.where(trans == "Automatic", 1.15, 1.0)
    value *= np.where(owner > 1, 0.92, 1.0) * rng.lognormal(0, 0.08, n)

    return pd.DataFrame({
        "name": [f"{m} Test" for m in models],
        "brand": [m.split()[0] for m in models],
        "car_model": models,
        "year": year, "km_driven": km.astype(int), "fuel": fuel, "seller_type": seller,
        "transmission": trans, "owner": owner,
        "mileage": rng.normal(19, 3, n).round(1), "engine": engine, "max_power": power,
        "seats": rng.choice([5.0, 7.0], n, p=[0.8, 0.2]),
        "selling_price": value.round(0).astype(int),
    })


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load + clean the real dataset. Synthetic fallback only if ALLOW_SYNTHETIC=1."""
    path = Path(path) if path else RAW_PATH
    if path.exists():
        raw = pd.read_csv(path)
        df = clean(raw)
        df.attrs.update(source=str(path.name), rows_raw=len(raw),
                        rows_duplicates=int(raw.duplicated().sum()), rows_clean=len(df))
        print(f"[data] {path.name}: {len(raw)} raw rows -> {len(df)} after cleaning "
              f"({df.attrs['rows_duplicates']} duplicates removed)")
        return df
    if os.getenv("ALLOW_SYNTHETIC") == "1":
        df = validate(generate_synthetic())
        df.attrs.update(source="synthetic", rows_raw=len(df), rows_duplicates=0, rows_clean=len(df))
        print(f"[data] {path} not found -> SYNTHETIC data (ALLOW_SYNTHETIC=1)")
        return df
    raise FileNotFoundError(
        f"{path} not found. Download 'Car details v3.csv' from Kaggle (Vehicle dataset from "
        "CarDekho) and save it there. For plumbing tests only, set ALLOW_SYNTHETIC=1.")
