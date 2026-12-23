"""Feature engineering shared by training AND serving (avoids training/serving skew)."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REFERENCE_YEAR = 2020  # newest listing year in the dataset

NUMERIC = ["km_driven", "car_age", "km_per_year", "owner",
           "mileage", "engine", "max_power", "seats"]
CATEGORICAL = ["brand", "car_model", "fuel", "seller_type", "transmission"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "selling_price"

# Features used by the drift monitor (low-cardinality categoricals only; chi-square is
# unreliable for columns like car_model where most categories have tiny counts)
DRIFT_NUMERIC = ["km_driven", "car_age", "km_per_year", "max_power", "engine"]
DRIFT_CATEGORICAL = ["fuel", "seller_type", "transmission"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["car_age"] = (REFERENCE_YEAR - out["year"]).clip(lower=0)
    out["km_per_year"] = out["km_driven"] / (out["car_age"] + 1)
    return out


def build_preprocessor() -> ColumnTransformer:
    # Imputer medians / scaler stats / category lists are learned from TRAINING data only,
    # because this lives inside the sklearn Pipeline (no leakage into the test set).
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    # Rare categories (e.g. a car model seen <15 times) are pooled into one bucket;
    # unseen ones at prediction time fall into that bucket instead of crashing.
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=15)
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def split_xy(df: pd.DataFrame):
    df = add_features(df)
    return df[FEATURES], df[TARGET]
