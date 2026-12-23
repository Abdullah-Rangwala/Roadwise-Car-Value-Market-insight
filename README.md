# Used Car Price Prediction: End-to-End MLOps Pipeline

Predicts the resale price (in Indian rupees) of a used car from the public **CarDekho "Car details v3"** dataset (Kaggle), and wraps the model the way production ML systems are built: tracked experiments, cross-validation, a validated API, Docker, tests, CI, drift monitoring and a retraining workflow.

## Results (real data)

Dataset: 8,128 raw rows -> **6,923 after cleaning** (1,202 exact duplicates and 3 implausible odometer readings removed). Hold-out test set: 1,385 cars. Prices range from about Rs 30k to Rs 1 crore.

**5-fold cross-validation (the numbers to trust):**

| Model | MAE (Rs) | R² |
|---|---|---|
| Ridge (baseline) | 81,050 ± 1,161 | 0.879 ± 0.022 |
| Random Forest | 77,851 ± 2,891 | 0.887 ± 0.039 |
| **XGBoost** | **73,229 ± 3,013** | 0.902 ± 0.039 |
| LightGBM | 73,801 ± 3,372 | 0.902 ± 0.040 |
| XGBoost without the `car_model` feature | 74,668 ± 3,378 | 0.898 |

**Hold-out test set (single 80/20 split):** XGBoost MAE Rs 73,085, R² 0.930, **median error 11.6%**, **73% of cars priced within ±20%** of the listed price. Ridge baseline on the same split: MAE Rs 81,986.

**How to read this honestly:**
- The tree models beat the linear baseline by about **10%** on MAE. That is a real but modest gain; a log-target linear model is already a strong baseline here.
- **XGBoost and LightGBM are not meaningfully different** (the gap is ~Rs 600; the fold-to-fold spread is ~Rs 3,000). XGBoost is simply the one selected.
- Adding the car model (e.g. "Maruti Swift") helps only slightly (~2%, within the noise).
- R² is 0.93 on the hold-out split but 0.90 in cross-validation. R² in rupees is dominated by a few expensive cars, so it swings between splits. MAE and median % error are more stable; quote those.
- Errors are larger in absolute terms for luxury cars (a Rs 35 lakh car can be off by several lakhs).

Run `python -m carprice.cv` to reproduce the table and `python -m carprice.train` for the hold-out numbers (saved to `models/metrics.json`).

## What the data needed (and how it is handled)

| Problem found in the file | Fix | Why it matters |
|---|---|---|
| 1,202 exact duplicate rows (~15%) | dropped before splitting | duplicates in both train and test inflate scores by memorisation |
| `mileage`, `engine`, `max_power` stored as text ("23.4 kmpl", "1248 CC") | parsed to numbers | models need numeric inputs |
| `mileage = 0.0` in 15 rows, `max_power = 0` in 3 | treated as missing | 0 is a placeholder, not a measurement |
| ~220 rows missing mileage/engine/power/seats | median-imputed **inside the sklearn pipeline** (training data only) | no leakage; the API can also accept requests without these fields |
| `km_driven` up to 2,360,457 | rows above 500,000 dropped (3 rows) | data-entry errors |
| Brand from first word breaks "Land Rover", "Ashok Leyland" | explicit two-word brand handling | correct brand feature |
| Owner as text | mapped to 0-4 | ordinal feature |
| `torque` in four different formats | not used | not worth the noise for this project |
| `km/kg` mileage for CNG/LPG vs `kmpl` | kept as-is (few rows, `fuel` is a feature) | documented limitation |

## Architecture

```
 data/raw/car_details_v3.csv ─► clean + validate ─► features ─► 4 models, 5-fold CV ─► best model
                                                         │                                  │
                                                    MLflow logs                   models/model.joblib
                                                (params, metrics, models)         models/reference.csv
                                                                                           │
                            client ─► FastAPI /predict ◄───────────────────────────────────┘
                                           │
                                 logs/predictions.csv ─► drift monitor ─► reports/drift_report.html
```

| Piece | File | Tool |
|---|---|---|
| Cleaning, parsing, validation | `src/carprice/data.py` | pandas |
| Features (shared by training and serving) | `src/carprice/features.py` | scikit-learn |
| Training and experiment tracking | `src/carprice/train.py` | MLflow, XGBoost, LightGBM |
| Cross-validation and ablation | `src/carprice/cv.py` | scikit-learn |
| Prediction API | `src/carprice/api.py` | FastAPI, Pydantic |
| Drift monitoring | `src/carprice/monitor.py` | SciPy (KS and chi-square) |
| Retraining workflow | `src/carprice/flow.py` | Prefect |
| Traffic simulator for the drift demo | `scripts/simulate_traffic.py` | httpx |
| Tests (19) | `tests/` | pytest |
| Container / CI | `Dockerfile`, `.github/workflows/ci.yml` | Docker, GitHub Actions |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                    # PowerShell: $env:PYTHONPATH="src"

# 1. Put the Kaggle file at data/raw/car_details_v3.csv  (file name: "Car details v3.csv")
python -m carprice.train          # trains 4 models, logs to MLflow, saves models/
python -m carprice.cv             # 5-fold cross-validation + ablation (a few minutes)
pytest -q                         # 19 tests
uvicorn carprice.api:app --reload # http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db        # compare runs at http://localhost:5000
```

If the CSV is missing, training stops with a clear error. It will **not** silently fall back to fake data. (Synthetic data exists only for tests and CI, behind `ALLOW_SYNTHETIC=1`.)

Try a prediction:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "name": "Maruti Swift Dzire VDI", "year": 2014, "km_driven": 145500,
  "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual", "owner": 1,
  "mileage": 23.4, "engine": 1248, "max_power": 74, "seats": 5}'
# -> {"predicted_price_inr": ..., "brand": "Maruti", "car_model": "Maruti Swift", ...}
```

`mileage`, `engine`, `max_power` and `seats` are optional; if omitted the model uses typical training values.

Retrain as one workflow (train, then drift check): `python -m carprice.flow`
(if Prefect says `database is locked` on its very first run, run it again).

Docker: `python -m carprice.train && docker build -t used-car-api . && docker run -p 8000:8000 used-car-api`

## Drift detection demo (real data)

The API logs every request it serves; the monitor compares those with the training data.

```bash
uvicorn carprice.api:app &
python scripts/simulate_traffic.py normal 200    # random real cars      -> no drift
python -m carprice.monitor
rm logs/predictions.csv
python scripts/simulate_traffic.py shifted 200   # 2017+ cars, 100+ bhp  -> drift
python -m carprice.monitor                       # open reports/drift_report.html
```

When verified: normal traffic -> **no drift**; shifted traffic -> drift flagged on 7 of 8 features (`km_driven`, `car_age`, `max_power`, `engine`, `fuel`, `seller_type`, `transmission`). The "shift" is simulated from the same dataset; it demonstrates the mechanism, not a real market change.

## Concepts you should be able to explain

- **Why predict log(price)?** Prices are right-skewed and errors matter in relative terms (Rs 1 lakh off on a 2 lakh car is worse than on a 30 lakh car). Training on `log1p(price)` and converting back (`TransformedTargetRegressor`) is why even the Ridge baseline is strong.
- **Why remove duplicates before splitting?** Otherwise the same listing can be in train and test and the model is rewarded for memorising it.
- **Why cross-validation?** One split can rank models by luck. CV gave a mean and spread, which showed XGBoost vs LightGBM is a tie.
- **Why imputation inside the Pipeline?** Medians are learned from training folds only, and travel with the model so the API cannot forget a step. That avoids both leakage and training/serving skew.
- **Why one `features.py` for training and API?** Computing `car_age` two different ways silently breaks predictions.
- **Why pool rare car models (`min_frequency=15`)?** One-hot columns for a model seen twice just add noise, and unseen models at serving time fall into the "rare" bucket instead of crashing.
- **What is drift?** Production inputs stop looking like training data, so accuracy can degrade with no error raised. KS test for numeric features, chi-square for categorical ones.
- **Why MLflow / Prefect?** MLflow records every run's parameters and metrics; Prefect makes retraining a single command with retries and logs.

## Likely interview questions

1. *Your tree model only beats Ridge by 10%. Is it worth it?* Depends on the cost of error; the gain is consistent across folds, but I would also report that the baseline is strong and that the extra complexity should be justified by the use case.
2. *XGBoost or LightGBM?* No meaningful difference in CV (gap smaller than the fold spread). I picked by lowest CV/hold-out MAE and would choose on serving cost in practice.
3. *How did you prevent leakage?* De-duplicated before splitting; imputer, scaler and encoder are fitted inside the pipeline on training data only.
4. *Why MAE and median % error instead of only R²?* R² in rupees is dominated by a few luxury cars and varied from 0.90 to 0.93 between CV and hold-out.
5. *How would you know the model is getting stale?* Input drift report now; once true sale prices arrive, track prediction error over time.
6. *What breaks at 100x traffic?* Single-process API and CSV request logging; fix with multiple workers behind a load balancer and logging to a queue or database.
7. *What are the limits?* About 6.9k rows from one Indian market and period (up to 2020), no trim/condition/accident data, listing prices rather than final sale prices, errors larger on luxury cars.

## Resume entry (all numbers measured on the real data)

> **Used Car Price Prediction: End-to-End MLOps Pipeline** | Python, scikit-learn, XGBoost, MLflow, FastAPI, Docker, GitHub Actions, Prefect
> - Cleaned the CarDekho dataset (8.1k listings; removed 15% duplicate rows, parsed text specs, handled placeholder values) and compared 4 models with 5-fold cross-validation tracked in MLflow; best model reached **MAE ~Rs 73k (11.6% median error; 73% of cars within ±20%)**, about **10% lower error than a linear baseline**.
> - Served the model via a validated FastAPI endpoint in Docker, with 19 automated tests and a GitHub Actions CI pipeline.
> - Built statistical data-drift monitoring (KS and chi-square) on logged requests, verified to stay quiet on normal traffic and flag shifted traffic; orchestrated retraining with Prefect.

## Next steps to make it stronger

- Tune hyperparameters with Optuna (using CV on the training set, not the test set) and log trials to MLflow.
- Keep full model names/trims (`name` text) with a text feature and check whether it beats the `car_model` feature.
- Predict a range (quantile regression) instead of a single price.
- Replace `monitor.py` with [Evidently](https://www.evidentlyai.com/) and compare.
- Deploy publicly (Render, Hugging Face Spaces) and add the live URL here; add a small Streamlit front end.
- Add a registry step so a new model is only promoted if it beats the current one.

## Not verified here

The Dockerfile and the GitHub Actions workflow were written but could not be executed in the environment this was built in. Build the image and push to GitHub once to confirm both. CI trains on synthetic data, because the Kaggle CSV is not included in the repo (check the dataset's licence before committing it).
