"""Send real dataset rows to the running API to demo drift detection.

  python scripts/simulate_traffic.py normal    # random sample of the data   -> expect NO drift
  python scripts/simulate_traffic.py shifted   # newer, more powerful cars   -> expect drift

'shifted' simulates a market change: only cars from 2017 or later with 100+ bhp.
Requires the API to be running (uvicorn carprice.api:app) and the real CSV in data/raw/.
"""
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carprice.data import load_data  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200

df = load_data()
if mode == "shifted":
    df = df[(df["year"] >= 2017) & (df["max_power"] >= 100)]
sample = df.sample(min(n, len(df)), random_state=7)

fields = ["name", "year", "km_driven", "fuel", "seller_type", "transmission",
          "owner", "mileage", "engine", "max_power", "seats"]
ok = 0
with httpx.Client(base_url="http://localhost:8000", timeout=30) as c:
    for _, r in sample.iterrows():
        body = {k: (None if v != v else (v.item() if hasattr(v, "item") else v))
                for k, v in r[fields].to_dict().items()}
        ok += c.post("/predict", json=body).status_code == 200
print(f"[{mode}] {ok}/{len(sample)} requests succeeded")
