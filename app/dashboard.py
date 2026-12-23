"""Roadwise — used car pricing and market insights (Streamlit).

Run from the project root:   streamlit run app/dashboard.py
(no PYTHONPATH needed; this file adds src/ to the path itself)

Tabs: price a car | model results | data explorer | drift monitor
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import altair as alt            # noqa: E402
import joblib                   # noqa: E402
import numpy as np              # noqa: E402
import pandas as pd             # noqa: E402
import streamlit as st          # noqa: E402

from carprice.data import RAW_PATH, load_data, parse_name   # noqa: E402
from carprice.features import FEATURES, add_features, split_xy   # noqa: E402
from carprice.monitor import detect_drift                    # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
REFERENCE_PATH = ROOT / "models" / "reference.csv"
METRICS_PATH = ROOT / "models" / "metrics.json"
CV_PATH = ROOT / "models" / "cv_results.json"
LOG_PATH = ROOT / "logs" / "predictions.csv"

TEAL, GREY = "#0F766E", "#94A3B8"

st.set_page_config(page_title="Roadwise | Car Value & Market Insights", page_icon="🚘", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#14231f; --muted:#64756f; --green:#17745b; --line:#e4ebe7; }
.stApp { background: #f5f7f4; color:var(--ink); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em; color:var(--ink); }
header[data-testid="stHeader"] { background:rgba(245,247,244,.82); }
section.main > div { max-width: 1440px; padding-top:1.6rem; }
.hero { position:relative; overflow:hidden; padding:2rem 2.25rem; margin:.2rem 0 1.7rem; border-radius:22px;
  background:linear-gradient(115deg,#102d25 0%,#174d3e 56%,#23735a 100%); color:#f7fbf8; }
.hero:after { content:'✳'; position:absolute; right:4%; top:-68px; font-size:240px; line-height:1; color:rgba(255,255,255,.06); transform:rotate(18deg); }
.hero-kicker { text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; color:#a8d5bf; margin-bottom:.6rem; }
.hero h1 { color:#fff !important; font-size:2.25rem; margin:0 0 .5rem; }
.hero p { color:#d1e2d8; margin:0; font-size:1rem; max-width:650px; }
[data-testid="stTabs"] [role="tablist"] { gap:.45rem; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] { border-radius:10px 10px 0 0; padding:.75rem 1rem; font-weight:600; }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--green); }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:1rem 1.1rem; border-radius:14px; box-shadow:0 3px 12px rgba(25,54,41,.035); }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stButton"] button[kind="primary"] { background:var(--green); border:0; border-radius:10px; padding:.62rem 1.1rem; font-weight:700; }
[data-testid="stButton"] button[kind="primary"]:hover { background:#105840; }
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] [data-baseweb="select"] > div { border-radius:9px; }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background:#fff; }
.block-container { padding-bottom:3rem; }
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
def inr(n: float) -> str:
    """Indian digit grouping: 1234567 -> 12,34,567"""
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def lakh(n: float) -> str:
    return f"₹{n / 1e5:,.2f} lakh" if n < 1e7 else f"₹{n / 1e7:,.2f} crore"


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data()


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------- guard rails ----------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Used car intelligence</div>
  <h1>Know what a car is worth.</h1>
  <p>Estimate a fair resale price, explore the market, and keep an eye on model performance.</p>
</div>
""", unsafe_allow_html=True)

missing = []
if not MODEL_PATH.exists():
    missing.append("a trained model: run `python -m carprice.train`")
if not RAW_PATH.exists():
    missing.append(f"the dataset at `{RAW_PATH.relative_to(ROOT)}`")
if missing:
    st.error("Cannot start yet. Missing " + " and ".join(missing) + ".")
    st.stop()

metrics = read_json(METRICS_PATH) or {}
cv = read_json(CV_PATH)
df = get_data()
model = get_model()

tab_predict, tab_model, tab_data, tab_drift = st.tabs(
    ["💰 Price a car", "📊 Model results", "🔎 Data explorer", "📡 Drift monitor"])

# =====================================================================
# TAB 1: predict
# =====================================================================
with tab_predict:
    left, right = st.columns([1.1, 1], gap="large")
    brands = sorted(df["brand"].unique())

    with left:
        st.subheader("Describe the car")
        name = st.text_input("Listing name", "Maruti Swift Dzire VDI",
                             help="Brand and model are read from this, e.g. 'Hyundai Creta 1.6 SX'")
        c1, c2 = st.columns(2)
        year = c1.slider("Year", 1990, 2020, 2014)
        km = c2.number_input("Kilometres driven", 0, 500_000, 60_000, step=5_000)
        c3, c4, c5 = st.columns(3)
        fuel = c3.selectbox("Fuel", ["Diesel", "Petrol", "CNG", "LPG"])
        transmission = c4.selectbox("Transmission", ["Manual", "Automatic"])
        owner = c5.selectbox("Owner", [1, 2, 3, 4], format_func=lambda x: {1: "First", 2: "Second", 3: "Third", 4: "Fourth+"}[x])
        seller = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])

        know_specs = st.checkbox("I know the specs (improves the estimate)", value=True)
        if know_specs:
            s1, s2, s3, s4 = st.columns(4)
            mileage = s1.number_input("Mileage (kmpl)", 5.0, 45.0, 23.4, step=0.1)
            engine = s2.number_input("Engine (cc)", 600, 4000, 1248, step=50)
            power = s3.number_input("Power (bhp)", 30.0, 400.0, 74.0, step=1.0)
            seats = s4.number_input("Seats", 2, 14, 5)
        else:
            mileage = engine = power = seats = np.nan
        go = st.button("Estimate price", type="primary", width="stretch")

    with right:
        st.subheader("Estimate")
        if go:
            brand, car_model = parse_name(name)
            row = pd.DataFrame([{
                "brand": brand, "car_model": car_model, "year": year, "km_driven": km,
                "fuel": fuel, "seller_type": seller, "transmission": transmission, "owner": owner,
                "mileage": mileage, "engine": engine, "max_power": power, "seats": seats}])
            X = add_features(row)[FEATURES]
            price = float(model.predict(X)[0])
            band = 0.20
            st.metric("Estimated price", lakh(price), help=f"₹{inr(price)}")
            st.write(f"**₹{inr(price)}**")
            st.write(f"Indicative range (±{int(band * 100)}%): "
                     f"**{lakh(price * (1 - band))}** to **{lakh(price * (1 + band))}**")
            known = car_model in set(df["car_model"])
            st.caption(f"Read as brand **{brand}**, model **{car_model}**"
                       + ("" if known else " (not seen in training data, so only general features are used)"))
            w20 = metrics.get("within_20pct")
            if w20:
                st.info(f"On held-out cars, {w20:.0f}% were priced within ±20% of the listed price, "
                        f"and the typical error was {metrics.get('median_ape_pct', 0):.1f}%. "
                        "Treat this as a guide, not a quote. Condition, trim and location are not in the data.")
        else:
            st.write("Fill in the details and press **Estimate price**.")

# =====================================================================
# TAB 2: model results
# =====================================================================
with tab_model:
    st.subheader("How good is the model?")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Typical error (median)", f"{metrics['median_ape_pct']:.1f}%")
        m2.metric("Cars within ±20%", f"{metrics['within_20pct']:.0f}%")
        m3.metric("Average error (MAE)", f"₹{inr(metrics['mae'])}")
        m4.metric("vs linear baseline", f"{metrics['mae_improvement_over_baseline_pct']:.1f}% lower error")
        st.caption(f"Best model: **{metrics['best_model']}** · trained on {metrics['n_train']:,} cars, "
                   f"tested on {metrics['n_test']:,} unseen cars.")

    if cv:
        st.markdown("**5-fold cross-validation** (the more trustworthy comparison; dot = average, line = ± one standard deviation)")
        nice = {"ridge_baseline": "Ridge (baseline)", "random_forest": "Random Forest", "xgboost": "XGBoost",
                "lightgbm": "LightGBM", "xgboost_without_car_model": "XGBoost, no car-model feature"}
        cvdf = pd.DataFrame([{"Model": nice.get(k, k), "MAE": v["mae_mean"], "SD": v["mae_std"], "R²": v["r2_mean"]}
                             for k, v in cv.items()])
        cvdf["lo"], cvdf["hi"] = cvdf["MAE"] - cvdf["SD"], cvdf["MAE"] + cvdf["SD"]
        order = cvdf.sort_values("MAE")["Model"].tolist()
        lo_dom, hi_dom = float(cvdf["lo"].min() - 2000), float(cvdf["hi"].max() + 2000)
        base = alt.Chart(cvdf).encode(y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
        whisk = base.mark_rule(color="#334155", strokeWidth=2).encode(
            x=alt.X("lo:Q", title="Average error in ₹ across 5 folds (lower is better)", scale=alt.Scale(domain=[lo_dom, hi_dom])), x2="hi:Q")
        dots = base.mark_point(color=TEAL, filled=True, size=140, opacity=1).encode(
            x="MAE:Q", tooltip=["Model", alt.Tooltip("MAE:Q", format=",.0f"), alt.Tooltip("SD:Q", format=",.0f"), alt.Tooltip("R²:Q", format=".3f")])
        st.altair_chart((whisk + dots).properties(height=240), width="stretch")
        st.caption("XGBoost and LightGBM overlap heavily, so the data cannot separate them. "
                   "Both are about 10% better than the linear baseline.")
    else:
        st.info("Run `python -m carprice.cv` to add the cross-validation comparison here.")

    # Predicted vs actual on a fresh split, using only rows the model could have seen? Use CV-free quick view:
    st.markdown("**Predicted vs actual** (a random 600-car sample; the model was trained on most of these, so this is illustrative, not a test)")
    X_all, y_all = split_xy(df)
    samp = X_all.sample(min(600, len(X_all)), random_state=1)
    plot = pd.DataFrame({"Actual": y_all.loc[samp.index].values, "Predicted": model.predict(samp)})
    lim = float(np.percentile(plot[["Actual", "Predicted"]].values, 99))
    pts = alt.Chart(plot).mark_circle(size=28, opacity=0.5, color=TEAL).encode(
        x=alt.X("Actual:Q", scale=alt.Scale(domain=[0, lim]), title="Actual price (₹)"),
        y=alt.Y("Predicted:Q", scale=alt.Scale(domain=[0, lim]), title="Predicted price (₹)"))
    diag = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(color=GREY, strokeDash=[5, 4]).encode(x="x", y="y")
    st.altair_chart((pts + diag).properties(height=360, padding={"left": 75, "right": 15, "top": 10, "bottom": 10}), width="stretch")

# =====================================================================
# TAB 3: data explorer
# =====================================================================
with tab_data:
    st.subheader("What the data looks like")
    info = df.attrs
    d1, d2, d3 = st.columns(3)
    d1.metric("Cars after cleaning", f"{len(df):,}")
    d2.metric("Duplicates removed", f"{info.get('rows_duplicates', 0):,}")
    d3.metric("Brands", df["brand"].nunique())

    fuels = st.multiselect("Fuel type", sorted(df["fuel"].unique()), default=sorted(df["fuel"].unique()))
    view = df[df["fuel"].isin(fuels)] if fuels else df
    view = add_features(view)

    a, b = st.columns(2)
    with a:
        st.markdown("**Price distribution** (cars up to ₹30 lakh)")
        h = alt.Chart(view[view["selling_price"] <= 3_000_000]).mark_bar(color=TEAL).encode(
            x=alt.X("selling_price:Q", bin=alt.Bin(maxbins=40), title="Selling price (₹)"),
            y=alt.Y("count()", title="Cars"))
        st.altair_chart(h.properties(height=280), width="stretch")
    with b:
        st.markdown("**Median price by car age**")
        age = view.groupby("car_age")["selling_price"].agg(["median", "count"]).reset_index()
        age = age[age["count"] >= 15]
        ln = alt.Chart(age).mark_line(point=True, color=TEAL).encode(
            x=alt.X("car_age:Q", title="Age (years)"),
            y=alt.Y("median:Q", title="Median price (₹)"),
            tooltip=["car_age", alt.Tooltip("median:Q", format=",.0f"), "count"])
        st.altair_chart(ln.properties(height=280), width="stretch")

    c, d = st.columns(2)
    with c:
        st.markdown("**Median price by brand** (brands with 40+ cars)")
        br = view.groupby("brand")["selling_price"].agg(["median", "count"]).reset_index()
        br = br[br["count"] >= 40].sort_values("median", ascending=False)
        bc = alt.Chart(br).mark_bar(color=TEAL).encode(
            y=alt.Y("brand:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)), x=alt.X("median:Q", title="Median price (₹)"),
            tooltip=["brand", alt.Tooltip("median:Q", format=",.0f"), "count"])
        st.altair_chart(bc.properties(height=max(300, 24 * len(br))), width="stretch")
    with d:
        st.markdown("**Price vs kilometres driven** (random 800 cars up to ₹30 lakh)")
        sc = view[view["selling_price"] <= 3_000_000].sample(min(800, len(view)), random_state=2)
        pc = alt.Chart(sc).mark_circle(size=26, opacity=0.45, color=TEAL).encode(
            x=alt.X("km_driven:Q", title="Kilometres driven"), y=alt.Y("selling_price:Q", title="Price (₹)"),
            tooltip=["name", "year", "km_driven", "selling_price"])
        st.altair_chart(pc.properties(height=300), width="stretch")

    with st.expander("Browse the cleaned data"):
        st.dataframe(view.drop(columns=["car_age", "km_per_year"]).head(500), width="stretch")

# =====================================================================
# TAB 4: drift monitor
# =====================================================================
with tab_drift:
    st.subheader("Is incoming data still like the training data?")
    st.write("The monitor compares recent requests with the data the model was trained on "
             "(KS test for numbers, chi-square for categories). A feature is flagged when p < 0.01; "
             "the dataset is flagged when 30% or more of the features drift.")
    reference = pd.read_csv(REFERENCE_PATH)

    source = st.radio("Compare training data with…",
                      ["Simulated: normal traffic", "Simulated: newer, more powerful cars (shifted)", "Requests logged by the API"],
                      horizontal=False)
    current = None
    if source.startswith("Simulated: normal"):
        current = split_xy(df.sample(200, random_state=11))[0]
    elif source.startswith("Simulated: newer"):
        pool = df[(df["year"] >= 2017) & (df["max_power"] >= 100)]
        current = split_xy(pool.sample(min(200, len(pool)), random_state=11))[0]
    elif LOG_PATH.exists():
        current = pd.read_csv(LOG_PATH).drop(columns=["timestamp"], errors="ignore")
        if len(current) < 30:
            st.warning(f"Only {len(current)} logged requests so far. At least 30 are needed.")
            current = None
    else:
        st.info("No logged requests yet. Start the API (`uvicorn carprice.api:app`) and send some predictions.")

    if current is not None:
        rep = detect_drift(reference, current)
        verdict = "🔴 Drift detected" if rep["dataset_drift"] else "🟢 No dataset-level drift"
        st.markdown(f"### {verdict}")
        st.caption(f"{len(rep['drifted_features'])} of {len(rep['features'])} features flagged · "
                   f"{rep['n_current']} recent requests vs {rep['n_reference']:,} training rows. "
                   "The simulated shift is drawn from the same dataset; it demonstrates the mechanism, not a real market change.")
        tbl = pd.DataFrame([{"Feature": k, "Test": v["test"].upper(), "p-value": v["p_value"],
                             "Status": "DRIFT" if v["drifted"] else "ok"} for k, v in rep["features"].items()])
        st.dataframe(tbl.style.apply(lambda r: ["background-color:#fee2e2" if r["Status"] == "DRIFT" else "background-color:#dcfce7"] * len(r), axis=1)
                     .format({"p-value": "{:.4g}"}), width="stretch", hide_index=True)

        num = st.selectbox("Compare a feature", ["car_age", "km_driven", "max_power", "engine"])
        both = pd.concat([reference[[num]].assign(Data="Training"), current[[num]].assign(Data="Recent")]).dropna()
        den = alt.Chart(both).transform_density(num, groupby=["Data"], as_=[num, "density"], extent=[both[num].min(), both[num].quantile(0.99)]) \
            .mark_area(opacity=0.5).encode(x=alt.X(f"{num}:Q"), y=alt.Y("density:Q", title="Density"),
                                           color=alt.Color("Data:N", scale=alt.Scale(domain=["Training", "Recent"], range=[GREY, TEAL])))
        st.altair_chart(den.properties(height=240), width="stretch")
