import calendar
import json
import pickle
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from utils import FEATURES, forecast, period_id, split_period

st.set_page_config(page_title="Sri Lankan Vegetable Price Forecast", layout="wide")
KAGGLE = "https://www.kaggle.com/datasets/navodachathurya/sri-lanka-low-country-vegetable-prices"
MONTHS = list(calendar.month_name)[1:]
END = period_id(2027, 12, 4)


@st.cache_resource
def load():
    with open("model/veg_price_model.pkl", "rb") as f:
        b = pickle.load(f)
    return b, forecast(b["model"], b["history"], END)


bundle, future = load()
r = bundle["report"]
last = int(bundle["history"].index[-1])


CSS = """<style>
.stApp { background:#fafaf7; color:#1f2a24; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1040px; padding-top:2.5rem; }
.stApp h1,.stApp h2,.stApp h3,.masthead .title { font-family:'Source Serif 4','Source Serif Pro',Georgia,serif; color:#0d3b2a; }
.stApp h2 { font-size:1.7rem; border-bottom:1px solid #d9ded5; padding-bottom:8px; }
.stApp h3 { font-size:1.25rem; }
.masthead { text-align:center; margin:0 0 20px; background:white; border:1px solid #d9ded5; border-top:6px solid #14583c; border-radius:6px; padding:26px 20px 20px; }
.masthead .title { font-size:clamp(26px,4vw,38px); font-weight:700; line-height:1.2; }
.masthead p { margin:8px 0 0; color:#5d6b62; }
.masthead .course { margin-top:10px; font-size:13px; color:#8a6d1d; }
[role="tablist"] { justify-content:center; gap:6px; border-bottom:2px solid #d9ded5; }
[role="tab"] { padding:8px 22px; }
[role="tab"][aria-selected="true"] { color:#14583c; background:#eaf1ea; font-weight:700; border-radius:6px 6px 0 0; }
.st-key-panel { background:white; }
.stButton button { width:100%; border-radius:6px; background:#14583c; border-color:#14583c; color:white; font-weight:700; }
.result { margin-top:14px; padding:22px; background:white; border:1px solid #d9ded5; border-left:6px solid #14583c; border-radius:6px; }
.result .price { font-family:Georgia,serif; font-size:2.6rem; font-weight:700; color:#14583c; }
.stats,.cards { display:flex; flex-wrap:wrap; gap:12px; margin:12px 0 18px; }
.stat,.card { flex:1 1 150px; background:white; border:1px solid #d9ded5; border-radius:6px; padding:12px 14px; font-size:13px; color:#5d6b62; }
.stat b,.card b { display:block; font-family:Georgia,serif; font-size:24px; color:#0d3b2a; }
.weekly { max-height:260px; overflow:auto; }
.weekly table { width:100%; font-size:14px; }
[data-testid="stPlotlyChart"] { background:white; border:1px solid #d9ded5; border-radius:6px; overflow:hidden; }
.foot { text-align:center; font-size:12px; color:#7b877f; border-top:1px solid #d9ded5; margin-top:28px; padding-top:12px; }
.stApp { background:linear-gradient(135deg,#f3f9ef,#e8f5ed 55%,#f7fbf4); }
.stApp h1,.stApp h2,.stApp h3 { font-family:Inter,'Segoe UI',Arial,sans-serif; color:#073d2a; }
.masthead { border:0; border-radius:20px; background:linear-gradient(135deg,#0c6a43,#063a2b); box-shadow:0 14px 34px #174d3025; }
.masthead .title { font-family:Inter,'Segoe UI',Arial,sans-serif; color:white; }
.masthead p { color:#d9f3df; }
.masthead .course { color:#b8e36b; }
.hero { display:flex; flex-wrap:wrap; gap:24px; align-items:center; margin:8px 0 18px; }
.hero>div { flex:1 1 300px; }
.hero .headline { font-size:clamp(32px,5vw,52px); line-height:1.05; font-weight:800; letter-spacing:-2px; color:#073d2a; margin-bottom:14px; }
.hero .art { border-radius:25px; padding:28px; color:white; font-size:13px; background:radial-gradient(circle at 70% 20%,#c9ed9d 0 10%,transparent 11%),linear-gradient(135deg,#0c6a43,#063a2b); }
.art .big { font-size:54px; }
[role="tab"][aria-selected="true"] { color:white; background:#126b45; }
.st-key-panel { border-radius:24px; padding:26px; box-shadow:0 14px 40px #123c2514; }
.stButton button { border:0; border-radius:13px; padding:13px; background:linear-gradient(100deg,#14774c,#0b5037); }
.result { border:0; border-radius:20px; color:white; background:linear-gradient(130deg,#083f2d,#126b45); }
.result .price { font-family:inherit; color:white; }
.result .stat { background:#ffffff17; border-color:#ffffff25; color:#d5eee0; }
.result .stat b { font-family:inherit; color:white; }
.card { border-top:4px solid #65a934; border-radius:14px; }
</style>"""


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def cards(items):
    html('<div class="cards">' + "".join(f'<div class="card">{k}<b>{v}</b></div>' for k, v in items) + "</div>")


def to_figure(saved):
    """Read a saved chart: JSON (new notebook) or an HTML snippet (older notebook)."""
    if saved.lstrip().startswith("{"):
        return pio.from_json(saved)
    decoder = json.JSONDecoder()
    pos = saved.index("[", saved.index("Plotly.newPlot("))
    data, end = decoder.raw_decode(saved, pos)
    layout, _ = decoder.raw_decode(saved, saved.index("{", end))
    return go.Figure(data=data, layout=layout)


def chart(name):
    st.plotly_chart(to_figure(r["charts"][name]), theme=None)


def label(p):
    y, m, w = split_period(p)
    return f"{MONTHS[m - 1]} {y} W{w}"


def predict_page():
    html('<div class="hero"><div><div class="headline">Know the trend.<br><span style="color:#65a934">Plan ahead.</span></div>'
         'Estimated future retail prices for 15 Sri Lankan low-country vegetables, powered by CatBoost.</div>'
         '<div class="art"><div class="big">🥬 🥒 🍆</div>WEEKLY PRICE INTELLIGENCE<br>Historical patterns, recursive forecasts</div></div>')
    with st.container(key="panel", border=True):
        forecast_form()


def forecast_form():
    c1, c2, c3 = st.columns(3)
    veg = c1.selectbox("Vegetable", list(future.columns))
    kind = c2.selectbox("Forecast type", ["Specific week", "Monthly average", "Annual average"])
    year = c3.selectbox("Year", [2027, 2026])
    month, week = 1, 1
    c4, c5, _ = st.columns(3)
    if kind != "Annual average":
        month = MONTHS.index(c4.selectbox("Month", MONTHS)) + 1
    if kind == "Specific week":
        week = c5.selectbox("Reporting week", [1, 2, 3, 4])
    if not st.button("Predict vegetable price", type="primary"):
        return
    if kind == "Specific week":
        start = end = period_id(year, month, week)
    elif kind == "Monthly average":
        start, end = period_id(year, month, 1), period_id(year, month, 4)
    else:
        start, end = period_id(year, 1, 1), period_id(year, 12, 4)
    if end <= last:
        st.error(f"Choose a period after {label(last)}.")
        return
    values = future.loc[max(start, last + 1):end, veg]
    rows = "".join(f"<tr><td>{label(p)}</td><td>{v:,.2f}</td></tr>" for p, v in values.items())
    table = f'<div class="weekly"><table><tr><th>Week</th><th>LKR/kg</th></tr>{rows}</table></div>' if len(values) > 1 else ""
    html(f'<div class="result">{veg}<div class="price">LKR {values.mean():,.2f}</div>Estimated average price per 1 kg'
         f'<div class="stats"><div class="stat">Lowest week<b>LKR {values.min():,.2f}</b></div>'
         f'<div class="stat">Highest week<b>LKR {values.max():,.2f}</b></div>'
         f'<div class="stat">Weeks ahead<b>{values.index[-1] - last}</b></div></div>{table}</div>')
    st.caption("Model estimates, not official prices. Forecasts further ahead are less certain.")


def dataset_page():
    st.header("Dataset")
    st.subheader("Overview")
    st.write("Weekly average retail prices of 15 Sri Lankan low-country vegetables, January 2020 to "
             "November 2026, collected from weekly price publications of the Department of Census and "
             "Statistics (DCS). Weekly CSV files were downloaded and combined.")
    cards([(k.title(), f"{r[k]:,}") for k in ["rows", "columns", "vegetables", "weeks"]])
    st.subheader("Price patterns")
    for name in ["veg", "hist", "trend"]:
        chart(name)
    st.subheader("Features")
    st.write(", ".join(FEATURES))
    st.link_button("Dataset on Kaggle", KAGGLE)


def models_page():
    st.header("Models")
    st.subheader("Approach")
    st.write("CatBoost is the main model and Linear Regression is the baseline. Both predict the change "
             "from this week to next week. 'Same price' is a no-change reference.")
    st.subheader("Data split")
    cards(zip(["Train 2020–2024", "Validation 2025", "Test 2026"], r["sizes"]))
    st.subheader("Tuning")
    st.dataframe(pd.DataFrame(r["grid"], columns=["Depth", "Learning rate", "L2", "Trees", "Validation RMSE"]),
                 hide_index=True)
    chart("importance")


def evaluation_page():
    st.header("Evaluation")
    st.write("2026 test set, one week ahead.")
    st.dataframe(pd.DataFrame(r["metrics"]).round(3))
    chart("compare")
    st.subheader("Test forecasts")
    for name in ["series", "scatter", "residual"]:
        chart(name)
    st.subheader("Error breakdown")
    chart("monthly")
    chart("byveg")
    st.subheader("Limitations")
    st.write("The model uses past prices only, without rainfall, fuel prices or festival periods.")


html(CSS)
html('<div class="masthead"><div class="title">Sri Lankan Low-Country Vegetable Price Forecasting</div>'
     '<p>Weekly retail price prediction using CatBoost regression</p>'
     '</div>')
pages = {"Predict": predict_page, "Dataset": dataset_page, "Models": models_page, "Evaluation": evaluation_page}
for tab, page in zip(st.tabs(list(pages)), pages.values()):
    with tab:
        page()
html('<div class="foot">Data source: Department of Census and Statistics, Sri Lanka. Estimates are not official market prices.</div>')
