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
.stApp { background:linear-gradient(135deg,#f3f9ef,#e8f5ed 55%,#f7fbf4); font-family:Inter,'Segoe UI',Arial,sans-serif; color:#18352a; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1050px; padding-top:3rem; }
[data-testid="stSidebar"] { background:#e8f3e9; border-right:1px solid #dce9df; }
.stApp h1,.stApp h2,.stApp h3 { color:#073d2a; letter-spacing:-.5px; }
.brand { display:flex; align-items:center; gap:12px; font-weight:800; color:#073d2a; }
.logo { min-width:44px; height:44px; display:grid; place-items:center; border-radius:14px; color:white; font-size:23px; background:linear-gradient(145deg,#178653,#06462f); }
.hero { display:flex; flex-wrap:wrap; gap:24px; align-items:center; margin-bottom:18px; }
.hero>div { flex:1 1 300px; }
.hero .title { font-size:clamp(32px,5vw,54px); line-height:1.05; font-weight:800; letter-spacing:-2px; color:#073d2a; margin-bottom:14px; }
.hero .art { border-radius:25px; padding:28px; color:white; font-size:13px; background:radial-gradient(circle at 70% 20%,#c9ed9d 0 10%,transparent 11%),linear-gradient(135deg,#0c6a43,#063a2b); }
.art .big { font-size:54px; }
.st-key-panel { background:#ffffffed; border-radius:24px; padding:27px; box-shadow:0 14px 40px #123c2510; }
[data-baseweb="select"]>div { border-radius:12px; background:#fbfefb; border-color:#dce9df; }
.stButton button { width:100%; border:0; border-radius:13px; padding:13px; color:white; background:linear-gradient(100deg,#14774c,#0b5037); }
.result { margin-top:12px; padding:24px; border-radius:20px; background:linear-gradient(130deg,#083f2d,#126b45); color:white; }
.result .price { font-size:clamp(34px,5vw,48px); font-weight:850; margin:6px 0; }
.stats { display:flex; flex-wrap:wrap; gap:10px; margin-top:14px; }
.stat { background:#ffffff17; border:1px solid #ffffff25; border-radius:12px; padding:10px 13px; font-size:12px; }
.stat b { display:block; font-size:15px; }
.weekly { margin-top:15px; max-height:250px; overflow:auto; }
.weekly table { width:100%; font-size:13px; }
.cards { display:flex; flex-wrap:wrap; gap:14px; margin:10px 0 18px; }
.card { flex:1 1 150px; background:white; border:1px solid #dce9df; border-radius:16px; padding:14px; }
.card b { display:block; font-size:28px; color:#073d2a; }
[data-testid="stPlotlyChart"] { background:white; border:1px solid #dce9df; border-radius:16px; overflow:hidden; }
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
    html('<div class="hero"><div><div class="title">Know the trend.<br><span style="color:#65a934">Plan ahead.</span></div>'
         'Estimated future retail prices for 15 Sri Lankan low-country vegetables, powered by CatBoost.</div>'
         '<div class="art"><div class="big">🥬 🥒 🍆</div>WEEKLY PRICE INTELLIGENCE<br>Historical patterns, recursive forecasts</div></div>')
    with st.container(key="panel"):
        forecast_form()


def forecast_form():
    st.subheader("Generate a Sri Lankan vegetable price forecast")
    veg = st.selectbox("Vegetable", list(future.columns))
    kind = st.selectbox("Forecast type", ["Specific week", "Monthly average", "Annual average"])
    year = st.selectbox("Year", [2027, 2026])
    month, week = 1, 1
    if kind != "Annual average":
        month = MONTHS.index(st.selectbox("Month", MONTHS)) + 1
    if kind == "Specific week":
        week = st.selectbox("Reporting week", [1, 2, 3, 4])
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
    st.title("Dataset")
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
    st.title("Models")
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
    st.title("Evaluation")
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
pages = {"Predict": predict_page, "Dataset": dataset_page, "Models": models_page, "Evaluation": evaluation_page}
with st.sidebar:
    html('<div class="brand"><div class="logo">↗</div>Sri Lankan Veg Prices</div>')
    choice = st.radio("Page", list(pages), label_visibility="collapsed")
    st.divider()
    st.write(f"**About the data**  \n{r['vegetables']} vegetables  \nJanuary 2020 to November 2026  \nSource: DCS Sri Lanka")
    st.markdown(f"[Dataset on Kaggle]({KAGGLE})")
pages[choice]()