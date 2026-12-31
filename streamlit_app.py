import calendar
import pickle
import pandas as pd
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


def chart(name):
    st.plotly_chart(pio.from_json(r["charts"][name]))


def label(p):
    y, m, w = split_period(p)
    return f"{MONTHS[m - 1]} {y} W{w}"


def predict_page():
    st.title("Sri Lankan vegetable price forecast")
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
    a, b, c = st.columns(3)
    a.metric("Estimated price (LKR/kg)", f"{values.mean():,.2f}")
    b.metric("Lowest week", f"{values.min():,.2f}")
    c.metric("Highest week", f"{values.max():,.2f}")
    if len(values) > 1:
        st.dataframe(pd.DataFrame({"Week": [label(p) for p in values.index],
                                   "Predicted price (LKR/kg)": values.round(2).values}), hide_index=True)
    st.caption("Model estimates, not official prices. Forecasts further ahead are less certain.")


def dataset_page():
    st.title("Dataset")
    st.subheader("Overview")
    st.write("Weekly average retail prices of 15 Sri Lankan low-country vegetables, January 2020 to "
             "November 2026, collected from weekly price publications of the Department of Census and "
             "Statistics (DCS). Weekly CSV files were downloaded and combined.")
    for col, (k, v) in zip(st.columns(4), [("Rows", r["rows"]), ("Columns", r["columns"]),
                                           ("Vegetables", r["vegetables"]), ("Weeks", r["weeks"])]):
        col.metric(k, f"{v:,}")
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
    for col, k, v in zip(st.columns(3), ["Train 2020–2024", "Validation 2025", "Test 2026"], r["sizes"]):
        col.metric(k, f"{v:,}")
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


st.navigation([st.Page(predict_page, title="Predict"), st.Page(dataset_page, title="Dataset"),
               st.Page(models_page, title="Models"), st.Page(evaluation_page, title="Evaluation")]).run()
