import calendar
import pickle
from flask import Flask, render_template, request, send_file
from plotly.offline import get_plotlyjs
from utils import forecast, period_id, split_period

with open("model/veg_price_model.pkl", "rb") as f:
    bundle = pickle.load(f)
history = bundle["history"]
LAST = int(history.index[-1])                 # last week with data
END = period_id(2027, 12, 4)                  # forecast limit
FUTURE = forecast(bundle["model"], history, END)
MONTHS = list(calendar.month_name)[1:]
app = Flask(__name__)
REPORT = bundle["report"]


@app.get("/plotly.js")
def plotly_js():
    return get_plotlyjs(), 200, {"Content-Type": "application/javascript"}


@app.get("/download/<name>")
def download(name):
    files = {"dataset": "data/vegetable_prices_training_ready.csv",
             "predictions": "data/test_predictions.csv"}
    if name not in files:
        return "Not found", 404
    return send_file(files[name], as_attachment=True)


def predict(s):
    if s["product"] not in FUTURE or not (1 <= s["month"] <= 12 and 1 <= s["week"] <= 4):
        raise ValueError("Choose a valid vegetable, month and week.")
    year, month = s["year"], s["month"]
    if s["forecast_type"] == "week":
        start = end = period_id(year, month, s["week"])
        title = f"{MONTHS[month - 1]} {year}, W{s['week']}"
    elif s["forecast_type"] == "month":
        start, end = period_id(year, month, 1), period_id(year, month, 4)
        title = f"{MONTHS[month - 1]} {year} average"
    else:
        start, end = period_id(year, 1, 1), period_id(year, 12, 4)
        title = f"{year} average"
    if end <= LAST or end > END:
        y, m, w = split_period(LAST)
        raise ValueError(f"Choose a period after {MONTHS[m - 1]} {y} W{w}, up to December 2027.")
    if start <= LAST:
        title += " (remaining weeks)"
    values = FUTURE.loc[max(start, LAST + 1):end, s["product"]]
    weekly = []
    for p, price in values.items():
        y, m, w = split_period(p)
        weekly.append({"period": f"{MONTHS[m - 1]} {y} W{w}", "price": float(price)})
    return {"product": s["product"], "title": title,
            "average_price": float(values.mean()), "minimum_price": float(values.min()),
            "maximum_price": float(values.max()), "horizon": int(values.index[-1]) - LAST,
            "weekly_predictions": weekly}


@app.route("/", methods=["GET", "POST"])
def home():
    selected = {"product": history.columns[0], "forecast_type": "week",
                "year": 2027, "month": 1, "week": 1}
    result = error = None
    if request.method == "POST":
        try:
            for key in ("product", "forecast_type"):
                selected[key] = request.form[key]
            for key in ("year", "month", "week"):
                selected[key] = int(request.form[key])
            result = predict(selected)
        except (KeyError, ValueError) as e:
            error = str(e)
    return render_template("index.html", products=list(history.columns), months=MONTHS,
                           selected=selected, result=result, error=error, r=REPORT)


if __name__ == "__main__":
    app.run(debug=False)
