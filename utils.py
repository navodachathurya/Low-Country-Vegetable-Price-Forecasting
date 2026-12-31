import numpy as np
import pandas as pd

FEATURES = ["product", "month_number", "week_number", "price", "lag_1", "lag_2",
            "lag_4", "roll_4", "change_1", "vs_roll"]

def period_id(year, month, week):
    """The data has 4 weeks per month, so 48 weeks per year."""
    return year * 48 + (month - 1) * 4 + (week - 1)

def split_period(p):
    year, rest = divmod(p, 48)
    return year, rest // 4 + 1, rest % 4 + 1

def load_prices(path):
    """Weekly price table: one row per period, one column per vegetable."""
    d = pd.read_csv(path)
    d["period"] = period_id(d.year, d.month_number, d.week_number)
    w = d.pivot(index="period", columns="product", values="average_price_lkr")
    w = w.reindex(range(w.index.min(), w.index.max() + 1))
    return w.loc[:w.last_valid_index()]

def make_features(w):
    """Features for every (period, product). Uses only past and current prices."""
    f = w.ffill()
    parts = {"price": f, "lag_1": f.shift(1), "lag_2": f.shift(2), "lag_4": f.shift(4),
             "roll_4": f.shift(1).rolling(4, min_periods=1).mean()}
    X = pd.concat({k: v.stack() for k, v in parts.items()}, axis=1).reset_index()
    X.columns = ["period", "product"] + list(parts)
    _, X["month_number"], X["week_number"] = split_period(X.period)
    X["change_1"] = X.price / X.lag_1 - 1
    X["vs_roll"] = X.price / X.roll_4 - 1
    return X

def forecast(model, history, end_period):
    """Predict one week, add it to the history, repeat until end_period."""
    h = history.ffill()
    for p in range(h.index[-1] + 1, end_period + 1):
        X = make_features(h.tail(6))
        X = X[X.period == p - 1].set_index("product").loc[h.columns].reset_index()
        h.loc[p] = X.price.values * np.exp(model.predict(X[FEATURES]))
    return h.loc[history.index[-1] + 1:]
