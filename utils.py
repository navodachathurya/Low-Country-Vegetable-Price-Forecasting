import numpy as np
import pandas as pd

FEATURES = ["product", "month_number", "week_number", "price", "lag_1", "lag_2",
            "lag_4", "roll_4", "change_1", "vs_roll",
            "chg_2", "chg_4", "chg_8", "vs_12", "vs_48", "vol_8", "mkt_1", "season",
            "week_of_year"]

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
    # Rows without a next-week price were removed from the file, but their own price
    # is still recorded as the previous row's next_week_price. Recover those prices.
    nxt = d.assign(period=d.period + 1).pivot(index="period", columns="product",
                                              values="next_week_price")
    w = w.reindex(range(w.index.min(), max(w.index.max(), nxt.index.max()) + 1)).fillna(nxt)
    return w.loc[:w.last_valid_index()]

def make_features(w):
    """Features for every (period, product). Uses only past and current prices."""
    f = w.ffill()
    parts = {"price": f, "lag_1": f.shift(1), "lag_2": f.shift(2), "lag_4": f.shift(4),
             "roll_4": f.shift(1).rolling(4, min_periods=1).mean()}
    L = np.log(f)
    step = L.diff()
    parts.update({
        "chg_2": L - L.shift(2), "chg_4": L - L.shift(4), "chg_8": L - L.shift(8),
        "vs_12": L - L.rolling(12, min_periods=1).mean(),    # against last 3 months
        "vs_48": L - L.rolling(48, min_periods=8).mean(),    # against last year
        "vol_8": step.rolling(8, min_periods=2).std(),       # how unstable prices are
        "mkt_1": pd.DataFrame({c: step.mean(axis=1) for c in w}),  # whole-market move
        "season": L.shift(47) - L.shift(48),                 # same step last year
    })
    X = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1).reset_index()
    X.columns = ["period", "product"] + list(parts)
    _, X["month_number"], X["week_number"] = split_period(X.period)
    X["week_of_year"] = X.period % 48
    X["change_1"] = X.price / X.lag_1 - 1
    X["vs_roll"] = X.price / X.roll_4 - 1
    return X

def forecast(model, history, end_period):
    """Predict one week, add it to the history, repeat until end_period."""
    h = history.ffill()
    for p in range(h.index[-1] + 1, end_period + 1):
        X = make_features(h.tail(60))
        X = X[X.period == p - 1].set_index("product").loc[h.columns].reset_index()
        h.loc[p] = X.price.values * np.exp(model.predict(X[FEATURES]))
    return h.loc[history.index[-1] + 1:]