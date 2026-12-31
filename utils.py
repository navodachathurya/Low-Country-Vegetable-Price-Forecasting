import numpy as np
import pandas as pd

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
