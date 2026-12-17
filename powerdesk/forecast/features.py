"""Forecast inputs for each (delivery date, hour), using only what is known before the auction.

The day-ahead auction for day D closes at 12:00 on D-1. By then the prices of D-1 are
known (they were set on D-2), so lags of 1, 2 and 7 days are safe. Lags are taken by
calendar date, not by row count, so a missing day can never shift a lag by one row.
"""
import holidays
import pandas as pd
from powerdesk.config import TZ


def build_features(df, extended=False):
    """Panel indexed by (date, hour). Clock-change days (23 or 25 hours) are dropped."""
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("Expected sorted unique UTC timestamps")
    panel = df.tz_convert(TZ).copy()
    panel["date"] = pd.to_datetime(panel.index.date)
    panel["hour"] = panel.index.hour
    panel = panel[panel.groupby("date").hour.transform("size") == 24]
    panel = panel.set_index(["date", "hour"])
    dates = panel.index.get_level_values("date")
    x = panel[["price"]].copy()

    def lag(key, n):
        lookup = pd.MultiIndex.from_arrays([dates - pd.Timedelta(days=n),
                                            panel.index.get_level_values("hour")])
        return panel[key].reindex(lookup).to_numpy()

    for n in (1, 2, 7):
        x[f"p_lag{n}"] = lag("price", n)
    previous = x.groupby(level="date").p_lag1
    x["prev_min"] = previous.transform("min")
    x["prev_max"] = previous.transform("max")
    if extended:
        x["load_proxy"] = lag("load", 7)
        keys = ["fc_solar", "fc_wind_onshore", "fc_wind_offshore"]
        x[keys] = panel[keys]
        x["residual"] = x.load_proxy - x[keys].sum(axis=1)
    x["hour_of_day"] = panel.index.get_level_values("hour")
    cal = holidays.Germany(years=sorted(set(dates.year)))
    x["holiday"] = [int(d in cal) for d in dates.date]
    for j in range(1, 7):
        x[f"wd{j}"] = (dates.day_of_week == j).astype(int)
    x = x.dropna()
    return x[x.groupby(level="date").price.transform("size") == 24]
