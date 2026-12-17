import warnings
import pandas as pd
import requests

from powerdesk.config import SERIES, TZ
from powerdesk.data.smard import download_series


def quarter_to_hour(s, energy=False):
    """Hourly value from four quarter-hours: mean for prices, sum for energy. Incomplete hours -> NaN."""
    if s.index.has_duplicates or not s.index.floor("15min").equals(s.index):
        raise ValueError("Expected unique quarter-hour boundaries in UTC")
    g = s.resample("h")
    return g.sum(min_count=4) if energy else g.mean().where(g.count() == 4)


def build(start, end, extended=False):
    """Download all series onto one hourly UTC grid. Returns (hourly frame, quarter-hour prices or None)."""
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    data = {}
    for name in SERIES:
        if name.startswith("fc_") and not extended:
            continue
        print("Downloading", name, flush=True)
        data[name] = download_series(name, start, end)
    frame = pd.DataFrame(data, index=grid)
    q = None
    switch = pd.Timestamp("2025-10-01", tz=TZ).tz_convert("UTC")
    if end > switch:
        try:
            q = download_series("price", max(start, switch), end, "quarterhour")
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
            warnings.warn("Quarter-hour series unavailable. Using published hourly prices.")
        if q is not None and len(q):
            hourly = quarter_to_hour(q)
            frame["price"] = hourly.reindex(grid).combine_first(frame.price)
    if frame.count().eq(0).any():
        raise ValueError(f"Empty SMARD fields: {frame.count().to_dict()}")
    return frame, q
