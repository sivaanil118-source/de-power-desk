import numpy as np
import pandas as pd
from powerdesk.config import TZ


def make_hourly(start, end):
    """Made-up hourly data with the right shape, for tests and the offline demo only."""
    rng = np.random.default_rng(42)
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    t = idx.tz_convert(TZ)
    n = len(idx)
    x = pd.DataFrame(index=idx)
    x["solar"] = np.maximum(0, np.cos((t.hour - 13)*np.pi/12))*rng.uniform(12000, 38000, n)
    x["wind_onshore"] = 16000 + 11000*np.sin(np.arange(n)/33)
    x["wind_offshore"] = rng.uniform(1000, 7000, n)
    x["load"] = 54000 + 8000*np.sin((t.hour-7)*np.pi/12) - 6000*(t.day_of_week >= 5)
    x["price"] = (x.load-x.solar-x.wind_onshore-x.wind_offshore)*0.003 + rng.normal(0, 9, n)
    for k in ["solar", "wind_onshore", "wind_offshore"]:
        x["fc_"+k] = x[k]*rng.uniform(.8, 1.2, n)
    return x
