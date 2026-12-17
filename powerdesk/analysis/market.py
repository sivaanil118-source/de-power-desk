"""Market facts: negative-price hours and capture rates of wind and solar."""
import numpy as np
from powerdesk.config import TZ


def capture_table(df, freq="YE"):
    """Per period: coverage, negative hours, mean price, capture price and capture rate.

    capture price = sum(generation * price) / sum(generation)
    capture rate  = capture price / simple mean price over the same hours
    """
    x = df.tz_convert(TZ)
    g = x.price.resample(freq)
    result = g.count().to_frame("priced_hours")
    result["total_grid_hours"] = g.size()
    result["negative_hours"] = x.price.lt(0).resample(freq).sum().where(g.count() > 0)
    result["mean_price"] = g.mean()
    for k in ["solar", "wind_onshore", "wind_offshore"]:
        if k not in x:
            continue
        weights = x[k].where(x.price.notna())
        base = x.price.where(weights.notna()).resample(freq).mean()
        cap = (weights*x.price).resample(freq).sum()/weights.resample(freq).sum().replace(0, np.nan)
        result[k+"_hours"] = weights.resample(freq).count()
        result[k+"_capture_price"] = cap
        result[k+"_capture_rate"] = cap/base.where(base.abs() > 1e-8)
    return result
