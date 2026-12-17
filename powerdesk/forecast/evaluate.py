"""Forecast accuracy and the Diebold-Mariano test of equal accuracy."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def error_table(res):
    """MAE, RMSE and rMAE (MAE relative to the naive forecast)."""
    errors = res.drop(columns="price").sub(res.price, axis=0)
    mae = errors.abs().mean()
    return pd.DataFrame(dict(MAE=mae, RMSE=(errors**2).mean()**.5,
                             rMAE=mae/mae.naive if mae.naive else np.nan))


def diebold_mariano(res, a, b):
    """Is model a more accurate than model b? Two-sided test on daily mean absolute-error gaps.

    Daily averaging removes the strong correlation between the 24 hours of one day; the
    remaining autocorrelation across days is handled by a Newey-West (Bartlett) variance.
    """
    loss = (res[a]-res.price).abs() - (res[b]-res.price).abs()
    daily = loss.groupby(level="date").mean()
    x = (daily-daily.mean()).to_numpy()
    n = len(x)
    lag = min(n-1, int(4*(n/100)**(2/9)))
    variance = x @ x / n
    for k in range(1, lag+1):
        variance += 2*(1-k/(lag+1))*(x[k:] @ x[:-k])/n
    dm = daily.mean()/np.sqrt(variance/n) if variance > 1e-14 and n > 1 else np.nan
    return dict(A=a, B=b, days=n, mean_diff=daily.mean(), DM=dm,
                p_value=2*norm.sf(abs(dm)), HAC_lags=lag)
