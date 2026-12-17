"""Value of a forecast: plan the battery on forecast prices, get paid at actual prices.

The perfect-foresight plan (planned on actual prices) is the upper bound for every day.
"""
import pandas as pd
import numpy as np
from powerdesk.battery.lp import solve_day, settle
from powerdesk.config import BatteryParams


def forecast_value(res, bp=BatteryParams()):
    """Daily margins, a summary per model, and every hourly schedule.

    res has one row per (date, hour), the actual price column and one column per forecast.
    rank_corr: average within-day Spearman correlation between forecast and actual prices.
    """
    rows, dispatch = [], []
    for day, frame in res.groupby(level="date"):
        if len(frame) != 24 or frame.isna().any().any():
            raise ValueError("Incomplete valuation day")
        row = {"date": day}
        for col in frame:
            label = "perfect" if col == "price" else col
            plan = solve_day(frame[col], bp)
            row[label] = settle(plan, frame.price)
            dispatch.append(pd.DataFrame(dict(date=day, hour=range(24), model=label,
                                               charge=plan.charge, discharge=plan.discharge,
                                               soc=plan.soc, milp=plan.used_milp)))
        rows.append(row)
    if not rows:
        raise ValueError("No complete days")
    daily = pd.DataFrame(rows).set_index("date")
    summary = pd.DataFrame(dict(total_eur=daily.sum(), annualised_eur_mw=daily.mean()*365/bp.power,
                                share_of_perfect=daily.sum()/daily.perfect.sum()
                                if daily.perfect.sum() > 0 else np.nan,
                                loss_days=(daily < -1e-6).sum()))
    summary["increment_vs_naive_eur"] = daily.sum()-daily.naive.sum()
    for col in res.columns.drop("price"):
        ranks = res[[col, "price"]].groupby(level="date").rank()
        summary.loc[col, "rank_corr"] = np.mean([g[col].corr(g.price) for _, g in
                                                ranks.groupby(level="date") if g[col].nunique()>1
                                                and g.price.nunique()>1] or [np.nan])
    return daily, summary, pd.concat(dispatch)
