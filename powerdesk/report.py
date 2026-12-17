"""Turn the CSV files of one run into plain-language findings and Markdown tables.

Every sentence is computed from the run's own files, so nothing in the README is typed by hand.
"""
from pathlib import Path

import pandas as pd

NAMES = {"perfect": "Perfect foresight", "naive": "Seasonal naive (last week)",
         "arx": "ARX (24 hourly OLS)", "lgbm": "LightGBM"}
SHORT = {"perfect": "perfect foresight", "naive": "the naive forecast",
         "arx": "the ARX model", "lgbm": "LightGBM"}


def load_run(run):
    """Read the files a run directory needs for reporting."""
    run = Path(run)
    text = (run/"run.txt").read_text()
    out = dict(path=run, label=text.splitlines()[0].strip(),
               mode="extended" if "'extended': True" in text else "baseline",
               errors=pd.read_csv(run/"forecast_errors.csv", index_col=0),
               value=pd.read_csv(run/"forecast_value.csv", index_col=0),
               dm=pd.read_csv(run/"dm.csv"),
               daily=pd.read_csv(run/"daily.csv", index_col=0, parse_dates=True),
               annual=pd.read_csv(run/"annual.csv", index_col=0))
    for name in ("resolution", "sensitivity"):
        f = run/f"{name}.csv"
        out[name] = pd.read_csv(f) if f.exists() else None
    return out


def _p(p):
    return "p < 0.001" if p < .001 else f"p = {p:.3f}"


def dm_row(dm, a, b):
    """The Diebold-Mariano row comparing models a and b (either order)."""
    hit = dm[((dm.A == a) & (dm.B == b)) | ((dm.A == b) & (dm.B == a))]
    return None if hit.empty else hit.iloc[0]


def findings(r):
    """Return the headline findings of a run as a list of plain sentences."""
    e, v, d = r["errors"], r["value"], r["daily"]
    models = [m for m in e.index if m != "naive"]
    out = [f"Test period: {len(d)} complete delivery days, {d.index.min().date()} to "
           f"{d.index.max().date()} ({r['mode']} information set)."]
    if models:
        best = e.loc[models, "MAE"].idxmin()
        cut = 1 - e.loc[best, "MAE"]/e.loc["naive", "MAE"]
        row = dm_row(r["dm"], best, "naive")
        test = f" (Diebold-Mariano {_p(row.p_value)})" if row is not None and pd.notna(row.p_value) else ""
        out.append(f"Most accurate forecast: {NAMES[best]}, mean absolute error "
                   f"{e.loc[best, 'MAE']:.1f} EUR/MWh against {e.loc['naive', 'MAE']:.1f} for last "
                   f"week's prices, {cut:.0%} lower{test}.")
        top = v.loc[models, "total_eur"].idxmax()
        out.append(f"Most valuable forecast: a 1 MW / 2 MWh battery scheduled on {SHORT[top]} earned "
                   f"EUR {v.loc[top, 'total_eur']:,.0f} gross, {v.loc[top, 'share_of_perfect']:.0%} of "
                   f"the EUR {v.loc['perfect', 'total_eur']:,.0f} available with perfect foresight. "
                   f"Last week's prices captured {v.loc['naive', 'share_of_perfect']:.0%}.")
        if top != best:
            out.append(f"The most accurate forecast ({NAMES[best]}) was not the most valuable one "
                       f"({NAMES[top]}): the battery needs the order of hours, not the exact level.")
    a = r["annual"]
    full = a[(a.total_grid_hours >= 8700) & (a.priced_hours >= .95*a.total_grid_hours)]  # whole years only
    if len(full):
        year, row = str(full.index[-1])[:4], full.iloc[-1]
        bits = []
        if "solar_capture_rate" in row and pd.notna(row.solar_capture_rate):
            bits.append(f"each MWh of solar earned {row.solar_capture_rate:.0%} of the average price")
        if pd.notna(row.negative_hours):
            bits.append(f"{int(row.negative_hours)} hours had a negative price")
        if bits:
            out.append(f"Market in {year}: " + " and ".join(bits) + ".")
    res = r["resolution"]
    if res is not None and len(res) and res.hourly.sum() > 0:
        gain = res.quarter.sum()/res.hourly.sum() - 1
        out.append(f"15-minute products: on {len(res)} days with quarter-hour prices, scheduling by "
                   f"quarter-hour raised the perfect-foresight margin by {gain:.0%} over hourly scheduling.")
    out.append("All margins are gross simulations for a price-taking battery: no fees, degradation, "
               "imbalance costs or capital costs.")
    return out


def md_table(frame, formats):
    """Small Markdown table without extra dependencies."""
    cols = list(formats)
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "---:|"*len(cols)]
    for idx, row in frame.iterrows():
        cells = [formats[c](row[c]) if pd.notna(row[c]) else "" for c in cols]
        lines.append(f"| {NAMES.get(idx, idx)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def results_table(r):
    """One table joining forecast accuracy and forecast value."""
    t = r["value"].join(r["errors"], how="left")
    t = t.loc[[k for k in ["naive", "arx", "lgbm", "perfect"] if k in t.index]]
    t = t.rename(columns={"MAE": "MAE (EUR/MWh)", "rMAE": "MAE vs naive",
                          "total_eur": "Gross margin (EUR)", "share_of_perfect": "Share of perfect",
                          "loss_days": "Loss days", "rank_corr": "Rank corr."})
    num = lambda f: (lambda x: format(x, f))
    return md_table(t, {"MAE (EUR/MWh)": num(".1f"), "MAE vs naive": num(".2f"),
                        "Gross margin (EUR)": num(",.0f"), "Share of perfect": num(".0%"),
                        "Loss days": lambda x: str(int(x)), "Rank corr.": num(".2f")})


def dm_table(r):
    dm = r["dm"].copy()
    lines = ["| Comparison | Days | Mean loss difference (EUR/MWh) | DM statistic | p-value |",
             "|---|---:|---:|---:|---:|"]
    for _, x in dm.iterrows():
        stat = "" if pd.isna(x.DM) else f"{x.DM:.2f}"
        p = "" if pd.isna(x.p_value) else ("< 0.001" if x.p_value < .001 else f"{x.p_value:.3f}")
        lines.append(f"| {NAMES.get(x.A, x.A)} vs {NAMES.get(x.B, x.B)} | {int(x.days)} | "
                     f"{x.mean_diff:.2f} | {stat} | {p} |")
    return "\n".join(lines) + "\n\nNegative mean difference: the first model has smaller absolute errors."
