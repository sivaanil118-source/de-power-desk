"""Run the whole study: data -> market tables -> forecasts -> battery value -> figures.

Run from the repository root:  python -m powerdesk.pipeline  (add --demo for offline data).
Each run writes a new timestamped folder under results/SMARD or results/SYNTHETIC.
"""
import argparse
import hashlib
import warnings
from pathlib import Path
from itertools import combinations

import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from powerdesk.config import TZ, BatteryParams
from powerdesk.synthetic import make_hourly
from powerdesk.data.build import build
from powerdesk.analysis.market import capture_table
from powerdesk.battery.lp import solve_day
from powerdesk.forecast.features import build_features
from powerdesk.forecast.models import walk_forward
from powerdesk.forecast.evaluate import diebold_mariano, error_table
from powerdesk.value import forecast_value
from powerdesk.plots import figures
from powerdesk.report import findings, load_run


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true")
    modes.add_argument("--skip-download", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--no-lgbm", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--test", default="2025-01-01")
    args = parser.parse_args()
    if args.demo:
        args.start, args.test, args.end = "2024-07-01", "2025-01-01", "2025-02-01"
    start, end = [pd.Timestamp(d, tz=TZ).tz_convert("UTC") for d in (args.start, args.end)]
    if not start < pd.Timestamp(args.test, tz=TZ) < end:
        parser.error("Expected start < test < end")
    label = "SYNTHETIC" if args.demo else "SMARD"
    mode = "extended" if args.extended else "baseline"
    key = f"{mode}-{start.date()}-{end.date()}"
    cache = Path("data/processed") / key
    out = Path("results") / label / key / pd.Timestamp.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    q = None
    if args.demo:
        df = make_hourly(start, end)
    elif args.skip_download:
        df = pd.read_parquet(cache/"hourly.parquet")
        if (cache/"quarter.parquet").exists():
            q = pd.read_parquet(cache/"quarter.parquet").price
    else:
        df, q = build(start, end, args.extended)
        cache.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache/"hourly.parquet")
        (cache/"quarter.parquet").unlink(missing_ok=True)
        if q is not None and len(q):
            q.rename("price").to_frame().to_parquet(cache/"quarter.parquet")
    digest = hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
    (out/"run.txt").write_text(f"{label}\n{vars(args)}\nHourly data hash {digest}\n")
    df.isna().mean().to_csv(out/"missing_fraction.csv")
    market = capture_table(df, "ME")
    market.to_csv(out/"monthly.csv")
    capture_table(df).to_csv(out/"annual.csv")
    train = df.price.tz_convert(TZ)
    train = train[train.index < pd.Timestamp(args.test, tz=TZ)].resample("D").mean().dropna()
    if len(train) >= 60 and train.nunique() > 1:
        # KPSS p-values are interpolated from a table and capped at 0.01 / 0.10;
        # statsmodels warns about that and about a future return type, which changes nothing here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stats = {"ADF_p": adfuller(train)[1], "KPSS_p": kpss(train, nlags="auto")[1]}
        pd.Series(stats).to_csv(out/"training_diagnostics.csv")
    x = build_features(df, args.extended)
    res = walk_forward(x, args.test, not args.no_lgbm)
    res.to_parquet(out/"forecasts.parquet")
    scores = error_table(res)
    scores.to_csv(out/"forecast_errors.csv")
    pairs = combinations(reversed(res.columns.drop("price").tolist()), 2)
    pd.DataFrame([diebold_mariano(res, a, b) for a, b in pairs]).to_csv(out/"dm.csv", index=False)
    daily, value, dispatch = forecast_value(res)
    daily.to_csv(out/"daily.csv")
    value.to_csv(out/"forecast_value.csv")
    dispatch.to_csv(out/"dispatch.csv", index=False)
    if q is not None and len(q):
        rows = []
        local = q.tz_convert(TZ)
        for day, part in local.groupby(local.index.normalize()):
            date = day.tz_localize(None)
            if date in daily.index and len(part)==96 and part.notna().all():
                rows.append(dict(date=date, hourly=daily.loc[date, "perfect"],
                                 quarter=solve_day(part, dt=.25).profit))
        if rows:
            pd.DataFrame(rows).to_csv(out/"resolution.csv", index=False)
    if args.sensitivity:
        rows = []
        for eff in (.80, .85, .90):
            for energy in (1, 2, 4):
                bp = BatteryParams(energy=energy, efficiency=eff)
                total = sum(solve_day(g.price, bp).profit for _, g in res.groupby(level="date"))
                rows.append(dict(efficiency=eff, duration=energy, perfect_eur=total))
        pd.DataFrame(rows).to_csv(out/"sensitivity.csv", index=False)
    figures(out, market, res, daily, label, dispatch)
    sentences = "\n".join(f"- {s}" for s in findings(load_run(out)))
    report = (f"# {label} / {mode}\n\n{sentences}\n\n"
              f"~~~\n{scores.round(3)}\n\n{value.round(3).to_string()}\n~~~\n")
    (out/"HEADLINE.md").write_text(report)
    print(report, out)
    if label == "SMARD":
        print("\nAfter checking the run (HOW_TO_RUN.md), put it on GitHub with: "
              "python -m powerdesk.publish")


if __name__ == "__main__":
    main()
