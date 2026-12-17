"""Figures for one pipeline run. Every figure is a static PNG for the README.

Colour follows the thing being drawn, in every figure:
actual price / perfect foresight = ink, naive = blue, ARX = orange, LightGBM = aqua.
Generation types use their own three colours (solar yellow, wind violet / green).
Synthetic runs get a large watermark so a demo chart can never pass as a result.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL = {"price": INK, "perfect": INK, "naive": "#257de0", "arx": "#f47230", "lgbm": "#00b894"}
NAMES = {"price": "Actual price", "perfect": "Perfect foresight", "naive": "Naive (last week)",
         "arx": "ARX (24 hourly OLS)", "lgbm": "LightGBM"}
GEN = {"solar": "#f2a600", "wind_onshore": "#6a4ce2", "wind_offshore": "#008a17"}
GEN_NAMES = {"solar": "Solar", "wind_onshore": "Wind onshore", "wind_offshore": "Wind offshore"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.facecolor": "white",
    "savefig.facecolor": "white", "legend.frameon": False})


def _style(ax, unit=None):
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if unit:
        ax.set_ylabel(unit)


def _finish(fig, out, name, title, subtitle, label):
    """Title, subtitle, source line, synthetic watermark, save."""
    fig.suptitle(title, x=.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=.99)
    fig.text(.01, .935, subtitle, ha="left", va="top", color=MUTED, fontsize=9.5)
    source = "Data: Bundesnetzagentur | SMARD.de (CC BY 4.0)" if label == "SMARD" else \
        "SYNTHETIC DEMO DATA - not market results"
    fig.text(.99, .01, source, ha="right", va="bottom", color=MUTED, fontsize=8)
    if label != "SMARD":
        fig.text(.5, .5, "SYNTHETIC DEMO", ha="center", va="center", rotation=20,
                 fontsize=54, color="#d0d0d0", alpha=.3, fontweight="bold", zorder=0)
    fig.tight_layout(rect=(0, .03, 1, .91))
    fig.savefig(out/(name+".png"), dpi=150)
    plt.close(fig)


def _end_labels(ax, frame, colors, names):
    """Write each series name at the right end of its line (text in ink, not series colour)."""
    last = frame.ffill().iloc[-1].dropna().sort_values()
    if last.empty:
        return
    span = np.ptp(ax.get_ylim()) or 1.0
    placed = []
    for key, y in last.items():
        while any(abs(y - p) < .06*span for p in placed):  # nudge so labels do not overlap
            y += .06*span
        placed.append(y)
        ax.annotate(names.get(key, key), (1.025, y), xycoords=("axes fraction", "data"),
                    color=INK, fontsize=9, va="center")
        ax.plot([1.0], [y], marker="o", markersize=6, color=colors[key], clip_on=False,
                transform=ax.get_yaxis_transform())


def _dates(ax):
    """Fewer, shorter date labels."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _monthly(frame):
    """capture_table labels months by their last day; plot them at the first day instead."""
    f = frame.copy()
    idx = f.index.tz_localize(None) if f.index.tz is not None else f.index
    f.index = idx.to_period("M").to_timestamp()
    return f


def market_figure(out, market, label):
    """Monthly mean price and number of hours with a negative price."""
    m = _monthly(market)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
    top.plot(m.index, m.mean_price, color=INK, linewidth=2)
    _style(top, "EUR/MWh")
    top.set_title("Average day-ahead price", loc="left", fontsize=10.5)
    width = 20  # days, so a 2px-ish gap remains between monthly bars
    bottom.bar(m.index, m.negative_hours.fillna(0), width=width, color=MODEL["naive"])
    _style(bottom, "hours")
    _dates(bottom)
    bottom.set_title("Hours with a negative price", loc="left", fontsize=10.5)
    _finish(fig, out, "market", "German day-ahead market, month by month",
            "Mean DE-LU price and count of hours below 0 EUR/MWh", label)


def capture_figure(out, market, label):
    """Capture rate = what one MWh of each technology earned / average price."""
    rates = market.filter(like="_capture_rate").rename(columns=lambda c: c.replace("_capture_rate", ""))
    rates = rates.dropna(how="all")
    if rates.empty:
        return
    rates = _monthly(rates)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axhline(1, color="#999999", linewidth=1, linestyle="--")
    ax.annotate("= average price", (rates.index[0], 1), xytext=(4, 4), textcoords="offset points",
                color=MUTED, fontsize=8.5)
    for key in rates:
        ax.plot(rates.index, rates[key], color=GEN.get(key, INK), linewidth=2)
    _style(ax, "capture rate")
    _dates(ax)
    _end_labels(ax, rates, GEN, GEN_NAMES)
    _finish(fig, out, "capture", "Capture rates: what a MWh of wind and solar actually earns",
            "Monthly generation-weighted price divided by the simple average price", label)


def error_figure(out, res, label):
    """Mean absolute error for each local delivery hour."""
    err = res.drop(columns="price").sub(res.price, axis=0).abs().groupby(level="hour").mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for key in err:
        ax.plot(err.index, err[key], color=MODEL.get(key, INK), linewidth=2, marker="o", markersize=3.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("delivery hour (Berlin time)")
    _style(ax, "MAE, EUR/MWh")
    _end_labels(ax, err, MODEL, NAMES)
    _finish(fig, out, "errors_by_hour", "Where the forecasts miss",
            "Mean absolute error by delivery hour over the test period", label)


def value_figure(out, daily, label):
    """Share of perfect-foresight margin and cumulative margin over the test period."""
    order = [k for k in ["naive", "arx", "lgbm", "perfect"] if k in daily]
    totals = daily[order].sum()
    share = totals/totals["perfect"] if totals["perfect"] > 0 else totals*np.nan
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [2, 3]})
    y = np.arange(len(order))
    left.barh(y, share.values, height=.62, color=[MODEL[k] for k in order])
    for i, k in enumerate(order):
        left.annotate(f"{share[k]:.0%}  (EUR {totals[k]:,.0f})", (share[k], i), xytext=(4, 0),
                      textcoords="offset points", va="center", color=INK, fontsize=9)
    left.set_yticks(y, [NAMES[k] for k in order])
    left.set_xlim(0, 1.45)
    left.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    left.grid(axis="x", color=GRID, linewidth=.8)
    left.set_axisbelow(True)
    left.spines[["top", "right"]].set_visible(False)
    left.set_title("Share of perfect foresight", loc="left", fontsize=10.5)
    cum = daily[order].cumsum()
    for k in order:
        right.plot(cum.index, cum[k], color=MODEL[k], linewidth=2.4 if k == "perfect" else 2)
    _style(right, "EUR (cumulative)")
    right.set_title("Cumulative gross margin", loc="left", fontsize=10.5)
    _dates(right)
    _end_labels(right, cum, MODEL, {k: NAMES[k] for k in order})
    _finish(fig, out, "value", "What each forecast is worth to a 1 MW / 2 MWh battery",
            "Schedule made on the forecast, settled at actual prices; gross, before costs", label)


def example_day_figure(out, res, daily, dispatch, label):
    """The test day with the largest perfect-foresight margin: prices and two battery schedules."""
    models = [k for k in ["naive", "arx", "lgbm"] if k in daily]
    day = daily.perfect.idxmax()
    best = daily[models].sum().idxmax()
    prices = res.xs(day, level="date")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
    for key in prices:
        top.plot(prices.index, prices[key], color=MODEL.get(key, INK),
                 linewidth=2.6 if key == "price" else 1.8, zorder=3 if key == "price" else 2)
    _style(top, "EUR/MWh")
    top.set_title("Actual price and the three forecasts", loc="left", fontsize=10.5)
    _end_labels(top, prices, MODEL, NAMES)
    if dispatch is not None:
        d = dispatch[dispatch.date == day]
        for key, width, alpha in [("perfect", 5, .3), (best, 2, 1)]:  # wide pale line under, so overlap stays visible
            plan = d[d.model == key].set_index("hour")
            net = plan.discharge - plan.charge
            bottom.step(net.index, net.values, where="mid", color=MODEL[key], linewidth=width,
                        alpha=alpha, label=f"{NAMES[key]}: EUR {daily.loc[day, key]:,.0f}")
        bottom.axhline(0, color="#999999", linewidth=1)
        bottom.legend(loc="upper left", fontsize=9)
    _style(bottom, "MW  (+ sell / - buy)")
    bottom.set_title("Battery schedule", loc="left", fontsize=10.5)
    bottom.set_xticks(range(0, 24, 2))
    bottom.set_xlabel("delivery hour (Berlin time)")
    _finish(fig, out, "example_day", f"One day up close: {day.date()}",
            "Test day with the largest perfect-foresight margin; schedules from perfect foresight "
            f"and from {NAMES[best]}", label)


def figures(out, market, res, daily, label, dispatch=None):
    """Write all figures for one run into the run's output folder."""
    market_figure(out, market, label)
    capture_figure(out, market, label)
    error_figure(out, res, label)
    value_figure(out, daily, label)
    example_day_figure(out, res, daily, dispatch, label)
