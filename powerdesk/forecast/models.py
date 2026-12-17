"""Walk-forward forecasts: refit every 7 days on the previous 730 days, never on the future."""
import numpy as np
import pandas as pd


def walk_forward(x, test_start, use_lgbm=True, train_days=730, refit=7):
    """Forecast every test day with three models.

    naive: same hour one week earlier.
    arx:   24 separate OLS regressions, one per delivery hour.
    lgbm:  one gradient-boosted tree model pooled over all hours.
    """
    dates = x.index.get_level_values("date")
    targets = dates[dates >= pd.Timestamp(test_start)].unique().sort_values()
    if not len(targets):
        raise ValueError("No complete test days after feature filtering")
    if use_lgbm:
        from lightgbm import LGBMRegressor
    fields = x.columns.drop("price").tolist()
    linear = [k for k in fields if not k.startswith("fc_") and
              k not in ("hour_of_day", "load_proxy")]

    def design(frame):
        return np.column_stack([np.ones(len(frame)), frame[linear].to_numpy(float)])

    blocks = []
    for i in range(0, len(targets), refit):
        first = targets[i]
        train = x[(dates < first) & (dates >= first-pd.Timedelta(days=train_days))]
        if len(train) < 60*24:
            raise ValueError(f"Need 60 complete training days before {first.date()}")
        test = x[dates.isin(targets[i:i+refit])]
        pred = test[["price"]].copy()
        pred["naive"] = test.p_lag7
        pred["arx"] = np.nan
        for h, sub in test.groupby(level="hour"):
            sample = train.xs(h, level="hour")
            beta = np.linalg.lstsq(design(sample), sample.price, rcond=None)[0]
            pred.loc[sub.index, "arx"] = design(sub) @ beta
        if use_lgbm:
            model = LGBMRegressor(n_estimators=400, learning_rate=.05, num_leaves=31,
                                  min_child_samples=50, subsample=.8, subsample_freq=1,
                                  colsample_bytree=.8, random_state=42, n_jobs=2, verbosity=-1)
            model.fit(train[fields], train.price)
            pred["lgbm"] = model.predict(test[fields])
        blocks.append(pred)
    out = pd.concat(blocks).sort_index()
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite predictions")
    return out
