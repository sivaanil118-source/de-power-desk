import numpy as np
import pandas as pd
import pytest
from powerdesk.config import BatteryParams
from powerdesk.analysis.market import capture_table
from powerdesk.data.build import quarter_to_hour
from powerdesk.synthetic import make_hourly
from powerdesk.forecast.features import build_features
from powerdesk.forecast.models import walk_forward
from powerdesk.forecast.evaluate import diebold_mariano
from powerdesk.battery.lp import solve_day, settle
from powerdesk.value import forecast_value


@pytest.fixture
def data():
    return make_hourly(pd.Timestamp("2024-09-01", tz="UTC"), pd.Timestamp("2025-01-15", tz="UTC"))


def test_capture(data):
    x = data.iloc[:2].copy()
    x["solar"], x["price"] = [1, 0], [10, 30]
    assert capture_table(x).solar_capture_rate.iloc[0] == .5


def test_quarters():
    s = pd.Series([1., 2., 3., 4.], index=pd.date_range("2025-10-01", periods=4, freq="15min", tz="UTC"))
    assert quarter_to_hour(s).iloc[0] == 2.5
    assert quarter_to_hour(s, True).iloc[0] == 10
    assert pd.isna(quarter_to_hour(s[:-1]).iloc[0])


def test_dst_and_lag(data):
    x = build_features(data)
    assert pd.Timestamp("2024-10-27") not in x.index.get_level_values(0)
    assert x.loc[(pd.Timestamp("2025-01-10"), 5), "p_lag7"] == x.loc[(pd.Timestamp("2025-01-03"), 5), "price"]


def test_target_invariance(data):
    def predict():
        return walk_forward(build_features(data), "2025-01-01", False).iloc[:24, 1:]
    before = predict()
    data.loc[data.index.tz_convert("Europe/Berlin").strftime("%Y-%m-%d")=="2025-01-01", "price"] += 500
    pd.testing.assert_frame_equal(before, predict())


def test_short_history(data):
    with pytest.raises(ValueError, match="60 complete"):
        walk_forward(build_features(data), "2024-09-20", False)


def test_hand_solution():
    plan = solve_day([0, 100], BatteryParams(efficiency=.81))
    assert plan.profit == pytest.approx(81)
    assert settle(plan, [10, 80]) == pytest.approx(54.8)


@pytest.mark.parametrize("p", [[-100], [-50, -20, 200, -5], [50]*24, [10, 90]*12])
def test_physics(p):
    r = solve_day(p)
    eta = np.sqrt(.88)
    assert np.allclose(r.soc, 1+np.cumsum(eta*r.charge-r.discharge/eta))
    assert r.soc[-1] == pytest.approx(1)
    assert r.soc.min() >= -1e-6 and r.soc.max() <= 2+1e-6
    assert r.discharge.sum()/eta <= 2+1e-6
    assert np.minimum(r.charge, r.discharge).max() < 1e-6
    if len(set(p)) == 1:
        assert abs(r.profit) < 1e-6


def test_bound(data):
    res = walk_forward(build_features(data, True), "2025-01-01", False)
    daily, _, _ = forecast_value(res)
    assert (daily.arx <= daily.perfect+1e-5).all()
    assert np.isnan(diebold_mariano(res, "arx", "arx")["DM"])
