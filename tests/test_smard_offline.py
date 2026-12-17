"""The real-data path (download -> build -> pipeline -> publish) against a fake SMARD server.

The fake serves the same JSON layout as SMARD's chart API: an index of weekly chunk
timestamps, then one file per chunk with [milliseconds, value] pairs and null for
hours not yet published. No network is used.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import requests

from powerdesk import pipeline
from powerdesk.config import SERIES, TZ
from powerdesk.data import smard
from powerdesk.data.build import build
from powerdesk.publish import END, START, publish
from powerdesk.synthetic import make_hourly

NAME = {v: k for k, v in SERIES.items()}
FIRST, LAST = pd.Timestamp("2025-04-28", tz=TZ), pd.Timestamp("2025-11-10", tz=TZ)  # Mondays


def make_fake():
    hourly = make_hourly(FIRST.tz_convert("UTC"), LAST.tz_convert("UTC"))
    q_index = pd.date_range(FIRST, LAST, freq="15min", inclusive="left").tz_convert("UTC")
    wiggle = np.tile([-6., -2., 2., 6.], len(q_index)//4)  # quarters differ, hours average out
    quarter = pd.Series(hourly.price.reindex(q_index, method="ffill").to_numpy() + wiggle, q_index)
    stamps = [int(t.tz_convert("UTC").timestamp()*1000)
              for t in pd.date_range(FIRST, LAST, freq="7D", inclusive="left")]
    calls = []

    def fetch(url):
        calls.append(url)
        file = url.rsplit("/", 1)[1][:-5]
        name = NAME[int(url.split("/")[-3])]
        if file.startswith("index_"):
            if file == "index_quarterhour" and name != "price":
                response = requests.Response()
                response.status_code = 404
                raise requests.HTTPError(response=response)
            return {"timestamps": stamps}
        _, _, res, ts = file.split("_")
        lo = pd.Timestamp(int(ts), unit="ms", tz="UTC")
        hi = lo + pd.Timedelta(days=7)
        s = quarter if res == "quarterhour" else hourly[name]
        part = s[(s.index >= lo) & (s.index < hi)]
        rows = [[int(t.timestamp()*1000), float(v)] for t, v in part.items()]
        rows += [[rows[-1][0] + 3_600_000, None]]  # SMARD pads unpublished slots with null
        return {"meta_data": {}, "series": rows}

    return fetch, hourly, quarter, calls


@pytest.fixture
def fake_smard(monkeypatch, tmp_path):
    fetch, hourly, quarter, calls = make_fake()
    monkeypatch.setattr(smard, "fetch", fetch)
    monkeypatch.setattr(smard.time, "sleep", lambda seconds: None)  # the real pause is for SMARD's servers
    monkeypatch.chdir(tmp_path)
    return hourly, quarter, calls


def test_build_matches_source(fake_smard):
    hourly, quarter, calls = fake_smard
    start = pd.Timestamp("2025-09-01", tz=TZ).tz_convert("UTC")
    end = pd.Timestamp("2025-10-15", tz=TZ).tz_convert("UTC")
    frame, q = build(start, end, extended=True)
    assert len(frame) == (end - start)/pd.Timedelta(hours=1)
    assert frame.notna().all().all()
    pd.testing.assert_series_equal(frame.load, hourly.load[start:end - pd.Timedelta(hours=1)],
                                   check_names=False, check_freq=False)
    after = frame.index >= pd.Timestamp("2025-10-01", tz=TZ)
    assert np.allclose(frame.price[after], hourly.price.reindex(frame.index[after]))
    assert len(q) == after.sum()*4
    n = len(calls)
    build(start, end, extended=True)  # second run: only the newest chunks are fetched again
    assert len(calls) - n < n


def test_real_path_end_to_end(fake_smard, tmp_path):
    old = sys.argv
    sys.argv = ["pipeline", "--start", "2025-05-01", "--test", "2025-10-01",
                "--end", "2025-11-01", "--no-lgbm"]
    try:
        pipeline.main()
    finally:
        sys.argv = old
    run = next(tmp_path.glob("results/SMARD/*/*"))
    res = pd.read_csv(run/"resolution.csv")
    assert len(res) > 20 and (res.quarter >= res.hourly - 1e-6).all()  # finer prices never hurt
    readme = tmp_path/"README.md"
    readme.write_text(f"# x\n{START}\n{END}\n")
    publish(run, readme, tmp_path/"docs")
    text = readme.read_text()
    assert "SYNTHETIC" not in text and "15-minute products" in text
    assert (tmp_path/"docs/figures/example_day.png").exists()
