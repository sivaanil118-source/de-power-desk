"""Download SMARD chart data (Bundesnetzagentur, CC BY 4.0) with a local cache in data/raw."""
import json
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from powerdesk.config import SERIES

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


def fetch(url):
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def download_series(name, start, end, resolution="hour"):
    """One series between start and end (UTC). SMARD serves it in weekly JSON chunks.

    Cached chunks are reused, except the newest two, which SMARD may still update.
    """
    fid = SERIES[name]
    zone = "DE-LU" if name == "price" else "DE"
    base = f"https://www.smard.de/app/chart_data/{fid}/{zone}"
    stamps = sorted(fetch(f"{base}/index_{resolution}.json")["timestamps"])
    rows = []
    for stamp in stamps:
        when = pd.Timestamp(stamp, unit="ms", tz="UTC")
        if not start - pd.Timedelta(days=8) <= when < end:
            continue
        key = f"{fid}_{zone}_{resolution}_{stamp}.json"
        path = Path("data/raw") / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and stamp not in stamps[-2:]:
            chunk = json.loads(path.read_text())
        else:
            chunk = fetch(f"{base}/{key}")
            if not isinstance(chunk.get("series"), list):
                raise ValueError(f"Unexpected SMARD payload for {key}")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(chunk))
            tmp.replace(path)
            time.sleep(0.2)
        rows.extend(chunk["series"])
    df = pd.DataFrame(rows, columns=["ms", "value"]).dropna()
    if df.groupby("ms").value.nunique().gt(1).any():
        raise ValueError(f"Conflicting timestamps in {name}")
    df = df.drop_duplicates("ms").sort_values("ms")
    idx = pd.to_datetime(df.ms, unit="ms", utc=True)
    s = pd.Series(df.value.to_numpy(float), index=idx, name=name)
    return s[(s.index >= start) & (s.index < end)]
