"""Hourly rainfall. Default: ERA5 reanalysis via the Open-Meteo archive API (Hersbach et al. 2020).
For the paper, calibrate/replace with BMD Dhaka gauge data or GPM IMERG (CSV loader below)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


URL = "https://archive-api.open-meteo.com/v1/archive"


def _get(params, retries=6):
    import requests

    for k in range(retries):
        r = requests.get(URL, params=params, timeout=300)
        if r.status_code == 429 or r.status_code >= 500:  # rate limit / server busy: back off and retry
            wait = 65 * (k + 1)
            print(f"      Open-Meteo returned {r.status_code}; waiting {wait} s ({r.text[:120]})")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Open-Meteo error {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("Open-Meteo kept refusing the request (rate limit). Re-run later; finished chunks are cached.")


def open_meteo_grid(bbox, start, end, n=2, cache_dir=None, pause_s=4.0):
    """Hourly ERA5 precipitation at an n x n grid over the bbox.

    The free API counts a request as several calls when it spans many weeks or several locations
    (limits: 600 calls/min, 5,000/hour, 10,000/day). One 10-year, 9-point request is ~2,300 calls and is
    refused, so we fetch one location and one year per request, pause between requests, and cache each chunk.
    """
    west, south, east, north = bbox
    lons = np.linspace(west, east, n)
    lats = np.linspace(south, north, n)
    glon, glat = np.meshgrid(lons, lats)
    glon, glat = glon.ravel(), glat.ravel()
    cache = Path(cache_dir or "data/cache/open_meteo")
    cache.mkdir(parents=True, exist_ok=True)
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    cols, times = [], None
    for i, (lo, la) in enumerate(zip(glon, glat)):
        parts = []
        for y in range(y0, y1 + 1):
            s = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01")).strftime("%Y-%m-%d")
            e = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31")).strftime("%Y-%m-%d")
            f = cache / f"era5_{la:.4f}_{lo:.4f}_{s}_{e}.json"
            if f.exists():
                js = json.loads(f.read_text())
            else:
                print(f"      rainfall point {i + 1}/{len(glon)} year {y} ...")
                js = _get({"latitude": f"{la:.4f}", "longitude": f"{lo:.4f}", "start_date": s, "end_date": e,
                           "hourly": "precipitation", "models": "era5", "timezone": "Asia/Dhaka"})
                f.write_text(json.dumps(js))
                time.sleep(pause_s)
            parts.append(pd.Series(js["hourly"]["precipitation"], index=pd.to_datetime(js["hourly"]["time"]),
                                   dtype=float))
        col = pd.concat(parts)
        col = col[~col.index.duplicated()]
        times = col.index if times is None else times
        cols.append(np.nan_to_num(col.reindex(times).values))
    rain = np.stack(cols, 1).astype(np.float32)
    return pd.DatetimeIndex(times), rain, glon, glat


def from_csv(path):
    """CSV with columns time, rain_mm (one gauge) or time, rain_mm, lon, lat (several gauges)."""
    df = pd.read_csv(path, parse_dates=["time"])
    if "lon" not in df:
        return pd.DatetimeIndex(df.time), df[["rain_mm"]].values.astype(np.float32), None, None
    piv = df.pivot_table(index="time", columns=["lon", "lat"], values="rain_mm").fillna(0.0)
    glon = np.array([c[0] for c in piv.columns])
    glat = np.array([c[1] for c in piv.columns])
    return pd.DatetimeIndex(piv.index), piv.values.astype(np.float32), glon, glat


def select_months(times, rain, months):
    m = np.isin(times.month, months)
    return times[m], rain[m]
