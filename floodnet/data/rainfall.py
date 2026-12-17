"""Hourly rainfall. Default: ERA5 reanalysis via the Open-Meteo archive API (Hersbach et al. 2020).
For the paper, calibrate/replace with BMD Dhaka gauge data or GPM IMERG (CSV loader below)."""
import numpy as np
import pandas as pd


URL = "https://archive-api.open-meteo.com/v1/archive"


def open_meteo_grid(bbox, start, end, n=3):
    import requests

    west, south, east, north = bbox
    lons = np.linspace(west, east, n)
    lats = np.linspace(south, north, n)
    glon, glat = np.meshgrid(lons, lats)
    glon, glat = glon.ravel(), glat.ravel()
    params = {"latitude": ",".join(f"{v:.4f}" for v in glat), "longitude": ",".join(f"{v:.4f}" for v in glon),
              "start_date": start, "end_date": end, "hourly": "precipitation", "models": "era5",
              "timezone": "Asia/Dhaka"}
    r = requests.get(URL, params=params, timeout=600)
    r.raise_for_status()
    js = r.json()
    js = js if isinstance(js, list) else [js]
    times = pd.to_datetime(js[0]["hourly"]["time"])
    rain = np.stack([np.nan_to_num(np.array(j["hourly"]["precipitation"], dtype=float)) for j in js], 1)
    return times, rain.astype(np.float32), glon, glat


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
