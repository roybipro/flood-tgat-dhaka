"""Elevation from Copernicus GLO-30 (open data on AWS) or a user-supplied GeoTIFF (e.g. FABDEM)."""
import math
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

GLO30 = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"


def _tile_name(lat, lon):
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def download_glo30(bbox, cache_dir):
    import requests

    west, south, east, north = bbox
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for lat in range(math.floor(south), math.floor(north) + 1):
        for lon in range(math.floor(west), math.floor(east) + 1):
            name = _tile_name(lat, lon)
            p = cache / f"{name}.tif"
            if not p.exists():
                r = requests.get(GLO30.format(n=name), timeout=300)
                r.raise_for_status()
                p.write_bytes(r.content)
            paths.append(p)
    return paths


def sample_elevation(paths, lon, lat):
    import rasterio

    elev = np.full(len(lon), np.nan)
    for p in paths:
        with rasterio.open(p) as src:
            b = src.bounds
            m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top) & np.isnan(elev)
            if m.any():
                elev[m] = np.array([v[0] for v in src.sample(zip(lon[m], lat[m]))], dtype=float)
    if np.isnan(elev).any():
        raise ValueError("Some nodes fall outside the DEM tiles")
    return elev


def terrain_features(x, y, elev, radius_m=300.0):
    """Topographic position index (elev minus neighbourhood mean) and a 0-1 sink score."""
    tree = cKDTree(np.c_[x, y])
    nbrs = tree.query_ball_point(np.c_[x, y], radius_m)
    mean = np.array([elev[n].mean() for n in nbrs])
    tpi = elev - mean
    sink = 1.0 / (1.0 + np.exp(tpi / max(np.std(tpi), 1e-3)))  # low relative elevation -> close to 1
    return tpi, sink
