"""A synthetic grid city with a smooth random terrain and stochastic storms.
Used for tests and for sanity-checking the method; never reported as Dhaka results."""
import numpy as np
import pandas as pd

from .geo import idw_weights


def make_city(grid=30, spacing_m=150.0, n_hospitals=6, seed=0):
    rng = np.random.default_rng(seed)
    ii, jj = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    x = (jj.ravel() * spacing_m).astype(float)
    y = (ii.ravel() * spacing_m).astype(float)
    n = grid * grid
    # terrain: gentle slope + gaussian bumps and depressions (metres)
    elev = 8.0 + 0.0008 * x
    for _ in range(14):
        cx, cy = rng.uniform(0, x.max()), rng.uniform(0, y.max())
        amp, s = rng.normal(0, 1.5), rng.uniform(200, 700)
        elev += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    elev += rng.normal(0, 0.05, n)
    nodes = pd.DataFrame({"nid": np.arange(n), "lon": 90.35 + x / 102_000, "lat": 23.70 + y / 111_000,
                          "x": x, "y": y, "elev": elev})
    segs, arcs = [], []
    for i in range(grid):
        for j in range(grid):
            a = i * grid + j
            for di, dj in ((0, 1), (1, 0)):
                if i + di < grid and j + dj < grid:
                    b = (i + di) * grid + (j + dj)
                    arterial = (i % 6 == 0 and di == 0) or (j % 6 == 0 and dj == 0)
                    hw = 1 if arterial else 5
                    spd = 35.0 if arterial else 18.0
                    eid = len(segs)
                    segs.append({"eid": eid, "u": a, "v": b, "length_m": spacing_m, "hw_class": hw, "speed_kph": spd})
                    tt = spacing_m / (spd / 3.6)
                    arcs += [{"u": a, "v": b, "eid": eid, "travel_time_s": tt},
                             {"u": b, "v": a, "eid": eid, "travel_time_s": tt}]
    hosp_nodes = rng.choice(n, n_hospitals, replace=False)
    hospitals = pd.DataFrame({"hid": np.arange(n_hospitals), "name": [f"H{k}" for k in range(n_hospitals)],
                              "lon": nodes.lon.values[hosp_nodes], "lat": nodes.lat.values[hosp_nodes],
                              "nid": hosp_nodes, "source": "synthetic"})
    return nodes, pd.DataFrame(segs), pd.DataFrame(arcs), hospitals


def make_rain(hours, nodes, n_grid=4, seed=0):
    """Storm process: Poisson storm arrivals, gamma intensities, per-gauge multipliers."""
    rng = np.random.default_rng(seed + 1)
    g = int(np.sqrt(n_grid))
    gx, gy = np.meshgrid(np.linspace(nodes.x.min(), nodes.x.max(), g), np.linspace(nodes.y.min(), nodes.y.max(), g))
    gx, gy = gx.ravel(), gy.ravel()
    rain = np.zeros((hours, len(gx)), dtype=np.float32)
    t = 0
    while t < hours:
        t += int(rng.exponential(55)) + 1
        dur = int(rng.integers(1, 9))
        peak = rng.gamma(1.4, 14.0)  # mm/h, heavy-tailed
        mult = rng.lognormal(0, 0.35, len(gx))
        shape = np.sin(np.linspace(0.3, np.pi - 0.3, dur))
        for k in range(dur):
            if t + k < hours:
                rain[t + k] = peak * shape[k] * mult
        t += dur
    times = pd.date_range("2000-06-01", periods=hours, freq="h")
    return times, rain, gx, gy, idw_weights(nodes.x.values, nodes.y.values, gx, gy)
