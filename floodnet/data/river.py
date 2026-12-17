"""River stage (FFWC / BWDB). Turned into a drainage-blocking factor: Dhaka's storm drains outfall to the
Buriganga/Turag/Balu, so high river stage reduces drainage (backwater)."""
import numpy as np
import pandas as pd


def block_factor(times, cfg_river):
    if not cfg_river or not cfg_river.get("csv"):
        return np.zeros(len(times), dtype=np.float32)
    df = pd.read_csv(cfg_river["csv"], parse_dates=["time"])
    if "station" in df and cfg_river.get("station"):
        df = df[df.station == cfg_river["station"]]
    s = df.set_index("time")["wl_m"].sort_index()
    s = s[~s.index.duplicated()]
    s = s.reindex(s.index.union(times)).interpolate("time").reindex(times).bfill().ffill()
    lo, hi = cfg_river["normal_m"], cfg_river["danger_m"]
    f = np.clip((s.values - lo) / (hi - lo), 0, 1) * cfg_river.get("max_block", 0.7)
    return f.astype(np.float32)
