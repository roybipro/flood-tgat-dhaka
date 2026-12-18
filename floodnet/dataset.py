"""Build and load the processed bundle shared by every model and by the accessibility analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import out_dir
from .data import synthetic
from .data.dem import terrain_features
from .simulate import calibrate_drainage, calibrate_rain_scale, flood_durations, simulate


# ----------------------------------------------------------------------------------------------------------
# building

def build_synthetic(cfg):
    s = cfg["synthetic"]
    nodes, segs, arcs, hosp = synthetic.make_city(s["grid"], s["spacing_m"], s["n_hospitals"], s["seed"])
    tpi, sink = terrain_features(nodes.x.values, nodes.y.values, nodes.elev.values, 300.0)
    nodes["tpi"], nodes["sink"], nodes["pop"] = tpi, sink, 1.0
    times, rain, gx, gy, idw = synthetic.make_rain(s["hours"], nodes, seed=s["seed"])
    river = np.zeros(len(times), dtype=np.float32)
    T = len(times)
    tr_end = int(T * cfg["task"]["split"]["train_frac"])
    va_end = int(T * (cfg["task"]["split"]["train_frac"] + cfg["task"]["split"]["val_frac"]))
    return _finish(cfg, nodes, segs, arcs, hosp, times, rain, idw, river, tr_end, va_end,
                   query_mask=np.ones(T, dtype=bool))


def build_real(cfg):
    from .data import dem, hospitals, rainfall, river as riv, roads
    from .data.geo import idw_weights, to_local_xy

    bbox = cfg["area"]["bbox"]
    print("[1/5] roads from OpenStreetMap ...")
    nodes, segs, arcs = roads.download_roads(bbox, cfg["area"].get("network_type", "drive"),
                                              cfg["area"].get("speeds_kph"))
    print(f"      {len(nodes)} intersections, {len(segs)} segments")
    print("[2/5] hospitals ...")
    frames = []
    if cfg["hospitals"].get("use_osm", True):
        frames.append(hospitals.osm_hospitals(bbox))
    if cfg["hospitals"].get("dghs_csv"):
        frames.append(hospitals.dghs_hospitals(cfg["hospitals"]["dghs_csv"]))
    hosp = hospitals.merge_and_snap(nodes, pd.concat(frames, ignore_index=True))
    print(f"      {len(hosp)} hospitals after de-duplication")
    print("[3/5] elevation ...")
    paths = [cfg["dem"]["path"]] if cfg["dem"].get("path") else dem.download_glo30(bbox, Path(cfg["out_dir"]) / "dem")
    nodes["elev"] = dem.sample_elevation(paths, nodes.lon.values, nodes.lat.values)
    nodes["tpi"], nodes["sink"] = dem.terrain_features(nodes.x.values, nodes.y.values, nodes.elev.values,
                                                       cfg["dem"].get("tpi_radius_m", 300))
    nodes["pop"] = _population(cfg, nodes)
    print("[4/5] rainfall and river stage ...")
    rc = cfg["rainfall"]
    if rc["source"] == "csv":
        times, rain, glon, glat = rainfall.from_csv(rc["csv"])
    else:
        times, rain, glon, glat = rainfall.open_meteo_grid(bbox, rc["start"], rc["end"], rc.get("grid", 2),
                                                               cache_dir=Path(cfg["out_dir"]).parent.parent / "cache" / "open_meteo")
    rain = rain * rc.get("bias_scale", 1.0)
    if glon is None:
        idw = np.ones((len(nodes), 1), dtype=np.float32)
    else:
        lon0, lat0 = nodes.attrs["origin"]
        gx, gy = to_local_xy(glon, glat, lon0, lat0)
        idw = idw_weights(nodes.x.values, nodes.y.values, gx, gy)
    river = riv.block_factor(times, cfg.get("river"))
    sp = cfg["task"]["split"]
    tr_end = int(np.searchsorted(times, pd.Timestamp(sp["train_end"]) + pd.Timedelta(days=1)))
    va_end = int(np.searchsorted(times, pd.Timestamp(sp["val_end"]) + pd.Timedelta(days=1)))
    qmask = np.isin(times.month, rc.get("months", list(range(1, 13))))
    print("[5/5] simulating flood events ...")
    return _finish(cfg, nodes, segs, arcs, hosp, times, rain, idw, river, tr_end, va_end, qmask)


def resimulate(cfg):
    """Re-run calibration + simulation on an existing bundle, without downloading anything again."""
    p = Path(cfg["out_dir"])
    old = json.loads((p / "meta.json").read_text())
    nodes = pd.read_csv(p / "nodes.csv")
    segs = pd.read_csv(p / "segments.csv")
    arcs = pd.read_csv(p / "arcs.csv")
    hosp = pd.read_csv(p / "hospitals.csv")
    times = pd.DatetimeIndex(pd.read_csv(p / "times.csv", parse_dates=["time"]).time)
    a = np.load(p / "arrays.npz")
    print("re-simulating flood events on the existing dataset (no downloads) ...")
    raw = a["rain_raw"] if "rain_raw" in a else a["rain"]   # never re-scale already-scaled rainfall
    return _finish(cfg, nodes, segs, arcs, hosp, times, raw, a["idw"], a["river"], old["train_end"],
                   old["val_end"], a["query_mask"])


def _population(cfg, nodes):
    path = cfg.get("access", {}).get("population_raster")
    if not path:
        return np.ones(len(nodes))
    import rasterio
    from scipy.spatial import cKDTree

    from .data.geo import to_local_xy

    with rasterio.open(path) as src:
        w, s, e, n = cfg["area"]["bbox"]
        win = rasterio.windows.from_bounds(w, s, e, n, src.transform)
        arr = src.read(1, window=win)
        tr = src.window_transform(win)
    rows, cols = np.nonzero(arr > 0)
    lon, lat = rasterio.transform.xy(tr, rows, cols)
    px, py = to_local_xy(np.array(lon), np.array(lat), *nodes.attrs["origin"])
    _, nid = cKDTree(nodes[["x", "y"]].values).query(np.c_[px, py])
    return np.bincount(nid, weights=arr[rows, cols], minlength=len(nodes))


def _scenario_hours(rain, idw, start, end, horizon, k=10, gap=48):
    city = (rain @ idw.mean(0))
    cs = np.r_[0, np.cumsum(city)]
    w = 12
    tot = np.array([cs[min(t + horizon, len(city))] - cs[max(t - w, 0)] for t in range(len(city))])
    order = np.argsort(-tot[start:end]) + start
    picked = []
    for t in order:
        if all(abs(t - p) > gap for p in picked):
            picked.append(int(t))
        if len(picked) == k:
            break
    return sorted(picked)


def _finish(cfg, nodes, segs, arcs, hosp, times, rain, idw, river, tr_end, va_end, query_mask):
    h = cfg["task"]["horizon_h"]
    sim = cfg["simulation"]
    calib = None
    rain_raw = rain
    mode = sim.get("calibrate", False)
    target = sim.get("target_peak_closed_share", 0.03)
    if mode in (True, "rain"):   # default: realistic drainage, bias-correct rainfall peaks
        k, share = calibrate_rain_scale(nodes, segs, rain, idw, river, sim, tr_end, target)
        print(f"      calibrated rainfall multiplier k = {k:.2f} (median peak closed share {share:.3f}, target {target})")
        rain = (rain * k).astype(np.float32)
        calib = {"mode": "rain", "rain_scale": k, "drain_mm_per_h": sim["drain_mm_per_h"],
                 "median_peak_closed_share": share, "target": target}
    elif mode == "drain":
        c0, share = calibrate_drainage(nodes, segs, rain, idw, river, sim, tr_end, target)
        print(f"      calibrated drainage c0 = {c0:.2f} mm/h (median peak closed share {share:.3f}, target {target})")
        sim = {**sim, "drain_mm_per_h": c0}
        cfg = {**cfg, "simulation": sim}
        calib = {"mode": "drain", "rain_scale": 1.0, "drain_mm_per_h": c0, "median_peak_closed_share": share,
                 "target": target}
    scen_t = _scenario_hours(rain, idw, va_end, len(times) - h, h)
    events, snaps = simulate(nodes, segs, rain, idw, river, sim, [t + h for t in scen_t])
    od = out_dir(cfg)
    nodes.to_csv(od / "nodes.csv", index=False)
    segs.to_csv(od / "segments.csv", index=False)
    arcs.to_csv(od / "arcs.csv", index=False)
    hosp.to_csv(od / "hospitals.csv", index=False)
    events.to_csv(od / "events.csv.gz", index=False)
    pd.DataFrame({"time": times}).to_csv(od / "times.csv", index=False)
    if calib is not None:
        dur = flood_durations(events[events.t < tr_end])
        calib.update(median_flood_hours=float(np.median(dur)) if len(dur) else None,
                     p90_flood_hours=float(np.percentile(dur, 90)) if len(dur) else None)
        print(f"      flood duration (training): median {calib['median_flood_hours']} h, p90 {calib['p90_flood_hours']} h")
    np.savez_compressed(od / "arrays.npz", rain=rain, rain_raw=rain_raw, idw=idw, river=river, query_mask=query_mask,
                        scen_t=np.array(scen_t), scen_depth=np.stack([snaps[t + h] for t in scen_t]))
    meta = {"name": cfg["name"], "T": len(times), "train_end": tr_end, "val_end": va_end, "horizon_h": h,
            "n_nodes": len(nodes), "n_segments": len(segs), "n_hospitals": len(hosp), "n_events": len(events),
            "n_flood_events": int((events.kind == 1).sum()),
            "n_segments_ever_flooded": int(events[events.kind == 1].eid.nunique()), "calibration": calib, "config": cfg}
    (od / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2))
    return od


# ----------------------------------------------------------------------------------------------------------
# loading

class Bundle:
    def __init__(self, path):
        p = Path(path)
        self.path = p
        self.meta = json.loads((p / "meta.json").read_text())
        self.nodes = pd.read_csv(p / "nodes.csv")
        self.segs = pd.read_csv(p / "segments.csv")
        self.arcs = pd.read_csv(p / "arcs.csv")
        self.hosp = pd.read_csv(p / "hospitals.csv")
        self.events = pd.read_csv(p / "events.csv.gz").sort_values(["t", "eid"]).reset_index(drop=True)
        a = np.load(p / "arrays.npz")
        self.rain, self.idw, self.river = a["rain"], a["idw"], a["river"]
        self.query_mask = a["query_mask"]
        self.scen_t, self.scen_depth = a["scen_t"], a["scen_depth"]
        self.T, self.h = self.meta["T"], self.meta["horizon_h"]
        self.n_nodes, self.n_edges = len(self.nodes), len(self.segs)
        self._rain_cs = np.vstack([np.zeros((1, self.rain.shape[1]), np.float32), np.cumsum(self.rain, 0)])
        self.seg_u, self.seg_v = self.segs.u.values, self.segs.v.values
        # edge-level IDW = mean of endpoints
        self.edge_idw = 0.5 * (self.idw[self.seg_u] + self.idw[self.seg_v])
        task = self.meta["config"]["task"]
        self.forecast = task.get("rain_forecast", "noisy")  # none | noisy | perfect
        sigma = task.get("forecast_noise", 0.5)
        rng = np.random.default_rng(123)
        # one multiplicative error per hour and rain grid point, fixed for the whole dataset
        self._fc_noise = rng.lognormal(-0.5 * sigma ** 2, sigma, self.rain.shape).astype(np.float32)
        city = self.rain @ self.idw.mean(0)
        wet = np.where(city >= 1.0, np.arange(self.T), -10_000)
        self._last_wet = np.maximum.accumulate(wet)
        self.node_feat = self._node_features()
        self.edge_feat = self._edge_features()

    # rainfall accumulated over (t-w, t] at the given edges, using only data up to t (no look-ahead)
    def edge_rain(self, eids, t, w):
        t = np.asarray(t, dtype=int)
        hi = self._rain_cs[np.clip(t + 1, 0, self.T)]
        lo = self._rain_cs[np.clip(t + 1 - w, 0, self.T)]
        return np.einsum("bg,bg->b", hi - lo, self.edge_idw[eids])

    def rain_forecast(self, eids, t):
        """Rain expected over (t, t+h]: a nowcast/forecast (e.g. BMD radar). 'perfect' uses the observed rain,
        'noisy' multiplies it by a fixed log-normal error, 'none' returns zeros (pure history)."""
        t = np.asarray(t, dtype=int)
        if self.forecast == "none":
            return np.zeros(len(t), np.float32)
        acc = np.zeros((len(t), self.rain.shape[1]), np.float32)
        for k in range(1, self.h + 1):
            tk = np.clip(t + k, 0, self.T - 1)
            r = self.rain[tk]
            if self.forecast == "noisy":
                r = r * self._fc_noise[tk]
            acc += r
        return np.einsum("bg,bg->b", acc, self.edge_idw[eids])

    def rain_features(self, eids, t):
        f = [self.edge_rain(eids, t, w) for w in (1, 3, 6, 24)]
        f = [np.log1p(x) for x in f]
        f.append(self.river[np.clip(np.asarray(t, dtype=int), 0, self.T - 1)])
        f.append(np.log1p(self.rain_forecast(eids, t)))
        # hours since the city last had >= 1 mm/h of rain (how long draining has been going on); causal
        tt = np.clip(np.asarray(t, dtype=int), 0, self.T - 1)
        f.append(np.log1p(np.minimum(tt - self._last_wet[tt], 240)) / 5.0)
        return np.stack(f, 1).astype(np.float32)

    def _node_features(self):
        n = self.nodes
        deg = np.bincount(np.r_[self.seg_u, self.seg_v], minlength=len(n))
        f = np.c_[(n.elev - n.elev.mean()) / (n.elev.std() + 1e-6), n.tpi / (n.tpi.std() + 1e-6), n.sink, np.log1p(deg)]
        return f.astype(np.float32)

    def _edge_features(self):
        s, nf = self.segs, self.node_feat
        hw = np.eye(7, dtype=np.float32)[s.hw_class.clip(0, 6).values]
        f = np.c_[np.log1p(s.length_m.values) / 6.0, 0.5 * (nf[self.seg_u] + nf[self.seg_v]),
                  np.minimum(nf[self.seg_u, 0], nf[self.seg_v, 0]), hw]
        return f.astype(np.float32)

    @property
    def splits(self):
        m = self.meta
        return {"train": (0, m["train_end"]), "val": (m["train_end"], m["val_end"]), "test": (m["val_end"], self.T)}
