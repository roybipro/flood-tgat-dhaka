"""Hourly rainfall -> ponding -> segment flood events.

This is a deliberately simple, transparent 'bucket + downhill routing' model on the road graph. It is NOT a
hydrodynamic model. It exists because no public, timestamped record of road closures exists for Dhaka; the
model turns citable inputs (rainfall, DEM, river stage) into plausible timestamped flood/reopen events, and is
checked against published waterlogging hotspots (scripts/calibrate.py). Swap in real event logs when available.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp


def pregnolato_speed_factor(depth_mm):
    """Relative vehicle speed under flood depth (Pregnolato et al. 2017, Transp. Res. D 55:67-81).
    v(w) = 0.0009 w^2 - 0.5529 w + 86.9448 km/h for w in mm, ~0 at w >= 300 mm."""
    w = np.clip(np.asarray(depth_mm, dtype=float), 0, None)
    v = 0.0009 * w ** 2 - 0.5529 * w + 86.9448
    f = np.where(w >= 300, 0.0, v / 86.9448)
    return np.clip(f, 0.0, 1.0)


def downhill_matrix(nodes, segments):
    """Row-stochastic matrix P[i, j] = share of water leaving i that goes to lower neighbour j."""
    u, v = segments.u.values, segments.v.values
    elev = nodes.elev.values
    L = np.maximum(segments.length_m.values, 1.0)
    src = np.r_[u, v]
    dst = np.r_[v, u]
    slope = (elev[src] - elev[dst]) / np.r_[L, L]
    m = slope > 0
    n = len(nodes)
    P = sp.csr_matrix((slope[m], (src[m], dst[m])), shape=(n, n))
    out = np.asarray(P.sum(1)).ravel()
    has_down = out > 0
    P = sp.diags(np.where(has_down, 1.0 / np.maximum(out, 1e-12), 0.0)) @ P
    return P.tocsr(), has_down


def simulate(nodes, segments, rain_grid, idw, river_block, sim, scenario_hours=None):
    """Run the bucket model. Returns events DataFrame and depth snapshots for scenario hours.

    events columns: eid, t (hour index), kind (1=flooded, 0=reopened), depth_mm
    """
    rng = np.random.default_rng(sim.get("seed", 0))
    T = rain_grid.shape[0]
    P, has_down = downhill_matrix(nodes, segments)
    PT = P.T.tocsr()
    sink = nodes["sink"].values if "sink" in nodes else np.full(len(nodes), 0.5)
    drain = sim["drain_mm_per_h"] * (1.0 - sim["sink_drain_penalty"] * sink)
    u, v = segments.u.values, segments.v.values
    on, off = sim["flood_on_mm"], sim["flood_off_mm"]
    lat = sim["lateral_frac"] * has_down
    cap = sim.get("max_ponding_mm", np.inf) or np.inf
    W = np.zeros(len(nodes))
    state = np.zeros(len(segments), dtype=bool)
    ev_e, ev_t, ev_k, ev_d = [], [], [], []
    scen = {} if scenario_hours is None else {int(h): None for h in scenario_hours}
    for t in range(T):
        r = idw @ rain_grid[t]
        W += sim["runoff_coeff"] * r
        out = lat * W
        W = W - out + PT @ out
        W = np.maximum(W - drain * (1.0 - river_block[t]) - sim["evap_mm_per_h"], 0.0)
        W = np.minimum(W, cap)  # water deeper than the cap spills off the road onto surrounding land
        d = 0.5 * (W[u] + W[v])
        new = np.where(state, d >= off, d >= on)
        ch = np.flatnonzero(new != state)
        if ch.size:
            ev_e.append(ch)
            ev_t.append(np.full(ch.size, t))
            ev_k.append(new[ch].astype(np.int8))
            ev_d.append(d[ch])
        state = new
        if t in scen:
            scen[t] = d.astype(np.float32)
    if ev_e:
        events = pd.DataFrame({"eid": np.concatenate(ev_e), "t": np.concatenate(ev_t),
                               "kind": np.concatenate(ev_k), "depth_mm": np.concatenate(ev_d)})
    else:
        events = pd.DataFrame(columns=["eid", "t", "kind", "depth_mm"])
    # Ground truth keeps every event; the *observed* stream may drop some to mimic incomplete reports.
    events["observed"] = rng.random(len(events)) >= sim.get("report_miss_prob", 0.0)
    return events, scen


def state_matrix_at(events, n_edges, hours):
    """Binary flooded state [len(hours), n_edges] from the (ground-truth) event log."""
    hours = np.asarray(hours)
    out = np.zeros((len(hours), n_edges), dtype=bool)
    ev = events.sort_values("t")
    for e, g in ev.groupby("eid"):
        t, k = g.t.values, g.kind.values
        idx = np.searchsorted(t, hours, side="right") - 1
        out[:, e] = np.where(idx >= 0, k[np.maximum(idx, 0)] == 1, False)
    return out


def storm_windows(rain, idw, end, n=20, before=24, after=48, gap=72):
    """The n wettest hours (city mean rain) before `end`, at least `gap` h apart, as (start, stop) windows."""
    city = rain[:end] @ idw.mean(0)
    order = np.argsort(-city)
    picked = []
    for t in order:
        if city[t] <= 0:
            break
        if all(abs(t - p) > gap for p in picked):
            picked.append(int(t))
        if len(picked) == n:
            break
    return [(max(0, t - before), min(end, t + after)) for t in sorted(picked)]


def peak_closed_share(nodes, segments, rain, idw, river, sim, windows):
    """For each storm window, simulated from dry, the largest share of segments closed at once."""
    P, has_down = downhill_matrix(nodes, segments)
    PT = P.T.tocsr()
    sink = nodes["sink"].values if "sink" in nodes else np.full(len(nodes), 0.5)
    drain = sim["drain_mm_per_h"] * (1.0 - sim["sink_drain_penalty"] * sink)
    u, v = segments.u.values, segments.v.values
    lat = sim["lateral_frac"] * has_down
    out = []
    for a, b in windows:
        W = np.zeros(len(nodes))
        peak = 0.0
        for t in range(a, b):
            W += sim["runoff_coeff"] * sim.get("rain_scale", 1.0) * (idw @ rain[t])
            o = lat * W
            W = W - o + PT @ o
            W = np.maximum(W - drain * (1.0 - river[t]) - sim["evap_mm_per_h"], 0.0)
            W = np.minimum(W, sim.get("max_ponding_mm", np.inf))
            peak = max(peak, float(np.mean(0.5 * (W[u] + W[v]) >= sim["flood_on_mm"])))
        out.append(peak)
    return np.array(out)


def calibrate_drainage(nodes, segments, rain, idw, river, sim, train_end, target=0.03, n_storms=20, iters=14):
    """Pick the base drainage capacity c0 so that, over the n wettest storms of the TRAINING period, the median
    peak share of closed segments equals `target`. Uses training data only (no test leakage). Returns c0 and the
    achieved median share."""
    windows = storm_windows(rain, idw, train_end, n_storms)
    lo, hi = np.log(0.05), np.log(200.0)  # closed share decreases as drainage increases
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        share = float(np.median(peak_closed_share(nodes, segments, rain, idw, river,
                                                  {**sim, "drain_mm_per_h": float(np.exp(mid))}, windows)))
        best = (float(np.exp(mid)), share)
        if share > target:
            lo = mid
        else:
            hi = mid
    return best


def calibrate_rain_scale(nodes, segments, rain, idw, river, sim, train_end, target=0.03, n_storms=20, iters=14):
    """Keep a physically plausible drainage capacity and instead correct ERA5's known under-estimation of
    short convective peaks: find the rainfall multiplier k so that, over the n wettest TRAINING storms, the
    median peak share of closed segments equals `target`. Returns k and the achieved median share."""
    windows = storm_windows(rain, idw, train_end, n_storms)
    lo, hi = np.log(0.5), np.log(50.0)  # closed share increases with k
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        share = float(np.median(peak_closed_share(nodes, segments, rain, idw, river,
                                                  {**sim, "rain_scale": float(np.exp(mid))}, windows)))
        best = (float(np.exp(mid)), share)
        if share < target:
            lo = mid
        else:
            hi = mid
    return best


def flood_durations(events):
    """Hours each closure lasted (flood event to the next reopen of the same segment)."""
    d = []
    for _, g in events.sort_values("t").groupby("eid"):
        t, k = g.t.values, g.kind.values
        for i in range(len(t) - 1):
            if k[i] == 1 and k[i + 1] == 0:
                d.append(t[i + 1] - t[i])
    return np.array(d)
