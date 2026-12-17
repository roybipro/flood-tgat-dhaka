"""Temporal indices over the observed event stream and the query (prediction) sets."""
import numpy as np

from .simulate import state_matrix_at


class EdgeHistory:
    """Per-segment observed history: current state, time since last event, past flood count. All causal (<= t)."""

    def __init__(self, events, n_edges, T):
        ev = events.sort_values(["eid", "t"])
        self.K = float(T + 10)
        self.key = ev.eid.values * self.K + ev.t.values
        self.kind = ev.kind.values.astype(np.int8)
        self.t = ev.t.values.astype(float)
        self.ptr = np.searchsorted(ev.eid.values, np.arange(n_edges + 1))
        fl = ev[ev.kind == 1]
        self.fkey = fl.eid.values * self.K + fl.t.values
        self.fptr = np.searchsorted(fl.eid.values, np.arange(n_edges + 1))

    def query(self, eids, t):
        eids = np.asarray(eids)
        t = np.asarray(t, dtype=float)
        pos = np.searchsorted(self.key, eids * self.K + t, side="right") - 1
        has = pos >= self.ptr[eids]
        p = np.maximum(pos, 0)
        state = np.where(has, self.kind[p], 0).astype(np.float32)
        since = np.where(has, t - self.t[p], 1e4).astype(np.float32)
        fpos = np.searchsorted(self.fkey, eids * self.K + t, side="right")
        nflood = (fpos - self.fptr[eids]).astype(np.float32)
        return state, since, nflood


class NeighborFinder:
    """Most-recent temporal neighbours of a node (TGAT-style), from undirected segment events."""

    def __init__(self, events, seg_u, seg_v, n_nodes, T):
        u, v = seg_u[events.eid.values], seg_v[events.eid.values]
        node = np.r_[u, v]
        other = np.r_[v, u]
        t = np.r_[events.t.values, events.t.values].astype(float)
        eidx = np.r_[np.arange(len(events)), np.arange(len(events))]
        order = np.lexsort((t, node))
        self.node, self.other, self.t, self.eidx = node[order], other[order], t[order], eidx[order]
        self.K = float(T + 10)
        self.key = self.node * self.K + self.t
        self.ptr = np.searchsorted(self.node, np.arange(n_nodes + 1))

    def get(self, nodes, times, k):
        nodes = np.asarray(nodes)
        times = np.asarray(times, dtype=float)
        end = np.searchsorted(self.key, nodes * self.K + times, side="right")
        idx = end[:, None] - k + np.arange(k)[None, :]
        mask = idx >= self.ptr[nodes][:, None]
        idx = np.where(mask, idx, 0)
        if len(self.node) == 0:
            z = np.zeros((len(nodes), k), dtype=int)
            return z, z.astype(float), z, np.zeros_like(mask)
        return self.other[idx], self.t[idx], self.eidx[idx], mask


def event_features(bundle, events):
    """Features carried by each observed event: kind + rainfall context at the event time."""
    rf = bundle.rain_features(events.eid.values, events.t.values)
    return np.c_[events.kind.values.astype(np.float32) * 2 - 1, rf].astype(np.float32)


def candidate_hours(bundle, split, wet_window=24, max_hours=None, seed=0):
    a, b = bundle.splits[split]
    h = bundle.h
    hours = np.arange(max(a, wet_window), b - h)
    hours = hours[bundle.query_mask[hours]]
    city = bundle.rain @ bundle.idw.mean(0)
    cs = np.r_[0, np.cumsum(city)]
    # storm periods: rain in (t - wet_window, t + h]. Models never see the future rain; it only picks hours.
    wet = (cs[hours + h + 1] - cs[hours - wet_window + 1]) > 0.5
    hours = hours[wet]
    if max_hours and len(hours) > max_hours:
        rng = np.random.default_rng(seed)
        hours = np.sort(rng.choice(hours, max_hours, replace=False))
    return hours


def build_queries(bundle, split, neg_per_pos=4, full=False, max_hours=None, wet_window=24, seed=0):
    """Return dict of arrays: eid, t, y (flooded at t+h). full=True keeps every segment at every hour."""
    rng = np.random.default_rng(seed)
    hours = candidate_hours(bundle, split, wet_window, max_hours, seed)
    truth = state_matrix_at(bundle.events, bundle.n_edges, hours + bundle.h)
    E = bundle.n_edges
    eids, ts, ys = [], [], []
    for i, t in enumerate(hours):
        y = truth[i]
        if full:
            sel = np.arange(E)
        else:
            pos = np.flatnonzero(y)
            neg = np.flatnonzero(~y)
            n_neg = min(len(neg), max(neg_per_pos * len(pos), 8))
            sel = np.r_[pos, rng.choice(neg, n_neg, replace=False)]
        eids.append(sel)
        ts.append(np.full(len(sel), t))
        ys.append(y[sel])
    q = {"eid": np.concatenate(eids), "t": np.concatenate(ts).astype(float), "y": np.concatenate(ys).astype(np.float32)}
    return q
