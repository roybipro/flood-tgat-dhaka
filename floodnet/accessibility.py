"""Graph-theory side: travel time to the nearest hospital on normal, true-flooded and predicted networks."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .simulate import pregnolato_speed_factor


def nearest_hospital(bundle, factor):
    """factor[eid] in [0, 1] scales speed on each segment (0 = closed).
    Returns (time_s[node], hospital_node[node], next_hop[node]); inf / -1 when cut off."""
    a = bundle.arcs
    f = factor[a.eid.values]
    keep = f > 1e-6
    w = a.travel_time_s.values[keep] / f[keep]
    n = bundle.n_nodes
    # transpose (v -> u) so one multi-source run from the hospitals gives node -> hospital times
    Gt = sp.csr_matrix((w, (a.v.values[keep], a.u.values[keep])), shape=(n, n))
    src = np.unique(bundle.hosp.nid.values)
    dist, pred, sources = dijkstra(Gt, indices=src, min_only=True, return_predecessors=True)
    return dist, sources, pred


def hospital_path_betweenness(bundle, dist, pred, weight=None):
    """How many people's fastest route to their nearest hospital uses each segment (normal network)."""
    n = bundle.n_nodes
    w = np.ones(n) if weight is None else np.asarray(weight, float).copy()
    flow = np.where(np.isfinite(dist), w, 0.0)
    seg_of = {}
    for e, (u, v) in enumerate(zip(bundle.seg_u, bundle.seg_v)):
        seg_of[(u, v)] = e
        seg_of[(v, u)] = e
    load = np.zeros(bundle.n_edges)
    for i in np.argsort(-np.where(np.isfinite(dist), dist, -1)):
        j = pred[i]
        if j < 0 or not np.isfinite(dist[i]):
            continue
        load[seg_of[(i, j)]] += flow[i]
        flow[j] += flow[i]
    return load


def summarize(dist, hosp, ref_dist, ref_hosp, pop, threshold_s):
    pop = pop / pop.sum()
    ok = dist <= threshold_s
    ok_ref = ref_dist <= threshold_s
    both = np.isfinite(dist) & np.isfinite(ref_dist)
    return {
        "pop_within_threshold": float(pop[ok].sum()),
        "pop_cut_off": float(pop[~np.isfinite(dist)].sum()),
        "access_accuracy_vs_truth": float(pop[ok == ok_ref].sum()),
        # the dangerous error: the map says 'a hospital is <= 15 min away' but in truth it is not
        "false_safe": float(pop[ok & ~ok_ref].sum()),
        "false_alarm": float(pop[~ok & ok_ref].sum()),
        "same_nearest_hospital": float(pop[hosp == ref_hosp].sum()),
        "mae_min": float(np.average(np.abs(dist[both] - ref_dist[both]), weights=pop[both]) / 60) if both.any() else np.nan,
    }


def scenario_table(bundle, scores_by_model, prob_threshold=0.5, threshold_min=15):
    """scores_by_model: {name: array[n_scen, n_edges] flood probability/score at the scenario query times}."""
    pop = bundle.nodes["pop"].values.astype(float)
    pop = np.where(pop > 0, pop, 1e-9)
    thr = threshold_min * 60
    normal_d, normal_h, _ = nearest_hospital(bundle, np.ones(bundle.n_edges))
    rows = []
    for s, t in enumerate(bundle.scen_t):
        true_f = pregnolato_speed_factor(bundle.scen_depth[s])
        td, th, _ = nearest_hospital(bundle, true_f)
        base = {"scenario": s, "t": int(t), "closed_true": int((true_f == 0).sum())}
        rows.append({**base, "network": "normal", **summarize(normal_d, normal_h, td, th, pop, thr)})
        rows.append({**base, "network": "truth", **summarize(td, th, td, th, pop, thr)})
        for name, sc in scores_by_model.items():
            f = np.where(sc[s] >= prob_threshold, 0.0, 1.0)
            d, h, _ = nearest_hospital(bundle, f)
            rows.append({**base, "network": name, "closed_pred": int((f == 0).sum()), **summarize(d, h, td, th, pop, thr)})
    return pd.DataFrame(rows)
