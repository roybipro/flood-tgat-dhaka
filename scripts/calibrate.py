"""Check (and roughly tune) the flood simulator against published waterlogging hotspots.

    python scripts/calibrate.py --data data/processed/dhaka --hotspots data/hotspots.csv [--grid]

Reports: hotspot hit rate (hotspots with a nearby segment flooded >= min_events times in the training period),
and lift (flood frequency near hotspots / elsewhere). --grid re-runs the simulator over drainage capacity and
lateral flow and prints the settings that best separate hotspots, under a cap on the citywide flooded share.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.data.geo import to_local_xy  # noqa: E402
from floodnet.dataset import Bundle  # noqa: E402
from floodnet.simulate import simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--hotspots", required=True)
ap.add_argument("--radius_m", type=float, default=150)
ap.add_argument("--min_events", type=int, default=1)
ap.add_argument("--max_share", type=float, default=0.15, help="cap on share of segments flooded at once")
ap.add_argument("--grid", action="store_true")
args = ap.parse_args()

b = Bundle(args.data)
hs = pd.read_csv(args.hotspots, comment="#").dropna(subset=["lat", "lon"])
if hs.empty:
    sys.exit("No hotspots with coordinates in " + args.hotspots)
n = b.nodes
lon0, lat0 = n.lon.mean(), n.lat.mean()
# nodes.csv stores x,y relative to the OSM origin; recompute consistently from lon/lat
nx, ny = to_local_xy(n.lon.values, n.lat.values, lon0, lat0)
hx, hy = to_local_xy(hs.lon.values, hs.lat.values, lon0, lat0)
mx = 0.5 * (nx[b.seg_u] + nx[b.seg_v])
my = 0.5 * (ny[b.seg_u] + ny[b.seg_v])
near = cKDTree(np.c_[mx, my]).query_ball_point(np.c_[hx, hy], args.radius_m)
near_set = np.zeros(b.n_edges, bool)
for lst in near:
    near_set[lst] = True
tr_end = b.splits["train"][1]


def score(events):
    fl = events[(events.kind == 1) & (events.t < tr_end)]
    cnt = np.bincount(fl.eid, minlength=b.n_edges)
    hit = np.mean([cnt[l].max() >= args.min_events if l else False for l in near])
    lift = (cnt[near_set].mean() + 1e-9) / (cnt[~near_set].mean() + 1e-9)
    st = fl.groupby("t").size()
    # rough peak share: floods starting in the same hour (lower bound of concurrent closures)
    peak = st.max() / b.n_edges if len(st) else 0.0
    return hit, lift, peak


hit, lift, peak = score(b.events)
print(f"current simulator: hotspot hit rate={hit:.2f}  lift={lift:.2f}  peak onset share={peak:.3f}  "
      f"({len(hs)} hotspots, {near_set.sum()} segments within {args.radius_m:.0f} m)")

if args.grid:
    sim0 = b.meta["config"]["simulation"]
    rows = []
    rain, idw, river = b.rain[:tr_end], b.idw, b.river[:tr_end]
    for drain, lat in itertools.product([4, 6, 8, 10, 14, 18], [0.2, 0.35, 0.5]):
        sim = {**sim0, "drain_mm_per_h": drain, "lateral_frac": lat}
        ev, _ = simulate(b.nodes, b.segs, rain, idw, river, sim)
        h_, l_, p_ = score(ev)
        rows.append({"drain_mm_per_h": drain, "lateral_frac": lat, "hit_rate": h_, "lift": l_, "peak_share": p_})
        print(rows[-1])
    df = pd.DataFrame(rows)
    ok = df[df.peak_share <= args.max_share].sort_values(["lift", "hit_rate"], ascending=False)
    print("\nbest settings (put them in the config's simulation block and rebuild):")
    print(ok.head(5).to_string(index=False))
