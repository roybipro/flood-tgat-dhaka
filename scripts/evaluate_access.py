"""Hospital accessibility on predicted vs true flooded networks for the test-period storm scenarios.

    python scripts/evaluate_access.py --data data/processed/synthetic --runs runs --models persistence edgebank_rain mlp sage tgat
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.accessibility import hospital_path_betweenness, nearest_hospital, scenario_table  # noqa: E402
from floodnet.dataset import Bundle  # noqa: E402
from floodnet.metrics import best_threshold  # noqa: E402
from floodnet.models.heuristics import HEURISTICS  # noqa: E402
from floodnet.train import Context, make_model, predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", default="runs")
ap.add_argument("--models", nargs="+", default=["persistence", "edgebank_rain", "mlp", "sage", "tgat", "tgat_sage"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threshold_min", type=float, default=None, help="default: access.threshold_min in the config")
args = ap.parse_args()

b = Bundle(args.data)
ctx = Context(b)
if args.threshold_min is None:
    args.threshold_min = b.meta["config"].get("access", {}).get("threshold_min", 15)
dev = "cuda" if torch.cuda.is_available() else "cpu"
scores, thresholds = {}, {}
for m in args.models:
    E = b.n_edges
    q = {"eid": np.tile(np.arange(E), len(b.scen_t)), "t": np.repeat(b.scen_t, E).astype(float),
         "y": np.zeros(E * len(b.scen_t), np.float32)}
    res_path = Path(args.runs) / b.meta["name"] / f"{m}_seed{args.seed}.json"
    if not res_path.exists():
        print(f"skipping {m}: no trained run at {res_path}")
        continue
    res = json.loads(res_path.read_text())
    if m in HEURISTICS:
        s = HEURISTICS[m](ctx.hist, q, b)
    else:
        model = make_model(m, ctx, res["hparams"]).to(dev)
        model.load_state_dict(torch.load(res_path.with_suffix(".pt"), map_location=dev))
        s = predict(model, ctx, q, device=dev)
    scores[m] = s.reshape(len(b.scen_t), E)
    thresholds[m] = res["val"]["thr"]  # F1-optimal threshold chosen on validation

tab = []
args.models = [m for m in args.models if m in scores]
for m in args.models:
    t = scenario_table(b, {m: scores[m]}, prob_threshold=thresholds[m], threshold_min=args.threshold_min)
    tab.append(t if not tab else t[~t.network.isin(["normal", "truth"])])
import pandas as pd  # noqa: E402

tab = pd.concat(tab, ignore_index=True)
od = Path(args.runs) / b.meta["name"]
tab.to_csv(od / "accessibility_scenarios.csv", index=False)
cols = ["pop_within_threshold", "pop_cut_off", "access_accuracy_vs_truth", "false_safe", "false_alarm",
        "same_nearest_hospital", "mae_min"]
summary = tab.groupby("network")[cols].mean().round(4)
print(summary.to_string())
summary.to_csv(od / "accessibility_summary.csv")

# critical segments: normal-network hospital-route load x historical (training-period) flood frequency
dist, _, pred = nearest_hospital(b, np.ones(b.n_edges))
load = hospital_path_betweenness(b, dist, pred, b.nodes["pop"].values)
tr_end = b.splits["train"][1]
fl = b.events[(b.events.kind == 1) & (b.events.t < tr_end)]
freq = np.bincount(fl.eid, minlength=b.n_edges)
crit = b.segs.assign(route_load=load, past_floods=freq, risk=load / max(load.max(), 1) * np.log1p(freq))
crit.sort_values("risk", ascending=False).head(50).to_csv(od / "critical_segments.csv", index=False)
print(f"wrote {od}/accessibility_scenarios.csv, accessibility_summary.csv, critical_segments.csv")
