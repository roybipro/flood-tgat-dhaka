"""Train / evaluate one model on a processed bundle. Usable from the CLI and the notebook."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .dataset import Bundle
from .events import EdgeHistory, NeighborFinder, build_queries, event_features
from .metrics import best_threshold, evaluate
from .models.heuristics import HEURISTICS
from .models.tgat import SAGE, TGAT, Concat, NoGraph, SegmentClassifier

LEARNED = ("mlp", "sage", "tgat", "tgat_sage")


def default_hparams():
    return dict(epochs=15, batch=512, lr=1e-3, wd=1e-5, d=64, layers=2, k=10, heads=2, dropout=0.1,
                patience=4, neg_per_pos=4, transition_weight=5.0, max_eval_hours=300, max_val_queries=300000, max_train_queries=600000, max_train_hours=None, seed=0)


class Context:
    """Everything derived from the bundle that the models need."""

    def __init__(self, bundle):
        b = bundle
        self.b = b
        obs = b.events[b.events.observed].reset_index(drop=True)
        self.obs = obs
        self.hist = EdgeHistory(obs, b.n_edges, b.T)
        self.finder = NeighborFinder(obs, b.seg_u, b.seg_v, b.n_nodes, b.T)
        self.event_feat = event_features(b, obs) if len(obs) else np.zeros((1, 1 + b.rain_features(np.array([0]), np.array([0])).shape[1]), np.float32)

    def edge_inputs(self, q):
        b = self.b
        state, since, nflood = self.hist.query(q["eid"], q["t"])
        x = np.c_[b.edge_feat[q["eid"]], b.rain_features(q["eid"], q["t"]), state,
                  np.log1p(np.minimum(since, 1e4)) / 5.0, np.log1p(nflood)]
        return x.astype(np.float32), state


def make_model(name, ctx, hp):
    b = ctx.b
    if name == "tgat":
        enc = TGAT(b.node_feat, ctx.event_feat, ctx.finder, d=hp["d"], layers=hp["layers"], k=hp["k"],
                   heads=hp["heads"], dropout=hp["dropout"])
    elif name == "tgat_sage":
        enc = Concat(TGAT(b.node_feat, ctx.event_feat, ctx.finder, d=hp["d"], layers=hp["layers"], k=hp["k"],
                          heads=hp["heads"], dropout=hp["dropout"]),
                     SAGE(b.node_feat, b.seg_u, b.seg_v, d=hp["d"], layers=hp["layers"], dropout=hp["dropout"]))
    elif name == "sage":
        enc = SAGE(b.node_feat, b.seg_u, b.seg_v, d=hp["d"], layers=hp["layers"], dropout=hp["dropout"])
    elif name == "mlp":
        enc = NoGraph()
    else:
        raise ValueError(name)
    d_rain = b.rain_features(np.array([0]), np.array([0])).shape[1]
    return SegmentClassifier(enc, b.edge_feat.shape[1], d_rain, hidden=hp["d"], dropout=hp["dropout"])


@torch.no_grad()
def predict(model, ctx, q, batch=2048, device="cpu"):
    model.eval()
    b = ctx.b
    out = []
    for i in range(0, len(q["eid"]), batch):
        sl = slice(i, i + batch)
        qq = {k: v[sl] for k, v in q.items()}
        x, _ = ctx.edge_inputs(qq)
        e = qq["eid"]
        logit = model(b.seg_u[e], b.seg_v[e], qq["t"], torch.from_numpy(x).to(device))
        out.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def run(bundle_dir, model_name, hp=None, out_dir="runs", device=None, verbose=True):
    hp = {**default_hparams(), **(hp or {})}
    torch.manual_seed(hp["seed"])
    np.random.seed(hp["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    b = Bundle(bundle_dir)
    ctx = Context(b)
    wet = b.meta["config"]["task"].get("wet_window_h", 24)
    q_val = build_queries(b, "val", full=True, max_hours=hp["max_eval_hours"], wet_window=wet, seed=1)
    q_test = build_queries(b, "test", full=True, max_hours=hp["max_eval_hours"], wet_window=wet, seed=2)
    _, s_val = ctx.edge_inputs(q_val)
    _, s_test = ctx.edge_inputs(q_test)
    t0 = time.time()

    if model_name in HEURISTICS:
        f = HEURISTICS[model_name]
        sv, st = f(ctx.hist, q_val, b), f(ctx.hist, q_test, b)
        model = None
    else:
        q_tr = build_queries(b, "train", neg_per_pos=hp["neg_per_pos"], max_hours=hp["max_train_hours"],
                             wet_window=wet, seed=0)
        if len(q_tr["y"]) > hp["max_train_queries"]:  # keep epochs affordable on a free GPU
            ti = np.random.default_rng(hp["seed"]).choice(len(q_tr["y"]), hp["max_train_queries"], replace=False)
            q_tr = {k: v[np.sort(ti)] for k, v in q_tr.items()}
        model = make_model(model_name, ctx, hp).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        pos_w = torch.tensor((1 - q_tr["y"].mean()) / max(q_tr["y"].mean(), 1e-6), device=device).clamp(max=20)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
        # up-weight queries whose label differs from the current state: that is where forecasting matters
        _, s_tr = ctx.edge_inputs(q_tr)
        w_tr = np.where(q_tr["y"] != s_tr, hp["transition_weight"], 1.0).astype(np.float32)
        best, best_state, bad = -1, None, 0
        # early stopping uses a fixed random subset of validation queries; final metrics use all of them
        rs = np.random.default_rng(7)
        vi = np.sort(rs.choice(len(q_val["y"]), min(hp["max_val_queries"], len(q_val["y"])), replace=False))
        q_vsub = {k: v[vi] for k, v in q_val.items()}
        s_vsub = s_val[vi]
        n = len(q_tr["eid"])
        if verbose:
            print(f"[{model_name}] train queries={n:,} pos_rate={q_tr['y'].mean():.3f} "
                  f"val={len(q_val['eid']):,} test={len(q_test['eid']):,} device={device}")
        for ep in range(hp["epochs"]):
            model.train()
            perm = np.random.permutation(n)
            tot = 0.0
            for i in range(0, n, hp["batch"]):
                idx = perm[i: i + hp["batch"]]
                qq = {k: v[idx] for k, v in q_tr.items()}
                x, _ = ctx.edge_inputs(qq)
                e = qq["eid"]
                logit = model(b.seg_u[e], b.seg_v[e], qq["t"], torch.from_numpy(x).to(device))
                loss = (lossf(logit, torch.from_numpy(qq["y"]).to(device))
                        * torch.from_numpy(w_tr[idx]).to(device)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            sv = predict(model, ctx, q_vsub, device=device)
            m = evaluate(q_vsub["y"], sv, s_vsub)
            score = np.nan_to_num(m["onset_ap"]) + np.nan_to_num(m["ap"])
            if verbose:
                print(f"  epoch {ep + 1:02d} loss={tot / n:.4f} val_ap={m['ap']:.4f} val_onset_ap={m['onset_ap']:.4f}")
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
        model.load_state_dict(best_state)
        sv = predict(model, ctx, q_val, device=device)
        st = predict(model, ctx, q_test, device=device)

    thr = best_threshold(q_val["y"], sv)
    res = {"model": model_name, "bundle": str(bundle_dir), "seconds": round(time.time() - t0, 1),
           "val": evaluate(q_val["y"], sv, s_val, thr), "test": evaluate(q_test["y"], st, s_test, thr), "hparams": hp}
    od = Path(out_dir) / b.meta["name"]
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{model_name}_seed{hp['seed']}.json").write_text(json.dumps(res, indent=2))
    if model is not None:
        torch.save(model.state_dict(), od / f"{model_name}_seed{hp['seed']}.pt")
    if verbose:
        t = res["test"]
        print(f"[{model_name}] TEST ap={t['ap']:.4f} auroc={t['auroc']:.4f} onset_ap={t['onset_ap']:.4f} "
              f"recession_auroc={t['recession_auroc']:.4f} f1={t['f1']:.4f}")
    return res, model, ctx
