"""python scripts/train.py --data data/processed/synthetic --models persistence edgebank edgebank_rain mlp sage tgat"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.train import default_hparams, run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--models", nargs="+", default=["persistence", "edgebank", "edgebank_rain", "mlp", "sage", "tgat"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--out", default="runs")
for k, v in default_hparams().items():
    if k != "seed":
        ap.add_argument(f"--{k}", type=type(v) if v is not None else int, default=v)
args = ap.parse_args()
hp = {k: getattr(args, k) for k in default_hparams() if k != "seed"}
rows = []
for m in args.models:
    for s in args.seeds:
        res, _, _ = run(args.data, m, {**hp, "seed": s}, out_dir=args.out)
        rows.append({"model": m, "seed": s, **{f"test_{k}": v for k, v in res["test"].items()}})
print(json.dumps(rows, indent=1))
