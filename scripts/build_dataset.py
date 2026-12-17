"""Build the processed dataset.

    python scripts/build_dataset.py --config configs/synthetic.yaml   # offline, seconds
    python scripts/build_dataset.py --config configs/dhaka.yaml       # needs internet (OSM, AWS, Open-Meteo)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.config import load_config  # noqa: E402
from floodnet.dataset import build_real, build_synthetic, resimulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--fresh", action="store_true", help="download everything again even if a dataset exists")
args = ap.parse_args()
cfg = load_config(args.config)
if "synthetic" in cfg:
    build_synthetic(cfg)
elif not args.fresh and (Path(cfg["out_dir"]) / "arrays.npz").exists():
    resimulate(cfg)   # roads, hospitals, DEM and rainfall already downloaded: only redo the flood events
else:
    build_real(cfg)
