"""Build the processed dataset.

    python scripts/build_dataset.py --config configs/synthetic.yaml   # offline, seconds
    python scripts/build_dataset.py --config configs/dhaka.yaml       # needs internet (OSM, AWS, Open-Meteo)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.config import load_config  # noqa: E402
from floodnet.dataset import build_real, build_synthetic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
args = ap.parse_args()
cfg = load_config(args.config)
(build_synthetic if "synthetic" in cfg else build_real)(cfg)
