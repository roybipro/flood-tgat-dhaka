"""End-to-end smoke test on a tiny synthetic city: python -m pytest -q tests"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_pipeline(tmp_path):
    from floodnet.accessibility import nearest_hospital
    from floodnet.dataset import Bundle, build_synthetic
    from floodnet.simulate import pregnolato_speed_factor
    from floodnet.train import run

    cfg = yaml.safe_load((ROOT / "configs/synthetic.yaml").read_text())
    cfg["synthetic"].update(grid=10, hours=1500)
    cfg["out_dir"] = str(tmp_path / "bundle")
    build_synthetic(cfg)
    b = Bundle(tmp_path / "bundle")
    assert b.n_edges == 180 and len(b.events) > 0
    assert pregnolato_speed_factor([0, 300])[1] == 0 and abs(pregnolato_speed_factor([0])[0] - 1) < 1e-9
    d, h, _ = nearest_hospital(b, np.ones(b.n_edges))
    assert np.isfinite(d).all()
    hp = dict(epochs=1, max_eval_hours=20, max_train_hours=40, d=16, k=4)
    for m in ["persistence", "edgebank_rain", "mlp", "sage", "tgat", "tgat_sage"]:
        res, _, _ = run(tmp_path / "bundle", m, hp, out_dir=tmp_path / "runs", verbose=False)
        assert 0 <= res["test"]["auroc"] <= 1 or np.isnan(res["test"]["auroc"])


def test_no_future_leak(tmp_path):
    """Rain and history features at time t must not change when data after t changes."""
    from floodnet.dataset import Bundle, build_synthetic
    from floodnet.events import EdgeHistory

    cfg = yaml.safe_load((ROOT / "configs/synthetic.yaml").read_text())
    cfg["synthetic"].update(grid=8, hours=800)
    cfg["task"]["rain_forecast"] = "none"
    cfg["out_dir"] = str(tmp_path / "b")
    build_synthetic(cfg)
    b = Bundle(tmp_path / "b")
    e, t = np.arange(b.n_edges), np.full(b.n_edges, 400.0)
    f1 = b.rain_features(e, t)
    h1 = EdgeHistory(b.events, b.n_edges, b.T).query(e, t)
    b.rain[401:] *= 10
    b._rain_cs = np.vstack([np.zeros((1, b.rain.shape[1]), np.float32), np.cumsum(b.rain, 0)])
    future = b.events[b.events.t > 400]
    h2 = EdgeHistory(b.events.drop(future.index), b.n_edges, b.T).query(e, t)
    assert np.allclose(f1, b.rain_features(e, t))
    assert all(np.allclose(a, c) for a, c in zip(h1, h2))
