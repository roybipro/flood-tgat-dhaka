import copy
from pathlib import Path

import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def out_dir(cfg):
    p = Path(cfg["out_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def override(cfg, **kv):
    """Return a copy of cfg with dotted keys overridden, e.g. override(cfg, **{'task.horizon_h': 6})."""
    cfg = copy.deepcopy(cfg)
    for key, val in kv.items():
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return cfg
