"""Configuration: defaults live here, local/config.yaml overrides them."""
import copy
from pathlib import Path

import yaml

LOCAL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = LOCAL_DIR / "config.yaml"

DEFAULTS = {
    "paths": {"data": str(LOCAL_DIR / "data")},
    "train": {
        "model": "yolo26n-seg.pt", "imgsz": 1024, "batch": -1,
        "epochs": 150, "patience": 30,
        "workers": None,  # None = ultralytics default
    },
    "predict": {"conf": 0.25},
    "review": {
        "dup_overlap": 0.6, "radius_sigma": 3, "count_tol": 0.15,
        "conf_high": 0.6, "qwen_max_crops": 30,
    },
    "qwen": {
        "host": "http://localhost:11434", "model": "qwen3.5:4b",
        "timeout": 120, "max_side": 1280, "coord_mode": "norm1000",
    },
    "sam": {"model": "sam2.1_b.pt"},
    "convert": {"berry_vertices": 24, "val_frac": 0.2, "seed": 0},
}


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if p.exists():
        _merge(cfg, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    return cfg
