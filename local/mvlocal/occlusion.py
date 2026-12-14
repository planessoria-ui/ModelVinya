"""Occlusion correction: estimate total berries from visible ones."""
import csv
from pathlib import Path

import numpy as np


def fit_occlusion(n_visible: list[float], n_total: list[float]) -> dict:
    nv = np.asarray(n_visible, dtype=float)
    nt = np.asarray(n_total, dtype=float)
    n = len(nv)
    fo = float(nt.sum() / nv.sum())
    mae_f = float(np.mean(np.abs(fo * nv - nt)))
    model = {"method": "factor", "FO": fo, "a": None, "b": None,
             "mae": mae_f, "r2": None, "n": n}
    if n >= 5:
        a, b = (float(v) for v in np.polyfit(nv, nt, 1))
        pred = a * nv + b
        mae_l = float(np.mean(np.abs(pred - nt)))
        if mae_l < mae_f:
            ss_tot = float(np.sum((nt - nt.mean()) ** 2))
            r2 = 1.0 - float(np.sum((nt - pred) ** 2)) / ss_tot if ss_tot > 0 else None
            model.update(method="linear", a=a, b=b, mae=mae_l, r2=r2)
    return model


def apply_occlusion(nv: int, model: dict | None) -> int | None:
    if not model:
        return None
    if model["method"] == "linear":
        est = model["a"] * nv + model["b"]
    else:
        est = model["FO"] * nv
    return max(int(nv), int(round(est)))


def load_calibration_csv(path: Path) -> tuple[list[float], list[float]]:
    nv: list[float] = []
    nt: list[float] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                v = float((row.get("N_visible") or "").strip())
                t = float((row.get("N_total_real") or "").strip())
            except ValueError:
                continue
            if v <= 0 or t <= 0:
                continue
            nv.append(v)
            nt.append(t)
    return nv, nt
