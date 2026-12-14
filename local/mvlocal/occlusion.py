"""Occlusion correction: estimate total berries from visible ones."""
import csv
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("mvlocal.occlusion")


def fit_occlusion(n_visible: list[float], n_total: list[float]) -> dict:
    nv = np.asarray(n_visible, dtype=float)
    nt = np.asarray(n_total, dtype=float)
    n = len(nv)
    if n != len(nt):
        raise ValueError(f"n_visible ({n}) and n_total ({len(nt)}) differ in length")
    if n == 0:
        raise ValueError("no calibration samples")
    if nv.sum() <= 0:
        raise ValueError("sum of n_visible is zero")
    fo = float(nt.sum() / nv.sum())
    mae_f = float(np.mean(np.abs(fo * nv - nt)))
    model = {"method": "factor", "FO": fo, "a": None, "b": None,
             "mae": mae_f, "r2": None, "n": n}
    if n >= 5 and np.ptp(nv) > 0:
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
    skipped = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    try:
        delim = csv.Sniffer().sniff(text[:4096], delimiters=",;").delimiter
    except csv.Error:
        delim = ","
    reader = csv.DictReader(text.splitlines(), delimiter=delim)
    cols = [(c or "").strip() for c in (reader.fieldnames or [])]
    missing = [c for c in ("N_visible", "N_total_real") if c not in cols]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}; found {cols}")
    reader.fieldnames = cols
    for row in reader:
        try:
            v = float((row.get("N_visible") or "").strip().replace(",", "."))
            t = float((row.get("N_total_real") or "").strip().replace(",", "."))
        except ValueError:
            skipped += 1
            continue
        if v <= 0 or t <= 0:
            skipped += 1
            continue
        nv.append(v)
        nt.append(t)
    if skipped:
        log.warning("%s: skipped %d row(s) with empty/invalid/zero values", path, skipped)
    return nv, nt
