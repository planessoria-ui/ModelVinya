"""Predict: count berries, estimate diameter and occlusion-corrected total."""
import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from .occlusion import apply_occlusion
from .project import open_image

log = logging.getLogger("mvlocal.predict")

CSV_COLUMNS = ["nombre", "N_visible", "N_racimos", "Diam_medio_px",
               "Diam_medio_mm", "N_total_est", "metodo_oclusion"]


def mask_to_circle(contour: np.ndarray) -> tuple[float, float, float]:
    """Minimum enclosing circle (keeps full radius for occluded, partial masks)."""
    pts = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    (cx, cy), r = cv2.minEnclosingCircle(pts)
    return float(cx), float(cy), float(r)


def contour_to_polygon(contour: np.ndarray, eps_frac: float = 0.005) -> list[list[float]]:
    pts = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    eps = eps_frac * cv2.arcLength(pts, True)
    approx = cv2.approxPolyDP(pts, eps, True).reshape(-1, 2)
    return [[float(x), float(y)] for x, y in approx]


def result_to_annotations(result, conf: float) -> tuple[list[dict], list[dict]]:
    """Ultralytics Results -> (bayas, racimos). No masks (no detections) -> ([], [])."""
    if result.masks is None or result.boxes is None:
        return [], []
    bayas: list[dict] = []
    racimos: list[dict] = []
    classes = result.boxes.cls.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    for xy, c, p in zip(result.masks.xy, classes, confs):
        if p < conf or len(xy) < 3:
            continue
        if int(c) == 0:
            cx, cy, r = mask_to_circle(xy)
            bayas.append({"cx": cx, "cy": cy, "r": r, "conf": float(p)})
        elif int(c) == 1:
            racimos.append({"puntos": contour_to_polygon(xy), "closed": True, "conf": float(p)})
    return bayas, racimos


def summarize(bayas: list[dict], escala_mm_px: float | None, occ: dict | None) -> dict:
    n = len(bayas)
    diam_px = float(np.mean([2 * b["r"] for b in bayas])) if n else None
    diam_mm = diam_px * escala_mm_px if diam_px is not None and escala_mm_px else None
    return {
        "N_visible": n,
        "Diam_medio_px": diam_px,
        "Diam_medio_mm": diam_mm,
        "N_total_est": apply_occlusion(n, occ),
        "metodo_oclusion": occ["method"] if occ else None,
    }


def predict_images(model_path: Path, images: list[Path], out_dir: Path, cfg: dict,
                   scales: dict[str, float] | None = None,
                   occ: dict | None = None) -> list[dict]:
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    conf = cfg["predict"]["conf"]
    scales = scales or {}
    rows: list[dict] = []
    for path in images:
        path = Path(path)
        # numpy input is BGR in ultralytics; open_image applies the EXIF rotation.
        bgr = np.array(open_image(path))[:, :, ::-1].copy()
        result = model.predict(bgr, imgsz=cfg["train"]["imgsz"], conf=conf,
                               retina_masks=True, verbose=False)[0]
        bayas, racimos = result_to_annotations(result, conf)
        row = {"nombre": path.name, "N_racimos": len(racimos),
               **summarize(bayas, scales.get(path.stem.lower()), occ)}
        rows.append(row)
        cv2.imwrite(str(out_dir / "overlays" / f"{path.stem}.jpg"), result.plot())
    with open(out_dir / "prediccions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row[k] is None else row[k]) for k in CSV_COLUMNS})
    return rows
