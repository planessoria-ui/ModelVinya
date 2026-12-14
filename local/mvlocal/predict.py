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
               "Diam_medio_mm", "N_total_est", "metodo_oclusion", "error"]
BAYAS_COLUMNS = ["nombre", "idx", "cx", "cy", "diam_px", "diam_mm", "conf"]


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


def _r2(v):
    return "" if v is None else round(v, 2) if isinstance(v, float) else v


def predict_images(model_path: Path, images: list[Path], out_dir: Path, cfg: dict,
                   scales: dict[str, float] | None = None,
                   occ: dict | None = None, progress=None) -> list[dict]:
    """Predict every image; one bad image gives an error row (column `error`) and the run goes on.

    prediccions.csv and bayas.csv are written row by row (flushed), so an interruption
    keeps what is done. progress(i, n, name) is called before each image.
    """
    from ultralytics import YOLO

    out_dir = Path(out_dir)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    conf = cfg["predict"]["conf"]
    scales = scales or {}
    rows: list[dict] = []
    with open(out_dir / "prediccions.csv", "w", newline="", encoding="utf-8-sig") as f, \
            open(out_dir / "bayas.csv", "w", newline="", encoding="utf-8-sig") as fb:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wb = csv.DictWriter(fb, fieldnames=BAYAS_COLUMNS)
        w.writeheader()
        wb.writeheader()
        for i, path in enumerate(images, 1):
            path = Path(path)
            if progress:
                progress(i, len(images), path.name)
            try:
                # numpy input is BGR in ultralytics; open_image applies the EXIF rotation.
                bgr = np.array(open_image(path))[:, :, ::-1].copy()
                result = model.predict(bgr, imgsz=cfg["train"]["imgsz"], conf=conf,
                                       retina_masks=True, verbose=False)[0]
                bayas, racimos = result_to_annotations(result, conf)
                scale = scales.get(path.stem.lower())
                row = {"nombre": path.name, "N_racimos": len(racimos),
                       **summarize(bayas, scale, occ)}
                cv2.imwrite(str(out_dir / "overlays" / f"{path.stem}.jpg"), result.plot())
                berry_rows = [{"nombre": path.name, "idx": k, "cx": _r2(b["cx"]),
                               "cy": _r2(b["cy"]), "diam_px": _r2(2 * b["r"]),
                               "diam_mm": _r2(2 * b["r"] * scale if scale else None),
                               "conf": _r2(b["conf"])} for k, b in enumerate(bayas)]
            except Exception as e:  # never abort the run for one image
                log.warning("Avís: %s: no s'ha pogut processar (%s: %s); s'omet",
                            path.name, type(e).__name__, e)
                row = {"nombre": path.name, "error": f"{type(e).__name__}: {e}"}
                berry_rows = []
            rows.append(row)
            w.writerow({k: _r2(row.get(k)) for k in CSV_COLUMNS})
            wb.writerows(berry_rows)
            f.flush()
            fb.flush()
    return rows
