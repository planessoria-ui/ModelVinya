"""Pre-labelling: Qwen cluster boxes -> SAM polygons, YOLO-seg berries (and fallback clusters)."""
import logging
from pathlib import Path

import numpy as np

from .predict import contour_to_polygon, result_to_annotations
from .project import image_to_data_url, new_image, new_project, open_image
from .qwen import QwenError

log = logging.getLogger("mvlocal.prelabel")


def _bgr(img) -> np.ndarray:
    # ultralytics treats numpy input as BGR
    return np.array(img)[:, :, ::-1].copy()


def boxes_to_polygons(sam, img, boxes) -> list[dict]:
    """SAM with box prompts -> one closed polygon per usable mask."""
    if not boxes:
        return []
    result = sam(_bgr(img), bboxes=[list(map(float, b)) for b in boxes], verbose=False)[0]
    if result.masks is None:
        return []
    polys = []
    for xy in result.masks.xy:
        if len(xy) < 3:
            continue
        pts = contour_to_polygon(xy)
        if len(pts) >= 3:
            polys.append({"puntos": pts, "closed": True})
    return polys


def _yolo_annotations(model, bgr, cfg):
    conf = cfg["predict"]["conf"]
    res = model.predict(bgr, imgsz=cfg["train"]["imgsz"], conf=conf,
                        retina_masks=True, verbose=False)[0]
    bayas, racimos = result_to_annotations(res, conf)
    bayas = [{k: round(b[k], 2) for k in ("cx", "cy", "r")} for b in bayas]
    racimos = [{"puntos": r["puntos"], "closed": True}
               for r in racimos if len(r["puntos"]) >= 3]
    return bayas, racimos


def prelabel_images(images: list[Path], cfg: dict, model_path: Path | None, qwen,
                    sam=None, yolo_factory=None, progress=None,
                    per_file: int | None = None, on_chunk=None) -> tuple[dict, list[str]]:
    """Pre-label images. A bad image is skipped with a warning.

    progress(i, n, name) is called before each image. With on_chunk(project, k) and
    per_file, finished images are handed over in groups of per_file (k = 1, 2, ...) and
    not kept in memory (the returned project then has no images).
    """
    warnings: list[str] = []

    def warn(msg: str) -> None:
        log.warning(msg)
        warnings.append(msg)

    use_qwen = qwen is not None
    if use_qwen and not qwen.available():
        warn("Qwen not available: using YOLO clusters for all images")
        use_qwen = False

    model = None
    if model_path is not None:
        if yolo_factory is None:
            from ultralytics import YOLO
            yolo_factory = lambda p: YOLO(str(p))  # noqa: E731
        model = yolo_factory(model_path)

    out = []
    k = 0

    def flush() -> None:
        nonlocal k
        if on_chunk and out:
            k += 1
            on_chunk(new_project(list(out)), k)
            out.clear()

    for n, path in enumerate(images, 1):
        path = Path(path)
        if progress:
            progress(n, len(images), path.name)
        try:
            img = open_image(path)
            w, h = img.size
            bgr = _bgr(img)
            bayas, yolo_racimos = _yolo_annotations(model, bgr, cfg) if model else ([], [])
        except Exception as e:  # never abort the run for one image
            warn(f"Avís: {path.name}: no s'ha pogut llegir/processar ({type(e).__name__}: {e}); "
                 "s'omet")
            continue

        racimos = yolo_racimos
        if use_qwen:
            try:
                boxes = qwen.detect_clusters(img)
                if boxes and sam is None:
                    from ultralytics import SAM
                    sam = SAM(cfg["sam"]["model"])
                racimos = boxes_to_polygons(sam, img, boxes)
            except Exception as e:  # never abort the run for one image
                racimos = yolo_racimos
                warn(f"{path.name}: Qwen/SAM failed ({type(e).__name__}: {e}); "
                     "using YOLO clusters")

        rec = new_image(path.name, w, h, image_to_data_url(img))
        rec["bayas"] = bayas
        rec["racimos"] = racimos
        out.append(rec)
        if on_chunk and per_file and len(out) >= per_file:
            flush()
    if on_chunk:
        flush()
        return new_project([]), warnings
    return new_project(out), warnings
