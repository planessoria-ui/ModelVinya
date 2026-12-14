"""Annotator project JSON -> YOLO-seg dataset (class 0 = baya, 1 = racimo)."""
import io
import logging
import math
import random
import shutil
from pathlib import Path

import yaml

from .project import data_url_to_image, get_racimos, load_project, open_image

log = logging.getLogger("mvlocal.convert")

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def circle_to_polygon(cx: float, cy: float, r: float, n: int = 24) -> list[tuple[float, float]]:
    return [
        (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]


def seg_line(cls: int, pts: list, w: int, h: int) -> str:
    vals = []
    for x, y in pts:
        vals.append(f"{min(max(x / w, 0.0), 1.0):.6f}")
        vals.append(f"{min(max(y / h, 0.0), 1.0):.6f}")
    return f"{cls} " + " ".join(vals)


def image_labels(img: dict, real_w: int, real_h: int, n_vertices: int = 24) -> list[str]:
    sx = sy = 1.0
    w, h = img.get("w") or 0, img.get("h") or 0
    if w and h and (w != real_w or h != real_h):
        sx, sy = real_w / w, real_h / h
        log.warning("%s: JSON size %sx%s differs from real %sx%s, rescaling",
                    img.get("nombre"), w, h, real_w, real_h)

    def scaled(pts):
        return [(x * sx, y * sy) for x, y in pts]

    lines = []
    for b in img.get("bayas") or []:
        poly = circle_to_polygon(b["cx"], b["cy"], b["r"], n_vertices)
        lines.append(seg_line(0, scaled(poly), real_w, real_h))
    for rac in get_racimos(img):
        pts = [tuple(p) for p in rac.get("puntos") or []]
        if len(pts) < 3:
            continue
        lines.append(seg_line(1, scaled(pts), real_w, real_h))
    return lines


def _stem(name: str) -> str:
    return Path(name.replace("\\", "/").split("/")[-1]).stem


def _index_images(images_dir: Path | None) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if images_dir and Path(images_dir).is_dir():
        for p in sorted(Path(images_dir).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                index.setdefault(p.stem.lower(), p)
    return index


def build_dataset(projects: list[Path], out: Path, images_dir: Path | None = None,
                  val_frac: float = 0.2, seed: int = 0, n_vertices: int = 24, progress=None) -> dict:
    out = Path(out)
    managed = [out / sub / split for sub in ("images", "labels") for split in ("train", "val")]
    if images_dir:
        src = Path(images_dir).resolve()
        for d in managed:
            d = d.resolve()
            if src == d or d in src.parents:
                raise ValueError(f"images_dir {images_dir} is inside output dir {d}")
    index = _index_images(images_dir)
    skipped: list[str] = []
    items: list[tuple[str, bytes, list[str]]] = []  # (stem, jpeg bytes, label lines)
    used: set[str] = set()

    todo = [img for proj_path in projects for img in load_project(proj_path).get("images", [])]
    for n, img in enumerate(todo, 1):
        nombre = img.get("nombre") or ""
        if progress:
            progress(n, len(todo), nombre)
        try:
            if img.get("dataURL"):
                pil = data_url_to_image(img["dataURL"])
            else:
                path = index.get(_stem(nombre).lower())
                if path is None:
                    log.warning("%s: image not found, skipped", nombre)
                    skipped.append(nombre)
                    continue
                pil = open_image(path)
            lines = image_labels(img, pil.width, pil.height, n_vertices)
            if not lines:
                log.warning("%s: no bayas or valid racimos, skipped", nombre)
                skipped.append(nombre)
                continue
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=95)
        except Exception as e:  # never abort the run for one image
            log.warning("Avís: %s: imatge il·legible o dades no vàlides (%s: %s); s'omet",
                        nombre, type(e).__name__, e)
            skipped.append(nombre)
            continue
        stem = _stem(nombre) or "img"
        name, k = stem, 0
        while name.lower() in used:
            k += 1
            name = f"{stem}_{k}"
        used.add(name.lower())
        items.append((name, buf.getvalue(), lines))

    random.Random(seed).shuffle(items)
    n_val = max(1, round(len(items) * val_frac)) if len(items) >= 2 else 0
    n_val = min(n_val, len(items) - 1) if len(items) >= 2 else 0

    for d in managed:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, (stem, data, lines) in enumerate(items):
        split = "val" if i < n_val else "train"
        (out / "images" / split / f"{stem}.jpg").write_bytes(data)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out.resolve()), "train": "images/train", "val": "images/val",
        "nc": 2, "names": ["baya", "racimo"],
    }, sort_keys=False))
    return {"train": len(items) - n_val, "val": n_val, "skipped": skipped}
