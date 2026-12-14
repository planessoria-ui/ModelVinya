"""Annotator project JSON I/O (js/state.js format, plus multi-cluster `racimos`)."""
import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps


def get_racimos(img: dict) -> list[dict]:
    if img.get("racimos") is not None:
        return list(img["racimos"])
    return [img["racimo"]] if img.get("racimo") else []


def load_project(path: Path) -> dict:
    project = json.loads(Path(path).read_text(encoding="utf-8"))
    for img in project.get("images", []):
        img["racimos"] = get_racimos(img)
    return project


def save_project(project: dict, path: Path) -> None:
    out = dict(project)
    out["images"] = []
    for img in project.get("images", []):
        im = dict(img)
        racimos = get_racimos(im)
        im["racimos"] = racimos
        im["racimo"] = racimos[0] if racimos else None
        out["images"].append(im)
    Path(path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def new_project(images: list[dict]) -> dict:
    for i, img in enumerate(images, 1):
        img.setdefault("id", i)
    return {
        "app": "ModelVinya", "version": 1,
        "savedAt": datetime.now(timezone.utc).isoformat(),
        "images": images,
    }


def new_image(nombre: str, w: int, h: int, data_url: str | None) -> dict:
    img = {
        "nombre": nombre, "w": w, "h": h,
        "escala_mm_px": None, "escalaLinea": None,
        "bayas": [], "racimo": None, "racimos": [],
        "ficha": {
            "id_racimo": "", "fecha": "", "variedad": "", "fase_fenologica": "",
            "tratamiento": "", "vigor": "", "orientacion": "", "sistema_conduccion": "",
        },
        "verdad": {
            "N_total_real": "", "Diam_real_mm": "",
            "Peso_baya_real_g": "", "Peso_racimo_real_g": "",
        },
    }
    if data_url:
        img["dataURL"] = data_url
    return img


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def image_to_data_url(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def data_url_to_image(s: str) -> Image.Image:
    im = Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1])))
    return ImageOps.exif_transpose(im).convert("RGB")
