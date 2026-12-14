"""Command line: python -m mvlocal <convert|train|predict|prelabel|review> (run from local/)."""
import argparse
import base64
import io
import logging
import sys
import time
from pathlib import Path

import yaml
from PIL import UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class UserError(Exception):
    """Expected problem (missing input...): print the message, exit 1, no traceback."""


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _need_file(path: Path, what: str = "fitxer") -> Path:
    path = Path(path)
    if not path.is_file():
        raise UserError(f"No s'ha trobat el {what}: {path}")
    return path


def _need_json(path: Path, what: str = "projecte") -> Path:
    import json
    path = _need_file(path, what)
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise UserError(f"El fitxer no és un JSON vàlid: {path}")
    except (OSError, UnicodeDecodeError) as e:
        raise UserError(f"No es pot llegir el fitxer {path}: {e}")
    return path


def _progress(i: int, n: int, name: str) -> None:
    print(f"[{i}/{n}] {name}", flush=True)


def _list_images(images: str | None) -> list[Path]:
    if not images:
        raise UserError("Cal indicar la carpeta de fotos (--images).")
    d = Path(images)
    if not d.is_dir():
        raise UserError(f"No s'ha trobat la carpeta d'imatges: {d}")
    found = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not found:
        raise UserError(f"No hi ha cap imatge (.jpg, .jpeg, .png) a: {d}")
    return found


def _stem(name: str) -> str:
    return Path((name or "").replace("\\", "/").split("/")[-1]).stem.lower()


def _data_dir(cfg) -> Path:
    return Path(cfg["paths"]["data"])


def _default_model(cfg, model: str | None) -> Path | None:
    if model:
        return Path(model)
    p = _data_dir(cfg) / "models" / "best.pt"
    return p if p.is_file() else None


def _make_qwen(cfg):
    from .qwen import QwenClient
    q = cfg["qwen"]
    return QwenClient(q["host"], q["model"], q["timeout"], q["max_side"], q["coord_mode"])


# ---------------------------------------------------------------- commands

def cmd_convert(args, cfg) -> int:
    from .convert import build_dataset

    if not args.project:
        raise UserError("Cal indicar el projecte JSON (--project).")
    projects = [_need_json(p) for p in args.project]
    out = Path(args.out) if args.out else _data_dir(cfg) / "dataset"
    c = cfg["convert"]
    try:
        res = build_dataset(projects, out, Path(args.images) if args.images else None,
                            val_frac=c["val_frac"], seed=c["seed"], n_vertices=c["berry_vertices"],
                            progress=_progress)
    except ValueError as e:
        raise UserError(str(e))
    print(f"Dataset a {out}: {res['train']} train, {res['val']} val, "
          f"{len(res['skipped'])} omeses")
    for s in res["skipped"]:
        print(f"  omesa: {s}")
    return 0 if res["train"] else _fail("El dataset és buit: cap imatge utilitzable.")


def _fail(msg: str) -> int:
    _err(msg)
    return 1


def cmd_train(args, cfg) -> int:
    from .train import export_onnx, train

    data_yaml = Path(args.data) if args.data else _data_dir(cfg) / "dataset" / "data.yaml"
    _need_file(data_yaml, "dataset (data.yaml); executa primer 'convert'")
    best = train(data_yaml, cfg, epochs=args.epochs)
    print(f"Model entrenat: {best}")
    if args.onnx:
        print(f"ONNX: {export_onnx(best, cfg['train']['imgsz'])}")
    return 0


def _scales_from_project(path: Path) -> dict[str, float]:
    from .project import load_project
    scales = {}
    for img in load_project(path).get("images", []):
        s = img.get("escala_mm_px")
        if s:
            scales[_stem(img.get("nombre"))] = float(s)
    return scales


def cmd_predict(args, cfg) -> int:
    from .occlusion import fit_occlusion, load_calibration_csv
    from .predict import predict_images

    images = _list_images(args.images)
    model = _default_model(cfg, args.model)
    if model is None or not model.is_file():
        model = model or _data_dir(cfg) / "models" / "best.pt"
        raise UserError(f"No s'ha trobat el model: {model}")
    scales = _scales_from_project(_need_json(args.project)) if args.project else None
    occ = None
    if args.calib:
        try:
            nv, nt = load_calibration_csv(_need_file(args.calib, "CSV de calibratge"))
            occ = fit_occlusion(nv, nt)
        except ValueError as e:
            raise UserError(str(e))
        print(f"Oclusió: mètode {occ['method']}, {occ['n']} mostres, MAE {occ['mae']:.2f}")
    out = Path(args.out) if args.out else _data_dir(cfg) / "predictions"
    rows = predict_images(model, images, out, cfg, scales=scales, occ=occ, progress=_progress)
    ok = [r for r in rows if "error" not in r]
    total = sum(r["N_visible"] for r in ok)
    print(f"{len(ok)} imatges, {total} bayes visibles, {len(rows) - len(ok)} amb error. "
          f"Resultats a {out / 'prediccions.csv'} (i {out / 'bayas.csv'})")
    if not ok:
        return _fail("Cap imatge s'ha pogut processar (vegeu la columna 'error' del CSV).")
    return 0


def cmd_prelabel(args, cfg) -> int:
    from .prelabel import prelabel_images
    from .project import save_project

    images = _list_images(args.images)
    model = _default_model(cfg, args.model)
    if model is not None and not model.is_file():
        raise UserError(f"No s'ha trobat el model: {model}")
    if model is None:
        print("Avís: no hi ha model entrenat; només es faran clústers amb Qwen.")
    qwen = None
    if not args.no_qwen:
        qwen = _make_qwen(cfg)
        if not qwen.available():
            print(f"Avís: Ollama/{cfg['qwen']['model']} no disponible; "
                  "es continua sense Qwen (clústers del model YOLO).")
            qwen = None
    if model is None and qwen is None:
        return _fail("No hi ha model entrenat ni Qwen disponible: no hi ha res per pre-etiquetar. "
                     "Entrena un model (MV: train) o engega Ollama amb Qwen.")
    out = Path(args.out) if args.out else _data_dir(cfg) / "prelabel"
    if out.suffix.lower() == ".json":
        raise UserError(f"--out ha de ser una carpeta, no un fitxer: {out}")
    if args.per_file < 1:
        raise UserError("--per-file ha de ser 1 o més.")
    out.mkdir(parents=True, exist_ok=True)
    written, counts = [], {"b": 0, "r": 0, "i": 0}

    def write_chunk(project, k):
        f = out / f"projecte_prelabel_{k:02d}.json"
        save_project(project, f)
        written.append(f)
        counts["i"] += len(project["images"])
        counts["b"] += sum(len(i["bayas"]) for i in project["images"])
        counts["r"] += sum(len(i["racimos"]) for i in project["images"])

    _, warnings = prelabel_images(images, cfg, model, qwen, progress=_progress,
                                  per_file=args.per_file, on_chunk=write_chunk)
    print(f"{counts['i']} de {len(images)} imatges: {counts['b']} bayes, {counts['r']} raïms, "
          f"{len(warnings)} avisos.")
    if not written:
        return _fail("Cap imatge s'ha pogut pre-etiquetar.")
    print("Fitxers per obrir a l'anotador (un darrere l'altre):")
    for f in written:
        print(f"  {f}")
    return 0


def _thumb(pil, iss) -> str | None:
    if iss.get("cx") is None or iss.get("r") is None:
        return None
    half = max(2 * iss["r"], 8)
    box = (max(0, int(iss["cx"] - half)), max(0, int(iss["cy"] - half)),
           min(pil.width, int(iss["cx"] + half) + 1), min(pil.height, int(iss["cy"] + half) + 1))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    buf = io.BytesIO()
    pil.crop(box).resize((96, 96)).save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def cmd_review(args, cfg) -> int:
    import numpy as np

    from .predict import result_to_annotations
    from .project import data_url_to_image, load_project, open_image
    from .review import check_rules, compare_with_model, qwen_verify, write_report

    if not args.project:
        raise UserError("Cal indicar el projecte JSON (--project).")
    proj_path = _need_json(args.project)
    project = load_project(proj_path)
    model_path = _default_model(cfg, args.model)
    if model_path is not None and not model_path.is_file():
        raise UserError(f"No s'ha trobat el model: {model_path}")
    qwen = None
    if args.qwen:
        qwen = _make_qwen(cfg)
        if not qwen.available():
            print(f"Avís: Ollama/{cfg['qwen']['model']} no disponible; "
                  "es revisa sense Qwen.")
            qwen = None
    index = {}
    if args.images:
        d = Path(args.images)
        if not d.is_dir():
            print(f"Avís: no s'ha trobat la carpeta d'imatges: {d}; "
                  "només s'usen les imatges incrustades al JSON.")
        else:
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    index.setdefault(p.stem.lower(), p)
    yolo = None
    if model_path is not None:
        from ultralytics import YOLO
        yolo = YOLO(str(model_path))

    issues, thumbs = [], {}
    images = project.get("images", [])
    for n, img in enumerate(images, 1):
        nombre = img.get("nombre", "")
        _progress(n, len(images), nombre)
        try:
            rules = check_rules(img, cfg)
        except Exception as e:  # never abort the run for one image
            print(f"Avís: {nombre}: dades no vàlides ({type(e).__name__}: {e}); s'omet.")
            continue
        found, pil = rules, None
        try:
            if yolo is not None or qwen is not None:
                if img.get("dataURL"):
                    pil = data_url_to_image(img["dataURL"])
                elif index.get(_stem(nombre)):
                    pil = open_image(index[_stem(nombre)])
                else:
                    print(f"Avís: {nombre}: no es troba la imatge (usa --images); "
                          "només es comproven les regles.")
            if pil is not None and yolo is not None:
                bgr = np.array(pil)[:, :, ::-1].copy()
                res = yolo.predict(bgr, imgsz=cfg["train"]["imgsz"], conf=cfg["predict"]["conf"],
                                   retina_masks=True, verbose=False)[0]
                preds, _ = result_to_annotations(res, cfg["predict"]["conf"])
                found = rules + compare_with_model(img, preds, cfg)
            if pil is not None and qwen is not None:
                found = qwen_verify(found, pil, qwen, cfg["review"]["qwen_max_crops"])
        except Exception as e:  # keep the rule findings for this image
            print(f"Avís: {nombre}: no s'ha pogut revisar amb la imatge ({type(e).__name__}: {e}); "
                  "només es comproven les regles.")
            found, pil = rules, None
        for iss in found:
            if pil is not None:
                t = _thumb(pil, iss)
                if t:
                    thumbs[len(issues)] = t
            issues.append(iss)
    out = Path(args.out) if args.out else _data_dir(cfg) / "review"
    csv_p, html_p = write_report(issues, out, thumbs)
    kinds = {}
    for i in issues:
        kinds[i["tipo"]] = kinds.get(i["tipo"], 0) + 1
    detail = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "cap"
    print(f"{len(images)} imatges, {len(issues)} incidències ({detail}). "
          f"Informe: {html_p}")
    return 0


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mvlocal",
                                description="ModelVinya local: YOLO26n-seg + Qwen")
    p.add_argument("--config", help="fitxer de configuració (per defecte local/config.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="ordre")

    c = sub.add_parser("convert", help="converteix projectes JSON de l'anotador en un dataset YOLO")
    c.add_argument("--project", nargs="+", required=True, help="un o més JSON de l'anotador")
    c.add_argument("--images", help="carpeta amb les fotos (si el JSON no porta les imatges)")
    c.add_argument("--out", help="carpeta de sortida (per defecte <data>/dataset)")
    c.set_defaults(func=cmd_convert)

    t = sub.add_parser("train", help="entrena el model YOLO26n-seg")
    t.add_argument("--data", help="data.yaml (per defecte <data>/dataset/data.yaml)")
    t.add_argument("--epochs", type=int, help="èpoques (per defecte les de config.yaml)")
    t.add_argument("--onnx", action="store_true",
                   help="exporta també a ONNX. ATENCIÓ: l'ONNX de YOLO26 té una sortida que el "
                        "botó Detectar (IA) de l'anotador NO sap llegir; no serveix per a l'anotador")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="compta bayes i mesura el diàmetre en fotos noves")
    pr.add_argument("--images", required=True, help="carpeta amb les fotos")
    pr.add_argument("--model", help="model .pt (per defecte <data>/models/best.pt)")
    pr.add_argument("--calib", help="CSV de calibratge (N_visible, N_total_real) per a l'oclusió")
    pr.add_argument("--project", help="JSON de l'anotador amb escala_mm_px per imatge")
    pr.add_argument("--out", help="carpeta de sortida (per defecte <data>/predictions)")
    pr.set_defaults(func=cmd_predict)

    pl = sub.add_parser("prelabel", help="pre-etiqueta fotos (Qwen + SAM + model) per revisar a l'anotador")
    pl.add_argument("--images", required=True, help="carpeta amb les fotos")
    pl.add_argument("--model", help="model .pt (per defecte <data>/models/best.pt si existeix)")
    pl.add_argument("--no-qwen", action="store_true", help="no usis Qwen")
    pl.add_argument("--out", help="carpeta de sortida (per defecte <data>/prelabel); hi escriu "
                                  "projecte_prelabel_01.json, _02.json, ...")
    pl.add_argument("--per-file", type=int, default=30, metavar="N",
                    help="imatges per cada JSON (per defecte 30; els fitxers grans no els obre l'anotador)")
    pl.set_defaults(func=cmd_prelabel)

    r = sub.add_parser("review", help="revisa les anotacions d'un projecte JSON")
    r.add_argument("--project", required=True, help="JSON de l'anotador")
    r.add_argument("--images", help="carpeta amb les fotos (si el JSON no porta les imatges)")
    r.add_argument("--model", help="model .pt (per defecte <data>/models/best.pt si existeix)")
    r.add_argument("--qwen", action="store_true", help="verifica les incidències amb Qwen")
    r.add_argument("--out", help="carpeta de sortida (per defecte <data>/review)")
    r.set_defaults(func=cmd_review)
    return p


def main(argv=None) -> int:
    from .config import load_config

    args = build_parser().parse_args(argv)
    # An empty string (e.g. an empty VS Code prompt) means "not given".
    for k in ("config", "project", "images", "model", "calib", "out", "data"):
        if getattr(args, k, None) == "":
            setattr(args, k, None)
    if isinstance(getattr(args, "project", None), list):
        args.project = [p for p in args.project if p]
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        if args.config:
            _need_file(args.config, "fitxer de configuració")
        cfg = load_config(Path(args.config) if args.config else None)
        t0 = time.time()
        code = args.func(args, cfg)
        if code == 0:
            print(f"({time.time() - t0:.1f} s)")
        return code
    except UserError as e:
        _err(str(e))
        return 1
    except yaml.YAMLError:
        _err(f"El fitxer no és un YAML vàlid: {getattr(args, 'data', None) or args.config or 'config.yaml'}")
        return 1
    except UnidentifiedImageError as e:
        _err(f"Imatge corrupta o no reconeguda: {e}")
        return 1
    except OSError as e:
        _err(f"No es pot llegir un fitxer: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
