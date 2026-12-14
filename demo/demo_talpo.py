"""
demo_talpo.py · ModelVinya
Demo per a TalpTech amb el model YOLOv11 de ModelVinya (classes: 0 = baya, 1 = racimo).

Imatges: compta baies i racims per foto, aplica el factor d'oclusió (FO) a les baies,
         calcula el diàmetre equivalent i desa imatges anotades, full de contactes i CSV.
Vídeo:   segueix les baies amb un ID i compara "suma per fotograma" (compta repetits)
         amb "IDs únics" (cada baia un cop).

Ús (des de la carpeta demo/):
  python demo_talpo.py --images data/fotos --fo 1.35
  python demo_talpo.py --video data/video/raim.mp4
  python demo_talpo.py --video data/video/raim.mp4 --tracker bytetrack.yaml --out resultats/bytetrack
"""

import argparse
import csv
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

EXT_IMATGE = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXT_VIDEO = {".mp4", ".mov", ".avi", ".mkv"}


def escriu_text(img, linies):
    """Franja fosca a dalt amb el text, perquè es llegeixi sobre qualsevol fons."""
    h, w = img.shape[:2]
    escala = max(0.6, w / 1400)
    gruix = max(1, int(escala * 2))
    alt = int(38 * escala)
    cv2.rectangle(img, (0, 0), (w, alt * len(linies) + 12), (20, 35, 28), -1)
    for i, t in enumerate(linies):
        cv2.putText(img, t, (12, alt * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (255, 255, 255), gruix, cv2.LINE_AA)
    return img


def full_de_contactes(paths, sortida, n_max=6, ample=640):
    imgs = []
    for p in paths[:n_max]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        imgs.append(cv2.resize(im, (ample, int(h * ample / w))))
    if not imgs:
        return
    alt = max(i.shape[0] for i in imgs)
    imgs = [cv2.copyMakeBorder(i, 0, alt - i.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                               value=(236, 244, 246)) for i in imgs]
    cols = 3 if len(imgs) > 2 else len(imgs)
    files = math.ceil(len(imgs) / cols)
    while len(imgs) < files * cols:
        imgs.append(np.full_like(imgs[0], 246))
    graella = np.vstack([np.hstack(imgs[f * cols:(f + 1) * cols]) for f in range(files)])
    cv2.imwrite(str(sortida), graella)


def a_h264(path):
    """Torna a codificar el vídeo en H.264 perquè es vegi al navegador i a VS Code."""
    if not shutil.which("ffmpeg"):
        return
    tmp = path.with_name(path.stem + "_tmp.mp4")
    path.rename(tmp)
    ok = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                         "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(path)]).returncode == 0
    if ok:
        tmp.unlink()
    else:
        tmp.rename(path)


def busca_model(arg):
    if arg:
        return arg
    trobats = sorted(Path("models").glob("*.pt"))
    if not trobats:
        raise SystemExit("No hi ha cap .pt a demo/models/. Arrossega-hi el teu best.pt "
                         "o indica'l amb --model.")
    return str(trobats[0])


def processa_imatges(model, carpeta, out, a):
    paths = sorted(p for p in Path(carpeta).iterdir() if p.suffix.lower() in EXT_IMATGE)
    if not paths:
        print(f"No he trobat imatges a {carpeta}")
        return
    dir_anot = out / "imatges_anotades"
    dir_anot.mkdir(parents=True, exist_ok=True)

    files_csv, anotades = [], []
    for p in paths:
        r = model.predict(source=str(p), conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.array([], int)
        xywh = r.boxes.xywh.cpu().numpy() if len(r.boxes) else np.empty((0, 4))
        es_baia = cls == a.baia
        n_baies = int(es_baia.sum())
        n_racims = int((cls == a.racim).sum()) if a.racim >= 0 else 0
        n_est = n_baies * a.fo

        # diàmetre equivalent aproximat de cada baia: mitjana d'ample i alt de la caixa
        d_px = (xywh[es_baia, 2] + xywh[es_baia, 3]) / 2 if n_baies else np.array([])
        d_mitja_px = float(d_px.mean()) if n_baies else 0.0
        d_mitja_mm = d_mitja_px * a.mm_per_px if a.mm_per_px else None

        img = r.plot(line_width=2, labels=False)
        linies = [f"Baies visibles: {n_baies}   Estimades (x FO {a.fo:g}): {n_est:.0f}"]
        if a.racim >= 0:
            linies[0] += f"   Racims: {n_racims}"
        if d_mitja_mm is not None:
            linies.append(f"Diametre mitja: {d_mitja_mm:.1f} mm")
        escriu_text(img, linies)
        desti = dir_anot / f"{p.stem}_anotada.jpg"
        cv2.imwrite(str(desti), img)
        anotades.append(desti)

        files_csv.append({
            "imatge": p.name,
            "racims": n_racims,
            "baies_visibles": n_baies,
            "fo": a.fo,
            "baies_estimades": round(n_est, 1),
            "diametre_mitja_px": round(d_mitja_px, 1),
            "diametre_mitja_mm": round(d_mitja_mm, 2) if d_mitja_mm is not None else "",
        })
        print(f"{p.name}: {n_racims} racims · {n_baies} baies visibles -> {n_est:.0f} estimades")

    with open(out / "recompte_imatges.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(files_csv[0].keys()))
        w.writeheader()
        w.writerows(files_csv)
    full_de_contactes(anotades, out / "full_de_contactes.jpg")

    total = sum(r["baies_visibles"] for r in files_csv)
    print(f"\n{len(paths)} imatges · {total} baies visibles · {total * a.fo:.0f} estimades amb FO {a.fo:g}")
    print(f"Resultats a {out}/")


def processa_video(model, video, out, a):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()

    sortida = out / f"{Path(video).stem}_seguiment.mp4"
    escriptor, ids, suma, files_csv = None, set(), 0, []
    classes = None if a.totes_classes else [a.baia]

    for i, r in enumerate(model.track(source=str(video), tracker=a.tracker, conf=a.conf,
                                      imgsz=a.imgsz, classes=classes, persist=True,
                                      stream=True, verbose=False)):
        if a.max_frames and i >= a.max_frames:
            break
        n = len(r.boxes) if r.boxes is not None else 0
        suma += n
        if r.boxes is not None and r.boxes.id is not None:
            ids.update(r.boxes.id.int().tolist())

        img = r.plot(line_width=2)
        escriu_text(img, [f"Fotograma {i}   Deteccions ara: {n}",
                          f"Suma per fotograma: {suma}   IDs unics: {len(ids)}"])
        if escriptor is None:
            h, w = img.shape[:2]
            escriptor = cv2.VideoWriter(str(sortida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        escriptor.write(img)
        if i == 0 or i % 15 == 0:
            cv2.imwrite(str(out / "captura_video.jpg"), img)
        files_csv.append({"fotograma": i, "deteccions": n, "suma_acumulada": suma, "ids_unics": len(ids)})

    if escriptor is not None:
        escriptor.release()
        a_h264(sortida)
    with open(out / "seguiment_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fotograma", "deteccions", "suma_acumulada", "ids_unics"])
        w.writeheader()
        w.writerows(files_csv)

    print(f"\nVídeo: {len(files_csv)} fotogrames · seguidor {a.tracker}")
    print(f"Suma per fotograma (compta repetits): {suma}")
    print(f"Baies úniques (IDs): {len(ids)}")
    if ids:
        print(f"Sense seguiment comptaries {suma / len(ids):.1f} vegades més")
    print(f"Vídeo anotat: {sortida}")


def main():
    ap = argparse.ArgumentParser(description="Demo ModelVinya per a TalpTech")
    ap.add_argument("--model", help="pesos del model (per defecte, el primer .pt de models/)")
    ap.add_argument("--images", help="carpeta amb fotos (p. ex. data/fotos)")
    ap.add_argument("--video", help="vídeo (p. ex. data/video/raim.mp4)")
    ap.add_argument("--fo", type=float, default=1.0, help="factor d'oclusió: estimades = visibles x FO")
    ap.add_argument("--mm-per-px", type=float, default=None, help="escala per donar el diàmetre en mm")
    ap.add_argument("--imgsz", type=int, default=1280, help="mida d'entrada (ModelVinya entrena a 1280)")
    ap.add_argument("--conf", type=float, default=0.25, help="llindar de confiança")
    ap.add_argument("--baia", type=int, default=0, help="classe de baia (ModelVinya: 0)")
    ap.add_argument("--racim", type=int, default=1, help="classe de racim (ModelVinya: 1; -1 si no n'hi ha)")
    ap.add_argument("--totes-classes", action="store_true", help="al vídeo, seguir totes les classes")
    ap.add_argument("--tracker", default="botsort.yaml", help="botsort.yaml o bytetrack.yaml")
    ap.add_argument("--max-frames", type=int, default=0, help="limita fotogrames (0 = tots)")
    ap.add_argument("--out", default=None, help="carpeta de sortida")
    a = ap.parse_args()

    if not a.images and not a.video:
        ap.error("Dona'm --images, --video o tots dos")

    model = YOLO(busca_model(a.model))
    print(f"Model carregat · classes: {model.names}")
    if a.racim >= len(model.names):
        a.racim = -1

    if a.images:
        out = Path(a.out or "resultats/fotos")
        out.mkdir(parents=True, exist_ok=True)
        processa_imatges(model, a.images, out, a)
    if a.video:
        nom = Path(a.tracker).stem
        out = Path(a.out or f"resultats/video_{nom}")
        out.mkdir(parents=True, exist_ok=True)
        processa_video(model, a.video, out, a)


if __name__ == "__main__":
    main()
