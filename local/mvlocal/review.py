"""Annotation review: rule checks, comparison with model predictions, Qwen verification, report."""
import csv
import html
import math
from pathlib import Path

from .project import get_racimos

TIPOS = ["fora_racim", "duplicada", "radi_anomal", "sense_escala", "sense_racim",
         "diferencia_comptatge", "possible_oblit", "sense_prediccio"]
BASE_FIELDS = ["nombre", "tipo", "baya_idx", "cx", "cy", "r", "detall"]
EXTRA_FIELDS = ["es_baya", "motiu"]
THUMB_PX = 96


def _issue(nombre, tipo, detall, idx=None, b=None):
    return {"nombre": nombre, "tipo": tipo, "baya_idx": idx,
            "cx": b["cx"] if b else None, "cy": b["cy"] if b else None,
            "r": b["r"] if b else None, "detall": detall}


def _valid_racimos(img):
    return [r["puntos"] for r in get_racimos(img) if len(r.get("puntos") or []) >= 3]


def _point_in_polygon(x, y, pts):
    """Ray casting (same rule as js/racimos.js)."""
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _overlap_ratio(a, b):
    """Circle-circle intersection area / area of the smaller circle."""
    r1, r2 = a["r"], b["r"]
    small = min(r1, r2)
    if small <= 0:
        return 0.0
    d = math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    c1 = (d * d + r1 * r1 - r2 * r2) / (2 * d * r1)
    c2 = (d * d + r2 * r2 - r1 * r1) / (2 * d * r2)
    area = (r1 * r1 * math.acos(max(-1.0, min(1.0, c1)))
            + r2 * r2 * math.acos(max(-1.0, min(1.0, c2)))
            - 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2)
                                  * (d - r1 + r2) * (d + r1 + r2))))
    return area / (math.pi * small * small)


def check_rules(img: dict, cfg: dict) -> list[dict]:
    rc = cfg["review"]
    name = img.get("nombre", "")
    bayas = img.get("bayas") or []
    polys = _valid_racimos(img)
    out = []
    if not polys:
        out.append(_issue(name, "sense_racim", "cap racim valid (>=3 punts)"))
    else:
        for i, b in enumerate(bayas):
            if not any(_point_in_polygon(b["cx"], b["cy"], p) for p in polys):
                out.append(_issue(name, "fora_racim", "centre fora de tots els racims", i, b))
    for j in range(1, len(bayas)):
        for i in range(j):
            ov = _overlap_ratio(bayas[i], bayas[j])
            if ov > rc["dup_overlap"]:
                out.append(_issue(name, "duplicada",
                                  f"solapament {ov:.2f} amb la baya {i}", j, bayas[j]))
                break
    if len(bayas) >= 5:
        rs = [b["r"] for b in bayas]
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        if std > 0:
            for i, b in enumerate(bayas):
                if abs(b["r"] - mean) > rc["radius_sigma"] * std:
                    out.append(_issue(name, "radi_anomal",
                                      f"r={b['r']:.1f} (mitjana {mean:.1f}, sigma {std:.1f})", i, b))
    if not img.get("escala_mm_px"):
        out.append(_issue(name, "sense_escala", "falta escala mm/px"))
    return out


def compare_with_model(img: dict, preds: list[dict], cfg: dict) -> list[dict]:
    rc = cfg["review"]
    name = img.get("nombre", "")
    bayas = img.get("bayas") or []
    pairs = []
    for i, b in enumerate(bayas):
        for j, p in enumerate(preds):
            d = math.hypot(b["cx"] - p["cx"], b["cy"] - p["cy"])
            if d < max(b["r"], p["r"]):
                pairs.append((d, i, j))
    pairs.sort()
    used_a, used_p = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_p:
            used_a.add(i)
            used_p.add(j)
    out = []
    n_ann, n_pred = len(bayas), len(preds)
    if abs(n_pred - n_ann) / max(n_ann, 1) > rc["count_tol"]:
        out.append(_issue(name, "diferencia_comptatge",
                          f"anotades {n_ann}, model {n_pred}"))
    for j, p in enumerate(preds):
        if j not in used_p and p.get("conf", 0) >= rc["conf_high"]:
            out.append(dict(_issue(name, "possible_oblit",
                                   f"el model veu una baya (conf {p['conf']:.2f}) sense anotar", None, p)))
    for i, b in enumerate(bayas):
        if i not in used_a:
            out.append(_issue(name, "sense_prediccio", "el model no prediu cap baya aqui", i, b))
    return out


def qwen_verify(issues: list[dict], img, qwen, max_crops: int) -> list[dict]:
    """Return copies of issues; the first max_crops located ones get es_baya/motiu."""
    out = []
    calls = 0
    w, h = img.size
    for iss in issues:
        iss = dict(iss)
        if (calls < max_crops and iss.get("cx") is not None
                and iss.get("cy") is not None and iss.get("r") is not None):
            half = 2 * iss["r"]
            box = (max(0, int(iss["cx"] - half)), max(0, int(iss["cy"] - half)),
                   min(w, int(math.ceil(iss["cx"] + half))), min(h, int(math.ceil(iss["cy"] + half))))
            if box[2] <= box[0] or box[3] <= box[1]:  # centre far outside the image
                iss["es_baya"], iss["motiu"] = None, "fora de la imatge"
            else:
                calls += 1
                try:
                    res = qwen.is_berry(img.crop(box))
                    iss["es_baya"], iss["motiu"] = res["es_baya"], res["motiu"]
                except Exception:  # QwenError or anything odd: never abort the review
                    iss["es_baya"], iss["motiu"] = None, "error"
        out.append(iss)
    return out


def _fmt(v):
    if v is None:
        return ""
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def write_report(issues: list[dict], out_dir: Path, thumbs: dict[int, str] | None = None):
    """Write report.csv and report.html; thumbs maps issue index to a base64 JPEG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = BASE_FIELDS + EXTRA_FIELDS
    csv_p, html_p = out_dir / "report.csv", out_dir / "report.html"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        wr.writeheader()
        for iss in issues:
            wr.writerow({k: ("" if iss.get(k) is None else iss[k]) for k in fields})

    esc = lambda v: html.escape(_fmt(v))
    thumbs = thumbs or {}
    order = sorted(range(len(issues)), key=lambda i: (issues[i]["tipo"], i))
    counts = {}
    for iss in issues:
        counts[iss["tipo"]] = counts.get(iss["tipo"], 0) + 1
    nav = " | ".join(f'<a href="#t-{html.escape(t)}">{html.escape(t)} ({n})</a>'
                     for t, n in sorted(counts.items()))
    rows, seen = [], set()
    for i in order:
        iss = issues[i]
        anchor = ""
        if iss["tipo"] not in seen:
            seen.add(iss["tipo"])
            anchor = f' id="t-{html.escape(iss["tipo"])}"'
        th = ""
        if i in thumbs:
            src = thumbs[i] if thumbs[i].startswith("data:") else "data:image/jpeg;base64," + thumbs[i]
            th = f'<img src="{html.escape(src)}" width="{THUMB_PX}" height="{THUMB_PX}">'
        cells = "".join(f"<td>{esc(iss.get(k))}</td>" for k in fields)
        rows.append(f"<tr{anchor}><td>{th}</td>{cells}</tr>")
    head = "".join(f"<th>{html.escape(k)}</th>" for k in ["thumb"] + fields)
    html_p.write_text(
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>Revisio</title>"
        "<style>body{font-family:sans-serif}td,th{border:1px solid #ccc;padding:2px 6px}"
        "table{border-collapse:collapse}</style></head><body>"
        f"<h1>Revisio d'anotacions</h1><p>{len(issues)} incidencies. {nav}</p>"
        f"<table><tr>{head}</tr>{''.join(rows)}</table></body></html>", encoding="utf-8")
    return csv_p, html_p
