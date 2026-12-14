# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib", "reportlab"]
# ///
"""Genera les figures i el PDF de l'informe d'oclusió de ModelVinya.

Ús (des de l'arrel del repo):
    uv run docs/informe/build_informe.py            # figures + PDF
    uv run docs/informe/build_informe.py --nomes-pdf

Font única: docs/informe/INFORME.md (també és la nota d'Obsidian).
Les dades del benchmark surten de bench_gpu.json (bench_gpu.py, venv yolo).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
PDF = HERE / "ModelVinya_informe_oclusio.pdf"

# Paleta categòrica per defecte (validada, ordre fix) i tintes de text.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ───────────────────────── simulació geomètrica ─────────────────────────
def make_cluster(n, rng, r=1.0, aspect=1.6, packing=0.40, overlap=0.88):
    """Racim sintètic: n esferes (baies) dins un el·lipsoide (a=b, c=aspect·a).

    Addició seqüencial aleatòria amb una lleugera interpenetració permesa
    (overlap) per imitar baies que es deformen en racims compactes."""
    vol = n * (4 / 3) * np.pi * r**3 / packing
    a = (vol / ((4 / 3) * np.pi * aspect)) ** (1 / 3)
    ax = np.array([a, a, a * aspect]) - r
    pts = np.empty((0, 3))
    tries = 0
    while len(pts) < n and tries < 400_000:
        cand = rng.uniform(-1, 1, size=(256, 3))
        cand = cand[(cand**2).sum(1) <= 1] * ax
        for p in cand:
            tries += 1
            if len(pts) == 0 or np.min(np.linalg.norm(pts - p, axis=1)) >= 2 * r * overlap:
                pts = np.vstack([pts, p])
                if len(pts) >= n:
                    break
    return pts


def visible_ids(pts, r=1.0, angle=0.0, min_frac=0.25, px=0.125):
    """Projecció ortogràfica cap a la càmera (eix -y) després de girar el racim
    'angle' radians al voltant de l'eix vertical. Retorna els índexs de les
    baies amb >= min_frac del disc projectat visible (z-buffer)."""
    c, s = np.cos(angle), np.sin(angle)
    rot = pts @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    x, y, z = rot[:, 0], rot[:, 1], rot[:, 2]
    x0, z0 = x.min() - r - 3 * px, z.min() - r - 3 * px
    W = int((x.max() + r - x0) / px) + 6
    H = int((z.max() + r - z0) / px) + 6
    depth = np.full((H, W), np.inf)
    ident = np.full((H, W), -1)
    full = np.zeros(len(pts))
    k = int(np.ceil(r / px))
    gy, gx = np.mgrid[-k:k + 1, -k:k + 1] * px
    d2 = gx**2 + gy**2
    disk = d2 <= r * r
    surf = np.sqrt(np.clip(r * r - d2, 0, None))
    for i in range(len(pts)):
        ci, cj = int((z[i] - z0) / px), int((x[i] - x0) / px)
        sl = (slice(ci - k, ci + k + 1), slice(cj - k, cj + k + 1))
        dz = np.where(disk, y[i] - surf, np.inf)
        cur = depth[sl]
        win = dz < cur
        cur[win] = dz[win]
        ident[sl][win] = i
        full[i] = disk.sum()
    counts = np.bincount(ident[ident >= 0], minlength=len(pts))
    return set(np.nonzero(counts / full >= min_frac)[0].tolist())


def run_simulation(seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    views = [1, 2, 3, 4, 6, 8]
    for n in range(40, 321, 20):
        for _ in range(4):
            aspect = rng.uniform(1.2, 2.0)
            packing = rng.uniform(0.30, 0.42)
            pts = make_cluster(n, rng, aspect=aspect, packing=packing)
            n_real = len(pts)
            per_view = {}
            for nv in views:
                u = set()
                for v in range(nv):
                    u |= visible_ids(pts, angle=2 * np.pi * v / nv)
                per_view[nv] = len(u)
            rows.append({"n": n_real, "aspect": aspect, "packing": packing,
                         **{f"v{k}": per_view[k] for k in views}})
    return rows, views


def fit_report(nv, nt):
    fo = nt.sum() / nv.sum()
    p = np.polyfit(np.log(nv), np.log(nt), 1)
    lin = np.polyfit(nv, nt, 1)
    pred = {"FO constant": fo * nv,
            "Lineal": np.polyval(lin, nv),
            "Potencial": np.exp(np.polyval(p, np.log(nv)))}
    mae = {k: float(np.mean(np.abs(v - nt))) for k, v in pred.items()}
    mape = {k: float(np.mean(np.abs(v - nt) / nt) * 100) for k, v in pred.items()}
    return {"fo": float(fo), "pow": p.tolist(), "lin": lin.tolist(), "mae": mae, "mape": mape}


# ───────────────────────────── figures ─────────────────────────────
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 46)

    def box(x, y, w, h, title, sub, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="white", ec=col, lw=1.8))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6, color=INK2)

    def arrow(x1, y1, x2, y2, txt=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
        if txt:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.3, txt, ha="center", fontsize=7.2, color=INK2)

    box(1, 30, 17, 11, "Anotador web", "baies (cercles), racims,\nescala, fitxa", C1)
    box(23, 30, 15, 11, "convert", "JSON -> dataset\nYOLO-seg", C1)
    box(43, 30, 15, 11, "train", "YOLO26n-seg\n(GPU local)", C1)
    box(63, 30, 15, 11, "predict", "màscares ->\nN visibles, diàm. mm", C1)
    box(83, 30, 16, 11, "Oclusió", "FO o regressió\n-> N total", C2)
    arrow(18.8, 35.5, 22.6, 35.5)
    arrow(38.8, 35.5, 42.6, 35.5)
    arrow(58.8, 35.5, 62.6, 35.5)
    arrow(78.8, 35.5, 82.6, 35.5)

    box(23, 6, 22, 12, "prelabel", "YOLO (baies) + Qwen local\n(capses racim) + SAM 2.1\n(contorn)", C3)
    box(52, 6, 22, 12, "review", "regles + comparació amb\nmodel + Qwen (opcional)", C3)
    box(80, 6, 19, 12, "Resultats", "prediccions.csv\nbayas.csv, overlays", C4)
    arrow(34, 18.5, 12, 29.5)
    arrow(63, 18.5, 20, 29.8)
    arrow(71, 29.5, 89, 18.5)
    ax.text(1, 1, "Verd: bucle d'etiquetatge assistit (proposta a corregir i incidències tornen a "
            "l'anotador; l'LLM local només pre-etiqueta i revisa)", fontsize=8, color=INK2, style="italic")
    fig.savefig(FIG / "fig1_pipeline.png"); plt.close(fig)


def fig_esquema():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"wspace": 0.05})
    rng = np.random.default_rng(3)
    ax = axs[0]; ax.set_aspect("equal"); ax.set_axis_off()
    ax.set_title("Vista de la càmera: el que es veu", loc="left")
    pts = make_cluster(70, rng, aspect=1.5, packing=0.38)
    vis = visible_ids(pts)
    order = np.argsort(-pts[:, 1])  # del fons cap endavant
    for i in order:
        x, _, z = pts[i]
        if i in vis:
            ax.add_patch(Circle((x, z), 1, fc="#7d4f9a", ec="white", lw=1.2, alpha=0.95))
        else:
            ax.add_patch(Circle((x, z), 1, fc="#d9cde3", ec="white", lw=0.8))
    i = sorted(vis, key=lambda j: pts[j, 1])[-1]
    ax.add_patch(Circle((pts[i, 0], pts[i, 2]), 1, fill=False, ec=C4, lw=2.2, ls="--"))
    lim = np.abs(pts).max() + 1.5
    ax.set_xlim(-lim * 0.8, lim * 0.8); ax.set_ylim(-lim, lim); ax.set_anchor("N")
    cap_l = (f"Fosc: visibles ({len(vis)}). Clar: amagades ({len(pts) - len(vis)}).\n"
             "Discontinu: baia parcialment tapada; el cercle sencer\n(amodal) dona el diàmetre real.")

    ax = axs[1]; ax.set_aspect("equal"); ax.set_axis_off()
    ax.set_title("Vista lateral: per què n'hi ha d'amagades", loc="left", y=1.0)
    for p in pts:
        _, y, z = p
        ax.add_patch(Circle((y, z), 1, fc="#d9cde3", ec="white", lw=0.6))
    for i in vis:
        ax.add_patch(Circle((pts[i, 1], pts[i, 2]), 1, fc="#7d4f9a", ec="white", lw=0.8))
    ylim = np.abs(pts[:, 1]).max() + 1
    ax.annotate("", xy=(-ylim - 0.5, 0), xytext=(-ylim - 6, 0),
                arrowprops=dict(arrowstyle="-|>", color=C1, lw=2))
    ax.text(-ylim - 6, 1.2, "càmera", color=C1, fontsize=9)
    ax.set_xlim(-ylim - 7, ylim + 2); ax.set_ylim(-lim, lim); ax.set_anchor("N")
    fig.text(0.08, 0.02, cap_l, fontsize=7.8, color=INK2, va="top")
    fig.text(0.56, 0.02, "La càmera només veu la meitat frontal del racim:\n"
             "la cara del darrere i l'interior queden amagats.", fontsize=7.8, color=INK2, va="top")
    fig.text(0.01, -0.13, "Racim sintètic generat per la simulació geomètrica d'aquest informe (no és una foto real).",
             fontsize=7.5, color=INK2)
    fig.savefig(FIG / "fig2_esquema_oclusio.png"); plt.close(fig)


def fig_simulacio(rows, views, rep):
    n = np.array([r["n"] for r in rows]); nv = np.array([r["v1"] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.scatter(nv, n, s=22, color=C1, edgecolor="white", lw=0.8, zorder=3, label="racims simulats")
    xs = np.linspace(nv.min(), nv.max(), 100)
    ax.plot(xs, rep["fo"] * xs, color=C2, lw=2, label=f"FO constant (x{rep['fo']:.2f})")
    a, b = rep["pow"]
    ax.plot(xs, np.exp(b) * xs**a, color=C3, lw=2, label=f"potencial (N = {np.exp(b):.2f}·Nv^{a:.2f})")
    ax.set_xlabel("baies visibles en 1 foto (Nv)"); ax.set_ylabel("baies totals reals (N)")
    ax.set_title("Visible vs total (1 vista)", loc="left"); ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    frac = np.array([[r[f"v{k}"] / r["n"] for k in views] for r in rows])
    med = np.median(frac, axis=0) * 100
    lo, hi = np.percentile(frac, 10, axis=0) * 100, np.percentile(frac, 90, axis=0) * 100
    ax.fill_between(views, lo, hi, color=C1, alpha=0.15, lw=0, label="interval 10-90 %")
    ax.plot(views, med, color=C1, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="mediana")
    for v, m in zip(views, med):
        if v in (1, 4, 8):
            ax.annotate(f"{m:.0f} %", (v, m), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, 100); ax.set_xticks(views)
    ax.set_xlabel("nombre de vistes (girant el racim)"); ax.set_ylabel("% de baies vistes almenys un cop")
    ax.set_title("Quantes vistes calen?", loc="left"); ax.legend(fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, "SIMULACIÓ geomètrica (esferes dins un el·lipsoide), no dades reals. "
             "Visible = >=25 % del disc a la vista.", fontsize=7.5, color=INK2)
    fig.savefig(FIG / "fig3_simulacio.png"); plt.close(fig)


def fig_literatura():
    items = [  # (etiqueta, R2, color)
        ("Torres-Lomas 2024 · SAM + regressió lineal\n(per racim)", 0.87, C1),
        ("Liu 2015 · reconstrucció 3D d'1 imatge\n(per racim)", 0.85, C2),
        ("Palacios 2022 · SegNet + SVR + fullatge\n(per cep, camp)", 0.83, C3),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    y = np.arange(len(items))[::-1]
    for yi, (lab, v, c) in zip(y, items):
        ax.scatter([v], [yi], s=70, color=c, edgecolor="white", lw=1.5, zorder=3)
        ax.text(v + 0.012, yi, f"R² = {v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [i[0] for i in items], fontsize=8.5)
    ax.set_xlim(0.7, 1.0); ax.set_ylim(-0.6, len(items) - 0.4); ax.set_xlabel("R² entre baies estimades i reals (valor publicat; eix des de 0,7)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Com estimen les baies totals: precisió publicada", loc="left")
    fig.text(0.01, -0.16, "Datasets, varietats i nivells diferents (racim vs cep): orientatiu, no comparable directament.",
             fontsize=7.5, color=INK2)
    fig.savefig(FIG / "fig4_literatura.png"); plt.close(fig)


def fig_fps(bench):
    items = [
        ("YOLO26n-seg · 640 px", bench["yolo26n-seg_640_fp32"]["fps"], C1),
        ("YOLO26n-seg · 1024 px", bench["yolo26n-seg_1024_fp32"]["fps"], C1),
        ("YOLO26n-seg · 1280 px", bench["yolo26n-seg_1280_fp32"]["fps"], C1),
        ("YOLO26n-seg · 1024 px + ByteTrack", bench["yolo26n-seg_1024_fp16_bytetrack"]["fps"], C2),
        ("SAM 2.1-b · 1 capsa", bench["sam2.1_b_1box"]["fps"], C3),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    y = np.arange(len(items))[::-1]
    ax.barh(y, [i[1] for i in items], color=[i[2] for i in items], height=0.55)
    for yi, (_, v, _) in zip(y, items):
        ax.text(v + 1.2, yi, f"{v:.0f} fps", va="center", fontsize=9, color=INK)
    ax.axvline(30, color=INK2, lw=1, ls="--")
    ax.text(30.8, y.min() - 0.45, "vídeo 30 fps", fontsize=8, color=INK2)
    ax.set_yticks(y, [i[0] for i in items], fontsize=8.8)
    ax.set_xlabel("fotogrames per segon (mediana, incloent pre/postprocés)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Velocitat mesurada a la teva GPU ({bench['gpu']})", loc="left")
    fig.text(0.01, -0.07, "Model preentrenat (COCO) sobre una imatge de prova; amb 150-300 baies per imatge "
             "el postprocés de màscares serà més lent.", fontsize=7.5, color=INK2)
    fig.savefig(FIG / "fig5_fps.png"); plt.close(fig)


def fig_fulla_de_ruta():
    fases = [
        ("0. Validar el que hi ha", 0, 1, C1),
        ("1. Dades amb veritat de camp", 1, 3, C1),
        ("2. Regressió millorada", 2.5, 4, C2),
        ("3. Vídeo multivista + tracking", 3.5, 6, C2),
        ("4. Visibilitat / amodal", 5, 7, C3),
        ("5. App de camp (mòbil)", 6, 9, C3),
        ("6. Pes de baia i racim", 7, 10, C4),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.3))
    y = np.arange(len(fases))[::-1]
    for yi, (lab, a, b, c) in zip(y, fases):
        ax.barh(yi, b - a, left=a, color=c, height=0.55)
        ax.text(a - 0.12, yi, lab, ha="right", va="center", fontsize=8.8, color=INK)
    ax.set_yticks([]); ax.set_xlim(-4.2, 10.3)
    ax.set_xticks(range(0, 11), [f"M{m}" for m in range(0, 11)])
    ax.set_xlabel("mesos aproximats (depèn de la campanya: verema = finestra única a l'any)")
    ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.set_title("Full de ruta per escalar", loc="left")
    fig.savefig(FIG / "fig6_full_de_ruta.png"); plt.close(fig)


# ──────────────────────── Markdown -> PDF ────────────────────────
def md_to_pdf(md_path: Path, out: Path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DV", str(fdir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", str(fdir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DVI", str(fdir / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DVM", str(fdir / "DejaVuSansMono.ttf")))
    from reportlab.lib.fonts import addMapping
    addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DVB"); addMapping("DV", 0, 1, "DVI")
    addMapping("DV", 1, 1, "DVB")

    ink = colors.HexColor(INK); ink2 = colors.HexColor(INK2); acc = colors.HexColor("#7d4f9a")
    st = {
        "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, textColor=ink,
                               spaceAfter=5, alignment=TA_LEFT),
        "h1": ParagraphStyle("h1", fontName="DVB", fontSize=20, leading=25, textColor=acc, spaceAfter=8),
        "h2": ParagraphStyle("h2", fontName="DVB", fontSize=14, leading=18, textColor=acc,
                             spaceBefore=12, spaceAfter=6),
        "h3": ParagraphStyle("h3", fontName="DVB", fontSize=11, leading=14, textColor=ink,
                             spaceBefore=8, spaceAfter=4),
        "cell": ParagraphStyle("cell", fontName="DV", fontSize=8, leading=10.2, textColor=ink),
        "cellh": ParagraphStyle("cellh", fontName="DVB", fontSize=8, leading=10.2, textColor=colors.white),
        "quote": ParagraphStyle("quote", fontName="DV", fontSize=9.4, leading=13.2, textColor=ink,
                                leftIndent=8, borderPadding=6, backColor=colors.HexColor("#f3eef7"),
                                spaceBefore=4, spaceAfter=8),
        "cap": ParagraphStyle("cap", fontName="DVI", fontSize=8, leading=10.5, textColor=ink2, spaceAfter=10),
    }

    def inline(t: str) -> str:
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"`([^`]+)`", r'<font name="DVM" size="8.4">\1</font>', t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
        t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#1b64be">\1</link>', t)
        t = re.sub(r"\[\[([^\]|]+)\|?([^\]]*)\]\]", lambda m: m.group(2) or m.group(1), t)
        t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", t)
        return t

    width = A4[0] - 36 * mm
    story = []
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    if lines and lines[0].strip() == "---":  # frontmatter d'Obsidian
        i = lines.index("---", 1) + 1
    para: list[str] = []

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), st["body"]))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush(); i += 1; continue
        if s.startswith("<!--"):
            while "-->" not in lines[i]:
                i += 1
            i += 1; continue
        if s == "\\pagebreak":
            flush(); story.append(PageBreak()); i += 1; continue
        m = re.match(r"^(#{1,3})\s+(.*)", s)
        if m:
            flush()
            story.append(Paragraph(inline(m.group(2)), st[f"h{len(m.group(1))}"])); i += 1; continue
        m = re.match(r"^!\[(.*?)\]\((.+?)\)", s)
        if m:
            flush()
            p = (md_path.parent / m.group(2)).resolve()
            from reportlab.lib.utils import ImageReader
            iw, ih = ImageReader(str(p)).getSize()
            w = width; h = w * ih / iw
            if h > 105 * mm:
                h = 105 * mm; w = h * iw / ih
            story.append(KeepTogether([Image(str(p), width=w, height=h),
                                       Paragraph(inline(m.group(1)), st["cap"])]))
            i += 1; continue
        if s.startswith(">"):
            flush(); q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(re.sub(r"^>\s?(\[!\w+\]\s*)?", "", lines[i].strip())); i += 1
            story.append(Paragraph(inline(" ".join(x for x in q if x)), st["quote"])); continue
        if s.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = len(rows[0])
            data = [[Paragraph(inline(c), st["cellh" if r == 0 else "cell"]) for c in row[:ncol]]
                    for r, row in enumerate(rows)]
            t = Table(data, colWidths=[width / ncol] * ncol, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), acc),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f3f9")]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story += [t, Spacer(1, 8)]; continue
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", ln):
            flush(); items = []; numbered = bool(re.match(r"^\s*\d+\.", ln))
            while i < len(lines) and re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i]):
                txt = re.sub(r"^(\s*)([-*]|\d+\.)\s+", "", lines[i]); i += 1
                while i < len(lines) and lines[i].startswith("   ") and lines[i].strip() \
                        and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                    txt += " " + lines[i].strip(); i += 1
                items.append(ListItem(Paragraph(inline(txt), st["body"]), leftIndent=12))
            story.append(ListFlowable(items, bulletType="1" if numbered else "bullet",
                                      start="1" if numbered else None, bulletFontName="DV",
                                      bulletFontSize=8 if not numbered else 9.6, leftIndent=14))
            continue
        para.append(s); i += 1
    flush()

    def deco(canv, doc):
        canv.saveState()
        canv.setFont("DV", 7.5); canv.setFillColor(ink2)
        canv.drawString(18 * mm, 10 * mm, "ModelVinya · Informe d'oclusió i escalat")
        canv.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
        canv.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="ModelVinya: oclusió, temps real i escalat", author="ModelVinya")
    doc.build(story, onFirstPage=deco, onLaterPages=deco)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nomes-pdf", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    if not args.nomes_pdf:
        rows, views = run_simulation()
        n = np.array([r["n"] for r in rows], float); nv = np.array([r["v1"] for r in rows], float)
        rep = fit_report(nv, n)
        frac = {k: float(np.median([r[f"v{k}"] / r["n"] for r in rows]) * 100) for k in views}
        json.dump({"rows": rows, "fits": rep, "median_seen_pct": frac},
                  open(HERE / "simulacio.json", "w"), indent=1)
        print("simulació:", json.dumps({"fits": rep, "median_seen_pct": frac}, indent=1))
        fig_pipeline(); fig_esquema(); fig_simulacio(rows, views, rep); fig_literatura()
        fig_fps(json.load(open(HERE / "bench_gpu.json"))); fig_fulla_de_ruta()
    md_to_pdf(HERE / "INFORME.md", PDF)
    print("PDF:", PDF)


if __name__ == "__main__":
    main()
