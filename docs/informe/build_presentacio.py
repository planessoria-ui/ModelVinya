# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib", "reportlab"]
# ///
"""Presentació 'cas d'estudi' de ModelVinya (PDF 16:9).

Ús (des de l'arrel del repo, després de build_informe.py):
    uv run docs/informe/build_presentacio.py
Reutilitza les figures de docs/informe/figures i n'afegeix 4 de noves.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_informe as bi  # noqa: E402  (rcParams, paleta, simulació)
from build_informe import C1, C2, C3, C4, INK, INK2, GRID, FIG, plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

OUT = HERE / "ModelVinya_cas_estudi.pdf"
ACC = "#7d4f9a"


# ───────────────────────── figures noves ─────────────────────────
def ident_map(pts, r=1.0, px=0.06):
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x0, z0 = x.min() - r - 3 * px, z.min() - r - 3 * px
    W = int((x.max() + r - x0) / px) + 6
    H = int((z.max() + r - z0) / px) + 6
    depth = np.full((H, W), np.inf); ident = np.full((H, W), -1)
    k = int(np.ceil(r / px))
    gy, gx = np.mgrid[-k:k + 1, -k:k + 1] * px
    d2 = gx**2 + gy**2; disk = d2 <= r * r
    surf = np.sqrt(np.clip(r * r - d2, 0, None))
    for i in range(len(pts)):
        ci, cj = int((z[i] - z0) / px), int((x[i] - x0) / px)
        sl = (slice(ci - k, ci + k + 1), slice(cj - k, cj + k + 1))
        dz = np.where(disk, y[i] - surf, np.inf)
        cur = depth[sl]; win = dz < cur
        cur[win] = dz[win]; ident[sl][win] = i
    return ident, (x0, z0, px)


def fig_models():
    rng = np.random.default_rng(11)
    pts = bi.make_cluster(55, rng, aspect=1.45, packing=0.38)
    ident, (x0, z0, px) = ident_map(pts)
    vis = bi.visible_ids(pts)
    H, W = ident.shape
    ext = [x0, x0 + W * px, z0, z0 + H * px]
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
    base = np.where(ident >= 0, 0.82, 1.0)
    titles = ["A · Detecció (capses)", "B · Segmentació d'instàncies", "C · Màscara amodal (cercle)"]
    subs = ["YOLO det: on és cada baia.\nCapses solapades quan es toquen.",
            "YOLO-seg: píxels de cada baia.\nSepara baies que es toquen.",
            "Cercle sencer encara que es vegi\na mitges: diàmetre real."]
    cmap = plt.get_cmap("tab20")
    for a, ax in enumerate(axs):
        ax.set_aspect("equal"); ax.set_axis_off()
        ax.set_title(titles[a], loc="left")
        if a == 1:
            rgb = np.ones((H, W, 3))
            m = ident >= 0
            cols = np.array([cmap(i % 20)[:3] for i in range(len(pts))])
            rgb[m] = cols[ident[m]] * 0.85 + 0.15
            hidden = m & ~np.isin(ident, list(vis))
            rgb[hidden] = 0.88
            ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
        else:
            ax.imshow(np.dstack([base] * 3), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
            for i in vis:
                xc, zc = pts[i, 0], pts[i, 2]
                if a == 0:
                    ax.add_patch(Rectangle((xc - 1, zc - 1), 2, 2, fill=False, ec=C1, lw=1.4))
                else:
                    ax.add_patch(Circle((xc, zc), 1, fill=False, ec=C2, lw=1.6))
        ax.text(ext[0], ext[2] - 0.6, subs[a], fontsize=8.5, color=INK2, va="top")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2] - 3.2, ext[3])
    fig.text(0.01, 0.0, "Racim sintètic (simulació). En gris: zones o baies que la càmera no veu.",
             fontsize=7.5, color=INK2)
    fig.savefig(FIG / "fig7_models.png"); plt.close(fig)


def _iou_circles(d, r=1.0):
    if d >= 2 * r:
        return 0.0
    inter = 2 * r * r * np.arccos(d / (2 * r)) - d / 2 * np.sqrt(4 * r * r - d * d)
    return inter / (2 * np.pi * r * r - inter)


def fig_metriques():
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, d in zip(axs, (0.12, 0.6, 1.15)):
        iou = _iou_circles(d)
        ax.set_aspect("equal"); ax.set_axis_off()
        ax.add_patch(Circle((0, 0), 1, fc=C3, alpha=0.25, ec=C3, lw=2))
        ax.add_patch(Circle((d, 0), 1, fill=False, ec=C1, lw=2, ls="--"))
        ax.set_xlim(-1.4, 2.6); ax.set_ylim(-1.5, 1.4)
        ok = iou >= 0.5
        ax.set_title(f"IoU = {iou:.2f}".replace(".", ",") + f"\n{'encert (TP)' if ok else 'error (FP + FN)'}",
                     loc="left", color=INK)
    fig.text(0.01, 0.02, "Verd: baia anotada (veritat). Blau discontinu: predicció. "
             "IoU = àrea intersecció / àrea unió. Llindar habitual: 0,5 (mAP50).",
             fontsize=8, color=INK2)
    fig.savefig(FIG / "fig8_iou.png"); plt.close(fig)


def fig_video(bench):
    fig, ax = plt.subplots(figsize=(11, 2.9))
    ax.set_axis_off(); ax.set_xlim(0, 110); ax.set_ylim(0, 26)
    t_det = bench["yolo26n-seg_1024_fp32"]["ms"]; t_trk = bench["yolo26n-seg_1024_fp16_bytetrack"]["ms"]
    steps = [("Vídeo", "5-10 s girant\nel racim, 30 fps", C4),
             ("Filtre", "desenfocament,\nescala visible", C4),
             ("YOLO26n-seg", f"{t_det:.1f} ms/fotograma\n(1024 px)", C1),
             ("ByteTrack", f"+{t_trk - t_det:.1f} ms\nID per baia", C2),
             ("Baies úniques", "diàmetre = mediana\nfotogrames visibles", C2),
             ("Regressió", "multivista ->\nN total, calibre", C3)]
    w, g = 15.5, 2.6
    for k, (t, s, c) in enumerate(steps):
        x = 1 + k * (w + g)
        ax.add_patch(FancyBboxPatch((x, 6), w, 14, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="white", ec=c, lw=1.8))
        ax.text(x + w / 2, 15.5, t, ha="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, 10, s, ha="center", va="center", fontsize=7.8, color=INK2)
        if k < len(steps) - 1:
            ax.annotate("", xy=(x + w + g - 0.2, 13), xytext=(x + w + 0.2, 13),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(1, 1.5, f"Temps mesurat a la GPU local: {t_trk:.1f} ms per fotograma amb seguiment "
            f"= {1000 / t_trk:.0f} fps (> 30 fps del vídeo). SAM i Qwen queden fora del bucle en temps real.",
            fontsize=8, color=INK2)
    fig.savefig(FIG / "fig9_video.png"); plt.close(fig)


def fig_evolucio():
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
    cols = [
        ("v1 · Colab (fet)", C1, ["YOLO de detecció (capses)", "Autoetiquetatge amb SAM 3",
                                  "Detector de safata (OpenCV)", "ONNX al navegador (infer.js)",
                                  "Regressió d'oclusió", "Guia de captura"]),
        ("v2 · Local VS Code (fet)", C2, ["YOLO26n-seg (màscares)", "Qwen local + SAM 2.1 (pre-etiquetatge)",
                                          "Revisió automàtica (review)", "Diversos racims per foto",
                                          "Diàmetre per baia (bayas.csv)", "113 + 7 tests"]),
        ("v3 · Proposta (per decidir)", C3, ["Detecció automàtica a l'anotador", "Confiança, IoU, mAP per foto",
                                             "Seguiment d'experiments (MAE, RMSE)", "Dades de tots els estadis",
                                             "Vídeo multivista", "Integració contínua a GitHub"]),
    ]
    for k, (t, c, items) in enumerate(cols):
        x = 2 + k * 33
        ax.add_patch(FancyBboxPatch((x, 2), 29, 33, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc="white", ec=c, lw=2, ls="-" if k < 2 else "--"))
        ax.text(x + 1.5, 31.5, t, fontsize=10.5, fontweight="bold", color=INK)
        for j, it in enumerate(items):
            ax.add_patch(Circle((x + 2.4, 26.8 - j * 4.2), 0.55, color=c))
            ax.text(x + 4, 26.8 - j * 4.2, it, va="center", fontsize=8.6, color=INK)
        if k < 2:
            ax.annotate("", xy=(x + 32.6, 18), xytext=(x + 29.6, 18),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
    fig.savefig(FIG / "fig10_evolucio.png"); plt.close(fig)


# ───────────────────────── diapositives ─────────────────────────
def build_deck(bench, sim):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Frame, Paragraph, Table, TableStyle
    from reportlab.lib.fonts import addMapping
    import matplotlib

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for n, f in (("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf"),
                 ("DVI", "DejaVuSans-Oblique.ttf"), ("DVM", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(n, str(fdir / f)))
    addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DVB"); addMapping("DV", 0, 1, "DVI")
    addMapping("DV", 1, 1, "DVB")

    W, H = 960, 540
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    c.setTitle("ModelVinya · Cas d'estudi tècnic"); c.setAuthor("ModelVinya")
    acc = colors.HexColor(ACC); ink = colors.HexColor(INK); ink2 = colors.HexColor(INK2)
    sty = ParagraphStyle("b", fontName="DV", fontSize=14.5, leading=21, textColor=ink, spaceAfter=7,
                         bulletFontName="DV", bulletIndent=0, leftIndent=14)
    small = ParagraphStyle("s", parent=sty, fontSize=10.5, leading=14, spaceAfter=4)
    cell = ParagraphStyle("c", fontName="DV", fontSize=9.5, leading=12, textColor=ink)
    cellh = ParagraphStyle("ch", parent=cell, fontName="DVB", textColor=colors.white)
    state = {"n": 0}

    def new(title, kicker=""):
        if state["n"]:
            c.showPage()
        state["n"] += 1
        c.setFillColor(acc); c.rect(0, H - 6, W, 6, stroke=0, fill=1)
        if kicker:
            c.setFont("DVB", 10); c.setFillColor(colors.HexColor(C2)); c.drawString(48, H - 38, kicker.upper())
        c.setFont("DVB", 24); c.setFillColor(ink); c.drawString(48, H - 66, title)
        c.setFont("DV", 8.5); c.setFillColor(ink2)
        c.drawString(48, 20, "ModelVinya · Cas d'estudi tècnic · v2 · desembre 2026")
        c.drawRightString(W - 48, 20, str(state["n"]))

    def bullets(items, x, y, w, h, st=sty):
        f = Frame(x, y, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        f.addFromList([Paragraph(t, st, bulletText="•") for t in items], c)

    def img(name, x, y, w, h):
        p = FIG / name; iw, ih = ImageReader(str(p)).getSize()
        s = min(w / iw, h / ih); dw, dh = iw * s, ih * s
        c.drawImage(str(p), x + (w - dw) / 2, y + (h - dh) / 2, dw, dh, mask="auto")

    def table(rows, x, ytop, widths):
        data = [[Paragraph(v, cellh if r == 0 else cell) for v in row] for r, row in enumerate(rows)]
        t = Table(data, colWidths=widths)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), acc),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f3f9")]),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        _, th = t.wrapOn(c, sum(widths), 1000); t.drawOn(c, x, ytop - th)

    def kpi(x, y, w, h, value, label, col):
        c.setFillColor(colors.HexColor("#f6f3f9")); c.roundRect(x, y, w, h, 10, stroke=0, fill=1)
        c.setFillColor(colors.HexColor(col)); c.rect(x, y + 10, 5, h - 20, stroke=0, fill=1)
        c.setFillColor(ink); c.setFont("DVB", 30); c.drawString(x + 22, y + h - 50, value)
        f = Frame(x + 22, y + 8, w - 34, h - 66, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        f.addFromList([Paragraph(label, ParagraphStyle("k", fontName="DV", fontSize=10.5, leading=13.5,
                                                       textColor=ink2))], c)

    def cm(v, d=1):
        return f"{v:.{d}f}".replace(".", ",")

    seen = sim["median_seen_pct"]; mape = sim["fits"]["mape"]
    fps = bench["yolo26n-seg_1024_fp32"]["fps"]; fps_t = bench["yolo26n-seg_1024_fp16_bytetrack"]["fps"]

    # 1 · portada
    state["n"] += 1
    c.setFillColor(acc); c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("DVB", 44); c.drawString(60, 330, "ModelVinya")
    c.setFont("DV", 22); c.drawString(60, 290, "Recompte i calibre de baies de raïm amb visió artificial")
    c.setFont("DV", 14); c.drawString(60, 250, "Cas d'estudi tècnic: detecció, segmentació i correcció d'oclusió")
    c.setFont("DV", 11); c.drawString(60, 80, "Versió 2 · desembre 2026 · document intern de projecte")
    c.drawString(60, 62, "Format inspirat en casos d'R+D europeus en viticultura de precisió (p. ex. VitiGEOSS).")

    new("Resum executiu", "en una pàgina")
    kpi(48, 300, 270, 150, f"{fps:.0f} fps", "YOLO26n-seg a 1024 px a la GPU local (mesurat). "
        f"Amb seguiment de baies: {fps_t:.0f} fps.", C1)
    kpi(345, 300, 270, 150, f"{seen['1']:.0f}% → {seen['4']:.0f}%", "Baies vistes amb 1 foto vs 4 vistes "
        "del mateix racim (simulació geomètrica).", C2)
    kpi(642, 300, 270, 150, "113 + 7", "Tests automàtics (Python + JS) en verd. Tot reproduïble "
        "des de VS Code.", C3)
    bullets([
        "<b>Repte:</b> comptar les baies per racim i mesurar-ne el calibre sense destruir el racim; "
        "una foto no veu més de la meitat de les baies.",
        "<b>Solució:</b> anotador web + YOLO26n-seg local + correcció d'oclusió per regressió; "
        "Qwen i SAM locals ajuden a etiquetar (no entrenen).",
        f"<b>Troballa:</b> un factor d'oclusió constant té gairebé el doble d'error (MAPE {mape['FO constant']:.0f}%) "
        f"que un model que té en compte la mida del racim ({mape['Potencial']:.0f}%) (simulació).",
        "<b>Maduresa:</b> TRL 3–4 (prova de concepte validada amb dades sintètiques). "
        "<b>Següent:</b> dades reals de tots els estadis (TRL 5).",
    ], 48, 40, 864, 245)

    new("Context i repte", "per què comptar baies")
    bullets([
        "La collita es descompon en <b>racims per cep × baies per racim × pes de baia</b>; "
        "el nombre de baies és el component que més varia i el que costa més de mesurar.",
        "Avui: recompte manual i destructiu d'una mostra, lent i amb poca representativitat.",
        "Objectiu: a partir d'una foto (o un vídeo curt) del racim, obtenir el <b>nombre total de baies</b>, "
        "el <b>diàmetre de cada baia en mm</b> i, més endavant, el <b>pes</b>.",
        "Dificultat principal: l'<b>oclusió</b>. La càmera només veu la cara frontal, les baies es tapen entre elles "
        "i, al camp, les fulles tapen racims.",
    ], 48, 345, 864, 120, small)
    img("fig2_esquema_oclusio.png", 48, 36, 864, 300)

    new("Arquitectura del sistema", "visió general")
    img("fig1_pipeline.png", 48, 60, 864, 400)

    new("Evolució del projecte", "de Colab a local i propera versió")
    img("fig10_evolucio.png", 48, 70, 864, 390)

    new("Pas 1 · Captura i anotació", "dades de qualitat primer")
    bullets([
        "<b>Protocol de captura (\"regla d'or\"):</b> un racim sol, fons uniforme, referència d'escala al mateix pla, "
        "llum difusa, càmera perpendicular.",
        "<b>Anotador web</b> (GitHub Pages o local): baia = cercle (cx, cy, r); racim = polígon; "
        "diversos racims per foto; línia d'escala → mm/px.",
        "<b>Fitxa del racim:</b> varietat, fase fenològica, tractament, vigor, orientació, sistema de conducció.",
        "<b>Veritat de camp:</b> baies totals reals, diàmetre real i pes de baia i de racim, la base per calibrar l'oclusió.",
        "<b>Format obert:</b> JSON de projecte + CSV d'entrenament (s'obre a Excel).",
    ], 48, 60, 864, 400)

    new("Pas 2 · Models: detecció vs segmentació", "què veu cada model")
    img("fig7_models.png", 48, 210, 864, 250)
    table([["Model", "Tipus", "Rol a ModelVinya", "Velocitat (GPU local)"],
           ["YOLO (v1)", "Detecció (capses)", "Primera versió; ONNX al navegador", "—"],
           ["YOLO26n-seg", "Segmentació d'instàncies, sense NMS", "Comptar i mesurar baies",
            f"{fps:.0f} fps a 1024 px"],
           ["SAM 2.1-b", "Segmentació a partir d'una indicació (capsa)", "Contorn del racim (pre-etiquetatge)",
            f"{cm(bench['sam2.1_b_1box']['fps'])} fps"],
           ["Qwen3.5-4B (Ollama)", "Model de llenguatge amb visió", "Proposa capses de racim i revisa baies dubtoses",
            "segons/imatge"],
           ["ByteTrack", "Seguiment entre fotogrames", "Baies úniques en vídeo (proposta)", f"{fps_t:.0f} fps amb YOLO"]],
          48, 200, [150, 230, 300, 184])

    new("Pas 3 · Pre-etiquetatge assistit", "una persona revisa, la màquina proposa")
    bullets([
        "<b>prelabel:</b> el YOLO entrenat proposa les baies; <b>Qwen local</b> proposa la capsa de cada racim; "
        "<b>SAM 2.1</b> en converteix la capsa en contorn. Si Qwen falla, s'utilitza el racim del YOLO.",
        "La sortida és un JSON que s'obre a l'anotador: <b>només cal corregir</b>, no dibuixar des de zero.",
        "<b>review:</b> regles (duplicats, radis anòmals, baies fora del racim), comparació amb el model "
        "i, opcionalment, Qwen mira els retalls dubtosos. Genera un informe HTML i CSV.",
        "<b>Límit important:</b> Qwen <b>no entrena</b> el YOLO. Ajuda a fer etiquetes millors i més ràpid, "
        "però l'entrenament el fa el YOLO a la GPU local.",
        "Pendent: calibrar <font name='DVM'>coord_mode</font> de Qwen amb fotos reals i arreglar l'error de review "
        "que amaga fotos saltades.",
    ], 48, 60, 864, 400)

    new("Pas 4 · Entrenament i mètriques", "com sabem si el model és bo")
    img("fig8_iou.png", 48, 300, 520, 170)
    table([["Mètrica", "Què mesura"],
           ["Precisió", "De les baies que el model troba, quantes són reals"],
           ["Exhaustivitat (recall)", "De les baies reals, quantes troba el model"],
           ["mAP50 / mAP50-95", "Qualitat global amb IoU ≥ 0,5 / mitjana d'IoU 0,5–0,95"],
           ["MAE / RMSE", "Error mitjà del recompte en baies (RMSE penalitza més els errors grans)"],
           ["MAPE", "Error en % (comparable entre racims grans i petits)"]],
          590, 470, [130, 192])
    bullets([
        "Configuració: <font name='DVM'>imgsz 1024 · epochs 150 · patience 30 · batch auto</font>; "
        "es desa el millor model (<font name='DVM'>best.pt</font>).",
        "Per evitar el sobreajust: dividir les dades <b>per parcel·la, data o varietat</b> (mai per foto), "
        "fer augmentació de llum i color, aturada primerenca i un conjunt de prova congelat.",
        "Encara no hi ha mètriques reals: la prova d'1 època s'ha fet amb dades sintètiques.",
    ], 48, 40, 520, 250, small)

    new("Pas 5 · Predicció i mesura", "de la màscara al mil·límetre")
    bullets([
        "Cada màscara → <b>cercle mínim que la conté</b> (robust si la baia està mig tapada) → diàmetre en px "
        "× escala (mm/px) = <b>diàmetre en mm</b>.",
        "<b>prediccions.csv:</b> per foto, baies visibles, baies totals estimades, diàmetre mitjà, àrea del racim i error.",
        "<b>bayas.csv:</b> una fila per baia (posició, diàmetre en px i mm, confiança), "
        "la base per a les distribucions de calibre.",
        "<b>Imatges de previsualització (overlays):</b> cada predicció dibuixada sobre la foto per revisar-la visualment.",
        "Les fotos del mòbil es giren segons l'EXIF, igual que al navegador.",
    ], 48, 60, 864, 400)

    new("Pas 6 · Correcció d'oclusió", "el problema central")
    img("fig3_simulacio.png", 48, 150, 600, 300)
    bullets([
        f"<b>FO constant:</b> MAPE {cm(mape['FO constant'])}%",
        f"<b>Lineal:</b> MAPE {cm(mape['Lineal'])}%",
        f"<b>Potencial:</b> MAPE {cm(mape['Potencial'])}%",
        "Les visibles creixen amb la superfície i les totals amb el volum, i per això el factor fix falla.",
        "La segona vista és la que aporta més: el 44% de baies vistes passa al 77%.",
    ], 665, 150, 250, 300, small)
    bullets(["Simulació geomètrica de 60 racims (no són dades reals). Amb dades reals: el model s'escull "
             "per validació creuada agrupada."], 48, 60, 864, 70, small)

    new("Què diu la literatura", "estat de l'art verificat")
    img("fig4_literatura.png", 48, 270, 520, 190)
    table([["Enfocament", "Referència", "Temps real"],
           ["Regressió visible → total", "Torres-Lomas 2024; Palacios 2022", "Sí"],
           ["3D a partir d'1 foto", "Liu 2015; 3DBunch 2020", "Gairebé"],
           ["Vídeo + seguiment", "Santos 2020; Shen 2023 (50 fps)", "Sí"],
           ["Amodal + % visible", "Gené-Mola 2023; Kim 2025", "Sí"],
           ["Generativa", "Kierdorf 2022; pix2gestalt 2024", "No"],
           ["Profunditat", "Parr 2023; Devanna 2025", "Parcial"]],
          590, 470, [120, 150, 52])
    bullets(["Referències completes a l'informe tècnic (INFORME.md / PDF A4)."], 48, 230, 520, 30, small)

    new("Temps real amb vídeo", "proposta d'arquitectura")
    img("fig5_fps.png", 48, 250, 520, 210)
    img("fig9_video.png", 48, 60, 864, 180)
    bullets([
        "El YOLO amb seguiment va més ràpid que el vídeo de 30 fps.",
        "Risc: baies idèntiques → canvis d'identificador. Mitigació: gir lent i restriccions de posició i radi.",
        "La velocitat al mòbil encara no s'ha mesurat.",
    ], 590, 260, 325, 200, small)

    new("Qualitat i validació", "com evitem errors")
    table([["Control", "Estat"],
           ["Tests automàtics (pytest + node)", "113 + 7 en verd"],
           ["Revisió per tasca + revisió final de la branca", "Feta; 1 error obert (review)"],
           ["Fotos corruptes, EXIF, CSV d'Excel (accents, ;)", "Coberts amb tests"],
           ["Proves de principi a fi amb GPU i Qwen reals", "Fetes amb dades sintètiques"],
           ["Proves amb fotos reals i al navegador", "Pendents (fase 0)"]],
          48, 470, [520, 344])
    bullets(["Transparència: tot el que no s'ha provat amb dades reals es marca com a pendent.",
             "Cada canvi passa els tests abans d'entrar a la branca; les branques no es publiquen fins que l'usuari ho valida."],
            48, 180, 864, 110)

    new("Full de ruta i maduresa (TRL)", "pas a pas per escalar")
    img("fig6_full_de_ruta.png", 48, 150, 560, 310)
    table([["TRL", "Fita"],
           ["3–4 (ara)", "Prova de concepte local, dades sintètiques"],
           ["5", "Validat amb fotos reals de tots els estadis"],
           ["6", "Vídeo multivista i app al camp"],
           ["7", "Previsió de collita en finques pilot"]],
          625, 460, [80, 210])
    bullets(["Cada fase té un criteri mesurable per passar a la següent (informe, secció 7)."], 48, 60, 864, 70, small)

    new("Riscos i mitigacions", "")
    table([["Risc", "Impacte", "Mitigació"],
           ["Poques dades de veritat de camp", "Correcció d'oclusió poc fiable", "Campanya planificada amb recompte destructiu"],
           ["Sobreajust a una varietat o finca", "Falla en finques noves", "Divisió per grups i prova congelada"],
           ["Canvi d'aspecte entre estadis", "Baixa la detecció al quallat o la verema", "Fotos de tots els estadis; mètriques per estadi"],
           ["Qwen local desplaçat o lent", "Pre-etiquetatge erroni", "Calibrar coord_mode; la persona sempre revisa"],
           ["Error del model al mòbil (ONNX)", "No funciona al camp", "Exportar i mesurar abans de la fase 5"],
           ["Finestra de verema única", "Retard d'un any", "Planificar les captures amb antelació"]],
          48, 470, [260, 260, 344])

    new("Referències principals", "")
    bullets([
        "Torres-Lomas E. et al. (2024) Plant Phenomics: SAM per a l'arquitectura del racim i les baies.",
        "Palacios F. et al. (2022) Biosystems Engineering: baies reals per cep amb SegNet i SVR.",
        "Aquino A. et al. (2018) Comput. Electron. Agric. 148: vitisBerry.",
        "Liu S. et al. (2020) IEEE Access 8: 3DBunch.",
        "Gené-Mola J. et al. (2023) Comput. Electron. Agric. 209: segmentació amodal per al calibre.",
        "Kierdorf J. et al. (2022) Frontiers in AI: \"Behind the leaves\" (cGAN).",
        "Santos T. T. et al. (2020) Comput. Electron. Agric. 170: WGISD, seguiment i associació 3D.",
        "Shen L. et al. (2023) Comput. Electron. Agric.: seguiment de racims en temps real amb YOLOv5s.",
        "Zabawa L. et al. (2020) ISPRS J. 164: recompte de baies per segmentació.",
        "Parr B. et al. (2023), Devanna R. P. et al. (2025), Lanza B. et al. (2024): profunditat i volum.",
    ], 48, 50, 864, 410, small)
    c.save()


def main():
    bench = json.load(open(HERE / "bench_gpu.json"))
    sim = json.load(open(HERE / "simulacio.json"))
    fig_models(); fig_metriques(); fig_video(bench); fig_evolucio()
    build_deck(bench, sim)
    print("PDF:", OUT)


if __name__ == "__main__":
    main()
