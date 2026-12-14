# ModelVinya local — YOLO26n-seg + pre-etiquetatge i revisió amb Qwen (disseny)

Data: 2026-12-14 · Estat: aprovat

## 1. Intenció i per què

Portar el pipeline de ModelVinya (fins ara Colab + web) a **local, des de VS Code**, al PC de l'usuari
(WSL2, RTX 5060 8 GB), per:

- entrenar i predir sense dependre de Colab;
- passar de capses/cercles a **segmentació d'instàncies (YOLO26n-seg)**, que separa millor baies que es
  toquen o se solapen i dona un contorn per mesurar el diàmetre;
- fer servir un **model de visió local (Qwen3.5 via Ollama)** per **pre-etiquetar** fotos noves i
  **revisar** anotacions, i així reduir les hores d'etiquetatge manual.

Èxit = l'usuari, des de VS Code, pot: convertir les seves anotacions → entrenar → predir (comptatge,
diàmetre mm, total corregit per oclusió) → pre-etiquetar fotos noves → corregir-les a l'anotador web →
reentrenar. Tot en local.

## 2. Objectius / no-objectius / anti-objectius

**Objectius**
- G1. Convertir projectes JSON de l'anotador a dataset YOLO-seg (2 classes: 0 baya, 1 racim).
- G2. Entrenar `yolo26n-seg` en local amb paràmetres que caben a 8 GB.
- G3. Predir: baies visibles, diàmetre (mm) per baia, N_total estimat (regressió d'oclusió), CSV.
- G4. Pre-etiquetar fotos noves i generar un JSON de projecte que s'obre directament a l'anotador web.
- G5. Revisar anotacions: llistat d'imatges/baies sospitoses, amb confirmació visual de Qwen.
- G6. Executable des de VS Code (tasques + notebooks) amb una sola ordre per pas.

**No-objectius**
- No "entrenar YOLO amb un LLM": Qwen no entrena res; només proposa i revisa etiquetes.
- No segmentació amodal ni reconstrucció 3D (les baies amagades segueixen sent cosa de la regressió).
- No fine-tuning de Qwen en aquesta fase.
- No canviar el desplegament web (GitHub Pages) ni `infer.js` en aquesta fase.

**Anti-objectius** (seria un fracàs encara que "funcioni")
- Que el pre-etiquetatge generi més feina de correcció que etiquetar a mà.
- Trencar la compatibilitat amb els projectes JSON i el flux Colab existents.
- Un entorn fràgil: no s'ha de reinstal·lar torch (el venv actual ja funciona amb la RTX 5060).

## 3. Restriccions

- Maquinari: RTX 5060 Laptop 8 GB VRAM, 15 GB RAM, WSL2. Qwen (≈3,3 GB) i l'entrenament **no** s'executen
  alhora.
- Entorn existent: venv `/home/paupl/projectes/yolo` (Python 3.12, ultralytics 8.4.234, torch 2.15 cu132,
  CUDA OK). Es reutilitza; només s'hi afegeixen paquets lleugers.
- Ollama ja instal·lat amb `qwen3.5:4b` (capacitat de visió confirmada).
- Format de projecte de l'anotador (`js/state.js`): per imatge `bayas:[{cx,cy,r}]` (px),
  `racimo:{puntos:[[x,y],…]}|null` (**un sol racim per imatge**), `escala_mm_px`, `ficha`, `verdad`,
  `dataURL` opcional.
- Les fotos de camp tenen diversos racims (regla d'or de `GUIA_ESCALAT.md`) → vegeu §7, decisió D1.

## 4. Enfocaments considerats

| Enfocament | Pros | Contres |
|---|---|---|
| **A. Scripts Python + CLI dins el repo, llançats amb tasques de VS Code (triat)** | Reproduïble, testejable, reutilitza el venv; notebooks opcionals al damunt | Cal mantenir un petit paquet Python |
| B. Només notebooks locals (port dels de Colab) | Familiar per a l'usuari | Difícil de testejar i reutilitzar; duplicació |
| C. App web amb backend (FastAPI) que crida YOLO i Qwen | Tot des del navegador | Molt més complex; no aporta res ara |

Pre-etiquetatge: **Qwen localitza racims (caixes) + SAM (via ultralytics) en fa el polígon + el model
YOLO-seg propi detecta baies**. Qwen sol no és fiable per localitzar centenars de baies petites; SAM 3
local a 8 GB és viable però fràgil (dependències), per això SAM 2.1 via ultralytics.

## 5. Disseny

### 5.1 Estructura
```
ModelVinya/
  local/
    mvlocal/            # paquet Python
      __init__.py
      __main__.py       # CLI: python -m mvlocal <ordre>
      project.py        # llegir/escriure JSON de l'anotador
      convert.py        # JSON → dataset YOLO-seg
      train.py
      predict.py        # comptatge, diàmetre, oclusió
      occlusion.py      # ajust i aplicació (factor simple vs lineal)
      qwen.py           # client Ollama (HTTP localhost:11434)
      prelabel.py
      review.py
    tests/              # pytest
    config.yaml         # rutes i hiperparàmetres
    requirements.txt    # extres: pyyaml, pytest, requests
    data/               # (gitignored) projectes, fotos, datasets, runs
  .vscode/tasks.json    # una tasca per ordre
  notebooks/local_demo.ipynb  # opcional, per veure resultats
```

### 5.2 Ordres
1. `convert --project p1.json [p2.json …] [--images DIR]` → `data/dataset/` (images/, labels/, train/val 80/20
   per imatge, `data.yaml`, nc=2).
   - Baya: cercle → polígon de 24 vèrtexs, normalitzat i retallat a [0,1].
   - Racim: polígon existent.
   - Imatges: de `dataURL` si n'hi ha; si no, buscades per `nombre` a `--images`.
   - Imatges sense cap anotació s'ometen (avís).
2. `train` → `yolo26n-seg.pt` preentrenat, `imgsz=1024`, `batch=-1` (auto per VRAM), `epochs=150`,
   `patience=30`; sortida a `data/runs/`. Copia `best.pt` a `data/models/`. Exporta ONNX opcional.
3. `predict --images DIR [--model best.pt] [--calib anotador.csv]` →
   - per imatge: N baies visibles, diàmetre per baia, diàmetre mitjà, N_total estimat;
   - diàmetre: `cv2.minEnclosingCircle` del contorn de la màscara (robust a oclusió parcial) × `escala_mm_px`
     si es coneix (de `--project` o `config`); si no, només px;
   - oclusió: mateixa lògica que `predict.ipynb` (factor FO vs regressió lineal, la de menor MAE si ≥5
     mostres; `max(nv, round(est))`);
   - CSV `prediccions.csv` + imatges amb màscares dibuixades.
4. `prelabel --images DIR [--model best.pt]` → `data/prelabel/projecte_prelabel.json` (amb `dataURL`)
   que s'obre a l'anotador web amb "Abrir proyecto".
   - Racims: Qwen rep la foto i retorna JSON de caixes; SAM 2.1 (box prompt) → polígon simplificat.
     Si Qwen falla o retorna JSON invàlid: 1 reintent, després es fa servir la classe racim de YOLO-seg.
   - Baies: màscares de YOLO-seg → cercles `{cx,cy,r}` (minEnclosingCircle), conf ≥ 0,25.
   - Sense model entrenat encara: només racims (Qwen+SAM); baies buides.
5. `review --project p.json [--model best.pt] [--qwen]` → `data/review/report.csv` + `report.html`:
   - regles: baies fora del polígon del racim, cercles duplicats (solapament >60 %), radi anòmal
     (>3σ de la imatge), imatge sense escala, imatge sense racim;
   - model vs anotació: diferència de comptatge >15 %, baies predites amb conf alta no anotades
     (possible oblit), baies anotades sense predicció (possible error);
   - `--qwen`: per a cada candidat, retall → Qwen respon `{"es_baya": bool, "motiu": str}`; s'afegeix
     al report. Limitat a N retalls per imatge (config, per defecte 30).

### 5.3 Prompt i parsing de Qwen
- Crida `POST /api/chat` amb `format` = JSON schema i `think:false` per a velocitat; imatge en base64
  redimensionada a ≤1280 px; coordenades reescalades a la mida original.
- Validació estricta (caixes dins la imatge, w,h>0); JSON invàlid → reintent → fallback.

### 5.4 VS Code
- `.vscode/tasks.json`: `MV: convert`, `MV: train`, `MV: predict`, `MV: prelabel`, `MV: review`, `MV: tests`,
  totes amb l'intèrpret `/home/paupl/projectes/yolo/bin/python`.
- `.vscode/settings.json`: intèrpret per defecte = aquest venv.

### 5.5 Anotador web: diversos racims per foto (decisió D1 = a)
- Model: `img.racimos = [{puntos, closed}]` substitueix `img.racimo`.
- Compatibilitat: en carregar, `o.racimos` si existeix; si no, `o.racimo ? [o.racimo] : []`. En desar,
  s'escriu `racimos` **i** `racimo = racimos[0] || null` (perquè els notebooks antics segueixin funcionant).
  L'autosave i l'historial (undo/redo) inclouen `racimos`.
- Eina ⬠: si l'últim racim està obert, afegeix vèrtex/tanca; si no, en comença un de nou.
- Selecció de vèrtex: `{type:'racimoPt', ri, index}`; arrossegar, fletxes i Supr funcionen igual; un racim
  sense vèrtexs s'elimina de la llista.
- "✂ Fuera del racimo": conserva les baies que són dins de **qualsevol** racim.
- Mètriques: `A_racimo` = suma de les àrees dels racims (densitat i ocupació sobre aquest total). La fitxa i
  la veritat terreny continuen sent per imatge (pensades per a primers plans d'un sol racim).
- Export YOLO: una caixa classe 1 per racim. `infer.js`: afegeix tots els racims detectats.
- Python (`project.py`) llegeix i escriu el mateix format.

### 5.6 Tests
- Unitat: cercle→polígon, normalització/retall, lectura/escriptura de JSON (round-trip compatible amb
  l'anotador), parsing de respostes de Qwen (vàlides, invàlides, fora de límits), regles de review,
  ajust d'oclusió.
- Fum: dataset sintètic minúscul (cercles pintats) → `train` 1 època → `predict` → `prelabel` sense Qwen.
- Qwen real: test marcat `@pytest.mark.ollama`, s'omet si Ollama no respon.

## 6. Decisions de l'usuari
- Local a VS Code, YOLO26n amb segmentació. ✔
- Rol de Qwen: **pre-etiquetar + revisar**. ✔
- Disseny proposat acceptat ("endavant amb el teu disseny"). ✔

## 7. Decisions obertes / de l'implementador
- **D1 (usuari): diversos racims per foto → (a) ampliar l'anotador** (§5.5). ✔
- Implementador: nombre de vèrtexs del polígon de baia, simplificació del polígon SAM, llindars de
  review (configurables a `config.yaml`).
- Mida SAM: `sam2.1_b.pt` per defecte (≈160 MB).
