# ModelVinya local (YOLO26n-seg + Qwen) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the ModelVinya pipeline locally from VS Code: annotator JSON → YOLO26n-seg dataset → train → predict (count, diameter mm, occlusion-corrected total) → Qwen-assisted pre-labelling and review; plus multi-cluster support in the web annotator.

**Architecture:** A small Python package `local/mvlocal/` with one module per step and a CLI (`python -m mvlocal <cmd>`), launched from VS Code tasks using the existing venv. Pure logic (geometry, parsing, rules) is unit-tested; ultralytics/Ollama calls sit behind thin functions. The web annotator gains a `racimos` array via a small pure helper file `js/racimos.js`.

**Tech Stack:** Python 3.12, ultralytics 8.4.234 (YOLO26n-seg, SAM 2.1), OpenCV, NumPy, Pillow, requests, PyYAML, pytest; Ollama HTTP API (`qwen3.5:4b`); vanilla JS (no build) tested with `node --test` via `uvx --from nodejs-wheel`.

**Spec:** `docs/superpowers/specs/2026-12-14-local-yolo26-seg-design.md` (the optional demo notebook in spec §5.1 is left out: YAGNI until the CLI is in use)

## Global Constraints

- Python interpreter: `/home/paupl/projectes/yolo/bin/python` (venv `yolo`). Never reinstall/upgrade torch or ultralytics. Install only `pyyaml pytest` with `uv pip install --python /home/paupl/projectes/yolo/bin/python pyyaml pytest`.
- All commands run from repo root `/home/paupl/projectes/ModelVinya` unless stated; Python tests: `cd local && ../../yolo/bin/python -m pytest -q`.
- Classes: `0 = baya`, `1 = racimo`; `data.yaml`: `nc: 2`, `names: [baya, racimo]`.
- Train defaults: model `yolo26n-seg.pt`, `imgsz=1024`, `batch=-1`, `epochs=150`, `patience=30`.
- Thresholds (all in `local/config.yaml`): `conf=0.25`; review `dup_overlap=0.6`, `radius_sigma=3`, `count_tol=0.15`, `conf_high=0.6`, `qwen_max_crops=30`; berry polygon vertices `24`; SAM `sam2.1_b.pt`.
- Occlusion: factor vs linear; linear only if ≥5 samples and lower MAE; `N_total = max(nv, round(est))`.
- Qwen: `POST /api/chat`, `think: false`, `format` = JSON schema, image resized to ≤1280 px longest side, 1 retry then fallback.
- Annotator JSON compat: read `racimos` or fall back to `racimo`; write both (`racimo = racimos[0] or null`).
- Data, models, runs live in `local/data/` (gitignored). Qwen and training never run at the same time.
- Commits: `git -c user.name=Claude -c user.email=noreply@anthropic.com commit -m "<msg>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"` on branch `local-yolo26-seg`. Do not push.
- All images opened in Python go through `PIL.ImageOps.exif_transpose` (browsers display phone photos EXIF-rotated; annotator coordinates are in that rotated frame).

## Review Focus

1. **EXIF-rotated phone photos** — coordinates must match the rotated frame the annotator saw; test in Task 1 (`test_open_image_applies_exif`).
2. **Project JSON without `dataURL` whose `nombre` is a path or differs in case/extension from the file on disk** — match by basename stem case-insensitively, skip with a warning if not found, never crash; test in Task 4 (`test_build_dataset_finds_images_by_stem` / `test_build_dataset_skips_missing_image`).
3. **JSON `w,h` differ from the real file size** (photo resized after annotating) — rescale coordinates proportionally and warn; test in Task 4 (`test_labels_rescaled_when_size_differs`).
4. **Ollama down / Qwen returns non-JSON, empty list or out-of-range boxes** — prelabel continues with YOLO fallback; test in Task 7 (`test_parse_boxes_*`) and Task 8 (`test_prelabel_falls_back_when_qwen_fails`).
5. **Old projects with only `racimo`, open polygons, or polygons with <3 points** — loaded as `racimos`, polygons with <3 points ignored in labels/metrics; tests in Task 1, Task 2 and Task 4.

---

### Task 1: Python package skeleton, config and project I/O

**Files:**
- Create: `local/mvlocal/__init__.py`, `local/mvlocal/config.py`, `local/mvlocal/project.py`, `local/config.yaml`, `local/requirements.txt` (`pyyaml`, `pytest`), `local/pytest.ini` (`testpaths = tests`, markers `ollama` and `slow`), `local/tests/conftest.py`, `local/tests/test_project.py`, `local/.gitignore` (`data/`), `.vscode/settings.json` (`python.defaultInterpreterPath` = venv python)

**Interfaces:**
- Produces:
  - `load_config(path: Path | None = None) -> dict` — defaults from Global Constraints deep-merged with `local/config.yaml`; keys: `paths.data`, `train.{model,imgsz,batch,epochs,patience}`, `predict.conf`, `review.{dup_overlap,radius_sigma,count_tol,conf_high,qwen_max_crops}`, `qwen.{host,model,timeout,max_side,coord_mode}`, `sam.model`, `convert.{berry_vertices,val_frac,seed}`.
  - `load_project(path: Path) -> dict` — every image gets `racimos: list[{"puntos": [[x,y],...], "closed": bool}]`.
  - `get_racimos(img: dict) -> list[dict]` — `img["racimos"]` if present, else `[img["racimo"]]` if truthy, else `[]`.
  - `save_project(project: dict, path: Path) -> None` — writes `racimos` and `racimo`.
  - `new_project(images: list[dict]) -> dict` — `{"app":"ModelVinya","version":1,"savedAt":iso,"images":[...]}`.
  - `new_image(nombre: str, w: int, h: int, data_url: str | None) -> dict` — same empty `ficha`/`verdad` keys as `js/state.js`.
  - `open_image(path: Path) -> PIL.Image.Image` — EXIF-transposed RGB.
  - `image_to_data_url(img: PIL.Image.Image, quality: int = 92) -> str`
  - `data_url_to_image(s: str) -> PIL.Image.Image`

- [ ] **Step 1: Install test deps** — run the `uv pip install` from Global Constraints; `../../yolo/bin/python -c "import yaml, pytest"` exits 0.
- [ ] **Step 2: Write failing tests** in `local/tests/test_project.py`:
  - `test_get_racimos_legacy`: `{"racimo": {"puntos": [[0,0],[1,0],[1,1]], "closed": True}}` → list of length 1; `{"racimo": None}` → `[]`; `{"racimos": [a, b]}` → `[a, b]`.
  - `test_save_load_roundtrip(tmp_path)`: project with 2 racimos → saved JSON has `racimos` length 2 and `racimo == racimos[0]`; reload equal.
  - `test_save_without_racimos_writes_null`: `racimo` is `None`.
  - `test_open_image_applies_exif(tmp_path)`: save a 40×20 JPEG with EXIF Orientation=6 → `open_image(...).size == (20, 40)`.
  - `test_data_url_roundtrip`: image → data URL starts with `data:image/jpeg;base64,` → back to same size.
  - `test_load_config_defaults`: `load_config()["train"]["imgsz"] == 1024` and `["review"]["dup_overlap"] == 0.6`.
- [ ] **Step 3: Run** `cd local && ../../yolo/bin/python -m pytest tests/test_project.py -q` → FAIL (ImportError).
- [ ] **Step 4: Implement** the interfaces above; `conftest.py` adds `local/` to `sys.path`.
- [ ] **Step 5: Run** same command → all PASS.
- [ ] **Step 6: Commit** `"mvlocal: esquelet, config i lectura/escriptura de projectes (racimos)"`.

### Task 2: `js/racimos.js` pure helpers (multi-cluster)

**Files:**
- Create: `js/racimos.js`, `test/racimos.test.js`
- Modify: `index.html` (add `<script src="js/racimos.js"></script>` right after `js/state.js`)

**Interfaces:**
- Produces (attached to `window.MV.racimos` in the browser and `module.exports` under node):
  - `normalize(o) -> Array<{puntos, closed}>` — `o.racimos` (array) else `o.racimo ? [o.racimo] : []`.
  - `valid(racimos) -> Array` — those with `puntos.length >= 3`.
  - `pointInAny(x, y, racimos) -> boolean` — ray casting over `valid(racimos)` (move `pointInPolygon` from `js/app.js` here).
  - `totalArea(racimos) -> number` — shoelace sum over `valid(racimos)`.
  - `bbox(r) -> {x0,y0,x1,y1}`

- [ ] **Step 1: Write failing tests** (`node:test` + `node:assert`): `normalize({racimo:R})` deep-equals `[R]`; `normalize({racimo:null})` → `[]`; `normalize({racimos:[A,B]})` → `[A,B]`; `pointInAny(5,5,[square0..10])` true, `(15,5)` false, with a 2-point racimo only → false; `totalArea([sq10, sq20])` = 500; `bbox` of a triangle.
- [ ] **Step 2: Run** `uvx --from nodejs-wheel node --test test/racimos.test.js` → FAIL (module missing).
- [ ] **Step 3: Implement** `js/racimos.js` as an IIFE: `const api = {...}; if (typeof module !== 'undefined') module.exports = api; else { window.MV = window.MV || {}; MV.racimos = api; }`.
- [ ] **Step 4: Run** same → PASS.
- [ ] **Step 5: Commit** `"anotador: helpers purs per a diversos racims"`.

### Task 3: Annotator uses `racimos` everywhere

**Files:**
- Modify: `js/state.js`, `js/io.js`, `js/canvas.js`, `js/tools.js`, `js/app.js`, `js/metrics.js`, `js/infer.js`, `index.html` (help text: "puedes dibujar varios racimos por foto")

**Interfaces:**
- Consumes: `MV.racimos.{normalize,valid,pointInAny,totalArea,bbox}` (Task 2).
- Produces: image object field `racimos` (replaces `racimo`); selection `{type:'racimoPt', ri, index}`.

- [ ] **Step 1: state.js** — `newImage` sets `racimos: []`; `snapshot`/`applySnap` use `racimos`; `serializeProject` writes `racimos` and `racimo: im.racimos[0] || null`.
- [ ] **Step 2: io.js** — `loadProjectObject`: `im.racimos = MV.racimos.normalize(o)`; `yoloLabelFor`: one class-1 line per `MV.racimos.valid(im.racimos)` using `bbox`; `hasData` check in `app.js:283` uses `(o.racimos && o.racimos.length) || o.racimo`.
- [ ] **Step 3: canvas.js** — draw every racimo with `drawPolygon(r.puntos, r.closed)`.
- [ ] **Step 4: tools.js** — racimo tool: `last = img.racimos[img.racimos.length-1]`; if none or `last.closed` → push new `{puntos:[[x,y]],closed:false}`; else close-or-append on `last`. Double-click closes `last`. Select tool hit-tests vertices of all racimos (`ri`). Drag/arrows/Delete use `img.racimos[sel.ri].puntos[sel.index]`; Delete removes the racimo from the array when it has 0 points, sets `closed=false` when <3.
- [ ] **Step 5: app.js** — "✂ Fuera del racimo" keeps bayas where `MV.racimos.pointInAny(b.cx,b.cy,im.racimos)`; error toast if `valid(im.racimos)` is empty; delete local `pointInPolygon`.
- [ ] **Step 6: metrics.js** — `A_racimo_px = MV.racimos.totalArea(img.racimos)`; rest unchanged.
- [ ] **Step 7: infer.js** — every class-1 detection becomes a closed rectangle pushed to `im.racimos` (instead of only the best one).
- [ ] **Step 8: Static check** — `grep -n "\.racimo\b" js/*.js` returns only the `serializeProject` back-compat line and `normalize`; `uvx --from nodejs-wheel node --check` on each modified file exits 0; `node --test test/racimos.test.js` still PASS.
- [ ] **Step 9: Manual browser check (user)** — `python3 -m http.server 8000` in repo root, open `http://localhost:8000`: draw 2 racimos on one photo; drag a vertex of the second; Delete a vertex; Ctrl+Z; "✂ Fuera del racimo" keeps berries in both; save/open project keeps both; open an old JSON with `racimo` → 1 racimo shown; YOLO export `.txt` has 2 class-1 lines. Record result in commit message.
- [ ] **Step 10: Commit** `"anotador: diversos racims per foto (compatible amb projectes antics)"`.

### Task 4: `convert` — annotator JSON → YOLO-seg dataset

**Files:**
- Create: `local/mvlocal/convert.py`, `local/tests/test_convert.py`

**Interfaces:**
- Consumes: `load_project`, `get_racimos`, `open_image`, `data_url_to_image`, `load_config` (Task 1).
- Produces:
  - `circle_to_polygon(cx: float, cy: float, r: float, n: int = 24) -> list[tuple[float, float]]` — first vertex at angle 0, i.e. `(cx + r, cy)`, counter-clockwise in image coordinates.
  - `seg_line(cls: int, pts: list, w: int, h: int) -> str` — `"cls x1 y1 x2 y2 ..."`, normalized, clamped to [0,1], 6 decimals.
  - `image_labels(img: dict, real_w: int, real_h: int, n_vertices: int = 24) -> list[str]` — rescales by `real_w/img["w"]`, `real_h/img["h"]` when different (logs warning); racimos with <3 points skipped.
  - `build_dataset(projects: list[Path], out: Path, images_dir: Path | None = None, val_frac: float = 0.2, seed: int = 0) -> dict` → `{"train": int, "val": int, "skipped": list[str]}`; writes `out/images/{train,val}`, `out/labels/{train,val}`, `out/data.yaml` (`path: <abs out>`, `train: images/train`, `val: images/val`, `nc: 2`, `names: [baya, racimo]`). Split by image, ≥1 val image when ≥2 images. Duplicate stems across projects get `_1`, `_2` suffixes. Images with no bayas and no valid racimos are skipped.

- [ ] **Step 1: Write failing tests:**
  - `test_circle_to_polygon`: 24 points, every point at distance `r` (±1e-6) from centre.
  - `test_seg_line_clamps`: point `(-5, 50)` in a 100×100 image → `"0 0.000000 0.500000 ..."`.
  - `test_image_labels_classes`: 2 bayas + 2 racimos → 4 lines, first token `0,0,1,1`; racimo with 2 points ignored.
  - `test_labels_rescaled_when_size_differs`: img `w=200,h=100`, baya at `(100,50,r=10)`, real `400×200` → first vertex x normalized = `(100+10)/200` scaled → `0.550000`.
  - `test_build_dataset_from_dataurl(tmp_path)`: project with 3 images embedded → `train+val == 3`, `val >= 1`, `data.yaml` contains `nc: 2`.
  - `test_build_dataset_finds_images_by_stem(tmp_path)`: `nombre="C:\\fotos\\IMG_01.JPG"`, file `images/img_01.jpg` → found.
  - `test_build_dataset_skips_missing_image(tmp_path)`: missing file → in `skipped`, no exception.
- [ ] **Step 2: Run** `pytest tests/test_convert.py -q` → FAIL.
- [ ] **Step 3: Implement.** Image lookup: build `{stem.lower(): path}` for `images_dir` (`.jpg .jpeg .png`, any case); stem of `nombre` = last component after splitting on `/` and `\\`. Save images as JPEG q95 after `exif_transpose`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"mvlocal: convert JSON → dataset YOLO-seg"`.

### Task 5: `train` + `occlusion`

**Files:**
- Create: `local/mvlocal/train.py`, `local/mvlocal/occlusion.py`, `local/tests/test_occlusion.py`, `local/tests/test_train_smoke.py`

**Interfaces:**
- Consumes: `load_config`, `build_dataset` (Tasks 1, 4).
- Produces:
  - `train(data_yaml: Path, cfg: dict, epochs: int | None = None) -> Path` — ultralytics `YOLO(cfg.train.model).train(data=..., imgsz, batch, epochs, patience, project=<data>/runs, name="seg", exist_ok=False)`; copies `best.pt` to `<data>/models/best.pt` and returns that path.
  - `export_onnx(model_path: Path, imgsz: int) -> Path` — `format="onnx", opset=12, simplify=True`.
  - `fit_occlusion(n_visible: list[float], n_total: list[float]) -> dict` → `{"method": "factor"|"linear", "FO": float, "a": float|None, "b": float|None, "mae": float, "r2": float|None, "n": int}`; FO = `sum(nt)/sum(nv)`; linear via `numpy.polyfit(nv, nt, 1)`.
  - `apply_occlusion(nv: int, model: dict | None) -> int | None`
  - `load_calibration_csv(path: Path) -> tuple[list[float], list[float]]` — columns `N_visible`, `N_total_real`; rows with empty/zero values skipped.

- [ ] **Step 1: Write failing tests:**
  - `test_fit_factor_when_few_samples`: 4 samples → `method == "factor"`.
  - `test_fit_linear_when_better`: nv `[10,20,30,40,50,60]`, nt `= 2*nv + 5` → `method == "linear"`, `a≈2`, `b≈5`, `mae < 1e-6`.
  - `test_apply_never_below_visible`: model `{"method":"factor","FO":0.5}` with nv 10 → 10.
  - `test_apply_none_model`: → `None`.
  - `test_load_calibration_skips_empty(tmp_path)`.
  - `test_train_smoke(smoke_model)` (marked `slow`): session fixture `smoke_model` in `conftest.py` builds a synthetic dataset of 6 images 256×256 with painted green circles inside a polygon via `build_dataset`, runs `train(..., epochs=1)` with `imgsz=256`, `batch=2` in a tmp data dir and returns the model path → path exists. Task 6 reuses this fixture.
- [ ] **Step 2: Run** `pytest tests/test_occlusion.py tests/test_train_smoke.py -q` → FAIL.
- [ ] **Step 3: Implement.** (First smoke run downloads `yolo26n-seg.pt`.)
- [ ] **Step 4: Run** → PASS (smoke may take ~1–2 min).
- [ ] **Step 5: Commit** `"mvlocal: train YOLO26n-seg i ajust d'oclusió"`.

### Task 6: `predict`

**Files:**
- Create: `local/mvlocal/predict.py`, `local/tests/test_predict.py`

**Interfaces:**
- Consumes: `open_image`, `load_config`, `apply_occlusion`, `fit_occlusion`, `load_calibration_csv`, `load_project`.
- Produces:
  - `mask_to_circle(contour: np.ndarray) -> tuple[float, float, float]` — `cv2.minEnclosingCircle`.
  - `contour_to_polygon(contour: np.ndarray, eps_frac: float = 0.005) -> list[list[float]]` — `cv2.approxPolyDP(eps = eps_frac * perimeter)`.
  - `result_to_annotations(result, conf: float) -> tuple[list[dict], list[dict]]` — from an ultralytics `Results` (`result.masks.xy`, `result.boxes.cls/conf`): class 0 → `{"cx","cy","r","conf"}`, class 1 → `{"puntos", "closed": True, "conf"}`.
  - `summarize(bayas: list[dict], escala_mm_px: float | None, occ: dict | None) -> dict` → keys `N_visible`, `Diam_medio_px`, `Diam_medio_mm` (None without scale), `N_total_est`, `metodo_oclusion`.
  - `predict_images(model_path: Path, images: list[Path], out_dir: Path, cfg: dict, scales: dict[str, float] | None = None, occ: dict | None = None) -> list[dict]` — also writes `out_dir/prediccions.csv` (columns: `nombre, N_visible, N_racimos, Diam_medio_px, Diam_medio_mm, N_total_est, metodo_oclusion`) and `out_dir/overlays/<stem>.jpg` (`result.plot()`). `scales` keyed by lowercase stem, built from a project's `escala_mm_px`.

- [ ] **Step 1: Write failing tests:**
  - `test_mask_to_circle`: contour of a full circle r=20 → r≈20 (±1); half-circle contour (occluded) → r≈20 (±1.5), i.e. not shrunk.
  - `test_summarize_with_scale`: 2 bayas r=10 and r=20, scale 0.1 → `Diam_medio_px == 30`, `Diam_medio_mm == 3.0`.
  - `test_summarize_without_scale`: `Diam_medio_mm is None`, `N_total_est is None` with `occ=None`.
  - `test_predict_smoke(tmp_path)` (marked `slow`): uses the model from the Task 5 smoke fixture → CSV has one row per image and header as above.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** (`YOLO(model).predict(source, imgsz=cfg.train.imgsz, conf=cfg.predict.conf, retina_masks=True)`, one image at a time to bound VRAM).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"mvlocal: predict (comptatge, diàmetre, oclusió)"`.

### Task 7: Qwen client

**Files:**
- Create: `local/mvlocal/qwen.py`, `local/tests/test_qwen.py`

**Interfaces:**
- Consumes: `load_config`.
- Produces:
  - `class QwenError(Exception)`
  - `parse_boxes(text: str, w: int, h: int, coord_mode: str) -> list[tuple[float, float, float, float]]` — `w,h` = size of the image **sent** to Qwen; expects `{"racimos":[{"bbox":[x0,y0,x1,y1]}, ...]}`; `coord_mode="norm1000"` → multiply by `w/1000, h/1000`; `"pixels"` → used as is. Swaps reversed corners, clips to `[0,w]×[0,h]`, drops boxes with width or height ≤ 2 px; raises `QwenError` on invalid JSON or missing key. `detect_clusters` rescales the result to the original size.
  - `class QwenClient(host: str, model: str, timeout: int, max_side: int, coord_mode: str)` with:
    - `available() -> bool` — `GET /api/tags` 200 and model listed.
    - `detect_clusters(img: PIL.Image.Image) -> list[tuple]` — boxes in original px; 1 retry, then raises `QwenError`.
    - `is_berry(crop: PIL.Image.Image) -> dict` — `{"es_baya": bool, "motiu": str}`.
  - Prompts (exact copy):
    - clusters: `"Locate every grape cluster (bunch) in the image. Return JSON {\"racimos\":[{\"bbox\":[x0,y0,x1,y1]}]} with coordinates normalized to 0-1000. Include partially visible clusters. Return an empty list if there are none."`
    - berry: `"Is the object in the centre of this crop a single grape berry? Answer JSON {\"es_baya\": true|false, \"motiu\": \"short reason\"}."`
  - Request body: `{"model", "messages":[{"role":"user","content":prompt,"images":[b64]}], "stream": false, "think": false, "format": <schema>, "options": {"temperature": 0}}`.

- [ ] **Step 1: Write failing tests:**
  - `test_parse_boxes_norm1000`: `bbox [100,200,500,800]`, w=2000, h=1000 → `(200,200,1000,800)`.
  - `test_parse_boxes_swaps_and_clips`: `[900,900,-50,100]` → `(0, y, 1800, y')` within image.
  - `test_parse_boxes_drops_tiny`: `[10,10,10,10]` → `[]`.
  - `test_parse_boxes_invalid_json` and `test_parse_boxes_missing_key` → `QwenError`.
  - `test_detect_retries_then_raises(monkeypatch)`: patched `requests.post` returning invalid JSON twice → `QwenError`, called exactly 2 times.
  - `test_detect_real(...)` marked `ollama`, skipped unless `QwenClient(...).available()`: synthetic image with one big green blob → returns a list whose items are 4-tuples with `0 ≤ x0 < x1 ≤ w` and `0 ≤ y0 < y1 ≤ h`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_qwen.py -q` → PASS; then `pytest -m ollama tests/test_qwen.py -q`.
- [ ] **Step 5: Commit** `"mvlocal: client Qwen (Ollama) amb validació i reintent"`.

### Task 8: `prelabel`

**Files:**
- Create: `local/mvlocal/prelabel.py`, `local/tests/test_prelabel.py`

**Interfaces:**
- Consumes: `QwenClient`, `QwenError` (Task 7), `result_to_annotations`, `contour_to_polygon` (Task 6), `new_image`, `new_project`, `save_project`, `open_image`, `image_to_data_url` (Task 1).
- Produces:
  - `boxes_to_polygons(sam, img: PIL.Image.Image, boxes: list[tuple]) -> list[dict]` — `sam(np.array(img), bboxes=boxes)`; per mask the largest external contour → `contour_to_polygon`; returns `{"puntos", "closed": True}`.
  - `prelabel_images(images: list[Path], cfg: dict, model_path: Path | None, qwen: QwenClient | None, sam=None) -> tuple[dict, list[str]]` — returns `(project, warnings)`. Per image: racimos = Qwen boxes → SAM polygons; if `qwen` is None/unavailable or raises `QwenError` → class-1 polygons from YOLO (warning appended); if no model either → `[]`. Bayas = YOLO class 0 circles (`conf ≥ cfg.predict.conf`), `{"cx","cy","r"}` rounded to 2 decimals (conf dropped). Each image carries `dataURL`.
  - Output written by CLI to `<data>/prelabel/projecte_prelabel.json`.

- [ ] **Step 1: Write failing tests** (fakes, no GPU): `FakeQwen.detect_clusters` returns one box; `FakeSam` returns a result whose mask is a filled rectangle; `FakeYolo` result via a small stub object with `masks.xy`, `boxes.cls`, `boxes.conf`.
  - `test_prelabel_uses_qwen_and_sam`: 1 racimo with ≥4 points, bayas from fake YOLO.
  - `test_prelabel_falls_back_when_qwen_fails`: `FakeQwen` raises `QwenError` → racimos from YOLO class 1, `warnings` length 1.
  - `test_prelabel_without_model_or_qwen`: bayas `[]`, racimos `[]`, image still present with `dataURL`, `w`, `h`.
  - `test_prelabel_output_loads_in_annotator_format`: `save_project` → `load_project` → keys `racimos`, `racimo`, `bayas`, `ficha`, `verdad`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with injectable `yolo_factory` and `sam` (tests pass fakes; real defaults `YOLO(model_path)` and `SAM(cfg.sam.model)`). Qwen runs inside Ollama's process, so only YOLO+SAM share this process's VRAM.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"mvlocal: pre-etiquetatge Qwen + SAM + YOLO-seg"`.

### Task 9: `review`

**Files:**
- Create: `local/mvlocal/review.py`, `local/tests/test_review.py`

**Interfaces:**
- Consumes: `load_project`, `get_racimos`, `open_image`, `data_url_to_image`, `QwenClient`, `result_to_annotations`, `load_config`.
- Produces:
  - Issue dict: `{"nombre": str, "tipo": str, "baya_idx": int | None, "cx": float | None, "cy": float | None, "r": float | None, "detall": str}`; `tipo` ∈ `fora_racim, duplicada, radi_anomal, sense_escala, sense_racim, diferencia_comptatge, possible_oblit, sense_prediccio`.
  - `check_rules(img: dict, cfg: dict) -> list[dict]` — `fora_racim` only when the image has ≥1 valid racimo; `duplicada` when circle intersection area / smaller circle area > `dup_overlap`; `radi_anomal` when `|r - mean| > radius_sigma * std` and ≥5 bayas; `sense_escala` when `escala_mm_px` falsy; `sense_racim` when no valid racimo.
  - `compare_with_model(img: dict, preds: list[dict], cfg: dict) -> list[dict]` — match greedily by centre distance `< max(r_ann, r_pred)`; `diferencia_comptatge` when `|n_pred - n_ann| / max(n_ann,1) > count_tol`; unmatched preds with `conf ≥ conf_high` → `possible_oblit`; unmatched annotations → `sense_prediccio`.
  - `qwen_verify(issues: list[dict], img: PIL.Image.Image, qwen: QwenClient, max_crops: int) -> list[dict]` — for issues with `cx` (crop = square of side `4r` centred), adds `es_baya`, `motiu`; at most `max_crops` per image; QwenError → `es_baya=None`, `motiu="error"`.
  - `write_report(issues: list[dict], out_dir: Path, thumbs: dict[int, str] | None = None) -> tuple[Path, Path]` — `report.csv` and `report.html` (one table, sortable by type via plain links, optional 96 px base64 thumbnail per issue).

- [ ] **Step 1: Write failing tests:**
  - `test_rule_outside`: baya at (50,50) with racimo square 0..10 → one `fora_racim`; no racimos → zero `fora_racim` but one `sense_racim`.
  - `test_rule_duplicate`: two identical circles → one `duplicada`; circles 3r apart → none.
  - `test_rule_radius_outlier`: 9 bayas r=10 + one r=40 → one `radi_anomal` for that index.
  - `test_compare_with_model`: 10 annotated, 13 preds (10 matching + 3 with conf 0.9) → `diferencia_comptatge` (30% > 15%) and 3 `possible_oblit`.
  - `test_qwen_verify_limits_crops`: fake qwen counting calls, 50 issues, `max_crops=30` → 30 calls.
  - `test_write_report(tmp_path)`: both files exist, CSV header equals the issue keys.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"mvlocal: revisió d'anotacions (regles + model + Qwen)"`.

### Task 10: CLI, VS Code tasks, docs, end-to-end check

**Files:**
- Create: `local/mvlocal/__main__.py`, `.vscode/tasks.json`, `local/README.md`, `local/tests/test_cli.py`
- Modify: `README.md` (link to `local/README.md` in the flow section), `auto_labeling/GUIA_ESCALAT.md` (one line: local alternative to Colab)

**Interfaces:**
- Consumes: everything above.
- Produces CLI (`python -m mvlocal` run from `local/`):
  - `convert --project P [P ...] [--images DIR] [--out DIR]` (default out `<data>/dataset`)
  - `train [--data YAML] [--epochs N] [--onnx]`
  - `predict --images DIR [--model PT] [--calib CSV] [--project JSON] [--out DIR]` (`--project` supplies `escala_mm_px` per image)
  - `prelabel --images DIR [--model PT] [--no-qwen] [--out JSON]`
  - `review --project JSON [--model PT] [--qwen] [--out DIR]`
  - Each prints a one-line summary and exits 1 with a clear message on missing inputs (e.g. `"No s'ha trobat el model: ..."`).
- VS Code tasks `MV: convert|train|predict|prelabel|review|tests|tests JS|servidor anotador`, `options.cwd` = `${workspaceFolder}/local`, command = venv python, paths asked via `inputs` (`promptString`) with defaults under `data/`.

- [ ] **Step 1: Write failing tests** `test_cli.py`: `--help` of each subcommand exits 0; `predict --images missing_dir` exits 1 with message containing `"No s'ha trobat"`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** `__main__.py` (argparse). **Step 4: Run** → PASS.
- [ ] **Step 5: End-to-end on real data (manual, with user's JSON).** First calibrate `qwen.coord_mode`: run `prelabel` on 2 real field photos, open the JSON in the annotator; if cluster boxes are shifted/scaled, set `qwen.coord_mode: pixels`. Then: `convert` → `train --epochs 5` → `predict` → `prelabel` (Ollama running, training finished) → open JSON in annotator → `review --qwen`; record counts/timings in `local/README.md` "Proves" section.
- [ ] **Step 6: Write `local/README.md`** (Catalan): install line, the 5 tasks in order, where outputs land, VRAM note (Qwen and training not at once), how to calibrate `coord_mode`.
- [ ] **Step 7: Full test run** `pytest -q` and `node --test test/racimos.test.js` → all PASS.
- [ ] **Step 8: Commit** `"mvlocal: CLI, tasques de VS Code i documentació"`.
