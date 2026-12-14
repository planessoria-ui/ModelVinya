/* =========================================================================
 * infer.js — Inferència del model YOLO (ONNX) al navegador, sense servidor.
 * Carrega onnxruntime-web sota demanda (cal internet), corre el model sobre
 * la imatge activa i bolca les deteccions a bayas (classe 0) i racimo (classe 1).
 * Exposa MV.infer.detectCurrent(file)
 * ======================================================================= */
window.MV = window.MV || {};

(function () {
  'use strict';

  const IMGSZ = 1280;      // ha de coincidir amb l'imgsz de l'export ONNX (train_yolo.ipynb)
  const CONF = 0.25;       // confiança mínima
  const IOU = 0.45;        // NMS
  const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';

  let ort = null;
  let session = null;

  function loadOrt() {
    if (window.ort) { ort = window.ort; return Promise.resolve(); }
    return new Promise(function (res, rej) {
      const s = document.createElement('script');
      s.src = ORT_BASE + 'ort.min.js';
      s.onload = function () {
        ort = window.ort;
        try { ort.env.wasm.wasmPaths = ORT_BASE; } catch (e) {}
        res();
      };
      s.onerror = function () { rej(new Error('no s\'ha pogut carregar onnxruntime-web (cal internet)')); };
      document.head.appendChild(s);
    });
  }

  async function loadModel(arrayBuffer) {
    await loadOrt();
    session = await ort.InferenceSession.create(arrayBuffer, { executionProviders: ['wasm'] });
  }

  // Letterbox a IMGSZ x IMGSZ (padding gris 114), retorna tensor + factors per desfer-ho
  function preprocess(imgEl) {
    const c = document.createElement('canvas'); c.width = IMGSZ; c.height = IMGSZ;
    const ctx = c.getContext('2d');
    ctx.fillStyle = 'rgb(114,114,114)'; ctx.fillRect(0, 0, IMGSZ, IMGSZ);
    const iw = imgEl.naturalWidth, ih = imgEl.naturalHeight;
    const r = Math.min(IMGSZ / iw, IMGSZ / ih);
    const nw = Math.round(iw * r), nh = Math.round(ih * r);
    const dx = Math.floor((IMGSZ - nw) / 2), dy = Math.floor((IMGSZ - nh) / 2);
    ctx.drawImage(imgEl, dx, dy, nw, nh);
    const data = ctx.getImageData(0, 0, IMGSZ, IMGSZ).data;
    const plane = IMGSZ * IMGSZ;
    const arr = new Float32Array(plane * 3);
    for (let i = 0; i < plane; i++) {
      arr[i] = data[i * 4] / 255;              // R
      arr[i + plane] = data[i * 4 + 1] / 255;  // G
      arr[i + 2 * plane] = data[i * 4 + 2] / 255; // B
    }
    return { tensor: new ort.Tensor('float32', arr, [1, 3, IMGSZ, IMGSZ]), r: r, dx: dx, dy: dy };
  }

  function iouBox(a, b) {
    const x1 = Math.max(a.x - a.w / 2, b.x - b.w / 2), y1 = Math.max(a.y - a.h / 2, b.y - b.h / 2);
    const x2 = Math.min(a.x + a.w / 2, b.x + b.w / 2), y2 = Math.min(a.y + a.h / 2, b.y + b.h / 2);
    const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1), inter = iw * ih;
    const ua = a.w * a.h + b.w * b.h - inter;
    return ua > 0 ? inter / ua : 0;
  }

  function nms(dets) {
    dets.sort(function (a, b) { return b.score - a.score; });
    const keep = [];
    for (const d of dets) {
      let ok = true;
      for (const k of keep) { if (k.cls === d.cls && iouBox(d, k) > IOU) { ok = false; break; } }
      if (ok) keep.push(d);
    }
    return keep;
  }

  async function detect(imgEl) {
    const pre = preprocess(imgEl);
    const feeds = {}; feeds[session.inputNames[0]] = pre.tensor;
    const out = await session.run(feeds);
    const o = out[session.outputNames[0]];
    const dims = o.dims, data = o.data;      // YOLOv11: [1, 4+nc, N]
    const nc = dims[1] - 4, N = dims[2];
    const dets = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bestc = 0;
      for (let c = 0; c < nc; c++) { const s = data[(4 + c) * N + i]; if (s > best) { best = s; bestc = c; } }
      if (best < CONF) continue;
      const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
      dets.push({ x: (cx - pre.dx) / pre.r, y: (cy - pre.dy) / pre.r, w: w / pre.r, h: h / pre.r, score: best, cls: bestc });
    }
    return nms(dets);
  }

  async function detectCurrent(file) {
    const im = MV.current && MV.current();
    if (!im || !im.imgEl) { MV.toast('Carga primero una imagen.', true); return; }
    try {
      MV.toast('Cargando modelo… (la primera vez tarda)');
      const buf = await file.arrayBuffer();
      await loadModel(buf);
      MV.toast('Detectando…');
      const dets = await detect(im.imgEl);
      MV.pushHistory();
      const bayas = [], rac = [];
      for (const d of dets) {
        if (d.cls === 0) bayas.push({ cx: +d.x.toFixed(2), cy: +d.y.toFixed(2), r: +(((d.w + d.h) / 4)).toFixed(2) });
        else rac.push(d);
      }
      im.bayas = im.bayas.concat(bayas);
      // cada detección de clase 1 pasa a ser un racimo (rectángulo cerrado)
      rac.forEach(function (g) {
        const x0 = g.x - g.w / 2, y0 = g.y - g.h / 2, x1 = g.x + g.w / 2, y1 = g.y + g.h / 2;
        im.racimos.push({ puntos: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed: true });
      });
      MV.autosave && MV.autosave();
      MV.ui && MV.ui.refreshAll && MV.ui.refreshAll();
      MV.ui && MV.ui.renderImageList && MV.ui.renderImageList();
      MV.toast(bayas.length + ' bayas · ' + rac.length + ' racimos detectados.');
    } catch (e) {
      MV.toast('Error IA: ' + (e && e.message ? e.message : e), true);
    }
  }

  MV.infer = { detectCurrent: detectCurrent };
})();
