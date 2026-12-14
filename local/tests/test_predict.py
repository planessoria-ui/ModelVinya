import csv

import cv2
import numpy as np
import pytest
from PIL import Image

from mvlocal.predict import mask_to_circle, predict_images, summarize


def _arc(a0, a1, r=20, cx=50, cy=50, n=200):
    t = np.linspace(a0, a1, n)
    pts = np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)
    return pts.astype(np.float32).reshape(-1, 1, 2)


def test_mask_to_circle():
    _, _, r = mask_to_circle(_arc(0, 2 * np.pi))
    assert r == pytest.approx(20, abs=1)
    cx, cy, r = mask_to_circle(_arc(0, np.pi))  # half circle (occluded)
    assert r == pytest.approx(20, abs=1.5)
    assert cx == pytest.approx(50, abs=1.5)


def test_summarize_with_scale():
    s = summarize([{"r": 10}, {"r": 20}], 0.1, None)
    assert s["N_visible"] == 2
    assert s["Diam_medio_px"] == 30
    assert s["Diam_medio_mm"] == pytest.approx(3.0)


def test_summarize_without_scale():
    s = summarize([{"r": 10}], None, None)
    assert s["Diam_medio_mm"] is None
    assert s["N_total_est"] is None
    assert s["metodo_oclusion"] is None


def test_summarize_empty_with_occlusion():
    s = summarize([], 0.1, {"method": "factor", "FO": 1.5})
    assert s["N_visible"] == 0
    assert s["Diam_medio_px"] is None and s["Diam_medio_mm"] is None
    assert s["N_total_est"] == 0
    assert s["metodo_oclusion"] == "factor"


@pytest.mark.slow
def test_predict_smoke(tmp_path, smoke_model):
    from mvlocal.config import load_config

    paths = []
    for i in range(2):
        p = tmp_path / f"Img{i}.jpg"
        Image.fromarray(np.full((256, 256, 3), 80, np.uint8)).save(p)
        paths.append(p)
    cfg = load_config()
    cfg["train"]["imgsz"] = 256
    out = tmp_path / "out"
    rows = predict_images(smoke_model, paths, out, cfg, scales={"img0": 0.1})
    assert len(rows) == 2
    with open(out / "prediccions.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["nombre", "N_visible", "N_racimos", "Diam_medio_px",
                                     "Diam_medio_mm", "N_total_est", "metodo_oclusion", "error"]
        got = list(reader)
    assert len(got) == 2
    assert (out / "overlays" / "Img0.jpg").exists()
    assert (out / "bayas.csv").exists()


def test_result_to_annotations_fake_and_empty():
    import torch
    from types import SimpleNamespace

    from mvlocal.predict import result_to_annotations

    circle = _arc(0, 2 * np.pi).reshape(-1, 2)
    box = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], np.float32)
    res = SimpleNamespace(
        masks=SimpleNamespace(xy=[circle, box, circle]),
        boxes=SimpleNamespace(cls=torch.tensor([0.0, 1.0, 0.0]),
                              conf=torch.tensor([0.9, 0.8, 0.1])))
    bayas, racimos = result_to_annotations(res, 0.25)
    assert len(bayas) == 1 and bayas[0]["r"] == pytest.approx(20, abs=1)
    assert len(racimos) == 1 and racimos[0]["closed"] and len(racimos[0]["puntos"]) == 4
    assert result_to_annotations(SimpleNamespace(masks=None, boxes=None), 0.25) == ([], [])


class _FakeResult:
    def __init__(self):
        import torch
        from types import SimpleNamespace
        self.masks = SimpleNamespace(xy=[_arc(0, 2 * np.pi, r=10.123456).reshape(-1, 2)])
        self.boxes = SimpleNamespace(cls=torch.tensor([0.0]), conf=torch.tensor([0.87654]))

    def plot(self):
        return np.zeros((10, 10, 3), np.uint8)


def _fake_yolo(monkeypatch):
    import ultralytics

    class FakeYOLO:
        def __init__(self, *a, **k):
            pass

        def predict(self, *a, **k):
            return [_FakeResult()]

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)


def test_predict_bad_image_gives_error_row_and_bayas_csv(tmp_path, monkeypatch, caplog):
    from mvlocal.config import load_config

    _fake_yolo(monkeypatch)
    good = tmp_path / "ok.jpg"
    Image.fromarray(np.full((64, 64, 3), 80, np.uint8)).save(good)
    bad = tmp_path / "trencada.jpg"
    bad.write_text("no sóc una imatge", encoding="utf-8")
    seen = []
    out = tmp_path / "out"
    rows = predict_images(tmp_path / "m.pt", [bad, good], out, load_config(),
                          scales={"ok": 0.123456}, progress=lambda i, n, name: seen.append((i, n, name)))
    assert seen == [(1, 2, "trencada.jpg"), (2, 2, "ok.jpg")]
    assert "error" in rows[0] and "N_visible" not in rows[0] and rows[1]["N_visible"] == 1
    assert "trencada.jpg" in caplog.text
    raw = (out / "prediccions.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # utf-8-sig for Excel
    with open(out / "prediccions.csv", newline="", encoding="utf-8-sig") as f:
        got = list(csv.DictReader(f))
    assert got[0]["nombre"] == "trencada.jpg" and "UnidentifiedImageError" in got[0]["error"]
    assert got[0]["N_visible"] == "" and got[1]["error"] == ""
    assert got[1]["Diam_medio_px"] == "20.25" and got[1]["Diam_medio_mm"] == "2.5"
    with open(out / "bayas.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["nombre", "idx", "cx", "cy", "diam_px", "diam_mm", "conf"]
        berries = list(reader)
    assert len(berries) == 1 and berries[0]["nombre"] == "ok.jpg" and berries[0]["idx"] == "0"
    assert berries[0]["diam_px"] == "20.25" and berries[0]["diam_mm"] == "2.5"
    assert berries[0]["conf"] == "0.88"


def test_predict_bayas_csv_diam_mm_empty_without_scale(tmp_path, monkeypatch):
    from mvlocal.config import load_config

    _fake_yolo(monkeypatch)
    p = tmp_path / "a.jpg"
    Image.fromarray(np.full((64, 64, 3), 80, np.uint8)).save(p)
    predict_images(tmp_path / "m.pt", [p], tmp_path / "o", load_config())
    with open(tmp_path / "o" / "bayas.csv", newline="", encoding="utf-8-sig") as f:
        assert list(csv.DictReader(f))[0]["diam_mm"] == ""
