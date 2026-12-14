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
    with open(out / "prediccions.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["nombre", "N_visible", "N_racimos", "Diam_medio_px",
                                     "Diam_medio_mm", "N_total_est", "metodo_oclusion"]
        got = list(reader)
    assert len(got) == 2
    assert (out / "overlays" / "Img0.jpg").exists()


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
