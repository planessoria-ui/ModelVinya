from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from mvlocal.config import load_config
from mvlocal.prelabel import boxes_to_polygons, prelabel_images
from mvlocal.project import load_project, save_project
from mvlocal.qwen import QwenError

RECT = np.array([[20, 20], [180, 20], [180, 180], [20, 180]], np.float32)
CIRCLE = np.stack([[50 + 10 * np.cos(t), 50 + 10 * np.sin(t)]
                   for t in np.linspace(0, 2 * np.pi, 60, endpoint=False)]).astype(np.float32)


def _result(contours, classes, confs):
    return SimpleNamespace(
        masks=SimpleNamespace(xy=contours),
        boxes=SimpleNamespace(cls=torch.tensor(classes), conf=torch.tensor(confs)))


class FakeSam:
    def __init__(self, contours=None):
        self.contours = contours if contours is not None else [RECT]
        self.calls = 0

    def __call__(self, img, bboxes=None, verbose=False):
        self.calls += 1
        return [SimpleNamespace(masks=SimpleNamespace(xy=self.contours[:len(bboxes)]))]


class FakeQwen:
    def __init__(self, boxes=None, error=None, avail=True):
        self.boxes, self.error, self.avail = boxes, error, avail

    def available(self):
        return self.avail

    def detect_clusters(self, img):
        if self.error:
            raise self.error
        return self.boxes


def _yolo_factory(res):
    class Model:
        def predict(self, img, **kw):
            return [res]
    return lambda p: Model()


@pytest.fixture
def img_path(tmp_path):
    p = tmp_path / "IMG_01.jpg"
    Image.new("RGB", (200, 100), (10, 20, 30)).save(p)
    return p


@pytest.fixture
def cfg():
    return load_config()


def _yolo_res():
    return _result([CIRCLE, RECT, CIRCLE], [0.0, 1.0, 0.0], [0.9, 0.8, 0.1])


def test_boxes_to_polygons_drops_degenerate():
    tiny = np.array([[1, 1], [1.0, 1.0], [1, 1]], np.float32)
    polys = boxes_to_polygons(FakeSam([RECT, tiny, np.zeros((0, 2), np.float32)]),
                              Image.new("RGB", (200, 200)), [(0, 0, 9, 9)] * 3)
    assert len(polys) == 1 and polys[0]["closed"] is True and len(polys[0]["puntos"]) >= 3


def test_prelabel_uses_qwen_and_sam(img_path, cfg):
    sam = FakeSam()
    project, warnings = prelabel_images(
        [img_path], cfg, Path("m.pt"), FakeQwen(boxes=[(10, 10, 190, 90)]), sam=sam,
        yolo_factory=_yolo_factory(_yolo_res()))
    img = project["images"][0]
    assert warnings == []
    assert img["nombre"] == "IMG_01.jpg" and (img["w"], img["h"]) == (200, 100)
    assert len(img["racimos"]) == 1 and len(img["racimos"][0]["puntos"]) >= 4
    assert set(img["racimos"][0]) == {"puntos", "closed"}
    assert len(img["bayas"]) == 1  # the 0.1 conf one is filtered
    assert set(img["bayas"][0]) == {"cx", "cy", "r"}
    assert img["bayas"][0]["cx"] == pytest.approx(50, abs=0.5)
    assert img["dataURL"].startswith("data:image/jpeg")
    assert sam.calls == 1


def test_prelabel_falls_back_when_qwen_fails(img_path, cfg):
    project, warnings = prelabel_images(
        [img_path], cfg, Path("m.pt"), FakeQwen(error=QwenError("boom")), sam=FakeSam(),
        yolo_factory=_yolo_factory(_yolo_res()))
    assert len(warnings) == 1 and "IMG_01.jpg" in warnings[0]
    racimos = project["images"][0]["racimos"]
    assert len(racimos) == 1 and set(racimos[0]) == {"puntos", "closed"}


def test_prelabel_qwen_unavailable_warns_once(tmp_path, cfg):
    paths = []
    for n in ("a.jpg", "b.jpg"):
        p = tmp_path / n
        Image.new("RGB", (50, 50)).save(p)
        paths.append(p)
    project, warnings = prelabel_images(
        paths, cfg, Path("m.pt"), FakeQwen(avail=False),
        yolo_factory=_yolo_factory(_yolo_res()))
    assert len(warnings) == 1
    assert all(len(i["racimos"]) == 1 for i in project["images"])


def test_prelabel_qwen_empty_is_valid(img_path, cfg):
    sam = FakeSam()
    project, warnings = prelabel_images(
        [img_path], cfg, Path("m.pt"), FakeQwen(boxes=[]), sam=sam,
        yolo_factory=_yolo_factory(_yolo_res()))
    assert warnings == [] and project["images"][0]["racimos"] == [] and sam.calls == 0


def test_prelabel_without_model_or_qwen(img_path, cfg):
    project, warnings = prelabel_images([img_path], cfg, None, None)
    img = project["images"][0]
    assert img["bayas"] == [] and img["racimos"] == []
    assert img["dataURL"] and (img["w"], img["h"]) == (200, 100)
    assert warnings == []


def test_prelabel_yolo_without_detections(img_path, cfg):
    res = SimpleNamespace(masks=None, boxes=None)
    project, _ = prelabel_images([img_path], cfg, Path("m.pt"), None,
                                 yolo_factory=_yolo_factory(res))
    assert project["images"][0]["bayas"] == []


def test_prelabel_output_loads_in_annotator_format(img_path, cfg, tmp_path):
    project, _ = prelabel_images([img_path], cfg, Path("m.pt"),
                                 FakeQwen(boxes=[(10, 10, 190, 90)]), sam=FakeSam(),
                                 yolo_factory=_yolo_factory(_yolo_res()))
    out = tmp_path / "p.json"
    save_project(project, out)
    img = load_project(out)["images"][0]
    for k in ("racimos", "racimo", "bayas", "ficha", "verdad"):
        assert k in img


def test_prelabel_falls_back_on_unexpected_qwen_error(img_path, cfg):
    project, warnings = prelabel_images(
        [img_path], cfg, Path("m.pt"), FakeQwen(error=RuntimeError("kaput")), sam=FakeSam(),
        yolo_factory=_yolo_factory(_yolo_res()))
    assert len(warnings) == 1 and "IMG_01.jpg" in warnings[0] and "RuntimeError" in warnings[0]
    assert len(project["images"][0]["racimos"]) == 1


def test_prelabel_falls_back_when_sam_fails(img_path, cfg):
    class BadSam:
        def __call__(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    project, warnings = prelabel_images(
        [img_path], cfg, Path("m.pt"), FakeQwen(boxes=[(10, 10, 190, 90)]), sam=BadSam(),
        yolo_factory=_yolo_factory(_yolo_res()))
    assert len(warnings) == 1 and "IMG_01.jpg" in warnings[0]
    assert len(project["images"][0]["racimos"]) == 1


def test_prelabel_skips_corrupt_image(tmp_path, img_path, cfg):
    bad = tmp_path / "AAA_trencada.jpg"
    bad.write_text("no sóc una imatge", encoding="utf-8")
    seen = []
    project, warnings = prelabel_images(
        [bad, img_path], cfg, Path("m.pt"), None, yolo_factory=_yolo_factory(_yolo_res()),
        progress=lambda i, n, name: seen.append((i, n, name)))
    assert [i["nombre"] for i in project["images"]] == ["IMG_01.jpg"]
    assert len(warnings) == 1 and "AAA_trencada.jpg" in warnings[0]
    assert seen == [(1, 2, "AAA_trencada.jpg"), (2, 2, "IMG_01.jpg")]


def test_prelabel_yolo_failure_skips_image(img_path, cfg):
    class Boom:
        def predict(self, *a, **k):
            raise RuntimeError("kaput")

    project, warnings = prelabel_images([img_path], cfg, Path("m.pt"), None,
                                        yolo_factory=lambda p: Boom())
    assert project["images"] == [] and "RuntimeError" in warnings[0]


def test_prelabel_chunks(tmp_path, cfg):
    paths = []
    for n in range(5):
        p = tmp_path / f"i{n}.jpg"
        Image.new("RGB", (30, 30)).save(p)
        paths.append(p)
    got = []
    project, _ = prelabel_images(paths, cfg, None, None, per_file=2,
                                 on_chunk=lambda pr, k: got.append((k, [i["nombre"] for i in pr["images"]])))
    assert got == [(1, ["i0.jpg", "i1.jpg"]), (2, ["i2.jpg", "i3.jpg"]), (3, ["i4.jpg"])]
    assert project["images"] == []
