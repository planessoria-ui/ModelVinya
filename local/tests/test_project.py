import json

from PIL import Image

from mvlocal.config import load_config
from mvlocal.project import (
    data_url_to_image, get_racimos, image_to_data_url, load_project,
    new_image, new_project, open_image, save_project,
)

A = {"puntos": [[0, 0], [1, 0], [1, 1]], "closed": True}
B = {"puntos": [[5, 5], [6, 5], [6, 6], [5, 6]], "closed": False}


def test_get_racimos_legacy():
    assert get_racimos({"racimo": A}) == [A]
    assert get_racimos({"racimo": None}) == []
    assert get_racimos({}) == []
    assert get_racimos({"racimos": [A, B]}) == [A, B]


def test_save_load_roundtrip(tmp_path):
    img = new_image("a.jpg", 100, 50, None)
    img["racimos"] = [A, B]
    proj = new_project([img])
    p = tmp_path / "p.json"
    save_project(proj, p)
    raw = json.loads(p.read_text())
    assert len(raw["images"][0]["racimos"]) == 2
    assert raw["images"][0]["racimo"] == raw["images"][0]["racimos"][0]
    assert load_project(p)["images"][0]["racimos"] == [A, B]


def test_save_without_racimos_writes_null(tmp_path):
    proj = new_project([new_image("a.jpg", 10, 10, None)])
    p = tmp_path / "p.json"
    save_project(proj, p)
    raw = json.loads(p.read_text())
    assert raw["images"][0]["racimo"] is None
    assert raw["images"][0]["racimos"] == []


def test_load_legacy_racimo_only(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"images": [{"nombre": "a", "racimo": A}]}))
    assert load_project(p)["images"][0]["racimos"] == [A]


def test_open_image_applies_exif(tmp_path):
    im = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6
    p = tmp_path / "x.jpg"
    im.save(p, exif=exif)
    assert open_image(p).size == (20, 40)


def test_data_url_roundtrip():
    im = Image.new("RGB", (30, 20), "blue")
    s = image_to_data_url(im)
    assert s.startswith("data:image/jpeg;base64,")
    assert data_url_to_image(s).size == (30, 20)


def test_new_image_matches_annotator_keys():
    img = new_image("a.jpg", 10, 20, "data:x")
    assert set(img["ficha"]) == {
        "id_racimo", "fecha", "variedad", "fase_fenologica",
        "tratamiento", "vigor", "orientacion", "sistema_conduccion"}
    assert set(img["verdad"]) == {
        "N_total_real", "Diam_real_mm", "Peso_baya_real_g", "Peso_racimo_real_g"}
    assert img["dataURL"] == "data:x"


def test_load_config_defaults():
    cfg = load_config()
    assert cfg["train"]["imgsz"] == 1024
    assert cfg["review"]["dup_overlap"] == 0.6
    assert cfg["qwen"]["coord_mode"] == "norm1000"


def test_load_config_partial_yaml_merges(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  epochs: 5\n")
    cfg = load_config(p)
    assert cfg["train"]["epochs"] == 5
    assert cfg["train"]["imgsz"] == 1024
