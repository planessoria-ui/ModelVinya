import pytest
import math

from PIL import Image

from mvlocal.convert import build_dataset, circle_to_polygon, image_labels, seg_line
from mvlocal.project import image_to_data_url, new_image, new_project, save_project

POLY = {"puntos": [[10, 10], [90, 10], [90, 90], [10, 90]], "closed": True}


def test_circle_to_polygon():
    pts = circle_to_polygon(50, 40, 10, 24)
    assert len(pts) == 24
    assert pts[0] == (60, 40)
    for x, y in pts:
        assert abs(math.hypot(x - 50, y - 40) - 10) < 1e-6


def test_seg_line_clamps():
    line = seg_line(0, [(-5, 50), (50, 50), (50, 150)], 100, 100)
    assert line.startswith("0 0.000000 0.500000 ")
    assert line.split()[-1] == "1.000000"


def _img(bayas, racimos, w=100, h=100):
    img = new_image("a.jpg", w, h, None)
    img["bayas"] = bayas
    img["racimos"] = racimos
    return img


def test_image_labels_classes():
    img = _img(
        [{"cx": 30, "cy": 30, "r": 5}, {"cx": 60, "cy": 60, "r": 5}],
        [POLY, {"puntos": [[1, 1], [2, 2]], "closed": True},
         {"puntos": [[20, 20], [80, 20], [80, 80]], "closed": False}],
    )
    lines = image_labels(img, 100, 100)
    assert [ln.split()[0] for ln in lines] == ["0", "0", "1", "1"]


def test_labels_rescaled_when_size_differs(caplog):
    img = _img([{"cx": 100, "cy": 50, "r": 10}], [], w=200, h=100)
    with caplog.at_level("WARNING", logger="mvlocal.convert"):
        lines = image_labels(img, 400, 200)
    assert lines[0].split()[1] == "0.550000"
    assert any("size" in r.message.lower() for r in caplog.records)


def test_labels_no_rescale_when_size_missing():
    img = _img([{"cx": 100, "cy": 50, "r": 10}], [], w=0, h=0)
    lines = image_labels(img, 400, 200)
    assert lines[0].split()[1] == "0.275000"


def _save(tmp_path, imgs, name="p.json"):
    p = tmp_path / name
    save_project(new_project(imgs), p)
    return p


def _du_img(name, color):
    im = Image.new("RGB", (100, 80), color)
    img = new_image(name, 100, 80, image_to_data_url(im))
    img["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    return img


def test_build_dataset_from_dataurl(tmp_path):
    p = _save(tmp_path, [_du_img(f"i{i}.jpg", (i * 50, 0, 0)) for i in range(3)])
    out = tmp_path / "ds"
    res = build_dataset([p], out)
    assert res["train"] + res["val"] == 3
    assert res["val"] >= 1
    assert res["skipped"] == []
    assert "nc: 2" in (out / "data.yaml").read_text()
    assert len(list((out / "labels" / "val").glob("*.txt"))) == res["val"]
    assert len(list((out / "images" / "train").glob("*.jpg"))) == res["train"]


def test_build_dataset_finds_images_by_stem(tmp_path):
    imgs_dir = tmp_path / "images"
    imgs_dir.mkdir()
    Image.new("RGB", (100, 80), "green").save(imgs_dir / "img_01.jpg")
    img = new_image("C:\\fotos\\IMG_01.JPG", 100, 80, None)
    img["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    p = _save(tmp_path, [img])
    res = build_dataset([p], tmp_path / "ds", images_dir=imgs_dir)
    assert res["train"] + res["val"] == 1
    assert res["skipped"] == []


def test_build_dataset_skips_missing_image(tmp_path):
    img = new_image("nope.jpg", 100, 80, None)
    img["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    p = _save(tmp_path, [img])
    res = build_dataset([p], tmp_path / "ds", images_dir=tmp_path)
    assert res["skipped"] == ["nope.jpg"]
    assert res["train"] + res["val"] == 0


def test_build_dataset_skips_unannotated_and_dedups_stems(tmp_path):
    empty = _du_img("e.jpg", (1, 1, 1))
    empty["bayas"] = []
    p1 = _save(tmp_path, [_du_img("same.jpg", (9, 9, 9)), empty], "a.json")
    p2 = _save(tmp_path, [_du_img("same.png", (200, 0, 0))], "b.json")
    out = tmp_path / "ds"
    res = build_dataset([p1, p2], out)
    assert res["train"] + res["val"] == 2
    assert res["skipped"] == ["e.jpg"]
    names = sorted(f.stem for d in ("train", "val") for f in (out / "images" / d).glob("*.jpg"))
    assert names == ["same", "same_1"]


def test_build_dataset_preserves_unrelated_and_clears_stale(tmp_path):
    out = tmp_path / "ds"
    (out / "images" / "originals").mkdir(parents=True)
    keep = out / "images" / "originals" / "x.jpg"
    keep.write_bytes(b"x")
    p = _save(tmp_path, [_du_img(f"i{i}.jpg", (i * 50, 0, 0)) for i in range(3)])
    build_dataset([p], out)
    p2 = _save(tmp_path, [_du_img("only.jpg", (5, 5, 5))], "q.json")
    res = build_dataset([p2], out)
    assert keep.read_bytes() == b"x"
    files = [f.stem for d in ("train", "val") for f in (out / "images" / d).glob("*.jpg")]
    assert files == ["only"] and res["train"] + res["val"] == 1


def test_build_dataset_rejects_images_dir_inside_out(tmp_path):
    out = tmp_path / "ds"
    src = out / "images" / "train"
    src.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(src / "a.jpg")
    img = new_image("a.jpg", 10, 10, None)
    img["bayas"] = [{"cx": 5, "cy": 5, "r": 2}]
    p = _save(tmp_path, [img])
    with pytest.raises(ValueError):
        build_dataset([p], out, images_dir=src)
    assert (src / "a.jpg").exists()


@pytest.mark.parametrize("names", [["a.jpg", "a.png", "a_1.jpg"], ["IMG_01.jpg", "img_01.png"]])
def test_build_dataset_unique_names(tmp_path, names):
    p = _save(tmp_path, [_du_img(n, (i * 40, 0, 0)) for i, n in enumerate(names)])
    out = tmp_path / "ds"
    res = build_dataset([p], out)
    files = [f.name.lower() for d in ("train", "val") for f in (out / "images" / d).glob("*.jpg")]
    assert len(files) == len(set(files)) == len(names) == res["train"] + res["val"]


def test_build_dataset_skips_bad_dataurl_and_corrupt_image(tmp_path, caplog):
    bad_url = new_image("malament.jpg", 100, 80, "data:image/jpeg;base64,@@@@")
    bad_url["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    no_comma = new_image("senseComa.jpg", 100, 80, "nomesText")
    no_comma["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    corrupt = new_image("trencada.jpg", 100, 80, "data:image/jpeg;base64,AAAA")
    corrupt["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    p = _save(tmp_path, [bad_url, no_comma, corrupt, _du_img("bona.jpg", (0, 200, 0)),
                         _du_img("bona2.jpg", (0, 100, 0))])
    seen = []
    res = build_dataset([p], tmp_path / "ds", progress=lambda i, n, name: seen.append((i, n)))
    assert res["train"] + res["val"] == 2
    assert res["skipped"] == ["malament.jpg", "senseComa.jpg", "trencada.jpg"]
    assert "malament.jpg" in caplog.text and seen[-1] == (5, 5)


def test_build_dataset_skips_corrupt_file_on_disk(tmp_path):
    imgs_dir = tmp_path / "images"
    imgs_dir.mkdir()
    (imgs_dir / "x.jpg").write_text("no sóc una imatge", encoding="utf-8")
    img = new_image("x.jpg", 100, 80, None)
    img["bayas"] = [{"cx": 50, "cy": 40, "r": 10}]
    res = build_dataset([_save(tmp_path, [img])], tmp_path / "ds", images_dir=imgs_dir)
    assert res["skipped"] == ["x.jpg"]
