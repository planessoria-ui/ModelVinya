import pytest

from mvlocal.__main__ import main

COMMANDS = ["convert", "train", "predict", "prelabel", "review"]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_help_exits_zero(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        main([cmd, "--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def _cfg(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(f"paths:\n  data: {tmp_path / 'data'}\n", encoding="utf-8")
    return str(p)


def test_predict_missing_images_dir(tmp_path, capsys):
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(tmp_path / "nope")])
    assert code == 1
    assert "No s'ha trobat" in capsys.readouterr().err


def test_predict_missing_model(tmp_path, capsys):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "a.jpg").write_bytes(b"x")
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(imgs)])
    assert code == 1
    assert "No s'ha trobat el model" in capsys.readouterr().err


def test_convert_missing_project(tmp_path, capsys):
    code = main(["--config", _cfg(tmp_path), "convert", "--project", str(tmp_path / "x.json")])
    assert code == 1
    assert "No s'ha trobat" in capsys.readouterr().err


def test_train_missing_dataset(tmp_path, capsys):
    code = main(["--config", _cfg(tmp_path), "train"])
    assert code == 1
    assert "No s'ha trobat" in capsys.readouterr().err


def test_review_missing_project(tmp_path, capsys):
    code = main(["--config", _cfg(tmp_path), "review", "--project", str(tmp_path / "x.json")])
    assert code == 1
    assert "No s'ha trobat" in capsys.readouterr().err


def test_review_rules_only(tmp_path, capsys):
    from mvlocal.project import new_image, new_project, save_project
    img = new_image("a.jpg", 100, 100, None)
    img["bayas"] = [{"cx": 20, "cy": 20, "r": 5}]
    pj = tmp_path / "p.json"
    save_project(new_project([img]), pj)
    out = tmp_path / "rev"
    code = main(["--config", _cfg(tmp_path), "review", "--project", str(pj), "--out", str(out)])
    assert code == 0
    assert (out / "report.csv").exists() and (out / "report.html").exists()


def test_predict_bad_calib(tmp_path, capsys):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "a.jpg").write_bytes(b"x")
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")
    calib = tmp_path / "c.csv"
    calib.write_text("a,b\n1,2\n", encoding="utf-8")
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(imgs),
                 "--model", str(model), "--calib", str(calib)])
    assert code == 1
    assert "missing column" in capsys.readouterr().err


def _no_traceback(capsys, name):
    err = capsys.readouterr().err
    assert name in err and "Traceback" not in err


@pytest.mark.parametrize("cmd", ["convert", "review"])
def test_invalid_project_json(cmd, tmp_path, capsys):
    bad = tmp_path / "dolent.json"
    bad.write_text("{no json", encoding="utf-8")
    code = main(["--config", _cfg(tmp_path), cmd, "--project", str(bad)])
    assert code == 1
    _no_traceback(capsys, "dolent.json")


def test_invalid_config_yaml(tmp_path, capsys):
    bad = tmp_path / "cfg_dolent.yaml"
    bad.write_text("a: [unclosed\n", encoding="utf-8")
    code = main(["--config", str(bad), "convert", "--project", "x.json"])
    assert code == 1
    _no_traceback(capsys, "cfg_dolent.yaml")


@pytest.mark.slow
def test_predict_corrupt_image(tmp_path, capsys, caplog, smoke_model):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "trencada.jpg").write_text("no sóc una imatge", encoding="utf-8")
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(imgs),
                 "--model", str(smoke_model)])
    assert code == 1
    assert "trencada.jpg" in caplog.text  # per-image warning
    err = capsys.readouterr().err
    assert "Traceback" not in err and "Cap imatge" in err


def _project_with(tmp_path, images):
    from mvlocal.project import new_project, save_project
    pj = tmp_path / "p.json"
    save_project(new_project(images), pj)
    return pj


def test_empty_string_options_mean_not_given(tmp_path, capsys):
    from mvlocal.project import new_image
    img = new_image("a.jpg", 100, 100, None)
    img["bayas"] = [{"cx": 20, "cy": 20, "r": 5}]
    pj = _project_with(tmp_path, [img])
    out = tmp_path / "rev"
    code = main(["--config", _cfg(tmp_path), "review", "--project", str(pj), "--images", "",
                 "--model", "", "--out", str(out)])
    assert code == 0 and (out / "report.csv").exists()
    assert "[1/1] a.jpg" in capsys.readouterr().out


def test_review_missing_images_folder_only_warns(tmp_path, capsys):
    from mvlocal.project import new_image
    img = new_image("a.jpg", 100, 100, None)
    img["bayas"] = [{"cx": 20, "cy": 20, "r": 5}]
    pj = _project_with(tmp_path, [img])
    code = main(["--config", _cfg(tmp_path), "review", "--project", str(pj),
                 "--images", str(tmp_path / "no_existeix"), "--out", str(tmp_path / "rev")])
    assert code == 0
    assert "Avís" in capsys.readouterr().out


def test_review_bad_image_does_not_abort(tmp_path, capsys):
    from mvlocal.project import new_image
    bad = new_image("dolenta.jpg", 100, 100, None)
    bad["bayas"] = [{"cy": 20, "r": 5}]  # no cx
    good = new_image("bona.jpg", 100, 100, None)
    good["bayas"] = [{"cx": 20, "cy": 20, "r": 5}]
    pj = _project_with(tmp_path, [bad, good])
    out = tmp_path / "rev"
    code = main(["--config", _cfg(tmp_path), "review", "--project", str(pj), "--out", str(out)])
    assert code == 0
    cap = capsys.readouterr()
    assert "dolenta.jpg" in cap.out and "Traceback" not in cap.err
    assert "bona.jpg" in (out / "report.csv").read_text(encoding="utf-8")


def test_predict_empty_project_and_model_ignored(tmp_path, capsys):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "a.jpg").write_bytes(b"x")
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(imgs),
                 "--project", "", "--model", "", "--calib", ""])
    assert code == 1  # reaches the "model not found" check, not a project/calib error
    assert "No s'ha trobat el model" in capsys.readouterr().err


def test_prelabel_without_model_and_qwen_fails(tmp_path, capsys):
    from PIL import Image
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    Image.new("RGB", (30, 30)).save(imgs / "a.jpg")
    code = main(["--config", _cfg(tmp_path), "prelabel", "--images", str(imgs), "--no-qwen"])
    assert code == 1
    assert "res per pre-etiquetar" in capsys.readouterr().err
    assert not (tmp_path / "data" / "prelabel").exists() or not list((tmp_path / "data" / "prelabel").iterdir())


@pytest.mark.parametrize("per_file,expected", [(2, 3), (30, 1)])
def test_prelabel_per_file_naming(tmp_path, capsys, caplog, monkeypatch, per_file, expected):
    from PIL import Image
    import mvlocal.__main__ as m

    class FakeQwen:
        def available(self):
            return True

        def detect_clusters(self, img):
            return []

    monkeypatch.setattr(m, "_make_qwen", lambda cfg: FakeQwen())
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for n in range(5):
        Image.new("RGB", (30, 30)).save(imgs / f"i{n}.jpg")
    (imgs / "trencada.jpg").write_text("no sóc una imatge", encoding="utf-8")
    out = tmp_path / "pl"
    code = main(["--config", _cfg(tmp_path), "prelabel", "--images", str(imgs),
                 "--out", str(out), "--per-file", str(per_file)])
    assert code == 0
    files = sorted(p.name for p in out.glob("projecte_prelabel_*.json"))
    assert files == [f"projecte_prelabel_{k:02d}.json" for k in range(1, expected + 1)]
    cap = capsys.readouterr()
    assert "[6/6] trencada.jpg" in cap.out and "projecte_prelabel_01.json" in cap.out
    assert "trencada.jpg" in caplog.text  # warning, no traceback
    assert "Traceback" not in cap.err


def test_train_workers_default_is_none():
    from mvlocal.config import load_config
    assert load_config()["train"]["workers"] is None
