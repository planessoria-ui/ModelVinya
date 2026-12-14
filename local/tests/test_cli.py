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
def test_predict_corrupt_image(tmp_path, capsys, smoke_model):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    (imgs / "trencada.jpg").write_text("no sóc una imatge", encoding="utf-8")
    code = main(["--config", _cfg(tmp_path), "predict", "--images", str(imgs),
                 "--model", str(smoke_model)])
    assert code == 1
    _no_traceback(capsys, "trencada.jpg")
