import csv

from mvlocal.config import load_config
from mvlocal.qwen import QwenError
from mvlocal.review import check_rules, compare_with_model, qwen_verify, write_report

SQUARE = {"puntos": [[0, 0], [10, 0], [10, 10], [0, 10]], "closed": True}


def mk(bayas, racimos=(SQUARE,), escala=0.1, nombre="a.jpg"):
    return {"nombre": nombre, "bayas": bayas, "racimos": list(racimos), "escala_mm_px": escala}


def kinds(issues, tipo):
    return [i for i in issues if i["tipo"] == tipo]


def test_rule_outside():
    cfg = load_config()
    out = check_rules(mk([{"cx": 5, "cy": 5, "r": 1}, {"cx": 50, "cy": 50, "r": 1}]), cfg)
    f = kinds(out, "fora_racim")
    assert len(f) == 1 and f[0]["baya_idx"] == 1 and f[0]["cx"] == 50
    out = check_rules(mk([{"cx": 50, "cy": 50, "r": 1}], racimos=[]), cfg)
    assert not kinds(out, "fora_racim") and len(kinds(out, "sense_racim")) == 1


def test_rule_degenerate_racimo_is_not_valid():
    cfg = load_config()
    two = {"puntos": [[0, 0], [10, 10]], "closed": True}
    out = check_rules(mk([{"cx": 50, "cy": 50, "r": 1}], racimos=[two]), cfg)
    assert not kinds(out, "fora_racim") and len(kinds(out, "sense_racim")) == 1


def test_rule_scale():
    cfg = load_config()
    assert len(kinds(check_rules(mk([], escala=None), cfg), "sense_escala")) == 1
    assert not kinds(check_rules(mk([]), cfg), "sense_escala")


def test_rule_duplicate():
    cfg = load_config()
    same = [{"cx": 5, "cy": 5, "r": 2}, {"cx": 5, "cy": 5, "r": 2}]
    d = kinds(check_rules(mk(same), cfg), "duplicada")
    assert len(d) == 1 and d[0]["baya_idx"] == 1 and "0" in d[0]["detall"]
    apart = [{"cx": 5, "cy": 5, "r": 2}, {"cx": 11, "cy": 5, "r": 2}]
    assert not kinds(check_rules(mk(apart, racimos=[]), cfg), "duplicada")


def test_rule_radius_outlier():
    cfg = load_config()
    # 9 + 1 outlier sits exactly at z=3.0 (max possible for n=10), so use 14 + 1
    bayas = [{"cx": 20 * i, "cy": 0, "r": 10} for i in range(14)] + [{"cx": 400, "cy": 0, "r": 40}]
    out = kinds(check_rules(mk(bayas, racimos=[]), cfg), "radi_anomal")
    assert [i["baya_idx"] for i in out] == [14]


def test_compare_with_model():
    cfg = load_config()
    bayas = [{"cx": 20 * i, "cy": 0, "r": 8} for i in range(10)]
    preds = [{"cx": 20 * i + 1, "cy": 0, "r": 8, "conf": 0.5} for i in range(10)]
    preds += [{"cx": 1000 + 20 * i, "cy": 0, "r": 8, "conf": 0.9} for i in range(3)]
    out = compare_with_model(mk(bayas), preds, cfg)
    assert len(kinds(out, "diferencia_comptatge")) == 1
    assert kinds(out, "diferencia_comptatge")[0]["baya_idx"] is None
    assert len(kinds(out, "possible_oblit")) == 3
    assert not kinds(out, "sense_prediccio")


def test_compare_unmatched_annotation_and_low_conf():
    cfg = load_config()
    bayas = [{"cx": 0, "cy": 0, "r": 8}, {"cx": 100, "cy": 0, "r": 8}]
    preds = [{"cx": 0, "cy": 0, "r": 8, "conf": 0.9}, {"cx": 300, "cy": 0, "r": 8, "conf": 0.3}]
    out = compare_with_model(mk(bayas), preds, cfg)
    assert [i["baya_idx"] for i in kinds(out, "sense_prediccio")] == [1]
    assert not kinds(out, "possible_oblit")
    assert not kinds(out, "diferencia_comptatge")  # |2-2| == 0


class FakeQwen:
    def __init__(self, fail=False):
        self.calls = 0
        self.fail = fail

    def is_berry(self, crop):
        self.calls += 1
        assert crop.size[0] == crop.size[1]
        if self.fail:
            raise QwenError("x")
        return {"es_baya": True, "motiu": "ok"}


def issue(i, cx=50.0):
    return {"nombre": "a", "tipo": "duplicada", "baya_idx": i, "cx": cx, "cy": 50.0,
            "r": 5.0 if cx is not None else None, "detall": ""}


def test_qwen_verify_limits_crops():
    from PIL import Image
    q = FakeQwen()
    issues = [issue(i) for i in range(50)] + [issue(None, cx=None)]
    out = qwen_verify(issues, Image.new("RGB", (100, 100)), q, 30)
    assert q.calls == 30 and len(out) == 51
    assert sum("es_baya" in i for i in out) == 30
    assert "es_baya" not in out[30] and "es_baya" not in out[50]


def test_qwen_verify_error():
    from PIL import Image
    out = qwen_verify([issue(0)], Image.new("RGB", (100, 100)), FakeQwen(fail=True), 5)
    assert out[0]["es_baya"] is None and out[0]["motiu"] == "error"


def test_write_report(tmp_path):
    issues = [issue(0), dict(issue(1), nombre="<b>&x.jpg", detall="a<b", es_baya=True, motiu="ok")]
    csv_p, html_p = write_report(issues, tmp_path / "sub" / "out", thumbs={0: "QUJD"})
    assert csv_p.exists() and html_p.exists()
    rows = list(csv.reader(csv_p.open(encoding="utf-8")))
    assert rows[0] == ["nombre", "tipo", "baya_idx", "cx", "cy", "r", "detall", "es_baya", "motiu"]
    assert len(rows) == 3
    html = html_p.read_text(encoding="utf-8")
    assert "&lt;b&gt;&amp;x.jpg" in html and "<b>&x" not in html
    assert "data:image/jpeg;base64,QUJD" in html


def test_write_report_empty(tmp_path):
    csv_p, html_p = write_report([], tmp_path)
    assert next(csv.reader(csv_p.open())) [0] == "nombre" and html_p.exists()


def test_qwen_verify_crop_outside_image():
    from PIL import Image
    q = FakeQwen()
    far = issue(0, cx=500.0)  # centre way beyond the 100 px image: crop would be inverted
    out = qwen_verify([far, issue(1)], Image.new("RGB", (100, 100)), q, 5)
    assert out[0]["es_baya"] is None and out[0]["motiu"] == "fora de la imatge"
    assert q.calls == 1 and "es_baya" in out[1]


def test_qwen_verify_unexpected_exception():
    from PIL import Image

    class Boom:
        def is_berry(self, crop):
            raise ValueError("kaput")

    out = qwen_verify([issue(0)], Image.new("RGB", (100, 100)), Boom(), 5)
    assert out[0]["es_baya"] is None and out[0]["motiu"] == "error"
