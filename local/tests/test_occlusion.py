import warnings

import pytest

from mvlocal.occlusion import apply_occlusion, fit_occlusion, load_calibration_csv


def test_fit_factor_when_few_samples():
    m = fit_occlusion([10, 20, 30, 40], [12, 25, 33, 50])
    assert m["method"] == "factor"
    assert m["n"] == 4
    assert abs(m["FO"] - 120 / 100) < 1e-9


def test_fit_linear_when_better():
    nv = [10, 20, 30, 40, 50, 60]
    m = fit_occlusion(nv, [2 * v + 5 for v in nv])
    assert m["method"] == "linear"
    assert abs(m["a"] - 2) < 1e-6 and abs(m["b"] - 5) < 1e-6
    assert m["mae"] < 1e-6


def test_apply_never_below_visible():
    assert apply_occlusion(10, {"method": "factor", "FO": 0.5}) == 10


def test_apply_none_model():
    assert apply_occlusion(10, None) is None


def test_apply_linear():
    assert apply_occlusion(10, {"method": "linear", "a": 2, "b": 5}) == 25


def test_load_calibration_skips_empty(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("image,N_visible,N_total_real\na,10,15\nb,,20\nc,30,\nd,0,5\ne,8,0\nf,20,26\n",
                 encoding="utf-8")
    assert load_calibration_csv(p) == ([10.0, 20.0], [15.0, 26.0])


def test_load_calibration_bom_first_column(tmp_path):
    p = tmp_path / "c.csv"
    p.write_bytes("N_visible,N_total_real\n10,15\n20,26\n".encode("utf-8-sig"))
    assert load_calibration_csv(p) == ([10.0, 20.0], [15.0, 26.0])


def test_load_calibration_semicolon_decimal_comma(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("image;N_visible;N_total_real\na;12,5;15\nb;20;26,5\n", encoding="utf-8")
    assert load_calibration_csv(p) == ([12.5, 20.0], [15.0, 26.5])


def test_load_calibration_missing_column_raises(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("image,N_visible\na,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="N_total_real"):
        load_calibration_csv(p)


def test_load_calibration_logs_skipped(tmp_path, caplog):
    p = tmp_path / "c.csv"
    p.write_text("N_visible,N_total_real\n10,15\n,20\n", encoding="utf-8")
    with caplog.at_level("WARNING", logger="mvlocal.occlusion"):
        load_calibration_csv(p)
    assert "skipped 1" in caplog.text


@pytest.mark.parametrize("nv,nt", [([], []), ([0, 0], [1, 2]), ([1, 2], [1])])
def test_fit_degenerate_raises(nv, nt):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            fit_occlusion(nv, nt)


def test_fit_identical_nv_skips_linear_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = fit_occlusion([10] * 6, [12, 13, 14, 15, 16, 17])
    assert m["method"] == "factor"
