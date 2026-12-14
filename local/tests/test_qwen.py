import json

import pytest
from PIL import Image

from mvlocal import qwen
from mvlocal.config import load_config
from mvlocal.qwen import QwenClient, QwenError, parse_boxes


def _client(**kw):
    q = load_config()["qwen"]
    args = dict(host=q["host"], model=q["model"], timeout=q["timeout"],
                max_side=q["max_side"], coord_mode=q["coord_mode"])
    args.update(kw)
    return QwenClient(**args)


def _txt(*boxes):
    return json.dumps({"racimos": [{"bbox": list(b)} for b in boxes]})


def test_parse_boxes_norm1000():
    out = parse_boxes(_txt([100, 200, 500, 800]), 2000, 1000, "norm1000")
    assert out == [pytest.approx((200, 200, 1000, 800))]


def test_parse_boxes_pixels():
    out = parse_boxes(_txt([10, 20, 50, 80]), 100, 100, "pixels")
    assert out == [pytest.approx((10, 20, 50, 80))]


def test_parse_boxes_swaps_and_clips():
    out = parse_boxes(_txt([900, 900, -50, 100]), 2000, 1000, "norm1000")
    assert len(out) == 1
    x0, y0, x1, y1 = out[0]
    assert (x0, x1) == (0, 1800)
    assert (y0, y1) == (100, 900)


def test_parse_boxes_drops_tiny():
    assert parse_boxes(_txt([10, 10, 10, 10]), 1000, 1000, "norm1000") == []


def test_parse_boxes_invalid_json():
    with pytest.raises(QwenError):
        parse_boxes("not json", 100, 100, "norm1000")


def test_parse_boxes_missing_key():
    with pytest.raises(QwenError):
        parse_boxes('{"foo": []}', 100, 100, "norm1000")


def test_parse_boxes_bad_types():
    with pytest.raises(QwenError):
        parse_boxes('{"racimos": [{"bbox": [1, 2, 3]}]}', 100, 100, "norm1000")


def test_parse_boxes_unknown_mode():
    with pytest.raises(ValueError):
        parse_boxes(_txt([1, 2, 3, 4]), 100, 100, "bogus")


class _Resp:
    def __init__(self, content, status=200):
        self.status_code = status
        self._content = content

    def json(self):
        return {"message": {"content": self._content}}


def test_detect_retries_then_raises(monkeypatch):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        return _Resp("not json")

    monkeypatch.setattr(qwen.requests, "post", fake_post)
    with pytest.raises(QwenError):
        _client().detect_clusters(Image.new("RGB", (64, 64)))
    assert len(calls) == 2


def test_detect_rescales_to_original_and_sends_body(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None, **k):
        seen["url"], seen["body"], seen["timeout"] = url, json, timeout
        return _Resp(_txt([0, 0, 500, 500]))

    monkeypatch.setattr(qwen.requests, "post", fake_post)
    # 2000x1000 original, max_side 1000 -> sent 1000x500
    out = _client(max_side=1000).detect_clusters(Image.new("RGB", (2000, 1000)))
    assert out == [pytest.approx((0, 0, 1000, 500))]
    b = seen["body"]
    assert seen["url"].endswith("/api/chat")
    assert b["stream"] is False and b["think"] is False
    assert b["options"] == {"temperature": 0}
    assert b["messages"][0]["role"] == "user"
    assert len(b["messages"][0]["images"]) == 1


def test_is_berry_ok_and_validation(monkeypatch):
    monkeypatch.setattr(qwen.requests, "post",
                        lambda *a, **k: _Resp('{"es_baya": true, "motiu": 3}'))
    r = _client().is_berry(Image.new("RGB", (32, 32)))
    assert r == {"es_baya": True, "motiu": "3"}
    calls = []

    def bad(*a, **k):
        calls.append(1)
        return _Resp('{"es_baya": "yes", "motiu": "x"}')

    monkeypatch.setattr(qwen.requests, "post", bad)
    with pytest.raises(QwenError):
        _client().is_berry(Image.new("RGB", (32, 32)))
    assert len(calls) == 2


def test_http_error_and_non_200(monkeypatch):
    def boom(*a, **k):
        raise qwen.requests.ConnectionError("down")

    monkeypatch.setattr(qwen.requests, "post", boom)
    with pytest.raises(QwenError):
        _client().detect_clusters(Image.new("RGB", (32, 32)))
    monkeypatch.setattr(qwen.requests, "post", lambda *a, **k: _Resp("", 500))
    with pytest.raises(QwenError):
        _client().is_berry(Image.new("RGB", (32, 32)))


def test_available_never_raises(monkeypatch):
    def boom(*a, **k):
        raise qwen.requests.ConnectionError("down")

    monkeypatch.setattr(qwen.requests, "get", boom)
    assert _client().available() is False


@pytest.mark.ollama
def test_detect_real():
    c = _client()
    if not c.available():
        pytest.skip("Ollama/model not available")
    import time
    from PIL import ImageDraw
    img = Image.new("RGB", (800, 600), (200, 200, 200))
    ImageDraw.Draw(img).ellipse([250, 150, 550, 450], fill=(40, 160, 60))
    t = time.time()
    boxes = c.detect_clusters(img)
    print(f"\nqwen detect_clusters: {time.time() - t:.1f}s boxes={boxes}")
    assert isinstance(boxes, list)
    for b in boxes:
        assert len(b) == 4
        x0, y0, x1, y1 = b
        assert 0 <= x0 < x1 <= 800 and 0 <= y0 < y1 <= 600


def test_parse_boxes_overflow_is_qwen_error():
    with pytest.raises(QwenError):
        parse_boxes('{"racimos":[{"bbox":[1' + "0" * 400 + ",0,10,10]}]}", 100, 100, "pixels")


def test_parse_boxes_drops_nan():
    assert parse_boxes('{"racimos":[{"bbox":[NaN,0,50,50]}]}', 100, 100, "pixels") == []
