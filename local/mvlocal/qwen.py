"""Client for Qwen (vision) served by a local Ollama instance."""
import base64
import io
import json
import math

import requests
from PIL import Image

CLUSTER_PROMPT = (
    "Locate every grape cluster (bunch) in the image. Return JSON "
    "{\"racimos\":[{\"bbox\":[x0,y0,x1,y1]}]} with coordinates normalized to "
    "0-1000. Include partially visible clusters. Return an empty list if there are none."
)
BERRY_PROMPT = (
    "Is the object in the centre of this crop a single grape berry? Answer JSON "
    "{\"es_baya\": true|false, \"motiu\": \"short reason\"}."
)
CLUSTER_SCHEMA = {
    "type": "object",
    "properties": {"racimos": {"type": "array", "items": {
        "type": "object",
        "properties": {"bbox": {"type": "array", "items": {"type": "number"},
                                "minItems": 4, "maxItems": 4}},
        "required": ["bbox"]}}},
    "required": ["racimos"],
}
BERRY_SCHEMA = {
    "type": "object",
    "properties": {"es_baya": {"type": "boolean"}, "motiu": {"type": "string"}},
    "required": ["es_baya", "motiu"],
}
MIN_BOX_PX = 2


class QwenError(Exception):
    pass


def parse_boxes(text, w, h, coord_mode):
    """Parse the model's JSON into boxes in pixels of the w x h image sent."""
    if coord_mode == "norm1000":
        sx, sy = w / 1000.0, h / 1000.0
    elif coord_mode == "pixels":
        sx = sy = 1.0
    else:
        raise ValueError(f"unknown coord_mode: {coord_mode!r}")
    try:
        data = json.loads(text)
        items = data["racimos"]
        out = []
        for it in items:
            x0, y0, x1, y1 = (float(v) for v in it["bbox"])
            if all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                out.append((x0 * sx, y0 * sy, x1 * sx, y1 * sy))
    except (ValueError, KeyError, TypeError, OverflowError) as e:
        raise QwenError(f"invalid cluster response: {e}") from e
    boxes = []
    for x0, y0, x1, y1 in out:
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 - x0 > MIN_BOX_PX and y1 - y0 > MIN_BOX_PX:
            boxes.append((x0, y0, x1, y1))
    return boxes


class QwenClient:
    def __init__(self, host, model, timeout, max_side, coord_mode):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_side = max_side
        self.coord_mode = coord_mode

    def available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            if r.status_code != 200:
                return False
            names = set()
            for m in r.json().get("models", []):
                names.add(m.get("name"))
                names.add(m.get("model"))
            return self.model in names
        except Exception:
            return False

    def _encode(self, img):
        img = img.convert("RGB")
        scale = min(1.0, self.max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((max(1, round(img.width * scale)),
                              max(1, round(img.height * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii"), img.size

    def _chat(self, prompt, b64, schema):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            "stream": False,
            "think": False,
            "format": schema,
            "options": {"temperature": 0},
        }
        try:
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        except requests.RequestException as e:
            raise QwenError(f"request failed: {e}") from e
        if r.status_code != 200:
            raise QwenError(f"HTTP {r.status_code}")
        try:
            return r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            raise QwenError(f"malformed response: {e}") from e

    def _with_retry(self, fn):
        last = None
        for _ in range(2):
            try:
                return fn()
            except QwenError as e:
                last = e
        raise last

    def detect_clusters(self, img):
        b64, (sw, sh) = self._encode(img)
        ow, oh = img.size

        def attempt():
            text = self._chat(CLUSTER_PROMPT, b64, CLUSTER_SCHEMA)
            return parse_boxes(text, sw, sh, self.coord_mode)

        boxes = self._with_retry(attempt)
        fx, fy = ow / sw, oh / sh
        return [(x0 * fx, y0 * fy, x1 * fx, y1 * fy) for x0, y0, x1, y1 in boxes]

    def is_berry(self, crop):
        b64, _ = self._encode(crop)

        def attempt():
            text = self._chat(BERRY_PROMPT, b64, BERRY_SCHEMA)
            try:
                d = json.loads(text)
                es, motiu = d["es_baya"], d["motiu"]
            except (ValueError, KeyError, TypeError) as e:
                raise QwenError(f"invalid berry response: {e}") from e
            if not isinstance(es, bool):
                raise QwenError("es_baya is not a bool")
            return {"es_baya": es, "motiu": str(motiu)}

        return self._with_retry(attempt)
