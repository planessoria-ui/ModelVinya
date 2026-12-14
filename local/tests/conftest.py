import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def smoke_model(tmp_path_factory):
    """Train 1 epoch on a tiny synthetic dataset; returns the best.pt path."""
    import numpy as np
    from PIL import Image, ImageDraw

    from mvlocal.config import load_config
    from mvlocal.convert import build_dataset
    from mvlocal.project import image_to_data_url, new_image, new_project, save_project
    from mvlocal.train import train

    root = tmp_path_factory.mktemp("smoke")
    rng = np.random.default_rng(0)
    images = []
    for i in range(6):
        im = Image.new("RGB", (256, 256), (90, 70, 50))
        d = ImageDraw.Draw(im)
        bayas = []
        for _ in range(6):
            cx, cy = (int(v) for v in rng.integers(60, 196, 2))
            d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(40, 160, 60))
            bayas.append({"cx": cx, "cy": cy, "r": 10})
        img = new_image(f"s{i}.jpg", 256, 256, image_to_data_url(im))
        img["bayas"] = bayas
        img["racimos"] = [{"puntos": [[40, 40], [216, 40], [216, 216], [40, 216]], "closed": True}]
        images.append(img)
    pj = root / "p.json"
    save_project(new_project(images), pj)
    ds = build_dataset([pj], root / "ds")
    assert ds["train"] > 0
    cfg = load_config()
    cfg["paths"]["data"] = str(root / "data")
    cfg["train"].update(imgsz=256, batch=2, workers=0)
    return train(root / "ds" / "data.yaml", cfg, epochs=1)
