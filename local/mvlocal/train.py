"""Train YOLO26n-seg and export helpers (thin wrappers over ultralytics)."""
import shutil
from pathlib import Path


def train(data_yaml: Path, cfg: dict, epochs: int | None = None) -> Path:
    from ultralytics import YOLO

    t = cfg["train"]
    data = Path(cfg["paths"]["data"])
    kwargs = {}
    if t.get("workers") is not None:
        kwargs["workers"] = t["workers"]
    model = YOLO(t["model"])
    model.train(
        data=str(data_yaml), imgsz=t["imgsz"], batch=t["batch"],
        epochs=epochs if epochs is not None else t["epochs"],
        patience=t["patience"], project=str(data / "runs"), name="seg",
        exist_ok=False, **kwargs,
    )
    best = Path(model.trainer.best)
    dest = data / "models" / "best.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    return dest


def export_onnx(model_path: Path, imgsz: int) -> Path:
    from ultralytics import YOLO

    out = YOLO(str(model_path)).export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    return Path(out)
