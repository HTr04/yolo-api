from __future__ import annotations

from typing import Any


def export_model(*, model: str, fmt: str = "onnx", imgsz: int = 640, half: bool = False) -> Any:
    from ultralytics import YOLO

    yolo = YOLO(model)
    return yolo.export(format=fmt, imgsz=imgsz, half=half)
