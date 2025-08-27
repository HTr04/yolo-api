from typing import Any


def evaluate(
    *, data: str, model: str, imgsz: int = 640, batch: int = 16, device: str | None = None
) -> Any:
    from ultralytics import YOLO

    yolo = YOLO(model)
    results = yolo.val(data=data, imgsz=imgsz, batch=batch, device=device)
    return results
