# filename: src/yolo_api/cli.py
from __future__ import annotations

import sys
from typing import Any

import click
from rich.console import Console

console = Console()


@click.group(help="YOLO API CLI (Ultralytics YOLOv8)")  # type: ignore[misc]
def cli() -> None:
    """Root CLI group."""


@cli.command("train", help="Train a YOLO model")  # type: ignore[misc]
@click.option("--data", type=click.Path(exists=True), required=True, help="Dataset YAML")  # type: ignore[misc]
@click.option("--model", default="yolov8n.pt", show_default=True)  # type: ignore[misc]
@click.option("--epochs", default=100, show_default=True, type=int)  # type: ignore[misc]
@click.option("--imgsz", default=640, show_default=True, type=int)  # type: ignore[misc]
@click.option("--batch", default=16, show_default=True, type=int)  # type: ignore[misc]
@click.option("--device", default=None, help="Device index or 'cpu'")  # type: ignore[misc]
@click.option("--project", default="runs/train", show_default=True)  # type: ignore[misc]
@click.option("--name", default="exp", show_default=True)  # type: ignore[misc]
def main_train(
    data: str,
    model: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str | None,
    project: str,
    name: str,
) -> None:
    """Train command."""
    try:
        from yolo_api.commands.train import train

        train(
            data=data,
            model=model,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            project=project,
            name=name,
        )
        console.print("[green]Training finished.[/green]")
    except Exception as e:
        console.print(f"[red]Training failed:[/red] {e}")
        sys.exit(1)


@cli.command("eval", help="Evaluate/validate a YOLO model")  # type: ignore[misc]
@click.option("--data", type=click.Path(exists=True), required=True)  # type: ignore[misc]
@click.option("--model", type=click.Path(exists=True), required=True)  # type: ignore[misc]
@click.option("--imgsz", default=640, show_default=True, type=int)  # type: ignore[misc]
@click.option("--batch", default=16, show_default=True, type=int)  # type: ignore[misc]
@click.option("--device", default=None)  # type: ignore[misc]
def main_eval(
    data: str,
    model: str,
    imgsz: int,
    batch: int,
    device: str | None,
) -> None:
    """Eval command."""
    try:
        from yolo_api.commands.eval import evaluate

        _metrics: Any = evaluate(data=data, model=model, imgsz=imgsz, batch=batch, device=device)
        console.print("[green]Evaluation finished.[/green]")
    except Exception as e:
        console.print(f"[red]Evaluation failed:[/red] {e}")
        sys.exit(1)


@cli.command("export", help="Export a YOLO model")  # type: ignore[misc]
@click.option("--model", type=click.Path(exists=True), required=True)  # type: ignore[misc]
@click.option(  # type: ignore[misc]
    "--format",
    "fmt",
    default="onnx",
    show_default=True,
    type=click.Choice(["onnx", "openvino", "engine", "torchscript", "coreml", "tflite"]),
)
@click.option("--imgsz", default=640, show_default=True, type=int)  # type: ignore[misc]
@click.option("--half", is_flag=True, default=False, show_default=True)  # type: ignore[misc]
def main_export(model: str, fmt: str, imgsz: int, half: bool) -> None:
    """Export command."""
    try:
        from yolo_api.commands.export import export_model

        output: Any = export_model(model=model, fmt=fmt, imgsz=imgsz, half=half)
        console.print(f"[green]Export finished.[/green] Output: {output}")
    except Exception as e:
        console.print(f"[red]Export failed:[/red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    cli()
