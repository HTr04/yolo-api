# Contributing

Thanks for helping improve **yolo-api**!

## Dev setup
1. Python 3.11.2
2. Create venv and activate
3. `pip install -r requirements-dev.txt`
4. `pre-commit install`
5. `pip install -e .`

## Workflow
- Create a feature branch.
- Run ruff/black/mypy/pytest locally.
- Open a PR; CI must pass.

## Data & models
- Do **not** commit private datasets.
- Use Git LFS for `.pt`, `.onnx`, `.engine`, `.mp4`.
