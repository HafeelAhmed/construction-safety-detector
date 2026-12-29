# Construction safety detector

> Status: set up, nothing measured yet. See [PLAN.md](PLAN.md).

## Problem
Missing helmets and vests are a safety risk on construction sites.

## What it will do
- Detects people, helmets and vests in an image.
- Highlights people who appear to be missing either item.

## Demo
Not built yet.

## Architecture
Diagram to be added with the first working version.

- **Python:** Python 3.12, PyTorch, a pretrained object detector, ONNX.
- **C++:** Box post-processing (overlap filtering, matching helmets and vests to people), compiled to WebAssembly for the browser and tested natively. Added in milestone 5.

## Setup
Needs [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 if it is missing.

```
uv sync                 # install
uv run pytest           # test
uv run ruff check .     # lint
uv run ruff format --check .
uv run mypy src tests   # types
```

## Results
Not measured yet. Baseline: the smallest pretrained detector with default training settings.

## Failure examples
Not measured yet.

## Limitations
Not a certified safety system.

## Data and models
Every download, with source and licence, is listed in [DOWNLOADS.md](DOWNLOADS.md).

## Licence
Not chosen yet.
