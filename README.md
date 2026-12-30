# Construction safety detector

> Status: data checked and split, training set up and timed; no model trained yet. See [PLAN.md](PLAN.md).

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

uv run python -m safety_detector.download     # data and pretrained weights, about 0.8 GB
uv run python -m safety_detector.prepare      # check, split and shrink the images
uv run python -m safety_detector.timing nano  # time 50 training steps
uv run python -m safety_detector.train nano --minutes 60  # repeat to continue
```
Training runs on the processor with 4 threads. It saves after every epoch and stops when less than 2.5 GB of memory is free.

## Results
Not measured yet. Baseline: YOLOX-Nano, pretrained on COCO, with the library's default settings except for a short schedule.
Metrics and their definitions are in `src/safety_detector/metrics.py`: AP per class, recall on missing helmets, and false alarms per image,
each with a 95% bootstrap interval over images.

## Failure examples
Not measured yet.

## Limitations
Not a certified safety system. The main test has 75 bare heads in 33 photos, and some people in it have no label, so scores will be uncertain.
All data problems found are in [docs/DATA.md](docs/DATA.md).

## Data and models
Every download, with source and licence, is listed in [DOWNLOADS.md](DOWNLOADS.md).
Data: construction-safety-gsnvb (Roboflow 100) and Ultralytics Construction-PPE, both stated as CC BY 4.0; the first contains photos with
stock agency watermarks, see [docs/DATA.md](docs/DATA.md). Detector: YOLOX (Apache-2.0) trained with
[LibreYOLO](https://github.com/LibreYOLO/libreyolo) (MIT).

## Licence
Not chosen yet.
