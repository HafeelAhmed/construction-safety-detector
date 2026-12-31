"""Scores the trained models and a simple baseline.

Run: uv run python -m safety_detector.evaluate validation   # scores and thresholds, repeat freely
     uv run python -m safety_detector.evaluate final        # test and ppe_test, once
     uv run python -m safety_detector.evaluate copies       # saved test predictions, fewer photos
"""

import argparse
import hashlib
import json
import subprocess
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from libreyolo import LibreYOLO
from PIL import Image

from safety_detector.classes import CLASSES, WARNINGS
from safety_detector.download import MODELS, ROOT
from safety_detector.labels import NO_HELMET, NO_VEST, PERSON
from safety_detector.metrics import Array, choose_threshold, evaluate
from safety_detector.prepare import PROCESSED, find_images, write_json

RESULTS = ROOT / "results"
NAMES = ("baseline", "nano", "tiny")
LOWEST_SCORE = 0.01  # AP needs the weak predictions too
OVERLAP = 0.45  # LibreYOLO's default for removing double boxes
# A bare head wins over a helmet that overlaps it by more; chosen on validation, results/people.json
SAME_HEAD = 0.3
# Test photos with a copy in training, found after the final scoring (docs/DATA.md).
COPIES = ("ppe_0002_", "ppe_0505_")
Predict = Callable[[Path], Array]


def load_split(folder: Path) -> tuple[list[Path], list[Array]]:
    """Images of a prepared split and their true boxes in pixels."""
    images = sorted((folder / "images").glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no images in {folder}; run safety_detector.prepare first")
    truth = []
    for path in images:
        with Image.open(path) as image:
            width, height = image.size
        text = (folder / "labels" / f"{path.stem}.txt").read_text(encoding="utf-8")
        rows = np.array([line.split() for line in text.splitlines()], dtype=float).reshape(-1, 5)
        label, x, y, w, h = rows.T
        corners = [(x - w / 2) * width, (y - h / 2) * height]
        corners += [(x + w / 2) * width, (y + h / 2) * height]
        truth.append(np.column_stack([label, *corners]))
    return images, truth


def detector(weights: Path) -> Predict:
    """Predictions of a YOLOX model as rows of class, score, x1, y1, x2, y2."""
    model = LibreYOLO(str(weights), device="cpu")

    def predict(path: Path) -> Array:
        found = model.predict(str(path), conf=LOWEST_SCORE, iou=OVERLAP)
        boxes = (found[0] if isinstance(found, list) else found).boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 6))
        parts = [boxes.cls, boxes.conf, boxes.xyxy]
        numbers = [np.asarray(torch.as_tensor(part).cpu(), dtype=float) for part in parts]
        return np.column_stack(numbers)

    return predict


def usual_place(truth: list[Array], label: int) -> Array:
    """Median place of a label's box inside its person box (0 to 1), from training data."""
    places = []
    for boxes in truth:
        for person in boxes[boxes[:, 0] == PERSON, 1:]:
            size = person[2:] - person[:2]
            for box in boxes[boxes[:, 0] == label, 1:]:
                middle = (box[:2] + box[2:]) / 2
                if (middle >= person[:2]).all() and (middle <= person[2:]).all():
                    places.append((box - np.tile(person[:2], 2)) / np.tile(size, 2))
    if not places:
        raise ValueError(f"no {CLASSES[label]} box inside a person box")
    return np.asarray(np.median(places, axis=0))


def warn_for_everybody(people: Predict, places: dict[int, Array]) -> Predict:
    """Baseline without training: every person found gets both warnings at the usual place."""

    def predict(path: Path) -> Array:
        found = people(path)
        found = found[found[:, 0] == 0]  # person is class 0 in COCO, as it is here
        rows = [found]
        for label, place in places.items():
            size = np.tile(found[:, 4:] - found[:, 2:4], 2)
            corners = np.tile(found[:, 2:4], 2) + place * size
            rows.append(np.column_stack([np.full(len(found), label), found[:, 1], corners]))
        return np.vstack(rows)

    return predict


def weights_of(name: str) -> Path:
    """Weights file behind a name: the epoch with the best validation mAP."""
    if name == "baseline":
        return MODELS / "LibreYOLOXn.pt"
    return ROOT / "runs" / name / "weights" / "best.pt"


def load(name: str) -> Predict:
    """The predictor behind a name."""
    predict = detector(weights_of(name))
    if name != "baseline":
        return predict
    _, truth = load_split(PROCESSED / "train")
    return warn_for_everybody(predict, {n: usual_place(truth, n) for n in (NO_HELMET, NO_VEST)})


def origin(name: str) -> dict[str, str]:
    """What is needed to trace a result."""
    command = ["git", "rev-parse", "--short", "HEAD"]
    commit = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)  # noqa: S603
    return {
        "date": date.today().isoformat(),
        "commit": commit.stdout.strip(),
        "weights_sha256": hashlib.sha256(weights_of(name).read_bytes()).hexdigest()[:16],
        "splits_sha256": hashlib.sha256(
            (ROOT / "data" / "splits.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()[:16],
    }


def score_validation(name: str) -> dict[str, Any]:
    """Choose the thresholds on validation and score with them.

    Only those of WARNINGS are scored; the page uses the others to decide what to draw.
    """
    images, truth = load_split(PROCESSED / "validation")
    predict = load(name)
    predictions = [predict(path) for path in images]
    chosen = {w: choose_threshold(truth, predictions, CLASSES.index(w)) for w in CLASSES}
    thresholds = {name: choice["threshold"] for name, choice in chosen.items()}
    return {
        "origin": origin(name),
        "images": len(images),
        "thresholds": chosen,
        "validation": evaluate(truth, predictions, thresholds),
    }


def choose_model(reports: dict[str, dict[str, Any]]) -> str:
    """Highest mAP at 0.5 on validation; it uses all boxes, not only the few bare heads."""
    return max(reports, key=lambda name: float(reports[name]["validation"]["map50"]["value"]))


def score_final() -> None:
    """Score every model on both test sets with the thresholds chosen on validation."""
    target = RESULTS / "final.json"
    if target.exists():
        raise SystemExit("results/final.json exists: the test sets are scored only once")
    reports = {
        name: json.loads((RESULTS / f"{name}-validation.json").read_text(encoding="utf-8"))
        for name in NAMES
    }
    final: dict[str, Any] = {"chosen_model": choose_model({n: reports[n] for n in NAMES[1:]})}
    for name in NAMES:
        if reports[name]["origin"]["weights_sha256"] != origin(name)["weights_sha256"]:
            raise SystemExit(f"{name}: the weights changed after validation")
        thresholds = {w: reports[name]["thresholds"][w]["threshold"] for w in WARNINGS}
        final[name] = {"origin": origin(name), "thresholds": thresholds}
        predict = load(name)
        for split in ("test", "ppe_test"):
            images, truth = load_split(PROCESSED / split)
            predictions = [predict(path) for path in images]
            final[name][split] = {
                "images": len(images),
                **evaluate(truth, predictions, thresholds),
            }
            stems = {path.stem: rows for path, rows in zip(images, predictions, strict=True)}
            np.savez(ROOT / "runs" / f"{name}-{split}.npz", allow_pickle=False, **stems)
            print(name, split, "scored", flush=True)
    write_json(target, final)


def score_without_copies() -> None:
    """Score the saved test predictions again without the photos in COPIES."""
    names = [path.name for path, *_ in find_images()]
    copies = {f"gsnvb-{n:04d}" for n, name in enumerate(names) if name.startswith(COPIES)}
    images, truth = load_split(PROCESSED / "test")
    kept = [n for n, path in enumerate(images) if path.stem not in copies]
    if len(copies) != len(COPIES) or len(kept) != len(images) - len(COPIES):
        raise ValueError(f"expected the test photos {COPIES}, found {sorted(copies)}")
    final = json.loads((RESULTS / "final.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"left_out": sorted(copies), "images": len(kept)}
    for name in NAMES:
        with np.load(ROOT / "runs" / f"{name}-test.npz") as saved:
            predictions = [saved[images[n].stem] for n in kept]
        report[name] = evaluate([truth[n] for n in kept], predictions, final[name]["thresholds"])
        print(name, report[name]["map50"])
    write_json(RESULTS / "test-without-copies.json", report)


def main() -> None:
    """Run the step named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["validation", "final", "copies"])
    parser.add_argument("names", nargs="*", help="models to validate, default all")
    options = parser.parse_args()
    if unknown := set(options.names) - set(NAMES):
        parser.error(f"unknown model: {', '.join(sorted(unknown))}")
    torch.set_num_threads(4)
    RESULTS.mkdir(exist_ok=True)
    if options.step == "final":
        score_final()
        return
    if options.step == "copies":
        score_without_copies()
        return
    for name in options.names or NAMES:
        report = score_validation(name)
        write_json(RESULTS / f"{name}-validation.json", report)
        print(name, json.dumps(report["thresholds"]))
        for key, value in report["validation"].items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
