"""Every score used in this project, with bootstrap intervals over images.

Boxes are x1, y1, x2, y2 in pixels. One image has
truth:       rows of class, x1, y1, x2, y2
predictions: rows of class, score, x1, y1, x2, y2

- AP (0 to 1): area under the precision-recall curve of one class, read at 101 recall points as COCO
  does. "ap50" needs an overlap (IoU) of 0.5; "ap50_95" is the mean over 0.50, 0.55 ... 0.95.
- mAP: mean AP over the classes that have true boxes.
- recall (0 to 1): share of true boxes of a class found with a score at or above the threshold,
  overlap 0.5.
- false alarms per image (0 and up): predictions of a class at or above the threshold that match no
  true box of that class at overlap 0.5, divided by the number of images.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from safety_detector.classes import CLASSES, WARNINGS

Array = NDArray[np.float64]
IOUS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


@dataclass(frozen=True)
class ClassMatches:
    """All predictions of one class, highest score first, and the true boxes per image."""

    image: NDArray[np.int64]
    score: Array
    hit: NDArray[np.bool_]  # one row per overlap in IOUS
    truths: NDArray[np.int64]  # one entry per image


def iou(first: Array, second: Array) -> Array:
    """Overlap of every box in first with every box in second."""
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    areas = [np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) for boxes in (first, second)]
    union = areas[0][:, None] + areas[1][None, :] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def match(truth: Array, boxes: Array) -> NDArray[np.bool_]:
    """Which boxes (highest score first) find a true box; each true box counts once."""
    hit = np.zeros((len(IOUS), len(boxes)), dtype=bool)
    if len(truth) == 0 or len(boxes) == 0:
        return hit
    overlaps = iou(boxes, truth)
    for level, needed in enumerate(IOUS):
        free = np.ones(len(truth), dtype=bool)
        for index, row in enumerate(overlaps):
            best = int(np.argmax(np.where(free, row, -1.0)))
            if free[best] and row[best] >= needed - 1e-10:
                hit[level, index] = True
                free[best] = False
    return hit


def match_class(truth: list[Array], predictions: list[Array], label: int) -> ClassMatches:
    """Match the predictions of one class in every image."""
    images, scores, hits, truths = [], [], [], []
    for number, (true, predicted) in enumerate(zip(truth, predictions, strict=True)):
        if true.ndim != 2 or true.shape[1] != 5:
            raise ValueError(f"image {number}: truth needs shape (n, 5), got {true.shape}")
        if predicted.ndim != 2 or predicted.shape[1] != 6:
            raise ValueError(
                f"image {number}: predictions need shape (n, 6), got {predicted.shape}"
            )
        mine = predicted[predicted[:, 0] == label]
        mine = mine[np.argsort(-mine[:, 1], kind="stable")]
        true_boxes = true[true[:, 0] == label, 1:]
        images.append(np.full(len(mine), number))
        scores.append(mine[:, 1])
        hits.append(match(true_boxes, mine[:, 2:]))
        truths.append(len(true_boxes))
    score = np.concatenate(scores)
    order = np.argsort(-score, kind="stable")
    return ClassMatches(
        np.concatenate(images)[order],
        score[order],
        np.concatenate(hits, axis=1)[:, order],
        np.array(truths),
    )


def average_precision(found: ClassMatches, weights: Array) -> Array:
    """AP at every overlap in IOUS. A weight says how often an image is counted."""
    total = float(found.truths @ weights)
    if total == 0:
        return np.full(len(IOUS), np.nan)
    weight = weights[found.image]
    kept = weight > 0
    weight, hit = weight[kept], found.hit[:, kept]
    result = np.zeros(len(IOUS))
    if len(weight) == 0:
        return result
    seen = np.cumsum(weight)
    for level, row in enumerate(hit):
        right = np.cumsum(row * weight)
        precision = np.maximum.accumulate((right / seen)[::-1])[::-1]
        place = np.searchsorted(right / total, RECALL_POINTS - 1e-12)
        result[level] = np.append(precision, 0.0)[place].mean()
    return result


def _values(
    matches: list[ClassMatches], weights: Array, thresholds: Mapping[str, float]
) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, found in zip(CLASSES, matches, strict=True):
        ap = average_precision(found, weights)
        values[f"ap50/{name}"] = float(ap[0])
        values[f"ap50_95/{name}"] = float(ap.mean())
    for kind in ("ap50", "ap50_95"):
        known = [values[f"{kind}/{name}"] for name in CLASSES]
        known = [value for value in known if not np.isnan(value)]
        values[f"m{kind}"] = float(np.mean(known)) if known else float("nan")
    for name in WARNINGS:
        found = matches[CLASSES.index(name)]
        weight = weights[found.image] * (found.score >= thresholds[name])
        total = float(found.truths @ weights)
        right = float(found.hit[0] @ weight)
        values[f"recall/{name}"] = right / total if total else float("nan")
        values[f"false_alarms_per_image/{name}"] = float(weight.sum() - right) / float(
            weights.sum()
        )
    return values


def evaluate(
    truth: list[Array],
    predictions: list[Array],
    thresholds: Mapping[str, float],
    *,
    resamples: int = 1000,
    seed: int = 7,
) -> dict[str, dict[str, float | None]]:
    """Every score with a 95% bootstrap interval. None means there were no true boxes.

    thresholds: the lowest score that counts as a warning, for each class in WARNINGS.
    """
    if not truth:
        raise ValueError("no images to evaluate")
    matches = [match_class(truth, predictions, label) for label in range(len(CLASSES))]
    count = len(truth)
    point = _values(matches, np.ones(count), thresholds)
    rng = np.random.default_rng(seed)
    draws = [
        _values(matches, rng.multinomial(count, [1 / count] * count).astype(float), thresholds)
        for _ in range(resamples)
    ]
    report: dict[str, dict[str, float | None]] = {}
    for name, value in point.items():
        sample = np.array([draw[name] for draw in draws])
        sample = sample[~np.isnan(sample)]
        low, high = np.percentile(sample, [2.5, 97.5]) if len(sample) else (np.nan, np.nan)
        numbers = {"value": value, "low": float(low), "high": float(high)}
        report[name] = {k: None if np.isnan(v) else round(v, 4) for k, v in numbers.items()}
    return report


def _best_threshold(found: ClassMatches, weights: Array, grid: Array) -> tuple[float, float]:
    total = float(found.truths @ weights)
    weight = weights[found.image]
    best = (0.0, float(grid[-1]))
    for threshold in grid:
        kept = weight * (found.score >= threshold)
        right = float(found.hit[0] @ kept)
        # F2 = 5 PR / (4P + R) = 5 right / (4 total + predicted)
        best = max(best, (5 * right / (4 * total + float(kept.sum()) or 1.0), float(threshold)))
    return best[1], best[0]


def choose_threshold(
    truth: list[Array],
    predictions: list[Array],
    label: int,
    *,
    resamples: int = 1000,
    seed: int = 7,
) -> dict[str, float]:
    """Threshold with the highest F2, which counts recall more than precision.

    The interval shows how far the choice moves when the images are drawn again.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    found = match_class(truth, predictions, label)
    count = len(truth)
    threshold, score = _best_threshold(found, np.ones(count), grid)
    rng = np.random.default_rng(seed)
    draws = [
        _best_threshold(found, rng.multinomial(count, [1 / count] * count).astype(float), grid)[0]
        for _ in range(resamples)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "threshold": threshold,
        "low": round(float(low), 2),
        "high": round(float(high), 2),
        "f2": round(score, 4),
        "true_boxes": int(found.truths.sum()),
    }
