import contextlib
import io
from collections.abc import Sequence

import numpy as np
import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from safety_detector.classes import CLASSES
from safety_detector.metrics import Array, choose_threshold, evaluate, iou, match

BARE = CLASSES.index("no_helmet")
BOX = [0, 0, 10, 10]
HALF = {"no_helmet": 0.5, "no_vest": 0.5}
HIGH = {"no_helmet": 0.85, "no_vest": 0.85}
FAR = [50, 50, 60, 60]


def rows(*values: Sequence[float], width: int) -> Array:
    return np.array(values, dtype=float).reshape(-1, width)


def test_iou_by_hand() -> None:
    # 10x10 boxes shifted by 5: shared 50, union 150.
    first, second = rows([0, 0, 10, 10], width=4), rows([5, 0, 15, 10], FAR, width=4)
    assert iou(first, second)[0] == pytest.approx([1 / 3, 0])


def test_a_true_box_is_found_only_once() -> None:
    boxes = rows([0, 0, 10, 10], [0, 0, 10, 9], width=4)
    assert match(rows([0, 0, 10, 10], width=4), boxes)[0].tolist() == [True, False]


def test_scores_by_hand() -> None:
    # Two bare heads. Found: one exactly, one false alarm with a higher score, one missed.
    # Precision at the only hit is 1/2, reached for recall 0 to 0.5: 51 of 101 points.
    truth = [rows([BARE, *BOX], width=5), rows([BARE, *BOX], width=5)]
    predictions = [rows([BARE, 0.9, *FAR], [BARE, 0.8, *BOX], width=6), rows(width=6)]
    report = evaluate(truth, predictions, HALF, resamples=50)
    assert report["ap50/no_helmet"]["value"] == pytest.approx(0.5 * 51 / 101, abs=1e-4)
    assert report["ap50_95/no_helmet"]["value"] == report["ap50/no_helmet"]["value"]
    assert report["map50"]["value"] == report["ap50/no_helmet"]["value"]
    assert report["recall/no_helmet"] == {"value": 0.5, "low": 0.0, "high": 1.0}
    assert report["false_alarms_per_image/no_helmet"]["value"] == 0.5
    assert report["ap50/person"]["value"] is None
    strict = evaluate(truth, predictions, HIGH, resamples=10)
    assert strict["recall/no_helmet"]["value"] == 0
    assert strict["false_alarms_per_image/no_helmet"]["value"] == 0.5


def test_loose_box_counts_only_at_low_overlap() -> None:
    # 10x10 against 10x8: overlap 0.8, so right at 0.50 to 0.80, which is 7 of 10 levels.
    truth = [rows([0, *BOX], width=5)]
    report = evaluate(truth, [rows([0, 0.9, 0, 0, 10, 8], width=6)], HALF, resamples=5)
    assert report["ap50/person"]["value"] == 1
    assert report["ap50_95/person"]["value"] == pytest.approx(0.7)


def test_a_box_of_another_class_is_a_false_alarm() -> None:
    truth = [rows([1, *BOX], width=5)]
    report = evaluate(truth, [rows([BARE, 0.9, *BOX], width=6)], HALF, resamples=5)
    assert report["false_alarms_per_image/no_helmet"]["value"] == 1
    assert report["recall/no_helmet"]["value"] is None


def test_same_seed_gives_the_same_interval_and_bad_shapes_are_refused() -> None:
    truth = [rows([0, *BOX], width=5)] * 4
    predictions = [rows([0, 0.9, *BOX], width=6), *[rows(width=6)] * 3]
    assert evaluate(truth, predictions, HALF) == evaluate(truth, predictions, HALF)
    with pytest.raises(ValueError, match="shape"):
        evaluate(truth, truth, HALF)
    with pytest.raises(ValueError, match="no images"):
        evaluate([], [], HALF)


def test_threshold_choice_by_hand() -> None:
    # Right at 0.9 and 0.6, wrong at 0.3. Below 0.3: 10/(8+3); 0.31 to 0.60: 10/(8+2) = 1.
    truth = [rows([BARE, *BOX], width=5), rows([BARE, *BOX], width=5), rows(width=5)]
    predictions = [
        rows([BARE, 0.9, *BOX], width=6),
        rows([BARE, 0.6, *BOX], width=6),
        rows([BARE, 0.3, *BOX], width=6),
    ]
    chosen = choose_threshold(truth, predictions, BARE, resamples=20)
    assert (chosen["threshold"], chosen["f2"], chosen["true_boxes"]) == (0.6, 1.0, 2)
    assert chosen["low"] <= 0.6 <= chosen["high"]


def test_agrees_with_the_coco_tool() -> None:
    rng = np.random.default_rng(3)
    truth, predictions = [], []
    for _ in range(30):
        corner = rng.uniform(0, 300, (6, 2))
        boxes = np.hstack([corner, corner + rng.uniform(20, 100, (6, 2))])
        labels = rng.integers(0, 5, (6, 1))
        truth.append(np.hstack([labels, boxes]))
        moved = np.vstack([boxes + rng.normal(0, 5, boxes.shape), boxes[:2] + 40])
        both = np.vstack([labels, labels[:2]])
        predictions.append(np.hstack([both, rng.uniform(0, 1, (8, 1)), moved]))

    def coco_box(box: Array) -> list[float]:
        return [*box[:2].tolist(), *(box[2:] - box[:2]).tolist()]

    annotations = [
        {"image_id": image, "category_id": int(row[0]), "bbox": coco_box(row[1:])}
        for image, found in enumerate(truth)
        for row in found
    ]
    for number, item in enumerate(annotations, start=1):
        item |= {"id": number, "iscrowd": 0, "area": item["bbox"][2] * item["bbox"][3]}  # type: ignore[index]
    results = [
        {"image_id": i, "category_id": int(r[0]), "score": r[1], "bbox": coco_box(r[2:])}
        for i, found in enumerate(predictions)
        for r in found
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        gold = COCO()
        gold.dataset = {
            "images": [{"id": image} for image in range(30)],
            "annotations": annotations,
            "categories": [{"id": label} for label in range(5)],
        }
        gold.createIndex()
        tool = COCOeval(gold, gold.loadRes(results), "bbox")
        tool.evaluate()
        tool.accumulate()
        tool.summarize()
    report = evaluate(truth, predictions, HALF, resamples=5)
    assert report["map50_95"]["value"] == pytest.approx(tool.stats[0], abs=1e-4)
    assert report["map50"]["value"] == pytest.approx(tool.stats[1], abs=1e-4)
