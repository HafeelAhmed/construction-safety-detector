import json

import numpy as np
import pytest

from safety_detector.evaluate import OVERLAP, SAME_HEAD
from safety_detector.export import SETTINGS
from safety_detector.labels import HELMET, NO_HELMET, NO_VEST, PERSON
from safety_detector.people import count_marks, summary

WORN, MISSING = 1, 2


def person(x: float, helmet: int, vest: int = 0) -> list[float]:
    return [PERSON, 1, x, 0, x + 50, 100, 0, helmet, vest]


def test_marks_by_hand() -> None:
    truth = np.array(
        [
            person(0, MISSING, MISSING),
            person(100, MISSING),
            person(200, MISSING),  # not found
            person(300, WORN),
            [NO_HELMET, 1, 500, 0, 520, 20, -1, 0, 0],
        ],
        dtype=float,
    )
    found = np.array(
        [
            person(2, MISSING, WORN),
            person(101, WORN),
            person(300, MISSING),  # false
            person(400, MISSING),  # nobody there: false
            [NO_HELMET, 1, 500, 0, 520, 20, -1, 0, 0],  # right, though without a person
            [NO_HELMET, 1, 600, 0, 620, 20, -1, 0, 0],  # false
            [NO_VEST, 1, 600, 0, 620, 20, -1, 0, 0],  # false
            [HELMET, 1, 700, 0, 720, 20, -1, 0, 0],
        ],
        dtype=float,
    )
    assert count_marks(truth, found) == [3, 1, 1, 3, 1, 0, 1, 1]
    assert count_marks(truth[:0], found[:0]) == [0] * 8


def test_summary_by_hand() -> None:
    report = summary(np.array([[2, 1, 1, 0, 1, 1, 0, 3], [2, 2, 0, 1, 0, 0, 0, 0]], dtype=float))
    assert report["helmet"]["counts"]["people_without"] == 4
    assert report["helmet"]["found"]["value"] == 0.75
    assert report["helmet"]["shown_as_fine"]["value"] == 0.25
    assert report["vest"]["false_marks_per_photo"] == {"value": 1.5, "low": 0, "high": 3}


@pytest.mark.parametrize(("key", "value"), [("overlap", OVERLAP), ("same_head", SAME_HEAD)])
def test_the_page_uses_the_scored_settings(key: str, value: float) -> None:
    assert json.loads(SETTINGS.read_text(encoding="utf-8"))[key] == value
