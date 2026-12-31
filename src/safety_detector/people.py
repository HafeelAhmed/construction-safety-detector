"""Scores what the page says about whole people, with the C++ code that the page uses.

Run: uv run python -m safety_detector.people
Needs models/detector.onnx and build/ (safety_detector.build_cpp). Writes results/people.json.

True state of a person: the true boxes of a photo go through the same C++ code, which gives every
person the head and torso labels that belong to them. A person counts as "without a helmet" if the
label at their head is no_helmet. People without such a label are "not known".

- found: share of the people without a helmet (or vest) that the page marks for it. The page's
  person box must overlap the true one by 0.5 or more; each box is used once.
- shown_as_fine: share of the same people whom the page shows with "helmet seen" (or "vest seen").
- false_marks_per_photo: marks for a helmet (or vest) on anybody else: on people who wear one, on
  people whose label is not known and on people who are not in the labels, plus warnings that belong
  to no person found and hit no true box.
"""

import ctypes
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import onnxruntime
from libreyolo.preprocess.yolox import preprocess_image

from safety_detector.build_cpp import NATIVE
from safety_detector.classes import CLASSES
from safety_detector.evaluate import OVERLAP, RESULTS, SAME_HEAD, load_split
from safety_detector.export import MODEL, SETTINGS
from safety_detector.labels import NO_HELMET, NO_VEST, PERSON
from safety_detector.metrics import Array, iou
from safety_detector.prepare import PROCESSED, SIZE, write_json

WORN, MISSING = 1, 2  # as in cpp/boxes.cpp
OLD_RULE = 2.0  # an overlap is at most 1, so "same place" never applies
TRIED = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
Find = Callable[..., Array]


def native_finder() -> Find:
    """The native build of cpp/boxes.cpp as a function; returns rows as described there."""
    library = ctypes.CDLL(str(NATIVE))
    for name in ("input", "output", "limits"):
        getattr(library, name).restype = ctypes.POINTER(ctypes.c_float)
    library.find.argtypes = [ctypes.c_int, *[ctypes.c_float] * 5]

    def find(
        rows: Array,
        limits: Any,
        size: tuple[float, float],
        ratio: float,
        overlap: float,
        same_head: float,
    ) -> Array:
        np.ctypeslib.as_array(library.input(), (3549 * 10,))[: rows.size] = rows.ravel()
        np.ctypeslib.as_array(library.limits(), (5,))[:] = limits
        count = library.find(len(rows), *size, ratio, overlap, same_head)
        if count < 0:
            raise ValueError("impossible arguments")
        return np.array(np.ctypeslib.as_array(library.output(), (300, 9))[:count], dtype=float)

    return find


def as_raw(truth: Array) -> Array:
    """True boxes in the shape of the detector's raw output, all with score 1."""
    x1, y1, x2, y2 = truth[:, 1:].T
    box = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, np.ones(len(truth))]
    return np.column_stack([*box, np.eye(len(CLASSES))[truth[:, 0].astype(int)]])


def count_marks(truth: Array, found: Array) -> list[int]:
    """For helmet, then vest: people without it, marked, shown as wearing it, and false marks."""
    real, seen = truth[truth[:, 0] == PERSON], found[found[:, 0] == PERSON]
    overlaps = iou(real[:, 2:6], seen[:, 2:6])
    pairs = {}
    while overlaps.size and overlaps.max() >= 0.5:
        i, j = np.unravel_index(int(overlaps.argmax()), overlaps.shape)
        pairs[int(i)] = int(j)
        overlaps[i, :] = overlaps[:, j] = -1
    result = []
    for label, column in ((NO_HELMET, 7), (NO_VEST, 8)):
        missing = np.flatnonzero(real[:, column] == MISSING).tolist()
        shown = [int(seen[pairs[i], column]) for i in missing if i in pairs]
        alone = found[(found[:, 0] == label) & (found[:, 6] < 0), 2:6]
        hit = iou(alone, truth[truth[:, 0] == label, 2:6]).max(axis=1, initial=0) >= 0.5
        marks = int((seen[:, column] == MISSING).sum())
        right = shown.count(MISSING)
        result += [len(missing), right, shown.count(WORN), marks - right + int((~hit).sum())]
    return result


def raw_outputs(split: str) -> tuple[list[tuple[Array, tuple[int, int]]], list[Array]]:
    """Raw output of the exported model with the size of each photo, and the true boxes."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    images, truth = load_split(PROCESSED / split)
    outputs = []
    for path in images:
        tensor, _, size, ratio = preprocess_image(str(path), SIZE)
        if ratio != 1:
            raise ValueError(f"{path.name}: the prepared photos need no shrinking")
        outputs.append((session.run(None, {name: tensor.numpy()})[0][0], size))
    return outputs, truth


def rates(counts: Array) -> Array:
    """Found, shown as fine and false marks per photo, for helmet and then vest."""
    values = []
    for total, right, fine, wrong in counts.sum(axis=0).reshape(2, 4):
        shares = [right / total, fine / total] if total else [np.nan, np.nan]
        values += [*shares, wrong / len(counts)]
    return np.array(values)


def summary(counts: Array, resamples: int = 1000, seed: int = 7) -> dict[str, Any]:
    """Totals and rates with 95% bootstrap intervals over photos."""
    rng = np.random.default_rng(seed)
    draws = [rates(counts[rng.integers(0, len(counts), len(counts))]) for _ in range(resamples)]
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    cells = [
        {"value": round(float(v), 4), "low": round(float(a), 4), "high": round(float(b), 4)}
        for v, a, b in zip(rates(counts), low, high, strict=True)
    ]
    report = {}
    for n, thing in enumerate(("helmet", "vest")):
        names = ("people_without", "marked", "shown_as_fine", "false_marks")
        totals = counts[:, 4 * n : 4 * n + 4].sum(axis=0).astype(int).tolist()
        kinds = ("found", "shown_as_fine", "false_marks_per_photo")
        report[thing] = {
            "counts": dict(zip(names, totals, strict=True)),
            **dict(zip(kinds, cells[3 * n : 3 * n + 3], strict=True)),
        }
    return report


def main() -> None:
    """Score the old and the new rule on every split, and the overlaps tried on validation."""
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    find = native_finder()
    report: dict[str, Any] = {"model": settings["model"], "same_head": SAME_HEAD}
    for split in ("validation", "test", "ppe_test"):
        outputs, truth = raw_outputs(split)
        true = [
            find(as_raw(boxes), 0.5, size, 1.0, 1.0, OLD_RULE)
            for boxes, (_, size) in zip(truth, outputs, strict=True)
        ]

        def counts(same_head: float, outputs: Any = outputs, true: Any = true) -> Array:
            rows = [
                count_marks(t, find(raw, settings["limits"], size, 1.0, OVERLAP, same_head))
                for t, (raw, size) in zip(true, outputs, strict=True)
            ]
            return np.array(rows, dtype=float)

        report[split] = {
            "photos": len(truth),
            "old_rule": summary(counts(OLD_RULE)),
            "new_rule": summary(counts(SAME_HEAD)),
        }
        if split == "validation":
            totals = {str(value): counts(value).sum(axis=0) for value in TRIED}
            report["tried_on_validation"] = {
                value: {"marked": int(t[1]), "false_marks": int(t[3])}
                for value, t in totals.items()
            }
    write_json(RESULTS / "people.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
