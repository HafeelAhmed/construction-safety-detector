"""The same checks run on the native library and on the WebAssembly file the page uses."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import wasmtime
from libreyolo.postprocess.common import postprocess_detections

from safety_detector.build_cpp import LICENCES, WASM, build
from safety_detector.download import ROOT
from safety_detector.labels import HELMET, NO_HELMET, NO_VEST, PERSON, VEST
from safety_detector.metrics import Array
from safety_detector.people import native_finder

NOT_SEEN, WORN, MISSING = range(3)
Find = Callable[..., Array]


@pytest.fixture(scope="module")
def built() -> None:
    build()


@pytest.mark.parametrize("path", [WASM, LICENCES], ids=lambda path: path.name)
def test_published_files_hold_no_local_path(path: Path, built: None) -> None:
    content = path.read_bytes().replace(b"\\", b"/").lower()
    for folder in (ROOT, Path.home()):
        assert folder.as_posix().lower().encode() not in content


def native() -> Find:
    library = native_finder()

    def find(
        rows: Array, limit: float, size: tuple[float, float], ratio: float, same: float = 2.0
    ) -> Array:
        return library(rows, limit, size, ratio, 0.45, same)

    return find


def webassembly() -> Find:
    store = wasmtime.Store()
    module = wasmtime.Module.from_file(store.engine, str(WASM))
    exports: Any = wasmtime.Instance(store, module, []).exports(store)
    memory = exports["memory"]

    def find(
        rows: Array, limit: float, size: tuple[float, float], ratio: float, same: float = 2.0
    ) -> Array:
        memory.write(store, rows.astype("<f4").tobytes(), exports["input"](store))
        memory.write(store, np.full(5, limit, "<f4").tobytes(), exports["limits"](store))
        count = exports["find"](store, len(rows), *map(float, size), ratio, 0.45, same)
        if count < 0:
            raise ValueError("impossible arguments")
        start = exports["output"](store)
        data = bytes(memory.read(store, start, start + count * 36))
        return np.frombuffer(data, "<f4").reshape(-1, 9).astype(float)

    return find


@pytest.fixture(params=[native, webassembly], ids=["native", "wasm"])
def find(request: pytest.FixtureRequest, built: None) -> Find:
    result: Find = request.param()
    return result


def raw(label: int, score: float, x1: float, y1: float, x2: float, y2: float) -> list[float]:
    """One row as the detector gives it: centre, size, object score, class scores."""
    classes = [0.0] * 5
    classes[label] = score
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 1.0, *classes]


def test_statuses_by_hand(find: Find) -> None:
    rows = np.array(
        [
            raw(PERSON, 0.9, 0, 0, 100, 300),
            raw(NO_HELMET, 0.8, 30, 0, 70, 40),
            raw(HELMET, 0.95, 60, 150, 95, 190),  # carried, so it must not count as worn
            raw(VEST, 0.7, 20, 60, 80, 160),
            raw(PERSON, 0.85, 200, 0, 300, 300),
            raw(HELMET, 0.8, 230, 0, 270, 30),
            raw(NO_VEST, 0.6, 220, 60, 280, 160),
            raw(PERSON, 0.8, 350, 0, 400, 200),
            raw(NO_HELMET, 0.75, 500, 0, 540, 40),  # nobody around it
        ]
    )
    found = find(rows, 0.5, (600, 400), 1.0)
    people = {row[2]: tuple(row[7:]) for row in found if row[0] == PERSON}
    assert people == {0: (MISSING, WORN), 200: (WORN, MISSING), 350: (NOT_SEEN, NOT_SEEN)}
    alone = found[(found[:, 0] == NO_HELMET) & (found[:, 2] == 500)]
    assert alone[0, 6] == -1


def test_a_bare_head_wins_where_a_helmet_covers_the_same_place(find: Find) -> None:
    rows = np.array(
        [
            raw(PERSON, 0.9, 0, 0, 100, 300),
            raw(HELMET, 0.59, 30, 0, 70, 38),  # a little higher than the bare head
            raw(NO_HELMET, 0.79, 30, 4, 70, 46),
            raw(VEST, 0.8, 20, 60, 80, 160),
            raw(NO_VEST, 0.6, 22, 62, 80, 160),
            raw(PERSON, 0.85, 200, 0, 300, 300),
            raw(HELMET, 0.8, 230, 0, 270, 30),
            raw(NO_HELMET, 0.7, 230, 40, 270, 80),  # below the helmet, so another place
        ]
    )
    old, new = (find(rows, 0.5, (600, 400), 1.0, same) for same in (2.0, 0.3))
    states = [[tuple(r[7:]) for r in found if r[0] == PERSON] for found in (old, new)]
    assert states[0] == [(WORN, WORN), (WORN, NOT_SEEN)]
    assert states[1] == [(MISSING, WORN), (WORN, NOT_SEEN)]


def test_overlapping_people_keep_their_own_heads(find: Find) -> None:
    rows = np.array(
        [
            raw(PERSON, 0.9, 0, 0, 100, 300),
            raw(PERSON, 0.8, 40, 20, 140, 320),
            raw(HELMET, 0.8, 30, 0, 70, 30),
            raw(NO_HELMET, 0.7, 72, 22, 108, 60),
        ]
    )
    found = find(rows, 0.5, (600, 400), 1.0)
    assert found[found[:, 0] == PERSON][:, 7].tolist() == [WORN, MISSING]


def test_double_boxes_limits_and_scaling(find: Find) -> None:
    rows = np.array(
        [
            raw(PERSON, 0.9, 0, 0, 100, 100),
            raw(PERSON, 0.8, 2, 0, 102, 100),  # a double
            raw(HELMET, 0.7, 0, 0, 100, 100),  # another class stays
            raw(PERSON, 0.4, 200, 200, 300, 300),  # below the limit
            raw(PERSON, 0.6, 300, 300, 500, 500),  # cut at the image edge
        ]
    )
    found = find(rows, 0.5, (800, 800), 0.5)
    assert found[:, 1] == pytest.approx([0.9, 0.7, 0.6])
    assert found[2, 2:6] == pytest.approx([600, 600, 800, 800])


def test_empty_broken_and_impossible_input(find: Find) -> None:
    assert len(find(np.zeros((0, 10)), 0.5, (10, 10), 1.0)) == 0
    assert len(find(np.full((3549, 10), np.nan), 0.5, (10, 10), 1.0)) == 0
    for size, ratio in (((0, 10), 1.0), ((10, 10), 0.0), ((10, 10), float("nan"))):
        with pytest.raises(ValueError, match="impossible"):
            find(np.zeros((1, 10)), 0.5, size, ratio)


def test_agrees_with_libreyolo(find: Find) -> None:
    rng = np.random.default_rng(5)
    centre, size = rng.uniform(50, 350, (400, 2)), rng.uniform(20, 120, (400, 2))
    rows = np.hstack([centre, size, rng.uniform(0.5, 1, (400, 1)), rng.uniform(0, 1, (400, 5))])
    rows = rows.astype("<f4")
    found = find(rows, 0.3, (416, 416), 1.0)
    scores = rows[:, 4:5] * rows[:, 5:]
    kept = scores.max(1) >= 0.3
    corners = np.hstack([centre - size / 2, centre + size / 2]).clip(0, 416)[kept]
    theirs = postprocess_detections(
        boxes=torch.tensor(corners, dtype=torch.float32),
        scores=torch.tensor(scores.max(1)[kept]),
        class_ids=torch.tensor(scores.argmax(1)[kept]),
        conf_thres=0.3,
        iou_thres=0.45,
        input_size=416,
        original_size=None,
        max_det=300,
        letterbox=False,
    )
    order = np.argsort(-np.asarray(theirs["scores"]), kind="stable")
    assert len(found) == len(order) > 50
    assert found[:, 0].tolist() == np.asarray(theirs["classes"])[order].tolist()
    assert found[:, 1] == pytest.approx(np.asarray(theirs["scores"])[order], abs=1e-5)
    assert found[:, 2:6] == pytest.approx(np.asarray(theirs["boxes"])[order], abs=1e-2)
