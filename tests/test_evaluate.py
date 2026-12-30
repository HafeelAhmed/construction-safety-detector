from pathlib import Path

import numpy as np
import pytest
import torch
from libreyolo import LibreYOLOX
from PIL import Image

from safety_detector.evaluate import (
    choose_model,
    detector,
    load_split,
    usual_place,
    warn_for_everybody,
)
from safety_detector.labels import NO_HELMET


def test_load_split_gives_pixels_and_accepts_empty_labels(tmp_path: Path) -> None:
    for kind in ("images", "labels"):
        (tmp_path / kind).mkdir()
    for name, text in (("a", "2 0.5 0.5 0.2 0.4\n"), ("b", "")):
        Image.new("RGB", (100, 50)).save(tmp_path / "images" / f"{name}.jpg")
        (tmp_path / "labels" / f"{name}.txt").write_text(text)
    images, truth = load_split(tmp_path)
    assert [path.stem for path in images] == ["a", "b"]
    assert truth[0] == pytest.approx(np.array([[2, 40, 15, 60, 35]]))
    assert truth[1].shape == (0, 5)
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nothing")


def test_baseline_puts_a_warning_on_every_person() -> None:
    truth = [np.array([[0, 0, 0, 10, 100], [2, 2, 0, 8, 10]], dtype=float)]
    place = usual_place(truth, NO_HELMET)
    assert place == pytest.approx([0.2, 0, 0.8, 0.1])

    def people(_: Path) -> np.ndarray:
        return np.array([[0, 0.9, 100, 0, 120, 200], [7, 0.8, 0, 0, 5, 5]])

    found = warn_for_everybody(people, {NO_HELMET: place})(Path())
    assert found == pytest.approx(
        np.array([[0, 0.9, 100, 0, 120, 200], [NO_HELMET, 0.9, 104, 0, 116, 20]])
    )


def test_detector_returns_rows_of_six(tmp_path: Path) -> None:
    torch.manual_seed(1)
    torch.save(LibreYOLOX(None, size="n", device="cpu").model.state_dict(), tmp_path / "n.pt")
    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.jpg")
    assert detector(tmp_path / "n.pt")(tmp_path / "a.jpg").shape[1] == 6


def test_model_choice_uses_validation_map() -> None:
    reports = {
        n: {"validation": {"map50": {"value": v}}} for n, v in (("nano", 0.4), ("tiny", 0.5))
    }
    assert choose_model(reports) == "tiny"
