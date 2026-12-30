import json
from pathlib import Path

import numpy as np
import pytest
import torch
from libreyolo import LibreYOLOX
from libreyolo.training.config import YOLOXConfig
from PIL import Image
from pydantic import ValidationError

from safety_detector.classes import CLASSES
from safety_detector.train import LowMemory, Trainer, TrainSettings, load_settings, train

ROOT = Path(__file__).parents[1]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Eight small pictures with one bright square each."""
    for split in ("train", "validation"):
        for kind in ("images", "labels"):
            (tmp_path / split / kind).mkdir(parents=True)
        for number in range(8):
            picture = np.full((64, 64, 3), 40, dtype=np.uint8)
            picture[16:48, 16:48] = 220
            Image.fromarray(picture).save(tmp_path / split / "images" / f"{number}.jpg")
            label = f"{number % 5} 0.5 0.5 0.5 0.5\n"
            (tmp_path / split / "labels" / f"{number}.txt").write_text(label)
    config = {
        "path": str(tmp_path),
        "train": "train/images",
        "val": "validation/images",
        "nc": len(CLASSES),
        "names": list(CLASSES),
    }
    path = tmp_path / "data.yaml"
    path.write_text(json.dumps(config))
    return path


def small_settings(folder: Path) -> TrainSettings:
    """Two epochs from untrained weights, so that no download is needed."""
    torch.manual_seed(1)
    model = LibreYOLOX(None, size="n", device="cpu")
    torch.save(model.model.state_dict(), folder / "start.pt")
    return TrainSettings(
        weights=str(folder / "start.pt"),
        image_size=64,
        batch_size=4,
        learning_rate=0.001,
        epochs=2,
        warmup_epochs=0,
        plain_epochs=1,
        validate_every=2,
        seed=7,
        threads=2,
    )


def test_a_stopped_run_continues_where_it_was(data: Path, tmp_path: Path) -> None:
    settings, folder = small_settings(tmp_path), tmp_path / "runs" / "small"
    assert not train(settings, data, folder, minutes=0)
    first = torch.load(folder / "resume.pt", weights_only=True)
    assert first["epoch"] == 0
    # A crash while LibreYOLO writes its own file must not matter.
    (folder / "weights" / "last.pt").write_bytes(b"broken")
    assert train(settings, data, folder)
    second = torch.load(folder / "resume.pt", weights_only=True)
    assert second["epoch"] == 1
    assert second["ema_updates"] == 2 * first["ema_updates"]
    assert len((folder / "log.jsonl").read_text().splitlines()) == 2
    assert train(settings, data, folder)  # nothing left to do


@pytest.mark.parametrize("name", ["nano", "tiny"])
def test_settings_files_are_valid(name: str) -> None:
    settings = load_settings(ROOT / "config" / f"{name}.toml")
    assert settings.warmup_epochs + settings.plain_epochs < settings.epochs


def test_crowded_pictures_keep_all_boxes() -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.config = YOLOXConfig(flip_prob=0.0, hsv_prob=0.0)
    corners = np.array([[x, y, x + 5, y + 5, 0] for x in range(0, 60, 6) for y in range(0, 60, 6)])
    transform, _ = trainer.create_transforms()
    picture = np.zeros((64, 64, 3), dtype=np.uint8)
    _, boxes = transform(picture, corners.astype(np.float32), (64, 64))
    assert (boxes[:, 3] > 0).sum() == 100


def test_training_stops_when_memory_is_low(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("safety_detector.train.free_memory", lambda: 2.4)
    with pytest.raises(LowMemory):
        train(small_settings(tmp_path), data, tmp_path / "runs" / "low")


def test_unknown_settings_are_refused(tmp_path: Path) -> None:
    text = (ROOT / "config" / "nano.toml").read_text() + "surprise = 1\n"
    (tmp_path / "bad.toml").write_text(text)
    with pytest.raises(ValidationError):
        load_settings(tmp_path / "bad.toml")
