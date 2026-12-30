"""Trains a YOLOX detector on the processor with LibreYOLO.

Run: uv run python -m safety_detector.train nano --minutes 60
Stop it at any time: the same command continues after the last finished epoch.
"""

import argparse
import json
import logging
import os
import shutil
import time
import tomllib
from pathlib import Path
from typing import Any

import cv2
import psutil
import torch
from libreyolo import LibreYOLO
from libreyolo.models.yolox import trainer as yolox_trainer
from pydantic import BaseModel, ConfigDict, Field

from safety_detector.download import MODELS, ROOT
from safety_detector.prepare import PROCESSED

logger = logging.getLogger(__name__)
MAX_BOXES = 120  # per training picture, as in the original YOLOX
START_MEMORY = 3.0  # GB that must be free before training starts
STOP_MEMORY = 2.5  # GB; training stops below this so that other programs keep working


class LowMemory(Exception):
    """Too little free memory; the last finished epoch is saved."""


def free_memory() -> float:
    """Free system memory in GB."""
    return float(psutil.virtual_memory().available / 2**30)


class Trainer(yolox_trainer.YOLOXTrainer):  # type: ignore[misc]
    """LibreYOLO's trainer with a higher box limit and a watch on free memory."""

    def create_transforms(self) -> Any:
        """LibreYOLO 1.10.0 fixes the limit at 50 and drops the rest without a warning.

        About 10% of our mosaics (five images joined) hold more than 50 boxes.
        """
        transform, dataset = super().create_transforms()
        transform.max_labels = MAX_BOXES
        return transform, dataset

    def on_forward(self, *inputs: Any, **options: Any) -> Any:
        """One training step."""
        if self.current_iter % 10 == 0 and free_memory() < STOP_MEMORY:
            raise LowMemory(f"less than {STOP_MEMORY} GB of memory is free")
        return super().on_forward(*inputs, **options)


class TimeUp(Exception):
    """The time for this block is over; everything is saved."""


class TrainSettings(BaseModel):
    """Contents of config/<name>.toml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: str
    image_size: int = Field(ge=32, multiple_of=32)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    epochs: int = Field(ge=1)
    warmup_epochs: int = Field(ge=0)
    plain_epochs: int = Field(ge=0)  # last epochs without mosaic and mixup
    validate_every: int = Field(ge=1)
    seed: int
    threads: int = Field(ge=1, le=4)


def load_settings(path: Path) -> TrainSettings:
    """Read and validate the settings."""
    with path.open("rb") as file:
        return TrainSettings.model_validate(tomllib.load(file))


class SafeCopy:
    """After every epoch, keeps a checked copy of the checkpoint and stops when time is up.

    LibreYOLO overwrites last.pt in place, so a crash while it writes would lose the run.
    """

    def __init__(self, folder: Path, minutes: float | None) -> None:
        self.folder = folder
        self.stop_at = None if minutes is None else time.monotonic() + minutes * 60

    def on_train_epoch_end(self, event: Any) -> None:
        """Copy, check that the copy loads, then rename it over the previous one."""
        temporary = self.folder / "resume.pt.tmp"
        shutil.copyfile(self.folder / "weights" / "last.pt", temporary)
        torch.load(temporary, weights_only=True, map_location="cpu")
        os.replace(temporary, self.folder / "resume.pt")
        with (self.folder / "log.jsonl").open("a", encoding="utf-8") as file:
            line = {
                "epoch": event.epoch,
                "loss": event.train_loss,
                "seconds": round(event.epoch_seconds, 1),
                "validation": dict(event.val_metrics),
            }
            file.write(json.dumps(line, default=float) + "\n")
        logger.info("epoch %s saved after %.0f s", event.epoch, event.epoch_seconds)
        if self.stop_at is not None and time.monotonic() + event.epoch_seconds > self.stop_at:
            raise TimeUp


def train(
    settings: TrainSettings,
    data: Path,
    folder: Path,
    *,
    minutes: float | None = None,
    trainer: type[Trainer] = Trainer,
) -> bool:
    """Start or continue a run. Returns False if it stopped because its time was up."""
    torch.set_num_threads(settings.threads)
    yolox_trainer.YOLOXTrainer = trainer
    cv2.setNumThreads(1)
    checkpoint = folder / "resume.pt"
    going_on = checkpoint.exists()
    if going_on:
        done = torch.load(checkpoint, weights_only=True, map_location="cpu")["epoch"] + 1
        if done >= settings.epochs:
            logger.info("already finished: %s epochs", done)
            return True
    model = LibreYOLO(str(checkpoint if going_on else MODELS / settings.weights), device="cpu")
    try:
        model.train(
            data=str(data),
            epochs=settings.epochs,
            batch=settings.batch_size,
            imgsz=settings.image_size,
            lr0=settings.learning_rate,
            warmup_epochs=settings.warmup_epochs,
            no_aug_epochs=settings.plain_epochs,
            eval_interval=settings.validate_every,
            seed=settings.seed,
            device="cpu",
            workers=0,
            amp=False,
            patience=0,
            save_period=0,
            faster_coco_eval=False,
            project=str(folder.parent),
            name=folder.name,
            exist_ok=True,
            resume=going_on,
            callbacks=SafeCopy(folder, minutes),
        )
    except TimeUp:
        return False
    return True


def main() -> None:
    """Train the model named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["nano", "tiny"])
    parser.add_argument("--minutes", type=float, help="stop after the last epoch that fits")
    options = parser.parse_args()
    if free_memory() < START_MEMORY:
        raise SystemExit(f"needs {START_MEMORY} GB of free memory, found {free_memory():.1f}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings(ROOT / "config" / f"{options.name}.toml")
    finished = train(
        settings, PROCESSED / "data.yaml", ROOT / "runs" / options.name, minutes=options.minutes
    )
    print("finished" if finished else "time is up; run the same command to continue")


if __name__ == "__main__":
    main()
