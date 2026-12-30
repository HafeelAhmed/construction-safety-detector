"""Times real training steps, to plan a run before starting it.

Run: uv run python -m safety_detector.timing nano
Uses the settings and data of the real run, saves no model, and writes results/timing-<name>.json.
"""

import argparse
import shutil
import statistics
import time
from typing import Any

import psutil

from safety_detector.download import ROOT
from safety_detector.prepare import PROCESSED, write_json
from safety_detector.train import (
    START_MEMORY,
    Trainer,
    free_memory,
    load_settings,
    train,
)

WARM_UP = 5
STEPS = 50


class Enough(Exception):
    """All steps are timed."""


def main() -> None:
    """Time steps with mosaic pictures, then steps with plain pictures as in the last epochs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["nano", "tiny"])
    name = parser.parse_args().name
    settings = load_settings(ROOT / "config" / f"{name}.toml")
    if free_memory() < START_MEMORY:
        raise SystemExit(f"needs {START_MEMORY} GB of free memory, found {free_memory():.1f}")
    report: dict[str, Any] = {"settings": settings.model_dump(), "steps": STEPS}
    lowest = free_memory()
    for kind, plain_epochs in (("mosaic", 0), ("plain", settings.epochs)):
        marks: list[float] = []

        class Timed(Trainer):
            """Notes when each step starts and stops after the last one."""

            clock = marks

            def on_forward(self, *inputs: Any, **options: Any) -> Any:
                nonlocal lowest
                lowest = min(lowest, free_memory())
                self.clock.append(time.perf_counter())
                if len(self.clock) > WARM_UP + STEPS:
                    raise Enough
                return super().on_forward(*inputs, **options)

        folder = ROOT / "runs" / f"timing-{name}"
        try:
            changed = {"plain_epochs": plain_epochs, "warmup_epochs": 0}
            train(
                settings.model_copy(update=changed), PROCESSED / "data.yaml", folder, trainer=Timed
            )
        except Enough:
            pass
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        seconds = [b - a for a, b in zip(marks[WARM_UP:], marks[WARM_UP + 1 :], strict=False)]
        report[f"{kind}_seconds_per_step"] = {
            "mean": round(statistics.mean(seconds), 3),
            "lowest": round(min(seconds), 3),
            "highest": round(max(seconds), 3),
        }
    memory = psutil.Process().memory_info()
    report["peak_memory_gb"] = round(getattr(memory, "peak_wset", memory.rss) / 2**30, 2)
    report["lowest_free_memory_gb"] = round(lowest, 2)
    (ROOT / "results").mkdir(exist_ok=True)
    write_json(ROOT / "results" / f"timing-{name}.json", report)
    print(report)


if __name__ == "__main__":
    main()
