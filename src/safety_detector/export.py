"""Exports the chosen model to ONNX and compares it with PyTorch.

Run: uv run python -m safety_detector.export
Writes models/detector.onnx, results/export.json and web/settings.json.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import torch
from libreyolo import LibreYOLO
from libreyolo.postprocess.yolox import decode_outputs
from libreyolo.preprocess.yolox import preprocess_image

from safety_detector.classes import CLASSES
from safety_detector.download import MODELS, ROOT
from safety_detector.evaluate import (
    OVERLAP,
    RESULTS,
    SAME_HEAD,
    choose_model,
    load_split,
    origin,
    weights_of,
)
from safety_detector.metrics import Array
from safety_detector.prepare import PROCESSED, SIZE, write_json

MODEL = MODELS / "detector.onnx"
SETTINGS = ROOT / "web" / "settings.json"
# Largest difference that still counts as the same result.
PIXEL_TOLERANCE = 0.5
SCORE_TOLERANCE = 0.001


class ExportMismatchError(Exception):
    """The exported model does not give the same results as the original."""


def differences(first: Array, second: Array) -> tuple[float, float]:
    """Largest difference in pixels and in scores between two raw outputs.

    Boxes are compared where the first model sees something (score of 0.01 or more).
    """
    if first.shape != second.shape:
        raise ExportMismatchError(f"shapes differ: {first.shape} and {second.shape}")
    seen = first[..., 4] * first[..., 5:].max(-1) >= 0.01
    boxes = np.abs(first[..., :4] - second[..., :4])[seen]
    scores = np.abs(first[..., 4:] - second[..., 4:])
    return float(boxes.max(initial=0.0)), float(scores.max(initial=0.0))


def compare(weights: Path, exported: Path, images: list[Path]) -> dict[str, float]:
    """Run both models on real images and keep the largest differences."""
    original = LibreYOLO(str(weights), device="cpu").model.eval()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(
        str(exported), options, providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    pixels = scores = 0.0
    for path in images:
        tensor, *_ = preprocess_image(str(path), SIZE)
        with torch.inference_mode():
            expected = decode_outputs(original(tensor)).numpy()
        found = session.run(None, {name: tensor.numpy()})[0]
        box, score = differences(expected, found)
        pixels, scores = max(pixels, box), max(scores, score)
    return {"largest_pixel_difference": pixels, "largest_score_difference": scores}


def main() -> None:
    """Export, compare, and keep the file only if it matches."""
    torch.set_num_threads(4)
    reports: dict[str, Any] = {
        name: json.loads((RESULTS / f"{name}-validation.json").read_text(encoding="utf-8"))
        for name in ("nano", "tiny")
        if (RESULTS / f"{name}-validation.json").exists()
    }
    name = choose_model(reports)
    temporary = MODELS / "detector.new.onnx"
    LibreYOLO(str(weights_of(name)), device="cpu").export(
        "onnx", imgsz=SIZE, output_path=str(temporary), dynamic=False
    )
    images, _ = load_split(PROCESSED / "validation")
    result = compare(weights_of(name), temporary, images)
    report = {
        "model": name,
        "origin": origin(name),
        "images": len(images),
        **{key: float(f"{value:.3g}") for key, value in result.items()},
        "pixel_tolerance": PIXEL_TOLERANCE,
        "score_tolerance": SCORE_TOLERANCE,
        "megabytes": round(temporary.stat().st_size / 1e6, 1),
    }
    print(report)
    if (
        result["largest_pixel_difference"] > PIXEL_TOLERANCE
        or result["largest_score_difference"] > SCORE_TOLERANCE
    ):
        raise ExportMismatchError("the exported model differs too much; nothing was replaced")
    os.replace(temporary, MODEL)
    write_json(RESULTS / "export.json", report)
    limits = [reports[name]["thresholds"][label]["threshold"] for label in CLASSES]
    write_json(
        SETTINGS,
        {
            "size": SIZE,
            "overlap": OVERLAP,
            "same_head": SAME_HEAD,
            "limits": limits,
            "model": name,
        },
    )


if __name__ == "__main__":
    main()
