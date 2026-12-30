"""Checks both datasets, makes fixed splits and writes small copies for training.

Run: uv run python -m safety_detector.prepare
Writes data/splits.json, data/summary.json and data/processed/ (not in git).
"""

import json
import os
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from safety_detector.classes import CLASSES
from safety_detector.download import RAW, ROOT
from safety_detector.duplicates import distances, fingerprint, groups
from safety_detector.labels import NO_HELMET, Labels, label_path, read_labels

PROCESSED = ROOT / "data" / "processed"
SPLITS = ("train", "validation", "test", "ppe_test")
LEFT_OUT = "left_out"
SIZE = 416
SEED = 7
# A place with more photos than this goes to training, so that it cannot dominate a small test.
LARGE_GROUP = 5
# Different bits out of 256 that still count as the same picture; see docs/DATA.md.
DUPLICATE_LIMIT = 40
# Share of the gsnvb images that goes to test and to validation, with and without bare heads.
SHARES = {True: (0.5, 0.2), False: (0.2, 0.1)}


@dataclass(frozen=True)
class Record:
    """One image and what decides its split."""

    name: str  # path under data/raw
    source: str
    held_out: bool  # belongs to the validation part of Construction-PPE
    bare_head: bool
    group: int


def assign_splits(records: Sequence[Record], seed: int = SEED) -> dict[str, str]:
    """Choose a split for every image so that a group of near-identical images is never divided."""
    members: dict[int, list[Record]] = defaultdict(list)
    for record in sorted(records, key=lambda item: item.name):
        members[record.group].append(record)
    result: dict[str, str] = {}
    real: dict[bool, list[list[Record]]] = {True: [], False: []}
    for group in members.values():
        if any(record.held_out for record in group):
            for record in group:
                result[record.name] = "ppe_test" if record.held_out else LEFT_OUT
        elif any(record.source == "gsnvb" for record in group):
            result |= {record.name: LEFT_OUT for record in group if record.source != "gsnvb"}
            photos = [record for record in group if record.source == "gsnvb"]
            real[any(record.bare_head for record in photos)].append(photos)
        else:
            result |= {record.name: "train" for record in group}
    rng = random.Random(seed)  # noqa: S311 - repeatable shuffling
    for bare_head, photo_groups in real.items():
        rng.shuffle(photo_groups)
        # A group with bare heads counts by its photos that show one.
        weights = [
            sum(photo.bare_head for photo in photos) if bare_head else len(photos)
            for photos in photo_groups
        ]
        total = sum(weights)
        test_share, validation_share = SHARES[bare_head]
        placed = 0
        for photos, weight in zip(photo_groups, weights, strict=True):
            if len(photos) > LARGE_GROUP:
                split = "train"
            elif placed < total * test_share:
                split = "test"
            elif placed < total * (test_share + validation_share):
                split = "validation"
            else:
                split = "train"
            if split != "train":
                placed += weight
            result |= {record.name: split for record in photos}
    return result


def find_images() -> list[tuple[Path, str, bool]]:
    """Every image with its source, and whether it is in the PPE validation part."""
    ppe = RAW / "ppe" / "construction-ppe" / "images"
    found = [(path, "gsnvb", False) for path in (RAW / "gsnvb").glob("*/images/*.jpg")]
    found += [
        (path, "ppe", part == "val")
        for part in ("train", "val")
        for path in (ppe / part).glob("*.jpg")
    ]
    if not found:
        raise FileNotFoundError(f"no images under {RAW}; run safety_detector.download first")
    return sorted(found)


def same_scene(names: Sequence[str]) -> list[list[int]]:
    """Image numbers of the groups in data/same_scene.json; every entry must match one image."""
    content = json.loads((ROOT / "data" / "same_scene.json").read_text(encoding="utf-8"))
    result = []
    for group in content["groups"]:
        numbers = []
        for part in group:
            found = [number for number, name in enumerate(names) if part in name]
            if len(found) != 1:
                raise ValueError(f"same_scene.json: {part!r} matches {len(found)} images")
            numbers += found
        result.append(numbers)
    return result


def write_yolo(image: Image.Image, labels: Labels, folder: Path, name: str) -> None:
    """Save a copy of at most SIZE pixels and its label file."""
    for kind in ("images", "labels"):
        (folder / kind).mkdir(parents=True, exist_ok=True)
    small = image.convert("RGB")
    small.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    small.save(folder / "images" / f"{name}.jpg", quality=92)
    lines = [
        f"{label} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"
        for label, x1, y1, x2, y2 in labels.boxes
    ]
    (folder / "labels" / f"{name}.txt").write_text("".join(lines), encoding="utf-8")


def write_json(path: Path, content: object) -> None:
    """Write a JSON file in one step."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def main() -> None:
    """Read, check, split and write everything."""
    images = find_images()
    temporary = PROCESSED.with_name("processed.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    names, labels, plain, mirrored = [], [], [], []
    problems: dict[str, Counter[str]] = defaultdict(Counter)
    for number, (path, source, _) in enumerate(images):
        name = path.relative_to(RAW).as_posix()
        try:
            found = read_labels(label_path(path).read_text(encoding="utf-8"), source)
        except (OSError, ValueError) as error:
            raise ValueError(f"{name}: {error}") from error
        problems[source].update(found.problems)
        with Image.open(path) as image:
            image.draft("RGB", (SIZE * 2, SIZE * 2))
            first, second = fingerprint(image)
            write_yolo(image, found, temporary / "all", f"{number:04d}")
        names.append(name)
        labels.append(found)
        plain.append(first)
        mirrored.append(second)
        if number % 200 == 0:
            print(f"{number}/{len(images)}", flush=True)

    distance = distances(np.array(plain), np.array(mirrored))
    group = groups(distance, DUPLICATE_LIMIT, same_scene(names))
    records = [
        Record(name, source, held_out, any(b[0] == NO_HELMET for b in label.boxes), group_number)
        for name, (_, source, held_out), label, group_number in zip(
            names, images, labels, group, strict=True
        )
    ]
    chosen = assign_splits(records)
    counts: dict[str, Counter[str]] = {split: Counter() for split in (*SPLITS, LEFT_OUT)}
    for number, (record, label) in enumerate(zip(records, labels, strict=True)):
        split = chosen[record.name]
        counts[split]["images"] += 1
        counts[split][f"images from {record.source}"] += 1
        counts[split]["images with no_helmet"] += record.bare_head
        counts[split].update(CLASSES[box[0]] for box in label.boxes)
        for kind, ending in (("images", "jpg"), ("labels", "txt")):
            target = temporary / split / kind
            target.mkdir(parents=True, exist_ok=True)
            os.replace(
                temporary / "all" / kind / f"{number:04d}.{ending}",
                target / f"{record.source}-{number:04d}.{ending}",
            )
    shutil.rmtree(temporary / "all")

    pairs = np.argwhere(np.triu(distance <= DUPLICATE_LIMIT, k=1))
    kinds = Counter(" and ".join(sorted((records[a].source, records[b].source))) for a, b in pairs)
    sizes = Counter(group)
    write_json(
        ROOT / "data" / "splits.json",
        {split: sorted(n for n, s in chosen.items() if s == split) for split in counts},
    )
    write_json(
        ROOT / "data" / "summary.json",
        {
            "seed": SEED,
            "splits": {split: dict(sorted(count.items())) for split, count in counts.items()},
            "near_duplicates": {
                "limit_bits_of_256": DUPLICATE_LIMIT,
                "pairs": dict(kinds),
                "images_in_a_group": sum(size for size in sizes.values() if size > 1),
                "largest_group": max(sizes.values()),
            },
            "label_problems": {source: dict(count) for source, count in problems.items()},
        },
    )
    config = {
        "path": PROCESSED.as_posix(),
        "train": "train/images",
        "val": "validation/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": list(CLASSES),
    }
    write_json(temporary / "data.yaml", config)  # JSON is valid YAML
    shutil.rmtree(PROCESSED, ignore_errors=True)
    os.replace(temporary, PROCESSED)
    print((ROOT / "data" / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
