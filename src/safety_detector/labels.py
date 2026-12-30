"""Reads the label files of both datasets into one format with five classes."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from safety_detector.classes import CLASSES

PERSON, HELMET, NO_HELMET, VEST, NO_VEST = range(len(CLASSES))
# Number in the source file -> our number. Classes that are not listed are left out.
MAPS = {
    "gsnvb": {0: HELMET, 1: NO_HELMET, 2: NO_VEST, 3: PERSON, 4: VEST},
    "ppe": {0: HELMET, 2: VEST, 5: PERSON, 6: NO_HELMET, 11: NO_VEST},
}
SOURCE_CLASSES = {"gsnvb": 5, "ppe": 12}
TINY = 0.01  # shorter side as a share of the image side: about 4 pixels at 416


@dataclass
class Labels:
    """Boxes as class, x1, y1, x2, y2 (0 to 1), and what was wrong in the file."""

    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    problems: Counter[str] = field(default_factory=Counter)


def read_labels(text: str, source: str) -> Labels:
    """Parse one YOLO label file. Unreadable lines raise; bad boxes are repaired and counted."""
    result = Labels()
    seen = set()
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"line {number}: expected 5 values, found {len(parts)}")
        label = int(parts[0])
        x, y, width, height = map(float, parts[1:])
        if not 0 <= label < SOURCE_CLASSES[source]:
            raise ValueError(f"line {number}: unknown class {label}")
        if label not in MAPS[source]:
            continue
        corners = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        if min(corners) < -0.001 or max(corners) > 1.001:
            result.problems["outside the image, cut to its edge"] += 1
        left, top, right, bottom = (min(max(value, 0.0), 1.0) for value in corners)
        if right <= left or bottom <= top:
            result.problems["no area, removed"] += 1
            continue
        box = (MAPS[source][label], left, top, right, bottom)
        if box in seen:
            result.problems["repeated box, removed"] += 1
            continue
        seen.add(box)
        if min(right - left, bottom - top) < TINY:
            result.problems["tiny, kept"] += 1
        result.boxes.append(box)
    if not result.boxes:
        result.problems["image without boxes of our classes"] += 1
    return result


def label_path(image: Path) -> Path:
    """The label file that belongs to an image, in the usual YOLO folder layout."""
    parts = list(image.parts)
    place = len(parts) - 1 - parts[::-1].index("images")
    parts[place] = "labels"
    return Path(*parts).with_suffix(".txt")
