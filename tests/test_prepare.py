import numpy as np
import pytest
from PIL import Image

from safety_detector.duplicates import distances, fingerprint, groups
from safety_detector.labels import HELMET, NO_HELMET, PERSON, read_labels
from safety_detector.prepare import Record, assign_splits


def test_both_sources_become_the_same_classes() -> None:
    assert [b[0] for b in read_labels("3 .5 .5 .2 .2\n1 .5 .5 .1 .1", "gsnvb").boxes] == [
        PERSON,
        NO_HELMET,
    ]
    # Gloves (1) are left out.
    found = read_labels("5 .5 .5 .2 .2\n1 .5 .5 .1 .1\n0 .5 .5 .1 .1", "ppe")
    assert [box[0] for box in found.boxes] == [PERSON, HELMET]


def test_bad_boxes_are_repaired_and_counted() -> None:
    text = "3 .95 .5 .2 .2\n3 .5 .5 0 .2\n3 .3 .3 .1 .1\n3 .3 .3 .1 .1\n3 .5 .5 .005 .2\n"
    found = read_labels(text, "gsnvb")
    assert len(found.boxes) == 3
    assert found.boxes[0][3] == 1.0
    assert sorted(found.problems.values()) == [1, 1, 1, 1]
    assert read_labels("", "gsnvb").problems["image without boxes of our classes"] == 1


@pytest.mark.parametrize("line", ["1 .5 .5 .1", "9 .5 .5 .1 .1", "x .5 .5 .1 .1"])
def test_unreadable_lines_are_refused(line: str) -> None:
    with pytest.raises(ValueError):
        read_labels(line, "gsnvb")


def test_changed_copies_are_found_and_other_images_are_not() -> None:
    rng = np.random.default_rng(1)

    def picture() -> Image.Image:
        coarse = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8))
        return coarse.resize((320, 320), Image.Resampling.BICUBIC)

    first, other = picture(), picture()
    mirrored = first.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    copies = [first, first.resize((200, 150)).point(lambda v: v * 0.8), mirrored, other]
    prints = [fingerprint(image) for image in copies]
    distance = distances(np.array([p[0] for p in prints]), np.array([p[1] for p in prints]))
    assert (distance == distance.T).all()
    found = groups(distance, 40)
    assert found[0] == found[1] == found[2] != found[3]
    linked = groups(distance, 40, [[2, 3]])
    assert len(set(linked)) == 1


def test_groups_stay_together_and_the_test_split_is_real() -> None:
    records = [
        Record(f"g{i}", "gsnvb", False, i < 40, i // 2)  # pairs of near-identical photos
        for i in range(200)
    ]
    records += [Record(f"p{i}", "ppe", i % 5 == 0, True, 1000 + i) for i in range(50)]
    records += [Record(f"place{i}", "gsnvb", False, i == 0, 5000) for i in range(6)]
    records.append(Record("copy of g0", "ppe", False, True, 0))
    records.append(Record("copy of p0", "gsnvb", False, True, 1000))
    chosen = assign_splits(records)
    assert chosen == assign_splits(records[::-1])
    assert len(chosen) == len(records)
    assert all(chosen[f"g{i}"] == chosen[f"g{i + 1}"] for i in range(0, 200, 2))
    assert chosen["copy of g0"] == chosen["copy of p0"] == "left_out"
    assert {chosen[f"place{i}"] for i in range(6)} == {"train"}
    test = [name for name, split in chosen.items() if split == "test"]
    assert all(name.startswith("g") for name in test)
    assert sum(int(name[1:]) < 40 for name in test) == 22  # half of 41, in whole pairs
    assert {name for name, s in chosen.items() if s == "ppe_test"} == {
        f"p{i}" for i in range(0, 50, 5)
    }
