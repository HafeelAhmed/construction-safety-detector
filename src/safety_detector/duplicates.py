"""Finds near-identical images with a perceptual hash."""

from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image

SIDE = 16
Bits = NDArray[np.bool_]


def fingerprint(image: Image.Image) -> tuple[Bits, Bits]:
    """256 bits for the image and for its mirror image: is each point brighter than the next?"""
    small = image.convert("L").resize((SIDE + 1, SIDE), Image.Resampling.BOX)
    grey = np.asarray(small, dtype=np.int16)
    return (
        (grey[:, 1:] > grey[:, :-1]).ravel(),
        (grey[:, ::-1][:, 1:] > grey[:, ::-1][:, :-1]).ravel(),
    )


def distances(plain: Bits, mirrored: Bits) -> NDArray[np.int64]:
    """Number of different bits for every pair, taking the closer of plain and mirrored."""

    def different(first: Bits, second: Bits) -> NDArray[np.int64]:
        one, two = first.astype(np.float32), second.astype(np.float32)
        same = one @ two.T + (1 - one) @ (1 - two).T
        return np.asarray(np.rint(first.shape[1] - same), dtype=np.int64)

    flipped = different(plain, mirrored)
    return np.minimum(different(plain, plain), np.minimum(flipped, flipped.T))


def groups(
    distance: NDArray[np.int64], limit: int, known: Iterable[Sequence[int]] = ()
) -> list[int]:
    """A group number per image. Images linked by a chain of close pairs share a group.

    known: groups of image numbers that are known to belong together.
    """
    parent = list(range(len(distance)))

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    pairs = [(int(a), int(b)) for a, b in np.argwhere(np.triu(distance <= limit, k=1))]
    pairs += [(members[0], other) for members in known for other in members[1:]]
    for first, second in pairs:
        parent[root(second)] = root(first)
    return [root(item) for item in range(len(parent))]
