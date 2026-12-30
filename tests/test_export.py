import numpy as np
import pytest

from safety_detector.export import ExportMismatchError, differences


def test_differences_by_hand() -> None:
    first = np.zeros((1, 2, 10))
    first[0, 0, 4] = first[0, 0, 5] = 1.0  # the only row with something in it
    second = first.copy()
    second[0, 0, 2] = 0.25
    second[0, 1, 0] = 90.0  # an empty row, so its box does not matter
    second[0, 1, 6] = 0.125
    assert differences(first, second) == (0.25, 0.125)
    with pytest.raises(ExportMismatchError):
        differences(first, second[:, :1])
