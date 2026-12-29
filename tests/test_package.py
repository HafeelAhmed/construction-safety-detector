import safety_detector


def test_package_is_installed() -> None:
    assert safety_detector.__doc__
