import re
from pathlib import Path

import pytest

from safety_detector.serve import FILES, WEB
from safety_detector.site import write_site


def test_folder_holds_exactly_the_listed_files(tmp_path: Path) -> None:
    source = tmp_path / "page"
    source.write_text("x")
    site = tmp_path / "dist"
    site.mkdir()
    (site / "old.txt").write_text("left over")
    size = write_site({"/": source, "/runtime/a.js": source}, site)
    found = {path.relative_to(site).as_posix() for path in site.rglob("*") if path.is_file()}
    assert found == {"index.html", "runtime/a.js"}
    assert size == 2


def test_a_missing_file_keeps_the_old_folder(tmp_path: Path) -> None:
    site = tmp_path / "dist"
    site.mkdir()
    with pytest.raises(SystemExit, match=r"missing: .*detector\.onnx"):
        write_site({"/detector.onnx": tmp_path / "detector.onnx"}, site)
    assert site.is_dir()


def test_no_mjs_address() -> None:
    # Python's own file server sends .mjs as text/plain on some Windows PCs.
    assert "/runtime/ort-wasm-simd-threaded.js" in FILES
    assert not [address for address in FILES if address.endswith(".mjs")]


@pytest.mark.parametrize("name", ["index.html", "app.js", "style.css"])
def test_addresses_are_relative(name: str) -> None:
    # An address that starts with "/" breaks when the page is hosted below a sub-path.
    text = (WEB / name).read_text(encoding="utf-8")
    assert not re.findall(r"""["'(`]/[\w.]""", text)
