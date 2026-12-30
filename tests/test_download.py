import hashlib
import io
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pytest

from safety_detector.download import (
    RUNTIME_FILES,
    ChecksumError,
    extract,
    extract_runtime,
    fetch,
    folder_digest,
)

URL = "https://example.org/file.bin"


@pytest.fixture(autouse=True)
def fake_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"content"))


def test_fetch_saves_a_correct_file_once(tmp_path: Path) -> None:
    good = hashlib.sha256(b"content").hexdigest()
    target = tmp_path / "sub" / "file.bin"
    assert fetch(URL, target, good)
    assert target.read_bytes() == b"content"
    assert not fetch(URL, target, good)


def test_fetch_keeps_the_old_file_when_the_new_one_is_wrong(tmp_path: Path) -> None:
    target = tmp_path / "file.bin"
    target.write_bytes(b"old")
    with pytest.raises(ChecksumError):
        fetch(URL, target, "0" * 64)
    assert target.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["file.bin"]
    with pytest.raises(ValueError, match="https"):
        fetch("http://example.org/file.bin", target, "0" * 64)


@pytest.mark.parametrize("name", ["../outside.txt", "a/../../outside.txt", "/outside.txt"])
def test_extract_refuses_paths_outside_the_folder(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("fine.txt", "fine")
        file.writestr(name, "bad")
    with pytest.raises(ValueError, match="unsafe"):
        extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_extract_refuses_links_and_unpacks_good_files(tmp_path: Path) -> None:
    archive = tmp_path / "link.zip"
    link = zipfile.ZipInfo("link")
    link.external_attr = 0o120777 << 16
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr(link, "/etc/passwd")
    with pytest.raises(ValueError, match="unsafe"):
        extract(archive, tmp_path / "out")
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("a/b.txt", "fine")
    extract(archive, tmp_path / "out")
    assert (tmp_path / "out" / "a" / "b.txt").read_text() == "fine"


def test_folder_digest_notices_a_change(tmp_path: Path) -> None:
    image = tmp_path / "train" / "images" / "1.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"one")
    before = folder_digest(tmp_path)
    image.write_bytes(b"two")
    assert folder_digest(tmp_path) != before


def test_extract_runtime_takes_only_the_needed_files(tmp_path: Path) -> None:
    archive = tmp_path / "package.tgz"
    with tarfile.open(archive, "w:gz") as file:
        for name in (*RUNTIME_FILES, "../../outside.js"):
            entry = tarfile.TarInfo(f"package/dist/{name}")
            entry.size = 2
            file.addfile(entry, io.BytesIO(b"ok"))
    extract_runtime(archive, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(RUNTIME_FILES)
    with tarfile.open(archive, "w:gz"):
        pass
    with pytest.raises(KeyError):
        extract_runtime(archive, tmp_path / "out")
