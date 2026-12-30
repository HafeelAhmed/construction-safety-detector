"""Downloads both datasets and the pretrained weights, and checks them.

Run: uv run python -m safety_detector.download
"""

import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
SOURCES = ROOT / "data" / "sources.json"
RUNTIME = MODELS / "onnxruntime-web"
RUNTIME_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
MAX_UNPACKED = 2_000_000_000


class ChecksumError(Exception):
    """A downloaded file is not the one this project was built with."""


def fetch(url: str, target: Path, sha256: str) -> bool:
    """Download one file unless a correct copy is there. Returns True if it was downloaded."""
    if target.exists() and file_hash(target) == sha256:
        return False
    if not url.startswith("https://"):
        raise ValueError(f"not an https address: {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with (
        urllib.request.urlopen(url, timeout=60) as response,  # noqa: S310 - https checked above
        temporary.open("wb") as file,
    ):
        shutil.copyfileobj(response, file, 1 << 20)
    found = file_hash(temporary)
    if found != sha256:
        temporary.unlink()
        raise ChecksumError(f"{target.name}: expected {sha256[:12]}, got {found[:12]}")
    os.replace(temporary, target)
    return True


def file_hash(path: Path) -> str:
    """SHA-256 of one file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def folder_digest(folder: Path) -> str:
    """One SHA-256 over the names and contents of all images and labels in a folder."""
    lines = [
        f"{path.relative_to(folder).as_posix()} {file_hash(path)}\n"
        for path in folder.glob("*/*/*")
        if path.is_file() and not path.relative_to(folder).parts[0].startswith(".")
    ]
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def extract(archive: Path, target: Path) -> None:
    """Unpack a zip, refusing names that leave the folder, links and very large contents."""
    if target.exists():
        return
    temporary = target.with_name(target.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    with zipfile.ZipFile(archive) as file:
        entries = file.infolist()
        if sum(entry.file_size for entry in entries) > MAX_UNPACKED:
            raise ValueError(f"{archive.name}: unpacked size is over {MAX_UNPACKED} bytes")
        root = temporary.resolve()
        for entry in entries:
            is_link = (entry.external_attr >> 16) & 0o170000 == 0o120000
            if is_link or not (root / entry.filename).resolve().is_relative_to(root):
                raise ValueError(f"{archive.name}: unsafe entry {entry.filename!r}")
        file.extractall(temporary)  # noqa: S202 - every entry checked above
    os.replace(temporary, target)


def extract_runtime(archive: Path, target: Path) -> None:
    """Take the few files the page needs out of the npm package."""
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as file:
        for name in RUNTIME_FILES:
            content = file.extractfile(f"package/dist/{name}")
            if content is None:
                raise ValueError(f"{archive.name}: {name} is not a file")
            temporary = target / f"{name}.tmp"
            temporary.write_bytes(content.read())
            os.replace(temporary, target / name)


def fetch_for_demo(sources: dict[str, dict[str, str]]) -> None:
    """Fetch only what the page needs besides the trained model."""
    runtime = sources["browser_runtime"]
    archive = MODELS / "onnxruntime-web.tgz"
    fetch(runtime["url"], archive, runtime["sha256"])
    extract_runtime(archive, RUNTIME)
    print("ready: onnxruntime-web", flush=True)


def main() -> None:
    """Fetch, check and unpack both datasets."""
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    fetch_for_demo(sources)
    ppe, gsnvb = sources["ppe"], sources["gsnvb"]
    for name, weights in sources["weights"]["files"].items():
        fetch(weights["url"], MODELS / name, weights["sha256"])
        print(f"ready: {name}", flush=True)
    fetch(ppe["url"], RAW / "construction-ppe.zip", ppe["sha256"])
    extract(RAW / "construction-ppe.zip", RAW / "ppe")
    print("ready: ppe", flush=True)
    folder = RAW / "gsnvb"
    snapshot_download(
        gsnvb["repo"],
        repo_type="dataset",
        revision=gsnvb["revision"],
        local_dir=folder,
        max_workers=4,
    )
    found = folder_digest(folder)
    if found != gsnvb["digest"]:
        raise ChecksumError(f"gsnvb: expected {gsnvb['digest'][:12]}, got {found}")
    print("ready: gsnvb")


if __name__ == "__main__":
    main()
