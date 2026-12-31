"""Writes the page as a folder that any plain file server can host, from any path.

Run: uv run python -m safety_detector.site
The folder contains the trained model. Hosting it shares the model: see "Rights" in the README.
"""

import shutil
from pathlib import Path

from safety_detector.download import ROOT
from safety_detector.serve import FILES

SITE = ROOT / "dist"


def write_site(files: dict[str, Path], site: Path) -> int:
    """Replace the folder with copies of these files. Returns the size in bytes."""
    if missing := [str(path) for path in files.values() if not path.is_file()]:
        raise SystemExit(f"missing: {', '.join(missing)}. See the README for the earlier steps.")
    temporary = site.with_name(site.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    for address, path in files.items():
        target = temporary / (address.strip("/") or "index.html")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    if site.exists():
        shutil.rmtree(site)
    temporary.rename(site)
    return sum(path.stat().st_size for path in site.rglob("*") if path.is_file())


if __name__ == "__main__":
    size = write_site(FILES, SITE)
    print(f"wrote {SITE} ({size / 1e6:.1f} MB)")
    print("It contains the trained model. Hosting it shares the model: see Rights in the README.")
