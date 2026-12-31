"""Compiles cpp/boxes.cpp to WebAssembly for the page and to a native library for the tests.

Also collects the licence texts that the page links to.

Run: uv run python -m safety_detector.build_cpp
Uses the compiler from the "ziglang" package, so nothing has to be installed by hand.
"""

import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import psutil

from safety_detector.download import ROOT

BUILD = ROOT / "build"
NATIVE = BUILD / ("boxes.dll" if sys.platform == "win32" else "libboxes.so")
WASM = BUILD / "boxes.wasm"
LICENCES = BUILD / "licences.txt"
CREDITS = """Not covered by the MIT licence of this project's own code:

detector.onnx: a YOLOX-Tiny model (Megvii-BaseDetection/YOLOX, start weights from
  https://huggingface.co/LibreYOLO/LibreYOLOXt, Apache-2.0),
  changed by further training on two photo sets that are stated to be CC BY 4.0:
  "construction safety", Roboflow 100, anonymous author (rights to some photos are doubtful), and
  "Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026".
sample.jpg: ultralytics-ppe-nov2026-050.jpg from the Construction-PPE set above, made smaller.
  CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
runtime/: ONNX Runtime Web 1.31.1, MIT, https://www.npmjs.com/package/onnxruntime-web
"""
STRICT = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wconversion", "-Wshadow", "-Werror"]
EXPORTS = ("input", "output", "limits", "find")


def build() -> None:
    """Compile both versions on at most 4 processor threads; a compiler error stops the program."""
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):  # not on macOS; the compiler inherits it
        allowed = process.cpu_affinity()
        process.cpu_affinity(allowed[:4])
    try:
        compile_both()
        write_licences()
    finally:
        if hasattr(process, "cpu_affinity"):
            process.cpu_affinity(allowed)


def compile_both() -> None:
    """Run the compiler twice."""
    BUILD.mkdir(exist_ok=True)
    source = str(ROOT / "cpp" / "boxes.cpp")
    compiler = [sys.executable, "-m", "ziglang", "c++", *STRICT, source]
    subprocess.run([*compiler, "-shared", "-fPIC", "-o", str(NATIVE)], check=True)  # noqa: S603
    wasm = ["-target", "wasm32-freestanding", "-nostdlib", "-Wl,--no-entry"]
    wasm += ["-s"]  # without debug data, which holds the folder names of this computer
    wasm += [f"-Wl,--export={name}" for name in EXPORTS]
    subprocess.run([*compiler, *wasm, "-o", str(WASM)], check=True)  # noqa: S603


def write_licences() -> None:
    """Join this project's licence, the credits and the licence texts of what the page uses."""
    runtime = distribution("onnxruntime")
    apache = "libreyolo-1.10.0.dist-info/licenses/licenses/Apache-2.0.txt"
    parts = {
        "This project's own code": ROOT / "LICENSE",
        "Apache-2.0, for the YOLOX start weights": distribution("libreyolo").locate_file(apache),
        "ONNX Runtime": runtime.locate_file("onnxruntime/LICENSE"),
        "Libraries inside ONNX Runtime": runtime.locate_file("onnxruntime/ThirdPartyNotices.txt"),
    }
    texts = [f"=== {name} ===\n\n{Path(str(p)).read_text('utf-8')}" for name, p in parts.items()]
    LICENCES.write_text("\n\n".join([CREDITS, *texts]), encoding="utf-8")


if __name__ == "__main__":
    build()
    print(f"built {NATIVE.name} and {WASM.name}")
