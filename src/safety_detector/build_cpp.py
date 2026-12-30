"""Compiles cpp/boxes.cpp to WebAssembly for the page and to a native library for the tests.

Run: uv run python -m safety_detector.build_cpp
Uses the compiler from the "ziglang" package, so nothing has to be installed by hand.
"""

import subprocess
import sys

from safety_detector.download import ROOT

BUILD = ROOT / "build"
NATIVE = BUILD / ("boxes.dll" if sys.platform == "win32" else "libboxes.so")
WASM = BUILD / "boxes.wasm"
STRICT = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wconversion", "-Wshadow", "-Werror"]
EXPORTS = ("input", "output", "limits", "find")


def build() -> None:
    """Compile both versions; a compiler error stops the program."""
    BUILD.mkdir(exist_ok=True)
    source = str(ROOT / "cpp" / "boxes.cpp")
    compiler = [sys.executable, "-m", "ziglang", "c++", *STRICT, source]
    subprocess.run([*compiler, "-shared", "-fPIC", "-o", str(NATIVE)], check=True)  # noqa: S603
    wasm = ["-target", "wasm32-freestanding", "-nostdlib", "-Wl,--no-entry"]
    wasm += [f"-Wl,--export={name}" for name in EXPORTS]
    subprocess.run([*compiler, *wasm, "-o", str(WASM)], check=True)  # noqa: S603


if __name__ == "__main__":
    build()
    print(f"built {NATIVE.name} and {WASM.name}")
