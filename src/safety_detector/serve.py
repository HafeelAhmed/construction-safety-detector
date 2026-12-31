"""Serves the demo page on this computer only.

Run: uv run python -m safety_detector.serve [--open]
The page does all work in the browser. The server hands out fixed files and accepts no uploads.
"""

import argparse
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from safety_detector.build_cpp import LICENCES, WASM
from safety_detector.download import ROOT, RUNTIME, RUNTIME_FILES
from safety_detector.export import MODEL

WEB = ROOT / "web"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".wasm": "application/wasm",
    ".jpg": "image/jpeg",
    ".txt": "text/plain; charset=utf-8",
    ".onnx": "application/octet-stream",
}
FILES = {
    "/": WEB / "index.html",
    "/style.css": WEB / "style.css",
    "/app.js": WEB / "app.js",
    "/settings.json": WEB / "settings.json",
    "/sample.jpg": WEB / "sample.jpg",
    "/licences.txt": LICENCES,
    "/boxes.wasm": WASM,
    "/detector.onnx": MODEL,
    # Some plain servers send .mjs files as text, which browsers refuse to run; .js is safe.
    **{f"/runtime/{name.replace('.mjs', '.js')}": RUNTIME / name for name in RUNTIME_FILES},
}
HEADERS = {
    # The rest of the policy is in index.html, so that it also holds on other servers.
    "Content-Security-Policy": "frame-ancestors 'none'",
    # These two let the browser use several threads.
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class Server(ThreadingHTTPServer):
    """Refuses a port that is in use; Windows would let two servers share it silently."""

    allow_reuse_address = sys.platform != "win32"


class Handler(BaseHTTPRequestHandler):
    """Answers GET requests for the files listed in FILES and nothing else."""

    def do_GET(self) -> None:
        """Send one of the fixed files."""
        path = FILES.get(self.path.split("?")[0])
        if path is None or not path.is_file():
            self.send_error(404)
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", TYPES[path.suffix])
        self.send_header("Content-Length", str(len(content)))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)


def main() -> None:
    """Check that everything is there, then serve until Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--open", action="store_true", help="also open the browser")
    arguments = parser.parse_args()
    port = arguments.port
    if missing := [str(path.relative_to(ROOT)) for path in FILES.values() if not path.is_file()]:
        raise SystemExit(f"missing: {', '.join(missing)}. See the README for the earlier steps.")
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError as error:
        raise SystemExit(f"cannot use port {port}: {error}. Try --port 8010.") from error
    with server:
        print(f"Open http://127.0.0.1:{port} in your browser. Stop with Ctrl+C.", flush=True)
        if arguments.open:
            webbrowser.open(f"http://127.0.0.1:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")


if __name__ == "__main__":
    main()
