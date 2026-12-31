import threading
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from safety_detector.serve import Handler, Server


@pytest.fixture
def address() -> Iterator[str]:
    with Server(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


def test_page_is_served_with_a_strict_policy(address: str) -> None:
    with urllib.request.urlopen(address + "/") as answer:  # noqa: S310
        text = answer.read().decode()
        assert "Demo, not a safety system." in text
        assert "default-src 'none'" in text and "connect-src 'self'" in text
        assert answer.headers["Content-Security-Policy"] == "frame-ancestors 'none'"


@pytest.mark.parametrize("path", ["/../pyproject.toml", "/pyproject.toml", "/web/app.js", "/data"])
def test_other_files_are_not_served(address: str, path: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(address + path)  # noqa: S310
    assert error.value.code == 404


def test_uploads_are_refused(address: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(address + "/", data=b"picture")  # noqa: S310
    assert error.value.code == 501


def test_a_used_port_is_refused(address: str) -> None:
    port = int(address.rsplit(":", 1)[1])
    with pytest.raises(OSError), Server(("127.0.0.1", port), Handler):
        pass
