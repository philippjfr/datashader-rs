"""Route check for the bokeh serve example: the page and the static datashader.js modules are served."""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PORT = 5079


def _get(path):
    with urllib.request.urlopen(f"http://localhost:{PORT}{path}", timeout=5) as r:
        return r.status, r.read(200)


@pytest.fixture(scope="module")
def bokeh_server():
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(ROOT / "server_app"), "--port", str(PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                _get("/server_app")
                break
            except OSError:
                time.sleep(1)
        else:
            pytest.fail("bokeh server did not start")
        yield
    finally:
        proc.terminate()
        proc.wait(10)


@pytest.mark.parametrize("name", ["datashader.js", "cmaps.js", "datashader_gpu_shade.js", "datashader_gpu_spread.js"])
def test_static_modules(bokeh_server, name):
    status, body = _get(f"/server_app/static/{name}")
    assert status == 200 and len(body) > 0
