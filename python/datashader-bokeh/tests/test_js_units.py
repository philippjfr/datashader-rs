"""Run the pure-JS unit tests in tests/js/*.test.mjs with Node's built-in test runner."""

import shutil
import subprocess
from pathlib import Path

import pytest

JS_TESTS = sorted((Path(__file__).resolve().parent / "js").glob("*.test.mjs"))


@pytest.mark.parametrize("test_file", JS_TESTS, ids=lambda p: p.stem)
def test_js_unit_suite(test_file):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    out = subprocess.run([node, "--test", str(test_file)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
