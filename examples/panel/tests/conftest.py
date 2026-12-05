"""Fixtures for the Panel example, shared with the datashader-js suite.

The browser and static-server fixtures live in js/datashader-js/tests/conftest.py; loading that
file under another module name keeps one definition of the WebGPU launch flags.
"""

import importlib.util
import socket
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent
_PKG_CONFTEST = EXAMPLE.parent.parent / "js" / "datashader-js" / "tests" / "conftest.py"

_spec = importlib.util.spec_from_file_location("datashader_js_conftest", _PKG_CONFTEST)
_pkg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pkg)

JS_PACKAGE = _pkg.ROOT
GPU_ARGS = _pkg.GPU_ARGS
_Handler = _pkg._Handler
browser_gpu = _pkg.browser_gpu
static_server = _pkg.static_server
ds_page = _pkg.ds_page
gpu_adapter = _pkg.gpu_adapter
real_gpu = _pkg.real_gpu
webgpu_available = _pkg.webgpu_available
require_webgpu = _pkg.require_webgpu


def free_port():
    """An unused localhost port, so concurrent runs of this suite don't collide."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
