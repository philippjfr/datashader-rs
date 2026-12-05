"""The browser's capability report: parsing in Python and the report a rendered page produces."""

import json
import math

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.resources import INLINE

from datashader_bokeh import ClientCapabilities, DatashaderRenderer
from datashader_bokeh.capabilities import CAPABILITIES_VERSION
from helpers import WAIT_FRAME, open_page

# A report with a hardware adapter; the values are illustrative.
REPORT = {
    "version": 1,
    "user_agent": "Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/143.0.0.0",
    "webgpu": {
        "vendor": "nvidia",
        "architecture": "turing",
        "device": None,
        "description": None,
        "is_fallback_adapter": False,
        "features": ["bgra8unorm-storage", "timestamp-query"],
        "limits": {
            "max_buffer_size": 4294967296,
            "max_storage_buffer_binding_size": 2147483644,
            "max_storage_buffers_per_shader_stage": 10,
            "max_compute_workgroups_per_dimension": 65535,
            "max_compute_invocations_per_workgroup": 1024,
            "max_compute_workgroup_storage_size": 49152,
        },
    },
    "device_memory_gb": 8,
    "js_heap_limit_bytes": 4294705152,
    "hardware_concurrency": 24,
    "cross_origin_isolated": False,
    "wasm": {"available": True, "simd": True, "threads": False},
    "backends": ["webgpu", "cpu", "wasm"],
    "network": {"effective_type": "4g", "downlink_mbps": 10, "rtt_ms": 50, "save_data": False},
    "bandwidth": {"mbps": 800.0, "bytes": 1048576, "ms": 10.48576, "source": "measured"},
}


def test_parse_full_report():
    caps = ClientCapabilities.from_report(REPORT)
    assert caps.version == CAPABILITIES_VERSION == 1
    assert caps.hardware_webgpu
    assert caps.webgpu.vendor == "nvidia" and caps.webgpu.device is None
    assert caps.webgpu.max_binding_bytes == 2147483644
    assert caps.webgpu.features == ("bgra8unorm-storage", "timestamp-query")
    assert caps.device_memory_bytes == 8 * 2**30
    assert caps.js_heap_limit_bytes == 4294705152
    assert caps.hardware_concurrency == 24
    assert (caps.wasm, caps.wasm_simd, caps.wasm_threads) == (True, True, False)
    assert caps.cross_origin_isolated is False
    assert caps.backends == ("webgpu", "cpu", "wasm")
    assert caps.network["effective_type"] == "4g"
    assert caps.bandwidth.source == "measured"
    # 100 MB at 800 Mbps.
    assert caps.transfer_seconds(100_000_000) == pytest.approx(1.0)
    assert caps.raw["user_agent"] == REPORT["user_agent"]
    assert ClientCapabilities.from_report(json.loads(json.dumps(REPORT))) == caps


@pytest.mark.parametrize(
    "change, check",
    [
        ({"webgpu": None}, lambda c: c.webgpu is None and not c.hardware_webgpu),
        (
            {"webgpu": {**REPORT["webgpu"], "is_fallback_adapter": True}},
            lambda c: c.webgpu is not None and not c.hardware_webgpu,
        ),
        ({"webgpu": {"limits": {"max_buffer_size": 2**28}}}, lambda c: c.webgpu.max_binding_bytes == 2**28),
        ({"webgpu": {"limits": "nope"}}, lambda c: c.webgpu.max_binding_bytes is None),
        ({"device_memory_gb": None}, lambda c: c.device_memory_bytes is None),
        ({"device_memory_gb": 0.5}, lambda c: c.device_memory_bytes == 2**29),
        ({"device_memory_gb": True}, lambda c: c.device_memory_gb is None),
        ({"device_memory_gb": float("nan")}, lambda c: c.device_memory_gb is None),
        ({"hardware_concurrency": "24"}, lambda c: c.hardware_concurrency is None),
        ({"hardware_concurrency": -3}, lambda c: c.hardware_concurrency is None),
        ({"device_memory_gb": 0}, lambda c: c.device_memory_gb is None),
        ({"webgpu": {"limits": {"max_buffer_size": -5}}}, lambda c: c.webgpu.max_binding_bytes is None),
        ({"wasm": None}, lambda c: (c.wasm, c.wasm_simd, c.wasm_threads) == (None, None, None)),
        ({"bandwidth": None}, lambda c: c.bandwidth is None and c.transfer_seconds(10) is None),
        ({"bandwidth": {"mbps": 0, "source": "measured"}}, lambda c: c.bandwidth is None),
        (
            {"bandwidth": {"mbps": 10, "bytes": None, "ms": None, "source": "network-information"}},
            lambda c: c.bandwidth.source == "network-information" and c.transfer_seconds(1_250_000) == 1.0,
        ),
        ({"backends": "webgpu"}, lambda c: c.backends == ()),
        ({"extra": {"anything": 1}}, lambda c: "extra" in c.raw),
    ],
)
def test_parse_is_lenient(change, check):
    """Missing, malformed and unknown values become None (or empty) one field at a time."""
    assert check(ClientCapabilities.from_report({**REPORT, **change}))


def test_minimal_and_newer_reports():
    caps = ClientCapabilities.from_report({"version": 1})
    assert caps.webgpu is None and caps.bandwidth is None and caps.hardware_concurrency is None
    # A newer report's keys may mean something else, so nothing but the version is trusted.
    newer = ClientCapabilities.from_report({**REPORT, "version": CAPABILITIES_VERSION + 1})
    assert newer.version == CAPABILITIES_VERSION + 1
    assert newer.webgpu is None and newer.bandwidth is None and newer.device_memory_gb is None
    assert newer.raw["hardware_concurrency"] == 24


@pytest.mark.parametrize("report", [None, [], {"version": None}, {"version": 0}, {"version": 1.5}, {}])
def test_invalid_reports_raise(report):
    with pytest.raises((TypeError, ValueError)):
        ClientCapabilities.from_report(report)


def test_renderer_property_is_readonly_and_parsed():
    from bokeh.models import ColumnDataSource

    r = DatashaderRenderer(source=ColumnDataSource({"x": [0], "y": [0]}), x="x", y="y")
    assert r.capabilities is None and r.client_capabilities is None
    with pytest.raises(RuntimeError):
        r.capabilities = REPORT
    # What the browser's document patch does.
    r.set_from_json("capabilities", REPORT)
    assert r.client_capabilities == ClientCapabilities.from_report(REPORT)
    # A report the browser sent without a valid version reads as no report.
    r.set_from_json("capabilities", {"version": "1"})
    assert r.client_capabilities is None


def test_page_reports_capabilities(browser, server, pages_dir):
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    x = np.linspace(0, 1, 1000, dtype=np.float32)
    fig = figure(width=300, height=200)
    fig.renderers.append(
        DatashaderRenderer(
            source=ColumnDataSource({"x": x, "y": x}), x="x", y="y", backend="cpu", bandwidth_probe="probe.bin"
        )
    )
    (pages_dir / "probe.bin").write_bytes(bytes(1 << 20))
    (pages_dir / "capabilities.html").write_text(file_html(fig, INLINE, "capabilities"))
    pg = open_page(browser, f"{server}/capabilities.html")
    try:
        pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
        pg.wait_for_function("() => window.__ds().r.model.capabilities != null", timeout=30000)
        report = pg.evaluate("() => window.__ds().r.model.capabilities")
        caps = ClientCapabilities.from_report(report)
        assert caps.version == CAPABILITIES_VERSION
        assert caps.wasm and caps.wasm_simd
        assert caps.hardware_concurrency >= 1
        assert math.log2(caps.device_memory_gb).is_integer()
        # The extension bundles the inline WASM build, so the backend is registered.
        assert "wasm" in caps.backends
        assert caps.bandwidth.source == "measured" and caps.bandwidth.bytes == 1 << 20
        assert not pg.errors, pg.errors
    finally:
        pg.close()
