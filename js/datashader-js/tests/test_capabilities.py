"""The capability report a page sends its server: adapter limits, memory, WASM and bandwidth."""

import math


def test_capabilities_report(ds_page):
    caps = ds_page.evaluate("() => ds.capabilities()")
    assert caps["version"] == ds_page.evaluate("() => ds.CAPABILITIES_VERSION")
    assert caps["wasm"]["available"] and caps["wasm"]["simd"]
    # The static test server sends no COOP/COEP headers, so SharedArrayBuffer is unavailable.
    assert caps["cross_origin_isolated"] is False
    assert caps["wasm"]["threads"] is False
    assert caps["hardware_concurrency"] >= 1
    # Chromium rounds deviceMemory to a power of two and caps it (at 8 in older releases).
    assert math.log2(caps["device_memory_gb"]).is_integer()
    assert caps["js_heap_limit_bytes"] > 0
    assert "cpu" in caps["backends"]
    assert caps["user_agent"].startswith("Mozilla/")
    assert not ds_page.errors


def test_capabilities_webgpu_limits(ds_page, require_webgpu):
    gpu = ds_page.evaluate("async () => (await ds.capabilities()).webgpu")
    limits = gpu["limits"]
    # WebGPU's guaranteed minimums.
    assert limits["max_storage_buffer_binding_size"] >= 128 * 2**20
    assert limits["max_buffer_size"] >= 256 * 2**20
    assert limits["max_compute_workgroups_per_dimension"] >= 65535
    assert isinstance(gpu["is_fallback_adapter"], bool)
    assert gpu["features"] == sorted(gpu["features"])
    # Probing requests an adapter only; the device datashader-js creates later gets these limits.
    info = ds_page.evaluate("() => ds.gpuInfo()")
    assert info["maxStorageBufferBindingSize"] == limits["max_storage_buffer_binding_size"]
    assert info["maxBufferSize"] == limits["max_buffer_size"]


def test_capabilities_bandwidth(ds_page, static_server):
    """A timed fetch when given a URL, else the page's own larger downloads."""
    measured = ds_page.evaluate(
        "async (u) => (await ds.capabilities({bandwidthUrl: u})).bandwidth",
        f"{static_server}/src/datashader.js",
    )
    assert measured["source"] == "measured"
    assert measured["bytes"] > 64 * 1024
    assert measured["mbps"] > 0
    # Importing the module downloaded src/datashader.js (well over 64 KB) without the cache.
    passive = ds_page.evaluate("async () => (await ds.capabilities())")
    # The page is served from localhost, so the browser's network hint is never used.
    assert passive["loopback"] is True
    assert passive["bandwidth"] is not None and passive["bandwidth"]["source"] == "resource-timing"
