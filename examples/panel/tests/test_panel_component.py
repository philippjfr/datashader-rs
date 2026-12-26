"""The DatashaderPoints component in a served Panel app, driven through Playwright."""

import io

import numpy as np
import panel as pn
import pytest
from PIL import Image

from conftest import free_port
from datashader_panel import BUNDLE, BUNDLE_IMPORTS, DatashaderPoints, _bundle_path, _module_source

PORT = free_port()


@pytest.fixture(autouse=True)
def server_cleanup():
    try:
        yield
    finally:
        pn.state.reset()


def make_component(n=20_000, **kwargs):
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, n), rng.normal(0, 1, n)
    comp = DatashaderPoints(canvas_width=300, canvas_height=300, **kwargs)
    comp.set_data(x, y, np.sin(x) + y, home_x=(-4, 4), home_y=(-4, 4))
    return comp, x, y


@pytest.fixture
def served(browser_gpu):
    """Serve one component and yield (component, page); server and page are closed after."""
    comp, x, y = make_component()
    server = pn.serve(comp, port=PORT, show=False, threaded=True)
    page = browser_gpu.new_page(viewport={"width": 900, "height": 700})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://localhost:{PORT}/")
    page.wait_for_function("() => window.__ds?.canvas.dataset.rendered", timeout=30_000)
    # Let the first frame and the device-lost probe settle; pointer events sent while the
    # initial draw is still running can be consumed before the interaction handlers see them.
    page.wait_for_timeout(800)
    page.errors = errors
    try:
        yield comp, page
    finally:
        page.close()
        server.stop()


def rendered(page):
    return int(page.evaluate("() => Number(window.__ds.canvas.dataset.rendered || 0)"))


def wait_for(page, fn, timeout=10_000):
    waited = 0
    while waited < timeout:
        if fn():
            return
        page.wait_for_timeout(100)
        waited += 100
    raise AssertionError("condition not met")


def test_renders_nonblank_canvas(served):
    """The canvas is sized as requested, has opaque pixels, and Python receives the status line."""
    comp, page = served
    wait_for(page, lambda: comp.status != "")
    assert not page.errors
    assert "aggregate" in comp.status and "shade" in comp.status
    assert comp.used_backend in ("webgpu", "wasm", "cpu")
    assert comp.timings["n"] == 20_000
    assert page.evaluate("() => Object.values(window.__ds.module).every((v) => v !== undefined)")
    # A presented WebGPU canvas cannot be read back with drawImage after the frame (the
    # swapchain texture is cleared), so check the pixels in the page screenshot instead.
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, w: r.width, h: r.height, cw: window.__ds.canvas.width,"
        " ch: window.__ds.canvas.height}; }"
    )
    assert (box["cw"], box["ch"]) == (300, 300)
    shot = np.asarray(
        Image.open(
            io.BytesIO(page.screenshot(clip={"x": box["x"], "y": box["y"], "width": box["w"], "height": box["h"]}))
        ).convert("RGB")
    )
    info = {"lit": int((shot.astype(int).sum(axis=2) > 30).sum())}
    assert info["lit"] > 1000


def test_wheel_zoom_syncs_to_python(served):
    """Wheel zoom re-aggregates in JS and the debounced range sync reaches the Python params."""
    comp, page = served
    before = rendered(page)
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }"
    )
    page.mouse.move(*box)
    for _ in range(3):
        page.mouse.wheel(0, -300)
        page.wait_for_timeout(50)
    wait_for(page, lambda: comp.x_range[1] - comp.x_range[0] < 7.5)
    assert rendered(page) > before
    assert comp.x_range[1] - comp.x_range[0] < 8
    # Zooming about the center keeps the range roughly centred.
    assert abs(sum(comp.x_range) / 2) < 0.5


def test_drag_pans(served):
    """Dragging moves both ranges by the pixel distance in data units."""
    comp, page = served
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }"
    )
    page.mouse.move(*box)
    page.mouse.down()
    page.mouse.move(box[0] + 75, box[1], steps=5)
    page.mouse.up()
    # 75 px of 300 on an 8-wide range moves the view left by 2.
    wait_for(page, lambda: abs(comp.x_range[0] + 6.0) < 0.2)
    assert abs(comp.x_range[1] - 2.0) < 0.2


def test_python_changes_rerender(served):
    """Changing agg, how and the range from Python redraws without re-uploading the points."""
    comp, page = served
    before = rendered(page)
    pts_before = page.evaluate("() => window.__ds.points.n")
    comp.param.update(agg="mean", how="log", x_range=(-1.0, 1.0), y_range=(-1.0, 1.0))
    wait_for(page, lambda: rendered(page) > before and "upload" not in comp.status)
    wait_for(page, lambda: page.evaluate("() => window.__dsLast.agg") == "mean")
    last = page.evaluate("() => ({agg: window.__dsLast.agg, xr: window.__dsLast.xRange})")
    assert last["xr"] == [-1.0, 1.0]
    assert page.evaluate("() => window.__ds.points.n") == pts_before


def test_cpu_backend_selectable(served):
    """Forcing the cpu backend re-uploads on the CPU and reports it."""
    comp, page = served
    comp.backend = "cpu"
    wait_for(page, lambda: comp.used_backend == "cpu")
    assert "backend cpu" in comp.status


def test_wasm_backend_selectable(served):
    """The built datashader-wasm bundle embeds WASM, and the wasm backend runs."""
    comp, page = served
    comp.backend = "wasm"
    wait_for(page, lambda: comp.used_backend == "wasm")
    assert "backend wasm" in comp.status
    assert not page.errors


@pytest.mark.gpu
def test_pan_zoom_loop_has_no_readback_and_no_leak(served):
    """Wheel zooming on the WebGPU path maps no buffers (count) and leaves no extra buffers."""
    comp, page = served
    wait_for(page, lambda: comp.used_backend != "")
    if comp.used_backend != "webgpu":
        pytest.skip("webgpu backend not active")
    comp.agg = "count"
    wait_for(page, lambda: page.evaluate("() => window.__dsLast.agg") == "count")
    page.wait_for_timeout(300)
    before = page.evaluate("async () => await window.__ds.module.gpuStats()")
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return [r.x + r.width / 2, r.y + r.height / 2]; }"
    )
    page.mouse.move(*box)
    n0 = rendered(page)
    for _ in range(8):
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(40)
    wait_for(page, lambda: rendered(page) > n0)
    page.wait_for_timeout(400)
    after = page.evaluate("async () => await window.__ds.module.gpuStats()")
    frames = rendered(page) - n0
    # Exactly one 16-byte timestamp mapping per frame (count has no other mapping); an
    # aggregate readback would add one more per frame.
    assert after["mapCalls"] - before["mapCalls"] <= frames, (frames, before, after)
    assert after["liveBuffers"] == before["liveBuffers"], (before, after)
    assert after["buffersCreated"] > before["buffersCreated"]


@pytest.fixture
def served_cat(browser_gpu):
    """A component with four overlapping classes in count_cat mode."""
    rng = np.random.default_rng(1)
    n = 40_000
    codes = rng.integers(0, 4, n).astype(np.uint8)
    x = rng.normal(codes * 0.8 - 1.2, 0.8)
    y = rng.normal(0, 1, n)
    comp = DatashaderPoints(canvas_width=300, canvas_height=300, agg="count_cat")
    comp.color_key = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    comp.set_data(x, y, categories=codes, category_names=list("abcd"), home_x=(-4, 4), home_y=(-4, 4))
    server = pn.serve(comp, port=PORT, show=False, threaded=True)
    page = browser_gpu.new_page(viewport={"width": 900, "height": 700})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://localhost:{PORT}/")
    page.wait_for_function("() => window.__ds?.canvas.dataset.rendered", timeout=30_000)
    page.errors = errors
    try:
        yield comp, page
    finally:
        page.close()
        server.stop()


def test_categorical_mode_renders_and_mixes(served_cat):
    """count_cat renders colours from the key, overlaps blend, and zooming reads nothing back."""
    comp, page = served_cat
    wait_for(page, lambda: comp.status != "")
    assert "error" not in comp.status, comp.status
    assert not page.errors
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    shot = np.asarray(Image.open(io.BytesIO(page.screenshot(clip=box))).convert("RGB")).astype(int)
    lit = shot.sum(axis=2) > 30
    assert lit.sum() > 5000
    # Mixed pixels: a cell where red and blue classes overlap is neither pure red nor pure blue.
    px = shot[lit]
    assert len({tuple(p) for p in px[:: max(1, len(px) // 2000)]}) > 50
    if comp.used_backend == "webgpu":
        before = page.evaluate("async () => await window.__ds.module.gpuStats()")
        n0 = rendered(page)
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        for _ in range(6):
            page.mouse.wheel(0, -120)
            page.wait_for_timeout(40)
        wait_for(page, lambda: rendered(page) > n0)
        page.wait_for_timeout(300)
        after = page.evaluate("async () => await window.__ds.module.gpuStats()")
        frames = rendered(page) - n0
        assert after["mapCalls"] - before["mapCalls"] <= frames, (frames, before, after)
        assert after["liveBuffers"] == before["liveBuffers"], (before, after)


def test_categorical_cpu_backend(served_cat):
    """The cpu backend shades the same categorical data through the 2d canvas."""
    comp, page = served_cat
    comp.backend = "cpu"
    wait_for(page, lambda: comp.used_backend == "cpu")
    wait_for(page, lambda: "count_cat" == page.evaluate("() => window.__dsLast.agg"))
    assert "error" not in comp.status, comp.status


def test_module_source_loads_built_bundle():
    """The component loads datashader-wasm.min.mjs through a blob-URL dynamic import."""
    assert _bundle_path().name == BUNDLE
    src = _module_source()
    header = src.splitlines()[0]
    assert "await import(URL.createObjectURL(new Blob(" in header
    for name in BUNDLE_IMPORTS:
        assert name in header


def test_spread_params_rerender_and_report_px(served):
    """Toggling spread and dynspread from Python re-renders; dynspread reports its px."""
    comp, page = served
    wait_for(page, lambda: comp.status != "")
    for update in (
        dict(spread="spread", spread_px=2),
        dict(spread="spread", spread_shape="square", spread_how="add"),
        dict(spread="dynspread", dynspread_threshold=0.9, dynspread_max_px=3),
        dict(spread="none"),
    ):
        n = rendered(page)
        comp.param.update(**update)
        wait_for(page, lambda n=n: rendered(page) > n)
        assert "error" not in comp.status, (update, comp.status)
        if update["spread"] == "dynspread":
            assert "spread px" in comp.status
            assert 0 <= comp.spread_px_used <= 3
    assert "spread px" not in comp.status


@pytest.mark.gpu
def test_dynspread_loop_maps_only_small_buffers(served):
    """dynspread frames map the timestamp buffer plus the 4-byte px choice, never the image."""
    comp, page = served
    wait_for(page, lambda: comp.used_backend != "")
    if comp.used_backend != "webgpu":
        pytest.skip("webgpu backend not active")
    comp.param.update(spread="dynspread", dynspread_max_px=3)
    wait_for(page, lambda: "spread px" in comp.status)
    page.wait_for_timeout(300)
    before = page.evaluate("async () => await window.__ds.module.gpuStats()")
    n0 = rendered(page)
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return [r.x + r.width / 2, r.y + r.height / 2]; }"
    )
    page.mouse.move(*box)
    for _ in range(6):
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(40)
    wait_for(page, lambda: rendered(page) > n0)
    page.wait_for_timeout(400)
    after = page.evaluate("async () => await window.__ds.module.gpuStats()")
    frames = rendered(page) - n0
    # Per frame: a 16-byte timestamp read and a 4-byte spread px read; an image readback
    # would add a third mapping.
    assert after["mapCalls"] - before["mapCalls"] <= 2 * frames, (frames, before, after)
    assert after["liveBuffers"] == before["liveBuffers"], (before, after)


def test_emptying_data_clears_canvas(served):
    """Emptying the data clears the displayed canvas on WebGPU as well as 2D backends."""
    comp, page = served
    wait_for(page, lambda: comp.used_backend != "")
    comp.set_data(np.array([]), np.array([]), home_x=(-4, 4), home_y=(-4, 4))
    wait_for(page, lambda: comp.status == "no data")
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, w: r.width, h: r.height}; }"
    )
    shot = np.asarray(
        Image.open(
            io.BytesIO(page.screenshot(clip={"x": box["x"], "y": box["y"], "width": box["w"], "height": box["h"]}))
        ).convert("RGB")
    )
    assert (shot < 250).sum() == 0, f"stale pixels remained ({comp.used_backend}): {(shot < 250).sum()}"
