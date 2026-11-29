"""Device-loss recovery: forced loss at several moments, retry limit, no unhandled errors.

A real loss (GPU reset, watchdog, driver crash) reports reason 'unknown'; the test hook
destroys the shared device ('destroyed'). Recovery treats both the same way.
"""

import hashlib
import io
import time

import numpy as np
import panel as pn
import pytest
from PIL import Image

from conftest import ROOT
from datashader_panel import DatashaderPoints

PORT = 5070

FORCE = "async () => await window.__ds.module.forceDeviceLoss()"


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas?.dataset.rendered || 0)")


def wait_for(fn, timeout=30.0, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return
        time.sleep(step)
    raise AssertionError("condition not met")


def canvas_pixels(page):
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    return np.asarray(Image.open(io.BytesIO(page.screenshot(clip=box))).convert("RGB")).astype(int)


def make_component(n=40_000, categorical=False, **kwargs):
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, n), rng.normal(0, 1, n)
    comp = DatashaderPoints(canvas_width=300, canvas_height=300, **kwargs)
    if categorical:
        codes = rng.integers(0, 4, n).astype(np.uint8)
        comp.color_key = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
        comp.set_data(
            x + codes * 0.7,
            y,
            np.sin(x) + y,
            categories=codes,
            category_names=list("abcd"),
            home_x=(-4, 5),
            home_y=(-4, 4),
        )
        comp.agg = "count_cat"
    else:
        comp.set_data(x, y, np.sin(x) + y, home_x=(-4, 4), home_y=(-4, 4))
    return comp


@pytest.fixture
def served(browser_gpu, webgpu_available):
    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    state = {}

    def start(comp):
        state["server"] = pn.serve(comp, port=PORT, show=False, threaded=True)
        page = browser_gpu.new_page(viewport={"width": 900, "height": 700})
        errors = []
        page.on("console", lambda m: m.type == "error" and errors.append(m.text[:400]))
        page.on("pageerror", lambda e: errors.append(str(e)[-400:]))
        page.goto(f"http://localhost:{PORT}/")
        page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=60_000)
        # Unhandled promise rejections are not console errors; record them too.
        page.evaluate(
            "() => { window.__unhandled = []; window.addEventListener('unhandledrejection',"
            " (e) => window.__unhandled.push(String(e.reason).slice(0, 300))); }"
        )
        time.sleep(1.0)
        state["page"] = page
        return page, errors

    yield start
    if "page" in state:
        state["page"].close()
    if "server" in state:
        state["server"].stop()


def force_loss(page):
    return page.evaluate(FORCE)


def assert_clean(page, errors):
    unhandled = page.evaluate("() => window.__unhandled")
    assert unhandled == [], unhandled
    assert errors == [], errors


def test_loss_while_idle_recovers_and_redraws(served):
    """An idle loss re-uploads the points, redraws an identical picture and notes the recovery."""
    comp = make_component()
    page, errors = served(comp)
    before = canvas_pixels(page)
    n0 = rendered(page)
    assert force_loss(page) is True
    wait_for(lambda: rendered(page) > n0)
    time.sleep(0.5)
    after = canvas_pixels(page)
    assert np.abs(before - after).max() <= 2
    assert "recovered" in comp.status and "WebGPU device lost" in comp.status
    stats = page.evaluate("async () => await window.__ds.module.gpuStats()")
    assert stats["generation"] >= 2
    # Resident points were re-created on the new device: x, y, values, categories buffers.
    assert 4 <= stats["liveBuffers"] <= 40, stats
    assert comp.used_backend == "webgpu"
    assert_clean(page, errors)


def test_loss_during_inflight_render(served):
    """A loss issued while frames are being rendered neither errors nor leaves a stale canvas."""
    comp = make_component()
    page, errors = served(comp)
    n0 = rendered(page)
    page.evaluate(
        """() => { window.__ds.draw(); window.__ds.draw();
          setTimeout(() => window.__ds.module.forceDeviceLoss(), 0); }"""
    )
    wait_for(lambda: rendered(page) > n0 and "recovered" in comp.status)
    time.sleep(0.5)
    assert comp.used_backend == "webgpu"
    assert_clean(page, errors)


def test_loss_during_pan_zoom_loop(served):
    """Wheel zooming continues across a loss; the final frame is drawn on the new device."""
    comp = make_component()
    page, errors = served(comp)
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return [r.x + r.width / 2, r.y + r.height / 2]; }"
    )
    page.mouse.move(*box)
    n0 = rendered(page)
    for i in range(10):
        page.mouse.wheel(0, -100)
        if i == 4:
            page.evaluate("() => { window.__ds.module.forceDeviceLoss(); }")
        page.wait_for_timeout(40)
    wait_for(lambda: rendered(page) > n0 + 2 and "recovered" in comp.status)
    time.sleep(0.6)
    assert canvas_pixels(page).sum() > 0
    assert_clean(page, errors)


def test_loss_during_spread_render(served):
    """A loss during banded dynspread work is recovered without leaking an error."""
    comp = make_component(spread="dynspread", dynspread_max_px=10)
    page, errors = served(comp)
    wait_for(lambda: "spread px" in comp.status)
    n0 = rendered(page)
    page.evaluate(
        "() => { window.__ds.draw(); setTimeout(() => window.__ds.module.forceDeviceLoss(), 1); }"
    )
    wait_for(lambda: rendered(page) > n0 and "recovered" in comp.status)
    time.sleep(0.5)
    assert "spread px" in comp.status
    assert_clean(page, errors)


def test_loss_with_count_cat_resident(served):
    """Categories are re-uploaded with the points: the categorical image comes back identical."""
    comp = make_component(categorical=True)
    page, errors = served(comp)
    before = canvas_pixels(page)
    n0 = rendered(page)
    assert force_loss(page) is True
    wait_for(lambda: rendered(page) > n0 and "recovered" in comp.status)
    time.sleep(0.5)
    assert np.abs(before - canvas_pixels(page)).max() <= 2
    assert comp.used_backend == "webgpu"
    assert_clean(page, errors)


def test_repeated_losses_fall_back_to_cpu(served):
    """More than three losses within ten seconds switch the component to the CPU backend."""
    comp = make_component()
    page, errors = served(comp)
    for _ in range(5):
        n0 = rendered(page)
        page.evaluate(FORCE)
        try:
            wait_for(lambda n0=n0: rendered(page) > n0, timeout=15)
        except AssertionError:
            break
        if comp.used_backend == "cpu":
            break
    wait_for(lambda: comp.used_backend == "cpu", timeout=30)
    wait_for(lambda: "switched to CPU" in comp.status)
    # Still interactive on the CPU backend.
    n0 = rendered(page)
    comp.agg = "mean"
    wait_for(lambda: rendered(page) > n0)
    assert "error" not in comp.status
    assert_clean(page, errors)


def test_mapasync_at_destroy_is_not_unhandled(browser_gpu, webgpu_available):
    """A readback issued as the device is destroyed raises DeviceLostError, never unhandled."""
    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    import http.server
    import threading

    from conftest import _Handler

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    page = browser_gpu.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[-300:]))
    try:
        page.goto(f"{base}/blank.html")
        page.evaluate(f"async () => {{ window.ds = await import('{base}/datashader.js'); }}")
        res = page.evaluate(
            """async () => {
              const unhandled = [];
              window.addEventListener('unhandledrejection', (e) => unhandled.push(String(e.reason)));
              const ctx = await ds.gpuContextForTests();
              const x = new Float32Array(2e5).map(() => Math.random());
              const pts = await ds.upload(x, x, null, {backend: 'webgpu'});
              const cv = new ds.Canvas({width: 64, height: 64, xRange: [0, 1], yRange: [0, 1], backend: 'webgpu'});
              const out = [];
              for (let k = 0; k < 5; k++) {
                const c = await ds.gpuContextForTests();
                const p = cv.points(pts, null, {agg: 'count'}).then(() => 'ok', (e) => e.name);
                if (k % 2) await new Promise((r) => setTimeout(r, k));
                c.device.destroy();
                out.push(await p);
                // a fresh upload on the new device for the next round
                Object.assign(pts, await ds.upload(x, x, null, {backend: 'webgpu'}));
              }
              await new Promise((r) => setTimeout(r, 300));
              return {out, unhandled};
            }"""
        )
        assert res["unhandled"] == [], res
        assert all(o in ("ok", "DeviceLostError") for o in res["out"]), res
        assert errors == []
    finally:
        page.close()
        srv.shutdown()
        srv.server_close()


@pytest.mark.slow
def test_built_pyodide_app_recovers_from_loss(browser_gpu, webgpu_available):
    """The built dist/ recovers from a forced loss and keeps responding to controls."""
    import functools
    import http.server
    import threading

    if not webgpu_available:
        pytest.skip("no WebGPU adapter")
    dist = ROOT / "dist"
    if not (dist / "app.html").exists():
        pytest.skip("dist/ not built")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(dist))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    page = browser_gpu.new_page(viewport={"width": 1400, "height": 1000})
    errors = []
    page.on("console", lambda m: m.type == "error" and errors.append(m.text[:400]))
    page.on("pageerror", lambda e: errors.append(str(e)[-400:]))
    try:
        page.goto(f"http://127.0.0.1:{srv.server_address[1]}/app.html")
        page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=240_000)
        page.evaluate(
            "() => { window.__unhandled = []; window.addEventListener('unhandledrejection',"
            " (e) => window.__unhandled.push(String(e.reason).slice(0, 300))); }"
        )
        time.sleep(1.5)
        before = hashlib.md5(canvas_pixels(page).tobytes()).hexdigest()
        n0 = rendered(page)
        assert force_loss(page) is True
        wait_for(lambda: rendered(page) > n0, timeout=60)
        time.sleep(0.8)
        assert hashlib.md5(canvas_pixels(page).tobytes()).hexdigest() == before
        assert page.get_by_text("recovered").count() >= 1
        # Controls still work after recovery.
        n1 = rendered(page)
        page.get_by_label("Aggregation", exact=True).first.click()
        page.get_by_role("option", name="mean", exact=True).click()
        wait_for(lambda: rendered(page) > n1, timeout=60)
        assert_clean(page, errors)
    finally:
        page.close()
        srv.shutdown()
        srv.server_close()
