"""Cycle the demo app's controls through the browser and assert nothing errors.

Regression for: spread controls crashing the live app, aggregation mean/sum/min/max failing
with 'needs values', and count_cat firing before its categories arrived.
"""

import hashlib
import os
import time

import pytest

from conftest import EXAMPLE, JS_PACKAGE, free_port, serve_dist

PORT = free_port()

SELECTS = [
    ("Aggregation", ["mean", "sum", "min", "max"]),
    ("Spread", ["spread", "dynspread", "none", "dynspread"]),
    ("Shape", ["square", "circle"]),
    ("Compositing", ["add", "saturate", "source", "over"]),
]


def rendered(page):
    return page.evaluate("() => Number(window.__ds?.canvas?.dataset.rendered || 0)")


def canvas_hash(page):
    box = page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )
    return hashlib.md5(page.screenshot(clip=box)).hexdigest()


def pick(page, label, option):
    page.get_by_label(label, exact=True).first.click()
    page.get_by_role("option", name=option, exact=True).click()


def wait_render(page, before, timeout=60_000):
    page.wait_for_function(f"() => Number(window.__ds?.canvas?.dataset.rendered || 0) > {before}", timeout=timeout)
    time.sleep(0.3)


def cycle(page, errors):
    """Drive every select and assert each change renders without errors; return steps done."""
    steps = 0
    changed = 0
    current = {"Aggregation": "count", "Spread": "none", "Shape": "circle", "Compositing": "over"}
    for label, options in SELECTS:
        for option in options:
            if current[label] == option:
                continue
            before, h0, n_err = rendered(page), canvas_hash(page), len(errors)
            pick(page, label, option)
            wait_render(page, before)
            current[label] = option
            assert errors[n_err:] == [], (label, option, errors[n_err:])
            steps += 1
            # Aggregations and enabling spread must change the picture; shape, compositing and
            # switching spread off or between modes that choose the same radius may not.
            if label == "Aggregation" or (label == "Spread" and option == "spread"):
                assert canvas_hash(page) != h0, (label, option, "canvas unchanged")
                changed += 1
    # Categorical data with spread, then back to blobs (agg must leave count_cat first).
    for label, option in [
        ("Data", "classes"),
        ("Spread", "spread"),
        ("Transfer function", "log"),
        ("Data", "blobs"),
        ("Backend", "cpu"),
        ("Spread", "dynspread"),
        ("Data", "classes"),
        # Value aggregations on the categorical demo data need its values array.
        ("Aggregation", "mean"),
        ("Aggregation", "max"),
        ("Data", "blobs"),
    ]:
        if current.get(label) == option:
            continue
        before, n_err = rendered(page), len(errors)
        pick(page, label, option)
        wait_render(page, before)
        current[label] = option
        assert errors[n_err:] == [], (label, option, errors[n_err:])
        steps += 1
    return steps, changed


@pytest.fixture
def app_page(browser_gpu):
    import panel as pn

    from app import Demo

    demo = Demo()
    server = pn.serve(demo, port=PORT, show=False, threaded=True)
    page = browser_gpu.new_page(viewport={"width": 1400, "height": 1100})
    errors = []
    page.on("console", lambda m: m.type == "error" and errors.append(m.text[:500]))
    page.on("pageerror", lambda e: errors.append(str(e)[-500:]))
    page.goto(f"http://localhost:{PORT}/")
    page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=60_000)
    time.sleep(1)
    try:
        yield demo, page, errors
    finally:
        page.close()
        server.stop()


def test_cycle_all_controls_without_errors(app_page):
    """Aggregations, spread modes, shape, compositing, categorical and backend all render clean."""
    demo, page, errors = app_page
    steps, changed = cycle(page, errors)
    assert steps >= 20
    assert changed >= 5
    assert errors == []


def test_spread_sliders_rerender(app_page):
    """Radius, threshold and max px sliders each trigger a render and no error."""
    demo, page, errors = app_page
    pick(page, "Spread", "spread")
    time.sleep(0.8)
    for name, keys in (("Radius (px)", ["ArrowRight", "ArrowRight"]),):
        page.get_by_role("slider", name=name).first.focus()
        for key in keys:
            before = rendered(page)
            page.keyboard.press(key)
            wait_render(page, before)
    pick(page, "Spread", "dynspread")
    time.sleep(0.8)
    for name in ("Threshold", "Max px"):
        page.get_by_role("slider", name=name).first.focus()
        before = rendered(page)
        page.keyboard.press("ArrowRight")
        wait_render(page, before)
    assert errors == []


def test_python_spread_mode_change_rerenders(app_page):
    """Changing the component's spread mode from Python re-renders without errors."""
    demo, page, errors = app_page
    for mode in ("spread", "dynspread", "none"):
        before = rendered(page)
        demo._plot.spread = mode
        wait_render(page, before)
    assert errors == []


def test_viridis_is_the_default_colormap():
    """The component and the app default to viridis; fire stays available."""
    from app import Demo
    from datashader_panel import DatashaderPoints

    assert DatashaderPoints.param.cmap.default == "viridis"
    assert "fire" in DatashaderPoints.param.cmap.objects
    assert Demo()._plot.cmap == "viridis"
    assert (JS_PACKAGE / "src" / "datashader.js").read_text().count("cmap = 'viridis'") >= 3


@pytest.mark.slow
def test_built_pyodide_app_cycles_controls(browser_gpu, tmp_path):
    """The built dist/ (needs `pixi run build-pyodide-panel`) cycles every control without errors."""
    dist = EXAMPLE / "dist"
    if not (dist / "app.html").exists():
        pytest.skip("dist/ not built")
    url, _, srv = serve_dist(dist, port=int(os.environ.get("DATASHADER_TEST_PORT", 0)))
    page = browser_gpu.new_page(viewport={"width": 1400, "height": 1100})
    errors = []
    page.on("console", lambda m: m.type == "error" and errors.append(m.text[:500]))
    page.on("pageerror", lambda e: errors.append(str(e)[-500:]))
    try:
        page.goto(f"{url}/app.html")
        page.wait_for_function("() => window.__ds?.canvas?.dataset.rendered", timeout=240_000)
        time.sleep(1.5)
        assert errors == [], errors
        steps, _ = cycle(page, errors)
        assert steps >= 20
        assert errors == []
    finally:
        page.close()
        srv.shutdown()
        srv.server_close()


def test_static_server_silences_request_logs(tmp_path, capsys):
    import ast
    import urllib.request

    (tmp_path / "a.txt").write_text("ok")
    url, reqs, srv = serve_dist(tmp_path)
    try:
        assert urllib.request.urlopen(f"{url}/a.txt").read() == b"ok"
    finally:
        srv.shutdown()
        srv.server_close()
    assert reqs == ["/a.txt"]
    assert capsys.readouterr().err == ""

    # Both built-dist tests must use the shared quiet serve_dist helper rather than
    # building their own SimpleHTTPRequestHandler partial.
    tests_dir = EXAMPLE / "tests"
    for filename, fn_name in (
        ("test_app_controls.py", "test_built_pyodide_app_cycles_controls"),
        ("test_device_loss.py", "test_built_pyodide_app_recovers_from_loss"),
    ):
        tree = ast.parse((tests_dir / filename).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        calls = {n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "serve_dist" in calls
        assert "SimpleHTTPRequestHandler" not in ast.unparse(fn)
