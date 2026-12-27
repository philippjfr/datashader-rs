"""Fixtures and shared helpers for the Panel example."""

from pathlib import Path

from browser_fixtures import (  # noqa: F401
    browser_gpu,
    ds_page,
    gpu_adapter,
    real_gpu,
    static_server,
    webgpu_available,
)

from browser_utils import static_server as _static_server

EXAMPLE = Path(__file__).resolve().parent.parent


def serve_dist(directory, port=0):
    """Serve a built Pyodide app directory without logging every HTTP request to stderr."""
    return _static_server(directory, port=port)


def rendered(page):
    return int(page.evaluate("() => Number(window.__ds?.canvas?.dataset.rendered || 0)"))


def canvas_box(page):
    return page.evaluate(
        "() => { const r = window.__ds.canvas.getBoundingClientRect();"
        " return {x: r.x, y: r.y, width: r.width, height: r.height}; }"
    )


def canvas_center(page):
    box = canvas_box(page)
    return [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]


def collect_errors(page, limit=500):
    errors = []
    page.on("console", lambda m: m.type == "error" and errors.append(m.text[:limit]))
    page.on("pageerror", lambda e: errors.append(str(e)[-limit:]))
    return errors
