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

EXAMPLE = Path(__file__).resolve().parent.parent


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
