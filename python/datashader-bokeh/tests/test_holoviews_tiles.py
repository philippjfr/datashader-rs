"""hv.Tiles * hv.Points: the aggregate stays on top of map tiles that load after its first frame."""

import http.server
import io
import threading

import numpy as np
import pandas as pd
import pytest

hv = pytest.importorskip("holoviews")

from PIL import Image  # noqa: E402

from helpers import BACKENDS, grab_frame, open_page, render_holoviews_page  # noqa: E402

TILE_RGB = (40, 40, 160)
RADIUS = 1e6
N = 300_000


def tile_png():
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), TILE_RGB).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def tile_server(pages_dir):
    """Serves the test pages, and tiles only once `release` is set."""
    release = threading.Event()
    png = tile_png()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(pages_dir), **kwargs)

        def do_GET(self):
            if not self.path.startswith("/tiles/"):
                return super().do_GET()
            release.wait(30)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", release
    srv.shutdown()
    srv.server_close()


@pytest.fixture(params=BACKENDS)
def built(request, dsh, tile_server, pages_dir):
    url, release = tile_server
    release.clear()
    rng = np.random.default_rng(5)
    r, t = RADIUS * np.sqrt(rng.random(N)), rng.random(N) * 2 * np.pi
    df = pd.DataFrame({"x": r * np.cos(t), "y": r * np.sin(t)})
    lim = (-3 * RADIUS, 3 * RADIUS)
    el = (hv.Tiles(url + "/tiles/{Z}/{X}/{Y}.png") * hv.Points(df, ["x", "y"]).opts(cmap=["#ff0000", "#ff0000"])).opts(
        width=600, height=600, xlim=lim, ylim=lim, show_grid=False
    )
    name = f"holoviews_tiles_{request.param}.html"
    render_holoviews_page(dsh, el, request.param, name, pages_dir)
    return f"{url}/{name}", release


def regions(geo, shape):
    """Masks of the frame pixels well inside the disc of points and well outside it."""
    h, w = shape
    xs = np.linspace(*geo["xr"], w, endpoint=False) + (geo["xr"][1] - geo["xr"][0]) / (2 * w)
    ys = np.linspace(*geo["yr"], h, endpoint=False)[::-1] + (geo["yr"][1] - geo["yr"][0]) / (2 * h)
    d = np.hypot(*np.meshgrid(xs, ys))
    return d < 0.8 * RADIUS, d > 1.5 * RADIUS


def tile_coloured(arr):
    return np.abs(arr[..., :3].astype(int) - TILE_RGB).max(axis=-1) <= 3


def test_aggregate_draws_over_tiles_that_load_late(browser, built):
    url, release = built
    page = open_page(browser, url)
    try:
        arr, geo = grab_frame(page)
        inside, outside = regions(geo, arr.shape[:2])
        # The first frame is drawn before any tile has arrived.
        assert not tile_coloured(arr).any()
        release.set()
        page.wait_for_function(
            """(rgb) => {
              const {view} = window.__ds(), dpr = view.canvas_view.pixel_ratio, fb = view.frame.bbox
              const px = view.canvas_view.primary.ctx.getImageData(Math.round((fb.left + 4)*dpr), Math.round((fb.top + 4)*dpr), 1, 1).data
              return rgb.every((c, i) => Math.abs(px[i] - c) <= 3)
            }""",
            arg=list(TILE_RGB),
            timeout=30000,
        )
        arr, _ = grab_frame(page)
        tiled = tile_coloured(arr)
        # Tile seams show the background, so outside the points most but not all pixels are tile.
        assert tiled[outside].mean() > 0.9
        assert tiled[inside].mean() < 0.01
        # Red over the tile's blue, even at the lowest alpha.
        assert (arr[inside][:, 0] > TILE_RGB[0] + 20).mean() > 0.99
        errors = [e for e in page.errors if not e.startswith("Failed to load resource")]
        assert not errors, errors
    finally:
        release.set()
        page.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_tile_mode_over_hv_tiles(browser, dsh, tile_server, pages_dir, backend):
    """Points over hv.Tiles with tile_mode=True draw whole cached tiles, aligned with the map's."""
    url, release = tile_server
    release.set()
    rng = np.random.default_rng(5)
    r, t = RADIUS * np.sqrt(rng.random(N)), rng.random(N) * 2 * np.pi
    df = pd.DataFrame({"x": r * np.cos(t), "y": r * np.sin(t)})
    lim = (-3 * RADIUS, 3 * RADIUS)
    el = (
        hv.Tiles(url + "/tiles/{Z}/{X}/{Y}.png")
        * hv.Points(df, ["x", "y"]).opts(cmap=["#ff0000", "#ff0000"], tile_mode=True, tile_size=256)
    ).opts(width=600, height=600, xlim=lim, ylim=lim, show_grid=False)
    name = f"holoviews_tile_mode_{backend}.html"
    renderer = render_holoviews_page(dsh, el, backend, name, pages_dir)
    assert renderer.tile_mode and renderer.tile_size == 256 and renderer.align_to_map == "auto"
    page = open_page(browser, f"{url}/{name}", wait_frame=False)
    try:
        page.wait_for_function(
            """() => { const {r} = window.__ds(), l = r.tile_layer
              return l != null && l.list.length > 0 && l.complete && r.stats.tiles?.drawn == l.list.length }""",
            timeout=30000,
        )
        s = page.evaluate("() => window.__ds().r.stats.tiles")
        assert s["drawn"] == s["visible"] > 0 and s["errors"] == 0
        arr, geo = grab_frame(page)
        inside, _ = regions(geo, arr.shape[:2])
        assert (arr[inside][:, 0] > TILE_RGB[0] + 20).mean() > 0.99
        errors = [e for e in page.errors if not e.startswith("Failed to load resource")]
        assert not errors, errors
    finally:
        page.close()
