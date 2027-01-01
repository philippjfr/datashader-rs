"""DatashaderLayer (@holoviz/datashader-js/deckgl) in a real deck.gl Deck in headless Chromium.

deck.gl comes from the npm devDependencies, bundled once per session into tests/.deck/ (one
module per package, shared chunks) and mapped with an import map, as a page would load it from
a CDN. Selections are checked against a numpy point-in-polygon reference, server mode against a
fake source in the page and, when datashader_rs is installed, against AggregationService in
this process.
"""

import base64
import importlib
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
from datashader.utils import lnglat_to_meters

from browser_utils import JS_ROOT, WASM_PKG

DECK_DIR = JS_ROOT / "tests" / ".deck"
W, H = 800, 600
VIEW = {"longitude": -73.95, "latitude": 40.72, "zoom": 10}

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@holoviz/datashader-wasm/inline": "/_wasm/datashader_wasm_inline.js",'
    b' "@deck.gl/core": "/tests/.deck/core.js", "@deck.gl/layers": "/tests/.deck/layers.js",'
    b' "@deck.gl/json": "/tests/.deck/json.js"}}'
    b"</script><style>body{margin:0} #map{position:absolute;left:0;top:0}</style>"
    b"</head><body><div id='map'></div></body></html>"
)


def inside(x, y, geometry):
    """Rows inside a box (edges included) or polygon, in float64, by datashader-core's rules:
    the even-odd rule with core's crossing test (upward edges, half-open in y, the side decided
    by the sign of one cross product)."""
    if geometry["type"] == "box":
        (a, b), (c, d) = geometry["x_range"], geometry["y_range"]
        return (x >= min(a, b)) & (x <= max(a, b)) & (y >= min(c, d)) & (y <= max(c, d))
    poly = np.asarray(geometry["polygon"], dtype=np.float64)
    out = np.zeros(len(x), dtype=bool)
    m = len(poly)
    for k in range(m):
        (ax, ay), (bx, by) = poly[m - 1 if k == 0 else k - 1], poly[k]
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        out ^= (ay <= y) & (y < by) & ((bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0)
    return out


def to_meters(geometry):
    if geometry["type"] == "box":
        x, y = lnglat_to_meters(geometry["x_range"], geometry["y_range"])
        return {"type": "box", "x_range": list(x), "y_range": list(y)}
    p = np.asarray(geometry["polygon"])
    x, y = lnglat_to_meters(p[:, 0], p[:, 1])
    return {"type": "polygon", "polygon": np.stack([x, y], 1).tolist()}


@pytest.fixture(scope="session")
def deck_bundle():
    if not (DECK_DIR / "core.js").exists():
        node = shutil.which("node")
        if node is None or not (JS_ROOT / "scripts" / "build-deck-test.mjs").exists():
            pytest.skip("node is needed to bundle deck.gl for the tests")
        res = subprocess.run([node, "scripts/build-deck-test.mjs"], cwd=JS_ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            pytest.skip(f"deck.gl is not installed (npm ci): {res.stderr[-500:]}")
    return DECK_DIR


@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(7)
    n = 200_000
    k = rng.integers(0, 3, n)
    centers = np.array([[-74.0, 40.70], [-73.9, 40.75], [-73.97, 40.78]])
    spread = np.array([[0.05, 0.04], [0.02, 0.02], [0.01, 0.03]])
    lng = centers[k, 0] + rng.normal(0, 1, n) * spread[k, 0]
    lat = centers[k, 1] + rng.normal(0, 1, n) * spread[k, 1]
    # Event times over 30 days in float milliseconds, as Bokeh and Date.getTime() give them.
    t = 1.7e12 + rng.random(n) * 30 * 86_400_000
    return {"lng": lng, "lat": lat, "v": rng.random(n), "cat": k.astype(np.uint8), "t": np.floor(t)}


def serve_bytes(body):
    return lambda route: route.fulfill(body=body)


def open_page(browser, base, points, query=""):
    page = browser.new_page(viewport={"width": 1000, "height": 800})
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.route(re.compile(r"/deck\.html(\?.*)?$"), lambda r: r.fulfill(body=PAGE, content_type="text/html"))
    for name, arr in points.items():
        page.route(f"**/_data/{name}.bin", serve_bytes(np.ascontiguousarray(arr).tobytes()))
    page.goto(f"{base}/deck.html{query}")
    page.evaluate("async () => { window.T = await import('/tests/deckgl_page.js'); window.ds = T.ds; }")
    page.evaluate(
        """async () => {
          window.D = {
            lng: await T.fetchArray('/_data/lng.bin'), lat: await T.fetchArray('/_data/lat.bin'),
            v: await T.fetchArray('/_data/v.bin'), cat: await T.fetchArray('/_data/cat.bin', Uint8Array),
          };
        }"""
    )
    return page


@pytest.fixture
def page(browser_gpu, static_server, deck_bundle, points):
    page = open_page(browser_gpu, static_server, points)
    yield page
    page.evaluate("() => window.dk?.finalize()")
    page.close()


def _import_datashader_rs(name="datashader_rs"):
    if os.environ.get("DATASHADER_RS_REQUIRED") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def load_wasm(page):
    if not (WASM_PKG / "datashader_wasm_bg.wasm").exists():
        if os.environ.get("DATASHADER_RS_REQUIRED") == "1":
            raise AssertionError("datashader-wasm is not built (npm run build)")
        pytest.skip("datashader-wasm is not built (npm run build)")
    page.evaluate("async () => { await import('/src/wasm.js'); }")


@pytest.fixture(params=["webgpu", "wasm", "cpu"])
def backend(request, page):
    if request.param == "wasm":
        load_wasm(page)
    if request.param == "webgpu":
        request.getfixturevalue("require_webgpu")
    return request.param


def make_deck(page, layer="{}", view=VIEW):
    """A Deck with one DatashaderLayer 'ds' over the test points; `layer` is a JS object literal.

    The frame covers exactly the view (alignToMap off) unless `layer` turns alignment on, as
    test_deckgl_tiles.py does."""
    page.evaluate(
        f"""async () => {{
          window.hovered = [];
          window.selected = [];
          window.layerProps = {{
            id: 'ds', data: {{lng: D.lng, lat: D.lat, v: D.v, cat: D.cat}}, x: 'lng', y: 'lat',
            alignToMap: false, onSelect: (s) => selected.push(s), ...{layer}
          }};
          await T.createDeck({{viewState: {json.dumps(view)}, layers: [new T.DatashaderLayer(layerProps)],
            getTooltip: (info) => {{ if (info.object) hovered.push(info.object); return null; }}}});
          await T.settle(dk);
        }}"""
    )


def fake_source(page, opts=""):
    extra = f", {opts}" if opts else ""
    page.evaluate(
        f"""async () => {{
          const {{x, y}} = T.layerModule.projectLngLat(D.lng, D.lat);
          window.src = T.fakeSource({{x, y{extra}}});
        }}"""
    )


def assert_view_ranges(page, x_range, y_range):
    bounds = page.evaluate("() => dk.getViewports()[0].getBounds()")
    x, y = lnglat_to_meters([bounds[0], bounds[2]], [bounds[1], bounds[3]])
    np.testing.assert_allclose(x_range, x, rtol=1e-12)
    np.testing.assert_allclose(y_range, y, rtol=1e-12)


def hover_cell(page, lng=-73.9, lat=40.75):
    sx, sy = page.evaluate(f"() => dk.getViewports()[0].project([{lng}, {lat}]).map(Math.round)")
    page.mouse.move(sx + 0.5, sy + 0.5)
    page.wait_for_function("() => hovered.length > 0", timeout=10000)
    return sx, sy, page.evaluate("() => hovered.at(-1)")


def set_layer(page, props="{}"):
    page.evaluate(
        f"""async () => {{
          layerProps = {{...layerProps, ...{props}}};
          dk.setProps({{layers: [new T.DatashaderLayer(layerProps)]}});
          await T.settle(dk);
        }}"""
    )


def set_view(page, view):
    page.evaluate(f"async () => {{ dk.setProps({{initialViewState: {json.dumps(view)}}}); await T.settle(dk); }}")


def stats(page):
    return page.evaluate("() => T.layerOf(dk).getStats()")


def direct_image(page, backend, info, opts, agg="count"):
    """Shades the frame's view with datashader-js directly: the reference for the layer's image."""
    return page.evaluate(
        """async ([backend, info, opts, agg]) => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          const pts = await ds.upload(x, y, D.v, {backend, categories: D.cat, ncat: 3, coordinates: 'mercator'});
          const cvs = new ds.Canvas({width: info.width, height: info.height, xRange: info.xRange, yRange: info.yRange, backend});
          const gpu = pts.backend === 'webgpu';
          const a = await cvs.points(pts, null, {agg, keepOnGpu: gpu, colorKey: opts.colorKey});
          const img = gpu ? await ds.shadeGpuToImageData(a, opts) : ds.shade(a, opts);
          a.destroy(); pts.destroy();
          return Array.from(img.data);
        }""",
        [backend, info, opts, agg],
    )


def premultiplied(rgba):
    a = np.asarray(rgba, dtype=np.float64).reshape(-1, 4)
    return np.concatenate([a[:, :3] * a[:, 3:] / 255, a[:, 3:]], axis=1)


def assert_close(got, want, tol=1):
    """Within the shading tolerances of test_gpu_shade: p99.9 at most `tol` levels, max tol + 2.

    Compared premultiplied: an image that went through a premultiplied WebGPU canvas loses
    colour precision in nearly transparent pixels that no compositing can show.
    """
    err = np.abs(premultiplied(got) - premultiplied(want))
    assert np.percentile(err, 99.9) <= tol, np.percentile(err, 99.9)
    assert err.max() <= tol + 2, err.max()


# ------------------------------------------------------------------------------- frames


@pytest.mark.parametrize("agg", ["count", "mean"])
def test_frame_matches_datashader_js(page, backend, agg):
    """The layer aggregates the visible Web Mercator view at the canvas's device-pixel size and
    its image equals datashader-js shading that view."""
    make_deck(page, f"{{backend: '{backend}', agg: '{agg}', values: 'v', cmap: 'fire', how: 'log'}}")
    info = page.evaluate("() => T.frameInfo(dk)")
    assert [info["width"], info["height"]] == [W, H]
    assert_view_ranges(page, info["xRange"], info["yRange"])
    got = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    opts = {
        "cmap": "fire",
        "how": "log",
        "spread": {"mode": "dynspread", "threshold": 0.5, "maxPx": 3, "shape": "circle"},
    }
    want = direct_image(page, backend, info, opts, agg)
    assert_close(got, want)
    assert page.errors == []


def test_canvas_shows_frame_at_its_bounds(page, backend):
    """With an opaque background the deck canvas shows the frame pixel for pixel at pitch 0."""
    make_deck(page, f"{{backend: '{backend}', background: 'black', dynspread: false}}")
    info = page.evaluate("() => T.frameInfo(dk)")
    canvas = np.asarray(page.evaluate("() => Array.from(T.readCanvas(dk).data)"), dtype=np.uint8)
    frame = np.asarray(page.evaluate("() => Array.from(T.readFrameImage(dk).data)"), dtype=np.uint8)
    assert canvas.size == frame.size == info["width"] * info["height"] * 4
    diff = np.abs(canvas.astype(int) - frame.astype(int)).reshape(-1, 4).max(axis=1)
    assert (diff > 2).mean() < 0.001


def test_categorical_matches_datashader_js(page, backend):
    make_deck(
        page,
        f"{{backend: '{backend}', agg: 'count_cat', category: 'cat', color_key: ['#ff0000', 'lime', [0, 0, 255]]}}",
    )
    info = page.evaluate("() => T.frameInfo(dk)")
    got = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    opts = {
        "colorKey": ["#ff0000", "#00ff00", "#0000ff"],
        "spread": {"mode": "dynspread", "threshold": 0.5, "maxPx": 3, "shape": "circle"},
    }
    want = direct_image(page, backend, info, opts, "count_cat")
    assert_close(got, want, tol=2)


def test_pan_and_zoom_reaggregate(page, backend):
    make_deck(page, f"{{backend: '{backend}'}}")
    before = stats(page)
    set_view(page, {**VIEW, "longitude": -73.9})
    pan = page.evaluate("() => T.frameInfo(dk)")
    set_view(page, {**VIEW, "zoom": 12})
    zoom = page.evaluate("() => T.frameInfo(dk)")
    after = stats(page)
    assert after["aggregations"] >= before["aggregations"] + 2
    assert after["uploads"] == before["uploads"] == 1
    x, _ = lnglat_to_meters([-73.9], [0])
    assert abs(sum(pan["xRange"]) / 2 - x[0]) < 1
    assert (zoom["xRange"][1] - zoom["xRange"][0]) < (pan["xRange"][1] - pan["xRange"][0]) / 3.9
    assert [zoom["width"], zoom["height"]] == [W, H]


def test_style_change_reshades_without_aggregating(page):
    make_deck(page, "{backend: 'cpu'}")
    before = stats(page)
    set_layer(page, "{cmap: 'fire', how: 'linear'}")
    after = stats(page)
    assert after["aggregations"] == before["aggregations"]
    assert after["frames"] == before["frames"] + 1


def test_pitch_keeps_image_on_ground(page, backend):
    """A pitched, rotated view aggregates the ground it shows, and the image lies on the ground:
    a dense cluster is drawn where deck.gl projects its centre."""
    view = {"longitude": -73.95, "latitude": 40.74, "zoom": 11, "pitch": 50, "bearing": 30}
    make_deck(page, f"{{backend: '{backend}', background: null, cmap: ['#ffffff', '#ff0000']}}", view=view)
    info = page.evaluate("() => T.frameInfo(dk)")
    assert_view_ranges(page, info["xRange"], info["yRange"])
    assert info["width"] * info["height"] <= 4 * W * H
    # The densest cluster (lng -73.9, lat 40.75) is where the viewport projects it.
    sx, sy = page.evaluate("() => dk.getViewports()[0].project([-73.9, 40.75])")
    img = np.asarray(page.evaluate("() => Array.from(T.readCanvas(dk).data)"), dtype=np.uint8).reshape(H, W, 4)
    red = (img[..., 3] > 0) & (img[..., 0] > 200) & (img[..., 1] < 120)
    ys, xs = np.nonzero(red)
    near = (np.abs(xs - sx) < 40) & (np.abs(ys - sy) < 40)
    assert near.sum() > 200
    assert abs(np.median(xs[near]) - sx) < 6 and abs(np.median(ys[near]) - sy) < 6


def test_orthographic_view(page):
    """'cartesian' coordinates under an OrthographicView aggregate the view in data units."""
    page.evaluate(
        """async () => {
          window.layerProps = {id: 'ds', data: {x: D.lng, y: D.lat}, coordinates: 'cartesian', backend: 'cpu'};
          await T.createDeck({ortho: true, viewState: {target: [-73.95, 40.73, 0], zoom: 11},
                              layers: [new T.DatashaderLayer(layerProps)]});
          await T.settle(dk);
        }"""
    )
    info = page.evaluate("() => T.frameInfo(dk)")
    bounds = page.evaluate("() => dk.getViewports()[0].getBounds()")
    np.testing.assert_allclose(info["xRange"], [bounds[0], bounds[2]])
    np.testing.assert_allclose(info["yRange"], [bounds[1], bounds[3]])
    assert [info["width"], info["height"]] == [W, H]


def test_keeps_previous_frame_until_next(page):
    """While a frame is in flight the last one stays drawn (no blank frame), at its own bounds."""
    make_deck(page, "{backend: 'cpu'}")
    drawn = page.evaluate(
        """async () => {
          const seen = [];
          for (let i = 0; i < 20; i++) {
            dk.setProps({initialViewState: {longitude: -73.95 + i * 0.002, latitude: 40.72, zoom: 10}});
            await new Promise((r) => requestAnimationFrame(r));
            const l = T.layerOf(dk);
            seen.push(l.state.frame != null && l.getSubLayers().some((s) => s.id.includes('image')));
          }
          await T.settle(dk);
          return seen;
        }"""
    )
    assert all(drawn)


def test_null_data_takes_image_down(page):
    """data: null leaves nothing drawn and frees the frame's textures."""
    make_deck(page, "{backend: 'cpu'}")
    painted = "() => { const c = T.readCanvas(dk).data; let k = 0; for (let i = 3; i < c.length; i += 4) k += c[i] > 0; return k; }"
    assert page.evaluate(painted) > 10000
    page.evaluate(
        """async () => {
          dk.setProps({layers: [new T.DatashaderLayer({...layerProps, data: null})]});
          for (let i = 0; i < 5; i++) await new Promise((r) => requestAnimationFrame(r));
        }"""
    )
    assert page.evaluate("() => T.layerOf(dk).state.frame") is None
    assert page.evaluate(painted) == 0
    assert page.evaluate("() => T.layerOf(dk).getStats().textures") == 0
    # Data again draws again.
    set_layer(page, "{data: {lng: D.lng, lat: D.lat}}")
    assert page.evaluate(painted) > 10000


def test_factory_builds_on_host_deck(page):
    """A host with its own deck.gl, such as a panel-deckgl layer module, builds the layer with
    createDatashaderLayer from the deck.gl classes it passes in; @holoviz/datashader-js/deckgl-layer
    imports no deck.gl."""
    src = (JS_ROOT / "src" / "deckgl_layer.js").read_text()
    code = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", src, flags=re.S))
    assert "@deck.gl" not in code and "@luma.gl" not in code
    out = page.evaluate(
        """async () => {
          const core = await import('@deck.gl/core'), layers = await import('@deck.gl/layers');
          const {JSONConverter} = await import('@deck.gl/json');
          const {createDatashaderLayer} = await import('/src/deckgl_layer.js');
          // panel-deckgl's layer module contract: a function of the pane's deck.gl modules.
          const layerModule = (imports) => ({classes: {DatashaderLayer: createDatashaderLayer({
            ...imports['@deck.gl/core'], ...imports['@deck.gl/layers']})}});
          const config = layerModule({'@deck.gl/core': core, '@deck.gl/layers': layers});
          const conv = new JSONConverter({configuration: config});
          const props = conv.convert({layers: [{'@@type': 'DatashaderLayer', id: 'ds', backend: 'cpu', x: 'lng', y: 'lat'}]});
          props.layers = props.layers.map((l) => l.clone({data: {lng: D.lng, lat: D.lat}}));
          await T.createDeck({viewState: {longitude: -73.95, latitude: 40.72, zoom: 10}, layers: props.layers});
          await T.settle(dk);
          let missing = null;
          try { createDatashaderLayer({CompositeLayer: core.CompositeLayer}); } catch (e) { missing = e.message; }
          return {
            same: config.classes.DatashaderLayer === T.DatashaderLayer,
            composite: T.layerOf(dk) instanceof core.CompositeLayer,
            frames: T.layerOf(dk).getStats().frames,
            missing,
          };
        }"""
    )
    assert out["same"] and out["composite"] and out["frames"] >= 1
    assert "BitmapLayer is missing" in out["missing"]


def test_json_converter(page):
    """Hosts such as panel-deckgl build the layer through deck.gl's JSON converter."""
    page.evaluate(
        """async () => {
          const {JSONConverter} = await import('@deck.gl/json');
          const conv = new JSONConverter({configuration: {classes: {DatashaderLayer: T.DatashaderLayer}}});
          const props = conv.convert({layers: [{
            '@@type': 'DatashaderLayer', id: 'ds', x: 'lng', y: 'lat', cmap: ['#000000', [255, 0, 0]],
            how: 'linear', backend: 'cpu', data: {length: 3, attributes: {lng: {value: [-73.95, -73.95, -73.9]}, lat: {value: [40.72, 40.72, 40.7]}}},
          }]});
          await T.createDeck({viewState: {longitude: -73.95, latitude: 40.72, zoom: 10}, layers: props.layers});
          await T.settle(dk);
        }"""
    )
    s = stats(page)
    assert s["frames"] >= 1 and s["uploads"] == 1
    img = np.asarray(page.evaluate("() => Array.from(T.readFrameImage(dk).data)")).reshape(-1, 4)
    assert (img[:, 3] > 0).sum() >= 2


def test_binary_attributes_and_positions(page):
    """deck.gl's binary form, with an interleaved getPosition attribute, as panel-deckgl sends it."""
    page.evaluate(
        """async () => {
          const n = D.lng.length, pos = new Float64Array(2 * n);
          for (let i = 0; i < n; i++) { pos[2 * i] = D.lng[i]; pos[2 * i + 1] = D.lat[i]; }
          window.layerProps = {id: 'ds', backend: 'cpu', data: {length: n, attributes: {getPosition: {value: pos, size: 2}}}};
          await T.createDeck({viewState: {longitude: -73.95, latitude: 40.72, zoom: 10}, layers: [new T.DatashaderLayer(layerProps)]});
          await T.settle(dk);
        }"""
    )
    info = page.evaluate("() => T.frameInfo(dk)")
    want = direct_image(page, "cpu", info, {"spread": {"mode": "dynspread", "threshold": 0.5, "maxPx": 3}})
    got = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    assert_close(got, want)


def test_same_columns_do_not_upload_again(page):
    """A new data object with the same column arrays (what a host's JSON conversion produces on
    every update) keeps the resident points."""
    make_deck(page, "{backend: 'cpu'}")
    set_layer(page, "{data: {lng: D.lng, lat: D.lat}, cmap: 'fire'}")
    assert stats(page)["uploads"] == 1
    set_layer(page, "{data: {lng: D.lng.slice(), lat: D.lat}}")
    assert stats(page)["uploads"] == 2


# ------------------------------------------------------------------------------- hover


@pytest.mark.parametrize("agg", ["count", "count_cat"])
def test_hover_reports_cell(page, backend, agg):
    """pickable and getTooltip get the hovered pixel's count, and per-category counts for
    count_cat, read back one cell at a time on the GPU."""
    make_deck(
        page, f"{{backend: '{backend}', agg: '{agg}', category: 'cat', categories: ['a', 'b', 'c'], pickable: true}}"
    )
    sx, sy, cell = hover_cell(page)
    assert abs(cell["col"] - sx) <= 1 and abs(cell["row"] - (H - 1 - sy)) <= 1
    info = page.evaluate("() => T.frameInfo(dk)")
    want = page.evaluate(
        """async ([backend, info, cell]) => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          const cvs = new ds.Canvas({width: info.width, height: info.height, xRange: info.xRange, yRange: info.yRange, backend});
          const a = await cvs.points(x, y, {agg: 'count_cat', categories: D.cat, ncat: 3});
          const i = (cell.row * info.width + cell.col) * 3;
          return Array.from(a.data.subarray(i, i + 3));
        }""",
        ["cpu", info, cell],
    )
    assert cell["count"] == sum(want) > 0
    if agg == "count_cat":
        assert cell["counts"] == want
        assert cell["categories"] == {"a": want[0], "b": want[1], "c": want[2]}
    # Reads are coalesced and cached: hovering the same pixel again reads nothing back.
    reads = stats(page)["cell_reads"]
    page.mouse.move(sx + 0.7, sy + 0.7)
    page.wait_for_timeout(200)
    assert stats(page)["cell_reads"] == reads


def test_hover_empty_pixel_has_no_object(page):
    make_deck(page, "{backend: 'cpu', pickable: true}")
    page.mouse.move(5, 5)
    page.wait_for_timeout(300)
    assert page.evaluate("() => hovered.length") == 0


# ------------------------------------------------------------------------------- server mode


def test_server_source_draws_frames(page):
    """With aggregateSource the layer asks for each view in Web Mercator metres, decodes the
    aggregate wire format and draws it like a client frame."""
    fake_source(page)
    make_deck(page, "{aggregateSource: src, data: null, backend: 'cpu', cmap: 'fire'}")
    reqs = page.evaluate("() => src.log.requests")
    assert len(reqs) == 1
    req = reqs[0]
    assert_view_ranges(page, req["x_range"], req["y_range"])
    assert (req["width"], req["height"], req["agg"], req["codecs"]) == (W, H, "count", ["deflate"])
    info = page.evaluate("() => T.frameInfo(dk)")
    assert info["backend"] == "server"
    got = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    want = direct_image(
        page, "cpu", info, {"cmap": "fire", "spread": {"mode": "dynspread", "threshold": 0.5, "maxPx": 3}}
    )
    assert_close(got, want)
    s = stats(page)
    assert s["uploads"] == 0 and s["requests"] == s["responses"] == 1


def test_switch_between_server_and_client(page):
    """Dropping aggregateSource draws the layer's own data again, including data that changed
    meanwhile; a selection does not survive the switch."""
    fake_source(page)
    make_deck(page, "{aggregateSource: src, backend: 'cpu'}")
    assert stats(page)["uploads"] == 0
    page.evaluate(
        "async () => { await T.layerOf(dk).select({type: 'box', x_range: [-74, -73.9], y_range: [40.7, 40.8]}); }"
    )
    assert last_selection(page)["source"] == "server"
    half = page.evaluate("() => D.lng.length") // 2
    set_layer(
        page, f"{{aggregateSource: null, data: {{lng: D.lng.subarray(0, {half}), lat: D.lat.subarray(0, {half})}}}}"
    )
    s = stats(page)
    assert s["uploads"] == 1 and s["frames"] >= 1
    assert page.evaluate("() => selected.at(-1)") is None
    assert page.evaluate("() => T.layerOf(dk).getSelection()") is None
    info = page.evaluate("() => T.frameInfo(dk)")
    assert info["backend"] == "cpu" and len(info["layers"]) == 1


def test_server_requests_are_debounced_and_stale_answers_dropped(page):
    page.evaluate(
        """async () => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          // The first answer is slow, so the second overtakes it.
          let k = 0;
          window.src = T.fakeSource({x, y, delay: () => (k++ === 1 ? 400 : 0)});
        }"""
    )
    make_deck(page, "{aggregateSource: src, data: null, backend: 'cpu'}")
    out = page.evaluate(
        """async () => {
          // A burst of view changes inside the debounce makes one request.
          for (let i = 1; i <= 5; i++) {
            dk.setProps({initialViewState: {longitude: -73.95 + i * 0.01, latitude: 40.72, zoom: 10}});
            await new Promise((r) => setTimeout(r, 5));
          }
          await new Promise((r) => setTimeout(r, 120));
          dk.setProps({initialViewState: {longitude: -73.8, latitude: 40.72, zoom: 10}});
          await new Promise((r) => setTimeout(r, 700));
          await T.settle(dk);
          return {n: src.log.requests.length, last: src.log.requests.at(-1).x_range, frame: T.frameInfo(dk).xRange};
        }"""
    )
    assert out["n"] == 3
    assert out["frame"] == out["last"]
    s = stats(page)
    assert s["stale"] == 1 and s["responses"] == 2


def test_server_hover_counts(page):
    fake_source(page, "categories: D.cat, ncat: 3")
    make_deck(
        page,
        "{aggregateSource: src, data: null, agg: 'count_cat', category: 'cat', categories: ['a', 'b', 'c'], pickable: true, backend: 'cpu'}",
    )
    # pickable asks for the full counts, not a summary, so hover can show them.
    assert "summary" not in page.evaluate("() => src.log.requests[0]")
    _, _, cell = hover_cell(page)
    assert cell["count"] == sum(cell["counts"]) > 0 and set(cell["categories"]) == {"a", "b", "c"}


# ------------------------------------------------------------------------------- selections


def drag(page, points, modifiers=()):
    for key in modifiers:
        page.keyboard.down(key)
    page.mouse.move(*points[0])
    page.mouse.down()
    for p in points[1:]:
        page.mouse.move(*p, steps=4)
    page.mouse.up()
    for key in modifiers:
        page.keyboard.up(key)


def last_selection(page):
    page.wait_for_function("() => selected.length > 0")
    return page.evaluate(
        """async () => { await T.settle(dk); const s = selected.at(-1);
          return s && {count: s.count, geometry: s.geometry, mode: s.mode, source: s.source,
                       indices: s.selection ? Array.from(s.indices()) : null}; }"""
    )


def reference(points, geometry, coordinates="lnglat"):
    x, y = lnglat_to_meters(points["lng"], points["lat"])
    geom = to_meters(geometry) if coordinates == "lnglat" else geometry
    return inside(x, y, geom)


LASSO = [(300, 200), (520, 180), (600, 330), (480, 470), (330, 420), (260, 300)]


@pytest.mark.parametrize("tool", ["box", "lasso"])
def test_client_selection_gestures(page, backend, points, tool):
    make_deck(page, f"{{backend: '{backend}', selectionTool: '{tool}'}}")
    view_before = page.evaluate("() => dk.viewManager.getViewState('map')")
    drag(page, [(250, 150), (550, 450)] if tool == "box" else LASSO)
    sel = last_selection(page)
    want = np.flatnonzero(reference(points, sel["geometry"]))
    assert sel["geometry"]["type"] == ("box" if tool == "box" else "polygon")
    assert sel["count"] == len(want) > 1000
    np.testing.assert_array_equal(sel["indices"], want)
    # The drag selected; it did not pan the map.
    assert page.evaluate("() => dk.viewManager.getViewState('map')") == view_before
    # Selected rows drawn over the rest at nonselection_alpha (the CPU backend cannot mask).
    info = page.evaluate("() => T.frameInfo(dk)")
    if backend != "cpu":
        assert [layer.get("alpha") for layer in info["layers"]] == [0.2, 1]


@pytest.mark.parametrize(("tool", "jitter"), [("box", 0), ("lasso", 1)])
def test_select_tool_preserves_click_and_picking(page, tool, jitter):
    """Plain clicks reach deck.gl and basemaps (updating mousedown position so MapLibre's 3 px
    click tolerance accepts clicks after an earlier click elsewhere), slow drags do not pan before
    taking over, and shift+drag suppresses compat mousedown so basemaps do not arm box zoom."""
    make_deck(page, "{backend: 'cpu'}")
    page.evaluate(
        """async () => {
          const {ScatterplotLayer} = await import('@deck.gl/layers');
          window.clicks = [];
          window.mapMousedowns = 0;
          window.mapClicks = 0;
          window.lastMousedownPos = null;
          window.maplibreClickOk = null;
          const el = document.querySelector('#map');
          el.addEventListener('mousedown', e => {
            window.mapMousedowns++;
            window.lastMousedownPos = [e.clientX, e.clientY];
          }, true);
          el.addEventListener('click', e => {
            window.mapClicks++;
            const p = window.lastMousedownPos;
            window.maplibreClickOk = p != null && Math.hypot(e.clientX - p[0], e.clientY - p[1]) < 3;
          });
          window.marker = new ScatterplotLayer({id: 'marker', pickable: true, radiusUnits: 'pixels',
            data: [{position: [-73.95, 40.72]}], getRadius: 20});
          dk.setProps({layers: [new T.DatashaderLayer(layerProps), window.marker],
                       onClick: info => clicks.push(info.layer?.id)});
          await T.settle(dk);
        }"""
    )
    # Click elsewhere with the tool off first so lastMousedownPos is far from the marker.
    page.mouse.click(200, 200)
    assert page.evaluate("mapMousedowns") == 1
    assert page.evaluate("lastMousedownPos") == [200, 200]
    page.evaluate(
        f"""async () => {{
          Object.assign(layerProps, {{selectionTool: '{tool}'}});
          dk.setProps({{layers: [new T.DatashaderLayer(layerProps), window.marker]}});
          await T.settle(dk);
        }}"""
    )
    view_before = page.evaluate("() => dk.viewManager.getViewState('map')")
    mousedowns_before_shift = page.evaluate("mapMousedowns")
    # A slow 1px diagonal buildup before dragging (with Shift held) must not pan or fire mousedown.
    drag(page, [(300, 200), (301, 201), (302, 202), *LASSO[1:]], modifiers=["Shift"])
    last_selection(page)
    assert page.evaluate("() => dk.viewManager.getViewState('map')") == view_before
    assert page.evaluate("mapMousedowns") == mousedowns_before_shift
    map_clicks_before = page.evaluate("mapClicks")
    map_mousedowns_before = page.evaluate("mapMousedowns")
    page.evaluate("() => { window.clicks = []; window.maplibreClickOk = null; }")
    page.mouse.move(400, 300)
    page.mouse.down()
    if jitter:
        page.mouse.move(400 + jitter, 300)
    page.mouse.up()
    page.wait_for_function("() => clicks.length > 0", timeout=3000)
    assert page.evaluate("clicks") == ["marker"]
    assert page.evaluate("mapClicks") == map_clicks_before + 1
    assert page.evaluate("mapMousedowns") == map_mousedowns_before + 1
    assert page.evaluate("maplibreClickOk") is True
    assert page.evaluate("selected.length") == 1
    assert page.errors == []


def test_escape_is_scoped_to_deck(page):
    """Escape outside the deck or in an input leaves the selection alone; dragging focuses the map
    so Escape clears immediately; Escape during a held drag cancels without panning."""
    make_deck(page, "{backend: 'cpu', selectionTool: 'box'}")
    page.evaluate(
        """() => {
          document.body.appendChild(document.createElement('button'));
          document.querySelector('#map').appendChild(document.createElement('input'));
        }"""
    )
    # Focus an external control first, then shift-drag: focus moves to the canvas despite preventDefault.
    page.locator("button").focus()
    drag(page, [(250, 150), (550, 450)], modifiers=["Shift"])
    last_selection(page)
    for target in ["button", "#map input"]:
        page.locator(target).press("Escape")
        assert page.evaluate("selected.length") == 1
    # Dragging again from focused button restores canvas focus so bare Escape clears.
    page.locator("button").focus()
    drag(page, [(260, 160), (540, 440)], modifiers=["Shift"])
    page.wait_for_function("() => selected.length === 2")
    page.keyboard.press("Escape")
    page.wait_for_function("() => selected.at(-1) === null")
    # Escape while the button is held, before or after the drag threshold, must not turn the rest
    # of the press into a pan: neither deck.gl nor a basemap listening on the container (as
    # MapLibre does, with buttons-held mousemoves) may see the remaining moves.
    page.evaluate(
        """() => {
          window.heldMoves = 0;
          document.querySelector('#map').addEventListener('mousemove', (e) => {
            if (e.buttons & 1) window.heldMoves += 1;
          });
        }"""
    )
    view_before = page.evaluate("() => dk.viewManager.getViewState('map')")
    for pre in [[], [(340, 330)]]:
        page.mouse.move(300, 300)
        page.mouse.down()
        for x, y in pre:
            page.mouse.move(x, y, steps=4)
        page.evaluate("() => { window.heldMoves = 0; }")
        page.keyboard.press("Escape")
        page.mouse.move(450, 350, steps=4)
        page.mouse.up()
        page.wait_for_timeout(150)
        assert page.evaluate("heldMoves") == 0
        assert page.evaluate("() => dk.viewManager.getViewState('map')") == view_before
        assert page.evaluate("selected.at(-1)") is None
    # The hold ends with the press: the next plain drag selects again.
    drag(page, [(250, 150), (550, 450)])
    page.wait_for_function("() => selected.at(-1) !== null")


def test_select_tool_recovers_from_lost_pointerup(page):
    """A lost pointerup (button-less pointermove or a new primary pointer) drops a stale gesture."""
    make_deck(page, "{backend: 'cpu', selectionTool: 'box'}")
    page.evaluate(
        """() => {
          const canvas = document.querySelector('#map canvas');
          canvas.dispatchEvent(new PointerEvent('pointerdown', {
            bubbles: true, cancelable: true, pointerId: 1, button: 0, buttons: 1,
            isPrimary: true, clientX: 300, clientY: 300,
          }));
          canvas.dispatchEvent(new PointerEvent('pointermove', {
            bubbles: true, cancelable: true, pointerId: 1, buttons: 0,
            isPrimary: true, clientX: 400, clientY: 400,
          }));
        }"""
    )
    assert page.evaluate("selected.length") == 0
    drag(page, [(250, 150), (550, 450)])
    assert last_selection(page)["count"] > 0
    # A lost touch pointerup leaves a stale gesture with a different pointerId and no hover moves;
    # the next primary press cancels it instead of staying blocked.
    page.evaluate(
        """() => {
          const canvas = document.querySelector('#map canvas');
          canvas.dispatchEvent(new PointerEvent('pointerdown', {
            bubbles: true, cancelable: true, pointerId: 99, button: 0, buttons: 1,
            isPrimary: true, pointerType: 'touch', clientX: 300, clientY: 300,
          }));
        }"""
    )
    drag(page, [(260, 160), (540, 440)])
    page.wait_for_function("() => selected.length === 2")
    assert last_selection(page)["count"] > 0
    # Escape during a touch press whose pointerup is then lost: the next primary press ends the
    # hold, so moves reach the container again.
    page.evaluate(
        """() => {
          const canvas = document.querySelector('#map canvas');
          canvas.dispatchEvent(new PointerEvent('pointerdown', {
            bubbles: true, cancelable: true, pointerId: 98, button: 0, buttons: 1,
            isPrimary: true, pointerType: 'touch', clientX: 300, clientY: 300,
          }));
        }"""
    )
    page.keyboard.press("Escape")
    drag(page, [(270, 170), (530, 430)])
    page.wait_for_function("() => selected.length === 3")
    page.evaluate(
        """() => {
          window.freeMoves = 0;
          document.querySelector('#map').addEventListener('mousemove', () => { window.freeMoves += 1; });
        }"""
    )
    page.mouse.move(320, 320, steps=4)
    assert page.evaluate("freeMoves") > 0


def test_drag_without_tool_pans(page):
    make_deck(page, "{backend: 'cpu'}")
    before = page.evaluate("() => dk.viewManager.getViewState('map').longitude")
    drag(page, [(400, 300), (300, 300)])
    page.wait_for_timeout(300)
    assert page.evaluate("() => dk.viewManager.getViewState('map').longitude") > before
    assert page.evaluate("() => selected.length") == 0


def test_selection_modes(page, points):
    """Shift appends, ctrl intersects, both subtract (Bokeh 3.10's select tools), and
    selectionMode sets the mode of an unmodified drag."""
    if (WASM_PKG / "datashader_wasm_bg.wasm").exists():
        page.evaluate("async () => { await import('/src/wasm.js'); }")
    make_deck(page, "{selectionTool: 'box'}")
    a, b, c = [(250, 150), (450, 400)], [(400, 250), (600, 500)], [(300, 200), (550, 350)]
    drag(page, a)
    ga = last_selection(page)["geometry"]
    drag(page, b, ["Shift"])
    s = last_selection(page)
    gb = s["geometry"]
    ra, rb = reference(points, ga), reference(points, gb)
    assert s["mode"] == "append"
    np.testing.assert_array_equal(s["indices"], np.flatnonzero(ra | rb))
    drag(page, c, ["Control"])
    s = last_selection(page)
    rc = reference(points, s["geometry"])
    assert s["mode"] == "intersect"
    want = (ra | rb) & rc
    np.testing.assert_array_equal(s["indices"], np.flatnonzero(want))
    drag(page, a, ["Shift", "Control"])
    s = last_selection(page)
    assert s["mode"] == "subtract"
    want &= ~ra
    assert want.any()
    np.testing.assert_array_equal(s["indices"], np.flatnonzero(want))
    set_layer(page, "{selectionMode: 'xor'}")
    drag(page, b)
    s = last_selection(page)
    assert s["mode"] == "xor"
    np.testing.assert_array_equal(s["indices"], np.flatnonzero(want ^ rb))
    page.keyboard.press("Escape")
    page.wait_for_function("() => selected.at(-1) === null")
    assert page.evaluate("async () => { await T.settle(dk); return T.frameInfo(dk).layers.length; }") == 1


def test_programmatic_selection(page, points):
    """select() and selectionGeometry take geometries in the layer's coordinates; clearing
    reports null and draws all rows alike again."""
    make_deck(page, "{backend: 'cpu'}")
    poly = {"type": "polygon", "polygon": [[-74.05, 40.65], [-73.9, 40.66], [-73.88, 40.8], [-74.0, 40.76]]}
    sel = page.evaluate(
        f"async () => {{ const s = await T.layerOf(dk).select({json.dumps(poly)}); return {{count: s.count, idx: Array.from(s.indices())}}; }}"
    )
    want = np.flatnonzero(reference(points, poly))
    assert sel["count"] == len(want)
    np.testing.assert_array_equal(sel["idx"], want)
    box = {"type": "box", "x_range": [-74.0, -73.9], "y_range": [40.7, 40.76]}
    set_layer(page, f"{{selectionGeometry: {json.dumps(box)}, selectionMode: 'intersect'}}")
    s = last_selection(page)
    np.testing.assert_array_equal(s["indices"], np.flatnonzero(reference(points, poly) & reference(points, box)))
    set_layer(page, "{selectionGeometry: null}")
    assert page.evaluate("() => selected.at(-1)") is None
    assert page.evaluate("() => T.layerOf(dk).getSelection()") is None
    page.evaluate("async () => { await T.layerOf(dk).invertSelection(); }")
    assert last_selection(page)["count"] == len(points["lng"])
    # Back to undefined hands the selection to the methods, so null clears it once more.
    set_layer(page, "{selectionGeometry: undefined}")
    assert last_selection(page)["count"] == len(points["lng"])
    set_layer(page, "{selectionGeometry: null}")
    assert page.evaluate("() => selected.at(-1)") is None


def test_geojson_selection_with_hole(page, points):
    make_deck(page, "{backend: 'cpu'}")
    shell = [[-74.05, 40.65], [-73.9, 40.66], [-73.88, 40.8], [-74.0, 40.76], [-74.05, 40.65]]
    hole = [[-73.99, 40.7], [-73.95, 40.7], [-73.95, 40.74], [-73.99, 40.7]]
    geometry = {"type": "Polygon", "coordinates": [shell, hole]}
    indices = page.evaluate("async g => Array.from((await T.layerOf(dk).select(g)).indices())", geometry)
    outer = reference(points, {"type": "polygon", "polygon": shell})
    inner = reference(points, {"type": "polygon", "polygon": hole})
    assert (outer & inner).any() and (outer & ~inner).any()
    np.testing.assert_array_equal(indices, np.flatnonzero(outer & ~inner))


def test_mercator_coordinates_selection(page, points):
    """With coordinates 'mercator' data and geometries are Web Mercator metres."""
    page.evaluate(
        """async () => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          D.mx = x; D.my = y;
        }"""
    )
    make_deck(
        page,
        "{backend: 'cpu', data: {x: D.mx, y: D.my}, x: 'x', y: 'y', coordinates: 'mercator', selectionTool: 'lasso', pickable: true}",
    )
    # Hover finds the cell under the pointer and reports it in metres too.
    _, _, cell = hover_cell(page)
    assert cell["count"] > 0 and abs(cell["x"]) > 1e6
    drag(page, LASSO)
    sel = last_selection(page)
    assert abs(sel["geometry"]["polygon"][0][0]) > 1e6
    np.testing.assert_array_equal(sel["indices"], np.flatnonzero(reference(points, sel["geometry"], "mercator")))


# A lasso in Web Mercator metres over the test view, with vertices off the float grid.
EDGE_POLY = [
    [-8237000.0, 4970000.0],
    [-8226000.3, 4968000.7],
    [-8221000.1, 4979000.9],
    [-8233000.7, 4983000.2],
    [-8240000.5, 4976000.4],
]


def edge_points(poly, n, seed=3):
    """Points on the edges of `poly`, as float64 rounds them: on, or within an ulp of, an edge."""
    rng = np.random.default_rng(seed)
    poly = np.asarray(poly, dtype=np.float64)
    k = rng.integers(0, len(poly), n)
    a, b = poly[k - 1], poly[k]
    p = a + rng.random(n)[:, None] * (b - a)
    return np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1])


def _select_edge_points(page, index):
    if index == "wasm":
        load_wasm(page)
    x, y = edge_points(EDGE_POLY, 100_000)
    page.route("**/_data/ex.bin", serve_bytes(x.tobytes()))
    page.route("**/_data/ey.bin", serve_bytes(y.tobytes()))
    page.evaluate(
        "async () => { D.ex = await T.fetchArray('/_data/ex.bin'); D.ey = await T.fetchArray('/_data/ey.bin'); }"
    )
    make_deck(page, "{backend: 'cpu', data: {x: D.ex, y: D.ey}, coordinates: 'mercator', x: 'x', y: 'y'}")
    geometry = {"type": "polygon", "polygon": EDGE_POLY}
    got = page.evaluate(f"async () => Array.from((await T.layerOf(dk).select({json.dumps(geometry)})).indices())")
    return x, y, geometry, got


@pytest.mark.parametrize("index", ["js", "wasm"])
def test_selection_on_edges_matches_core(page, index):
    """Points on a lasso's edges follow datashader-core's crossing rule, both in JS and WASM."""
    x, y, geometry, got = _select_edge_points(page, index)
    want = inside(x, y, geometry)
    assert 0 < want.sum() < len(x)
    np.testing.assert_array_equal(got, np.flatnonzero(want))
    assert page.evaluate("() => T.layerOf(dk).state.engine.index?.pts != null") == (index == "wasm")


@pytest.mark.parametrize("index", ["js", "wasm"])
def test_selection_on_edges_matches_server(page, index):
    """Points on a lasso's edges match AggregationService (datashader-core) directly."""
    server_mod = _import_datashader_rs("datashader_rs.server")
    x, y, geometry, got = _select_edge_points(page, index)
    server = server_mod.AggregationService(x, y, {}, origin="min").select(geometry).to_bools()
    np.testing.assert_array_equal(np.flatnonzero(server), got)


@pytest.mark.parametrize("tool", ["box", "lasso"])
def test_server_selection(page, points, tool):
    """In server mode the geometry goes to the source in metres with the mode, and the frames
    are asked for as the selected and the other rows."""
    fake_source(page)
    make_deck(page, f"{{aggregateSource: src, data: null, backend: 'cpu', selectionTool: '{tool}'}}")
    drag(page, [(250, 150), (550, 450)] if tool == "box" else LASSO)
    sel = last_selection(page)
    req = page.evaluate("() => src.log.selects.at(-1)")
    assert req["mode"] == "replace" and req["geometry"]["type"] == ("box" if tool == "box" else "polygon")
    want = np.flatnonzero(reference(points, sel["geometry"]))
    assert sel["source"] == "server" and sel["count"] == len(want)
    np.testing.assert_array_equal(sel["indices"], want)
    expected_geom = to_meters(sel["geometry"])
    if tool == "box":
        np.testing.assert_allclose(expected_geom["x_range"], req["geometry"]["x_range"], rtol=1e-12)
        np.testing.assert_allclose(expected_geom["y_range"], req["geometry"]["y_range"], rtol=1e-12)
    else:
        np.testing.assert_allclose(expected_geom["polygon"], req["geometry"]["polygon"], rtol=1e-12)
    reqs = page.evaluate("() => src.log.requests.slice(-2)")
    assert [r.get("selection") for r in reqs] == ["selected", "unselected"]
    assert [layer.get("alpha") for layer in page.evaluate("() => T.frameInfo(dk).layers")] == [0.2, 1]
    page.evaluate("async () => { await T.layerOf(dk).clearSelection(); await T.settle(dk); }")
    assert page.evaluate("() => src.log.selects.at(-1).geometry") is None
    assert "selection" not in page.evaluate("() => src.log.requests.at(-1)")


@pytest.fixture
def python_server(page, points):
    """AggregationService in this process, answering the page's aggregateSource."""
    rs = _import_datashader_rs()
    from datashader_rs.server import AggregationService

    svc = AggregationService(points["lng"], points["lat"], {"v": points["v"]}, coordinates="lnglat")
    state = {"sel": None}

    def answer(kind, req):
        if kind == "request":
            mask = None
            if req.get("selection") is not None and state["sel"] is not None:
                bools = state["sel"].to_bools()
                mask = bools if req["selection"] == "selected" else ~bools
            return base64.b64encode(svc.handle(req, mask=mask)).decode()
        geometry, mode = req["geometry"], req["mode"]
        if geometry is None:
            state["sel"] = None
            return {"count": 0}
        found = svc.select(geometry).to_bools()
        cur = state["sel"].to_bools() if state["sel"] is not None else np.zeros(len(svc), bool)
        out = {
            "replace": found,
            "append": cur | found,
            "intersect": cur & found,
            "subtract": cur & ~found,
            "xor": cur ^ found,
        }[mode]
        state["sel"] = rs.Selection.from_bools(out)
        return {"count": int(out.sum()), "selection": base64.b64encode(state["sel"].encode()).decode()}

    page.expose_function("pyServer", answer)
    page.evaluate(
        """() => {
          const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
          window.pysrc = {
            async request(req) { return bytes(await pyServer('request', req)); },
            async select(req) { const a = await pyServer('select', req); return a.selection ? {...a, selection: bytes(a.selection)} : a; },
          };
        }"""
    )
    return svc


def test_python_server_matches_client(page, points, python_server):
    """AggregationService (projecting longitude and latitude, as the layer does) answers the layer's requests with
    the frames the layer computes itself, and selects the rows numpy finds."""
    make_deck(page, "{backend: 'cpu', cmap: 'fire'}")
    client = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    set_layer(page, "{aggregateSource: pysrc, data: null, selectionTool: 'lasso'}")
    assert page.evaluate("() => T.frameInfo(dk).backend") == "server"
    server = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    assert_close(server, client)
    drag(page, LASSO)
    sel = last_selection(page)
    want = np.flatnonzero(reference(points, sel["geometry"]))
    assert sel["count"] == len(want)
    np.testing.assert_array_equal(sel["indices"], want)
    assert [layer.get("alpha") for layer in page.evaluate("() => T.frameInfo(dk).layers")] == [0.2, 1]


# ------------------------------------------------------------------------------- lifecycle


def test_no_leaks_across_view_changes(page, backend):
    """Textures and GPU buffers stay flat across many view changes, selections included, and
    are all freed when the layer goes."""
    script = """async (backend) => {
      const cycle = async (views) => {
        dk.setProps({layers: [new T.DatashaderLayer({...layerProps, backend})]});
        await T.settle(dk);
        const layer = T.layerOf(dk);
        const state = layer.state;
        let maxTextures = 0;
        for (let i = 0; i < views; i++) {
          dk.setProps({initialViewState: {longitude: -73.95 + (i % 7) * 0.01, latitude: 40.72, zoom: 10 + (i % 3) * 0.5}});
          if (i === 5) await layer.select({type: 'box', x_range: [-74, -73.9], y_range: [40.7, 40.8]});
          if (i === 15) await layer.clearSelection();
          await T.settle(dk, {n: 1});
          maxTextures = Math.max(maxTextures, state.textures);
        }
        dk.setProps({layers: []});
        await new Promise((r) => setTimeout(r, 100));
        return {maxTextures, after: state.textures, gpu: await ds.gpuStats()};
      };
      const first = await cycle(2);
      const second = await cycle(30);
      return {first, second};
    }"""
    make_deck(page, f"{{backend: '{backend}'}}")
    out = page.evaluate(script, backend)
    assert out["second"]["after"] == 0 and out["first"]["after"] == 0
    assert out["second"]["maxTextures"] <= 4
    if backend == "webgpu":
        assert out["second"]["gpu"]["liveBuffers"] == out["first"]["gpu"]["liveBuffers"]


@pytest.mark.usefixtures("require_webgpu")
def test_device_loss_recovers(page):
    make_deck(page, "{backend: 'auto'}")
    before = stats(page)
    out = page.evaluate(
        """async () => {
          await ds.forceDeviceLoss();
          await new Promise((r) => setTimeout(r, 200));
          dk.setProps({initialViewState: {longitude: -73.94, latitude: 40.72, zoom: 10}});
          await T.settle(dk, {n: 2});
          return T.layerOf(dk).getStats();
        }"""
    )
    assert out["device_losses"] == 1
    assert out["frames"] > before["frames"] and out["uploads"] == 2
    img = np.asarray(page.evaluate("() => Array.from(T.readFrameImage(dk).data)")).reshape(H, W, 4)
    assert (img[..., 3] > 0).sum() > 10000


@pytest.mark.parametrize(
    "bundle", ["dist/datashader-deckgl.mjs", "dist/datashader-deckgl.min.mjs", "dist/datashader-deckgl-wasm.min.mjs"]
)
def test_bundle(browser_gpu, static_server, deck_bundle, points, bundle):
    """The deck.gl bundles carry datashader-js and createDatashaderLayer and import nothing, so a
    page builds the layer on its own deck.gl."""
    path = JS_ROOT / bundle
    if not path.exists():
        pytest.skip(f"{bundle} is not built (npm run build)")
    text = path.read_text()
    imports = {
        line.split("from")[-1].strip(" ;'\"") for line in text.splitlines() if line.lstrip().startswith("import ")
    }
    assert imports == set(), imports
    # Dynamic imports, not JSDoc types such as {import('@deck.gl/core').Layer}.
    assert not re.search(r"[^{\w]import\(", text)
    page = open_page(browser_gpu, static_server, points, f"?ds=/{bundle}&deckgl=/{bundle}")
    try:
        assert page.evaluate(
            "() => typeof T.layerModule.Canvas === 'function' && !('DatashaderLayer' in T.layerModule)"
            " && T.DatashaderLayer.layerName === 'DatashaderLayer'"
        )
        make_deck(page, "{backend: 'cpu'}")
        assert stats(page)["frames"] >= 1
        assert page.errors == []
    finally:
        page.close()


# ------------------------------------------------------------------------------- time windows


@pytest.mark.parametrize("backend", ["webgpu", "wasm"])
def test_time_window_prop_reaggregates_without_upload(request, page, backend):
    """timeWindow draws only the rows in the window, as datashader-js aggregates them, and a new
    window re-aggregates the resident points without uploading them again."""
    if backend == "wasm":
        load_wasm(page)
    else:
        request.getfixturevalue("require_webgpu")
    page.evaluate("async () => { D.t = await T.fetchArray('/_data/t.bin'); }")
    day = 86_400_000
    t0 = 1.7e12 + 3 * day
    data = "{data: {lng: D.lng, lat: D.lat, t: D.t}, time: 't'}"
    make_deck(page, f"{{...{data}, backend: '{backend}', timeWindow: [{t0}, {t0 + day}], dynspread: false}}")
    want_js = """async ([backend, info, window]) => {
      const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
      const pts = await ds.upload(x, y, null, {backend, coordinates: 'mercator', times: D.t});
      const cvs = new ds.Canvas({width: info.width, height: info.height, xRange: info.xRange, yRange: info.yRange, backend});
      const a = await cvs.points(pts, null, {timeWindow: window});
      const total = a.data.reduce((s, v) => s + v, 0);
      a.destroy(); pts.destroy();
      return total;
    }"""
    got_js = """async () => {
      const data = await T.layerOf(dk).state.engine.aggregate.read();
      return data.reduce((s, v) => s + v, 0);
    }"""
    info = page.evaluate("() => T.frameInfo(dk)")
    before = stats(page)
    assert before["uploads"] == 1
    want = page.evaluate(want_js, [backend, info, [t0, t0 + day]])
    everything = page.evaluate(want_js, [backend, info, [None, None]])
    assert 0 < want < everything
    assert page.evaluate(got_js) == want
    for k in range(1, 4):
        window = [t0 + k * day, t0 + (k + 1) * day]
        set_layer(page, f"{{timeWindow: {json.dumps(window)}}}")
        s = stats(page)
        assert s["uploads"] == 1
        assert s["aggregations"] == before["aggregations"] + k
        assert page.evaluate(got_js) == page.evaluate(want_js, [backend, info, window])
    assert page.evaluate("() => T.layerOf(dk).state.engine.aggregate.isGpu") == (backend == "webgpu")
    set_layer(page, "{timeWindow: null}")
    assert page.errors == []


def test_time_window_goes_to_the_server(page):
    """With an aggregateSource the window is sent as time_window in the window's unit."""
    fake_source(page)
    make_deck(page, "{aggregateSource: src, timeWindow: {start: 5n, end: 9n, unit: 's'}}")
    req = page.evaluate("() => src.log.requests.at(-1)")
    assert req["time_window"] == [5, 9]
    assert req["time_unit"] == "s"
    set_layer(page, "{timeWindow: [new Date(1000), null]}")
    req = page.evaluate("() => src.log.requests.at(-1)")
    assert req["time_window"] == [1000, None]
    assert req["time_unit"] == "ms"
    assert page.errors == []
