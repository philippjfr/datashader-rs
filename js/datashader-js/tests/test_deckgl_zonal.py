"""ZonalLayer (@holoviz/datashader-js/deckgl) in a real deck.gl Deck in headless Chromium.

A 3x3 grid of boxes (and one feature without geometry) over the DatashaderLayer test points,
coloured by the points inside each box: values against numpy, fill colours on the canvas as the
time window moves, hover, and server mode against AggregationService.handle_zonal.
"""

import base64
import json

import numpy as np
import pytest

import test_deckgl as base
from test_deckgl import JS_ROOT, _import_datashader_rs, load_wasm, open_page

page, deck_bundle, points = base.page, base.deck_bundle, base.points

X_EDGES = np.linspace(-74.10, -73.85, 4)
Y_EDGES = np.linspace(40.64, 40.82, 4)
DAY = 86_400_000
T0 = 1.7e12
WINDOW_A = [T0, T0 + 10 * DAY]
WINDOW_B = [T0 + 20 * DAY, T0 + 21 * DAY]
STYLE = "how: 'linear', span: [0, 20000], cmap: 'fire'"


def boxes():
    out = []
    for j in range(3):
        for i in range(3):
            x0, x1, y0, y1 = X_EDGES[i], X_EDGES[i + 1], Y_EDGES[j], Y_EDGES[j + 1]
            ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
            out.append(
                {
                    "type": "Feature",
                    "properties": {"name": f"r{j}c{i}"},
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )
    out.append({"type": "Feature", "properties": {"name": "nowhere"}, "geometry": None})
    return {"type": "FeatureCollection", "features": out}


def reference(points, window=None, agg="count"):
    """Per zone, by the edge rule: a point on a box's left or bottom edge is inside it."""
    lng, lat, t = points["lng"], points["lat"], points["t"]
    keep = np.ones(len(lng), bool) if window is None else (t >= window[0]) & (t < window[1])
    out = []
    for j in range(3):
        for i in range(3):
            m = keep & (lng >= X_EDGES[i]) & (lng < X_EDGES[i + 1]) & (lat >= Y_EDGES[j]) & (lat < Y_EDGES[j + 1])
            if agg == "count":
                out.append(float(m.sum()))
            elif agg == "mean":
                out.append(float(points["v"][m].mean()) if m.any() else None)
            else:
                out.extend(np.bincount(points["cat"][m], minlength=3).astype(float).tolist())
    # The last zone has no geometry.
    out.extend([None] if agg == "mean" else [0.0] * (3 if agg == "count_cat" else 1))
    return out


def nan(a):
    return [np.nan if v is None else v for v in a]


def centre(k):
    j, i = divmod(k, 3)
    return float(X_EDGES[i] + X_EDGES[i + 1]) / 2, float(Y_EDGES[j] + Y_EDGES[j + 1]) / 2


VIEW = {"longitude": -73.975, "latitude": 40.73, "zoom": 10}


def make_zonal(page, props="{}", layer_module=None):
    module = "T.layerModule" if layer_module is None else layer_module
    page.evaluate(
        f"""async () => {{
          D.t = await T.fetchArray('/_data/t.bin');
          const m = {module};
          window.Zonal = m.ZonalLayer ?? m.createZonalLayer({{...(await import('@deck.gl/core')), ...(await import('@deck.gl/layers'))}});
          window.hovered = [];
          window.errors = [];
          window.zonalProps = {{
            id: 'zones', data: {json.dumps(boxes())}, pickable: true,
            points: {{lng: D.lng, lat: D.lat, v: D.v, cat: D.cat, t: D.t}}, x: 'lng', y: 'lat', time: 't',
            onError: (e) => errors.push(String(e)), ...{props}
          }};
          window.settleZonal = async (n) => {{
            const t0 = performance.now();
            while (performance.now() - t0 < 20000) {{
              await new Promise((r) => requestAnimationFrame(r));
              const s = T.layerOf(dk, 'zones')?.getStats();
              if (errors.length) throw new Error(errors.join('; '));
              if (s && s.idle && s.computations >= n && !dk.needsRedraw({{clearRedrawFlags: false}})) {{
                for (let i = 0; i < 3; i++) await new Promise((r) => requestAnimationFrame(r));
                return s;
              }}
            }}
            throw new Error('no zonal values: ' + JSON.stringify(T.layerOf(dk, 'zones')?.getStats()));
          }};
          await T.createDeck({{viewState: {json.dumps(VIEW)}, layers: [new Zonal(zonalProps)],
            getTooltip: (info) => {{ if (info.object) hovered.push(info.object); return null; }}}});
          await settleZonal(1);
        }}"""
    )


def set_zonal(page, props, n):
    return page.evaluate(
        f"""async () => {{
          zonalProps = {{...zonalProps, ...{props}}};
          dk.setProps({{layers: [new Zonal(zonalProps)]}});
          return await settleZonal({n});
        }}"""
    )


def values(page):
    return page.evaluate(
        "() => { const v = T.layerOf(dk, 'zones').getValues(); return {...v, values: Array.from(v.values, (x) => Number.isNaN(x) ? null : x)}; }"
    )


def zone_pixels(page):
    """Each box's fill colour in the layer and the canvas pixel at its centre."""
    return page.evaluate(
        """(centres) => {
          const layer = T.layerOf(dk, 'zones');
          const img = T.readCanvas(dk);
          const vp = dk.getViewports()[0];
          return centres.map(([x, y], k) => {
            const [sx, sy] = vp.project([x, y]).map(Math.round);
            const o = 4 * (sy * img.width + sx);
            return {fill: Array.from(layer.state.colors.subarray(4 * k, 4 * k + 4)), pixel: Array.from(img.data.subarray(o, o + 4))};
          });
        }""",
        [centre(k) for k in range(9)],
    )


def hover(page, k):
    sx, sy = page.evaluate(f"() => dk.getViewports()[0].project({list(centre(k))}).map(Math.round)")
    page.evaluate("() => { hovered.length = 0; }")
    page.mouse.move(sx + 0.5, sy + 0.5)
    page.wait_for_function("() => hovered.length > 0", timeout=10000)
    return page.evaluate("() => hovered.at(-1)")


def test_client_values_colours_follow_the_time_window(page, points):
    load_wasm(page)
    make_zonal(page, f"{{{STYLE}, timeWindow: {WINDOW_A}}}")
    v = values(page)
    assert v["source"] == "client" and v["agg"] == "count"
    assert v["values"] == reference(points, WINDOW_A)
    before = zone_pixels(page)
    for z in before:
        assert z["fill"][3] == 255
        np.testing.assert_allclose(z["pixel"], z["fill"], atol=2)
    set_zonal(page, f"{{timeWindow: {WINDOW_B}}}", 2)
    assert values(page)["values"] == reference(points, WINDOW_B)
    after = zone_pixels(page)
    changed = 0
    for a, b in zip(before, after, strict=True):
        if b["fill"][3] == 255:
            np.testing.assert_allclose(b["pixel"], b["fill"], atol=2)
        changed += a["pixel"] != b["pixel"]
    # Every box holds points in the long window; a day holds about a tenth as many.
    assert changed >= 7
    set_zonal(page, "{timeWindow: null}", 3)
    assert values(page)["values"] == reference(points)
    assert page.errors == []


def test_hover_reports_zone_feature_and_value(page, points):
    load_wasm(page)
    make_zonal(page, f"{{{STYLE}, timeWindow: {WINDOW_A}}}")
    want = reference(points, WINDOW_A)
    k = int(np.argmax(want[:9]))
    info = hover(page, k)
    assert info["index"] == k
    assert info["feature"]["properties"]["name"] == boxes()["features"][k]["properties"]["name"]
    assert info["agg"] == "count" and info["value"] == want[k]
    set_zonal(page, "{agg: 'mean', values: 'v'}", 2)
    mean = reference(points, WINDOW_A, "mean")
    np.testing.assert_allclose(nan(values(page)["values"]), nan(mean), rtol=1e-6)
    info = hover(page, k)
    assert info["agg"] == "mean" and info["value"] == pytest.approx(mean[k], rel=1e-6)
    set_zonal(
        page,
        "{agg: 'count_cat', category: 'cat', categories: ['a', 'b', 'c'], color_key: ['#ff0000', '#00ff00', '#0000ff']}",
        3,
    )
    cats = reference(points, WINDOW_A, "count_cat")
    assert values(page)["values"] == cats
    info = hover(page, k)
    assert info["counts"] == cats[3 * k : 3 * k + 3]
    assert info["categories"] == dict(zip("abc", cats[3 * k : 3 * k + 3], strict=True))
    assert info["value"] == sum(cats[3 * k : 3 * k + 3])
    assert page.errors == []


def test_selection_prop_limits_the_rows(page, points):
    load_wasm(page)
    make_zonal(page)
    page.evaluate(
        "() => { window.half = ds.Selection.fromIndices(D.lng.length, Uint32Array.from({length: D.lng.length / 2}, (_, i) => 2 * i)); }"
    )
    set_zonal(page, "{selection: half}", 2)
    even = {k: v[::2] for k, v in points.items()}
    assert values(page)["values"] == reference(even)
    set_zonal(page, f"{{selection: half, timeWindow: {WINDOW_A}}}", 3)
    assert values(page)["values"] == reference(even, WINDOW_A)


def test_client_mode_needs_wasm(page):
    """Without the WASM backend the layer reports a NotSupportedError and draws the zones empty."""
    with pytest.raises(Exception, match="NotSupportedError|datashader-wasm"):
        make_zonal(page)
    assert "datashader-wasm" in page.evaluate("() => errors.join(' ')")


@pytest.fixture
def zonal_server(page, points):
    """AggregationService in this process answering the page's zonalSource."""
    _import_datashader_rs()
    from datashader_rs.server import AggregationService

    svc = AggregationService(
        points["lng"],
        points["lat"],
        {"v": points["v"]},
        coordinates="lnglat",
        time=points["t"].astype(np.int64),
        time_unit="ms",
    )
    # The 3x3 boxes and an empty polygon, as GeoArrow buffers.
    coords = [
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        for y0, y1 in zip(Y_EDGES[:-1], Y_EDGES[1:], strict=True)
        for x0, x1 in zip(X_EDGES[:-1], X_EDGES[1:], strict=True)
    ]
    rings = np.arange(0, 5 * 9 + 1, 5, dtype=np.int32)
    polygons = np.array([*range(10), 9], dtype=np.int32)
    svc.add_zones("grid", (np.array(coords, dtype=np.float64).reshape(-1, 2), [rings, polygons]), coordinates="lnglat")
    page.expose_function("pyZonal", lambda req: base64.b64encode(svc.handle_zonal(req)).decode())
    page.evaluate(
        """() => {
          window.requests = [];
          window.delays = {};
          window.pysrc = async (req) => {
            requests.push(req);
            const bytes = Uint8Array.from(atob(await pyZonal(req)), (c) => c.charCodeAt(0)).buffer;
            if (delays[req.id]) await new Promise((r) => setTimeout(r, delays[req.id]));
            return bytes;
          };
        }"""
    )
    return svc


def test_server_mode_matches_client(page, points, zonal_server):
    load_wasm(page)
    make_zonal(page, f"{{{STYLE}, timeWindow: {WINDOW_A}}}")
    client = values(page)["values"]
    colours = [z["fill"] for z in zone_pixels(page)]
    set_zonal(page, "{zonalSource: pysrc, zonesName: 'grid', points: null}", 2)
    v = values(page)
    assert v["source"] == "server" and v["values"] == client
    assert [z["fill"] for z in zone_pixels(page)] == colours
    req = page.evaluate("() => requests.at(-1)")
    assert req["zones"] == "grid" and req["reduction"] == "count" and req["column"] is None
    assert req["time_window"] == WINDOW_A and req["time_unit"] == "ms"
    set_zonal(page, "{agg: 'mean', values: 'v'}", 3)
    mean = reference(points, WINDOW_A, "mean")
    np.testing.assert_allclose(nan(values(page)["values"]), nan(mean), rtol=1e-12)
    info = hover(page, 4)
    assert info["index"] == 4 and info["value"] == pytest.approx(mean[4], rel=1e-12)
    assert page.errors == []


def test_server_drops_stale_answers(page, points, zonal_server):
    """A slow answer to an older request arrives after the newer one and is dropped."""
    make_zonal(page, f"{{{STYLE}, zonalSource: pysrc, zonesName: 'grid', points: null, timeWindow: {WINDOW_A}}}")
    stats = page.evaluate(
        f"""async () => {{
          const next = T.layerOf(dk, 'zones').state.requestId + 1;
          delays[next] = 500;
          zonalProps = {{...zonalProps, timeWindow: {WINDOW_B}}};
          dk.setProps({{layers: [new Zonal(zonalProps)]}});
          await new Promise((r) => setTimeout(r, 50));
          zonalProps = {{...zonalProps, timeWindow: [{WINDOW_B[0]}, {WINDOW_B[0] + 2 * DAY}]}};
          dk.setProps({{layers: [new Zonal(zonalProps)]}});
          await settleZonal(2);
          await new Promise((r) => setTimeout(r, 700));
          return T.layerOf(dk, 'zones').getStats();
        }}"""
    )
    assert stats["dropped"] == 1 and stats["computations"] == 2
    assert values(page)["values"] == reference(points, [WINDOW_B[0], WINDOW_B[0] + 2 * DAY])


def test_bundle_builds_the_layer_on_host_deck(browser_gpu, static_server, deck_bundle, points):
    """dist/datashader-deckgl.mjs (no WASM) has createZonalLayer, and server mode needs no WASM."""
    bundle = "dist/datashader-deckgl.mjs"
    if not (JS_ROOT / bundle).exists():
        pytest.skip(f"{bundle} is not built (npm run build)")
    pg = open_page(browser_gpu, static_server, points, f"?ds=/{bundle}&deckgl=/{bundle}")
    try:
        pg.evaluate(
            """() => {
              window.pysrc = async (req) => {
                const n = 10, data = new Uint32Array(n).fill(3);
                const buf = new ArrayBuffer(96 + 4 * n), dv = new DataView(buf);
                [0x44, 0x53, 0x41, 0x47].forEach((b, i) => dv.setUint8(i, b));
                dv.setUint16(4, 1, true); dv.setUint16(6, 96, true);
                dv.setUint32(12, n, true); dv.setUint32(16, 1, true);
                dv.setBigUint64(24, BigInt(req.id), true);
                dv.setFloat64(40, n, true); dv.setFloat64(56, 1, true);
                dv.setBigUint64(80, BigInt(4 * n), true); dv.setBigUint64(88, BigInt(4 * n), true);
                new Uint32Array(buf, 96).set(data);
                return buf;
              };
            }"""
        )
        make_zonal(pg, "{zonalSource: pysrc, points: null}", "T.layerModule")
        assert values(pg)["values"] == [3.0] * 10
        assert pg.evaluate("() => !('ZonalLayer' in T.layerModule) && Zonal.layerName === 'ZonalLayer'")
        assert pg.errors == []
    finally:
        pg.evaluate("() => window.dk?.finalize()")
        pg.close()
