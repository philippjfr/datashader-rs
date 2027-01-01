"""WebGPU box, radius and polygon selection (select.wgsl) against an f64 reference and WASM.

The kernels compare in float32 with residuals, so a row may only disagree with the float64
rule of datashader-core when it is within float32 rounding of the boundary.
"""

import numpy as np
import pytest

from conftest import enable_wasm, evaluate_with_columns

RUN = """async ({shapes, wasm}) => {
  const get = async (k) => new Float64Array(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y] = [await get('x'), await get('y')];
  const pts = await ds.upload(x, y, null, {backend: 'webgpu'});
  const wp = wasm ? await ds.upload(x, y, null, {backend: 'wasm'}) : null;
  const out = [];
  try {
    for (const s of shapes) {
      const sel = s.box ? await pts.selectBox(...s.box)
        : s.radius ? await pts.selectRadius(...s.radius)
        : await pts.selectPolygon(s.polygon, s.ringOffsets ?? null);
      const r = {indices: Array.from(sel.toIndices()), length: sel.length};
      if (wp) {
        const w = wp.wasm;
        const words = s.box ? w.selectBox(...s.box)
          : s.radius ? w.selectRadius(...s.radius)
          : w.selectPolygon(Float64Array.from(s.polygon), s.ringOffsets ? Uint32Array.from(s.ringOffsets) : undefined);
        const ws = ds.Selection.fromWords(x.length, words.subarray(0, 2 * Math.ceil(x.length / 64)));
        r.wasmDiff = sel.clone().xor(ws).count();
      }
      out.push(r);
    }
  } finally {
    pts.destroy();
    wp?.destroy();
  }
  return {backend: pts.backend, out};
}"""


def run(page, x, y, shapes, wasm=False):
    cols = {k: np.asarray(a, dtype=np.float64) for k, a in zip("xy", (x, y), strict=True)}
    res = evaluate_with_columns(page, RUN, dict(shapes=shapes, wasm=wasm), cols)
    assert res["backend"] == "webgpu"
    masks = []
    for r in res["out"]:
        m = np.zeros(len(x), bool)
        m[np.array(r["indices"], dtype=np.int64)] = True
        assert r["length"] == len(x)
        masks.append((m, r.get("wasmDiff")))
    return masks


def rings_of(shape):
    c = np.asarray(shape["polygon"], np.float64).reshape(-1, 2)
    offs = shape.get("ringOffsets") or [0, len(c)]
    return [c[a:b] for a, b in zip(offs[:-1], offs[1:], strict=True) if b > a]


def edges_of(shape):
    out = []
    for ring in rings_of(shape):
        out.append(np.hstack([ring, np.roll(ring, -1, axis=0)]))
    return np.vstack(out)


def reference(x, y, shape):
    """datashader-core's rules in float64."""
    if "box" in shape:
        x0, x1, y0, y1 = shape["box"]
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if "radius" in shape:
        cx, cy, r = shape["radius"]
        return (x - cx) ** 2 + (y - cy) ** 2 <= r * r
    inside = np.zeros(len(x), bool)
    for ax, ay, bx, by in edges_of(shape):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        with np.errstate(invalid="ignore"):
            hit = (ay <= y) & (y < by) & ((bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0)
        inside ^= hit
    return inside


def boundary_distance(x, y, shape):
    if "box" in shape:
        x0, x1, y0, y1 = shape["box"]
        return np.minimum.reduce([abs(x - x0), abs(x - x1), abs(y - y0), abs(y - y1)])
    if "radius" in shape:
        cx, cy, r = shape["radius"]
        return abs(np.hypot(x - cx, y - cy) - r)
    d = np.full(len(x), np.inf)
    for ax, ay, bx, by in edges_of(shape):
        dx, dy = bx - ax, by - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(dx * dx + dy * dy, 1e-300), 0, 1)
        d = np.minimum(d, np.hypot(x - ax - t * dx, y - ay - t * dy))
    return d


def star(cx, cy, r, k, inner=0.45):
    a = np.pi * np.arange(2 * k) / k
    rr = np.where(np.arange(2 * k) % 2 == 0, r, inner * r)
    return np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)]).ravel().tolist()


def shapes_over(x0, y0, w):
    cx, cy = x0 + 0.45 * w, y0 + 0.55 * w
    outer, hole = star(cx, cy, 0.45 * w, 3), star(cx, cy, 0.15 * w, 5)
    return [
        {"box": [x0 + 0.2 * w, x0 + 0.7 * w, y0 + 0.3 * w, y0 + 0.6 * w]},
        {"radius": [cx, cy, 0.3 * w]},
        {"polygon": star(cx, cy, 0.4 * w, 6)},
        {
            "polygon": outer + hole,
            "ringOffsets": [0, len(outer) // 2, (len(outer) + len(hole)) // 2],
        },
        {"polygon": [x0, y0, x0 + w, y0 + w, x0 + w, y0, x0, y0 + w]},
        # 3000 edges: points look up their strip of edges.
        {"polygon": star(cx, cy, 0.5 * w, 1500, inner=0.9)},
    ]


def points(n, x0, y0, w, seed):
    rng = np.random.default_rng(seed)
    x = x0 + rng.random(n) * w
    y = y0 + rng.random(n) * w
    x[rng.random(n) < 1e-3] = np.nan
    y[rng.random(n) < 1e-3] = np.nan
    return x, y


@pytest.mark.parametrize(
    "x0,y0,w",
    [(0.0, 0.0, 1.0), (1.0e6 + 0.123, -2.5e5 - 0.456, 1000.0), (5e5, 5e5, 1e-3)],
    ids=["unit", "far", "deep-zoom"],
)
def test_matches_float64_rule(ds_page, require_webgpu, x0, y0, w):
    n = 300_007
    x, y = points(n, x0, y0, w, 3)
    if w < 1:
        # A point far below the rest moves the origin, so the offsets need their residuals.
        x[0], y[0] = 0.0, 0.0
    shapes = shapes_over(x0, y0, w)
    # A few ulp of the largest offset: residuals make the kernels exact to about 48 bits.
    tol = max(abs(x0), abs(y0), w) * 2.0**-36
    for shape, (got, _) in zip(shapes, run(ds_page, x, y, shapes), strict=True):
        want = reference(x, y, shape)
        diff = got != want
        far = diff & (boundary_distance(x, y, shape) > tol)
        assert not far.any(), (shape.keys(), np.flatnonzero(far)[:5])
        assert diff.sum() <= 2 + n // 100_000
        assert want.sum() > n // 100


def test_matches_wasm(ds_page, require_webgpu):
    enable_wasm(ds_page)
    n = 200_003
    x, y = points(n, -3.0, 7.0, 2.0, 5)
    for shape, (got, wasm_diff) in zip(
        shapes := shapes_over(-3.0, 7.0, 2.0), run(ds_page, x, y, shapes, wasm=True), strict=True
    ):
        # WASM keeps float32 offsets without residuals, so it differs within that rounding.
        assert wasm_diff <= 5 + n // 20_000, (shape.keys(), wasm_diff)
        assert got.sum() > 0


def test_exact_boundaries(ds_page, require_webgpu):
    """Points on the boundary follow core: boxes and circles inclusive, polygons half-open."""
    gx, gy = np.meshgrid(np.arange(64.0) + 4096, np.arange(64.0) - 512)
    x, y = gx.ravel(), gy.ravel()
    sq = [4100, -500, 4110, -500, 4110, -490, 4100, -490]
    shapes = [{"box": [4100, 4110, -500, -490]}, {"radius": [4120, -480, 5]}, {"polygon": sq}]
    got = [m for m, _ in run(ds_page, x, y, shapes)]
    for shape, m in zip(shapes, got, strict=True):
        assert (m == reference(x, y, shape)).all(), shape
    assert [m.sum() for m in got] == [121, 81, 100]


def test_empty_and_errors(ds_page, require_webgpu):
    res = ds_page.evaluate(
        """async () => {
          const pts = await ds.upload(new Float64Array([0, 1, 2]), new Float64Array([0, 1, 2]),
                                      null, {backend: 'webgpu'});
          const out = {};
          out.flat = (await pts.selectPolygon([0, 1, 2, 1, 1, 1])).count();
          out.none = (await pts.selectPolygon([])).count();
          out.all = (await pts.selectBox(-Infinity, Infinity, -Infinity, Infinity)).count();
          for (const [k, f] of [['odd', () => pts.selectPolygon([0, 1, 2])],
                                ['nan', () => pts.selectPolygon([0, 0, NaN, 1, 1, 0])],
                                ['radius', () => pts.selectRadius(0, 0, -1)]]) {
            try { await f(); out[k] = 'no error'; } catch (e) { out[k] = e.name; }
          }
          pts.destroy();
          return out;
        }"""
    )
    assert res == {
        "flat": 0,
        "none": 0,
        "all": 3,
        "odd": "RangeError",
        "nan": "RangeError",
        "radius": "RangeError",
    }


def test_geometry_and_meter_radius(ds_page, require_webgpu):
    """selectGeometry parses GeoJSON and WKT with WASM and runs the multi-ring polygon kernel;
    meter radii have no kernel and throw."""
    enable_wasm(ds_page)
    n = 100_003
    x, y = points(n, -3.0, 7.0, 2.0, 9)
    shell = [[-3, 7], [-1, 7], [-1, 9], [-3, 9], [-3, 7]]
    hole = [[-2.5, 7.5], [-1.5, 7.5], [-1.5, 8.5], [-2.5, 8.5], [-2.5, 7.5]]
    island = [[-0.9, 7.2], [-0.2, 7.2], [-0.9, 8.8], [-0.9, 7.2]]
    geo = {"type": "MultiPolygon", "coordinates": [[shell, hole], [island]]}
    wkt = (
        "MULTIPOLYGON ("
        + ", ".join(
            "(" + ", ".join("(" + ", ".join(f"{a} {b}" for a, b in ring) + ")" for ring in part) + ")"
            for part in geo["coordinates"]
        )
        + ")"
    )
    rings = [shell, hole, island]
    flat = [v for ring in rings for p in ring for v in p]
    offsets = np.cumsum([0] + [len(r) for r in rings]).tolist()
    cols = {"x": x, "y": y}
    res = evaluate_with_columns(
        ds_page,
        """async ({inputs}) => {
          const get = async (k) => new Float64Array(await (await fetch(`/_cols/${k}`)).arrayBuffer());
          const pts = await ds.upload(await get('x'), await get('y'), null, {backend: 'webgpu'});
          try {
            const out = {backend: pts.backend, sels: []};
            for (const g of inputs) out.sels.push(Array.from((await pts.selectGeometry(g)).toIndices()));
            try { await pts.selectRadiusMeters(-2, 8, 1000); out.meters = 'no error'; } catch (e) { out.meters = e.name; }
            try { await pts.selectGeometry(inputs[0], 'lnglat'); out.degrees = 'no error'; } catch (e) { out.degrees = e.name; }
            return out;
          } finally {
            pts.destroy();
          }
        }""",
        dict(inputs=[geo, wkt]),
        cols,
    )
    assert res["backend"] == "webgpu" and res["meters"] == res["degrees"] == "NotSupportedError"
    want = reference(x, y, {"polygon": flat, "ringOffsets": offsets})
    near = boundary_distance(x, y, {"polygon": flat, "ringOffsets": offsets}) <= 2.0**-30
    assert want.sum() > n // 10
    for indices in res["sels"]:
        got = np.zeros(n, bool)
        got[np.array(indices, dtype=np.int64)] = True
        assert not ((got != want) & ~near).any()


WHERE = """async ({n, preds, queries}) => {
  const get = async (k, T) => new T(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y, v] = [await get('x', Float64Array), await get('y', Float64Array), await get('v', Float32Array)];
  const c = await get('c', Int32Array);
  const pts = await ds.upload(x, y, v, {backend: 'webgpu', categories: c, ncat: 8});
  const wp = await ds.upload(x, y, v, {backend: 'wasm', categories: c, ncat: 8});
  const diff = (a, b) => a.clone().xor(b).count();
  const out = {preds: [], queries: []};
  try {
    for (const [op, args] of preds) {
      const gv = await pts.selectWhere('values', op, args);
      const gc = await pts.selectWhere('categories', op, args);
      out.preds.push({
        op, args,
        values: diff(gv, ds.select(v, op, args)),
        categories: diff(gc, ds.select(c, op, args)),
        wasm: diff(gv, await wp.selectWhere('values', op, args)) + diff(gc, await wp.selectWhere('categories', op, args)),
        count: gv.count() + gc.count(),
      });
    }
    for (const q of queries) {
      const g = await pts.query(q);
      out.queries.push({count: g.count(), wasm: diff(g, await wp.query(q))});
    }
  } finally {
    pts.destroy();
    wp.destroy();
  }
  return {backend: pts.backend, out};
}"""

SPECIAL = np.array(
    [np.nan, -0.0, 0.0, np.inf, -np.inf, 1e-45, -1e-45, 3.4e38, 0.1, 3.0, -3.0, 16777216.0],
    np.float32,
)


def where_columns(n, seed=11):
    rng = np.random.default_rng(seed)
    x, y = points(n, 1.0e6, -2.0e5, 10.0, seed)
    v = (rng.random(n) * 20 - 10).astype(np.float32)
    special = rng.random(n) < 0.15
    v[special] = rng.choice(SPECIAL, special.sum())
    c = rng.integers(-1, 8, n).astype(np.int32)
    c[rng.random(n) < 0.01] = 2**31 - 1
    return x, y, v, c


def where_predicates():
    preds = [
        ["isnan", []],
        ["notnan", []],
        ["in", [0, 3, -1, 16777216, 2**31 - 1]],
        ["in", []],
        ["between", [float("nan"), 1]],
    ]
    for t in [0.0, -0.0, 0.1, -2.5, 1e-50, 3.0, 1e300, float("inf"), float("-inf")]:
        preds += [
            ["gt", [t]],
            ["ge", [t]],
            ["lt", [t]],
            ["le", [t]],
            ["between", [-abs(t), abs(t)]],
        ]
    return preds


def test_where_matches_core_and_wasm(ds_page, require_webgpu):
    """selectWhere is exact on the float32 values and int32 codes the points hold."""
    enable_wasm(ds_page)
    # Past the 2^22-row chunk of the kernels, ending mid-word.
    n = (1 << 22) + 77
    x, y, v, c = where_columns(n)
    lasso = star(1.0e6 + 5, -2.0e5 + 5, 4, 7)
    queries = [
        {"and": [{"polygon": lasso}, {"where": "values", "op": "gt", "args": [2]}]},
        {
            "or": [
                {
                    "and": [
                        {"box": [1.0e6 + 1, 1.0e6 + 3, -2.0e5, -2.0e5 + 10]},
                        {"where": "categories", "op": "in", "args": [1, 4]},
                    ]
                },
                {"not": {"where": "values", "op": "le", "args": [9]}},
            ]
        },
        {
            "and": [
                {"where": "x", "op": "gt", "args": [1.0e6 + 5]},
                {"where": "y", "op": "le", "args": [-2.0e5 + 5]},
            ]
        },
    ]
    res = evaluate_with_columns(
        ds_page,
        WHERE,
        dict(n=n, preds=where_predicates(), queries=queries),
        {"x": x, "y": y, "v": v, "c": c},
    )
    assert res["backend"] == "webgpu"
    for r in res["out"]["preds"]:
        assert (r["values"], r["categories"], r["wasm"]) == (0, 0, 0), r
    assert sum(r["count"] for r in res["out"]["preds"]) > n
    for q, r in zip(queries, res["out"]["queries"], strict=True):
        # Spatial parts differ from WASM only within float32 rounding of a boundary.
        assert r["wasm"] <= 5, (q, r)
        assert r["count"] > 100, (q, r)


def test_where_errors(ds_page, require_webgpu):
    res = ds_page.evaluate(
        """async () => {
          const pts = await ds.upload(new Float64Array([0, 1]), new Float64Array([0, 1]), null,
                                      {backend: 'webgpu', categories: new Int32Array([0, 1]), ncat: 2});
          const out = {};
          for (const [k, f] of [['novalues', () => pts.selectWhere('values', 'gt', [0])],
                                ['column', () => pts.selectWhere('gene', 'gt', [0])],
                                ['op', () => pts.selectWhere('categories', 'eq', [0])],
                                ['xin', () => pts.query({where: 'x', op: 'in', args: [0]})]]) {
            try { await f(); out[k] = 'no error'; } catch (e) { out[k] = e.message; }
          }
          out.empty = (await pts.query({or: []})).count();
          pts.destroy();
          return out;
        }"""
    )
    assert "without values" in res["novalues"]
    assert "unknown column" in res["column"]
    assert "unknown predicate" in res["op"]
    assert "not supported on x" in res["xin"]
    assert res["empty"] == 0
