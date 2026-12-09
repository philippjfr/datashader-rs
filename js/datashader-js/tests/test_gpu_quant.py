"""Quantized coordinates (uploadQuantized) on WebGPU against the WASM backend, which bins the
dequantized offsets with datashader-core, and refined deep-zoom views against a full-precision
WebGPU upload with the same origin."""

import numpy as np
import pytest

from conftest import enable_wasm, enable_worker

pytestmark = pytest.mark.gpu

AGGS = ["count", "sum", "mean", "min", "max", "count_cat", "predominance", "entropy_count"]

RUN = """async ({views, deep, aggs}) => {
  const get = async (k, T) => new T(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y, v] = [await get('x', Float64Array), await get('y', Float64Array), await get('v', Float64Array)];
  const c = await get('c', Int32Array);
  const codes = await get('q', Uint32Array);
  const meta = await get('m', Float64Array);
  const q = {codes, origin: [meta[0], meta[1]], step: [meta[2], meta[3]]};
  const opts = {categories: c, ncat: 5};
  const gq = await ds.uploadQuantized(q, v, {backend: 'webgpu', ...opts});
  const wq = await ds.uploadQuantized(q, v, {backend: 'wasm', ...opts});
  const cq = await ds.uploadQuantized(q, v, {backend: 'cpu', ...opts});
  const kq = await ds.uploadQuantized(q, v, {backend: 'worker', ...opts});
  const full = await ds.upload(x, y, v, {backend: 'webgpu', origin: q.origin, ...opts});
  // What a server's Quantized.tile_rows would send for a set of tiles.
  let fetched = 0;
  const fetchTiles = async (tiles) => {
    fetched += tiles.length;
    const want = new Set(tiles);
    const rows = [];
    for (let i = 0; i < codes.length; i++) {
      const w = codes[i], qx = w & 0xffff, qy = w >>> 16;
      if (qx === 0xffff || qy === 0xffff) continue;
      if (want.has((qy >> 8) * 256 + (qx >> 8))) rows.push(i);
    }
    return {rows, x: rows.map((r) => x[r]), y: rows.map((r) => y[r])};
  };
  // Compared here: the grids are too large to send back whole. Sums and means may differ by
  // the GPU's fixed-point rounding, and the 12-bit entropy of entropy_count by one step (float32
  // on the GPU).
  const diff = (agg, a, b) => {
    const tol = agg === 'sum' || agg === 'mean';
    const slack = agg === 'entropy_count' ? 1 : 0;
    let bad = 0, total = 0;
    for (let i = 0; i < a.length; i++) {
      const [p, r] = [a[i], b[i]];
      if (p === p) total += 1;
      if (p !== p || r !== r) { if ((p !== p) !== (r !== r)) bad++; continue; }
      if (tol ? Math.abs(p - r) > 1e-4 + 1e-5 * Math.abs(r) : Math.abs(p - r) > slack) bad++;
    }
    return {bad, total, len: a.length === b.length};
  };
  const out = [];
  try {
    for (const [xr, yr, w, h] of views) {
      const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
      for (const agg of aggs) {
        const a = await cv.points(gq, null, {agg});
        const b = await cv.points(wq, null, {agg});
        const cc = await cv.points(cq, null, {agg});
        const kk = await cv.points(kq, null, {agg});
        out.push({kind: 'plain', agg, backend: a.backend, ref: diff(agg, a.data, b.data),
                  cpu: diff(agg, a.data, cc.data), worker: diff(agg, a.data, kk.data)});
      }
    }
    const refined = [];
    for (const [xr, yr, w, h] of deep) {
      const needs = ds.quantNeedsRefinement(q, xr, yr, w, h);
      const did = await gq.refineView(xr, yr, w, h, fetchTiles);
      const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
      for (const agg of aggs) {
        const a = await cv.points(gq, null, {agg});
        const b = await cv.points(full, null, {agg});
        out.push({kind: 'refined', agg, needs, did, ref: diff(agg, a.data, b.data)});
      }
      refined.push(gq.refinedTiles.length);
    }
    // A selection mask works on quantized points too.
    const sel = ds.Selection.fromBools(Array.from({length: codes.length}, (_, i) => i % 3 === 0));
    const [xr, yr, w, h] = views[0];
    const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
    gq.refine([], [], [], []);
    const sa = await cv.points(gq, null, {selection: sel});
    const sb = await cv.points(wq, null, {selection: sel});
    out.push({kind: 'selected', agg: 'count', ref: diff('count', sa.data, sb.data)});
    const err = async (f) => { try { await f(); return null; } catch (e) { return `${e.name}: ${e.message}`; } };
    const errors = {
      box: await err(() => gq.selectBox(0, 1, 0, 1)),
      row: await err(() => gq.refine([0], [codes.length], [0], [0])),
      tile: await err(() => gq.refine([65536], [], [], [])),
      step: await err(() => ds.uploadQuantized({...q, step: [0.1, 1]}, null, {backend: 'cpu'})),
    };
    return {out, refined, fetched, errors, live: (await ds.gpuStats()).liveBuffers};
  } finally {
    for (const p of [gq, wq, cq, kq, full]) p.destroy();
  }
}"""


def quantize(x, y):
    """datashader-core's quantize: codes over the finite extent, steps with 8 significant bits."""

    def step(extent):
        s = np.float32(extent / 65534)
        b = s.view(np.uint32)
        if b & 0xFFFF:
            b = np.uint32((b | 0xFFFF) + 1)
        s = b.view(np.float32)
        while float(s) * 65534 < extent:
            s = (s.view(np.uint32) + np.uint32(0x10000)).view(np.float32)
        return float(s)

    def codes(v):
        ok = np.isfinite(v)
        o = float(v[ok].min())
        s = step(float(v[ok].max()) - o)
        q = np.clip(np.round((v - o) / s), 0, 65534)
        return np.where(ok, q, 65535).astype(np.uint32), o, s

    qx, ox, sx = codes(x)
    qy, oy, sy = codes(y)
    missing = (qx == 65535) | (qy == 65535)
    packed = np.where(missing, np.uint32(0xFFFFFFFF), qx | (qy << np.uint32(16)))
    return packed.astype(np.uint32), (ox, oy), (sx, sy)


def columns(n, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(n) % 5
    x = 3.0e5 + k * 7.0 + rng.random(n) * 4.0
    y = -40.0 + k * 2.0 + (rng.random(n) - 0.5) * 4.0
    x[::101] = np.nan
    v = rng.uniform(-20, 50, n).astype(np.float32).astype(np.float64)
    v[::37] = np.nan
    c = rng.integers(-1, 6, n).astype(np.int32)
    return x, y, v, c


def test_quantized_webgpu_matches_wasm_and_refines_exactly(ds_page, require_webgpu):
    enable_wasm(ds_page)
    enable_worker(ds_page)
    x, y, v, c = columns(200_003, 5)
    codes, (ox, oy), (sx, sy) = quantize(x, y)
    cols = {
        "x": x,
        "y": y,
        "v": v,
        "c": c,
        "q": codes,
        "m": np.array([ox, oy, sx, sy]),
    }
    cols = {k: np.ascontiguousarray(a).tobytes() for k, a in cols.items()}
    ds_page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    views = [
        [[ox, ox + 36.0], [oy, oy + 16.0], 300, 200],
        [[ox + 7.1, ox + 7.6], [oy + 2.0, oy + 2.3], 64, 48],
    ]
    deep = [
        [[ox + 9.0, ox + 9.2], [oy + 4.0, oy + 4.1], 120, 80],
        [[ox + 16.0, ox + 16.5], [oy + 6.0, oy + 6.25], 600, 400],
        # Bins narrow enough for the offsets that the kernels read the residuals.
        [[ox + 30.0, ox + 30.2], [oy + 10.0, oy + 10.2], 64, 64],
    ]
    try:
        res = ds_page.evaluate(RUN, dict(views=views, deep=deep, aggs=AGGS))
    finally:
        ds_page.unroute("**/_cols/*")
    assert ds_page.errors == []
    assert len(res["out"]) == (len(views) + len(deep)) * len(AGGS) + 1
    for r in res["out"]:
        what = f"{r['kind']} {r['agg']}"
        for name in ("ref", "cpu", "worker"):
            if name in r:
                d = r[name]
                assert d["len"] and d["bad"] == 0, f"{what} vs {name}: {d}"
                assert d["total"] > 0, f"{what} vs {name}: empty"
        if r["kind"] == "refined":
            assert r["needs"], what
    # Every deep view fetches its tiles once; later views only fetch what they add.
    assert res["refined"][0] > 0 and res["refined"][-1] > res["refined"][0]
    assert res["fetched"] == res["refined"][-1]
    errors = res["errors"]
    assert errors["box"].startswith("NotSupportedError")
    assert "row" in errors["row"] and "tile" in errors["tile"] and "step" in errors["step"]


REFINE_STATE = """async ({deep}) => {
  const get = async (k, T) => new T(await (await fetch(`/_cols/${k}`)).arrayBuffer());
  const [x, y, v] = [await get('x', Float64Array), await get('y', Float64Array), await get('v', Float64Array)];
  const c = await get('c', Int32Array);
  const codes = await get('q', Uint32Array);
  const meta = await get('m', Float64Array);
  const q = {codes, origin: [meta[0], meta[1]], step: [meta[2], meta[3]]};
  const opts = {categories: c, ncat: 5};
  const full = await ds.upload(x, y, v, {backend: 'webgpu', origin: q.origin, ...opts});
  const fetchTiles = async (tiles) => {
    const want = new Set(tiles);
    const rows = [];
    for (let i = 0; i < codes.length; i++) {
      const w = codes[i], qx = w & 0xffff, qy = w >>> 16;
      if (qx === 0xffff || qy === 0xffff) continue;
      if (want.has((qy >> 8) * 256 + (qx >> 8))) rows.push(i);
    }
    await new Promise((r) => setTimeout(r, 20));  // let a second call start meanwhile
    return {rows, x: rows.map((r) => x[r]), y: rows.map((r) => y[r])};
  };
  const sum = (a) => a.reduce((s, t) => s + (t === t ? t : 0), 0);
  const [xr, yr, w, h] = deep;
  const cv = new ds.Canvas({width: w, height: h, xRange: xr, yRange: yr});
  const ref = sum((await cv.points(full, null, {agg: 'count'})).data);
  const res = {ref};
  // A selection mask applies to the refined rows too.
  const sel = ds.Selection.fromBools(Array.from({length: codes.length}, (_, i) => i % 3 === 0));
  const a = await ds.uploadQuantized(q, v, {backend: 'webgpu', ...opts});
  await a.refineView(xr, yr, w, h, fetchTiles);
  const sa = (await cv.points(a, null, {selection: sel})).data;
  const sb = (await cv.points(full, null, {selection: sel})).data;
  res.selBad = sa.reduce((n, t, i) => n + (t !== sb[i] ? 1 : 0), 0);
  res.selTotal = sum(sb);
  // Overlapping refineView calls (pan events) must not bin the same rows twice.
  const b = await ds.uploadQuantized(q, v, {backend: 'webgpu', ...opts});
  await Promise.all([b.refineView(xr, yr, w, h, fetchTiles), b.refineView(xr, yr, w, h, fetchTiles)]);
  res.concurrent = sum((await cv.points(b, null, {agg: 'count'})).data);
  // refineView keeps the rows of an earlier refine().
  const d = await ds.uploadQuantized(q, v, {backend: 'webgpu', ...opts});
  const tiles = ds.quantVisibleTiles(q, xr, yr);
  const got = await fetchTiles(tiles);
  d.refine(tiles, got.rows, got.x, got.y);
  const xr2 = [xr[0] + 3.0, xr[1] + 3.0];
  await d.refineView(xr2, yr, w, h, fetchTiles);
  res.direct = sum((await cv.points(d, null, {agg: 'count'})).data);
  for (const p of [full, a, b, d]) p.destroy();
  return res;
}"""


def test_refinement_keeps_rows_across_calls(ds_page, require_webgpu):
    x, y, v, c = columns(200_003, 5)
    codes, (ox, oy), (sx, sy) = quantize(x, y)
    cols = {"x": x, "y": y, "v": v, "c": c, "q": codes, "m": np.array([ox, oy, sx, sy])}
    cols = {k: np.ascontiguousarray(a).tobytes() for k, a in cols.items()}
    ds_page.route("**/_cols/*", lambda route: route.fulfill(body=cols[route.request.url[-1]]))
    try:
        res = ds_page.evaluate(
            REFINE_STATE, dict(deep=[[ox + 9.0, ox + 9.2], [oy + 4.0, oy + 4.1], 120, 80])
        )
    finally:
        ds_page.unroute("**/_cols/*")
    assert ds_page.errors == []
    assert res["ref"] > 0
    assert res["selBad"] == 0 and res["selTotal"] > 0
    assert res["concurrent"] == res["ref"]
    assert res["direct"] == res["ref"]
