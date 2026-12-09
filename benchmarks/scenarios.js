// In-page scenarios for benchmarks/targets.py. Every scenario uses the public datashader.js API
// (and the public datashader-wasm Points methods for selection), so internal rewrites of the
// backends do not break the harness. Each returns plain JSON for the runner.

const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
const pct = (a, q) => a.slice().sort((p, r) => p - r)[Math.min(a.length - 1, Math.floor(q * a.length))];

async function column(base, name, n, Ctor) {
  const res = await fetch(`${base}/_data/${name}?n=${n}`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`fetching ${name}: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  if (buf.byteLength !== n * Ctor.BYTES_PER_ELEMENT) {
    throw new Error(`${name}: expected ${n * Ctor.BYTES_PER_ELEMENT} bytes, got ${buf.byteLength}`);
  }
  return new Ctor(buf);
}

/** Loads datashader.js (and the WASM and worker backends) as window.ds. */
export async function init({ workers = null } = {}) {
  const ds = await import('/src/datashader.js');
  await import('/src/wasm.js');
  const { registerWorkerBackend } = await import('/src/worker.js');
  if (workers) registerWorkerBackend({ workers });
  window.ds = ds;
  return { backends: ds.backends() };
}

/**
 * Tracks the longest stretch the main thread went without running a timer: what an app
 * would see as a frozen page. `stop()` resolves to it in ms once a final tick has run.
 */
function stallMeter() {
  let last = performance.now();
  let gap = 0;
  let on = true;
  const tick = () => {
    const t = performance.now();
    gap = Math.max(gap, t - last);
    last = t;
    if (on) setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
  return {
    async stop() {
      await new Promise((r) => setTimeout(r, 10));
      on = false;
      return gap;
    },
  };
}

/** Fetches the columns into window.cols (untimed, used by every scenario except load). */
export async function fetchColumns({ n, ncat, quant = null }) {
  const t0 = performance.now();
  const [x, y, c, q] = await Promise.all([
    column('', 'x_f32', n, Float32Array),
    column('', 'y_f32', n, Float32Array),
    column('', 'cat_u8', n, Uint8Array),
    quant ? column('', 'xy_q', n, Uint32Array) : null,
  ]);
  window.cols = { x, y, c, ncat, quant: q && { codes: q, ...quant } };
  return { fetch_ms: performance.now() - t0 };
}

async function uploadCols(backend, quantized = false) {
  const { x, y, c, ncat, quant } = window.cols;
  if (quantized) return window.ds.uploadQuantized(quant, null, { backend, categories: c, ncat });
  return window.ds.upload(x, y, null, { backend, categories: c, ncat });
}

/**
 * One rendered frame: aggregate the view and put pixels on a visible canvas. WebGPU keeps the
 * aggregate on the device and shades straight onto a WebGPU canvas (resolves once the GPU is
 * done); the CPU backends read back, shade on the CPU and draw with putImageData.
 */
async function frame(ds, pts, backend, view, target, agg, selection = null, shading = 'mix', colorKey = null) {
  const cv = new ds.Canvas(view);
  const t0 = performance.now();
  const a = await cv.points(pts, null, { agg, keepOnGpu: backend === 'webgpu', ...selection, ...(colorKey && { colorKey }) });
  const t1 = performance.now();
  // A split draws the selection over a dimmed base.
  const split = selection?.selectionMode === 'split';
  const opts = split ? { colorKey: ['#3a3a3a', '#ff7f0e'] } : { cmap: 'fire', how: 'eq_hist', shading, ...(colorKey && { colorKey }) };
  if (backend === 'webgpu') {
    await ds.shadeToCanvas(a, target.gpu, opts);
  } else {
    const cat = (agg === 'count_cat' || agg === 'color_sum') && !split;
    const img = ds.shade(a, cat ? { shading, ...(colorKey && { colorKey }) } : opts);
    target.ctx2d.canvas.width = view.width;
    target.ctx2d.canvas.height = view.height;
    target.ctx2d.putImageData(img, 0, 0);
  }
  const t2 = performance.now();
  return { agg: a, agg_ms: t1 - t0, frame_ms: t2 - t0 };
}

function targets() {
  const mk = () => {
    const c = document.createElement('canvas');
    document.body.appendChild(c);
    return c;
  };
  return { gpu: mk(), ctx2d: mk().getContext('2d') };
}

/** A pan then a zoom in and back out, `frames` views in all, starting from the full extent. */
function path(extent, frames) {
  const [x0, x1, y0, y1] = extent;
  const w = x1 - x0;
  const h = y1 - y0;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  const views = [];
  for (let i = 0; i < frames; i++) {
    const t = i / Math.max(1, frames - 1);
    // First half: pan right by a quarter of the width. Second half: zoom in 4x and back out.
    const pan = Math.min(t, 0.5) * 2 * 0.25 * w;
    const zoom = t <= 0.5 ? 1 : 1 + 3 * Math.sin((t - 0.5) * 2 * Math.PI);
    const hw = w / 2 / Math.max(zoom, 1);
    const hh = h / 2 / Math.max(zoom, 1);
    views.push([cx + pan - hw, cx + pan + hw, cy - hh, cy + hh]);
  }
  return views;
}

/**
 * Pan/zoom re-aggregation: a scripted path of `frames` views over resident points, each a full
 * frame (aggregate + shade + draw). The first view is also checked: its count total must
 * equal `expectedTotal` (computed by the runner with numpy).
 */
export async function panZoom({ backend, width, height, extent, frames, warmup, agg, quantized = false, shading = 'mix' }) {
  const ds = window.ds;
  const pts = await uploadCols(backend, quantized);
  const tgt = targets();
  try {
    const views = path(extent, frames);
    const at = (v) => ({ width, height, xRange: [v[0], v[1]], yRange: [v[2], v[3]] });
    let total = 0;
    {
      const cv = new ds.Canvas(at(views[0]));
      const a = await cv.points(pts, null, { agg: 'count' });
      for (const q of a.data) total += q;
      a.destroy?.();
    }
    for (let i = 0; i < warmup; i++) (await frame(ds, pts, backend, at(views[i % views.length]), tgt, agg, null, shading)).agg.destroy?.();
    const aggMs = [];
    const frameMs = [];
    const stall = stallMeter();
    const t0 = performance.now();
    for (const v of views) {
      const f = await frame(ds, pts, backend, at(v), tgt, agg, null, shading);
      aggMs.push(f.agg_ms);
      frameMs.push(f.frame_ms);
      f.agg.destroy?.();
      // Yield to the event loop like an animation frame would, without waiting for vsync.
      await new Promise((r) => setTimeout(r, 0));
    }
    const wall = performance.now() - t0;
    const mainStall = await stall.stop();
    return {
      frames,
      main_stall_ms: mainStall,
      frame_ms_median: med(frameMs),
      frame_ms_p95: pct(frameMs, 0.95),
      agg_ms_median: med(aggMs),
      fps_median: 1000 / med(frameMs),
      fps_sustained: (1000 * frames) / wall,
      first_view_count: total,
    };
  } finally {
    pts.destroy();
  }
}

/**
 * count_cat drawn with the default colour mixing, from the per-category counts (agg
 * 'count_cat', `ncat` words per pixel) and from colour sums ('color_sum', 4 words): for each, the
 * full-extent frame (aggregate + shade + draw), the aggregate's size, a recolour (a new colour key:
 * the counts re-shade, the sums aggregate again) and a hover (one cell's per-category counts:
 * read from the counts, counted from the points for the sums). An aggregate over the memory
 * limit is reported as an error, as an app would see it.
 */
export async function colourSums({ backend, width, height, extent, frames, warmup, hovers }) {
  const ds = window.ds;
  const pts = await uploadCols(backend);
  const tgt = targets();
  const { ncat } = window.cols;
  const view = { width, height, xRange: [extent[0], extent[1]], yRange: [extent[2], extent[3]] };
  const key = (shift) => Array.from({ length: ncat }, (_, i) => {
    const h = ((i * 360) / ncat + shift) % 360;
    return [Math.round(128 + 127 * Math.cos((h * Math.PI) / 180)), Math.round(128 + 127 * Math.sin((h * Math.PI) / 180)), (i * 37) % 256];
  });
  const out = { ncat, width, height };
  try {
    // Hover over the densest cells, where the counts are worth reading.
    const counts = await (await new ds.Canvas(view).points(pts, null, { agg: 'count' })).read();
    const cells = Array.from(counts.keys())
      .sort((p, q) => counts[q] - counts[p])
      .slice(0, hovers)
      .map((i) => [i % width, Math.floor(i / width)]);
    for (const agg of ['count_cat', 'color_sum']) {
      const r = {};
      out[agg] = r;
      try {
        for (let i = 0; i < warmup; i++) (await frame(ds, pts, backend, view, tgt, agg, null, 'mix', key(0))).agg.destroy?.();
        const frameMs = [];
        const aggMs = [];
        for (let i = 0; i < frames; i++) {
          const f = await frame(ds, pts, backend, view, tgt, agg, null, 'mix', key(0));
          frameMs.push(f.frame_ms);
          aggMs.push(f.agg_ms);
          f.agg.destroy?.();
        }
        r.frame_ms_median = med(frameMs);
        r.agg_ms_median = med(aggMs);
        r.aggregate_mb = (width * height * (agg === 'color_sum' ? ds.COLOR_SUM_PLANES : ncat) * 4) / 2 ** 20;
        // Recolour: what a colour key change costs on top of what is kept.
        const kept = await new ds.Canvas(view).points(pts, null, { agg, keepOnGpu: backend === 'webgpu', colorKey: key(0) });
        const recolour = [];
        for (let i = 1; i <= frames; i++) {
          const t0 = performance.now();
          if (agg === 'color_sum') (await frame(ds, pts, backend, view, tgt, agg, null, 'mix', key(i * 7))).agg.destroy?.();
          else if (backend === 'webgpu') await ds.shadeToCanvas(kept, tgt.gpu, { colorKey: key(i * 7) });
          else tgt.ctx2d.putImageData(ds.shade(kept, { colorKey: key(i * 7) }), 0, 0);
          recolour.push(performance.now() - t0);
        }
        r.recolour_ms_median = med(recolour);
        // Hover, one cell at a time.
        const hoverMs = [];
        let checked = 0;
        for (const [col, row] of cells) {
          const t0 = performance.now();
          const counts = await kept.readCell(col, row);
          hoverMs.push(performance.now() - t0);
          if (counts.length !== ncat) throw new Error(`readCell gave ${counts.length} counts`);
          checked += counts.reduce((p, q) => p + q, 0);
        }
        r.hover_ms_median = med(hoverMs);
        r.hover_ms_max = Math.max(...hoverMs);
        r.hover_points = checked;
        kept.destroy?.();
      } catch (e) {
        r.error = String(e.message ?? e).split('\n')[0];
      }
    }
    out.sums_frame_ms = out.color_sum.frame_ms_median ?? null;
    return out;
  } finally {
    pts.destroy();
  }
}

/**
 * count_cat drawn with the predominance and entropy shadings, from the per-category counts
 * (agg 'count_cat', `ncat` words per pixel) and from the summaries built one category at a time
 * ('predominance' and 'entropy_count'): for each, the first frame (for the summaries it groups
 * the rows by category once), the full-extent frame (aggregate + shade + draw), the bytes per
 * pixel held while aggregating and a hover (one cell's per-category counts: read from the
 * counts, counted from the points for the summaries). An aggregate over the memory limit is
 * reported as an error, as an app would see it.
 */
export async function summaries({ backend, width, height, extent, frames, warmup, hovers }) {
  const ds = window.ds;
  const pts = await uploadCols(backend);
  const tgt = targets();
  const { ncat } = window.cols;
  const view = { width, height, xRange: [extent[0], extent[1]], yRange: [extent[2], extent[3]] };
  const out = { ncat, width, height };
  try {
    const counts = await (await new ds.Canvas(view).points(pts, null, { agg: 'count' })).read();
    const cells = Array.from(counts.keys())
      .sort((p, q) => counts[q] - counts[p])
      .slice(0, hovers)
      .map((i) => [i % width, Math.floor(i / width)]);
    for (const [shading, summary] of [['predominance', 'predominance'], ['entropy', 'entropy_count']]) {
      for (const agg of [summary, 'count_cat']) {
        const r = {};
        out[`${shading}:${agg}`] = r;
        try {
          let t0 = performance.now();
          (await frame(ds, pts, backend, view, tgt, agg, null, shading)).agg.destroy?.();
          r.first_frame_ms = performance.now() - t0;
          for (let i = 1; i < warmup; i++) (await frame(ds, pts, backend, view, tgt, agg, null, shading)).agg.destroy?.();
          const frameMs = [];
          const aggMs = [];
          for (let i = 0; i < frames; i++) {
            const f = await frame(ds, pts, backend, view, tgt, agg, null, shading);
            frameMs.push(f.frame_ms);
            aggMs.push(f.agg_ms);
            f.agg.destroy?.();
          }
          r.frame_ms_median = med(frameMs);
          r.agg_ms_median = med(aggMs);
          const words = agg === 'count_cat' ? ncat : ds.SUMMARY_WORKING_WORDS[agg];
          r.aggregate_mb = (width * height * words * 4) / 2 ** 20;
          const kept = await new ds.Canvas(view).points(pts, null, { agg, keepOnGpu: backend === 'webgpu' });
          const hoverMs = [];
          let checked = 0;
          for (const [col, row] of cells) {
            t0 = performance.now();
            const c = await kept.readCell(col, row);
            hoverMs.push(performance.now() - t0);
            if (c.length !== ncat) throw new Error(`readCell gave ${c.length} counts`);
            checked += c.reduce((p, q) => p + q, 0);
          }
          r.hover_ms_median = med(hoverMs);
          r.hover_points = checked;
          kept.destroy?.();
        } catch (e) {
          r.error = String(e.message ?? e).split('\n')[0];
        }
      }
    }
    out.summary_frame_ms = out['predominance:predominance'].frame_ms_median ?? null;
    return out;
  } finally {
    pts.destroy();
  }
}

/**
 * Lasso over resident points: the bitmask of the rows inside `polygon` (interleaved data
 * coordinates). On WASM the spatial index is built once per dataset, so its build is timed on its
 * own and every lasso after it reuses it. WebGPU tests every resident point in one compute pass
 * and reads the bitmask back; the first lasso (pipeline compilation) is reported on its own.
 * Also times turning the bitmask into the wire format.
 */
export async function lasso({ backend, polygon, repeats }) {
  const ds = window.ds;
  if (backend === 'cpu') throw new Error(`no lasso selection on ${backend}`);
  const pts = await uploadCols(backend);
  try {
    const n = pts.n;
    const coords = Float64Array.from(polygon);
    const out = {};
    let run;
    if (backend === 'wasm') {
      // WasmPoints.wasm is the datashader-wasm Points; buildIndex and selectPolygon are public.
      const wp = pts.wasm;
      const t = performance.now();
      wp.buildIndex();
      out.index_build_ms = performance.now() - t;
      out.index_bytes = wp.indexByteLength;
      run = async () => ds.Selection.fromWords(n, wp.selectPolygon(coords).subarray(0, 2 * Math.ceil(n / 64)));
    } else {
      run = () => pts.selectPolygon(coords);
      const t = performance.now();
      await run();
      out.first_lasso_ms = performance.now() - t;
    }
    let sel = null;
    const times = [];
    for (let i = 0; i < repeats; i++) {
      const t = performance.now();
      sel = await run();
      times.push(performance.now() - t);
    }
    const enc = [];
    let bytes = null;
    for (let i = 0; i < 3; i++) {
      const t = performance.now();
      bytes = sel.encode();
      enc.push(performance.now() - t);
    }
    return {
      ...out,
      lasso_ms_median: med(times),
      lasso_ms_max: Math.max(...times),
      selected: sel.count(),
      encode_ms_median: med(enc),
      encoded_bytes: bytes.byteLength,
      bitmask_bytes: 8 * Math.ceil(n / 64),
    };
  } finally {
    pts.destroy();
  }
}

/**
 * Selection redraw: a lasso and the frame that shows it, the selected rows over a dimmed base
 * (selectionMode 'split', one two-category count of every row). The points stay resident; only
 * the bitmask changes between frames. Also times the aggregate alone, plain, split and
 * selected-only, so the cost of the mask is visible next to an unmasked frame.
 */
export async function selectionRender({ backend, width, height, extent, polygon, repeats }) {
  const ds = window.ds;
  if (backend === 'cpu') throw new Error(`no selection on ${backend}`);
  const pts = await uploadCols(backend);
  const tgt = targets();
  try {
    const n = pts.n;
    const view = { width, height, xRange: [extent[0], extent[1]], yRange: [extent[2], extent[3]] };
    const coords = Float64Array.from(polygon);
    let lassoOf;
    if (backend === 'wasm') {
      const wp = pts.wasm;
      wp.buildIndex();
      lassoOf = async () => ds.Selection.fromWords(n, wp.selectPolygon(coords).subarray(0, 2 * Math.ceil(n / 64)));
    } else {
      lassoOf = () => pts.selectPolygon(coords);
    }
    const sel = await lassoOf();
    const split = { selection: sel, selectionMode: 'split' };
    const only = { selection: sel, selectionMode: 'selected' };
    for (let i = 0; i < 3; i++) {
      (await frame(ds, pts, backend, view, tgt, 'count')).agg.destroy?.();
      (await frame(ds, pts, backend, view, tgt, 'count', split)).agg.destroy?.();
    }
    const t = { plain: [], split: [], selected: [], splitFrame: [], redraw: [] };
    for (let i = 0; i < repeats; i++) {
      for (const [k, s] of [['plain', null], ['split', split], ['selected', only]]) {
        const f = await frame(ds, pts, backend, view, tgt, 'count', s);
        t[k].push(f.agg_ms);
        if (k === 'split') t.splitFrame.push(f.frame_ms);
        f.agg.destroy?.();
      }
      const t0 = performance.now();
      const s = await lassoOf();
      const f = await frame(ds, pts, backend, view, tgt, 'count', { selection: s, selectionMode: 'split' });
      t.redraw.push(performance.now() - t0);
      f.agg.destroy?.();
      await new Promise((r) => setTimeout(r, 0));
    }
    const cv = new ds.Canvas(view);
    const counts = (await cv.points(pts, null, split)).data;
    let off = 0;
    let on = 0;
    for (let c = 0; c < counts.length; c += 2) {
      off += counts[c];
      on += counts[c + 1];
    }
    return {
      redraw_ms_median: med(t.redraw),
      redraw_ms_max: Math.max(...t.redraw),
      split_frame_ms_median: med(t.splitFrame),
      plain_agg_ms_median: med(t.plain),
      split_agg_ms_median: med(t.split),
      selected_agg_ms_median: med(t.selected),
      selected: sel.count(),
      split_selected: on,
      split_total: on + off,
    };
  } finally {
    pts.destroy();
  }
}

/**
 * Predicate selection over resident points: the rows whose category is in `codes`, alone and
 * combined with the lasso as one query. Every leaf runs where the points are (WebGPU: the
 * where.wgsl pass and the lasso pass; WASM: datashader-core on the stored columns) and the
 * bitmasks combine on the CPU. Both first calls (pipeline compilation, index build) are
 * reported on their own.
 */
export async function predicate({ backend, polygon, codes, repeats }) {
  if (backend === 'cpu') throw new Error(`no predicate selection on ${backend}`);
  const pts = await uploadCols(backend);
  try {
    const where = { where: 'categories', op: 'in', args: codes };
    const query = { and: [{ polygon: Float64Array.from(polygon) }, where] };
    const out = {};
    const timed = async (f, key) => {
      let t = performance.now();
      let sel = await f();
      out[`first_${key}_ms`] = performance.now() - t;
      const times = [];
      for (let i = 0; i < repeats; i++) {
        t = performance.now();
        sel = await f();
        times.push(performance.now() - t);
      }
      out[`${key}_ms_median`] = med(times);
      out[`${key}_ms_max`] = Math.max(...times);
      out[`${key}_selected`] = sel.count();
    };
    await timed(() => pts.selectWhere('categories', 'in', codes), 'predicate');
    await timed(() => pts.query(query), 'query');
    return out;
  } finally {
    pts.destroy();
  }
}

/**
 * Load: fetch x, y and the category column (the runner throttles the page's network), upload
 * and draw the first count_cat frame. Timed from before the first request.
 */
export async function load({ backend, n, ncat, width, height, extent, quant = null }) {
  const ds = window.ds;
  const t0 = performance.now();
  // Quantized: one u32 of codes a point instead of two float32 coordinates.
  const [x, y, c] = await Promise.all(
    quant
      ? [column('', 'xy_q', n, Uint32Array), null, column('', 'cat_u8', n, Uint8Array)]
      : [column('', 'x_f32', n, Float32Array), column('', 'y_f32', n, Float32Array), column('', 'cat_u8', n, Uint8Array)],
  );
  const t1 = performance.now();
  const stall = stallMeter();
  const pts = quant
    ? await ds.uploadQuantized({ codes: x, ...quant }, null, { backend, categories: c, ncat })
    : await ds.upload(x, y, null, { backend, categories: c, ncat });
  const t2 = performance.now();
  try {
    const view = { width, height, xRange: [extent[0], extent[1]], yRange: [extent[2], extent[3]] };
    const f = await frame(ds, pts, backend, view, targets(), 'count_cat');
    f.agg.destroy?.();
    const t3 = performance.now();
    return {
      main_stall_ms: await stall.stop(),
      total_ms: t3 - t0,
      fetch_ms: t1 - t0,
      upload_ms: t2 - t1,
      first_frame_ms: t3 - t2,
      bytes: x.byteLength + (y?.byteLength ?? 0) + c.byteLength,
    };
  } finally {
    pts.destroy();
  }
}
