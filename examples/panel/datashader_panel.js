// Panel JSComponent frontend. datashader-wasm.min.mjs is imported by datashader_panel.py, so
// Canvas, upload, shade, shadeToCanvas and gpuInfo are in scope.

export function render({ model, el }) {
  const root = document.createElement('div');
  root.style.cssText = 'position:relative;width:100%;line-height:0;display:flex;justify-content:center;';
  // A canvas keeps the first context type it is given, so the 2d (CPU shade) and webgpu
  // (GPU shade) paths each get their own element and only the active one is displayed.
  const CANVAS_CSS = 'width:auto;height:auto;max-width:100%;max-height:calc(100vh - 110px);display:block;cursor:grab;touch-action:none;image-rendering:pixelated;background:#fff;';
  const canvas2d = document.createElement('canvas');
  const canvasGpu = document.createElement('canvas');
  for (const c of [canvas2d, canvasGpu]) {
    c.className = 'ds-canvas';
    c.style.cssText = CANVAS_CSS;
    root.appendChild(c);
  }
  canvasGpu.style.display = 'none';
  // Interaction and test hooks always address the visible canvas.
  let canvas = canvas2d;
  function showCanvas(c) {
    if (canvas === c) return;
    canvas.style.display = 'none';
    c.style.display = 'block';
    c.dataset.rendered = canvas.dataset.rendered || '0';
    canvas = c;
    if (window.__ds) window.__ds.canvas = c;
    bindInteraction(c);
  }
  el.appendChild(root);

  const state = { pts: null, uploadKey: null, busy: false, pending: false, destroyed: false };
  // Device-loss recovery: a loss drops the resident GPU points; the next draw re-uploads them
  // from the arrays the model still holds. More than MAX_LOSSES within LOSS_WINDOW_MS means the
  // GPU is unstable, so the component stays on the best non-GPU backend (WASM when registered,
  // else the JS CPU loop) for the rest of the session.
  const MAX_LOSSES = 3;
  const LOSS_WINDOW_MS = 10_000;
  const recovery = { losses: [], fallback: null, note: '', lastReason: '' };
  const effectiveBackend = () => recovery.fallback ?? model.backend;
  let syncTimer = null;
  // Range drives rendering; model.x_range/y_range are only written back after a debounce.
  let xRange = [...model.x_range];
  let yRange = [...model.y_range];

  function currentData() {
    return {
      x: model.x,
      y: model.y,
      values: model.values && model.values.length ? model.values : null,
      categories: model.categories && model.categories.length ? model.categories : null,
    };
  }

  async function ensureUploaded() {
    const key = `${model.data_version}|${effectiveBackend()}`;
    if (state.pts && state.pts.ctx?.lost) {
      // Resident buffers died with the device; they are not destroyed (the device is gone).
      state.pts = null;
      state.uploadKey = null;
    }
    if (state.uploadKey === key && state.pts) return 0;
    const { x, y, values, categories } = currentData();
    if (!x || !x.length) {
      state.pts?.destroy();
      state.pts = null;
      state.uploadKey = key;
      return 0;
    }
    const t0 = performance.now();
    state.pts?.destroy();
    state.pts = await upload(x, y, values, {
      backend: effectiveBackend(),
      categories,
      ncat: model.category_names.length,
    });
    state.uploadKey = key;
    return performance.now() - t0;
  }

  async function draw() {
    if (state.busy) {
      state.pending = true;
      return;
    }
    state.busy = true;
    try {
      do {
        state.pending = false;
        await drawOnce();
      } while (state.pending && !state.destroyed);
    } finally {
      state.busy = false;
    }
  }

  function spreadOpts() {
    if (model.spread === 'none') return null;
    const common = { shape: model.spread_shape, how: model.spread_how };
    return model.spread === 'spread'
      ? { mode: 'spread', px: model.spread_px, ...common }
      : { mode: 'dynspread', threshold: model.dynspread_threshold, maxPx: model.dynspread_max_px, ...common };
  }

  async function drawOnce() {
    const width = model.canvas_width;
    const height = model.canvas_height;
    try {
      const upload_ms = await ensureUploaded();
      if (!state.pts) {
        showCanvas(canvas2d);
        if (canvas2d.width !== width || canvas2d.height !== height) {
          canvas2d.width = width;
          canvas2d.height = height;
        }
        canvas2d.getContext('2d').clearRect(0, 0, width, height);
        model.status = 'no data';
        return;
      }
      const agg = model.agg;
      // Python updates agg and the data in separate steps, so the browser can briefly see an
      // aggregation its data cannot serve. That is not an error: the matching update follows
      // and triggers the next draw.
      const needs = agg === 'count_cat' ? state.pts.hasCats : agg === 'count' || state.pts.hasValues;
      if (!needs) {
        model.status = `waiting for ${agg === 'count_cat' ? 'categories' : 'values'} for '${agg}'`;
        return;
      }
      const cv = new Canvas({ width, height, xRange, yRange, backend: effectiveBackend() });
      const shadeOpts = {
        cmap: model.cmap,
        how: model.how,
        background: model.background || null,
        colorKey: model.color_key.length ? model.color_key : null,
        categoryNames: model.category_names,
        spread: spreadOpts(),
      };
      const gpu = state.pts.backend === 'webgpu';
      // WebGPU: the aggregate stays in a device buffer and is shaded straight onto the
      // canvas, so nothing is read back per frame. CPU: typed array, shade(), putImageData.
      // A render in flight coalesces newer view changes: draw() keeps only the latest request.
      const a = await cv.points(state.pts, null, { agg, keepOnGpu: gpu });
      let shade_ms;
      let shade_gpu_ms = null;
      let spreadPx = null;
      if (gpu) {
        showCanvas(canvasGpu);
        const r = await shadeToCanvas(a, canvasGpu, shadeOpts);
        ({ shade_ms, gpu_ms: shade_gpu_ms } = r);
        // dynspread picks px on the device; reading the 4-byte choice is the only mapping it adds.
        if (r.dynamic) spreadPx = await readSpreadPx(a.gpu.ctx);
        a.destroy();
      } else {
        showCanvas(canvas2d);
        if (canvas2d.width !== width || canvas2d.height !== height) {
          canvas2d.width = width;
          canvas2d.height = height;
        }
        const t1 = performance.now();
        const res = shadeWithInfo(a, shadeOpts);
        shade_ms = performance.now() - t1;
        canvas2d.getContext('2d').putImageData(res.image, 0, 0);
        spreadPx = res.px;
      }
      window.__dsLast = { agg, xRange: a.xRange, yRange: a.yRange, dropped: a.dropped };
      const used = state.pts.backend;
      const parts = [
        `backend ${used}`,
        `${state.pts.n.toLocaleString()} points`,
        `aggregate ${a.timings.aggregate_ms.toFixed(1)} ms`,
        `shade ${shade_ms.toFixed(1)} ms${shade_gpu_ms == null ? '' : ` (gpu ${shade_gpu_ms.toFixed(2)})`}`,
      ];
      if (spreadPx !== null && model.spread !== 'none') parts.push(`spread px ${spreadPx}`);
      if (upload_ms) parts.push(`upload ${upload_ms.toFixed(0)} ms`);
      if (a.dropped) parts.push(`${a.dropped} dropped updates`);
      if (recovery.note) parts.push(recovery.note);
      model.status = parts.join(' | ');
      model.used_backend = used;
      if (spreadPx !== null) model.spread_px_used = spreadPx;
      model.timings = {
        aggregate_ms: a.timings.aggregate_ms,
        shade_ms,
        shade_gpu_ms,
        upload_ms,
        n: state.pts.n,
        backend: used,
      };
      canvas.dataset.rendered = String(Number(canvas.dataset.rendered || 0) + 1);
    } catch (e) {
      if (e instanceof DeviceLostError) {
        handleLoss(e.reason, e.message, e.generation);
        return;
      }
      console.error(e);
      model.status = `error: ${e.message}`;
    }
  }

  // Called from a failed frame or from the shared device's loss listener. Both may fire for
  // the same loss, so losses are keyed by the context generation to be counted once.
  let lastLossGeneration = -1;
  function handleLoss(reason, message, generation = null) {
    if (state.destroyed) return;
    const gen = generation ?? -2;
    if (gen === lastLossGeneration) {
      state.pending = true;
      return;
    }
    lastLossGeneration = gen;
    recovery.lastReason = reason;
    const now = performance.now();
    recovery.losses = recovery.losses.filter((t) => now - t < LOSS_WINDOW_MS);
    recovery.losses.push(now);
    // Anything resident on the old device is unusable; drop it without touching the device.
    state.pts = null;
    state.uploadKey = null;
    if (recovery.losses.length > MAX_LOSSES) {
      // Off the GPU at once; fallbackBackend() then upgrades to WASM when it is registered.
      recovery.fallback = 'cpu';
      recovery.note = `WebGPU device lost (reason: ${reason}), switched to CPU`;
      fallbackBackend().then((name) => {
        if (state.destroyed || name === recovery.fallback) return;
        recovery.fallback = name;
        recovery.note = `WebGPU device lost (reason: ${reason}), switched to ${name.toUpperCase()}`;
        state.pending = true;
        if (!state.busy) draw();
      });
    } else {
      recovery.note = `WebGPU device lost (reason: ${reason}), recovered`;
    }
    console.warn(recovery.note, message);
    // Redraw: re-uploads (new device on the GPU path, the fallback backend after the limit).
    state.pending = true;
    if (!state.busy) draw();
  }

  function scheduleSync() {
    clearTimeout(syncTimer);
    syncTimer = setTimeout(() => {
      model.x_range = [...xRange];
      model.y_range = [...yRange];
    }, 200);
  }

  // Interaction: wheel zooms about the cursor, drag pans.
  function toData(ev) {
    const r = canvas.getBoundingClientRect();
    const fx = (ev.clientX - r.left) / r.width;
    const fy = 1 - (ev.clientY - r.top) / r.height;
    return [xRange[0] + fx * (xRange[1] - xRange[0]), yRange[0] + fy * (yRange[1] - yRange[0]), fx, fy];
  }

  function bindInteraction(c) {
    if (c.dataset.bound) return;
    c.dataset.bound = '1';
    c.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      const [cx, cy] = toData(ev);
      const k = Math.exp(ev.deltaY * 0.0015);
      xRange = [cx + (xRange[0] - cx) * k, cx + (xRange[1] - cx) * k];
      yRange = [cy + (yRange[0] - cy) * k, cy + (yRange[1] - cy) * k];
      draw();
      scheduleSync();
    }, { passive: false });
    c.addEventListener('pointerdown', (ev) => {
      c.setPointerCapture(ev.pointerId);
      c.style.cursor = 'grabbing';
      drag = { x: ev.clientX, y: ev.clientY, xr: [...xRange], yr: [...yRange] };
    });
    c.addEventListener('pointermove', (ev) => {
      if (!drag) return;
      const r = c.getBoundingClientRect();
      const dx = ((ev.clientX - drag.x) / r.width) * (drag.xr[1] - drag.xr[0]);
      const dy = ((ev.clientY - drag.y) / r.height) * (drag.yr[1] - drag.yr[0]);
      xRange = [drag.xr[0] - dx, drag.xr[1] - dx];
      yRange = [drag.yr[0] + dy, drag.yr[1] + dy];
      draw();
      scheduleSync();
    });
    const endDrag = (ev) => {
      if (!drag) return;
      drag = null;
      c.style.cursor = 'grab';
      if (c.hasPointerCapture(ev.pointerId)) c.releasePointerCapture(ev.pointerId);
    };
    c.addEventListener('pointerup', endDrag);
    c.addEventListener('pointercancel', endDrag);
    c.addEventListener('dblclick', () => {
      xRange = [...model.home_x_range];
      yRange = [...model.home_y_range];
      draw();
      scheduleSync();
    });
  }
  let drag = null;
  bindInteraction(canvas2d);
  bindInteraction(canvasGpu);

  // Python-side range changes (sliders, reset) replace the local view only when they
  // differ from it, which ignores the echo of our own debounced sync.
  const same = (a, b) => Math.abs(a[0] - b[0]) < 1e-12 * (1 + Math.abs(a[0])) && Math.abs(a[1] - b[1]) < 1e-12 * (1 + Math.abs(a[1]));
  model.on('x_range', () => {
    if (!same(model.x_range, xRange)) { xRange = [...model.x_range]; draw(); }
  });
  model.on('y_range', () => {
    if (!same(model.y_range, yRange)) { yRange = [...model.y_range]; draw(); }
  });
  model.on(['agg', 'how', 'cmap', 'color_key', 'spread', 'spread_px', 'spread_shape', 'spread_how', 'dynspread_threshold', 'dynspread_max_px', 'canvas_width', 'canvas_height', 'background', 'backend', 'data_version'], draw);

  // Test hook: the last aggregate and a resident-points re-dispatch entry point.
  window.__ds = { recovery, module: { Canvas, onDeviceLost, DeviceLostError, forceDeviceLoss, upload, shade, shadeWithInfo, readSpreadPx, normalize, gpuInfo, gpuStats, shadeToCanvas, shadeGpuToImageData }, canvas, get points() { return state.pts; }, get canvases() { return { canvas2d, canvasGpu }; }, draw };

  model.on('remove', () => {
    state.destroyed = true;
    clearTimeout(syncTimer);
    state.pts?.destroy();
  });
  const stopListening = onDeviceLost((info, ctx) => handleLoss(info.reason, info.message, ctx.generation));
  model.on('remove', stopListening);
  // Insecure origins (plain http) have no navigator.gpu; tell Python so the UI can explain why
  // the cpu backend is in use.
  gpuInfo().then((info) => {
    model.webgpu_available = !!info;
  });
  draw();
}
