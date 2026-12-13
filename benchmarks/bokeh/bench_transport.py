"""Measure per-frame server transport latency for datashader-bokeh vs HTTP and raw WebSocket.

Runs a real Bokeh server (same Tornado stack as ``bokeh serve``) and drives headless Chromium
via Playwright over localhost and a rate-limited TCP proxy (e.g. 100 Mbit/s and 20 Mbit/s) on a
synthetic 5-category Gaussian mixture (census-like) at 1e6 and 1e7 points, 800x600 and
1600x1200 frames, and reductions ``count``, ``mean``, ``count_cat`` and ``color_sum``.

What it measures:
1. Per-frame stage breakdown (request to server, server dispatch, aggregate, encode, Bokeh
   property set + serialize, wire transfer + BokehJS receive, Web Worker decode, rAF wait
   before shade, GPU upload + shade, paint) using browser ``performance.mark`` and server
   ``time.perf_counter`` aligned with Cristian's algorithm on ``GET /bench/clock``.
2. How Bokeh ships ``Bytes`` (``aggregate_response``): verified from CDP WebSocket frames
   (4 text frames + 1 binary opcode-2 frame, no base64) and Tornado's ``_wire_bytes_out`` vs
   DSAG v1 payload size.
3. Plain HTTP and binary WebSocket controls on the same Tornado server. Both replay the
   renderer's requests and decode and shade the results with datashader-js.
4. Server-side costs Bokeh adds while sending an answer: ``ServerSession._lock`` hold time and
   concurrent callback blocking (``background=True`` and ``background=False``), GIL pause
   jitter during aggregate/encode vs Bokeh send, retained buffers and an emulated frame copy.
5. On localhost, a second Bokeh pass that starts shading straight from ``on_response()``
   instead of waiting for a repaint, to measure what removing that paint hop would save.

The proxy shaper paces every byte the server sends to Chromium over real TCP, so HTTP, raw
WebSocket and Bokeh WebSocket all see the same backpressure. ``--shaper cdp`` uses Chromium's
``Network.emulateNetworkConditions`` instead, which does not pace WebSocket frames like a real
link (some frames beat the payload/rate floor).

Run from the repository root after ``pixi run build``. The task takes the exclusive browser
lock and sets a one-hour timeout. Use --frames-out PATH for the full per-frame trace.

    scripts/check-mem.sh 8 && pixi run --frozen bench-transport --shaper proxy \\
        --out docs/notes/data/transport_latency_results.json

A fast smoke run:

    pixi run --frozen bench-transport --sizes 100000 --frames 800x600 \\
        --reductions count --mbits 0 20 --repeats 2

Print Markdown tables from a saved JSON file:

    pixi run --frozen python benchmarks/bokeh/bench_transport.py \\
        --markdown docs/notes/data/transport_latency_results.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import os
import platform
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "python" / "datashader-bokeh" / "tests"))

from browser_utils import ADAPTER_JS, GPU_ARGS, free_port  # noqa: E402

CATEGORIES = ["White", "Black", "Asian", "Hispanic", "Other"]
REDUCTIONS = ("count", "mean", "count_cat", "color_sum")
DEFAULT_FRAMES = ("800x600", "1600x1200")
DEFAULT_SIZES = (1_000_000, 10_000_000)
DEFAULT_MBITS = (0, 100, 20)

# Deterministic pan offsets (fraction of full extent) so every view covers a realistic full-width
# slice of the Gaussian mixture without changing point density dramatically.
VIEW_OFFSETS = (
    (0.00, 0.00, 1.00),
    (0.04, 0.02, 0.96),
    (-0.04, 0.03, 0.94),
    (0.03, -0.04, 0.95),
    (-0.03, -0.02, 0.97),
    (0.02, 0.04, 0.93),
    (-0.02, -0.03, 0.96),
    (0.05, -0.01, 0.95),
)


# ---------------------------------------------------------------------------
# Browser instrumentation JS (performance.mark, no changes to production code)
# ---------------------------------------------------------------------------

INSTRUMENT_JS = """() => {
  const walk = (v) => {
    if (v.renderer_views) {
      const r = [...v.renderer_views.values()].find(x => x.stats)
      if (r) return {view: v, r}
    }
    for (const c of (v.child_views ?? [])) { const f = walk(c); if (f) return f }
    return null
  }
  let found = null
  for (const v of [...Bokeh.index]) { found = walk(v); if (found) break }
  if (!found) throw new Error("DatashaderRendererView not found")
  window.__ds = () => found

  const {r} = found
  const marks = new Map()
  window.__tx_marks = marks
  const ensure = (id) => {
    let m = marks.get(id)
    if (!m) { m = {id}; marks.set(id, m) }
    return m
  }

  r.model.properties.aggregate_request.change.connect(() => {
    const req = r.model.aggregate_request
    if (!req) return
    const id = req.id
    performance.mark(`ds:req_set:${id}`)
    const m = ensure(id)
    m.t_req_set = performance.now()
    m.req_width = req.width
    m.req_height = req.height
    m.req_summary = req.summary ?? null
  })

  // With window.__direct_render, emulate starting ds_render() from on_response() in place of
  // its request_paint(): the repaint that on_response() asks for right after the decoded
  // aggregate replaces the old one (drop_aggregate) is suppressed, and the shade starts at once.
  let in_response = 0
  let suppress_paint = false
  const orig_request_paint = r.request_paint.bind(r)
  r.request_paint = function() { if (!suppress_paint) orig_request_paint() }
  const orig_drop_aggregate = r.drop_aggregate.bind(r)
  r.drop_aggregate = function() {
    if (in_response > 0 && window.__direct_render) {
      suppress_paint = true
      queueMicrotask(() => { suppress_paint = false })
    }
    return orig_drop_aggregate()
  }
  const start_shade = () => {
    const {frame} = r.plot_view
    const dpr = r.canvas.pixel_ratio
    const view = {
      xr: [frame.x_range.start, frame.x_range.end],
      yr: [frame.y_range.start, frame.y_range.end],
      w: Math.max(1, Math.round(frame.bbox.width*dpr)),
      h: Math.max(1, Math.round(frame.bbox.height*dpr)),
      dpr,
    }
    const key = JSON.stringify([r.server_seq, r.shade_options()])
    if (r.aggregate != null && key != r.last_key && !r.busy) {
      void r.ds_render(view, key)
    } else {
      orig_request_paint()
    }
  }

  let pending_decode_id = null
  const orig_on_response = r.on_response.bind(r)
  r.on_response = async function() {
    const buf = r.model.aggregate_response
    const id = buf && buf.byteLength >= 32 ? Number(new DataView(buf).getBigUint64(24, true)) : null
    if (id != null) {
      performance.mark(`ds:resp_arrived:${id}`)
      const m = ensure(id)
      m.t_resp_arrived = performance.now()
      m.resp_bytes = buf.byteLength
      pending_decode_id = id
    }
    const seq = r.server_seq
    in_response++
    try {
      await orig_on_response()
    } finally {
      in_response--
    }
    if (id != null) {
      performance.mark(`ds:decoded:${id}`)
      const m = ensure(id)
      m.t_decoded = performance.now()
      m.decode_ms = r.stats.decode_ms
    }
    if (window.__direct_render && r.server_seq != seq) start_shade()
  }

  const orig_frame_on_gpu = r.frame_on_gpu.bind(r)
  r.frame_on_gpu = async function(aggregate) {
    const wid = aggregate?.wire?.id != null ? Number(aggregate.wire.id) : pending_decode_id
    const t0 = performance.now()
    const out = await orig_frame_on_gpu(aggregate)
    const t1 = performance.now()
    if (wid != null) {
      const m = ensure(wid)
      m.t_gpu_start = t0
      m.t_gpu_end = t1
      m.gpu_upload_ms = t1 - t0
      m.shaded_on_gpu = out != null
    }
    return out
  }

  let painting_id = null
  let painting_frame_n = -1
  const orig_ds_render = r.ds_render.bind(r)
  r.ds_render = async function(view, key) {
    const id = r.aggregate?.wire?.id != null ? Number(r.aggregate.wire.id) : pending_decode_id
    if (id != null) {
      performance.mark(`ds:shade_start:${id}`)
      ensure(id).t_shade_start = performance.now()
    }
    await orig_ds_render(view, key)
    if (id != null) {
      performance.mark(`ds:shaded:${id}`)
      const m = ensure(id)
      m.t_shaded = performance.now()
      m.last_ms = {...r.stats.last_ms}
      m.frame_n = r.stats.frames
      painting_id = id
      painting_frame_n = r.stats.frames
    }
  }

  const orig_paint = r._paint.bind(r)
  r._paint = function(ctx) {
    const before = r.stats.drawn
    const t_paint_enter = performance.now()
    orig_paint(ctx)
    if (painting_id != null && r.stats.drawn >= painting_frame_n && r.stats.drawn > before) {
      performance.mark(`ds:painted:${painting_id}`)
      const m = ensure(painting_id)
      m.t_paint_enter = t_paint_enter
      m.t_painted = performance.now()
      m.blit_ms = m.t_painted - t_paint_enter
      m.transfer = r.model.transfer ? {...r.model.transfer} : null
      painting_id = null
    }
  }
}"""

CLOCK_SYNC_JS = """async (n) => {
  const samples = []
  for (let i = 0; i < n; i++) {
    const t0 = performance.now()
    const resp = await fetch('/bench/clock', {cache: 'no-store'})
    const body = await resp.json()
    const t1 = performance.now()
    const rtt = t1 - t0
    samples.push({rtt, offset: body.server_perf_ms - (t0 + t1) / 2, t0, t1, s: body.server_perf_ms})
  }
  samples.sort((a, b) => a.rtt - b.rtt)
  const best = samples[0]
  return {offset_ms: best.offset, min_rtt_ms: best.rtt, median_rtt_ms: samples[Math.floor(samples.length / 2)].rtt}
}"""

CONTROL_BENCH_JS = """async ({kind, request}) => {
  if (!window.__control) {
    const ds = await import('/bench/js/datashader.js')
    const gpuCanvas = document.createElement('canvas')
    const outCanvas = document.createElement('canvas')
    outCanvas.width = request.width
    outCanvas.height = request.height
    outCanvas.style.position = 'fixed'
    outCanvas.style.left = '-9999px'
    document.body.appendChild(outCanvas)
    window.__control = {ds, gpuCanvas, outCanvas}
  }
  const {ds, gpuCanvas, outCanvas} = window.__control
  const ctx = outCanvas.getContext('2d')
  const colors = request.color_key ?? (request.agg === 'count_cat'
    ? ds.resolveColorKey(null, request.categories.length, request.categories) : null)
  const ws = kind === 'raw_ws'
  if (ws && !window.__control.socket) {
    const socket = new WebSocket(`ws://${location.host}/bench/ws`)
    socket.binaryType = 'arraybuffer'
    await new Promise((resolve, reject) => {
      socket.onopen = resolve
      socket.onerror = () => reject(new Error('WebSocket handshake failed'))
    })
    window.__control.socket = socket
  }
  const url = new URL('/bench/aggregate', location.href).href
  if (!ws) performance.clearResourceTimings()
  const t_req = performance.now()
  performance.mark(`${kind}:req:${request.id}`)
  let buf
  if (ws) {
    const {socket} = window.__control
    buf = await new Promise((resolve, reject) => {
      socket.onmessage = event => resolve(event.data)
      socket.onclose = () => reject(new Error('WebSocket closed before response'))
      socket.send(JSON.stringify(request))
    })
  } else {
    const resp = await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(request), cache: 'no-store',
    })
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
    buf = await resp.arrayBuffer()
  }
  const t_buf = performance.now()
  const bytes = buf.byteLength
  performance.mark(`${kind}:buf:${request.id}`)
  if (Number(new DataView(buf).getBigUint64(24, true)) !== request.id)
    throw new Error('Wrong DSAG request id')
  const agg = await ds.aggregateFromWire(buf, {worker: true, colors})
  const t_decoded = performance.now()
  performance.mark(`${kind}:decoded:${request.id}`)

  let gpuAgg = null
  try { gpuAgg = await ds.uploadAggregate(agg) } catch { gpuAgg = null }
  const t_gpu = performance.now()

  const opts = {
    cmap: 'viridis',
    how: 'eq_hist',
    background: null,
    colorKey: agg.agg === 'color_sum' ? null : undefined,
    categoryNames: request.categories,
    shading: 'mix',
  }
  let bitmap
  if (gpuAgg != null) {
    await ds.shadeToCanvas(gpuAgg, gpuCanvas, opts)
    bitmap = await createImageBitmap(gpuCanvas)
    gpuAgg.destroy()
  } else {
    bitmap = await createImageBitmap(ds.shade(agg, opts))
  }
  const t_shaded = performance.now()
  performance.mark(`${kind}:shaded:${request.id}`)

  // Immediate blit (what a fetch-driven renderer can do without an extra Bokeh rAF)
  // AND next-rAF timestamp (to compare with Bokeh's rAF-scheduled paint).
  ctx.clearRect(0, 0, outCanvas.width, outCanvas.height)
  ctx.drawImage(bitmap, 0, 0)
  const t_blit = performance.now()
  const t_raf = await new Promise(resolve => requestAnimationFrame(() => resolve(performance.now())))
  bitmap.close()
  agg.destroy?.()

  const resource = ws ? null : performance.getEntriesByName(url, 'resource').at(-1)
  return {
    bytes,
    shaded_on_gpu: gpuAgg != null,
    t_req,
    t_buf,
    receive_ms: ws ? null : resource.responseEnd - resource.responseStart,
    decode_ms: t_decoded - t_buf,
    gpu_upload_ms: t_gpu - t_decoded,
    shade_ms: t_shaded - t_gpu,
    blit_ms: t_blit - t_shaded,
    raf_paint_ms: t_raf - t_shaded,
    total_immediate_ms: t_blit - t_req,
    total_raf_ms: t_raf - t_req,
  }
}"""


# ---------------------------------------------------------------------------
# Synthetic data (5-category census-like Gaussian mixture + float32 values)
# ---------------------------------------------------------------------------


def make_dataset(n: int, seed: int = 0):
    """Gaussian mixture with 5 categories (like benchmarks/server_frames/bench_data.py) plus a
    float32 value column ``v`` for ``mean``."""
    rng = np.random.default_rng(seed)
    k = 600
    cx = rng.uniform(-13.6e6, -7.6e6, k)
    cy = rng.uniform(2.9e6, 6.2e6, k)
    cx[0], cy[0] = -8_236_000.0, 4_975_000.0
    w = rng.lognormal(0, 1.5, k)
    w[0] = w.max() * 3
    w /= w.sum()
    sigma = rng.lognormal(np.log(15e3), 1.0, k)
    sigma[0] = 8e3
    mix = rng.dirichlet(np.full(len(CATEGORIES), 0.6), k)
    n_bg = n // 10
    m = n - n_bg
    idx = np.repeat(np.arange(k), rng.multinomial(m, w))
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    x[:m] = cx[idx] + rng.normal(0, 1, m) * sigma[idx]
    y[:m] = cy[idx] + rng.normal(0, 1, m) * sigma[idx] * 0.8
    x[m:] = rng.uniform(-13.9e6, -7.4e6, n_bg)
    y[m:] = rng.uniform(2.7e6, 6.4e6, n_bg)
    cat = np.empty(n, dtype=np.int8)
    cat[:m] = (rng.random(m)[:, None] > np.cumsum(mix, axis=1)[idx]).sum(1)
    cat[m:] = rng.integers(0, len(CATEGORIES), n_bg)
    cluster_val = rng.normal(50.0, 20.0, k).astype(np.float32)
    v = np.empty(n, dtype=np.float32)
    v[:m] = cluster_val[idx] + rng.normal(0, 5.0, m).astype(np.float32)
    v[m:] = rng.uniform(0.0, 100.0, n_bg).astype(np.float32)
    bounds = (-13.9e6, -7.4e6, 2.7e6, 6.4e6)
    return x, y, v, cat, bounds


def dsag_header(buf: bytes) -> dict[str, Any]:
    """Parse key fields of a DSAG v1 header (docs/aggregate-wire-format.md)."""
    if len(buf) < 96 or buf[:4] != b"DSAG":
        return {}
    version, header_bytes, reduction, dtype, codec, filters = struct.unpack_from("<HHBBBB", buf, 4)
    width, height, ncat, rid = struct.unpack_from("<IIIQ", buf, 12)
    raw_bytes, payload_bytes = struct.unpack_from("<QQ", buf, 80)
    return {
        "version": version,
        "header_bytes": header_bytes,
        "reduction_code": reduction,
        "dtype_code": dtype,
        "codec_code": codec,
        "filters": filters,
        "width": width,
        "height": height,
        "ncat": ncat,
        "id": rid,
        "raw_bytes": raw_bytes,
        "payload_bytes": payload_bytes,
        "dsag_bytes": len(buf),
    }


# ---------------------------------------------------------------------------
# Server subprocess (--serve)
# ---------------------------------------------------------------------------


def run_server(n: int, port: int, value_dtype: str | None) -> None:
    import bokeh
    import bokeh.server.session as bk_session
    from bokeh.plotting import figure
    from bokeh.server.server import Server
    from datashader_rs.server import AggregationService, data_origin
    from tornado.web import RequestHandler, StaticFileHandler
    from tornado.websocket import WebSocketHandler

    from datashader_bokeh import DatashaderRenderer

    x, y, v, cat, bounds = make_dataset(n)
    origin = data_origin(x, y)
    codes = pd.Categorical.from_codes(cat, categories=CATEGORIES)
    svc = AggregationService(x, y, {"cat": codes, "v": v}, origin=origin, value_dtype=value_dtype)

    metrics_lock = threading.Lock()
    bokeh_metrics: dict[int, dict[str, Any]] = {}
    controls = {"http": {}, "raw_ws": {}}
    active_sessions: list[dict[str, Any]] = []
    lock_probe_armed = {"armed": False, "bg": True, "wait_ms": None, "hold_ms": None}

    def record_bokeh(rid: int, **kw: Any) -> None:
        with metrics_lock:
            bokeh_metrics.setdefault(rid, {"id": rid}).update(kw)

    def schedule_lock_wait_probe(doc) -> None:
        """Schedule a lightweight next_tick_callback right while ServerSession._lock is held."""
        t_sched = time.perf_counter() * 1000.0

        def tick():
            lock_probe_armed["wait_ms"] = time.perf_counter() * 1000.0 - t_sched

        doc.add_next_tick_callback(tick)

    # ---- Instrument Bokeh ServerSession without changing Bokeh's source ----
    orig_handle_patch = bk_session.ServerSession._handle_patch
    orig_send_pending = bk_session.ServerSession._send_pending_patches
    orig_serialize_patches = bk_session._serialize_patches

    def extract_req_id(message) -> int | None:
        for ev in message.content.get("events", ()):
            if ev.get("kind") != "ModelChanged" or ev.get("attr") != "aggregate_request":
                continue
            new = ev.get("new")
            if isinstance(new, dict) and new.get("type") == "map":
                new = dict(new["entries"])
            if isinstance(new, dict) and "id" in new:
                return int(new["id"])
        return None

    def extract_resp_id(pending) -> int | None:
        for patch in pending:
            ev = patch.event
            if getattr(ev, "attr", None) == "aggregate_response":
                buf = getattr(ev, "new", None)
                if isinstance(buf, bytes | bytearray | memoryview) and len(buf) >= 32 and buf[:4] == b"DSAG":
                    return int(struct.unpack_from("<Q", buf, 24)[0])
        return None

    async def patched_handle_patch(self, message, connection):
        rid = extract_req_id(message)
        t_in = time.perf_counter() * 1000.0
        if rid is not None:
            record_bokeh(rid, s_ws_patch_in=t_in)
            if lock_probe_armed["armed"] and not lock_probe_armed["bg"]:
                lock_probe_armed["armed"] = False
                # Schedule shortly after _handle_patch acquires the document lock.
                asyncio.get_running_loop().call_later(0.001, schedule_lock_wait_probe, self.document)
        res = await orig_handle_patch(self, message, connection)
        if rid is not None:
            record_bokeh(rid, s_handle_patch_end=time.perf_counter() * 1000.0)
        return res

    def timed_serialize_patches(pending):
        t0 = time.perf_counter() * 1000.0
        c0 = time.thread_time() * 1000.0
        out = orig_serialize_patches(pending)
        c1 = time.thread_time() * 1000.0
        t1 = time.perf_counter() * 1000.0
        rid = extract_resp_id(pending)
        if rid is not None:
            msg_info = {}
            for msg, _ in out:
                if msg.msgtype == "PATCH-DOC" and msg.buffers:
                    msg_info = {
                        "bokeh_header_bytes": len(msg.header_json.encode("utf-8")),
                        "bokeh_metadata_bytes": len(msg.metadata_json.encode("utf-8")),
                        "bokeh_content_bytes": len(msg.content_json.encode("utf-8")),
                        "bokeh_num_buffers": len(msg.buffers),
                        "bokeh_buffer_bytes": sum(len(b.to_bytes()) for b in msg.buffers),
                    }
            record_bokeh(
                rid,
                s_serialize_start=t0,
                s_serialize_end=t1,
                s_serialize_cpu_ms=c1 - c0,
                **msg_info,
            )
        return out

    async def patched_send_pending(self, pending):
        rid = extract_resp_id(pending)
        if rid is None:
            return await orig_send_pending(self, pending)
        t_ser_call = time.perf_counter() * 1000.0
        if lock_probe_armed["armed"] and lock_probe_armed["bg"]:
            lock_probe_armed["armed"] = False
            schedule_lock_wait_probe(self.document)
        messages = await self._run_in_executor(timed_serialize_patches, pending)
        t_send_start = time.perf_counter() * 1000.0
        wire_delta = 0
        msg_delta = 0
        sndbuf = {}
        for message, connections in messages:
            for connection in connections:
                ws_conn = getattr(connection._socket, "ws_connection", None)
                sock = getattr(getattr(ws_conn, "stream", None), "socket", None)
                if sock is not None and not sndbuf:
                    sndbuf["so_sndbuf_before"] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
                w0 = getattr(ws_conn, "_wire_bytes_out", None)
                m0 = getattr(ws_conn, "_message_bytes_out", None)
                await connection.send_message(message)
                if w0 is not None:
                    wire_delta += ws_conn._wire_bytes_out - w0
                if m0 is not None:
                    msg_delta += ws_conn._message_bytes_out - m0
                if sock is not None and sock.fileno() != -1:
                    sndbuf["so_sndbuf_after"] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        t_send_end = time.perf_counter() * 1000.0
        record_bokeh(
            rid,
            s_send_pending_start=t_ser_call,
            s_ws_send_start=t_send_start,
            s_ws_send_end=t_send_end,
            ws_wire_bytes=wire_delta,
            ws_message_bytes=msg_delta,
            **sndbuf,
        )

    bk_session.ServerSession._handle_patch = patched_handle_patch
    bk_session.ServerSession._send_pending_patches = patched_send_pending
    bk_session._serialize_patches = timed_serialize_patches

    # ---- GIL pause monitor helper ----
    class GilMonitor:
        def __init__(self, interval_s: float = 0.0005):
            self.interval_s = interval_s
            self._stop = threading.Event()
            self._samples: list[tuple[float, float]] = []
            self._thread: threading.Thread | None = None

        def start(self):
            self._stop.clear()
            self._samples.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

        def _run(self):
            interval = self.interval_s
            while not self._stop.is_set():
                t0 = time.perf_counter()
                time.sleep(interval)
                t1 = time.perf_counter()
                jitter_ms = max(0.0, (t1 - t0 - interval) * 1000.0)
                self._samples.append((t1 * 1000.0, jitter_ms))

        def stop(self) -> list[tuple[float, float]]:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            return list(self._samples)

    gil_monitor = GilMonitor()

    # ---- Bokeh document factory ----
    def make_doc(doc):
        args = {k: val[0].decode() for k, val in doc.session_context.request.arguments.items()}
        w = int(args.get("w", "800"))
        h = int(args.get("h", "600"))
        agg_mode = args.get("agg", "count")
        bg = args.get("bg", "1") != "0"
        backend = args.get("backend", "auto")
        x0, x1, y0, y1 = bounds

        if agg_mode == "color_sum":
            agg = "count_cat"
            sums_min = 1
        elif agg_mode == "count_cat":
            agg = "count_cat"
            sums_min = None
        else:
            agg = agg_mode
            sums_min = None

        fig = figure(
            frame_width=w,
            frame_height=h,
            x_range=(x0, x1),
            y_range=(y0, y1),
            tools="pan,wheel_zoom",
            active_scroll="wheel_zoom",
            background_fill_color="black",
            toolbar_location=None,
        )
        r = DatashaderRenderer(
            aggregation="server",
            x="x",
            y="y",
            values="v" if agg == "mean" else None,
            category="cat" if agg == "count_cat" else None,
            categories=CATEGORIES if agg == "count_cat" else None,
            agg=agg,
            how="eq_hist",
            shading="mix",
            origin=origin,
            data_bounds=bounds,
            server_pixel_ratio=None,
            max_server_pixels=None,
            max_server_bytes=None,
            server_color_sum_categories=sums_min,
            backend=backend,
        )

        def callback(req):
            rid = int(req["id"])
            t0 = time.perf_counter() * 1000.0
            grid = svc.aggregate(req)
            t1 = time.perf_counter() * 1000.0
            buf = svc.encode(grid, req)
            t2 = time.perf_counter() * 1000.0
            hdr = dsag_header(buf)
            record_bokeh(
                rid,
                s_agg_start=t0,
                s_agg_end=t1,
                s_enc_start=t1,
                s_enc_end=t2,
                agg_ms=t1 - t0,
                encode_ms=t2 - t1,
                **hdr,
            )
            return buf

        orig_send_answer = r._send_answer

        def timed_send_answer(request, result, seconds):
            rid = int(request["id"])
            t0 = time.perf_counter() * 1000.0
            orig_send_answer(request, result, seconds)
            t1 = time.perf_counter() * 1000.0
            record_bokeh(rid, s_prop_set_start=t0, s_prop_set_end=t1)

        r._send_answer = timed_send_answer
        r.on_aggregate_request(callback, background=bg)

        def on_transfer(attr, old, new):
            if isinstance(new, dict) and "id" in new:
                record_bokeh(int(new["id"]), renderer_transfer=dict(new))

        r.on_change("transfer", on_transfer)

        fig.renderers.append(r)
        doc.add_root(fig)
        entry = {"doc": doc, "renderer": r, "bg": bg, "agg_mode": agg_mode}
        active_sessions.append(entry)
        doc.on_session_destroyed(lambda _sc: active_sessions.remove(entry) if entry in active_sessions else None)

    control_pool = ThreadPoolExecutor(1, thread_name_prefix="control-aggregate")

    class ClockHandler(RequestHandler):
        def get(self):
            self.set_header("Content-Type", "application/json")
            self.set_header("Cache-Control", "no-store")
            self.write(json.dumps({"server_perf_ms": time.perf_counter() * 1000.0}))

    async def control_response(kind, body, send):
        t_in = time.perf_counter() * 1000.0
        req = json.loads(body)

        def work():
            t0 = time.perf_counter() * 1000.0
            grid = svc.aggregate(req)
            t1 = time.perf_counter() * 1000.0
            buf = svc.encode(grid, req)
            return buf, t0, t1, time.perf_counter() * 1000.0

        buf, t0, t1, t2 = await asyncio.get_running_loop().run_in_executor(control_pool, work)
        t_write = time.perf_counter() * 1000.0
        await send(buf)
        controls[kind][req["id"]] = {
            "s_req_in": t_in,
            "s_agg_start": t0,
            "agg_ms": t1 - t0,
            "encode_ms": t2 - t1,
            "prep_ms": t_write - t2,
            "s_write_start": t_write,
            "write_ms": time.perf_counter() * 1000.0 - t_write,
            **dsag_header(buf),
        }

    class AggregateHttpHandler(RequestHandler):
        async def post(self):
            await control_response("http", self.request.body, self.send)

        async def send(self, buf):
            self.set_header("Content-Type", "application/octet-stream")
            self.set_header("Cache-Control", "no-store")
            await self.finish(buf)

    class AggregateWebSocket(WebSocketHandler):
        async def on_message(self, message):
            await control_response("raw_ws", message, lambda buf: self.write_message(buf, binary=True))

    class MetricsHandler(RequestHandler):
        def get(self):
            clear = self.get_argument("clear", "0") == "1"
            with metrics_lock:
                data = {
                    "bokeh": dict(bokeh_metrics),
                    **{k: dict(v) for k, v in controls.items()},
                    "proxy_port": proxy_port,
                    "proxy_so_rcvbuf": proxy.rcvbuf,
                    "bokeh_version": bokeh.__version__,
                    "value_dtype": str(svc.value_dtype),
                    "origin": list(origin),
                    "bounds": list(bounds),
                    "n_points": n,
                }
                if clear:
                    bokeh_metrics.clear()
                    for rows in controls.values():
                        rows.clear()
            self.set_header("Content-Type", "application/json")
            self.set_header("Cache-Control", "no-store")
            self.write(json.dumps(data))

    class ServerProbeHandler(RequestHandler):
        """Probes GIL pauses, document lock contention, and live/peak DSAG bytes memory."""

        async def get(self):
            action = self.get_argument("action", "memory")
            self.set_header("Content-Type", "application/json")
            self.set_header("Cache-Control", "no-store")

            if action == "rate":
                proxy.bytes_per_second = float(self.get_argument("mbits")) * 1e6 / 8
                self.write({"ok": True})
                return

            if action == "gil_start":
                gil_monitor.start()
                self.write(json.dumps({"ok": True}))
                return

            if action == "gil_stop":
                samples = gil_monitor.stop()
                self.write(json.dumps({"samples": samples}))
                return

            if action == "memory":
                gc.collect()
                # Atomic `bytes` objects are not tracked directly by gc.get_objects(), so scan
                # referents of every tracked container and deduplicate by object id.
                seen_ids: set[int] = set()
                dsag_objs: list[int] = []
                for container in gc.get_objects():
                    for ref in gc.get_referents(container):
                        if isinstance(ref, bytes) and len(ref) >= 96 and ref[:4] == b"DSAG":
                            oid = id(ref)
                            if oid not in seen_ids:
                                seen_ids.add(oid)
                                dsag_objs.append(len(ref))
                sessions_info = []
                for entry in active_sessions:
                    r = entry["renderer"]
                    resp = r.aggregate_response
                    prop_len = len(resp) if isinstance(resp, bytes) else 0
                    refcount = sys.getrefcount(resp) - 2 if isinstance(resp, bytes) else 0
                    sessions_info.append(
                        {
                            "agg_mode": entry["agg_mode"],
                            "bg": entry["bg"],
                            "prop_bytes": prop_len,
                            "refcount": refcount,
                            "stage_counts": dict(r.stage_counts),
                        }
                    )
                self.write(
                    json.dumps(
                        {
                            "rss_bytes": psutil.Process().memory_info().rss,
                            "active_sessions": len(active_sessions),
                            "live_dsag_count": len(dsag_objs),
                            "live_dsag_bytes": sum(dsag_objs),
                            "live_dsag_sizes": sorted(dsag_objs, reverse=True),
                            "sessions": sessions_info,
                        }
                    )
                )
                return

            if action == "arm_lock_probe":
                lock_probe_armed["armed"] = True
                lock_probe_armed["bg"] = self.get_argument("bg", "1") != "0"
                lock_probe_armed["wait_ms"] = None
                self.write(json.dumps({"ok": True}))
                return

            if action == "read_lock_probe":
                self.write(json.dumps({"wait_ms": lock_probe_armed["wait_ms"]}))
                return

            if action == "send_alloc":
                # Trace PATCH-DOC construction and an emulated Tornado frame copy.
                size = int(self.get_argument("size", str(2 * 1024 * 1024)))
                if not active_sessions:
                    self.write(json.dumps({"error": "no active session"}))
                    return
                r = active_sessions[-1]["renderer"]
                doc = active_sessions[-1]["doc"]
                # Construct a valid-looking DSAG buffer of exact length `size`.
                buf = b"DSAG" + bytes(size - 4)
                gc.collect()
                tracemalloc.start()
                try:
                    t0 = time.perf_counter() * 1000.0
                    # Measure standalone serialize + frame copy peak.
                    from bokeh.document.events import ModelChangedEvent
                    from bokeh.protocol import Protocol

                    ev = ModelChangedEvent(doc, r, "aggregate_response", buf)
                    proto = Protocol()
                    msg = proto.create("PATCH-DOC", [ev])
                    msg.prepare()
                    t1 = time.perf_counter() * 1000.0
                    # Tornado's WebSocketProtocol13._write_frame does `frame += data`.
                    raw = msg.buffers[0].to_bytes()
                    header = struct.pack("!BBQ", 0x82, 127, len(raw))
                    ws_frame = header + raw
                    t2 = time.perf_counter() * 1000.0
                    current, peak = tracemalloc.get_traced_memory()
                    del ws_frame, msg, ev
                finally:
                    tracemalloc.stop()
                self.write(
                    json.dumps(
                        {
                            "payload_bytes": size,
                            "serialize_ms": t1 - t0,
                            "ws_frame_copy_ms": t2 - t1,
                            "tracemalloc_current_bytes": current,
                            "tracemalloc_peak_bytes": peak,
                            "peak_ratio": peak / size,
                        }
                    )
                )
                return

            self.set_status(400)
            self.write(json.dumps({"error": f"unknown action {action!r}"}))

    extra_patterns = [
        (r"/bench/clock", ClockHandler),
        (r"/bench/aggregate", AggregateHttpHandler),
        (r"/bench/ws", AggregateWebSocket),
        (r"/bench/metrics", MetricsHandler),
        (r"/bench/probe", ServerProbeHandler),
        (r"/bench/js/(.*)", StaticFileHandler, {"path": str(REPO / "js" / "datashader-js" / "src")}),
    ]

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    proxy = DownloadProxy(port)
    listener = loop.run_until_complete(asyncio.start_server(proxy.connect, "127.0.0.1", 0))
    proxy_port = listener.sockets[0].getsockname()[1]
    server = Server(
        {"/app": make_doc},
        port=port,
        address="127.0.0.1",
        allow_websocket_origin=[f"127.0.0.1:{port}", f"127.0.0.1:{proxy_port}"],
        websocket_max_message_size=2**30,
        extra_patterns=extra_patterns,
    )
    server.start()
    print(f"READY port={port} n={n} value_dtype={svc.value_dtype}", flush=True)
    try:
        with suppress(KeyboardInterrupt):
            loop.run_forever()
    finally:
        listener.close()
        server.stop()


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------


def parse_frame(spec: str) -> tuple[int, int]:
    w, h = spec.lower().split("x")
    return int(w), int(h)


def median(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def start_server_proc(n: int, port: int, value_dtype: str | None) -> subprocess.Popen:
    cmd = [sys.executable, __file__, "--serve", "--serve-n", str(n), "--serve-port", str(port)]
    if value_dtype:
        cmd += ["--value-dtype", value_dtype]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    deadline = time.monotonic() + 180
    lines = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited ({proc.returncode}):\n" + "".join(lines))
            time.sleep(0.05)
            continue
        lines.append(line)
        if line.startswith("READY "):

            def drain():
                for message in proc.stdout:
                    sys.stderr.write(message)

            threading.Thread(target=drain, daemon=True).start()
            return proc
    proc.terminate()
    raise RuntimeError("server timed out waiting for READY:\n" + "".join(lines))


def http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def view_ranges(bounds: tuple[float, float, float, float], step: int) -> tuple[list[float], list[float]]:
    x0, x1, y0, y1 = bounds
    dx, dy = x1 - x0, y1 - y0
    ox, oy, scale = VIEW_OFFSETS[step % len(VIEW_OFFSETS)]
    cx = (x0 + x1) * 0.5 + ox * dx
    cy = (y0 + y1) * 0.5 + oy * dy
    hx = dx * scale * 0.5
    hy = dy * scale * 0.5
    return [cx - hx, cx + hx], [cy - hy, cy + hy]


def measure_config(
    browser,
    link: Link,
    bounds: tuple[float, float, float, float],
    *,
    n_points: int,
    width: int,
    height: int,
    reduction: str,
    mbits: float,
    repeats: int,
) -> dict[str, Any]:
    """Replay each Bokeh request over both controls on the same page and link."""
    base_url = link.base_url
    pg = browser.new_page(viewport={"width": max(1800, width + 100), "height": max(1350, height + 100)})
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    cdp = pg.context.new_cdp_session(pg)
    # Note: Network.enable is intentionally NOT sent during timing runs so DevTools does not
    # base64-encode binary WebSocket frames (verified separately in inspect_wire).

    app_url = f"{link.url(mbits)}/app?w={width}&h={height}&agg={reduction}&bg=1"
    pg.goto(app_url)
    pg.wait_for_function("window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0", timeout=60_000)
    pg.evaluate(INSTRUMENT_JS)
    pg.wait_for_function(
        "() => { const d = window.__ds(); return d.r.stats.frames >= 1 && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }",
        timeout=60_000,
    )

    # Align clocks before pacing the existing Bokeh connection.
    sync_before = pg.evaluate(CLOCK_SYNC_JS, 20)
    offset_ms = sync_before["offset_ms"]

    # Clear server metrics collected during initial page load.
    http_get_json(f"{base_url}/bench/metrics?clear=1")

    def bokeh_pass():
        requests = []
        bokeh_frames: list[dict[str, Any]] = []
        for step in range(repeats + 1):
            xr, yr = view_ranges(bounds, step + 1)
            prev_frames = pg.evaluate("() => window.__ds().r.stats.frames")
            t_set_view = pg.evaluate(
                """([xr, yr]) => {
                  const {view} = window.__ds()
                  const t = performance.now()
                  view.frame.x_range.setv({start: xr[0], end: xr[1]})
                  view.frame.y_range.setv({start: yr[0], end: yr[1]})
                  return t
                }""",
                [xr, yr],
            )
            pg.wait_for_function(
                "(n) => { const {r} = window.__ds(); return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished() }",
                arg=prev_frames,
                timeout=120_000,
            )
            # Allow the deferred transfer property update (setTimeout 0) to settle.
            pg.wait_for_timeout(30)
            mark = pg.evaluate(
                """() => {
                  const {r} = window.__ds()
                  const id = r.model.aggregate_request?.id
                  const m = window.__tx_marks.get(id)
                  return {id, request: r.model.aggregate_request, mark: m ? {...m} : null, transfer: r.model.transfer ? {...r.model.transfer} : null}
                }"""
            )
            requests.append(mark["request"])
            if step == 0:
                continue  # warmup
            rid = mark["id"]
            bm = mark["mark"]
            srv_all = http_get_json(f"{base_url}/bench/metrics")
            sm = srv_all["bokeh"].get(str(rid))
            if not bm or not sm:
                raise RuntimeError(f"missing metrics for id={rid}: browser={bm} server={sm}")
            assert bm["req_width"] == width and bm["req_height"] == height, (
                f"requested {bm['req_width']}x{bm['req_height']} != {width}x{height}"
            )

            # Convert server perf_counter ms onto browser performance.now() timeline: t_b = s - offset_ms.
            t_req_set = bm["t_req_set"]
            t_ws_in = sm["s_ws_patch_in"] - offset_ms
            t_agg_start = sm["s_agg_start"] - offset_ms
            t_agg_end = sm["s_agg_end"] - offset_ms
            t_enc_end = sm["s_enc_end"] - offset_ms
            t_prop_start = sm["s_prop_set_start"] - offset_ms
            t_prop_end = sm["s_prop_set_end"] - offset_ms
            t_ser_start = sm["s_serialize_start"] - offset_ms
            t_ser_end = sm["s_serialize_end"] - offset_ms
            t_ws_send_start = sm["s_ws_send_start"] - offset_ms
            t_ws_send_end = sm["s_ws_send_end"] - offset_ms

            t_resp = bm["t_resp_arrived"]
            t_decoded = bm["t_decoded"]
            t_shade_start = bm["t_shade_start"]
            t_shaded = bm["t_shaded"]
            t_paint_enter = bm["t_paint_enter"]
            t_painted = bm["t_painted"]

            # Exact additive decomposition summing to total_post_debounce_ms = t_painted - t_req_set:
            req_to_server_ms = t_ws_in - t_req_set
            server_dispatch_ms = t_agg_start - t_ws_in
            aggregate_ms = t_agg_end - t_agg_start
            encode_ms = t_enc_end - t_agg_end
            bokeh_prep_ms = t_ws_send_start - t_enc_end  # next_tick + doc_lock + prop_set + serialize
            net_recv_ms = t_resp - t_ws_send_start  # ws write + wire transfer + BokehJS receive/apply
            decode_ms = t_decoded - t_resp
            raf_pre_shade_ms = t_shade_start - t_decoded
            shade_ms = t_shaded - t_shade_start
            raf_post_shade_ms = t_paint_enter - t_shaded
            blit_ms = t_painted - t_paint_enter
            paint_ms = t_painted - t_shaded
            total_ms = t_painted - t_req_set

            bokeh_frames.append(
                {
                    "id": rid,
                    "dsag_bytes": sm["dsag_bytes"],
                    "raw_bytes": sm["raw_bytes"],
                    "ws_wire_bytes": sm["ws_wire_bytes"],
                    "ws_message_bytes": sm["ws_message_bytes"],
                    "so_sndbuf_before": sm.get("so_sndbuf_before"),
                    "so_sndbuf_after": sm.get("so_sndbuf_after"),
                    "wire_reduction_code": sm["reduction_code"],
                    "shaded_on_gpu": bm.get("shaded_on_gpu", False),
                    "debounce_ms": t_req_set - t_set_view,
                    "req_to_server_ms": req_to_server_ms,
                    "server_dispatch_ms": server_dispatch_ms,
                    "aggregate_ms": aggregate_ms,
                    "encode_ms": encode_ms,
                    "next_tick_wait_ms": t_prop_start - t_enc_end,
                    "prop_set_ms": t_prop_end - t_prop_start,
                    "bokeh_serialize_ms": t_ser_end - t_ser_start,
                    "bokeh_serialize_cpu_ms": sm.get("s_serialize_cpu_ms", 0.0),
                    "bokeh_prep_ms": bokeh_prep_ms,
                    "ws_write_ms": t_ws_send_end - t_ws_send_start,
                    "doc_lock_send_ms": t_ws_send_end - t_prop_start,
                    "net_recv_ms": net_recv_ms,
                    "decode_ms": decode_ms,
                    "raf_pre_shade_ms": raf_pre_shade_ms,
                    "gpu_upload_ms": bm.get("gpu_upload_ms", 0.0),
                    "shade_ms": shade_ms,
                    "raf_post_shade_ms": raf_post_shade_ms,
                    "raf_wait_ms": raf_pre_shade_ms + raf_post_shade_ms,
                    "blit_ms": blit_ms,
                    "paint_ms": paint_ms,
                    "total_ms": total_ms,
                    "transport_total_ms": (t_resp - t_req_set) - (aggregate_ms + encode_ms),
                    "renderer_transfer_ms": (mark["transfer"] or {}).get("ms"),
                    "renderer_transfer_bytes": (mark["transfer"] or {}).get("bytes"),
                }
            )
        return bokeh_frames, requests

    link.set_rate(cdp, mbits)
    # Warm up on the first view and replay it on each control too.
    bokeh_frames, requests = bokeh_pass()
    direct_frames = None
    if not mbits:
        pg.evaluate("() => { window.__direct_render = true }")
        direct_frames, _ = bokeh_pass()
        pg.evaluate("() => { window.__direct_render = false }")

    controls = {}
    for kind in ("http", "raw_ws"):
        rows = []
        for step, request in enumerate(requests):
            res = pg.evaluate(CONTROL_BENCH_JS, {"kind": kind, "request": request})
            if step == 0:
                continue
            rid = request["id"]
            sm = http_get_json(f"{base_url}/bench/metrics")[kind][str(rid)]
            if sm["dsag_bytes"] != res["bytes"] or res["bytes"] != bokeh_frames[step - 1]["dsag_bytes"]:
                raise RuntimeError(f"{kind} payload length mismatch for id={rid}")
            t_req = res["t_req"]
            elapsed = res["t_buf"] - t_req
            rows.append(
                {
                    "id": rid,
                    "dsag_bytes": sm["dsag_bytes"],
                    "raw_bytes": sm["raw_bytes"],
                    "shaded_on_gpu": res["shaded_on_gpu"],
                    "req_to_server_ms": sm["s_req_in"] - offset_ms - t_req,
                    "server_dispatch_ms": sm["s_agg_start"] - sm["s_req_in"],
                    "aggregate_ms": sm["agg_ms"],
                    "encode_ms": sm["encode_ms"],
                    "prep_ms": sm["prep_ms"],
                    "write_ms": sm["write_ms"],
                    "net_recv_ms": res["t_buf"] - (sm["s_write_start"] - offset_ms),
                    "transport_total_ms": elapsed - sm["agg_ms"] - sm["encode_ms"],
                    "decode_ms": res["decode_ms"],
                    "gpu_upload_ms": res["gpu_upload_ms"],
                    "shade_ms": res["shade_ms"] + res["gpu_upload_ms"],
                    "blit_ms": res["blit_ms"],
                    "raf_paint_ms": res["raf_paint_ms"],
                    "total_immediate_ms": res["total_immediate_ms"],
                    "total_raf_ms": res["total_raf_ms"],
                }
            )
            if kind == "http":
                rows[-1].update(fetch_ms=elapsed, receive_ms=res["receive_ms"])
        controls[kind] = rows

    link.set_rate(cdp, 0)
    sync_after = pg.evaluate(CLOCK_SYNC_JS, 10)
    pg.close()

    if errors:
        raise RuntimeError(f"browser errors during {n_points} {width}x{height} {reduction} {mbits}Mbit: {errors}")

    def summarize(rows):
        keys = rows[0].keys() - {"id", "shaded_on_gpu"}
        return {"median": {k: median([r[k] for r in rows]) for k in sorted(keys)}, "frames": rows}

    return {
        "n_points": n_points,
        "frame": f"{width}x{height}",
        "width": width,
        "height": height,
        "reduction": reduction,
        "mbits": mbits,
        "repeats": repeats,
        "clock_sync": {
            "before_offset_ms": round(sync_before["offset_ms"], 3),
            "before_min_rtt_ms": round(sync_before["min_rtt_ms"], 3),
            "after_offset_ms": round(sync_after["offset_ms"], 3),
            "drift_ms": round(sync_after["offset_ms"] - sync_before["offset_ms"], 3),
        },
        "bokeh": summarize(bokeh_frames),
        **({"bokeh_direct": summarize(direct_frames)} if direct_frames else {}),
        **{kind: summarize(rows) for kind, rows in controls.items()},
    }


def inspect_wire(
    browser,
    base_url: str,
    bounds: tuple[float, float, float, float],
    frames: list[tuple[int, int]],
    reductions: list[str],
) -> list[dict[str, Any]]:
    """Capture CDP WebSocket frames (Network.enable) and verify opcode 1 vs 2 and exact wire bytes."""
    rows = []
    for width, height in frames:
        for reduction in reductions:
            pg = browser.new_page(viewport={"width": max(1800, width + 100), "height": max(1350, height + 100)})
            cdp = pg.context.new_cdp_session(pg)
            cdp.send("Network.enable")
            recv_frames: list[dict[str, Any]] = []

            def on_recv(ev, bucket=recv_frames):
                resp = ev["response"]
                op = resp["opcode"]
                raw = resp["payloadData"]
                nbytes = len(base64.b64decode(raw)) if op == 2 else len(raw.encode("utf-8"))
                bucket.append({"opcode": op, "bytes": nbytes, "preview": raw[:120] if op == 1 else "<binary>"})

            cdp.on("Network.webSocketFrameReceived", on_recv)

            pg.goto(f"{base_url}/app?w={width}&h={height}&agg={reduction}&bg=1")
            pg.wait_for_function("window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0", timeout=60_000)
            pg.evaluate(INSTRUMENT_JS)
            pg.wait_for_function(
                "() => { const d = window.__ds(); return d.r.stats.frames >= 1 && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }",
                timeout=60_000,
            )
            http_get_json(f"{base_url}/bench/metrics?clear=1")
            recv_frames.clear()

            xr, yr = view_ranges(bounds, 2)
            prev = pg.evaluate("() => window.__ds().r.stats.frames")
            pg.evaluate(
                """([xr, yr]) => {
                  const {view} = window.__ds()
                  view.frame.x_range.setv({start: xr[0], end: xr[1]})
                  view.frame.y_range.setv({start: yr[0], end: yr[1]})
                }""",
                [xr, yr],
            )
            pg.wait_for_function(
                "(n) => { const {r} = window.__ds(); return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished() }",
                arg=prev,
                timeout=60_000,
            )
            pg.wait_for_timeout(100)
            rid = pg.evaluate("() => window.__ds().r.model.aggregate_request.id")
            sm = http_get_json(f"{base_url}/bench/metrics")["bokeh"][str(rid)]

            # Identify the PATCH-DOC response frames (header with num_buffers=1 + metadata + content + buf_hdr + binary).
            bin_frames = [f for f in recv_frames if f["opcode"] == 2]
            text_frames = [f for f in recv_frames if f["opcode"] == 1]
            # Extract the 4 text frames of the PATCH-DOC carrying aggregate_response.
            patch_text_bytes = (
                sm["bokeh_header_bytes"]
                + sm["bokeh_metadata_bytes"]
                + sm["bokeh_content_bytes"]
                + sum(f["bytes"] for f in text_frames if f["preview"].startswith('{"id":'))
            )
            bin_bytes = bin_frames[0]["bytes"] if bin_frames else 0
            ws_wire_bytes = sm["ws_wire_bytes"]
            dsag_bytes = sm["dsag_bytes"]

            rows.append(
                {
                    "frame": f"{width}x{height}",
                    "reduction": reduction,
                    "dsag_bytes": dsag_bytes,
                    "raw_bytes": sm["raw_bytes"],
                    "cdp_binary_frames": len(bin_frames),
                    "cdp_binary_bytes": bin_bytes,
                    "cdp_patch_text_bytes": patch_text_bytes,
                    "tornado_ws_message_bytes": sm["ws_message_bytes"],
                    "tornado_ws_wire_bytes": ws_wire_bytes,
                    "overhead_bytes": ws_wire_bytes - dsag_bytes,
                    "overhead_pct": round((ws_wire_bytes - dsag_bytes) * 100.0 / dsag_bytes, 4),
                    "sample_text_frames": [f["preview"] for f in text_frames[:4]],
                }
            )
            pg.close()
    return rows


def measure_server_costs(
    browser,
    link: Link,
    bounds: tuple[float, float, float, float],
    *,
    width: int = 1600,
    height: int = 1200,
    reduction: str = "mean",
    mbits_list: list[float] = (0, 100, 20),
) -> dict[str, Any]:
    """Probe document lock contention, GIL pauses and retained Bytes values."""
    base_url = link.base_url
    out: dict[str, Any] = {"frame": f"{width}x{height}", "reduction": reduction}

    # 1. Memory held by Bytes values after 1, 5, 10 frames + peak allocation during send.
    pg = browser.new_page(viewport={"width": max(1800, width + 100), "height": max(1350, height + 100)})
    pg.goto(f"{base_url}/app?w={width}&h={height}&agg={reduction}&bg=1")
    pg.wait_for_function("window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0", timeout=60_000)
    pg.evaluate(INSTRUMENT_JS)
    pg.wait_for_function(
        "() => { const d = window.__ds(); return d.r.stats.frames >= 1 && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }",
        timeout=60_000,
    )

    mem_snapshots = []
    mem_snapshots.append({"after_frames": 1, **http_get_json(f"{base_url}/bench/probe?action=memory")})
    for step in range(2, 11):
        xr, yr = view_ranges(bounds, step)
        prev = pg.evaluate("() => window.__ds().r.stats.frames")
        pg.evaluate(
            """([xr, yr]) => {
              const {view} = window.__ds()
              view.frame.x_range.setv({start: xr[0], end: xr[1]})
              view.frame.y_range.setv({start: yr[0], end: yr[1]})
            }""",
            [xr, yr],
        )
        pg.wait_for_function(
            "(n) => { const {r} = window.__ds(); return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished() }",
            arg=prev,
            timeout=60_000,
        )
        if step in (5, 10):
            mem_snapshots.append({"after_frames": step, **http_get_json(f"{base_url}/bench/probe?action=memory")})

    dsag_size = mem_snapshots[-1]["sessions"][-1]["prop_bytes"] or (2 * 1024 * 1024)
    send_alloc = http_get_json(f"{base_url}/bench/probe?action=send_alloc&size={dsag_size}")
    out["memory"] = {"snapshots": mem_snapshots, "send_alloc": send_alloc}

    # 2. GIL pause jitter during aggregate+encode vs Bokeh property-set + serialize + WS write.
    http_get_json(f"{base_url}/bench/metrics?clear=1")
    http_get_json(f"{base_url}/bench/probe?action=gil_start")
    for step in range(5):
        xr, yr = view_ranges(bounds, step + 1)
        prev = pg.evaluate("() => window.__ds().r.stats.frames")
        pg.evaluate(
            """([xr, yr]) => {
              const {view} = window.__ds()
              view.frame.x_range.setv({start: xr[0], end: xr[1]})
              view.frame.y_range.setv({start: yr[0], end: yr[1]})
            }""",
            [xr, yr],
        )
        pg.wait_for_function(
            "(n) => { const {r} = window.__ds(); return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished() }",
            arg=prev,
            timeout=60_000,
        )
    gil_samples = http_get_json(f"{base_url}/bench/probe?action=gil_stop")["samples"]
    srv_bokeh = http_get_json(f"{base_url}/bench/metrics")["bokeh"]

    agg_enc_jitters = []
    bokeh_send_jitters = []
    idle_jitters = []
    windows_agg = [(m["s_agg_start"], m["s_enc_end"]) for m in srv_bokeh.values() if "s_agg_start" in m]
    windows_send = [(m["s_prop_set_start"], m["s_ws_send_end"]) for m in srv_bokeh.values() if "s_ws_send_end" in m]
    for ts, jit in gil_samples:
        if any(a <= ts <= b for a, b in windows_send):
            bokeh_send_jitters.append(jit)
        elif any(a <= ts <= b for a, b in windows_agg):
            agg_enc_jitters.append(jit)
        else:
            idle_jitters.append(jit)

    def jitter_stats(vals):
        if not vals:
            return {"count": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
        s = sorted(vals)
        return {
            "count": len(s),
            "median_ms": round(statistics.median(s), 3),
            "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 3),
            "max_ms": round(s[-1], 3),
        }

    out["gil"] = {
        "agg_encode": jitter_stats(agg_enc_jitters),
        "bokeh_send": jitter_stats(bokeh_send_jitters),
        "idle": jitter_stats(idle_jitters),
    }
    pg.close()

    # 3. Document lock hold time & concurrent next_tick_callback blocking:
    # compare background=True vs background=False across link speeds.
    lock_results = []
    for bg in (True, False):
        for mbits in mbits_list:
            pg = browser.new_page(viewport={"width": max(1800, width + 100), "height": max(1350, height + 100)})
            cdp = pg.context.new_cdp_session(pg)
            pg.goto(f"{link.url(mbits)}/app?w={width}&h={height}&agg={reduction}&bg={1 if bg else 0}")
            pg.wait_for_function("window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0", timeout=60_000)
            pg.evaluate(INSTRUMENT_JS)
            pg.wait_for_function(
                "() => { const d = window.__ds(); return d.r.stats.frames >= 1 && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }",
                timeout=60_000,
            )
            link.set_rate(cdp, mbits)
            http_get_json(f"{base_url}/bench/metrics?clear=1")

            lock_holds = []
            cb_waits = []
            sndbufs = []
            for step in range(5):
                xr, yr = view_ranges(bounds, step + 1)
                prev = pg.evaluate("() => window.__ds().r.stats.frames")
                http_get_json(f"{base_url}/bench/probe?action=arm_lock_probe&bg={1 if bg else 0}")
                pg.evaluate(
                    """([xr, yr]) => {
                      const {view} = window.__ds()
                      view.frame.x_range.setv({start: xr[0], end: xr[1]})
                      view.frame.y_range.setv({start: yr[0], end: yr[1]})
                    }""",
                    [xr, yr],
                )
                pg.wait_for_function(
                    "(n) => { const {r} = window.__ds(); return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished() }",
                    arg=prev,
                    timeout=120_000,
                )
                pg.wait_for_timeout(30)
                rid = pg.evaluate("() => window.__ds().r.model.aggregate_request.id")
                sm = http_get_json(f"{base_url}/bench/metrics")["bokeh"][str(rid)]
                probe = http_get_json(f"{base_url}/bench/probe?action=read_lock_probe")
                if bg:
                    # In background=True, doc lock is held during _handle_patch (dispatch) and
                    # again from done() -> _send_answer -> _send_pending_patches (send).
                    hold_ms = sm["s_ws_send_end"] - sm["s_prop_set_start"]
                else:
                    # In background=False, doc lock is held continuously across agg + encode + send.
                    hold_ms = sm["s_ws_send_end"] - sm["s_ws_patch_in"]
                lock_holds.append(round(hold_ms, 3))
                sndbufs.append(sm.get("so_sndbuf_after"))
                if probe["wait_ms"] is not None:
                    cb_waits.append(probe["wait_ms"])

            lock_results.append(
                {
                    "background": bg,
                    "mbits": mbits,
                    "doc_lock_hold_ms_median": median(lock_holds),
                    "doc_lock_hold_ms_max": round(max(lock_holds), 3),
                    "concurrent_callback_wait_ms_median": median(cb_waits),
                    "concurrent_callback_wait_ms_max": round(max(cb_waits), 3) if cb_waits else None,
                    "doc_lock_hold_ms": lock_holds,
                    "concurrent_callback_wait_ms": [round(w, 3) for w in cb_waits],
                    "so_sndbuf_after": sndbufs,
                }
            )
            link.set_rate(cdp, 0)
            pg.close()
    out["doc_lock"] = lock_results
    return out


# ---------------------------------------------------------------------------
# Markdown formatter
# ---------------------------------------------------------------------------


def format_markdown(data: dict[str, Any]) -> str:
    def link_label(mbits):
        return f"{mbits:g} Mbit" if mbits else "localhost"

    def config_cells(row):
        points = f"{row['n_points']:.0e}".replace("+0", "")
        return f"| {points} | {row['frame']} | {row['reduction']} | {link_label(row['mbits'])} |"

    lines: list[str] = []
    shaper = data["config"]["shaper"]
    lines.append(f"## Bokeh WebSocket stages (median ms, {shaper} shaping)")
    lines.append("")
    lines.append(
        "| points | frame | reduction | link | DSAG KiB | req->srv | disp | agg | enc | bk prep | net+rx | decode | rAF1 | shade | rAF2 | blit | total |"
    )
    lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data["runs"]:
        m = r["bokeh"]["median"]
        lines.append(
            f"{config_cells(r)} {m['dsag_bytes'] / 1024:.0f} "
            f"| {m['req_to_server_ms']:.1f} | {m['server_dispatch_ms']:.1f} | {m['aggregate_ms']:.1f} "
            f"| {m['encode_ms']:.1f} | {m['bokeh_prep_ms']:.1f} | {m['net_recv_ms']:.1f} "
            f"| {m['decode_ms']:.1f} | {m['raf_pre_shade_ms']:.1f} | {m['shade_ms']:.1f} "
            f"| {m['raf_post_shade_ms']:.1f} | {m['blit_ms']:.1f} | {m['total_ms']:.1f} |"
        )

    lines.append("")
    lines.append(f"## Transport comparison (median ms, {shaper} shaping)")
    lines.append("")
    lines.append(
        "| points | frame | reduction | link | DSAG KiB | payload/rate | Bokeh tx | raw WS tx | HTTP tx | tx diff | HTTP rx | Bokeh total | HTTP total (rAF) | HTTP total (imm) |"
    )
    lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in data["runs"]:
        bm = r["bokeh"]["median"]
        hm = r["http"]["median"]
        floor = f"{bm['dsag_bytes'] * 8 / (r['mbits'] * 1000):.1f}" if r["mbits"] else "-"
        diff = bm["transport_total_ms"] - hm["transport_total_ms"]
        lines.append(
            f"{config_cells(r)} {bm['dsag_bytes'] / 1024:.0f} "
            f"| {floor} | {bm['transport_total_ms']:.1f} | {r['raw_ws']['median']['transport_total_ms']:.1f} "
            f"| {hm['transport_total_ms']:.1f} | {diff:+.1f} | {hm['receive_ms']:.1f} "
            f"| {bm['total_ms']:.1f} | {hm['total_raf_ms']:.1f} | {hm['total_immediate_ms']:.1f} |"
        )

    direct = [r for r in data["runs"] if "bokeh_direct" in r]
    if direct:
        lines.extend(
            [
                "",
                "## Paint scheduling: current renderer vs shading straight from on_response (localhost, median ms)",
                "",
                "| points | frame | reduction | rAF1 | rAF2 | total | direct rAF1 | direct rAF2 | direct total | saved |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in direct:
            m, d = r["bokeh"]["median"], r["bokeh_direct"]["median"]
            points = f"{r['n_points']:.0e}".replace("+0", "")
            lines.append(
                f"| {points} | {r['frame']} | {r['reduction']} | {m['raf_pre_shade_ms']:.1f} "
                f"| {m['raf_post_shade_ms']:.1f} | {m['total_ms']:.1f} | {d['raf_pre_shade_ms']:.1f} "
                f"| {d['raf_post_shade_ms']:.1f} | {d['total_ms']:.1f} | {m['total_ms'] - d['total_ms']:.1f} |"
            )

    if data.get("wire"):
        lines.append("")
        lines.append("## Wire bytes: Bokeh WebSocket vs DSAG v1 payload")
        lines.append("")
        lines.append(
            "| frame | reduction | raw MB | DSAG bytes | binary frames | CDP binary bytes | WS wire bytes | overhead bytes | overhead % |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for w in data["wire"]:
            lines.append(
                f"| {w['frame']} | {w['reduction']} | {w['raw_bytes'] / 1e6:.2f} | {w['dsag_bytes']:,} "
                f"| {w['cdp_binary_frames']} | {w['cdp_binary_bytes']:,} | {w['tornado_ws_wire_bytes']:,} "
                f"| {w['overhead_bytes']:,} | {w['overhead_pct']:.4f}% |"
            )

    lines.extend(
        [
            "",
            "## Main run: individual Bokeh sends (ms, background=True)",
            "",
            "| points | frame | reduction | link | DSAG KiB | SO_SNDBUF KiB | WS write | lock interval during send |",
            "|---:|---|---|---|---:|---:|---|---|",
        ]
    )
    for r in data["runs"]:
        samples = []
        bk = r["bokeh"]
        for key in ("ws_write_ms", "doc_lock_send_ms"):
            values = bk[key] if key in bk else [round(f[key], 3) for f in bk["frames"]]
            samples.append(", ".join(f"{v:.1f}" for v in values))
        sndbuf = bk["median"].get("so_sndbuf_after")
        sndbuf = f"{sndbuf / 1024:.0f}" if sndbuf else "-"
        lines.append(
            f"{config_cells(r)} {bk['median']['dsag_bytes'] / 1024:.0f} | {sndbuf} | {samples[0]} | {samples[1]} |"
        )

    if data.get("server_costs"):
        sc = data["server_costs"]
        lines.append("")
        lines.append(f"## Server-side costs ({sc['frame']} {sc['reduction']})")
        lines.append("")
        lines.append(
            "| background | link | lock interval per frame (ms) | concurrent callback wait per frame (ms) | SO_SNDBUF KiB |"
        )
        lines.append("|---|---|---|---|---:|")
        for row in sc["doc_lock"]:
            link = link_label(row["mbits"])
            sndbuf = [b for b in row.get("so_sndbuf_after", []) if b]
            lines.append(
                f"| {row['background']} | {link} | {', '.join(f'{v:.1f}' for v in row['doc_lock_hold_ms'])} "
                f"| {', '.join(f'{v:.1f}' for v in row['concurrent_callback_wait_ms'])} "
                f"| {f'{statistics.median(sndbuf) / 1024:.0f}' if sndbuf else '-'} |"
            )
        lines.append("")
        gil = sc["gil"]
        lines.append(
            f"GIL jitter (0.5 ms watchdog): agg+encode med={gil['agg_encode']['median_ms']} ms "
            f"(max {gil['agg_encode']['max_ms']} ms), bokeh send med={gil['bokeh_send']['median_ms']} ms "
            f"(max {gil['bokeh_send']['max_ms']} ms), idle med={gil['idle']['median_ms']} ms "
            f"(max {gil['idle']['max_ms']} ms)."
        )
        sa = sc["memory"]["send_alloc"]
        snaps = sc["memory"]["snapshots"]
        lines.append(
            "Memory: after 1/5/10 frames live DSAG buffers = "
            + "/".join(
                f"{s['live_dsag_count']} ({s['live_dsag_bytes'] / 1024:.0f} KiB, {s['active_sessions']} sessions)"
                for s in snaps
            )
            + f"; serialize+emulated WS copy peak = {sa['tracemalloc_peak_bytes'] / 1024:.0f} KiB "
            f"({sa['peak_ratio']:.2f}x payload, serialize {sa['serialize_ms']:.2f} ms, frame copy {sa['ws_frame_copy_ms']:.2f} ms)."
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--serve-n", type=int, default=1_000_000, help=argparse.SUPPRESS)
    ap.add_argument("--serve-port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--value-dtype", choices=("float32", "float64"), default=None)
    ap.add_argument("--sizes", type=lambda s: int(float(s)), nargs="+", default=list(DEFAULT_SIZES))
    ap.add_argument("--frames", nargs="+", default=list(DEFAULT_FRAMES))
    ap.add_argument("--reductions", nargs="+", choices=REDUCTIONS, default=list(REDUCTIONS))
    ap.add_argument("--mbits", type=float, nargs="+", default=list(DEFAULT_MBITS), help="0 is unthrottled localhost")
    ap.add_argument("--shaper", choices=("proxy", "cdp"), default="proxy", help="TCP download pacing or CDP emulation")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--skip-wire", action="store_true")
    ap.add_argument("--skip-server-costs", action="store_true")
    ap.add_argument("--out", type=Path, help="Save medians, per-frame lock/write timings and probes")
    ap.add_argument("--frames-out", type=Path, help="Save full results including all per-frame traces")
    ap.add_argument("--markdown", type=Path, help="Format a saved JSON results file as Markdown and exit")
    args = ap.parse_args()

    if args.serve:
        run_server(args.serve_n, args.serve_port, args.value_dtype)
        return

    if args.markdown:
        print(format_markdown(json.loads(args.markdown.read_text())))
        return

    if args.repeats < 1 or min(args.mbits) < 0:
        ap.error("need at least one repeat and nonnegative rates")
    if max(args.sizes) > 10_000_000:
        ap.error("limit the benchmark to 1e7 points")
    if args.frames_out and args.out and args.frames_out.resolve() == args.out.resolve():
        ap.error("use separate paths for --out and --frames-out")
    if max(args.sizes) > 1_000_000:
        avail_gb = psutil.virtual_memory().available / 2**30
        if avail_gb < 8.0:
            raise SystemExit(f"Need >= 8 GB available RAM for >1e6 points, only {avail_gb:.1f} GB available")

    from playwright.sync_api import sync_playwright

    parsed_frames = [parse_frame(f) for f in args.frames]
    results: dict[str, Any] = {
        "schema": "datashader-rs/bench-transport",
        "version": 2,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        },
        "config": {
            "sizes": args.sizes,
            "frames": args.frames,
            "reductions": args.reductions,
            "mbits": args.mbits,
            "shaper": args.shaper,
            "repeats": args.repeats,
            "value_dtype": args.value_dtype or "default (float32 with origin)",
        },
        "runs": [],
        "wire": [],
        "server_costs": None,
    }

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GPU_ARGS)
        results["chromium_version"] = browser.version

        for n_idx, n_points in enumerate(args.sizes):
            port = free_port()
            proc = start_server_proc(n_points, port, args.value_dtype)
            base_url = f"http://127.0.0.1:{port}"
            try:
                meta = http_get_json(f"{base_url}/bench/metrics")
                bounds = tuple(meta["bounds"])
                link = Link(base_url, meta["proxy_port"], args.shaper)
                results["bokeh_version"] = meta["bokeh_version"]
                results["value_dtype"] = meta["value_dtype"]

                if "adapter" not in results:
                    apg = browser.new_page()
                    apg.goto(f"{base_url}/bench/clock")
                    results["adapter"] = apg.evaluate(ADAPTER_JS)
                    apg.close()

                for width, height in parsed_frames:
                    for reduction in args.reductions:
                        for mbits in args.mbits:
                            row = measure_config(
                                browser,
                                link,
                                bounds,
                                n_points=n_points,
                                width=width,
                                height=height,
                                reduction=reduction,
                                mbits=mbits,
                                repeats=args.repeats,
                            )
                            results["runs"].append(row)
                            bm = row["bokeh"]["median"]
                            hm = row["http"]["median"]
                            label = "local" if mbits == 0 else f"{mbits:g}M"
                            print(
                                f"n={n_points:>8d} {width:4d}x{height:<4d} {reduction:<9s} {label:<5s} "
                                f"dsag={bm['dsag_bytes'] / 1024:6.0f}KiB "
                                f"agg={bm['aggregate_ms']:5.1f} enc={bm['encode_ms']:5.1f} "
                                f"bk_prep={bm['bokeh_prep_ms']:4.1f} net={bm['net_recv_ms']:6.1f} "
                                f"dec={bm['decode_ms']:5.1f} raf={bm['raf_pre_shade_ms']:4.1f} "
                                f"shd={bm['shade_ms']:4.1f} pnt={bm['paint_ms']:4.1f} "
                                f"tot={bm['total_ms']:6.1f}ms | "
                                f"tx_bk={bm['transport_total_ms']:6.1f} tx_http={hm['transport_total_ms']:6.1f} "
                                f"tx_raw={row['raw_ws']['median']['transport_total_ms']:6.1f}ms",
                                flush=True,
                            )

                if args.shaper == "proxy" and any(args.mbits):
                    results["proxy_so_rcvbuf"] = http_get_json(f"{base_url}/bench/metrics")["proxy_so_rcvbuf"]

                # Run wire inspection & server cost probes on the largest size.
                if n_idx == len(args.sizes) - 1:
                    if not args.skip_wire:
                        results["wire"] = inspect_wire(browser, base_url, bounds, parsed_frames, args.reductions)
                    if not args.skip_server_costs:
                        cost_w, cost_h = parsed_frames[-1]
                        cost_red = "mean" if "mean" in args.reductions else args.reductions[-1]
                        results["server_costs"] = measure_server_costs(
                            browser,
                            link,
                            bounds,
                            width=cost_w,
                            height=cost_h,
                            reduction=cost_red,
                            mbits_list=args.mbits,
                        )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        browser.close()

    if args.frames_out:
        args.frames_out.parent.mkdir(parents=True, exist_ok=True)
        args.frames_out.write_text(json.dumps(results, indent=2) + "\n")
    if args.out:
        for row in results["runs"]:
            frames = row["bokeh"].pop("frames")
            for key in ("ws_write_ms", "doc_lock_send_ms"):
                row["bokeh"][key] = [round(frame[key], 3) for frame in frames]
            for kind in ("bokeh_direct", "http", "raw_ws"):
                row.get(kind, {}).pop("frames", None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nWrote {args.out}", flush=True)
    print("\n" + format_markdown(results))


class DownloadProxy:
    """Pace each downstream TCP stream, including existing WebSocket connections."""

    def __init__(self, port: int):
        self.port = port
        self.bytes_per_second = 0.0
        self.rcvbuf = None

    async def relay(self, reader, writer, downstream):
        loop = asyncio.get_running_loop()
        credit = 0.0
        while True:
            start = loop.time()
            chunk = await reader.read(32768)
            if not chunk:
                writer.close()
                return
            if downstream and self.bytes_per_second:
                # Charge before forwarding, including the first chunk. Only a late timer
                # earns credit (at most one chunk); idle time cannot bank a burst.
                now = loop.time()
                duration = len(chunk) / self.bytes_per_second
                deadline = now + duration - max(0, credit - (now - start))
                await asyncio.sleep(deadline - now)
                credit = min(duration, max(0, loop.time() - deadline))
            writer.write(chunk)
            await writer.drain()

    async def connect(self, client_reader, client_writer):
        server_writer = None
        try:
            server_reader, server_writer = await asyncio.open_connection("127.0.0.1", self.port, limit=32768)
            # Bound read-ahead so the proxy can't swallow a whole large response.
            upstream = server_writer.get_extra_info("socket")
            upstream.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            self.rcvbuf = upstream.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            # Closing the page can reset Chromium's speculative connections.
            with suppress(BrokenPipeError, ConnectionResetError):
                await asyncio.gather(
                    self.relay(client_reader, server_writer, False),
                    self.relay(server_reader, client_writer, True),
                )
        finally:
            client_writer.close()
            if server_writer:
                server_writer.close()


class Link:
    def __init__(self, base_url, proxy_port, shaper):
        self.base_url = base_url
        self.proxy_url = f"http://127.0.0.1:{proxy_port}" if shaper == "proxy" else None

    def url(self, mbits):
        return self.proxy_url if mbits and self.proxy_url else self.base_url

    def set_rate(self, cdp, mbits):
        if self.proxy_url:
            http_get_json(f"{self.base_url}/bench/probe?action=rate&mbits={mbits}")
        else:
            rate = mbits * 1e6 / 8 if mbits else -1
            cdp.send(
                "Network.emulateNetworkConditions",
                {"offline": False, "latency": 0, "downloadThroughput": rate, "uploadThroughput": rate},
            )


if __name__ == "__main__":
    main()
