"""Measure per-frame server transport latency for datashader-bokeh vs HTTP and raw WebSocket.

Runs a real Bokeh server (same Tornado stack as ``bokeh serve``) and headless Chromium over
localhost and a rate-limited TCP proxy (e.g. 100 Mbit/s and 20 Mbit/s) on a synthetic
5-category Gaussian mixture (census-like) at 1e6 and 1e7 points, 800x600 and 1600x1200 frames,
and reductions ``count``, ``mean``, ``count_cat`` and ``color_sum``.

What it measures:
1. Per-frame stage breakdown (request to server, server dispatch, aggregate, encode, Bokeh
   property set + serialize, wire transfer + BokehJS receive, Web Worker decode, rAF wait
   before shade, GPU upload + shade, paint) using browser ``performance.mark`` and server
   ``time.perf_counter`` aligned with Cristian's algorithm on ``GET /bench/clock``.
2. How Bokeh ships ``Bytes`` (``aggregate_response``): the WebSocket frames Chromium received
   (CDP ``Network.webSocketFrameReceived``) around each DSAG buffer, and Tornado's
   ``_wire_bytes_out`` vs the DSAG v1 payload size.
3. Plain HTTP and binary WebSocket controls on the same Tornado server. Both replay the
   renderer's requests and decode and shade the results with datashader-js.
4. Server-side costs Bokeh adds while sending an answer: ``ServerSession._lock`` hold time and
   concurrent callback blocking (``background=True`` and ``background=False``), where the
   unsent bytes sit when the write returns, scheduler jitter during aggregate/encode vs Bokeh
   send, retained buffers and the live DSAG copies along the real send path.
5. On localhost, a second Bokeh pass that starts shading straight from ``on_response()``
   instead of waiting for a repaint, to measure what removing that paint hop would save.

The timed passes run inside the page: the app page loads ``/bench/driver.js``, which pans,
waits for each frame, runs the controls and posts its marks back to the server. Chromium is
Playwright's headless shell started with Playwright's switches but no DevTools connection,
because an attached Playwright client enables the ``Network`` domain and makes Chromium
copy every WebSocket frame, base64-encoded, to the driver. With ``--devtools-control`` each
localhost configuration also runs the same in-page job under Playwright, as a control.
Wire capture and the server probes use Playwright.

The proxy paces every byte the server sends to Chromium over real TCP, so HTTP, raw WebSocket
and Bokeh WebSocket all see the same backpressure.

Run from the repository root after ``pixi run build``. The task takes the exclusive browser
lock and sets a one-hour timeout. --out saves medians and summaries; use --frames-out PATH
for the full per-frame trace.

    scripts/check-mem.sh 8 && pixi run --frozen bench-transport --devtools-control \\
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
import itertools
import json
import math
import os
import platform
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import types
import urllib.request
import uuid
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

try:
    import fcntl
    import termios
except ImportError:
    fcntl = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]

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

WINDOW_SIZE = (1800, 1350)

# Playwright 1.5x's Chromium launch switches (chromiumSwitches plus its headless flags), so the
# detached browser runs with the same configuration as a Playwright-launched one.
PLAYWRIGHT_SWITCHES = (
    "--disable-field-trial-config",
    "--disable-background-networking",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-back-forward-cache",
    "--disable-breakpad",
    "--disable-component-extensions-with-background-pages",
    "--disable-component-update",
    "--no-default-browser-check",
    "--disable-default-apps",
    "--disable-dev-shm-usage",
    "--disable-edgeupdater",
    "--disable-extensions",
    "--disable-features=AvoidUnnecessaryBeforeUnloadCheckSync,DestroyProfileOnBrowserClose,HttpsUpgrades,"
    "HttpsFirstBalancedModeAutoEnable,LensOverlay,MediaRouter,PaintHolding,ThirdPartyStoragePartitioning,"
    "AvoidCorsURLLoaderRestartOnRedirect,TcpPortRandomizationWin,OptimizationHints,NetworkTimeServiceQuerying,"
    "AimEnabled,PreconnectToSearch,msForceBrowserSignIn,msEdgeUpdateLaunchServicesPreferredVersion",
    "--enable-features=CDPScreenshotNewSurface,SkipListAccountsWithoutGaiaCookies",
    "--allow-pre-commit-input",
    "--disable-hang-monitor",
    "--disable-ipc-flooding-protection",
    "--disable-popup-blocking",
    "--disable-prompt-on-repost",
    "--disable-renderer-backgrounding",
    "--disable-updater-scheduler",
    "--force-color-profile=srgb",
    "--metrics-recording-only",
    "--no-first-run",
    "--password-store=basic",
    "--use-mock-keychain",
    "--no-service-autorun",
    "--disable-search-engine-choice-screen",
    "--unsafely-disable-devtools-self-xss-warnings",
    "--enable-unsafe-swiftshader",
    "--edge-skip-compat-layer-relaunch",
    "--disable-stack-profiler",
    "--disable-infobars",
    "--disable-sync",
    "--do-not-de-elevate",
    "--headless",
    "--hide-scrollbars",
    "--mute-audio",
    "--blink-settings=primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4",
    "--no-sandbox",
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
    const key = JSON.stringify([r.server_seq, r.shade_options(), r.highlight_key()])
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
      ;(m.responses ??= []).push({t: m.t_resp_arrived, bytes: buf.byteLength})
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
      const m = ensure(id)
      m.t_shade_start = performance.now()
      m.shades = (m.shades ?? 0) + 1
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


DRIVER_MAIN_JS = """
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve))

async function waitFor(pred, timeout, what) {
  const t0 = performance.now()
  while (true) {
    try { if (pred()) return } catch {}
    if (performance.now() - t0 > timeout) throw new Error(`timed out waiting for ${what}`)
    await nextFrame()
  }
}

const settled = (n) => {
  const {r} = window.__ds()
  return r.stats.frames > n && !r.busy && r.stats.drawn == r.stats.frames && r.has_finished()
}

const setRate = (mbits, rtt_ms = 0) => fetch(`/bench/probe?action=rate&mbits=${mbits}&rtt_ms=${rtt_ms}`, {cache: 'no-store'})

async function panTo([xr, yr]) {
  const {r, view} = window.__ds()
  const prev = r.stats.frames
  const t_set_view = performance.now()
  view.frame.x_range.setv({start: xr[0], end: xr[1]})
  view.frame.y_range.setv({start: yr[0], end: yr[1]})
  await waitFor(() => settled(prev), 120000, 'frame')
  // Let the deferred transfer property update (setTimeout 0) go out.
  await sleep(30)
  return t_set_view
}

function showing([xr, yr]) {
  const {frame} = window.__ds().view
  const close = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))
  return close(frame.x_range.start, xr[0]) && close(frame.x_range.end, xr[1]) &&
    close(frame.y_range.start, yr[0]) && close(frame.y_range.end, yr[1])
}

async function pass(views, reset) {
  // A pass must start from a different view, or its first pan would not send a request.
  if (showing(views[0])) await panTo(reset)
  const frames = []
  for (const v of views) {
    const t_set_view = await panTo(v)
    const {r} = window.__ds()
    const req = r.model.aggregate_request
    const m = window.__tx_marks.get(req?.id)
    frames.push({
      id: req?.id,
      t_set_view,
      request: JSON.parse(JSON.stringify(req)),
      mark: m ? {...m} : null,
      transfer: r.model.transfer ? {...r.model.transfer} : null,
    })
  }
  return frames
}

// Drags: each sets cfg.steps views cfg.step_ms apart without waiting for frames, as a hand
// dragging the plot does, then waits until the last view's frames are drawn and rests.
async function runDrags(cfg) {
  const drags = []
  for (const views of cfg.drags) {
    const steps = []
    for (const [xr, yr] of views) {
      const {view} = window.__ds()
      steps.push(performance.now())
      view.frame.x_range.setv({start: xr[0], end: xr[1]})
      view.frame.y_range.setv({start: yr[0], end: yr[1]})
      await sleep(cfg.step_ms)
    }
    const t_end = performance.now()
    await waitFor(() => settled(0), 120000, 'drag to settle')
    await sleep(cfg.rest_ms)
    drags.push({steps, t_end})
  }
  const {r} = window.__ds()
  return {drags, marks: [...window.__tx_marks.values()], stats: {link_mbps: r.stats.link_mbps, frame_caps: r.stats.frame_caps}}
}

async function runJob(cfg) {
  await waitFor(() => window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0, 60000, 'Bokeh')
  await waitFor(() => { instrument(); return true }, 60000, 'renderer view')
  await waitFor(() => settled(0), 60000, 'first frame')
  const sync_before = await clockSync(20)
  if (!cfg.drags) await setRate(cfg.mbits, cfg.rtt_ms ?? 0)
  if (cfg.drags) {
    const out = await runDrags(cfg)
    await setRate(0)
    return {sync_before, ...out}
  }
  const bokeh = await pass(cfg.views, cfg.reset)
  let direct = null
  if (cfg.direct) {
    window.__direct_render = true
    direct = await pass(cfg.views, cfg.reset)
    window.__direct_render = false
  }
  const controls = {}
  for (const kind of ['http', 'raw_ws']) {
    controls[kind] = []
    for (const f of bokeh) controls[kind].push(await runControl({kind, request: f.request}))
  }
  await setRate(0)
  const sync_after = await clockSync(10)
  const page = {inner: [innerWidth, innerHeight], dpr: devicePixelRatio, webdriver: navigator.webdriver}
  return {sync_before, sync_after, bokeh, direct, controls, page}
}

const job = new URLSearchParams(location.search).get('job')
if (job) {
  const errors = []
  addEventListener('error', e => errors.push(String(e.message)))
  addEventListener('unhandledrejection', e => errors.push(String(e.reason?.stack ?? e.reason)))
  const consoleError = console.error
  console.error = (...args) => { errors.push(args.map(String).join(' ')); consoleError(...args) }
  let result = null
  try {
    const cfg = await (await fetch(`/bench/job?id=${job}`, {cache: 'no-store'})).json()
    result = await runJob(cfg)
  } catch (e) {
    errors.push(String(e?.stack ?? e))
  }
  await fetch(`/bench/job?id=${job}`, {method: 'POST', body: JSON.stringify({result, errors})})
}
"""

DRIVER_JS = "\n".join(
    [
        f"const instrument = {INSTRUMENT_JS}",
        f"const clockSync = {CLOCK_SYNC_JS}",
        f"const runControl = {CONTROL_BENCH_JS}",
        DRIVER_MAIN_JS,
    ]
)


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


def dsag_id(buf: Any) -> int | None:
    """Return the frame ID from a DSAG header buffer, or None for other values."""
    if isinstance(buf, bytes | bytearray | memoryview) and len(buf) >= 32 and buf[:4] == b"DSAG":
        return int(struct.unpack_from("<Q", buf, 24)[0])
    return None


def install_response_timing(renderer_cls, tracked_renderers, *, record, on_before=None, on_after=None):
    """Time ``aggregate_response`` property assignments on tracked renderers across both
    foreground (``_send_answer``) and background (``send``) paths, keyed by DSAG frame ID."""
    orig_setattr = renderer_cls.__setattr__

    def timed_setattr(self, name, value):
        if name == "aggregate_response" and self in tracked_renderers:
            rid = dsag_id(value)
            if rid is not None:
                if on_before is not None:
                    on_before(rid, value)
                t0 = time.perf_counter() * 1000.0
                orig_setattr(self, name, value)
                t1 = time.perf_counter() * 1000.0
                if on_after is not None:
                    on_after(rid, value)
                record(rid, s_prop_set_start=t0, s_prop_set_end=t1)
                return
        orig_setattr(self, name, value)

    renderer_cls.__setattr__ = timed_setattr
    return lambda: setattr(renderer_cls, "__setattr__", orig_setattr)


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
    from tornado.websocket import WebSocketHandler, WebSocketProtocol13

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
    jobs: dict[str, dict[str, Any]] = {}
    send_trace: dict[str, Any] = {
        "armed": False,
        "rid": None,
        "points": {},
        "done": False,
        "mode": "scan",
        "renderer": None,
    }

    def describe_holder(ref) -> str | None:
        """Name a referrer, closures by their function. Tuples are skipped: the scan's own
        iteration creates them, and closure tuples are reached through their cells."""
        if isinstance(ref, tuple | types.FrameType | list):
            return None
        if isinstance(ref, types.CellType):
            for tup in gc.get_referrers(ref):
                if not isinstance(tup, tuple):
                    continue
                for fn in gc.get_referrers(tup):
                    if isinstance(fn, types.FunctionType) and fn.__closure__ is tup:
                        return f"closure of {fn.__qualname__}"
        return type(ref).__name__

    def live_dsag(**named) -> dict[str, Any]:
        """DSAG bytes not yet freed (gc-tracked referrers, cyclic garbage included) plus
        ``named`` locals. Copies belonging to the traced session are listed with their roles
        and referrers; other sessions' current responses are only counted."""
        found = {}
        for container in gc.get_objects():
            for ref in gc.get_referents(container):
                if type(ref) is bytes and len(ref) >= 96 and ref[:4] == b"DSAG":
                    found[id(ref)] = ref
        for obj in named.values():
            if isinstance(obj, bytes) and obj[:4] == b"DSAG":
                found[id(obj)] = obj
        own = send_trace["renderer"].aggregate_response
        others = {id(e["renderer"].aggregate_response) for e in active_sessions} - {id(own)}
        rows = []
        n_others = 0
        for obj in list(found.values()):
            if id(obj) in others:
                n_others += 1
                continue
            roles = [name for name, o in named.items() if o is obj]
            if obj is own:
                roles.append("property")
            holders = set()
            for ref in gc.get_referrers(obj):
                if ref is not found and ref is not named:
                    holders.add(describe_holder(ref))
            holders.discard(None)
            rows.append(
                {
                    "bytes": len(obj),
                    "id": struct.unpack_from("<Q", obj, 24)[0],
                    "roles": roles,
                    "holders": sorted(holders),
                }
            )
        rows.sort(key=lambda row: (-row["id"], -row["bytes"]))
        return {"own": rows, "other_sessions_current": n_others}

    def trace_point(rid, name, **named):
        if send_trace["rid"] == rid and not send_trace["done"] and send_trace["mode"] == "scan":
            send_trace["points"][name] = {"t_ms": time.perf_counter() * 1000.0, **live_dsag(**named)}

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
                rid = dsag_id(getattr(ev, "new", None))
                if rid is not None:
                    return rid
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
                hop = proxy.conns.get(sock.getpeername()[1]) if sock is not None else None
                forwarded0 = hop["forwarded"] if hop else None
                await connection.send_message(message)
                if sock is not None and sock.fileno() != -1:
                    sndbuf.update(buffered_at_write_end(sock, hop, forwarded0))
                if w0 is not None:
                    wire_delta += ws_conn._wire_bytes_out - w0
                if m0 is not None:
                    msg_delta += ws_conn._message_bytes_out - m0
                if sock is not None and sock.fileno() != -1:
                    sndbuf["so_sndbuf_after"] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        t_send_end = time.perf_counter() * 1000.0
        if send_trace["rid"] == rid and not send_trace["done"]:
            trace_point(rid, "write_complete")
            if send_trace["mode"] == "malloc":
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                send_trace.update(
                    traced_new_current=current, traced_new_peak=peak, dsag_bytes=bokeh_metrics[rid]["dsag_bytes"]
                )
            send_trace["done"] = True
        record_bokeh(
            rid,
            s_send_pending_start=t_ser_call,
            s_ws_send_start=t_send_start,
            s_ws_send_end=t_send_end,
            ws_wire_bytes=wire_delta,
            ws_message_bytes=msg_delta,
            **sndbuf,
        )

    orig_write_frame = WebSocketProtocol13._write_frame

    def traced_write_frame(self, fin, opcode, data, flags=0):
        if opcode == 0x2 and send_trace["rid"] is not None and not send_trace["done"] and data[:4] == b"DSAG":
            trace_point(struct.unpack_from("<Q", data, 24)[0], "write_frame_entry", data=data)
        return orig_write_frame(self, fin, opcode, data, flags)

    tracked_renderers: weakref.WeakSet[DatashaderRenderer] = weakref.WeakSet()

    def before_prop_set(rid, buf):
        if send_trace["rid"] == rid and not send_trace["done"]:
            trace_point(rid, "send_answer_entry", result=buf)
            if send_trace["mode"] == "malloc":
                tracemalloc.start()

    def after_prop_set(rid, buf):
        if send_trace["rid"] == rid and not send_trace["done"]:
            trace_point(rid, "after_property_set", result=buf)

    restore_renderer_setattr = install_response_timing(
        DatashaderRenderer,
        tracked_renderers,
        record=record_bokeh,
        on_before=before_prop_set,
        on_after=after_prop_set,
    )

    WebSocketProtocol13._write_frame = traced_write_frame
    bk_session.ServerSession._handle_patch = patched_handle_patch
    bk_session.ServerSession._send_pending_patches = patched_send_pending
    bk_session._serialize_patches = timed_serialize_patches

    def buffered_at_write_end(sock, hop, forwarded0) -> dict[str, int]:
        """Where the response's bytes are when Tornado's write returns: the proxy's upstream
        receive queue, the chunk the proxy is pacing and what it passed on to Chromium during
        the write. The rest can only be in the server socket's send buffer. The server
        socket's unacknowledged byte count is recorded too."""
        out: dict[str, int] = {}
        if sys.platform == "darwin":
            out["server_nwrite_bytes"] = sock.getsockopt(socket.SOL_SOCKET, 0x1024)  # SO_NWRITE: unacknowledged bytes
        elif fcntl is not None and termios is not None and hasattr(termios, "TIOCOUTQ"):
            out["server_nwrite_bytes"] = struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, b"\0" * 4))[0]
        if hop is not None:
            if fcntl is not None and termios is not None and hasattr(termios, "FIONREAD"):
                out["proxy_queued_bytes"] = struct.unpack(
                    "i", fcntl.ioctl(hop["sock"].fileno(), termios.FIONREAD, b"\0" * 4)
                )[0]
            out.update(
                proxy_in_hand_bytes=hop["in_hand"],
                proxy_forwarded_bytes=hop["forwarded"] - forwarded0,
            )
        return out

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
                self._samples.append((t0 * 1000.0, t1 * 1000.0))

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
        # The adaptive frame cap is off unless asked for, so the per-frame passes get full frames.
        cap = args.get("cap", "0") == "1"
        if "job" in args:
            doc.template = '{% block postamble %}<script type="module" src="/bench/driver.js"></script>{% endblock %}'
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
            server_move_transfer_ms=150 if cap else None,
            server_rest_transfer_ms=1000 if cap else None,
            server_color_sum_categories=sums_min,
            backend=backend,
        )
        orig_answer = r._answer

        def timed_answer(request):
            if isinstance(request, dict) and isinstance(request.get("id"), int):
                record_bokeh(request["id"], s_answer_in=time.perf_counter() * 1000.0)
            return orig_answer(request)

        r._answer = timed_answer

        def callback(req):
            rid = int(req["id"])
            t0 = time.perf_counter() * 1000.0
            grid = svc.aggregate(req)
            t1 = time.perf_counter() * 1000.0
            buf = svc.encode(grid, req)
            t2 = time.perf_counter() * 1000.0
            hdr = dsag_header(buf)
            if send_trace["armed"]:
                send_trace.update(armed=False, rid=rid, renderer=r)
                trace_point(rid, "after_encode", encoded=buf)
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

        tracked_renderers.add(r)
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

    class DriverHandler(RequestHandler):
        def get(self):
            self.set_header("Content-Type", "text/javascript")
            self.set_header("Cache-Control", "no-store")
            self.write(DRIVER_JS)

    class JobHandler(RequestHandler):
        """The runner registers a job (POST without id), the page fetches it and posts results."""

        def get(self):
            self.set_header("Content-Type", "application/json")
            self.set_header("Cache-Control", "no-store")
            self.write(json.dumps(jobs[self.get_argument("id")]["config"]))

        def post(self):
            jid = self.get_argument("id", None)
            if jid is None:
                jid = uuid.uuid4().hex[:12]
                jobs[jid] = {"config": json.loads(self.request.body), "result": None, "event": asyncio.Event()}
                self.write({"id": jid})
                return
            jobs[jid]["result"] = json.loads(self.request.body)
            jobs[jid]["event"].set()
            self.write({"ok": True})

    class JobResultHandler(RequestHandler):
        async def get(self):
            job = jobs[self.get_argument("id")]
            with suppress(TimeoutError):
                await asyncio.wait_for(job["event"].wait(), float(self.get_argument("timeout", "5")))
            self.set_header("Content-Type", "application/json")
            self.write(json.dumps({"done": job["result"] is not None, **(job["result"] or {})}))
            if job["result"] is not None:
                jobs.pop(self.get_argument("id"), None)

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
                proxy.delay = float(self.get_argument("rtt_ms", "0")) / 2000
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

                def dsag_sizes():
                    # Atomic `bytes` objects are not tracked directly by gc.get_objects(), so
                    # scan referents of every tracked container and deduplicate by object id.
                    found = {}
                    for container in gc.get_objects():
                        for ref in gc.get_referents(container):
                            if isinstance(ref, bytes) and len(ref) >= 96 and ref[:4] == b"DSAG":
                                found[id(ref)] = len(ref)
                    return list(found.values())

                before_gc = dsag_sizes()
                gc.collect()
                dsag_objs = dsag_sizes()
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
                            "before_gc_dsag_count": len(before_gc),
                            "before_gc_dsag_bytes": sum(before_gc),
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

            if action == "arm_send_trace":
                if self.get_argument("collect", "0") == "1":
                    gc.collect()
                send_trace.update(armed=True, rid=None, points={}, done=False, mode=self.get_argument("mode", "scan"))
                send_trace.pop("traced_new_current", None)
                send_trace.pop("traced_new_peak", None)
                self.write(json.dumps({"ok": True}))
                return

            if action == "send_trace":
                self.write(json.dumps({k: v for k, v in send_trace.items() if k not in ("armed", "renderer")}))
                return

            self.set_status(400)
            self.write(json.dumps({"error": f"unknown action {action!r}"}))

    extra_patterns = [
        (r"/bench/clock", ClockHandler),
        (r"/bench/driver.js", DriverHandler),
        (r"/bench/job", JobHandler),
        (r"/bench/job_result", JobResultHandler),
        (r"/bench/aggregate", AggregateHttpHandler),
        (r"/bench/ws", AggregateWebSocket),
        (r"/bench/metrics", MetricsHandler),
        (r"/bench/probe", ServerProbeHandler),
        (r"/bench/js/(.*)", StaticFileHandler, {"path": str(REPO / "js" / "datashader-js" / "src")}),
    ]

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    proxy = DownloadProxy(port)
    listener = socket.create_server(("127.0.0.1", 0))
    listener.setblocking(False)
    proxy_port = listener.getsockname()[1]
    loop.create_task(proxy.serve(listener))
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
        restore_renderer_setattr()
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


def http_post_json(url: str, body: Any) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def view_ranges(bounds: tuple[float, float, float, float], step: int) -> tuple[list[float], list[float]]:
    """Step 0 is the full extent; every later step is a distinct near-full-extent pan and zoom,
    so point density stays similar and consecutive views never repeat."""
    x0, x1, y0, y1 = bounds
    dx, dy = x1 - x0, y1 - y0
    if step == 0:
        ox, oy, scale = 0.0, 0.0, 1.0
    else:
        rng = np.random.default_rng(step)
        ox, oy = rng.uniform(-0.05, 0.05, 2)
        scale = rng.uniform(0.93, 0.97)
    cx = (x0 + x1) * 0.5 + ox * dx
    cy = (y0 + y1) * 0.5 + oy * dy
    hx = dx * scale * 0.5
    hy = dy * scale * 0.5
    return [cx - hx, cx + hx], [cy - hy, cy + hy]


def headless_shell_path(pw) -> str:
    """The chrome-headless-shell Playwright launches for headless Chromium."""
    full = Path(pw.chromium.executable_path)
    build = next(p for p in full.parents if p.name.startswith("chromium-"))
    rev = build.name.split("-", 1)[1]
    found = sorted(build.parent.glob(f"chromium_headless_shell-{rev}/*/chrome-headless-shell*"))
    if not found:
        raise SystemExit(f"no chrome-headless-shell for Chromium build {rev}; run `playwright install chromium`")
    return str(found[0])


class DetachedChromium:
    """Headless shell started with Playwright's switches but without a DevTools connection."""

    name = "detached"

    def __init__(self, executable: str):
        self.executable = executable

    def open(self, url: str):
        profile = tempfile.mkdtemp(prefix="bench-transport-")
        cmd = [
            self.executable,
            *PLAYWRIGHT_SWITCHES,
            *GPU_ARGS,
            f"--user-data-dir={profile}",
            f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}",
            url,
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def close():
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            shutil.rmtree(profile, ignore_errors=True)

        return (lambda: proc.poll() is None), close


class PlaywrightChromium:
    """The same browser and window, driven by Playwright (DevTools client attached)."""

    name = "playwright"

    def __init__(self, pw):
        self.pw = pw

    def open(self, url: str):
        browser = self.pw.chromium.launch(args=[*GPU_ARGS, f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}"])
        page = browser.new_context(no_viewport=True).new_page()
        page.goto(url)
        return browser.is_connected, browser.close


def run_job(launcher, link: Link, app_query: str, mbits: float, config: dict[str, Any]) -> dict[str, Any]:
    """Load the app with an in-page job and wait for the page to post its results."""
    base_url = link.base_url
    http_get_json(f"{base_url}/bench/metrics?clear=1")
    jid = http_post_json(f"{base_url}/bench/job", config)["id"]
    if config.get("drags"):
        # The link is paced before the page loads, so the first frame already measures this link's round trip.
        http_get_json(f"{base_url}/bench/probe?action=rate&mbits={mbits}&rtt_ms={config.get('rtt_ms') or 0}")
    alive, close = launcher.open(f"{link.url(mbits or config.get('rtt_ms'))}/app?{app_query}&job={jid}")
    try:
        deadline = time.monotonic() + 900
        while True:
            res = http_get_json(f"{base_url}/bench/job_result?id={jid}&timeout=5", timeout=60)
            if res["done"]:
                break
            if not alive() or time.monotonic() > deadline:
                raise RuntimeError(f"job {jid} ({app_query}, {mbits} Mbit/s) did not finish")
    finally:
        close()
        link.set_rate(0)
    if res["errors"] or res["result"] is None:
        raise RuntimeError(f"browser errors during {app_query} {mbits}Mbit: {res['errors']}")
    return res["result"]


def measure_config(
    launcher,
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
    """Run one configuration in the page: a Bokeh pass (plus a direct-render pass on
    localhost), then both controls replaying the Bokeh pass's requests on the same link."""
    config = {
        "mbits": mbits,
        "views": [view_ranges(bounds, step) for step in range(1, repeats + 2)],
        "reset": view_ranges(bounds, 0),
        "direct": not mbits,
    }
    result = run_job(launcher, link, f"w={width}&h={height}&agg={reduction}&bg=1", mbits, config)
    metrics = http_get_json(f"{link.base_url}/bench/metrics")
    offset_ms = result["sync_before"]["offset_ms"]

    def bokeh_rows(frames):
        rows = []
        for frame in frames[1:]:  # the first view warms up
            rid = frame["id"]
            bm = frame["mark"]
            sm = metrics["bokeh"].get(str(rid))
            if not bm or not sm:
                raise RuntimeError(f"missing metrics for id={rid}: browser={bm} server={sm}")
            if (bm["req_width"], bm["req_height"]) != (width, height):
                raise RuntimeError(f"requested {bm['req_width']}x{bm['req_height']} != {width}x{height}")

            # Server perf_counter ms on the browser's performance.now() timeline: t_b = s - offset_ms.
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

            aggregate_ms = t_agg_end - t_agg_start
            encode_ms = t_enc_end - t_agg_end
            transfer = frame["transfer"] or {}
            rows.append(
                {
                    "id": rid,
                    "dsag_bytes": sm["dsag_bytes"],
                    "raw_bytes": sm["raw_bytes"],
                    "ws_wire_bytes": sm["ws_wire_bytes"],
                    "ws_message_bytes": sm["ws_message_bytes"],
                    "so_sndbuf_before": sm.get("so_sndbuf_before"),
                    "so_sndbuf_after": sm.get("so_sndbuf_after"),
                    "server_nwrite_bytes": sm.get("server_nwrite_bytes"),
                    "proxy_queued_bytes": sm.get("proxy_queued_bytes"),
                    "proxy_in_hand_bytes": sm.get("proxy_in_hand_bytes"),
                    "proxy_forwarded_bytes": sm.get("proxy_forwarded_bytes"),
                    "wire_reduction_code": sm["reduction_code"],
                    "shaded_on_gpu": bm.get("shaded_on_gpu", False),
                    "frame_n": bm.get("frame_n"),
                    "shades": bm.get("shades"),
                    "view_to_request_ms": t_req_set - frame["t_set_view"],
                    # Additive stages summing to total_ms = t_painted - t_req_set.
                    "req_to_server_ms": t_ws_in - t_req_set,
                    "server_dispatch_ms": t_agg_start - t_ws_in,
                    "aggregate_ms": aggregate_ms,
                    "encode_ms": encode_ms,
                    "next_tick_wait_ms": t_prop_start - t_enc_end,
                    "prop_set_ms": t_prop_end - t_prop_start,
                    "bokeh_serialize_ms": t_ser_end - t_ser_start,
                    "bokeh_serialize_cpu_ms": sm.get("s_serialize_cpu_ms", 0.0),
                    "bokeh_prep_ms": t_ws_send_start - t_enc_end,
                    "ws_write_ms": t_ws_send_end - t_ws_send_start,
                    "doc_lock_send_ms": t_ws_send_end - t_prop_start,
                    "net_recv_ms": t_resp - t_ws_send_start,
                    "decode_ms": t_decoded - t_resp,
                    "raf_pre_shade_ms": t_shade_start - t_decoded,
                    "gpu_upload_ms": bm.get("gpu_upload_ms", 0.0),
                    "shade_ms": t_shaded - t_shade_start,
                    "raf_post_shade_ms": t_paint_enter - t_shaded,
                    "raf_wait_ms": (t_shade_start - t_decoded) + (t_paint_enter - t_shaded),
                    "blit_ms": t_painted - t_paint_enter,
                    "paint_ms": t_painted - t_shaded,
                    "total_ms": t_painted - t_req_set,
                    "transport_total_ms": (t_resp - t_req_set) - (aggregate_ms + encode_ms),
                    "renderer_transfer_ms": transfer.get("ms"),
                    "renderer_transfer_bytes": transfer.get("bytes"),
                }
            )
        return rows

    bokeh_frames = bokeh_rows(result["bokeh"])
    controls = {}
    for kind, results in result["controls"].items():
        rows = []
        for step, res in enumerate(results[1:]):
            rid = result["bokeh"][step + 1]["id"]
            sm = metrics[kind][str(rid)]
            if sm["dsag_bytes"] != res["bytes"] or res["bytes"] != bokeh_frames[step]["dsag_bytes"]:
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

    def summarize(rows):
        keys = rows[0].keys() - {"id", "shaded_on_gpu", "frame_n", "shades"}
        return {
            "median": {k: median([r[k] for r in rows]) for k in sorted(keys)},
            "frames": rows,
            "n_frames": len(rows),
            "gpu_frames": sum(bool(r["shaded_on_gpu"]) for r in rows),
        }

    sync_before, sync_after = result["sync_before"], result["sync_after"]
    return {
        "n_points": n_points,
        "frame": f"{width}x{height}",
        "width": width,
        "height": height,
        "reduction": reduction,
        "mbits": mbits,
        "repeats": repeats,
        "driver": launcher.name,
        "page": result["page"],
        "clock_sync": {
            "before_offset_ms": round(sync_before["offset_ms"], 3),
            "before_min_rtt_ms": round(sync_before["min_rtt_ms"], 3),
            "after_offset_ms": round(sync_after["offset_ms"], 3),
            "drift_ms": round(sync_after["offset_ms"] - sync_before["offset_ms"], 3),
        },
        "bokeh": summarize(bokeh_frames),
        **({"bokeh_direct": summarize(bokeh_rows(result["direct"]))} if result["direct"] else {}),
        **{kind: summarize(rows) for kind, rows in controls.items()},
    }


def drag_views(bounds, drag: int, steps: int) -> list[tuple[list[float], list[float]]]:
    """A drag of `steps` views, each 1.5% of the width on from the last, at 90% of the extent.
    Drags alternate direction and sit 1% of the height apart, so no view repeats."""
    x0, x1, y0, y1 = bounds
    dx, dy = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + (drag % 5 - 2) * 0.01 * dy
    sign = 1 if drag % 2 == 0 else -1
    views = []
    for i in range(1, steps + 1):
        ox = sign * (i - steps / 2) * 0.015 * dx
        views.append(([cx + ox - 0.45 * dx, cx + ox + 0.45 * dx], [cy - 0.45 * dy, cy + 0.45 * dy]))
    return views


def measure_drag(
    launcher,
    link: Link,
    bounds: tuple[float, float, float, float],
    *,
    n_points: int,
    width: int,
    height: int,
    reduction: str,
    mbits: float,
    cap: bool,
    drags: int,
    steps: int,
    step_ms: float,
    rtt_ms: float = 0,
) -> dict[str, Any]:
    """Drags the view `drags` times (the first warms up) and reports, over the others: the bytes
    of the frames, the time from a step's view change until a frame of that view or a later one
    is painted, how long each request waited between the browser setting it and the server's
    callback getting it, and the time from the last step until the drag's last frame is painted."""
    config = {
        "mbits": mbits,
        "rtt_ms": rtt_ms,
        "drags": [drag_views(bounds, d, steps) for d in range(drags)],
        "step_ms": step_ms,
        "rest_ms": 300,
    }
    query = f"w={width}&h={height}&agg={reduction}&bg=1&cap={int(cap)}"
    result = run_job(launcher, link, query, mbits, config)
    metrics = http_get_json(f"{link.base_url}/bench/metrics")["bokeh"]
    offset_ms = result["sync_before"]["offset_ms"]
    marks = sorted(result["marks"], key=lambda m: m.get("t_req_set", math.inf))
    frame_bytes, pan_to_frame, waits, settle, rest_bytes, pixels = [], [], [], [], [], []
    for k, drag in enumerate(result["drags"]):
        if k == 0:
            continue
        steps_t = drag["steps"]
        until = result["drags"][k + 1]["steps"][0] if k + 1 < len(result["drags"]) else math.inf
        mine = [m for m in marks if "t_req_set" in m and steps_t[0] <= m["t_req_set"] < until]
        for m in mine:
            server = metrics.get(str(m["id"]), {})
            if "s_answer_in" in server:
                waits.append(server["s_answer_in"] - offset_ms - m["t_req_set"])
            for resp in m.get("responses", []):
                frame_bytes.append(resp["bytes"])
            pixels.append(m["req_width"] * m["req_height"])
        for t_step in steps_t:
            painted = [m["t_painted"] for m in mine if m["t_req_set"] >= t_step and "t_painted" in m]
            if painted:
                pan_to_frame.append(min(painted) - t_step)
        last = mine[-1]
        if "t_painted" in last:
            settle.append(last["t_painted"] - steps_t[-1])
        rest_bytes.append(last.get("resp_bytes"))

    def spread(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        return {
            "median": round(statistics.median(values), 1),
            "p90": round(float(np.percentile(values, 90)), 1),
            "max": round(max(values), 1),
            "n": len(values),
        }

    return {
        "n_points": n_points,
        "frame": f"{width}x{height}",
        "reduction": reduction,
        "mbits": mbits,
        "rtt_ms": rtt_ms,
        "cap": cap,
        "drags": drags - 1,
        "steps": steps,
        "step_ms": step_ms,
        "frame_kib": spread([b / 1024 for b in frame_bytes]),
        "request_kpx": spread([p / 1000 for p in pixels]),
        "rest_frame_kib": spread([b / 1024 for b in rest_bytes if b is not None]),
        "pan_to_frame_ms": spread(pan_to_frame),
        "request_wait_ms": spread(waits),
        "settle_ms": spread(settle),
        "frames": len(frame_bytes),
        "link_mbps": result["stats"]["link_mbps"],
        "frame_caps": result["stats"]["frame_caps"],
    }


def format_drag_markdown(data: dict[str, Any]) -> str:
    lines = [
        f"{data['config']['drags'] - 1} measured drags of {data['config']['steps']} steps "
        f"{data['config']['step_ms']:g} ms apart per row (after one warm-up drag); medians with p90 in brackets.",
        "",
        "| points | frame | reduction | link | cap | frames | frame KiB | request kpx | last frame KiB "
        "| pan to frame ms | request wait ms (max) | last step to last frame ms | measured Mbit/s |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(s, digits=0):
        if s is None:
            return "-"
        return f"{s['median']:.{digits}f} ({s['p90']:.{digits}f})"

    for row in data["runs"]:
        link = "localhost" if not row["mbits"] else f"{row['mbits']:g} Mbit"
        if row.get("rtt_ms"):
            link += f", {row['rtt_ms']:g} ms RTT"
        wait = row["request_wait_ms"]
        wait_cell = "-" if wait is None else f"{wait['median']:.0f} ({wait['max']:.0f})"
        mbps = "-" if row["link_mbps"] is None else f"{row['link_mbps']:.0f}"
        lines.append(
            f"| {f'{row["n_points"]:.0e}'.replace('e+0', 'e')} | {row['frame']} | {row['reduction']} | {link} | {'on' if row['cap'] else 'off'} "
            f"| {row['frames']} | {cell(row['frame_kib'])} | {cell(row['request_kpx'])} "
            f"| {cell(row['rest_frame_kib'])} | {cell(row['pan_to_frame_ms'])} | {wait_cell} "
            f"| {cell(row['settle_ms'])} | {mbps} |"
        )
    return "\n".join(lines)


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
            pg = browser.new_page(viewport={"width": WINDOW_SIZE[0], "height": WINDOW_SIZE[1]})
            cdp = pg.context.new_cdp_session(pg)
            cdp.send("Network.enable")
            recv_frames: list[dict[str, Any]] = []

            def on_recv(ev, bucket=recv_frames):
                resp = ev["response"]
                op = resp["opcode"]
                raw = resp["payloadData"]
                data = base64.b64decode(raw) if op == 2 else raw.encode("utf-8")
                rid = struct.unpack_from("<Q", data, 24)[0] if op == 2 and data[:4] == b"DSAG" else None
                bucket.append({"opcode": op, "bytes": len(data), "id": rid, "text": raw if op == 1 else None})

            cdp.on("Network.webSocketFrameReceived", on_recv)

            open_app(pg, f"{base_url}/app?w={width}&h={height}&agg={reduction}&bg=1")
            http_get_json(f"{base_url}/bench/metrics?clear=1")
            recv_frames.clear()

            pan_and_wait(pg, bounds, 2)
            pg.wait_for_timeout(100)
            rid = pg.evaluate("() => window.__ds().r.model.aggregate_request.id")
            sm = http_get_json(f"{base_url}/bench/metrics")["bokeh"][str(rid)]

            # The PATCH-DOC carrying the DSAG buffer is the 4 text frames (header, metadata,
            # content, buffer header) right before its binary frame. Anything else Chromium
            # received during the frame (the OK for the request patch, the transfer report's
            # OK) is listed separately.
            idx = next(i for i, f in enumerate(recv_frames) if f["opcode"] == 2 and f["id"] == rid)
            patch = recv_frames[idx - 4 : idx]
            if len(patch) != 4 or any(f["opcode"] != 1 for f in patch):
                raise RuntimeError(f"unexpected frames before the DSAG buffer: {recv_frames[: idx + 1]}")
            if '"PATCH-DOC"' not in patch[0]["text"]:
                raise RuntimeError(f"expected a PATCH-DOC header, got {patch[0]['text'][:200]}")

            def frame_header(n):
                return 2 if n < 126 else 4 if n <= 0xFFFF else 10

            binary = recv_frames[idx]
            text_bytes = sum(f["bytes"] for f in patch)
            header_bytes = sum(frame_header(f["bytes"]) for f in [*patch, binary])
            others = [f for i, f in enumerate(recv_frames) if not idx - 4 <= i <= idx]
            dsag_bytes = sm["dsag_bytes"]
            rows.append(
                {
                    "frame": f"{width}x{height}",
                    "reduction": reduction,
                    "dsag_bytes": dsag_bytes,
                    "raw_bytes": sm["raw_bytes"],
                    "cdp_binary_frames": sum(f["opcode"] == 2 for f in recv_frames),
                    "cdp_binary_bytes": binary["bytes"],
                    "patch_text_bytes": text_bytes,
                    "patch_frame_header_bytes": header_bytes,
                    "overhead_bytes": text_bytes + header_bytes + binary["bytes"] - dsag_bytes,
                    "tornado_ws_wire_bytes": sm["ws_wire_bytes"],
                    "tornado_overhead_bytes": sm["ws_wire_bytes"] - dsag_bytes,
                    "patch_text_frames": [f["text"][:300] for f in patch],
                    "other_frames": [
                        {"opcode": f["opcode"], "bytes": f["bytes"], "text": (f["text"] or "")[:200]} for f in others
                    ],
                }
            )
            pg.close()
    return rows


def open_app(pg, url: str) -> None:
    pg.goto(url)
    pg.wait_for_function("window.Bokeh && Bokeh.index && Bokeh.index.roots.length > 0", timeout=60_000)
    pg.evaluate(INSTRUMENT_JS)
    pg.wait_for_function(
        "() => { const d = window.__ds(); return d.r.stats.frames >= 1 && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }",
        timeout=60_000,
    )


def pan_and_wait(pg, bounds, step: int) -> None:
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
        timeout=120_000,
    )


def measure_server_costs(
    browser,
    link: Link,
    bounds: tuple[float, float, float, float],
    *,
    width: int = 1600,
    height: int = 1200,
    reduction: str = "mean",
    mbits_list: list[float] = (0, 100, 20),
    gil_frames: int = 40,
) -> dict[str, Any]:
    """Probe document lock contention, GIL pauses and retained Bytes values."""
    base_url = link.base_url
    out: dict[str, Any] = {"frame": f"{width}x{height}", "reduction": reduction}

    # 1. Memory held by Bytes values after 1, 5, 10 frames + peak allocation during send.
    pg = browser.new_page(viewport={"width": WINDOW_SIZE[0], "height": WINDOW_SIZE[1]})
    open_app(pg, f"{base_url}/app?w={width}&h={height}&agg={reduction}&bg=1")

    mem_snapshots = []
    mem_snapshots.append({"after_frames": 1, **http_get_json(f"{base_url}/bench/probe?action=memory")})
    for step in range(2, 11):
        pan_and_wait(pg, bounds, step)
        if step in (5, 10):
            mem_snapshots.append({"after_frames": step, **http_get_json(f"{base_url}/bench/probe?action=memory")})

    # Live DSAG copies along the real send path: gc scans at each point on three frames, then
    # tracemalloc from the property set to write completion on three more (no scans, which
    # allocate).
    send_traces = []
    for step, mode in enumerate(["scan"] * 3 + ["malloc"] * 3, start=11):
        # Collect once first, so other sessions' uncollected copies don't share request ids.
        collect = int(step == 11)
        http_get_json(f"{base_url}/bench/probe?action=arm_send_trace&mode={mode}&collect={collect}")
        pan_and_wait(pg, bounds, step)
        for _ in range(50):
            trace = http_get_json(f"{base_url}/bench/probe?action=send_trace")
            if trace.get("done"):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"send trace did not complete: {trace}")
        send_traces.append(trace)
    out["memory"] = {"snapshots": mem_snapshots, "send_trace": send_traces}

    # 2. Scheduler jitter of a sleeping thread during aggregate+encode vs Bokeh send, as a
    # proxy for GIL contention.
    http_get_json(f"{base_url}/bench/metrics?clear=1")
    http_get_json(f"{base_url}/bench/probe?action=gil_start")
    for step in range(gil_frames):
        pan_and_wait(pg, bounds, step + 20)
    gil_samples = http_get_json(f"{base_url}/bench/probe?action=gil_stop")["samples"]
    srv_bokeh = http_get_json(f"{base_url}/bench/metrics")["bokeh"]

    agg_enc_jitters = []
    bokeh_send_jitters = []
    idle_jitters = []
    windows_agg = [(m["s_agg_start"], m["s_enc_end"]) for m in srv_bokeh.values() if "s_agg_start" in m]
    windows_send = [(m["s_prop_set_start"], m["s_ws_send_end"]) for m in srv_bokeh.values() if "s_ws_send_end" in m]
    interval_ms = 0.5
    for t_sleep, t_wake in gil_samples:
        # Classify by the oversleep interval (scheduled wake to actual wake), so a stall that
        # starts inside a window and ends after it still counts for that window.
        due = t_sleep + interval_ms
        jitter = max(0.0, t_wake - due)
        if any(due <= b and t_wake >= a for a, b in windows_send):
            bokeh_send_jitters.append(jitter)
        elif any(due <= b and t_wake >= a for a, b in windows_agg):
            agg_enc_jitters.append(jitter)
        else:
            idle_jitters.append(jitter)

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
        "frames": gil_frames,
        "sends": len(windows_send),
        "send_window_ms": jitter_stats([b - a for a, b in windows_send]),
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
            pg = browser.new_page(viewport={"width": WINDOW_SIZE[0], "height": WINDOW_SIZE[1]})
            open_app(pg, f"{link.url(mbits)}/app?w={width}&h={height}&agg={reduction}&bg={1 if bg else 0}")
            link.set_rate(mbits)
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
            link.set_rate(0)
            pg.close()
    out["doc_lock"] = lock_results
    return out


# ---------------------------------------------------------------------------
# Markdown formatter
# ---------------------------------------------------------------------------


def format_markdown(data: dict[str, Any]) -> str:
    def link_label(mbits):
        return f"{mbits:g} Mbit" if mbits else "localhost"

    def points(row):
        return f"{row['n_points']:.0e}".replace("+0", "")

    def config_cells(row):
        return f"| {points(row)} | {row['frame']} | {row['reduction']} | {link_label(row['mbits'])} |"

    if "send_summary" not in data:
        data = json.loads(json.dumps(data))
        summarize_sends(data)

    def spread(values):
        return "-" if not values else " / ".join(f"{v:.1f}" for v in values)

    def kib(value):
        return "-" if value is None else f"{value / 1024:.0f}"

    runs = data["runs"]
    lines: list[str] = []

    def table(title, header, rows, note=None):
        lines.extend(["", f"## {title}", ""])
        if note:
            lines.extend([note, ""])
        lines.append("| " + " | ".join(h.lstrip("~") for h in header) + " |")
        lines.append("|" + "|".join("---:" if h[0] != "~" else "---" for h in header) + "|")
        lines.extend(rows)

    gpu = sum(r[k]["gpu_frames"] for r in runs for k in ("bokeh", "http", "raw_ws") if "gpu_frames" in r[k])
    total = sum(r[k]["n_frames"] for r in runs for k in ("bokeh", "http", "raw_ws") if "n_frames" in r[k])
    driver = data["config"].get("driver", "playwright")
    lines.append(
        f"Driver: {driver}; {data['config']['repeats']} measured views per configuration; "
        f"WebGPU shaded {gpu} of {total} measured Bokeh and control frames."
    )

    table(
        "Bokeh WebSocket stages (median ms)",
        [
            "points",
            "~frame",
            "~reduction",
            "~link",
            "DSAG KiB",
            "view->req",
            "req->srv",
            "disp",
            "agg",
            "enc",
            "bk prep",
            "net+rx",
            "decode",
            "rAF1",
            "shade",
            "rAF2",
            "blit",
            "total",
        ],
        [
            f"{config_cells(r)} {m['dsag_bytes'] / 1024:.0f} | {m['view_to_request_ms']:.1f} "
            f"| {m['req_to_server_ms']:.1f} | {m['server_dispatch_ms']:.1f} | {m['aggregate_ms']:.1f} "
            f"| {m['encode_ms']:.1f} | {m['bokeh_prep_ms']:.1f} | {m['net_recv_ms']:.1f} "
            f"| {m['decode_ms']:.1f} | {m['raf_pre_shade_ms']:.1f} | {m['shade_ms']:.1f} "
            f"| {m['raf_post_shade_ms']:.1f} | {m['blit_ms']:.1f} | {m['total_ms']:.1f} |"
            for r in runs
            for m in [r["bokeh"]["median"]]
        ],
    )

    def tx_rows():
        for r in runs:
            bm, hm, wm = r["bokeh"]["median"], r["http"]["median"], r["raw_ws"]["median"]
            floor = f"{bm['dsag_bytes'] * 8 / (r['mbits'] * 1000):.1f}" if r["mbits"] else "-"
            yield (
                f"{config_cells(r)} {bm['dsag_bytes'] / 1024:.0f} | {floor} | {bm['transport_total_ms']:.1f} "
                f"| {wm['transport_total_ms']:.1f} | {hm['transport_total_ms']:.1f} "
                f"| {bm['transport_total_ms'] - hm['transport_total_ms']:+.1f} "
                f"| {wm['transport_total_ms'] - hm['transport_total_ms']:+.1f} | {hm['receive_ms']:.1f} "
                f"| {bm['total_ms']:.1f} | {hm['total_raf_ms']:.1f} | {hm['total_immediate_ms']:.1f} |"
            )

    table(
        "Transport comparison (median ms)",
        [
            "points",
            "~frame",
            "~reduction",
            "~link",
            "DSAG KiB",
            "payload/rate",
            "Bokeh tx",
            "raw WS tx",
            "HTTP tx",
            "Bokeh-HTTP",
            "raw WS-HTTP",
            "HTTP rx",
            "Bokeh total",
            "HTTP total (rAF)",
            "HTTP total (imm)",
        ],
        list(tx_rows()),
    )

    controlled = [r for r in runs if "devtools_control" in r]
    if controlled:

        def diffs(part):
            b, h, w = (part[k]["median"]["transport_total_ms"] for k in ("bokeh", "http", "raw_ws"))
            return b, w, h, b - h, w - h

        rows = []
        for r in controlled:
            off = diffs(r)
            on = diffs(r["devtools_control"])
            rows.append(
                f"| {points(r)} | {r['frame']} | {r['reduction']} | {r['bokeh']['median']['dsag_bytes'] / 1024:.0f} "
                + " ".join(f"| {v:.1f}" if i < 3 else f"| {v:+.1f}" for i, v in enumerate(off))
                + " "
                + " ".join(f"| {v:.1f}" if i < 3 else f"| {v:+.1f}" for i, v in enumerate(on))
                + f" | {r['devtools_control']['first']} |"
            )
        table(
            "DevTools client detached vs attached (localhost, median ms)",
            [
                "points",
                "~frame",
                "~reduction",
                "DSAG KiB",
                "Bokeh tx",
                "raw WS tx",
                "HTTP tx",
                "Bokeh-HTTP",
                "raw WS-HTTP",
                "PW Bokeh tx",
                "PW raw WS tx",
                "PW HTTP tx",
                "PW Bokeh-HTTP",
                "PW raw WS-HTTP",
                "~ran first",
            ],
            rows,
            note="`PW` columns: the same in-page job with Playwright attached (Network domain enabled).",
        )

    direct = [r for r in runs if "bokeh_direct" in r]
    if direct:
        table(
            "Paint scheduling: current renderer vs shading straight from on_response (localhost, median ms)",
            [
                "points",
                "~frame",
                "~reduction",
                "rAF1",
                "rAF2",
                "total",
                "direct rAF1",
                "direct rAF2",
                "direct total",
                "saved",
            ],
            [
                f"| {points(r)} | {r['frame']} | {r['reduction']} | {m['raf_pre_shade_ms']:.1f} "
                f"| {m['raf_post_shade_ms']:.1f} | {m['total_ms']:.1f} | {d['raf_pre_shade_ms']:.1f} "
                f"| {d['raf_post_shade_ms']:.1f} | {d['total_ms']:.1f} | {m['total_ms'] - d['total_ms']:.1f} |"
                for r in direct
                for m, d in [(r["bokeh"]["median"], r["bokeh_direct"]["median"])]
            ],
        )

    if data.get("wire"):
        table(
            "Wire bytes: Bokeh WebSocket vs DSAG v1 payload (one isolated frame each, CDP capture)",
            [
                "~frame",
                "~reduction",
                "raw MB",
                "DSAG bytes",
                "binary frames",
                "CDP binary bytes",
                "PATCH-DOC text bytes",
                "frame headers",
                "overhead bytes",
                "overhead %",
                "Tornado counter - DSAG",
                "other frames",
            ],
            [
                f"| {w['frame']} | {w['reduction']} | {w['raw_bytes'] / 1e6:.2f} | {w['dsag_bytes']:,} "
                f"| {w['cdp_binary_frames']} | {w['cdp_binary_bytes']:,} | {w['patch_text_bytes']} "
                f"| {w['patch_frame_header_bytes']} | {w['overhead_bytes']} "
                f"| {w['overhead_bytes'] * 100 / w['dsag_bytes']:.4f}% | {w['tornado_overhead_bytes']} "
                f"| {len(w['other_frames'])} ({sum(f['bytes'] for f in w['other_frames'])} B) |"
                for w in data["wire"]
            ],
        )
    if data.get("send_summary"):
        counts = data["send_summary"]["framing_overhead_bytes"]
        lines.extend(
            [
                "",
                f"Tornado counter - DSAG across the {data['send_summary']['sends']} main-run sends: "
                + ", ".join(f"{k} bytes in {v}" for k, v in counts.items())
                + ".",
            ]
        )

    def send_rows():
        for r in runs:
            snd = r["bokeh"]["send"]
            yield (
                f"{config_cells(r)} {r['bokeh']['median']['dsag_bytes'] / 1024:.0f} "
                f"| {kib(r['bokeh']['median'].get('so_sndbuf_after'))} "
                f"| {spread(snd['ws_write_ms'])} | {spread(snd['doc_lock_send_ms'])} "
                f"| {kib(snd['proxy_forwarded_bytes'])} | {kib(snd['proxy_in_hand_bytes'])} "
                f"| {kib(snd['proxy_queued_bytes'])} | {kib(snd['server_socket_bytes'])} "
                f"| {kib(snd['server_nwrite_bytes'])} |"
            )

    table(
        "Main run: Bokeh sends (background=True)",
        [
            "points",
            "~frame",
            "~reduction",
            "~link",
            "DSAG KiB",
            "SO_SNDBUF KiB",
            "~WS write ms (min / med / max)",
            "~lock ms (min / med / max)",
            "passed on during write KiB",
            "proxy in hand KiB",
            "proxy queue KiB",
            "server socket KiB",
            "SO_NWRITE KiB",
        ],
        list(send_rows()),
        note=(
            "Byte columns are medians over the frames, read when Tornado's write returned. `server socket` "
            "is the message's wire bytes minus the three proxy columns; `SO_NWRITE` is the server socket's "
            "unacknowledged bytes, which overlap the proxy queue."
        ),
    )

    shaped = (data.get("send_summary") or {}).get("shaped")
    if shaped:

        def mb_range(v):
            return f"{v[0] / 1e6:.2f} to {v[2] / 1e6:.2f}" if v else "-"

        band_names = {
            "below": "below the smallest that waited",
            "between": "overlap",
            "above": "above the largest that did not wait",
        }
        table(
            f"Shaped-link writes by payload size (waited = WebSocket write of {shaped['wait_ms']:g} ms or more)",
            ["~payload", "~DSAG MB", "frames", "waited", "~waits ms (min / med / max)"],
            [
                f"| {band_names[b['band']]} | {mb_range(b['dsag_bytes'])} | {b['frames']} | {b['waited']} "
                f"| {spread(b['waited_write_ms'])} |"
                for b in shaped["bands"]
            ],
        )
        sb = shaped["slow_buffered"]
        labels = (
            ("left_bytes", "left when the write returned"),
            ("proxy_queued_bytes", "proxy receive queue"),
            ("proxy_in_hand_bytes", "proxy in hand"),
            ("server_socket_bytes", "server socket"),
            ("so_sndbuf_after", "SO_SNDBUF"),
        )
        table(
            f"Bytes still buffered when a shaped write over {shaped['slow_write_ms']:g} ms returned "
            f"({shaped['slow_frames']} frames)",
            ["~quantity", "min KiB", "median KiB", "max KiB", "min MB", "median MB", "max MB"],
            [
                f"| {label} | "
                + " | ".join(f"{v / 1024:.0f}" for v in sb[key])
                + " | "
                + " | ".join(f"{v / 1e6:.2f}" for v in sb[key])
                + " |"
                for key, label in labels
            ],
        )

    sc = data.get("server_costs")
    if sc:
        table(
            f"Document lock probe ({sc['frame']} {sc['reduction']})",
            [
                "~background",
                "~link",
                "~lock interval per frame (ms)",
                "~concurrent callback wait per frame (ms)",
                "SO_SNDBUF KiB",
            ],
            [
                f"| {row['background']} | {link_label(row['mbits'])} "
                f"| {', '.join(f'{v:.1f}' for v in row['doc_lock_hold_ms'])} "
                f"| {', '.join(f'{v:.1f}' for v in row['concurrent_callback_wait_ms'])} "
                f"| {kib(statistics.median(b)) if (b := [x for x in row.get('so_sndbuf_after', []) if x]) else '-'} |"
                for row in sc["doc_lock"]
            ],
        )
        gil = sc["gil"]
        labels = {
            "idle": "idle",
            "agg_encode": "`svc.aggregate` + `svc.encode`",
            "bokeh_send": "Bokeh property set + serialise + WebSocket write",
        }
        table(
            f"Scheduler jitter of a thread sleeping 0.5 ms ({gil.get('frames', '?')} frames, "
            f"{gil.get('sends', '?')} sends)",
            ["~phase", "samples", "median (ms)", "p95 (ms)", "max (ms)"],
            [
                f"| {label} | {gil[k]['count']} | {gil[k]['median_ms']} | {gil[k]['p95_ms']} | {gil[k]['max_ms']} |"
                for k, label in labels.items()
            ],
            note=(
                f"Send window median {gil['send_window_ms']['median_ms']} ms (max {gil['send_window_ms']['max_ms']} ms)."
                if "send_window_ms" in gil
                else None
            ),
        )
        mem = sc["memory"]
        table(
            "DSAG buffers not yet freed, before and after a forced GC (all sessions)",
            ["after frames", "sessions", "before GC", "before GC KiB", "after GC", "after GC KiB"],
            [
                f"| {snap['after_frames']} | {snap['active_sessions']} | {snap.get('before_gc_dsag_count', '-')} "
                f"| {snap.get('before_gc_dsag_bytes', 0) / 1024:,.0f} | {snap['live_dsag_count']} "
                f"| {snap['live_dsag_bytes'] / 1024:,.0f} |"
                for snap in mem["snapshots"]
            ],
        )
        traces = mem.get("send_trace", [])
        scans = [t for t in traces if t.get("mode", "scan") == "scan"]

        def short(holder):
            holder = holder.replace("<locals>.", "")
            return f"closure of `{holder.removeprefix('closure of ')}`" if holder.startswith("closure of ") else holder

        def held(rows_):
            return "; ".join(" + ".join(row["roles"] + [short(h) for h in row["holders"]]) for row in rows_) or "-"

        if scans:
            rows = []
            for i, trace in enumerate(scans, 1):
                rid = trace["rid"]
                for name in (
                    "after_encode",
                    "send_answer_entry",
                    "after_property_set",
                    "write_frame_entry",
                    "write_complete",
                ):
                    own = trace["points"][name]["own"]

                    this = [row for row in own if row["id"] == rid]
                    older = [row for row in own if row["id"] != rid]
                    total = sum(row["bytes"] for row in own) / max(row["bytes"] for row in this)
                    rows.append(
                        f"| {i} | `{name}` | {len(this)}: {held(this)} | {len(older)}: {held(older)} | {total:.2f} |"
                    )
            table(
                "This session's DSAG copies along one send, no GC in between (localhost)",
                [
                    "frame",
                    "~point",
                    "~this frame: roles + referrers",
                    "~earlier frames: roles + referrers",
                    "all / payload",
                ],
                rows,
                note="A gc scan at each point; other sessions' current responses are left out.",
            )
        mallocs = [t for t in traces if t.get("mode") == "malloc"]
        if mallocs:
            table(
                "New allocations from the property set to write completion (tracemalloc)",
                ["frame", "DSAG bytes", "peak KiB", "peak / payload", "left at write completion / payload"],
                [
                    f"| {i} | {t['dsag_bytes']:,} | {t['traced_new_peak'] / 1024:,.0f} "
                    f"| {t['traced_new_peak'] / t['dsag_bytes']:.2f} | {t['traced_new_current'] / t['dsag_bytes']:.2f} |"
                    for i, t in enumerate(mallocs, 1)
                ],
            )

    return "\n".join(lines).lstrip("\n")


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
    ap.add_argument("--repeats", type=int, default=8, help="measured views per configuration")
    ap.add_argument(
        "--driver",
        choices=("detached", "playwright"),
        default="detached",
        help="run the timed passes without a DevTools connection (default) or under Playwright",
    )
    ap.add_argument(
        "--devtools-control",
        action="store_true",
        help="also run each localhost configuration under Playwright, alternating the order",
    )
    ap.add_argument("--gil-frames", type=int, default=40)
    ap.add_argument("--skip-wire", action="store_true")
    ap.add_argument("--skip-server-costs", action="store_true")
    ap.add_argument("--out", type=Path, help="Save medians, send summaries and probes (no per-frame data)")
    ap.add_argument("--frames-out", type=Path, help="Save full results including all per-frame traces")
    ap.add_argument("--markdown", type=Path, help="Format a saved JSON results file as Markdown and exit")
    ap.add_argument(
        "--drag",
        action="store_true",
        help="instead of the per-frame passes, drag the view with the adaptive frame cap off and on (--caps)",
    )
    ap.add_argument("--caps", nargs="+", choices=("off", "on"), default=["off", "on"])
    ap.add_argument(
        "--rtt-ms",
        type=float,
        nargs="+",
        default=[0],
        help="with --drag: round trips the proxy adds (half each way) to every --mbits link, 0 for none",
    )
    ap.add_argument("--drags", type=int, default=4, help="drags per configuration, the first a warm-up")
    ap.add_argument("--steps", type=int, default=8, help="views per drag")
    ap.add_argument("--step-ms", type=float, default=250, help="ms between the views of a drag")
    args = ap.parse_args()

    if args.serve:
        run_server(args.serve_n, args.serve_port, args.value_dtype)
        return

    if args.markdown:
        data = json.loads(args.markdown.read_text())
        print(format_drag_markdown(data) if data["schema"].endswith("-drag") else format_markdown(data))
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

    if args.drag:
        run_drags(args)
        return

    parsed_frames = [parse_frame(f) for f in args.frames]
    results: dict[str, Any] = {
        "schema": "datashader-rs/bench-transport",
        "version": 3,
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
            "shaper": "proxy",
            "driver": args.driver,
            "devtools_control": args.devtools_control,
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
        detached = DetachedChromium(headless_shell_path(pw))
        attached = PlaywrightChromium(pw)
        main_driver = detached if args.driver == "detached" else attached
        results["headless_shell"] = Path(detached.executable).name
        config_index = 0

        for n_idx, n_points in enumerate(args.sizes):
            port = free_port()
            proc = start_server_proc(n_points, port, args.value_dtype)
            base_url = f"http://127.0.0.1:{port}"
            try:
                meta = http_get_json(f"{base_url}/bench/metrics")
                bounds = tuple(meta["bounds"])
                link = Link(base_url, meta["proxy_port"])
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
                            kwargs = dict(
                                n_points=n_points,
                                width=width,
                                height=height,
                                reduction=reduction,
                                mbits=mbits,
                                repeats=args.repeats,
                            )
                            drivers = [main_driver]
                            if args.devtools_control and not mbits and args.driver == "detached":
                                drivers.append(attached)
                                if config_index % 2:
                                    drivers.reverse()
                                config_index += 1
                            by_driver = {d.name: measure_config(d, link, bounds, **kwargs) for d in drivers}
                            row = by_driver.pop(main_driver.name)
                            if by_driver:
                                row["devtools_control"] = {
                                    "first": drivers[0].name,
                                    **{k: v for k, v in by_driver["playwright"].items() if k in DRIVER_KEYS},
                                }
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

                if any(args.mbits):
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
                            gil_frames=args.gil_frames,
                        )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        browser.close()

    summarize_sends(results)
    if args.frames_out:
        args.frames_out.parent.mkdir(parents=True, exist_ok=True)
        args.frames_out.write_text(json.dumps(results, indent=2) + "\n")
    if args.out:
        strip_frames(results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nWrote {args.out}", flush=True)
    print("\n" + format_markdown(results))


def run_drags(args) -> None:
    from playwright.sync_api import sync_playwright

    results: dict[str, Any] = {
        "schema": "datashader-rs/bench-transport-drag",
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {"os": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count()},
        "config": {
            "sizes": args.sizes,
            "frames": args.frames,
            "reductions": args.reductions,
            "mbits": args.mbits,
            "rtt_ms": args.rtt_ms,
            "caps": args.caps,
            "drags": args.drags,
            "steps": args.steps,
            "step_ms": args.step_ms,
        },
        "runs": [],
    }
    with sync_playwright() as pw:
        launcher = DetachedChromium(headless_shell_path(pw))
        for n_points in args.sizes:
            port = free_port()
            proc = start_server_proc(n_points, port, args.value_dtype)
            try:
                meta = http_get_json(f"http://127.0.0.1:{port}/bench/metrics")
                link = Link(f"http://127.0.0.1:{port}", meta["proxy_port"])
                bounds = tuple(meta["bounds"])
                for width, height in map(parse_frame, args.frames):
                    for reduction in args.reductions:
                        for mbits, rtt_ms in itertools.product(args.mbits, args.rtt_ms):
                            for cap in args.caps:
                                row = measure_drag(
                                    launcher,
                                    link,
                                    bounds,
                                    n_points=n_points,
                                    width=width,
                                    height=height,
                                    reduction=reduction,
                                    mbits=mbits,
                                    cap=cap == "on",
                                    drags=args.drags,
                                    steps=args.steps,
                                    step_ms=args.step_ms,
                                    rtt_ms=rtt_ms,
                                )
                                results["runs"].append(row)
                                print(json.dumps({k: row[k] for k in row if k not in ("frame_caps",)}), flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nWrote {args.out}", flush=True)
    print("\n" + format_drag_markdown(results))


DRIVER_KEYS = ("driver", "page", "clock_sync", "bokeh", "bokeh_direct", "http", "raw_ws")
WAIT_MS = 5.0
SLOW_WRITE_MS = 20.0


def _send_frames(bokeh: dict[str, Any]) -> list[dict[str, Any]] | None:
    if "frames" in bokeh:
        return bokeh["frames"]
    if "per_frame" in bokeh:  # results saved before the send summaries existed
        cols = bokeh["per_frame"]
        return [dict(zip(cols, vals, strict=True)) for vals in zip(*cols.values(), strict=True)]
    return None


def _spread(values) -> list[float] | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return [round(min(vals), 3), round(statistics.median(vals), 3), round(max(vals), 3)]


def summarize_sends(results: dict[str, Any]) -> None:
    """Reduce the main run's per-frame send readings to the summaries the notes cite.

    Adds ``bokeh.send`` to each run and a top-level ``send_summary``; both survive
    ``strip_frames``, so ``--out`` keeps them without the per-frame data."""
    overhead: Counter[int] = Counter()
    shaped: list[dict[str, Any]] = []
    for row in results["runs"]:
        frames = _send_frames(row["bokeh"])
        if frames is None:
            continue
        rest = []
        for f in frames:
            parts = (f["proxy_forwarded_bytes"], f["proxy_queued_bytes"], f["proxy_in_hand_bytes"])
            f = {**f, "server_socket_bytes": None if None in parts else f["ws_wire_bytes"] - sum(parts)}
            rest.append(f)
            overhead[f["ws_wire_bytes"] - f["dsag_bytes"]] += 1
            if row["mbits"]:
                shaped.append(f)
        row["bokeh"]["send"] = {
            "ws_write_ms": _spread(f["ws_write_ms"] for f in rest),
            "doc_lock_send_ms": _spread(f["doc_lock_send_ms"] for f in rest),
            **{
                key: (s[1] if (s := _spread(f[key] for f in rest)) else None)
                for key in (
                    "proxy_forwarded_bytes",
                    "proxy_in_hand_bytes",
                    "proxy_queued_bytes",
                    "server_socket_bytes",
                    "server_nwrite_bytes",
                )
            },
        }
    if not overhead:
        return
    summary: dict[str, Any] = {
        "sends": sum(overhead.values()),
        "framing_overhead_bytes": {str(k): v for k, v in sorted(overhead.items())},
    }
    waited = [f for f in shaped if f["ws_write_ms"] >= WAIT_MS]
    if shaped and waited:
        lo = min(f["dsag_bytes"] for f in waited)
        hi = max((f["dsag_bytes"] for f in shaped if f["ws_write_ms"] < WAIT_MS), default=lo)
        bands = []
        for label, rows in (
            ("below", [f for f in shaped if f["dsag_bytes"] < lo]),
            ("between", [f for f in shaped if lo <= f["dsag_bytes"] <= hi]),
            ("above", [f for f in shaped if f["dsag_bytes"] > hi]),
        ):
            hit = [f["ws_write_ms"] for f in rows if f["ws_write_ms"] >= WAIT_MS]
            bands.append(
                {
                    "band": label,
                    "frames": len(rows),
                    "waited": len(hit),
                    "dsag_bytes": _spread(f["dsag_bytes"] for f in rows),
                    "waited_write_ms": _spread(hit),
                }
            )
        slow = [f for f in shaped if f["ws_write_ms"] > SLOW_WRITE_MS]
        summary["shaped"] = {
            "wait_ms": WAIT_MS,
            "smallest_waited_bytes": lo,
            "largest_unwaited_bytes": hi,
            "bands": bands,
            "slow_write_ms": SLOW_WRITE_MS,
            "slow_frames": len(slow),
            "slow_buffered": {
                key: _spread(fn(f) for f in slow)
                for key, fn in (
                    ("left_bytes", lambda f: f["ws_wire_bytes"] - f["proxy_forwarded_bytes"]),
                    ("proxy_queued_bytes", lambda f: f["proxy_queued_bytes"]),
                    ("proxy_in_hand_bytes", lambda f: f["proxy_in_hand_bytes"]),
                    ("server_socket_bytes", lambda f: f["server_socket_bytes"]),
                    ("so_sndbuf_after", lambda f: f["so_sndbuf_after"]),
                )
            },
        }
    results["send_summary"] = summary


DEVTOOLS_MEDIANS = ("dsag_bytes", "transport_total_ms")


def strip_frames(results: dict[str, Any]) -> None:
    """Drop per-frame data, keeping medians and the summaries from ``summarize_sends``.

    The DevTools control keeps only the transport medians its comparison table uses."""
    for row in results["runs"]:
        for kind in ("bokeh", "bokeh_direct", "http", "raw_ws"):
            row.get(kind, {}).pop("frames", None)
            row.get(kind, {}).pop("per_frame", None)
        for part in row.get("devtools_control", {}).values():
            if isinstance(part, dict) and "median" in part:
                part.pop("frames", None)
                part["median"] = {k: part["median"][k] for k in DEVTOOLS_MEDIANS if k in part["median"]}


class DownloadProxy:
    """Pace each downstream TCP stream, including existing WebSocket connections, and delay
    both directions by ``delay`` seconds (half the round trip) without limiting the throughput.

    Reads use ``sock_recv`` with a fixed chunk size, so nothing is read ahead of the pacing
    beyond the upstream socket's receive buffer."""

    CHUNK = 32768

    def __init__(self, port: int):
        self.port = port
        self.bytes_per_second = 0.0
        self.delay = 0.0
        self.rcvbuf = None
        # Upstream local port (the server's peer port) -> socket and byte counters.
        self.conns: dict[int, dict[str, Any]] = {}

    async def relay(self, src, dst, hop=None):
        loop = asyncio.get_running_loop()
        # Chunks in flight on a delayed link, with the time each is due at the other end, and
        # how many have not landed yet.
        flight: asyncio.Queue = asyncio.Queue()
        flight.landing = 0

        async def land():
            while True:
                due, chunk = await flight.get()
                if due > loop.time():
                    await asyncio.sleep(due - loop.time())
                if not chunk:
                    with suppress(OSError):
                        dst.shutdown(socket.SHUT_WR)
                    return
                await loop.sock_sendall(dst, chunk)
                flight.landing -= 1
                if hop is not None:
                    hop["forwarded"] += len(chunk)

        lander = loop.create_task(land())
        try:
            await self._relay(src, dst, hop, flight)
            await lander
        finally:
            lander.cancel()

    async def _relay(self, src, dst, hop, flight):
        loop = asyncio.get_running_loop()
        credit = 0.0
        while True:
            start = loop.time()
            chunk = await loop.sock_recv(src, self.CHUNK)
            if not chunk:
                flight.landing += 1
                flight.put_nowait((loop.time() + self.delay, b""))
                return
            if hop is not None:
                hop["in_hand"] = len(chunk)
                if self.bytes_per_second:
                    # Charge before forwarding, including the first chunk. Only a late timer
                    # earns credit (at most one chunk); idle time cannot bank a burst.
                    now = loop.time()
                    duration = len(chunk) / self.bytes_per_second
                    deadline = now + duration - max(0, credit - (now - start))
                    await asyncio.sleep(deadline - now)
                    credit = min(duration, max(0, loop.time() - deadline))
            # Chunks still in flight land first, also once the delay is off.
            if self.delay or flight.landing:
                flight.landing += 1
                flight.put_nowait((loop.time() + self.delay, chunk))
                if hop is not None:
                    hop["in_hand"] = 0
                continue
            await loop.sock_sendall(dst, chunk)
            if hop is not None:
                hop["in_hand"] = 0
                hop["forwarded"] += len(chunk)

    async def serve(self, listener):
        loop = asyncio.get_running_loop()
        while True:
            client, _ = await loop.sock_accept(listener)
            client.setblocking(False)
            loop.create_task(self.connect(client))

    async def connect(self, client):
        loop = asyncio.get_running_loop()
        upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        hop = None
        try:
            upstream.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            upstream.setblocking(False)
            await loop.sock_connect(upstream, ("127.0.0.1", self.port))
            self.rcvbuf = upstream.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            hop = {"sock": upstream, "forwarded": 0, "in_hand": 0}
            self.conns[upstream.getsockname()[1]] = hop
            # Closing the page can reset Chromium's speculative connections.
            with suppress(BrokenPipeError, ConnectionResetError):
                await asyncio.gather(self.relay(client, upstream), self.relay(upstream, client, hop))
        finally:
            if hop is not None:
                self.conns.pop(upstream.getsockname()[1], None)
            client.close()
            upstream.close()


class Link:
    def __init__(self, base_url, proxy_port):
        self.base_url = base_url
        self.proxy_url = f"http://127.0.0.1:{proxy_port}"

    def url(self, mbits):
        return self.proxy_url if mbits else self.base_url

    def set_rate(self, mbits):
        http_get_json(f"{self.base_url}/bench/probe?action=rate&mbits={mbits}")


if __name__ == "__main__":
    main()
