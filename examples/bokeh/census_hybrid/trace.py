"""Scripted zoom and pan over the census app in Chromium, with frame times.

    python trace.py http://desktop:5090/census_hybrid [--mbps 100] [--dpr 2] [--headed] [--out trace.json]
        [--no-webgpu] [--extension python/datashader-bokeh/src/datashader_bokeh/dist]
        [--zoom-gestures 12] [--pans 4] [--pan-width 0.3]

Zooms from the whole US into Manhattan in wheel gestures, pans at block level and zooms back
out. ``--pans`` and ``--pan-width`` (a share of the plot's width per pan) set the pans; fewer
``--zoom-gestures`` pan at a wider level. For each gesture it records how long the view took to
settle after the last wheel or drag event (the final frame drawn and no request in flight), the
longest gap between animation frames (jank) and the longest main-thread task (PerformanceObserver
longtask), whether the view was drawn from server aggregates or resident points, the last
frame's decode, GPU copy and shade times, its format and its bytes on the wire and decoded,
and the renderer's request counters. ``--target x,y`` zooms towards another point than
Manhattan, for other apps. ``--mbps`` throttles the page's
download bandwidth through the DevTools protocol.

WebGPU is only exposed in a secure context, and a plain http page from another machine is not
one: Chromium is told to treat the app's origin as secure, which only the full Chromium build
honours, so the trace runs it in new headless mode rather than Playwright's headless shell.
``--no-webgpu`` launches it with WebGPU disabled so that the renderer falls back to WASM.
``--extension`` serves datashader_bokeh.min.js from a local build instead of the server's, to
trace a change to the extension against an unchanged server.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "js" / "datashader-js" / "tests"))
from conftest import gpu_args, secure_origin_args  # noqa: E402  (Chromium flags for WebGPU)

MANHATTAN = (-8_236_000.0, 4_975_000.0)
TARGET = MANHATTAN

FIND_JS = """() => {
  window.__ds = () => {
    const walk = (v) => {
      if (v.renderer_views) {
        const r = [...v.renderer_views.values()].find(x => x.stats)
        if (r) return {view: v, r}
      }
      for (const c of (v.child_views ?? [])) { const f = walk(c); if (f) return f }
      return null
    }
    for (const v of [...Bokeh.index]) { const f = walk(v); if (f) return f }
    return null
  }
  window.__gaps = []
  window.__longtasks = []
  new PerformanceObserver((list) => {
    for (const e of list.getEntries()) window.__longtasks.push([e.startTime, e.duration])
  }).observe({type: "longtask", buffered: true})
  let last = performance.now()
  const tick = (t) => { window.__gaps.push([t, t - last]); last = t; requestAnimationFrame(tick) }
  requestAnimationFrame(tick)
}"""

STATE_JS = """() => {
  const {view, r} = window.__ds()
  const f = view.frame, m = r.model
  const xr = [f.x_range.start, f.x_range.end], yr = [f.y_range.start, f.y_range.end]
  const box = m.resident_region
  const local = m.aggregation == "server" && box != null &&
    xr[0] >= box[0] && xr[1] <= box[1] && yr[0] >= box[2] && yr[1] <= box[3]
  return {
    settled: !r.busy && r.has_finished() && r.stats.drawn == r.stats.frames,
    debug: {busy: r.busy, finished: r.has_finished(), local_flag: r.local, requested: r.requested_id,
            received: r.received_id, min_response: r.min_response_id, request_timer: r.request_timer != null,
            refine_timer: r.refine_timer != null, decoding: r.decoding, shade_pending: r.shade_pending,
            drawn: r.stats.drawn, frames: r.stats.frames, request: m.aggregate_request?.id ?? null},
    xr, yr, local, mode: m.aggregation, backend: m.active_backend,
    stats: {requests: r.stats.requests, responses: r.stats.responses, stale: r.stats.stale,
            frames: r.stats.frames, uploads: r.stats.uploads, last_ms: r.stats.last_ms,
            decode_ms: r.stats.decode_ms ?? null},
    frame: r.aggregate == null || m.aggregation != "server" ? null : {agg: r.aggregate.agg, width: r.aggregate.width,
      height: r.aggregate.height, ncat: r.aggregate.ncat, decoded_bytes: r.aggregate.data?.byteLength ?? null,
      wire_bytes: m.aggregate_response?.byteLength ?? null},
    sx: f.x_scale.compute(%f), sy: f.y_scale.compute(%f), left: f.bbox.left, top: f.bbox.top,
    width: f.bbox.width, height: f.bbox.height,
  }
}"""


def state(page, target=None):
    return page.evaluate(STATE_JS % (target or TARGET))


def wait_settled(page, timeout_s=15, frames=None):
    """The state once settled and the seconds that took, and the seconds until the frame
    count first passed ``frames``."""
    t0 = time.perf_counter()
    first = None
    while time.perf_counter() - t0 < timeout_s:
        s = state(page)
        if first is None and frames is not None and s["stats"]["frames"] > frames:
            first = time.perf_counter() - t0
        if s["settled"]:
            return s, time.perf_counter() - t0, first
        page.wait_for_timeout(5)
    return state(page), None, first


def gesture(page, kind, i, steps, pan_width=0.3):
    s0 = state(page)
    plot = page.locator(".bk-Canvas").first.bounding_box()
    t_start = page.evaluate("performance.now()")
    if kind in ("zoom_in", "zoom_out"):
        x, y = plot["x"] + s0["left"] + s0["sx"], plot["y"] + s0["top"] + s0["sy"]
        x = min(max(x, plot["x"] + s0["left"] + 5), plot["x"] + s0["left"] + s0["width"] - 5)
        y = min(max(y, plot["y"] + s0["top"] + 5), plot["y"] + s0["top"] + s0["height"] - 5)
        page.mouse.move(x, y)
        for _ in range(steps):
            page.mouse.wheel(0, -120 if kind == "zoom_in" else 120)
            page.wait_for_timeout(16)
    else:
        cx, cy = plot["x"] + plot["width"] / 2, plot["y"] + plot["height"] / 2
        dx = (1 if i % 2 else -1) * plot["width"] * pan_width
        page.mouse.move(cx, cy)
        page.mouse.down()
        for k in range(1, steps + 1):
            page.mouse.move(cx + dx * k / steps, cy, steps=1)
            page.wait_for_timeout(16)
        page.mouse.up()
    t_input = page.evaluate("performance.now()")
    s1, settle, first = wait_settled(page, frames=s0["stats"]["frames"])
    gaps = page.evaluate(f"window.__gaps.filter(([t]) => t >= {t_start}).map(([, g]) => g)")
    longtasks = page.evaluate(f"window.__longtasks.filter(([t]) => t >= {t_start}).map(([, d]) => d)")
    span = s1["xr"][1] - s1["xr"][0]
    return {
        "i": i,
        "kind": kind,
        "span_km": round(span / 1000, 3),
        "input_ms": round(t_input - t_start, 1),
        "first_frame_ms": None if first is None else round(first * 1000, 1),
        "settle_ms": None if settle is None else round(settle * 1000, 1),
        "max_frame_gap_ms": round(max(gaps, default=0), 1),
        "max_longtask_ms": round(max(longtasks, default=0), 1),
        "decode_ms": None if s1["stats"]["decode_ms"] is None else round(s1["stats"]["decode_ms"], 1),
        # In server mode the aggregate step is the copy of the decoded frame to the GPU.
        "aggregate_ms": round(s1["stats"]["last_ms"].get("aggregate", math.nan), 1),
        "shade_ms": round(s1["stats"]["last_ms"].get("shade_and_snapshot", math.nan), 1),
        "local": s1["local"],
        "backend": s1["backend"],
        "frame": s1["frame"],
        "requests": s1["stats"]["requests"] - s0["stats"]["requests"],
        "responses": s1["stats"]["responses"] - s0["stats"]["responses"],
        "stale": s1["stats"]["stale"] - s0["stats"]["stale"],
        "uploads": s1["stats"]["uploads"] - s0["stats"]["uploads"],
        **({"unsettled_state": s1["debug"]} if settle is None else {}),
    }


def median(values):
    v = sorted(x for x in values if x is not None and not math.isnan(x))
    return v[len(v) // 2] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--mbps", type=float, default=0, help="download throttle in Mbit/s, 0 for none")
    ap.add_argument("--latency", type=float, default=0, help="added round trip latency in ms")
    ap.add_argument("--dpr", type=float, default=2)
    ap.add_argument("--width", type=int, default=1500)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--zoom-gestures", type=int, default=12)
    ap.add_argument("--pans", type=int, default=4)
    ap.add_argument("--pan-width", type=float, default=0.3, help="share of the plot width per pan")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--no-webgpu", action="store_true", help="launch Chromium with WebGPU disabled")
    ap.add_argument("--extension", type=Path, help="directory with a local datashader_bokeh.min.js build")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--target", help="x,y in data coordinates to zoom towards (default: Manhattan)")
    a = ap.parse_args()
    if a.target:
        global TARGET
        TARGET = tuple(float(v) for v in a.target.split(","))

    rows = []
    with sync_playwright() as p:
        args = ["--disable-blink-features=WebGPU"] if a.no_webgpu else gpu_args() + secure_origin_args(a.url)
        browser = p.chromium.launch(args=args, headless=not a.headed, channel="chromium")
        ctx = browser.new_context(viewport={"width": a.width, "height": a.height}, device_scale_factor=a.dpr)
        page = ctx.new_page()
        if a.extension:
            bundle = (a.extension / "datashader_bokeh.min.js").read_bytes()
            page.route(
                "**/datashader_bokeh.min.js*",
                lambda route: route.fulfill(body=bundle, content_type="application/javascript"),
            )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type in ("error", "warning") else None)
        if a.mbps or a.latency:
            cdp = ctx.new_cdp_session(page)
            cdp.send("Network.enable")
            cdp.send(
                "Network.emulateNetworkConditions",
                {
                    "offline": False,
                    "latency": a.latency,
                    "downloadThroughput": a.mbps * 1e6 / 8 if a.mbps else -1,
                    "uploadThroughput": -1,
                },
            )
        t0 = time.perf_counter()
        page.goto(a.url)
        page.wait_for_function("() => window.Bokeh && Bokeh.index && [...Bokeh.index].length > 0", timeout=120_000)
        page.evaluate(FIND_JS)
        page.wait_for_function("() => window.__ds() && window.__ds().r.stats.frames > 0", timeout=120_000)
        first, _, _ = wait_settled(page, 60)
        print(
            json.dumps({"first_frame_s": round(time.perf_counter() - t0, 2), "backend": first["backend"]}), flush=True
        )
        plan = [("zoom_in", 6)] * a.zoom_gestures + [("pan", 10)] * a.pans + [("zoom_out", 6)] * a.zoom_gestures
        for i, (kind, steps) in enumerate(plan):
            row = gesture(page, kind, i, steps, a.pan_width)
            if errors:
                row["console"], errors[:] = errors[:5], []
            rows.append(row)
            print(json.dumps(row), flush=True)
            page.wait_for_timeout(300)
        browser.close()
    settles = sorted(r["settle_ms"] for r in rows if r["settle_ms"] is not None)
    server = [r for r in rows if not r["local"]]
    firsts = sorted(r["first_frame_ms"] for r in server if r["first_frame_ms"] is not None)
    summary = {
        "server_gestures": len(server),
        "server_first_frame_median_ms": firsts[len(firsts) // 2] if firsts else None,
        "server_first_frame_max_ms": firsts[-1] if firsts else None,
        "server_settle_median_ms": sorted(r["settle_ms"] or 1e9 for r in server)[len(server) // 2] if server else None,
        "server_max_frame_gap_ms": max((r["max_frame_gap_ms"] for r in server), default=None),
        "server_max_longtask_ms": max((r["max_longtask_ms"] for r in server), default=None),
        **{f"server_{k}_median": median([r[k] for r in server]) for k in ("decode_ms", "aggregate_ms", "shade_ms")},
        "server_decode_max_ms": max((r["decode_ms"] for r in server if r["decode_ms"] is not None), default=None),
        **{
            f"server_{k}_median_mb": median([r["frame"][k] / 1e6 for r in server if r["frame"] and r["frame"][k]])
            for k in ("wire_bytes", "decoded_bytes")
        },
        "server_frames": sorted(
            {f"{f['agg']} {f['width']}x{f['height']}x{f['ncat']}" for f in (r["frame"] for r in server) if f}
        ),
        "gestures": len(rows),
        "unsettled": sum(r["settle_ms"] is None for r in rows),
        "settle_median_ms": settles[len(settles) // 2] if settles else None,
        "settle_max_ms": settles[-1] if settles else None,
        "max_frame_gap_ms": max(r["max_frame_gap_ms"] for r in rows),
        "local_gestures": sum(r["local"] for r in rows),
        "local_max_frame_gap_ms": max((r["max_frame_gap_ms"] for r in rows if r["local"]), default=None),
        "local_shade_median_ms": sorted(r["shade_ms"] for r in rows if r["local"])[sum(r["local"] for r in rows) // 2]
        if any(r["local"] for r in rows)
        else None,
        "stale": sum(r["stale"] for r in rows),
        "mbps": a.mbps,
        "dpr": a.dpr,
    }
    print(json.dumps(summary), flush=True)
    if a.out:
        a.out.write_text(json.dumps({"summary": summary, "gestures": rows}, indent=1))
    return 0 if not math.isnan(summary["max_frame_gap_ms"]) else 1


if __name__ == "__main__":
    sys.exit(main())
