# Server-frame transport latency (datashader-bokeh)

Where the time goes when `DatashaderRenderer` draws a server frame over Bokeh's property sync
(`aggregate_request` / `aggregate_response`), compared with the same DSAG bytes served over
plain HTTP and over a bare Tornado WebSocket from the same server.

Script: [`benchmarks/bokeh/bench_transport.py`](../../benchmarks/bokeh/bench_transport.py).
Data: [`docs/notes/data/transport_latency_results.json`](data/transport_latency_results.json)
(medians, per-configuration send summaries, the DevTools control's transport medians, wire
captures and server probes; per-frame data is not committed, `--frames-out` writes it). Every
table below, and every line set off as generated output, is the output of
`python benchmarks/bokeh/bench_transport.py --markdown docs/notes/data/transport_latency_results.json`.

Reproduce from the repository root after `pixi run build` (the task wraps the run in
`scripts/browser-lock.sh --exclusive` and `scripts/to.sh 3600`; about 25 minutes on the
machine below):

```
scripts/check-mem.sh 8 && pixi run --frozen bench-transport --devtools-control \
    --out docs/notes/data/transport_latency_results.json
```

## Summary

- **Bokeh ships `Bytes` as one binary WebSocket frame.** A `PATCH-DOC` carrying
  `aggregate_response` is 4 small JSON text frames plus 1 binary frame (`opcode=2`, no base64,
  no recompression): 229 bytes of overhead in every isolated capture, 0.004% to 0.083% of the
  payload.
- **Bokeh's protocol costs about 1 ms on localhost, and the WebSocket itself none.** Bokeh's
  transport time is 0.7 to 1.7 ms above plain HTTP `fetch()` of the same bytes, while a bare
  Tornado WebSocket is 0.2 to 0.8 ms *below* HTTP in all 16 localhost configurations. Through
  100 and 20 Mbit/s links all three stay within 17 ms of each other and 2 to 47 ms above the
  payload/rate floor: the DSAG byte count sets the time.
- **An attached DevTools client distorts these gaps.** Under Playwright, whose session enables
  the `Network` domain, Bokeh minus HTTP grows to 1.8 to 4.8 ms and bare WebSocket minus HTTP to
  +0.1 to +2.4 ms on frames of 1.4 MB and up. The timed passes here run without a DevTools
  connection.
- **Paint scheduling costs more than transport on localhost.** The renderer waits on BokehJS's
  throttled repaint twice per frame (rAF1 + rAF2: 16 to 42 ms on localhost), the largest
  browser-side stage in 13 of 16 localhost configurations; decode is larger for 1600x1200
  `count_cat` and 1e7 1600x1200 `color_sum`. Starting the shade straight from `on_response()`
  saved 17 to 34 ms per localhost frame (median 24 ms).
- **The server-side cost is `ServerSession._lock` held while large frames drain.** Bokeh
  holds the document lock until the WebSocket write returns, which on the shaped links
  happens once about 1.06 MB (median) is left in socket buffers. Frames under about 0.85 MB
  never waited and frames from 1.5 MB up always did, holding the lock for roughly
  (payload - 1.06 MB) / rate. For a
  4.8 MB `1600x1200 mean` frame that is 288 to 308 ms at 100 Mbit/s and 1.45 to 1.55 s at
  20 Mbit/s, and concurrent callbacks on the session wait just as long.
- **Memory: two extra payload copies per send, and older copies wait for the cyclic GC.**
  Besides the encoded result, a send allocates the id-patched copy that becomes the property
  and Tornado's framed copy (peak new allocations 2.00x the payload). The encoded result and
  the previous property stay allocated in closure cycles until the cyclic collector runs: one
  active 1e7 `1600x1200 mean` session left 15 DSAG buffers (52.1 MB across all sessions) before
  a forced GC and 10 (28.4 MB) after.
- **GIL: short stalls during a send, not one long hold.** A thread sleeping 0.5 ms overslept
  0.27 ms (median) during sends against 0.26 ms idle, with p95 0.64 vs 0.27 ms and a 1.6 ms
  maximum; that is scheduler jitter, a proxy for GIL contention, not GIL hold time.
- **Recommendation:** keep the Bokeh path. Fix the paint hop first (17 to 34 ms per frame,
  no protocol change), shrink slow-link payloads, and treat the document lock on slow links as
  the one reason that could justify a separate HTTP frame channel later.

## Method

### Setup

- **Machine:** Apple Silicon (`arm64`, macOS 26.4), 18 cores, 48 GB RAM.
- **Browser:** Playwright's `chrome-headless-shell` 159.0.8154.6 with `GPU_ARGS` and a
  1800x1350 window (device pixel ratio 1); WebGPU adapter `apple metal-3`. WebGPU shaded all
  1,152 measured Bokeh and control frames.
- **Stack:** Bokeh 3.10.2, Tornado 6.6.2, Python 3.13, `datashader-rs` release build,
  `datashader-bokeh` unmodified. All instrumentation is patched in by the benchmark process.
- **Data:** synthetic Gaussian mixture (600 clusters plus 10% uniform background), 5
  categories and a float32 value column, at 1e6 and 1e7 points, with
  `origin=data_origin(x, y)` as in the hybrid apps.
- **Frames:** 800x600 and 1600x1200 device pixels with `max_server_pixels` and
  `max_server_bytes` off, so requests are never downscaled. Reductions `count`, `mean`,
  `count_cat` (`server_color_sum_categories=None`) and `color_sum`
  (`server_color_sum_categories=1`, which forces colour sums on 5 categories).
- **Order:** within a page, the Bokeh pass runs first, then the direct-render pass, then all
  HTTP requests, then all raw WebSocket requests, so an order effect on the sub-2 ms
  localhost gaps is not ruled out.
- **Repeats:** 1 warmup plus 8 measured views per configuration, each a distinct
  near-full-extent pan and zoom; tables show medians. The HTTP and raw WebSocket controls
  replay the exact requests the renderer sent, on the same page and link, and the run checks
  that all three return the same number of bytes.
- **Server:** the Bokeh server runs in its own subprocess (same Tornado stack as
  `bokeh serve`) with `background=True`, so its event loop, GIL and memory are separate from
  the runner.

### Driver

Playwright's Chromium session enables the DevTools `Network` domain on every page it attaches
to. Chromium then sends each WebSocket frame it receives to the client as a
`Network.webSocketFrameReceived` event, base64-encoded, including every multi-megabyte DSAG
frame, while the frame is being timed. To keep that out of the measurement, the timed passes
run inside the page: when the app URL carries `?job=`, the benchmark's Bokeh template adds
`/bench/driver.js`, which waits for the renderer, aligns clocks, pans through the views
(polling with `requestAnimationFrame`), runs the controls and posts its marks back to the
server. Chromium is the same `chrome-headless-shell` Playwright uses, started with
Playwright's switches and `GPU_ARGS` but without `--remote-debugging-pipe`, so no DevTools
client exists during the run.

With `--devtools-control`, each localhost configuration also runs the same in-page job in a
Playwright-launched browser with the same window, alternating which goes first (section 3).
The wire capture in section 2 and the server probes in section 4 use Playwright; the server
probes measure server-side quantities.

### Clock alignment

Browser stages use `performance.now()` marks patched onto the renderer view; server stages use
`time.perf_counter()`. Before shaping is switched on, each page runs 20 sequential
`GET /bench/clock` requests and keeps the sample with the smallest round trip (Cristian's
algorithm):

```
offset_ms = server_perf_ms - (t_req_start + t_req_end) / 2
t_browser = t_server - offset_ms
```

The median minimum round trip was 0.40 ms (so offsets are good to about 0.2 ms), and a
10-sample check after each configuration found at most 0.10 ms of drift.

### Stages

Each Bokeh frame decomposes additively from `t_req_set` (the renderer assigns
`aggregate_request`) to `t_painted` (`ctx.drawImage` returns in `_paint`). `view->req` is
measured separately: from the page setting the ranges to the renderer setting the request,
52 to 67 ms (median per configuration), which includes the renderer's 50 ms
`REQUEST_DEBOUNCE_MS`.

1. `req->srv`: browser sets the request to `ServerSession._handle_patch` on the server.
2. `disp`: applying the patch and starting the job on the one-thread pool.
3. `agg`: `svc.aggregate(req)`.
4. `enc`: `svc.encode(grid, req)` (DSAG v1).
5. `bk prep`: `add_next_tick_callback`, taking `ServerSession._lock`, setting
   `aggregate_response` and `_serialize_patches`.
6. `net+rx`: from the start of the server's WebSocket write to `on_response()` in the browser.
   This covers the write, the wire and BokehJS parsing the `PATCH-DOC` and applying the
   property. BokehJS exposes no hook between the last byte arriving and the property change,
   and WebSocket messages have no resource timing, so this stage can't be split further. For
   the HTTP control, `PerformanceResourceTiming` splits out the receive time on its own
   (`responseEnd - responseStart`, the `HTTP rx` column in section 3).
7. `decode`: `aggregateFromWire(buf, {worker: true, colors})`.
8. `rAF1`: `on_response()` calls `request_paint()`; wait until `ds_render()` starts.
9. `shade`: GPU upload, `shadeToCanvas` and `createImageBitmap`.
10. `rAF2`: `ds_render()` calls `request_paint()`; wait until `_paint()` runs.
11. `blit`: `ctx.drawImage` in `_paint()`.

The renderer's own `transfer.ms` agrees with the sum of the stage 1 to 6 medians to within
1 ms in 42 of 48 configurations, and within 2.9 ms in all of them (a sum of medians is not the
median of the sums).

### Link shaping

Slower links are emulated by a rate-limited TCP proxy inside the server process, on the server's event loop (so shaped
runs add proxy scheduling work to the loop and GIL that the lock and callback-wait figures include). The page
loads through the proxy, so the Bokeh WebSocket, the HTTP `fetch()` and the raw WebSocket all
travel over it. The proxy forwards client-to-server traffic untouched and paces
server-to-client bytes with a token bucket at 100 or 20 Mbit/s (32 KiB chunks, no burst credit
from idle time). It reads with `sock_recv` one chunk at a time, so nothing is read ahead of the
pacing beyond its upstream socket's receive buffer. It asks for a 64 KiB `SO_RCVBUF`, but
macOS reported 335 KiB once connected, and section 4 measures how much actually queued there.
The rate is switched on after the page has loaded and the clocks are aligned, and applies to
already open connections. No latency is added, so the numbers isolate bandwidth; on a real
WAN every frame also pays one round trip on any of these transports.

Chromium's own network emulation (`Network.emulateNetworkConditions`) is not used: it needs a
DevTools client attached, and in a one-off check that is not part of the script it did not
pace WebSocket frames like a link.

## 1. Per-frame stage breakdown

| points | frame | reduction | link | DSAG KiB | view->req | req->srv | disp | agg | enc | bk prep | net+rx | decode | rAF1 | shade | rAF2 | blit | total |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | localhost | 158 | 62.5 | 0.4 | 0.3 | 1.2 | 3.0 | 0.7 | 0.9 | 2.7 | 5.8 | 5.7 | 28.1 | 0.1 | 49.5 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 61.5 | 0.7 | 0.4 | 1.3 | 3.1 | 0.9 | 14.5 | 2.7 | 9.6 | 5.1 | 27.9 | 0.1 | 66.0 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 64.7 | 0.6 | 0.3 | 1.2 | 3.0 | 0.7 | 67.7 | 2.7 | 6.5 | 5.1 | 28.4 | 0.1 | 117.2 |
| 1e6 | 800x600 | mean | localhost | 886 | 63.0 | 0.4 | 0.2 | 2.4 | 9.1 | 0.8 | 0.8 | 5.5 | 11.3 | 4.1 | 28.6 | 0.1 | 64.2 |
| 1e6 | 800x600 | mean | 100 Mbit | 886 | 60.0 | 0.8 | 0.4 | 3.3 | 10.4 | 1.1 | 76.5 | 5.5 | 9.6 | 4.5 | 28.5 | 0.1 | 138.1 |
| 1e6 | 800x600 | mean | 20 Mbit | 886 | 57.3 | 0.6 | 0.3 | 2.5 | 9.7 | 0.8 | 368.0 | 5.5 | 9.4 | 4.2 | 28.1 | 0.1 | 429.8 |
| 1e6 | 800x600 | count_cat | localhost | 411 | 63.1 | 0.6 | 0.3 | 3.8 | 6.5 | 1.0 | 0.8 | 9.4 | 9.8 | 7.3 | 25.9 | 0.0 | 67.0 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 60.5 | 0.9 | 0.4 | 3.9 | 3.7 | 1.1 | 36.5 | 8.8 | 12.1 | 7.0 | 21.9 | 0.1 | 99.9 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 60.5 | 0.6 | 0.3 | 3.4 | 3.5 | 1.0 | 171.5 | 8.3 | 11.0 | 6.7 | 26.1 | 0.0 | 233.4 |
| 1e6 | 800x600 | color_sum | localhost | 943 | 63.5 | 0.4 | 0.3 | 4.2 | 6.2 | 0.9 | 0.9 | 9.4 | 10.9 | 6.0 | 27.0 | 0.1 | 67.1 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 943 | 63.3 | 0.7 | 0.3 | 4.7 | 6.5 | 1.1 | 80.1 | 9.5 | 12.2 | 6.3 | 26.6 | 0.1 | 147.9 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 943 | 63.4 | 0.8 | 0.4 | 5.6 | 7.2 | 1.2 | 391.0 | 10.1 | 11.1 | 6.3 | 25.4 | 0.1 | 450.8 |
| 1e6 | 1600x1200 | count | localhost | 367 | 60.0 | 0.5 | 0.3 | 2.5 | 4.1 | 0.7 | 0.6 | 7.1 | 8.3 | 11.3 | 21.4 | 0.1 | 58.4 |
| 1e6 | 1600x1200 | count | 100 Mbit | 367 | 59.2 | 0.5 | 0.3 | 2.4 | 4.6 | 0.8 | 31.9 | 7.0 | 9.2 | 10.9 | 20.9 | 0.0 | 89.5 |
| 1e6 | 1600x1200 | count | 20 Mbit | 367 | 59.7 | 0.5 | 0.3 | 2.2 | 4.1 | 0.7 | 153.2 | 7.2 | 10.3 | 11.0 | 10.3 | 0.1 | 202.9 |
| 1e6 | 1600x1200 | mean | localhost | 1903 | 53.5 | 0.6 | 0.3 | 6.8 | 7.0 | 1.2 | 1.4 | 14.0 | 2.4 | 7.7 | 25.4 | 0.1 | 67.0 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1903 | 53.4 | 0.5 | 0.3 | 7.6 | 6.6 | 1.1 | 161.9 | 13.9 | 7.2 | 9.2 | 22.9 | 0.0 | 232.3 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1903 | 54.2 | 0.5 | 0.3 | 7.0 | 6.9 | 1.2 | 786.8 | 14.4 | 9.4 | 7.5 | 24.8 | 0.0 | 856.7 |
| 1e6 | 1600x1200 | count_cat | localhost | 842 | 67.3 | 0.5 | 0.3 | 5.1 | 7.2 | 0.9 | 0.7 | 26.1 | 8.1 | 16.5 | 16.9 | 0.1 | 82.2 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 842 | 54.1 | 0.5 | 0.3 | 4.6 | 7.3 | 1.0 | 71.0 | 27.1 | 7.2 | 15.7 | 12.9 | 0.0 | 151.1 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 842 | 63.7 | 0.5 | 0.3 | 4.8 | 6.6 | 0.9 | 348.1 | 25.6 | 7.6 | 16.3 | 4.3 | 0.1 | 417.8 |
| 1e6 | 1600x1200 | color_sum | localhost | 1941 | 67.2 | 0.7 | 0.4 | 8.0 | 6.8 | 1.5 | 1.6 | 30.9 | 16.0 | 16.6 | 15.6 | 0.1 | 97.2 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1941 | 58.4 | 0.9 | 0.5 | 8.7 | 7.5 | 2.0 | 166.1 | 28.3 | 7.0 | 13.7 | 13.9 | 0.1 | 249.6 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1941 | 58.2 | 0.8 | 0.4 | 9.3 | 7.3 | 2.5 | 803.2 | 31.9 | 7.0 | 16.0 | 5.7 | 0.0 | 883.6 |
| 1e7 | 800x600 | count | localhost | 268 | 60.1 | 0.5 | 0.3 | 2.8 | 3.4 | 1.0 | 0.8 | 3.2 | 4.5 | 5.7 | 17.6 | 0.1 | 41.5 |
| 1e7 | 800x600 | count | 100 Mbit | 268 | 52.4 | 0.8 | 0.4 | 2.6 | 3.4 | 1.0 | 24.1 | 3.1 | 14.9 | 5.5 | 27.6 | 0.1 | 83.2 |
| 1e7 | 800x600 | count | 20 Mbit | 268 | 63.9 | 0.7 | 0.4 | 2.9 | 3.7 | 0.9 | 112.7 | 3.4 | 8.2 | 5.6 | 27.7 | 0.0 | 165.9 |
| 1e7 | 800x600 | mean | localhost | 1465 | 53.8 | 0.6 | 0.3 | 8.6 | 8.1 | 1.4 | 1.3 | 6.7 | 3.2 | 4.0 | 25.9 | 0.0 | 62.5 |
| 1e7 | 800x600 | mean | 100 Mbit | 1465 | 64.2 | 0.7 | 0.3 | 8.0 | 7.8 | 1.3 | 128.6 | 6.3 | 8.2 | 5.0 | 28.4 | 0.1 | 191.9 |
| 1e7 | 800x600 | mean | 20 Mbit | 1465 | 62.5 | 0.5 | 0.2 | 7.0 | 6.6 | 1.1 | 608.5 | 6.2 | 8.1 | 4.0 | 28.9 | 0.1 | 676.8 |
| 1e7 | 800x600 | count_cat | localhost | 908 | 63.0 | 0.5 | 0.3 | 9.8 | 7.4 | 0.9 | 1.0 | 12.5 | 6.0 | 6.8 | 26.6 | 0.1 | 75.2 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 908 | 63.3 | 0.8 | 0.3 | 10.2 | 7.2 | 0.9 | 77.8 | 12.6 | 6.0 | 7.0 | 25.6 | 0.1 | 150.2 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 908 | 62.4 | 0.7 | 0.4 | 11.4 | 7.5 | 1.0 | 378.0 | 12.7 | 6.2 | 6.8 | 25.9 | 0.0 | 450.9 |
| 1e7 | 800x600 | color_sum | localhost | 2041 | 53.2 | 0.6 | 0.3 | 11.3 | 5.9 | 0.9 | 1.5 | 13.9 | 14.8 | 6.0 | 27.2 | 0.1 | 83.5 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2041 | 57.5 | 0.5 | 0.4 | 14.6 | 6.9 | 1.2 | 174.3 | 21.6 | 7.8 | 7.7 | 25.1 | 0.1 | 266.1 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2041 | 61.6 | 0.6 | 0.4 | 12.2 | 6.8 | 1.2 | 848.1 | 21.8 | 11.3 | 7.4 | 25.1 | 0.1 | 935.2 |
| 1e7 | 1600x1200 | count | localhost | 780 | 64.1 | 0.6 | 0.4 | 7.0 | 9.2 | 0.9 | 0.9 | 12.3 | 9.8 | 12.2 | 6.2 | 0.1 | 66.9 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 59.9 | 0.6 | 0.3 | 5.5 | 8.7 | 1.1 | 66.9 | 12.8 | 7.6 | 11.1 | 18.4 | 0.1 | 133.1 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 61.4 | 0.7 | 0.5 | 7.2 | 9.7 | 1.1 | 324.9 | 15.6 | 6.8 | 11.8 | 19.8 | 0.1 | 399.9 |
| 1e7 | 1600x1200 | mean | localhost | 4642 | 65.0 | 0.3 | 0.2 | 12.9 | 8.8 | 1.3 | 2.9 | 21.9 | 1.7 | 8.2 | 25.2 | 0.1 | 83.8 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4642 | 53.2 | 0.5 | 0.3 | 13.9 | 9.2 | 1.5 | 390.4 | 23.9 | 10.2 | 8.9 | 24.2 | 0.0 | 484.4 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4642 | 61.4 | 0.5 | 0.3 | 14.9 | 9.1 | 1.7 | 1917.1 | 24.8 | 4.3 | 10.0 | 23.1 | 0.1 | 2010.2 |
| 1e7 | 1600x1200 | count_cat | localhost | 2368 | 56.4 | 0.4 | 0.3 | 21.5 | 9.7 | 1.1 | 1.6 | 34.1 | 14.0 | 14.1 | 4.5 | 0.0 | 107.8 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2368 | 60.2 | 0.7 | 0.3 | 22.7 | 9.5 | 1.2 | 198.6 | 35.3 | 9.7 | 14.0 | 16.9 | 0.0 | 307.9 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2368 | 64.8 | 0.6 | 0.3 | 24.6 | 9.5 | 1.2 | 982.4 | 37.1 | 8.2 | 16.1 | 11.9 | 0.1 | 1084.2 |
| 1e7 | 1600x1200 | color_sum | localhost | 5274 | 67.2 | 0.5 | 0.4 | 46.2 | 10.6 | 1.6 | 3.4 | 42.9 | 10.2 | 14.8 | 17.7 | 0.0 | 148.2 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5274 | 60.9 | 0.6 | 0.4 | 45.3 | 10.5 | 1.6 | 449.5 | 61.7 | 12.9 | 15.8 | 14.7 | 0.1 | 608.3 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5274 | 62.8 | 0.6 | 0.4 | 44.8 | 11.1 | 1.6 | 2187.8 | 60.0 | 4.3 | 19.9 | 13.7 | 0.1 | 2343.8 |

- **Bokeh's server work is about 1 to 2 ms.** `bk prep` is 0.7 to 2.5 ms. Inside it,
  `_serialize_patches` takes 0.06 to 0.11 ms, setting the property 0.07 to 0.87 ms, and the
  hop through `add_next_tick_callback` 0.3 to 1.0 ms.
- **The two paint hops are usually the largest browser cost on localhost.** BokehJS throttles
  `PlotView` repaints to one per 16.7 ms window, then waits for the next animation frame.
  `on_response()` asks for a repaint after decoding (rAF1), the repaint starts `ds_render()`,
  and `ds_render()` asks for another one when the bitmap is ready (rAF2). Together they take
  16 to 42 ms on localhost, more than decode, shade or aggregate in 13 of 16 configurations;
  `blit` is 0.1 ms or less. The exceptions are the heavy frames: for 1600x1200 `count_cat`
  (both sizes) and 1e7 1600x1200 `color_sum`, decode (26 to 43 ms) is larger, and for the
  two 1e7 frames the aggregate (22 and 46 ms) is too. Section 5 measures what removing rAF1 saves.
- **On the shaped links, `net+rx` is the frame.** At 20 Mbit/s it is 58% of the total for
  the smallest frame (158 KiB) and up to 95% for the largest.
- **`color_sum` is about 2.2x the bytes of `count_cat` at 5 categories:** 5,274 vs 2,368 KiB
  at 1e7 1600x1200 and 2,041 vs 908 KiB at 800x600. That is why
  `server_color_sum_categories` defaults to 8.

## 2. How Bokeh ships `Bytes`

From Bokeh 3.10.2's source:

1. `aggregate_response` is `Nullable(Bytes)`.
2. `PATCH-DOC` serialises with `Serializer(deferred=True)`. `Serializer._encode_bytes()`
   (`bokeh/core/serialization.py`) turns the `bytes` into a `Buffer` and puts only a reference,
   `{"id": ...}`, in the JSON. Base64 is used only when `deferred=False`, for standalone HTML.
3. `Message.send()` (`bokeh/protocol/message.py`) writes the header, metadata and content
   JSON as text frames, then each buffer as a buffer-header text frame followed by a binary
   frame (`binary=True`).
4. `BokehTornado` leaves `websocket_compression_level=None`, so permessage-deflate is off and
   the DSAG bytes go out as they are.

Checked against the frames Chromium received in a separate, unshaped Playwright pass at 1e7
points (CDP `Network.webSocketFrameReceived`, one pan per configuration). For each response the
benchmark finds the binary frame carrying the DSAG id and takes the 4 text frames right
before it, checking that the first is a `PATCH-DOC` header. Everything else Chromium received
during the pan is counted separately (`other frames`: the `OK` replies to the browser's
patches). `Tornado counter - DSAG` is `WebSocketProtocol13._wire_bytes_out` over the send,
minus the DSAG size.

| frame | reduction | raw MB | DSAG bytes | binary frames | CDP binary bytes | PATCH-DOC text bytes | frame headers | overhead bytes | overhead % | Tornado counter - DSAG | other frames |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 800x600 | count | 1.92 | 275,090 | 1 | 275,090 | 209 | 20 | 229 | 0.0832% | 229 | 12 (336 B) |
| 800x600 | mean | 1.92 | 1,520,355 | 1 | 1,520,355 | 209 | 20 | 229 | 0.0151% | 229 | 12 (336 B) |
| 800x600 | count_cat | 9.60 | 935,977 | 1 | 935,977 | 209 | 20 | 229 | 0.0245% | 229 | 12 (336 B) |
| 800x600 | color_sum | 7.68 | 2,106,678 | 1 | 2,106,678 | 209 | 20 | 229 | 0.0109% | 229 | 12 (336 B) |
| 1600x1200 | count | 7.68 | 805,385 | 1 | 805,385 | 209 | 20 | 229 | 0.0284% | 229 | 12 (336 B) |
| 1600x1200 | mean | 7.68 | 4,805,616 | 1 | 4,805,616 | 209 | 20 | 229 | 0.0048% | 229 | 12 (336 B) |
| 1600x1200 | count_cat | 38.40 | 2,441,179 | 1 | 2,441,179 | 209 | 20 | 229 | 0.0094% | 229 | 12 (336 B) |
| 1600x1200 | color_sum | 30.72 | 5,437,833 | 1 | 5,437,833 | 209 | 20 | 229 | 0.0042% | 229 | 12 (336 B) |

Tornado counter - DSAG across the 384 main-run sends: 229 bytes in 382, 232 bytes in 2.

In these isolated captures the overhead is 229 bytes: 209 bytes of JSON in the 4 text frames
and 20 bytes of WebSocket frame headers. The JSON carries three Bokeh-generated ids (the
`msgid` and the buffer id twice), so it grows by a byte whenever one of them gains a digit,
which is where the main run's two 232-byte sends come from.

## 3. Bokeh WebSocket vs plain HTTP and a bare WebSocket

Two benchmark-only handlers mounted with Bokeh's `extra_patterns` run the same
`svc.aggregate` + `svc.encode` on their own one-thread pool:

- `POST /bench/aggregate` returns the DSAG bytes as `application/octet-stream`; the page reads
  them with `fetch()` and `arrayBuffer()`.
- `/bench/ws` is a `tornado.websocket.WebSocketHandler` that answers each JSON request with
  `write_message(buf, binary=True)`; the page uses a plain `WebSocket`.

The page decodes and shades both with the same datashader-js calls the renderer uses
(`aggregateFromWire` in a worker, `uploadAggregate`, `shadeToCanvas`). `tx` columns are
transport only: time from request to bytes in hand, minus `agg` and `enc`. `payload/rate` is
the floor `dsag_bytes * 8 / rate`. `HTTP rx` is `responseEnd - responseStart`. `HTTP total
(imm)` blits as soon as the bitmap is ready; `HTTP total (rAF)` waits for one animation frame
after the blit, which is the closer comparison with the renderer's painted frame.

| points | frame | reduction | link | DSAG KiB | payload/rate | Bokeh tx | raw WS tx | HTTP tx | Bokeh-HTTP | raw WS-HTTP | HTTP rx | Bokeh total | HTTP total (rAF) | HTTP total (imm) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | localhost | 158 | - | 2.5 | 0.7 | 1.4 | +1.2 | -0.6 | 0.1 | 49.5 | 15.8 | 12.2 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 13.0 | 16.4 | 15.0 | 15.8 | +0.6 | -0.7 | 10.7 | 66.0 | 31.5 | 27.8 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 64.8 | 69.1 | 67.3 | 67.8 | +1.3 | -0.5 | 51.6 | 117.2 | 79.9 | 79.8 |
| 1e6 | 800x600 | mean | localhost | 886 | - | 2.5 | 1.0 | 1.6 | +0.9 | -0.6 | 0.3 | 64.2 | 23.4 | 22.5 |
| 1e6 | 800x600 | mean | 100 Mbit | 886 | 72.5 | 78.8 | 75.1 | 75.6 | +3.2 | -0.5 | 71.0 | 138.1 | 95.0 | 95.0 |
| 1e6 | 800x600 | mean | 20 Mbit | 886 | 362.7 | 369.6 | 372.4 | 369.2 | +0.4 | +3.2 | 352.9 | 429.8 | 390.1 | 390.1 |
| 1e6 | 800x600 | count_cat | localhost | 411 | - | 2.8 | 1.2 | 1.9 | +0.9 | -0.8 | 0.2 | 67.0 | 34.3 | 29.9 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 33.7 | 38.9 | 36.8 | 37.7 | +1.2 | -0.9 | 32.4 | 99.9 | 61.6 | 61.5 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 168.4 | 173.4 | 172.4 | 173.2 | +0.2 | -0.8 | 156.6 | 233.4 | 194.2 | 194.2 |
| 1e6 | 800x600 | color_sum | localhost | 943 | - | 2.5 | 1.0 | 1.8 | +0.7 | -0.8 | 0.2 | 67.1 | 28.6 | 27.1 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 943 | 77.2 | 83.4 | 81.4 | 81.5 | +1.8 | -0.2 | 76.2 | 147.9 | 110.5 | 110.4 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 943 | 386.1 | 393.4 | 393.1 | 391.7 | +1.7 | +1.4 | 375.0 | 450.8 | 419.4 | 419.4 |
| 1e6 | 1600x1200 | count | localhost | 367 | - | 2.2 | 1.0 | 1.5 | +0.7 | -0.5 | 0.2 | 58.4 | 23.1 | 23.0 |
| 1e6 | 1600x1200 | count | 100 Mbit | 367 | 30.1 | 33.7 | 32.2 | 33.0 | +0.6 | -0.8 | 28.1 | 89.5 | 52.5 | 52.5 |
| 1e6 | 1600x1200 | count | 20 Mbit | 367 | 150.5 | 154.7 | 154.8 | 154.1 | +0.7 | +0.7 | 138.4 | 202.9 | 179.1 | 179.0 |
| 1e6 | 1600x1200 | mean | localhost | 1903 | - | 3.4 | 1.9 | 2.4 | +1.0 | -0.6 | 0.5 | 67.0 | 50.4 | 37.4 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1903 | 155.9 | 163.8 | 161.6 | 161.7 | +2.1 | -0.1 | 156.6 | 232.3 | 197.9 | 197.8 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1903 | 779.6 | 788.7 | 788.2 | 788.7 | -0.1 | -0.5 | 771.9 | 856.7 | 826.0 | 825.9 |
| 1e6 | 1600x1200 | count_cat | localhost | 842 | - | 2.5 | 1.2 | 1.8 | +0.7 | -0.6 | 0.3 | 82.2 | 54.0 | 53.9 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 842 | 68.9 | 72.7 | 71.0 | 71.7 | +0.9 | -0.8 | 66.8 | 151.1 | 122.5 | 122.4 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 842 | 344.7 | 350.1 | 348.5 | 348.8 | +1.2 | -0.3 | 332.4 | 417.8 | 404.4 | 404.3 |
| 1e6 | 1600x1200 | color_sum | localhost | 1941 | - | 4.2 | 2.1 | 2.9 | +1.3 | -0.8 | 0.6 | 97.2 | 69.5 | 69.3 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1941 | 159.0 | 169.1 | 167.6 | 167.8 | +1.3 | -0.2 | 161.7 | 249.6 | 236.8 | 236.7 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1941 | 794.9 | 806.7 | 803.6 | 805.7 | +1.0 | -2.1 | 788.0 | 883.6 | 869.2 | 869.0 |
| 1e7 | 800x600 | count | localhost | 268 | - | 2.7 | 0.9 | 1.5 | +1.2 | -0.5 | 0.2 | 41.5 | 16.1 | 16.1 |
| 1e7 | 800x600 | count | 100 Mbit | 268 | 21.9 | 26.3 | 24.1 | 24.9 | +1.4 | -0.8 | 19.9 | 83.2 | 43.5 | 39.1 |
| 1e7 | 800x600 | count | 20 Mbit | 268 | 109.7 | 114.9 | 112.6 | 114.0 | +0.9 | -1.5 | 96.7 | 165.9 | 129.8 | 129.8 |
| 1e7 | 800x600 | mean | localhost | 1465 | - | 3.9 | 1.5 | 2.3 | +1.6 | -0.8 | 0.5 | 62.5 | 29.9 | 27.7 |
| 1e7 | 800x600 | mean | 100 Mbit | 1465 | 120.0 | 131.2 | 126.6 | 128.6 | +2.6 | -2.0 | 123.2 | 191.9 | 153.8 | 153.8 |
| 1e7 | 800x600 | mean | 20 Mbit | 1465 | 600.2 | 610.3 | 610.2 | 609.7 | +0.6 | +0.4 | 593.9 | 676.8 | 633.5 | 633.5 |
| 1e7 | 800x600 | count_cat | localhost | 908 | - | 2.7 | 1.2 | 1.9 | +0.8 | -0.7 | 0.3 | 75.2 | 47.9 | 39.9 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 908 | 74.4 | 79.8 | 77.7 | 78.7 | +1.1 | -1.0 | 73.1 | 150.2 | 117.6 | 117.5 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 908 | 372.0 | 379.9 | 376.8 | 378.0 | +1.9 | -1.1 | 360.7 | 450.9 | 415.9 | 415.8 |
| 1e7 | 800x600 | color_sum | localhost | 2041 | - | 3.2 | 1.6 | 2.3 | +1.0 | -0.7 | 0.6 | 83.5 | 50.9 | 38.9 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2041 | 167.2 | 176.5 | 174.0 | 174.3 | +2.2 | -0.3 | 169.0 | 266.1 | 220.4 | 220.3 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2041 | 836.1 | 851.2 | 855.4 | 855.8 | -4.6 | -0.3 | 837.9 | 935.2 | 907.4 | 907.2 |
| 1e7 | 1600x1200 | count | localhost | 780 | - | 2.8 | 0.9 | 1.5 | +1.3 | -0.5 | 0.2 | 66.9 | 31.9 | 29.6 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 63.9 | 69.0 | 67.3 | 68.0 | +1.0 | -0.7 | 62.8 | 133.1 | 97.0 | 97.0 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 319.3 | 327.4 | 326.9 | 326.0 | +1.4 | +0.9 | 309.6 | 399.9 | 367.2 | 367.1 |
| 1e7 | 1600x1200 | mean | localhost | 4642 | - | 4.9 | 3.2 | 3.5 | +1.5 | -0.2 | 1.4 | 83.8 | 53.0 | 53.0 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4642 | 380.3 | 393.0 | 391.8 | 392.6 | +0.4 | -0.8 | 386.5 | 484.4 | 449.2 | 449.2 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4642 | 1901.3 | 1919.6 | 1922.9 | 1921.2 | -1.6 | +1.7 | 1903.3 | 2010.2 | 1987.8 | 1987.7 |
| 1e7 | 1600x1200 | count_cat | localhost | 2368 | - | 3.4 | 2.0 | 2.6 | +0.8 | -0.6 | 0.8 | 107.8 | 77.6 | 77.5 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2368 | 194.0 | 201.0 | 199.4 | 199.8 | +1.2 | -0.4 | 194.8 | 307.9 | 278.5 | 278.4 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2368 | 969.8 | 984.5 | 986.9 | 981.7 | +2.8 | +5.2 | 964.9 | 1084.2 | 1067.9 | 1067.8 |
| 1e7 | 1600x1200 | color_sum | localhost | 5274 | - | 5.9 | 3.5 | 4.2 | +1.7 | -0.7 | 1.8 | 148.2 | 114.7 | 114.5 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5274 | 432.1 | 452.1 | 458.9 | 453.8 | -1.6 | +5.1 | 446.9 | 608.3 | 580.4 | 580.2 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5274 | 2160.4 | 2190.9 | 2200.7 | 2207.8 | -16.9 | -7.1 | 2189.8 | 2343.8 | 2338.8 | 2338.7 |

On localhost the bare WebSocket is faster than HTTP in every configuration (0.2 to 0.8 ms,
median 0.6 ms), so WebSocket transport costs nothing here; Bokeh is 0.7 to 1.7 ms slower than
HTTP and 1.2 to 2.3 ms slower than the bare WebSocket, which is its protocol work on both
sides (next-tick hop, property set, serialisation, BokehJS applying the patch). Through the
proxy all three transports land 2 to 47 ms above the floor and within 17 ms of each other,
with no consistent sign between Bokeh and HTTP (-16.9 to +3.2 ms). The localhost
`Bokeh total` vs `HTTP total (rAF)` gap is almost entirely the paint hops from section 1, not
transport.

The same localhost jobs with Playwright attached:

`PW` columns: the same in-page job with Playwright attached (Network domain enabled).

| points | frame | reduction | DSAG KiB | Bokeh tx | raw WS tx | HTTP tx | Bokeh-HTTP | raw WS-HTTP | PW Bokeh tx | PW raw WS tx | PW HTTP tx | PW Bokeh-HTTP | PW raw WS-HTTP | ran first |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1e6 | 800x600 | count | 158 | 2.5 | 0.7 | 1.4 | +1.2 | -0.6 | 2.4 | 0.7 | 1.4 | +1.0 | -0.7 | detached |
| 1e6 | 800x600 | mean | 886 | 2.5 | 1.0 | 1.6 | +0.9 | -0.6 | 3.3 | 1.9 | 2.1 | +1.2 | -0.1 | playwright |
| 1e6 | 800x600 | count_cat | 411 | 2.8 | 1.2 | 1.9 | +0.9 | -0.8 | 3.7 | 1.5 | 2.2 | +1.5 | -0.7 | detached |
| 1e6 | 800x600 | color_sum | 943 | 2.5 | 1.0 | 1.8 | +0.7 | -0.8 | 3.5 | 2.1 | 2.2 | +1.2 | -0.1 | playwright |
| 1e6 | 1600x1200 | count | 367 | 2.2 | 1.0 | 1.5 | +0.7 | -0.5 | 2.8 | 1.2 | 1.9 | +0.9 | -0.7 | detached |
| 1e6 | 1600x1200 | mean | 1903 | 3.4 | 1.9 | 2.4 | +1.0 | -0.6 | 5.6 | 3.8 | 3.5 | +2.1 | +0.2 | playwright |
| 1e6 | 1600x1200 | count_cat | 842 | 2.5 | 1.2 | 1.8 | +0.7 | -0.6 | 3.4 | 2.1 | 2.1 | +1.3 | -0.1 | detached |
| 1e6 | 1600x1200 | color_sum | 1941 | 4.2 | 2.1 | 2.9 | +1.3 | -0.8 | 6.4 | 4.1 | 3.9 | +2.5 | +0.2 | playwright |
| 1e7 | 800x600 | count | 268 | 2.7 | 0.9 | 1.5 | +1.2 | -0.5 | 3.0 | 1.2 | 1.9 | +1.1 | -0.7 | detached |
| 1e7 | 800x600 | mean | 1465 | 3.9 | 1.5 | 2.3 | +1.6 | -0.8 | 5.4 | 3.5 | 3.4 | +2.0 | +0.1 | playwright |
| 1e7 | 800x600 | count_cat | 908 | 2.7 | 1.2 | 1.9 | +0.8 | -0.7 | 4.1 | 2.1 | 2.3 | +1.7 | -0.2 | detached |
| 1e7 | 800x600 | color_sum | 2041 | 3.2 | 1.6 | 2.3 | +1.0 | -0.7 | 5.2 | 3.7 | 3.4 | +1.8 | +0.4 | playwright |
| 1e7 | 1600x1200 | count | 780 | 2.8 | 0.9 | 1.5 | +1.3 | -0.5 | 3.7 | 1.7 | 2.0 | +1.7 | -0.3 | detached |
| 1e7 | 1600x1200 | mean | 4642 | 4.9 | 3.2 | 3.5 | +1.5 | -0.2 | 9.7 | 7.2 | 5.3 | +4.4 | +1.9 | playwright |
| 1e7 | 1600x1200 | count_cat | 2368 | 3.4 | 2.0 | 2.6 | +0.8 | -0.6 | 6.0 | 4.0 | 3.4 | +2.6 | +0.6 | detached |
| 1e7 | 1600x1200 | color_sum | 5274 | 5.9 | 3.5 | 4.2 | +1.7 | -0.7 | 11.3 | 8.9 | 6.4 | +4.8 | +2.4 | playwright |

With the DevTools client attached, the transports slow down by different amounts, so their
gaps change: on the 7 configurations with frames of 1.4 MB and up, Bokeh minus HTTP goes from
0.8 to 1.7 ms to 1.8 to 4.8 ms, and bare WebSocket minus HTTP from -0.8 to -0.2 ms to +0.1 to
+2.4 ms. A Playwright-driven timing of these transports would wrongly attribute part of
Bokeh's gap to the WebSocket.

### What HTTP would add and cost

HTTP would add:

- **No document lock while bytes drain.** Tornado writes an HTTP response without
  `ServerSession._lock`, so other callbacks on the session keep running while a large frame
  goes out on a slow link (section 4).
- **Cancellation and parallel requests.** `AbortController` can drop a frame mid-transfer
  when the user pans again, and several renderers or a preview plus the exact frame don't
  queue behind one WebSocket.
- **Caching** for addressable requests (tiles, pyramid levels) via `Cache-Control`, ETags
  or a CDN. Little use for arbitrary pan/zoom ranges.
- **`Content-Encoding`** brings nothing for DSAG v1, which is already deflated; a better codec
  (zstd) works over either transport.

HTTP would cost:

- **Auth and session plumbing.** The Bokeh WebSocket already carries the signed session
  token, the origin allowlist and `AuthProvider`. An HTTP endpoint needs its own token or
  cookie checks, CSRF/CORS handling and a map from request to session, renderer and
  `AggregationService`, cleaned up in `on_session_destroyed` and kept sticky behind
  multi-process load balancers.
- **A second channel to deploy.** Easy when datashader-bokeh owns the server, harder under
  `panel serve` prefixes, JupyterHub or Binder proxies, `server_document` embeds and hosts that
  own `extra_patterns`.
- **No push.** Server-initiated frames (`refresh()`, streaming, a preview followed by the exact
  frame) still need the WebSocket.

## 4. Server-side costs while an answer is sent

### Document lock

Bokeh 3.10.2's `ServerSession._needs_document_lock` (`bokeh/server/session.py:112-157`) takes
`self._lock`, runs the callback, and then awaits `_send_pending_patches` before releasing it,
with the comment "Finish response generation and writes before releasing the document lock,
even if the callback was cancelled". `_send_pending_patches` awaits
`connection.send_message()`, which awaits Tornado's `stream.write()`, and that only returns
once the kernel has accepted the last byte. With `background=True` the aggregate and encode run
outside the lock, but the property set and the whole write still run inside it.

Per-configuration spreads over the main run's 8 frames (`background=True`). `lock` is
from the property set to the end of the write. When the write returns, the server reads where
the message's bytes are: what the proxy passed on to Chromium during the write, the chunk it
is pacing, its upstream receive queue (`FIONREAD`), and by subtraction what is still in the
server socket, the only other place they can be on loopback. `SO_NWRITE` is the server
socket's unacknowledged byte count, for reference.

Byte columns are medians over the frames, read when Tornado's write returned. `server socket` is the message's wire bytes minus the three proxy columns; `SO_NWRITE` is the server socket's unacknowledged bytes, which overlap the proxy queue.

| points | frame | reduction | link | DSAG KiB | SO_SNDBUF KiB | WS write ms (min / med / max) | lock ms (min / med / max) | passed on during write KiB | proxy in hand KiB | proxy queue KiB | server socket KiB | SO_NWRITE KiB |
|---:|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | localhost | 158 | 184 | 0.3 / 0.4 / 0.6 | 0.6 / 0.9 / 1.2 | - | - | - | - | 54 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 184 | 0.4 / 0.6 / 0.8 | 0.7 / 1.1 / 1.5 | 0 | 32 | 126 | 0 | 39 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 184 | 0.4 / 0.5 / 0.9 | 0.6 / 0.8 / 1.3 | 0 | 0 | 156 | 0 | 39 |
| 1e6 | 800x600 | mean | localhost | 886 | 960 | 0.5 / 0.5 / 0.9 | 0.8 / 1.1 / 1.7 | - | - | - | - | 664 |
| 1e6 | 800x600 | mean | 100 Mbit | 886 | 624 | 0.6 / 1.2 / 7.3 | 1.0 / 1.8 / 8.0 | 0 | 32 | 447 | 390 | 390 |
| 1e6 | 800x600 | mean | 20 Mbit | 886 | 464 | 0.7 / 1.2 / 29.3 | 1.2 / 2.2 / 29.7 | 0 | 32 | 519 | 338 | 338 |
| 1e6 | 800x600 | count_cat | localhost | 411 | 440 | 0.4 / 0.5 / 0.6 | 0.8 / 1.0 / 1.2 | - | - | - | - | 0 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 432 | 0.7 / 0.9 / 1.1 | 1.1 / 1.5 / 1.7 | 0 | 32 | 374 | 0 | 1 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 368 | 0.5 / 0.7 / 1.0 | 0.8 / 1.1 / 1.7 | 0 | 16 | 380 | 0 | 6 |
| 1e6 | 800x600 | color_sum | localhost | 943 | 1000 | 0.4 / 0.5 / 0.7 | 0.8 / 1.0 / 1.9 | - | - | - | - | 95 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 943 | 464 | 0.5 / 1.2 / 9.5 | 0.9 / 1.8 / 9.9 | 0 | 32 | 559 | 358 | 358 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 943 | 544 | 0.8 / 1.0 / 68.6 | 1.4 / 1.7 / 69.4 | 0 | 32 | 515 | 402 | 402 |
| 1e6 | 1600x1200 | count | localhost | 367 | 364 | 0.4 / 0.5 / 1.0 | 0.7 / 0.8 / 1.5 | - | - | - | - | 0 |
| 1e6 | 1600x1200 | count | 100 Mbit | 367 | 376 | 0.4 / 0.5 / 1.1 | 0.8 / 0.9 / 1.5 | 0 | 32 | 335 | 0 | 2 |
| 1e6 | 1600x1200 | count | 20 Mbit | 367 | 400 | 0.4 / 0.5 / 0.8 | 0.7 / 0.8 / 1.1 | 0 | 0 | 340 | 29 | 30 |
| 1e6 | 1600x1200 | mean | localhost | 1903 | 1888 | 0.7 / 0.9 / 1.0 | 1.3 / 1.5 / 2.1 | - | - | - | - | 302 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1903 | 432 | 73.9 / 85.7 / 98.7 | 74.8 / 86.3 / 99.2 | 992 | 32 | 556 | 304 | 304 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1903 | 552 | 346.9 / 385.1 / 452.0 | 347.5 / 385.9 / 453.0 | 928 | 32 | 540 | 351 | 351 |
| 1e6 | 1600x1200 | count_cat | localhost | 842 | 744 | 0.4 / 0.5 / 0.6 | 0.8 / 0.9 / 1.2 | - | - | - | - | 0 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 842 | 624 | 0.5 / 0.6 / 0.8 | 0.8 / 1.0 / 1.1 | 0 | 32 | 479 | 336 | 367 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 842 | 520 | 0.4 / 0.6 / 42.3 | 0.8 / 1.0 / 42.6 | 0 | 32 | 487 | 311 | 311 |
| 1e6 | 1600x1200 | color_sum | localhost | 1941 | 1824 | 0.9 / 1.0 / 1.1 | 1.6 / 1.8 / 2.4 | - | - | - | - | 205 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1941 | 512 | 72.4 / 84.6 / 94.3 | 73.5 / 85.5 / 95.1 | 976 | 32 | 556 | 378 | 378 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1941 | 640 | 305.1 / 339.4 / 398.0 | 305.9 / 340.2 / 399.2 | 816 | 32 | 555 | 526 | 526 |
| 1e7 | 800x600 | count | localhost | 268 | 312 | 0.5 / 0.6 / 0.8 | 1.1 / 1.2 / 1.4 | - | - | - | - | 0 |
| 1e7 | 800x600 | count | 100 Mbit | 268 | 312 | 0.6 / 0.9 / 1.0 | 1.1 / 1.3 / 1.9 | 0 | 32 | 232 | 1 | 15 |
| 1e7 | 800x600 | count | 20 Mbit | 268 | 280 | 0.6 / 0.8 / 1.3 | 1.1 / 1.3 / 1.9 | 0 | 32 | 234 | 0 | 20 |
| 1e7 | 800x600 | mean | localhost | 1465 | 1304 | 0.6 / 1.1 / 1.7 | 1.4 / 2.1 / 3.0 | - | - | - | - | 0 |
| 1e7 | 800x600 | mean | 100 Mbit | 1465 | 568 | 28.6 / 39.1 / 49.3 | 29.6 / 40.1 / 49.7 | 416 | 32 | 549 | 478 | 478 |
| 1e7 | 800x600 | mean | 20 Mbit | 1465 | 632 | 137.2 / 175.6 / 255.1 | 137.7 / 176.1 / 255.7 | 400 | 32 | 546 | 505 | 505 |
| 1e7 | 800x600 | count_cat | localhost | 908 | 796 | 0.6 / 0.8 / 0.9 | 1.1 / 1.2 / 1.6 | - | - | - | - | 0 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 908 | 468 | 0.7 / 2.6 / 12.3 | 1.1 / 3.1 / 13.0 | 16 | 32 | 542 | 319 | 319 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 908 | 632 | 0.6 / 0.8 / 1.0 | 1.1 / 1.4 / 1.6 | 0 | 32 | 407 | 471 | 471 |
| 1e7 | 800x600 | color_sum | localhost | 2041 | 2144 | 0.7 / 0.7 / 1.2 | 1.2 / 1.3 / 1.9 | - | - | - | - | 1771 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2041 | 624 | 72.6 / 77.3 / 92.8 | 73.5 / 78.2 / 93.5 | 896 | 32 | 540 | 588 | 588 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2041 | 496 | 437.1 / 451.3 / 480.4 | 437.8 / 452.1 / 480.9 | 1072 | 32 | 539 | 389 | 389 |
| 1e7 | 1600x1200 | count | localhost | 780 | 816 | 0.5 / 0.7 / 1.0 | 0.9 / 1.2 / 1.4 | - | - | - | - | 213 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 456 | 0.8 / 1.0 / 1.8 | 1.3 / 1.6 / 2.4 | 0 | 32 | 499 | 240 | 240 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 632 | 0.7 / 0.9 / 1.1 | 1.2 / 1.5 / 2.0 | 0 | 32 | 503 | 252 | 252 |
| 1e7 | 1600x1200 | mean | localhost | 4642 | 4096 | 1.3 / 2.0 / 2.3 | 2.3 / 2.9 / 3.5 | - | - | - | - | 293 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4642 | 640 | 286.6 / 298.5 / 306.7 | 288.1 / 299.3 / 307.9 | 3568 | 32 | 555 | 480 | 480 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4642 | 640 | 1452.9 / 1487.6 / 1546.8 | 1454.4 / 1488.5 / 1548.1 | 3600 | 32 | 547 | 457 | 457 |
| 1e7 | 1600x1200 | count_cat | localhost | 2368 | 2524 | 0.7 / 0.9 / 1.1 | 1.3 / 1.5 / 1.7 | - | - | - | - | 1836 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2368 | 640 | 94.2 / 104.8 / 113.5 | 95.0 / 105.4 / 114.2 | 1232 | 32 | 554 | 578 | 578 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2368 | 632 | 505.0 / 534.6 / 572.0 | 505.6 / 535.3 / 572.6 | 1280 | 32 | 547 | 503 | 503 |
| 1e7 | 1600x1200 | color_sum | localhost | 5274 | 4096 | 2.0 / 2.2 / 3.0 | 2.9 / 3.2 / 3.9 | - | - | - | - | 434 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5274 | 636 | 338.0 / 353.8 / 369.1 | 338.9 / 354.7 / 370.0 | 4176 | 32 | 545 | 501 | 501 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5274 | 640 | 1655.3 / 1725.8 / 1844.1 | 1656.1 / 1726.8 / 1845.0 | 4160 | 32 | 553 | 537 | 537 |

| payload | DSAG MB | frames | waited | waits ms (min / med / max) |
|---|---|---:|---:|---|
| below the smallest that waited | 0.16 to 0.84 | 82 | 0 | - |
| overlap | 0.85 to 0.97 | 62 | 13 | 6.7 / 15.2 / 68.6 |
| above the largest that did not wait | 1.49 to 5.46 | 112 | 112 | 28.6 / 305.8 / 1844.1 |

Every localhost frame released the lock within 3.9 ms. On the shaped links (table above, a
frame "waited" when its WebSocket write took 5 ms or more), frames under 0.85 MB never waited
on the write; frames of 0.85 to 0.97 MB sometimes waited 7 to 69 ms; and every larger frame
held the lock for about (payload - buffered) / rate. The buffered amount is measured, not
inferred, from the frames whose write took over 20 ms:

| quantity | min KiB | median KiB | max KiB | min MB | median MB | max MB |
|---|---:|---:|---:|---:|---:|---:|
| left when the write returned | 747 | 1038 | 1235 | 0.76 | 1.06 | 1.26 |
| proxy receive queue | 477 | 549 | 570 | 0.49 | 0.56 | 0.58 |
| proxy in hand | 32 | 32 | 32 | 0.03 | 0.03 | 0.03 |
| server socket | 156 | 457 | 639 | 0.16 | 0.47 | 0.65 |
| SO_SNDBUF | 368 | 632 | 640 | 0.38 | 0.65 | 0.65 |

Across those 116 frames a median 1.06 MB was still buffered: 549 KiB in the proxy's receive
queue, 32 KiB in its hand and 457 KiB in the server socket, which never held more than its
`SO_SNDBUF`. On a real link the buffered amount is the server's send buffer plus whatever the path
and the client hold, so the threshold will differ, but the mechanism is the same.

A separate probe on the same 1e7 `1600x1200 mean` frame (4.8 MB) arms a
`doc.add_next_tick_callback()` once the lock is held and records how long it waits. It runs
for both `background` settings:

| background | link | lock interval per frame (ms) | concurrent callback wait per frame (ms) | SO_SNDBUF KiB |
|---|---|---|---|---:|
| True | localhost | 2.9, 2.9, 2.8, 3.0, 3.4 | 2.3, 2.9, 2.2, 2.3, 2.9 | 4096 |
| True | 100 Mbit | 309.7, 305.8, 302.0, 305.2, 303.8 | 309.7, 305.5, 302.0, 304.8, 303.5 | 640 |
| True | 20 Mbit | 1462.2, 1462.9, 1411.1, 1419.9, 1515.7 | 1462.4, 1462.3, 1411.0, 1419.8, 1515.4 | 640 |
| False | localhost | 26.5, 25.2, 29.5, 24.3, 27.6 | 25.5, 24.3, 28.6, 23.3, 26.7 | 4096 |
| False | 100 Mbit | 315.2, 337.2, 313.0, 321.4, 329.0 | 314.4, 336.7, 312.1, 320.4, 328.0 | 640 |
| False | 20 Mbit | 1443.6, 1559.4, 1510.8, 1515.2, 1495.9 | 1442.8, 1558.6, 1509.9, 1514.2, 1495.4 | 624 |

A callback that arrives during the send waits for the whole interval: up to 310 ms at
100 Mbit/s and 1,516 ms at 20 Mbit/s with `background=True`. On localhost `background=True`
cuts the hold from about 26 ms (aggregate + encode + send) to about 3 ms. On the slow links
both settings are dominated by the write.

### GIL

A thread sleeping 0.5 ms in a loop records how late each wake is, over 40 consecutive
localhost frames. A wake counts for a phase when its late interval (scheduled wake to actual
wake) overlaps that phase on any frame, so a stall that starts in a send and ends after it
still counts for the send. This is scheduler jitter, a proxy for how long other Python threads
could not run, not a direct GIL hold time.

Send window median 3.09 ms (max 4.303 ms).

| phase | samples | median (ms) | p95 (ms) | max (ms) |
|---|---:|---:|---:|---:|
| idle | 7919 | 0.256 | 0.268 | 2.028 |
| `svc.aggregate` + `svc.encode` | 1222 | 0.258 | 0.356 | 1.653 |
| Bokeh property set + serialise + WebSocket write | 154 | 0.272 | 0.641 | 1.611 |

`datashader_rs` releases the GIL during `aggregate` and `encode`, and their jitter matches
idle. During sends the median is within 0.02 ms of idle, but p95 is 0.64 ms against 0.27 ms
and the maximum is 1.6 ms (idle 2.0 ms): a send holds the GIL in short stretches, consistent
with the three payload copies below (`with_id`'s two and Tornado's framing), not for the
duration of the write, which awaits I/O.

### Memory held by `Bytes` values

The post-frame snapshots count every DSAG `bytes` object that has not been freed, before and
after a forced `gc.collect()`, across all sessions (one active, the others recently closed
benchmark pages):

| after frames | sessions | before GC | before GC KiB | after GC | after GC KiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 11 | 32,744 | 10 | 27,972 |
| 5 | 10 | 14 | 46,417 | 10 | 27,858 |
| 10 | 10 | 15 | 50,911 | 10 | 27,777 |

After a collection each session holds exactly one DSAG buffer, its current
`aggregate_response`; the 9 idle sessions were waiting out Bokeh's 15 s
`unused_session_lifetime_milliseconds`, and BokehJS likewise keeps the last `ArrayBuffer` on
the model in the browser. Before a collection there are more: the active session's earlier
frames are still allocated.

To see where those come from, the benchmark scans the active session's DSAG objects at five
points of three consecutive sends (after a `gc.collect()` before the first), naming their roles
(`encoded`, `result`, `property`, `data` passed to Tornado's `_write_frame`) and what refers
to them:

A gc scan at each point; other sessions' current responses are left out.

| frame | point | this frame: roles + referrers | earlier frames: roles + referrers | all / payload |
|---:|---|---|---|---:|
| 1 | `after_encode` | 1: encoded | 1: property + dict | 1.99 |
| 1 | `send_answer_entry` | 1: result + closure of `DatashaderRenderer._next_answer.work.<lambda>` | 1: property + dict | 1.99 |
| 1 | `after_property_set` | 2: result + closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 1: closure of `PropertyCallbackManager.trigger.invoke` | 2.99 |
| 1 | `write_frame_entry` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; data + property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + coroutine + dict | 1: closure of `PropertyCallbackManager.trigger.invoke` | 2.99 |
| 1 | `write_complete` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 1: closure of `PropertyCallbackManager.trigger.invoke` | 2.99 |
| 2 | `after_encode` | 1: encoded | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + dict | 3.02 |
| 2 | `send_answer_entry` | 1: result + closure of `DatashaderRenderer._next_answer.work.<lambda>` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + dict | 3.02 |
| 2 | `after_property_set` | 2: result + closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke` | 4.02 |
| 2 | `write_frame_entry` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; data + property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + coroutine + dict | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke` | 4.02 |
| 2 | `write_complete` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke` | 4.02 |
| 3 | `after_encode` | 1: encoded | 3: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + dict; closure of `DatashaderRenderer._next_answer.work.<lambda>` | 4.01 |
| 3 | `send_answer_entry` | 1: result + closure of `DatashaderRenderer._next_answer.work.<lambda>` | 3: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + dict; closure of `DatashaderRenderer._next_answer.work.<lambda>` | 4.01 |
| 3 | `after_property_set` | 2: result + closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 3: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke`; closure of `DatashaderRenderer._next_answer.work.<lambda>` | 5.01 |
| 3 | `write_frame_entry` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; data + property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + coroutine + dict | 3: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke`; closure of `DatashaderRenderer._next_answer.work.<lambda>` | 5.01 |
| 3 | `write_complete` | 2: closure of `DatashaderRenderer._next_answer.work.<lambda>`; property + Buffer + ModelChangedEvent + closure of `PropertyCallbackManager.trigger.invoke` + dict | 3: closure of `DatashaderRenderer._next_answer.work.<lambda>`; closure of `PropertyCallbackManager.trigger.invoke`; closure of `DatashaderRenderer._next_answer.work.<lambda>` | 5.01 |

- The encoded result stays referenced by the closure of the `lambda` that `_next_answer`'s
  `work()` schedules with `add_next_tick_callback`.
- `_send_answer` passes it through `wire.with_id()`, which copies it into a `bytearray` and
  back to `bytes`. That second object becomes the property; Bokeh's `Buffer` sends that same
  object, and `PropertyCallbackManager.trigger`'s `invoke` closure refers to it too.
- After the send both closures are only reachable from reference cycles, so the previous
  frame's result and property stay allocated until the cyclic collector runs. In the trace,
  up to three copies from earlier frames were still allocated after the property swap.

New allocations from the property set to write completion, measured with `tracemalloc` on
three more frames without the scans:

| frame | DSAG bytes | peak KiB | peak / payload | left at write completion / payload |
|---:|---:|---:|---:|---:|
| 1 | 4,790,508 | 9,365 | 2.00 | 1.00 |
| 2 | 4,783,145 | 9,351 | 2.00 | 1.00 |
| 3 | 4,793,992 | 9,373 | 2.00 | 1.00 |

The peak is two payloads (the `bytearray` and the property copy in `with_id`, or the property
and Tornado's framed copy from `frame += data` during the write), on top of the encoded result
already held. So a send of a 4.8 MB frame briefly needs about three payloads for the current
frame plus whatever earlier copies the collector hasn't reached.

## 5. Paint scheduling

To check what the first paint hop costs, the benchmark runs a second Bokeh pass on localhost
with `on_response()` patched in the page: the `request_paint()` it makes right after a new
aggregate is swapped in is suppressed, and `ds_render()` starts as soon as the decode
returns. `ds_render()`'s own `request_paint()` (`datashader_renderer.ts:1919`) is kept, so the
frame still goes through one throttled repaint. Same page, same views, medians of 8 frames:

| points | frame | reduction | rAF1 | rAF2 | total | direct rAF1 | direct rAF2 | direct total | saved |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 5.8 | 28.1 | 49.5 | 0.0 | 3.0 | 15.4 | 34.1 |
| 1e6 | 800x600 | mean | 11.3 | 28.6 | 64.2 | 0.1 | 10.8 | 34.1 | 30.1 |
| 1e6 | 800x600 | count_cat | 9.8 | 25.9 | 67.0 | 0.0 | 4.3 | 50.0 | 17.0 |
| 1e6 | 800x600 | color_sum | 10.9 | 27.0 | 67.1 | 0.0 | 6.0 | 33.6 | 33.4 |
| 1e6 | 1600x1200 | count | 8.3 | 21.4 | 58.4 | 0.0 | 7.0 | 33.0 | 25.4 |
| 1e6 | 1600x1200 | mean | 2.4 | 25.4 | 67.0 | 0.0 | 10.2 | 50.1 | 16.9 |
| 1e6 | 1600x1200 | count_cat | 8.1 | 16.9 | 82.2 | 0.0 | 8.0 | 64.3 | 17.9 |
| 1e6 | 1600x1200 | color_sum | 16.0 | 15.6 | 97.2 | 0.0 | 8.7 | 66.6 | 30.7 |
| 1e7 | 800x600 | count | 4.5 | 17.6 | 41.5 | 0.0 | 2.1 | 18.4 | 23.1 |
| 1e7 | 800x600 | mean | 3.2 | 25.9 | 62.5 | 0.0 | 4.4 | 33.4 | 29.1 |
| 1e7 | 800x600 | count_cat | 6.0 | 26.6 | 75.2 | 0.1 | 10.3 | 50.5 | 24.7 |
| 1e7 | 800x600 | color_sum | 14.8 | 27.2 | 83.5 | 0.0 | 9.3 | 50.1 | 33.3 |
| 1e7 | 1600x1200 | count | 9.8 | 6.2 | 66.9 | 0.1 | 5.7 | 48.8 | 18.2 |
| 1e7 | 1600x1200 | mean | 1.7 | 25.2 | 83.8 | 0.1 | 7.5 | 66.8 | 17.0 |
| 1e7 | 1600x1200 | count_cat | 14.0 | 4.5 | 107.8 | 0.1 | 2.4 | 83.6 | 24.2 |
| 1e7 | 1600x1200 | color_sum | 10.2 | 17.7 | 148.2 | 0.0 | 7.6 | 124.3 | 23.9 |

Removing rAF1 saved 17 to 34 ms per frame (median 24 ms). The saving is more than rAF1
itself because the shade then starts outside the throttle window rAF1 had opened, so rAF2
shrinks too (`direct rAF2` 2.1 to 10.8 ms, against 4.5 to 28.6 ms). How much it saves depends
on how much of the throttle window the baseline frame happened to wait out; the 1600x1200
`mean` frames, whose baseline rAF1 was already under 3 ms, saved the least (17 ms).

## Recommendation

**Keep the Bokeh WebSocket path as the transport for server frames.** Its overhead over HTTP
is about 1 ms on localhost and shows no consistent sign against HTTP on 100 and 20 Mbit/s
links (-16.9 to +3.2 ms), the wire
format is already binary with 229 bytes of framing, and an HTTP channel would add auth,
session routing and deployment work for no speed gain.

In order of payoff:

1. **Start shading from `on_response()`.** Calling `ds_render()` once the decode finishes,
   instead of `request_paint()`, saved 17 to 34 ms per localhost frame (section 5).
   This is a renderer-only change.
2. **Send fewer bytes on slow links.** At 20 Mbit/s moving the DSAG bytes is up to 95% of
   a frame. The levers are `server_pixel_ratio` while moving, pyramid previews for wide
   views and a denser wire codec (see
   [`aggregate-wire-benchmarks.md`](aggregate-wire-benchmarks.md)).
3. **Drop the avoidable server copies.** `with_id()` could return the encoded bytes as they
   are when the id at offset 24 already matches (as it does for `svc.encode` output), and
   `_next_answer` could drop its reference to the result once it is sent, so the previous
   frame's copies are freed by reference counting instead of waiting for the cyclic
   collector. Both are local changes; I haven't made them here.
4. **Decide whether the document lock on slow links matters.** Frames above about 1 MB
   block every other callback on the session for (payload - 1.06 MB) / rate, 1.5 s for a
   4.8 MB frame at 20 Mbit/s. Options:
   - Keep frames under the buffered threshold on slow links (item 2), which removes the stall
     without touching Bokeh.
   - Change Bokeh to release `_lock` after `_serialize_patches` and before
     `send_message`. `WSHandler.write_lock` (`bokeh/server/views/ws.py:90`) already serialises
     whole messages per connection, so wire order would survive. But Bokeh holds the lock on
     purpose: "Finish response generation and writes before releasing the document lock, even
     if the callback was cancelled". With the lock released, a later callback could change the
     document and send its patch before an earlier, cancelled send has finished, and patches
     for one document could interleave differently across connections. That is an upstream
     design change, not a local fix.
   - An opt-in HTTP frame endpoint avoids the lock entirely and also brings `AbortController`
     cancellation and caching, at the costs listed in section 3. Worth it only if slow-link
     interactivity with other callbacks becomes a requirement.
