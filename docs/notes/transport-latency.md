# Server-frame transport latency (datashader-bokeh)

Measurements of where time goes when `DatashaderRenderer` draws a server frame over Bokeh's
WebSocket property sync (`aggregate_request` / `aggregate_response`), compared against a
plain HTTP `fetch()` endpoint on the same Tornado server.

Script: [`benchmarks/bokeh/bench_transport.py`](../../benchmarks/bokeh/bench_transport.py).
Raw results: [`docs/notes/data/transport_latency_results.json`](data/transport_latency_results.json).

## Summary

- **Bokeh's `Bytes` sync is binary, not base64, and cheap on localhost.** `PATCH-DOC` sends
  `aggregate_response` as one raw binary WebSocket frame (`opcode=2`) plus 4 small JSON text
  frames. Total wire overhead is **229 bytes** per frame (0.004% to 0.084% for 271 KB to
  5.3 MB DSAG v1 payloads). On localhost, Bokeh's entire server+client transport overhead adds
  **0.9 to 4.4 ms** over a plain Tornado HTTP `POST` + `fetch()` (serialization itself is
  **0.07 to 0.2 ms**).
- **On localhost, browser paint scheduling costs far more than Bokeh transport.**
  `DatashaderRendererView` pays two `PlotView.throttled_paint` (16.7 ms throttle + rAF) waits
  per frame: once between decode finishing in `on_response()` and `ds_render()` starting
  (`rAF1`: 3 to 16 ms), and again between `ds_render()` finishing shading and `_paint()`
  blitting (`rAF2`: 12 to 29 ms, while `ctx.drawImage` takes 0.1 ms). Together those two hops
  add **25 to 43 ms** on every frame, on top of the fixed **50 ms** `REQUEST_DEBOUNCE_MS`.
- **On 100 Mbit/s and 20 Mbit/s links, DSAG payload size dominates.** A 4.6 MB `1600x1200`
  `mean` frame takes **1,904 ms** over HTTP at 20 Mbit/s (physical wire floor: 1,898 ms);
  a 5.3 MB `color_sum` frame takes **2,162 ms**. Neither WebSocket nor HTTP can beat
  `payload_bytes * 8 / bandwidth`.
- **The one real server-side Bokeh cost is `ServerSession._lock` held across WebSocket writes.**
  Even with `background=True`, Bokeh 3.10 keeps the document lock held across
  `await connection.send_message(message)` (`bokeh/server/session.py`). Once a payload exceeds
  the OS TCP send buffer on a slow link, Tornado's `stream.write` backpressure freezes the
  session lock: for a 4.6 MB `1600x1200 mean` frame, the lock stayed held (blocking concurrent
  callbacks such as hover or widget updates) for **3.0 ms** on localhost, **278.7 ms** at
  100 Mbit/s, and **502.6 ms** median (**1,182.6 ms** max) at 20 Mbit/s.
- **GIL holding is not a bottleneck, and `Bytes` memory does not leak per frame**, though each
  active session retains its last `aggregate_response` buffer until replaced or expired (15 s
  unused-session lifetime), and Tornado's `WebSocketProtocol13._write_frame` copies the buffer
  once (`frame += data`), giving a ~2x to 3x transient peak during sends.
- **Recommendation:** keep the Bokeh WebSocket path for now. Do not add a second HTTP channel
  just for transport speed. Instead, fix the two `request_paint()` hops in
  `DatashaderRendererView` (20 to 35 ms win on every localhost frame), shrink slow-link
  payloads (zstd codec, `server_pixel_ratio`, pyramid previews), and revisit an HTTP endpoint
  (or upstream Bokeh lock release before `send_message`) only if WAN document-lock blocking or
  tile caching becomes a priority.

## Method

### Setup

- **Machine:** Apple Silicon (`arm64`, macOS 26.4), 18 CPU cores, 48 GB RAM.
- **Browser:** Headless Chromium via Playwright with `GPU_ARGS` (`--enable-unsafe-webgpu
  --use-angle=metal --enable-features=Vulkan`); WebGPU adapter `apple metal-3` (hardware GPU,
  all server frames shaded on WebGPU).
- **Stack:** Bokeh 3.10.2, Tornado 6.6.2, `datashader-rs` (release build, rayon CPU backend),
  `datashader-bokeh` unmodified.
- **Dataset:** Synthetic census-like Gaussian mixture of 600 clusters plus 10% uniform
  background, 5 categories (`White`, `Black`, `Asian`, `Hispanic`, `Other`) and a float32
  value column `v`, at `1e6` and `1e7` points. `AggregationService` is configured with
  `origin=data_origin(x, y)` (matching production hybrid apps, which uses float32 offsets and
  `value_dtype="float32"`).
- **Frames and reductions:** `800x600` and `1600x1200` device pixels (`dpr=1`,
  `max_server_pixels=None`, `max_server_bytes=None` so requests are never downscaled),
  reductions `count`, `mean`, `count_cat` (`server_color_sum_categories=None`), and
  `color_sum` (`server_color_sum_categories=1`, forcing 4-plane colour sums on 5 categories).
- **Repeats:** 1 warmup frame plus 5 measured views per configuration along deterministic
  near-full-extent pan/zoom offsets. Tables report medians.
- **Process isolation:** The Bokeh server runs in its own Python subprocess (`--serve`) so its
  event loop, GIL, and memory are isolated from the Playwright driver.

### Clock alignment and stage decomposition

Browser stages use `performance.mark()` / `performance.now()` (injected on the renderer view
without changing production code); server stages use `time.perf_counter() * 1000`. Before
enabling network throttling on each page, the browser runs 20 sequential unthrottled
`GET /bench/clock` requests and applies Cristian's algorithm, taking the sample with minimum
RTT:

```
offset_ms = server_perf_ms - (t_req_start + t_req_end) / 2
t_browser = t_server - offset_ms
```

Across all 48 configurations, the median minimum localhost RTT was **0.50 ms** (clock
alignment uncertainty <= 0.25 ms), and a 10-ping check after each run showed max absolute
clock drift of **0.34 ms**.

Every Bokeh frame decomposes additively from `t_req_set` (right after the 50 ms
`REQUEST_DEBOUNCE_MS` when `model.aggregate_request` is assigned) to `t_painted` (right after
`ctx.drawImage(r.bitmap, ...)` finishes in `_paint`):

1. `req->srv`: `t_ws_patch_in - t_req_set` (client WS send to server `ServerSession._handle_patch`)
2. `disp`: `t_agg_start - t_ws_patch_in` (applying the patch and waking the 1-thread pool)
3. `agg`: `svc.aggregate(req)` (Rust rayon)
4. `enc`: `svc.encode(grid, req)` (DSAG v1 shuffle + deflate level 1)
5. `bk prep`: `t_ws_send_start - t_enc_end` (`add_next_tick_callback` + acquiring
   `ServerSession._lock` + `self.aggregate_response = buf` + `_serialize_patches`)
6. `net+rx`: `t_resp_arrived - t_ws_send_start` (Tornado WebSocket write + network receive +
   BokehJS `PATCH-DOC` decode/property update)
7. `decode`: `aggregateFromWire(buf, {worker: true, colors})` (Web Worker inflate + unshuffle)
8. `rAF1`: `t_shade_start - t_decoded` (`on_response` calling `request_paint()` until
   `ds_render()` begins)
9. `shade`: `frame_on_gpu` upload (0.5 to 1.5 ms) + WebGPU `shadeToCanvas` + `createImageBitmap`
10. `rAF2`: `t_paint_enter - t_shaded` (`ds_render` calling `request_paint()` until `_paint()`
    is invoked by `PlotView.throttled_paint`)
11. `blit`: `ctx.drawImage(r.bitmap, ...)` inside `_paint()`

The renderer's built-in `transfer.ms` (request set to response arrived) matches the sum of
stages 1 through 6 to within 1 ms (for example, `1e7 1600x1200 mean` localhost: `transfer.ms`
= 32.9 ms vs stages 1..6 sum = 32.5 ms).

### Network throttling and CDP WebSocket caveats

Slower links are simulated with Chromium DevTools Protocol `Network.emulateNetworkConditions`
(`downloadThroughput = uploadThroughput = mbits * 1e6 / 8`, `latency = 0`). Two CDP details
were checked experimentally before interpreting the throttled runs:

1. **Observer effect:** `Network.enable` was left **off** during latency runs because
   DevTools base64-encodes binary WebSocket frames for `Network.webSocketFrameReceived`,
   adding 1 to 10 ms per frame. WebSocket frame capture runs in a separate pass (`inspect_wire`).
2. **CDP WebSocket throttler asymmetry:** Chromium's `Network.emulateNetworkConditions`
   enforces `latency` per HTTP request but not per message on an already-open WebSocket (so
   running with `latency=0` keeps HTTP and WebSocket comparable; on a real WAN link both an
   open WebSocket and a keep-alive HTTP connection pay 1 RTT per frame). Furthermore, a
   control test sending a 4,633 KB payload over a **raw Tornado WebSocket (no Bokeh)** under
   CDP throttling gave:

| link | theoretical wire floor | plain HTTP `fetch()` | raw Tornado WebSocket (no Bokeh) | Bokeh WebSocket |
|---|---:|---:|---:|---:|
| localhost | 0.0 ms | 6.7 ms | 7.2 ms | 9.8 ms |
| 100 Mbit/s | 379.5 ms | 386.3 ms | 526.5 ms | 519.2 ms |
| 20 Mbit/s | 1,897.7 ms | 1,904.7 ms | 2,255.1 ms | 2,204.3 ms |

   Raw WebSocket shows the exact same 16% to 39% slowdown under CDP throughput shaping as
   Bokeh WebSocket, and small frames after Bokeh's 50 ms debounce occasionally benefit from
   CDP's idle token-bucket burst. Therefore, the **localhost** `Bokeh tx` vs `HTTP tx` delta
   measures Bokeh's true protocol cost; the throttled numbers show how total frame latency
   behaves when bandwidth dominates.

## 1. Per-frame stage breakdown

All times are medians in milliseconds (post-debounce; add 50 to 65 ms for `REQUEST_DEBOUNCE_MS`
and initial `throttled_paint` trigger).

### 1e6 points

| frame | reduction | link | dsag KB | req->srv | disp | agg | enc | bk prep | net+rx | decode | rAF1 | shade | rAF2 | blit | total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 800x600 | count | localhost | 158 | 0.5 | 0.3 | 1.4 | 3.0 | 0.8 | 1.0 | 2.7 | 5.0 | 4.6 | 28.4 | 0.1 | 48.7 |
| 800x600 | count | 100 Mbit | 158 | 1.1 | 0.6 | 2.4 | 3.3 | 1.6 | 20.6 | 3.9 | 5.9 | 6.0 | 26.8 | 0.1 | 68.4 |
| 800x600 | count | 20 Mbit | 158 | 1.2 | 0.5 | 1.6 | 3.4 | 1.2 | 94.8 | 3.1 | 10.3 | 6.8 | 24.5 | 0.1 | 148.7 |
| 800x600 | mean | localhost | 881 | 0.4 | 0.2 | 2.4 | 9.1 | 0.8 | 2.0 | 5.5 | 13.2 | 5.6 | 27.7 | 0.0 | 67.0 |
| 800x600 | mean | 100 Mbit | 881 | 0.7 | 0.3 | 2.8 | 8.9 | 0.9 | 89.7 | 5.6 | 12.5 | 5.4 | 27.4 | 0.0 | 147.8 |
| 800x600 | mean | 20 Mbit | 881 | 0.8 | 0.3 | 2.7 | 9.1 | 0.8 | 369.4 | 5.6 | 10.4 | 4.3 | 27.9 | 0.1 | 432.0 |
| 800x600 | count_cat | localhost | 411 | 0.5 | 0.3 | 3.0 | 3.3 | 0.7 | 1.1 | 8.5 | 15.0 | 6.5 | 21.8 | 0.0 | 65.9 |
| 800x600 | count_cat | 100 Mbit | 411 | 1.3 | 0.4 | 3.8 | 4.8 | 1.1 | 44.4 | 8.8 | 4.3 | 6.6 | 26.8 | 0.2 | 117.3 |
| 800x600 | count_cat | 20 Mbit | 411 | 1.3 | 0.4 | 4.2 | 6.3 | 1.3 | 139.9 | 8.7 | 10.7 | 6.8 | 26.5 | 0.1 | 200.5 |
| 800x600 | color_sum | localhost | 939 | 1.1 | 0.6 | 7.4 | 23.0 | 1.5 | 4.0 | 11.4 | 8.6 | 7.6 | 13.1 | 0.1 | 84.4 |
| 800x600 | color_sum | 100 Mbit | 939 | 2.5 | 0.7 | 7.6 | 9.2 | 2.6 | 100.9 | 11.7 | 9.7 | 6.0 | 27.4 | 0.1 | 178.9 |
| 800x600 | color_sum | 20 Mbit | 939 | 1.9 | 0.6 | 7.6 | 13.7 | 3.2 | 403.2 | 16.3 | 7.4 | 7.7 | 25.1 | 0.1 | 501.3 |
| 1600x1200 | count | localhost | 366 | 0.7 | 0.3 | 3.0 | 6.5 | 1.1 | 1.4 | 9.0 | 9.8 | 9.6 | 21.9 | 0.1 | 67.1 |
| 1600x1200 | count | 100 Mbit | 366 | 0.8 | 0.5 | 3.3 | 9.4 | 1.7 | 42.7 | 9.0 | 4.4 | 9.8 | 23.6 | 0.1 | 108.2 |
| 1600x1200 | count | 20 Mbit | 366 | 1.5 | 0.5 | 3.8 | 8.4 | 2.6 | 119.5 | 10.1 | 8.7 | 13.4 | 18.9 | 0.1 | 200.4 |
| 1600x1200 | mean | localhost | 1897 | 1.3 | 0.7 | 11.3 | 21.6 | 3.5 | 5.2 | 18.0 | 12.6 | 8.6 | 11.8 | 0.0 | 87.0 |
| 1600x1200 | mean | 100 Mbit | 1897 | 0.9 | 0.5 | 10.4 | 12.5 | 1.9 | 211.7 | 16.4 | 13.5 | 9.8 | 20.3 | 0.0 | 300.4 |
| 1600x1200 | mean | 20 Mbit | 1897 | 1.2 | 0.5 | 8.9 | 8.1 | 1.9 | 916.1 | 16.8 | 10.4 | 8.2 | 21.0 | 0.1 | 996.2 |
| 1600x1200 | count_cat | localhost | 839 | 0.7 | 0.4 | 5.6 | 8.8 | 1.4 | 2.1 | 30.3 | 3.4 | 18.7 | 14.5 | 0.0 | 84.1 |
| 1600x1200 | count_cat | 100 Mbit | 839 | 0.8 | 0.4 | 6.2 | 8.7 | 1.6 | 94.2 | 28.7 | 7.5 | 20.0 | 11.4 | 0.1 | 183.6 |
| 1600x1200 | count_cat | 20 Mbit | 839 | 0.6 | 0.3 | 5.4 | 8.2 | 1.3 | 352.6 | 28.6 | 4.3 | 17.9 | 15.9 | 0.1 | 435.1 |
| 1600x1200 | color_sum | localhost | 1934 | 0.6 | 0.6 | 10.9 | 37.1 | 2.4 | 3.9 | 34.3 | 7.3 | 23.3 | 11.6 | 0.1 | 133.8 |
| 1600x1200 | color_sum | 100 Mbit | 1934 | 0.8 | 0.4 | 8.3 | 6.6 | 1.7 | 219.5 | 27.2 | 2.6 | 14.6 | 2.1 | 0.1 | 287.7 |
| 1600x1200 | color_sum | 20 Mbit | 1934 | 0.6 | 0.4 | 7.5 | 6.9 | 1.7 | 880.2 | 28.4 | 4.4 | 14.9 | 9.3 | 0.1 | 950.4 |

### 1e7 points

| frame | reduction | link | dsag KB | req->srv | disp | agg | enc | bk prep | net+rx | decode | rAF1 | shade | rAF2 | blit | total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 800x600 | count | localhost | 267 | 0.6 | 0.3 | 2.8 | 3.6 | 0.7 | 1.0 | 3.1 | 3.4 | 6.2 | 26.8 | 0.1 | 49.0 |
| 800x600 | count | 100 Mbit | 267 | 0.7 | 0.3 | 2.5 | 3.2 | 0.7 | 16.4 | 3.1 | 3.5 | 5.4 | 27.1 | 0.1 | 67.1 |
| 800x600 | count | 20 Mbit | 267 | 0.7 | 0.3 | 2.4 | 3.1 | 0.8 | 66.5 | 3.2 | 4.9 | 6.6 | 26.5 | 0.0 | 115.7 |
| 800x600 | mean | localhost | 1474 | 0.6 | 0.3 | 7.7 | 6.7 | 0.9 | 3.0 | 6.1 | 8.1 | 4.4 | 28.9 | 0.1 | 66.0 |
| 800x600 | mean | 100 Mbit | 1474 | 0.8 | 0.3 | 8.5 | 6.6 | 1.4 | 170.1 | 6.1 | 8.5 | 5.6 | 27.6 | 0.1 | 236.0 |
| 800x600 | mean | 20 Mbit | 1474 | 0.7 | 0.3 | 7.7 | 6.2 | 1.1 | 660.9 | 6.2 | 9.6 | 4.0 | 29.2 | 0.0 | 718.7 |
| 800x600 | count_cat | localhost | 907 | 0.4 | 0.2 | 8.4 | 7.0 | 0.9 | 1.8 | 12.3 | 16.3 | 5.9 | 27.3 | 0.1 | 83.7 |
| 800x600 | count_cat | 100 Mbit | 907 | 0.7 | 0.3 | 9.6 | 6.6 | 0.7 | 91.4 | 12.4 | 12.1 | 6.5 | 26.7 | 0.1 | 165.8 |
| 800x600 | count_cat | 20 Mbit | 907 | 1.1 | 0.3 | 9.8 | 6.7 | 0.8 | 379.2 | 12.3 | 4.8 | 6.3 | 26.9 | 0.0 | 450.4 |
| 800x600 | color_sum | localhost | 2038 | 0.5 | 0.3 | 12.4 | 6.5 | 1.0 | 3.5 | 14.0 | 7.3 | 6.9 | 25.8 | 0.1 | 82.0 |
| 800x600 | color_sum | 100 Mbit | 2038 | 0.5 | 0.3 | 11.6 | 6.2 | 1.0 | 224.1 | 14.4 | 6.0 | 5.9 | 24.4 | 0.1 | 298.4 |
| 800x600 | color_sum | 20 Mbit | 2038 | 1.0 | 0.3 | 13.0 | 6.5 | 1.0 | 928.5 | 14.4 | 13.9 | 6.1 | 27.2 | 0.1 | 1015.8 |
| 1600x1200 | count | localhost | 780 | 0.8 | 0.2 | 5.1 | 6.5 | 1.1 | 1.6 | 9.9 | 7.2 | 9.3 | 24.8 | 0.1 | 67.1 |
| 1600x1200 | count | 100 Mbit | 780 | 0.5 | 0.3 | 4.8 | 6.7 | 0.9 | 87.6 | 10.0 | 5.0 | 13.3 | 18.6 | 0.0 | 142.9 |
| 1600x1200 | count | 20 Mbit | 780 | 0.9 | 0.3 | 5.0 | 6.8 | 0.9 | 317.4 | 10.2 | 4.1 | 12.2 | 8.1 | 0.1 | 367.7 |
| 1600x1200 | mean | localhost | 4633 | 0.7 | 0.3 | 14.1 | 8.7 | 1.2 | 7.5 | 25.3 | 9.7 | 12.0 | 19.1 | 0.1 | 100.3 |
| 1600x1200 | mean | 100 Mbit | 4633 | 0.5 | 0.3 | 14.8 | 8.6 | 1.3 | 517.0 | 25.7 | 10.3 | 10.0 | 22.9 | 0.1 | 615.9 |
| 1600x1200 | mean | 20 Mbit | 4633 | 0.9 | 0.5 | 19.6 | 11.5 | 2.0 | 2202.1 | 24.9 | 3.2 | 10.9 | 20.0 | 0.1 | 2302.0 |
| 1600x1200 | count_cat | localhost | 2363 | 0.8 | 0.3 | 26.9 | 10.8 | 1.7 | 4.4 | 36.8 | 10.9 | 16.4 | 15.1 | 0.0 | 130.3 |
| 1600x1200 | count_cat | 100 Mbit | 2363 | 0.5 | 0.3 | 23.4 | 9.6 | 1.2 | 262.7 | 36.9 | 4.5 | 17.7 | 13.2 | 0.1 | 379.5 |
| 1600x1200 | count_cat | 20 Mbit | 2363 | 1.6 | 0.4 | 27.7 | 12.7 | 1.5 | 1093.4 | 37.4 | 10.4 | 21.7 | 11.7 | 0.1 | 1215.7 |
| 1600x1200 | color_sum | localhost | 5263 | 0.7 | 0.4 | 60.6 | 12.7 | 2.5 | 9.3 | 49.9 | 13.3 | 17.3 | 15.9 | 0.1 | 185.2 |
| 1600x1200 | color_sum | 100 Mbit | 5263 | 0.7 | 0.4 | 49.1 | 11.2 | 2.2 | 596.8 | 47.3 | 5.6 | 15.6 | 2.6 | 0.1 | 733.8 |
| 1600x1200 | color_sum | 20 Mbit | 5263 | 0.8 | 0.3 | 47.5 | 10.8 | 1.8 | 2500.0 | 47.5 | 11.1 | 18.3 | 15.2 | 0.1 | 2665.7 |

### Observations from the breakdown

- **Bokeh server prep (`bk prep`) is tiny:** 0.7 to 2.5 ms across every size and reduction.
  Inside `bk prep`, `_serialize_patches` takes **0.07 to 0.2 ms** of CPU; the rest is thread
  hops (`add_next_tick_callback` -> `asyncio.to_thread` -> `_ServerExecutor`, ~0.4 ms) and
  `self.aggregate_response = buf` (~0.6 to 1.0 ms).
- **Two `PlotView.throttled_paint` hops cost 25 to 43 ms on every frame:** BokehJS wraps
  `PlotView.repaint()` in `throttle(..., 1000 / 60)` (~16.7 ms). `on_response()` finishes
  decoding and calls `request_paint()` (`rAF1`: 3 to 16 ms); `_paint()` starts `ds_render()`,
  which shades in 4 to 17 ms and calls `request_paint()` again. Because `ds_render()` finishes
  inside the 16.7 ms throttle window opened by `rAF1`, `rAF2` waits for the remainder of the
  throttle plus the next frame (15 to 29 ms on 800x600), while the actual `ctx.drawImage`
  (`blit`) takes **0.1 ms**.
- **At 5 categories, `color_sum` is 2.2x larger than `count_cat` on the wire:** 5.26 MB vs
  2.36 MB at `1e7` `1600x1200` (and 2.04 MB vs 0.91 MB at `800x600`). The 4 uint32 colour-sum
  planes have high entropy across all 32 bits, whereas 5 sparse count planes compress tightly.
  This confirms why `DatashaderRenderer.server_color_sum_categories` defaults to 8 (only
  switching to `color_sum` for high-category datasets such as the 77-category fetal atlas).

## 2. How Bokeh ships `Bytes` on the wire

Confirmed from Bokeh 3.10.2's source:

1. `DatashaderRenderer.aggregate_response` is `Nullable(Bytes)` (`bokeh/core/property/primitive.py`).
2. `patch_doc.create()` (`bokeh/protocol/messages/patch_doc.py`) instantiates
   `Serializer(references=...)` with `deferred=True` (the default).
3. `Serializer._encode_bytes()` (`bokeh/core/serialization.py`) wraps the `bytes` object in a
   `Buffer(make_id(), obj)` and appends it to `self._buffers`; `PayloadEncoder`
   (`bokeh/core/json_encoder.py`) serializes the `Buffer` inside the JSON content as a small
   reference `{"id": "..."}`, **not** base64. (Base64 + gzip via `Buffer.to_base64()` is only
   used when `deferred=False`, i.e. standalone HTML exports.)
4. `Message.send()` and `Message.write_buffers()` (`bokeh/protocol/message.py`) write **5
   WebSocket frames** per `PATCH-DOC`:
   - Text frame 1 (`opcode=1`): header JSON, e.g. `{"msgid": "p1058", "msgtype": "PATCH-DOC", "num_buffers": 1}` (60 B)
   - Text frame 2 (`opcode=1`): metadata JSON `{}` (2 B)
   - Text frame 3 (`opcode=1`): content JSON with `{"type":"bytes","data":{"id":"p1059"}}` (132 B)
   - Text frame 4 (`opcode=1`): buffer header `{"id": "p1059"}` (15 B)
   - **Binary frame 5 (`opcode=2`)**: raw DSAG v1 bytes (`binary=True`).
5. By default `BokehTornado` sets `websocket_compression_level=None`, so Tornado's
   permessage-deflate is off and the binary frame is not re-compressed.

Verified empirically at `1e7` points from both CDP `Network.webSocketFrameReceived` and
Tornado's `WebSocketProtocol13._wire_bytes_out` (which includes RFC 6455 frame headers):

| frame | reduction | raw MB | DSAG bytes | binary frames | CDP binary bytes | WS wire bytes | overhead bytes | overhead % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 800x600 | count | 1.92 | 271,600 | 1 | 271,600 | 271,829 | 229 | 0.0843% |
| 800x600 | mean | 1.92 | 1,511,963 | 1 | 1,511,963 | 1,512,192 | 229 | 0.0151% |
| 800x600 | count_cat | 9.60 | 922,790 | 1 | 922,790 | 923,019 | 229 | 0.0248% |
| 800x600 | color_sum | 7.68 | 2,074,762 | 1 | 2,074,762 | 2,074,991 | 229 | 0.0110% |
| 1600x1200 | count | 7.68 | 792,282 | 1 | 792,282 | 792,511 | 229 | 0.0289% |
| 1600x1200 | mean | 7.68 | 4,723,487 | 1 | 4,723,487 | 4,723,716 | 229 | 0.0048% |
| 1600x1200 | count_cat | 38.40 | 2,384,495 | 1 | 2,384,495 | 2,384,724 | 229 | 0.0096% |
| 1600x1200 | color_sum | 30.72 | 5,311,887 | 1 | 5,311,887 | 5,312,116 | 229 | 0.0043% |

Every response has `CDP binary bytes == DSAG bytes` and exactly **229 bytes** of overhead
(209 B of JSON across the 4 text frames + 20 B of RFC 6455 frame headers; the separate `OK`
reply to the client's `aggregate_request` adds another 84 B of JSON).

## 3. Bokeh WebSocket vs plain HTTP `fetch()`

A benchmark-only Tornado handler (`POST /bench/aggregate`, mounted via Bokeh `extra_patterns`)
runs the exact same `svc.aggregate` + `svc.encode` on a 1-thread `ThreadPoolExecutor` and
streams the same DSAG v1 bytes with `Content-Type: application/octet-stream`. The browser
fetches it with `fetch()` -> `arrayBuffer()` and decodes/shades with the same `datashader-js`
functions (`aggregateFromWire`, `uploadAggregate`, `shadeToCanvas`).

`Bokeh tx` and `HTTP tx` below are pure transport time (`(t_buf_ready - t_req_start) -
(agg_ms + encode_ms)`). `HTTP total (imm)` blits immediately after shading without waiting for
Bokeh's two `throttled_paint` hops; `HTTP total (rAF)` includes one `requestAnimationFrame`.

### Localhost (unthrottled; true Bokeh protocol overhead)

| points | frame | reduction | dsag KB | Bokeh tx | HTTP tx | tx diff | Bokeh total | HTTP total (imm) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 158 | 2.7 | 1.7 | +1.0 | 48.7 | 13.2 |
| 1e6 | 800x600 | mean | 881 | 3.4 | 2.1 | +1.3 | 67.0 | 22.5 |
| 1e6 | 800x600 | count_cat | 411 | 2.7 | 1.5 | +1.2 | 65.9 | 21.9 |
| 1e6 | 800x600 | color_sum | 939 | 7.2 | 4.1 | +3.1 | 84.4 | 55.0 |
| 1e6 | 1600x1200 | count | 366 | 3.5 | 2.5 | +1.0 | 67.1 | 29.9 |
| 1e6 | 1600x1200 | mean | 1897 | 10.6 | 5.7 | +4.9 | 87.0 | 73.2 |
| 1e6 | 1600x1200 | count_cat | 839 | 4.7 | 2.7 | +2.0 | 84.1 | 64.9 |
| 1e6 | 1600x1200 | color_sum | 1934 | 8.1 | 5.5 | +2.6 | 133.8 | 132.7 |
| 1e7 | 800x600 | count | 267 | 2.5 | 1.6 | +0.9 | 49.0 | 16.3 |
| 1e7 | 800x600 | mean | 1474 | 5.0 | 3.0 | +2.0 | 66.0 | 27.6 |
| 1e7 | 800x600 | count_cat | 907 | 3.5 | 2.4 | +1.1 | 83.7 | 41.4 |
| 1e7 | 800x600 | color_sum | 2038 | 5.5 | 3.6 | +1.9 | 82.0 | 42.6 |
| 1e7 | 1600x1200 | count | 780 | 4.0 | 2.0 | +2.0 | 67.1 | 32.5 |
| 1e7 | 1600x1200 | mean | 4633 | 9.8 | 6.1 | +3.7 | 100.3 | 64.1 |
| 1e7 | 1600x1200 | count_cat | 2363 | 7.2 | 5.2 | +2.0 | 130.3 | 91.3 |
| 1e7 | 1600x1200 | color_sum | 5263 | 13.0 | 8.6 | +4.4 | 185.2 | 136.5 |

### Throttled links (1e7 points; see CDP WebSocket throttler note above)

| frame | reduction | link | dsag KB | wire floor | Bokeh tx | HTTP tx | Bokeh total | HTTP total (imm) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 800x600 | count | 100 Mbit | 267 | 21.9 | 17.9 | 24.1 | 67.1 | 39.2 |
| 800x600 | count | 20 Mbit | 267 | 109.4 | 68.4 | 111.5 | 115.7 | 124.9 |
| 800x600 | mean | 100 Mbit | 1474 | 120.8 | 172.0 | 124.0 | 236.0 | 147.1 |
| 800x600 | mean | 20 Mbit | 1474 | 603.8 | 663.2 | 607.2 | 718.7 | 631.4 |
| 800x600 | count_cat | 100 Mbit | 907 | 74.3 | 92.8 | 76.7 | 165.8 | 115.3 |
| 800x600 | count_cat | 20 Mbit | 907 | 371.5 | 381.0 | 374.4 | 450.4 | 409.4 |
| 800x600 | color_sum | 100 Mbit | 2038 | 167.0 | 226.1 | 171.1 | 298.4 | 214.2 |
| 800x600 | color_sum | 20 Mbit | 2038 | 834.8 | 930.8 | 838.1 | 1015.8 | 876.4 |
| 1600x1200 | count | 100 Mbit | 780 | 63.9 | 89.5 | 66.1 | 142.9 | 97.5 |
| 1600x1200 | count | 20 Mbit | 780 | 319.5 | 320.2 | 322.3 | 367.7 | 356.0 |
| 1600x1200 | mean | 100 Mbit | 4633 | 379.5 | 519.2 | 386.7 | 615.9 | 445.8 |
| 1600x1200 | mean | 20 Mbit | 4633 | 1897.7 | 2204.3 | 1904.1 | 2302.0 | 1959.5 |
| 1600x1200 | count_cat | 100 Mbit | 2363 | 193.6 | 266.1 | 198.5 | 379.5 | 287.7 |
| 1600x1200 | count_cat | 20 Mbit | 2363 | 967.9 | 1096.7 | 973.1 | 1215.7 | 1078.0 |
| 1600x1200 | color_sum | 100 Mbit | 5263 | 431.1 | 600.3 | 440.8 | 733.8 | 561.8 |
| 1600x1200 | color_sum | 20 Mbit | 5263 | 2155.7 | 2503.2 | 2162.2 | 2665.7 | 2287.4 |

### Trade-offs: what HTTP would add vs cost

**What HTTP would add:**
- **No Bokeh document lock while writing bytes:** Tornado flushes the HTTP response directly
  from the event loop without holding `ServerSession._lock`, so hover, selection, and widget
  callbacks stay responsive while a multi-megabyte frame drains on a slow link.
- **Parallel requests and in-flight cancellation:** `AbortController` can cancel an in-flight
  response body mid-transfer when the user pans again, and independent panels or preview +
  exact requests do not serialize behind a single WebSocket write lock.
- **Caching:** deterministic tile or pyramid-level GET URLs can use browser `Cache-Control`,
  ETags, or a reverse-proxy/CDN cache (less useful for arbitrary continuous pan/zoom ranges).
- **Zero idle session retention:** the server drops the `bytes` buffer as soon as Tornado
  flushes the HTTP response instead of holding it on `renderer.aggregate_response`.
- **`Content-Encoding` note:** HTTP `Content-Encoding: gzip` or `br` does **not** help DSAG v1
  payloads, because DSAG v1 already compresses its shuffled payload with deflate. A better
  wire codec (zstd) works identically over Bokeh's binary WebSocket frame or HTTP.

**What HTTP would cost:**
- **Auth and session plumbing:** Bokeh's WebSocket already carries the signed session JWT,
  origin allowlist, and `AuthProvider` hooks. A separate HTTP endpoint must authenticate
  requests (session token or cookies + CSRF/CORS checks) and verify authorization against the
  user's session.
- **Session-to-service routing and lifecycle:** each `DatashaderRenderer` session needs a
  registry key mapping HTTP requests to its `AggregationService`, active filters/selections,
  and cleanup on `on_session_destroyed` (plus sticky routing behind multi-process load
  balancers).
- **A second channel to configure and embed:** works smoothly when `datashader-bokeh` owns the
  server, but breaks or needs special wiring in `panel serve` sub-paths, JupyterHub/Binder
  proxies, `server_document` embeds, and multi-app Bokeh servers where `extra_patterns` are
  owned by the host application.
- **No push:** server-initiated updates (streaming data, `renderer.refresh()`, pyramid preview
  followed by exact frame from one request) still need the WebSocket or a second request.

## 4. Server-side costs Bokeh adds while sending an answer

Measured on `1e7` points, `1600x1200 mean` (4.63 MB DSAG payload).

### Document lock hold and concurrent callback blocking

In Bokeh 3.10 (`bokeh/server/session.py`), `_needs_document_lock` acquires `async with
self._lock:` and holds it through `await self._send_pending_patches(pending_writes)`, which
includes `await connection.send_message(message)` -> Tornado `await stream.write(frame)`.
To measure the impact on concurrent session work, the benchmark schedules a lightweight
`doc.add_next_tick_callback()` right as the lock is entered and measures how long it waits:

| `background` | link | doc lock hold (med ms) | doc lock hold (max ms) | concurrent cb wait (med ms) | concurrent cb wait (max ms) |
|---|---|---:|---:|---:|---:|
| True | localhost | 3.0 | 6.9 | 2.6 | 5.6 |
| True | 100 Mbit | 278.7 | 280.0 | 278.8 | 284.8 |
| True | 20 Mbit | 502.6 | 1182.6 | 502.0 | 1182.0 |
| False | localhost | 26.3 | 30.5 | 25.3 | 30.0 |
| False | 100 Mbit | 28.6 | 29.3 | 27.6 | 28.4 |
| False | 20 Mbit | 28.2 | 237.4 | 27.3 | 238.3 |

Two takeaways:
1. On localhost, `background=True` cuts lock hold from **26.3 ms** (full aggregate + encode +
   send) to **3.0 ms** (property set + serialize + write into kernel socket buffer).
2. On 100 Mbit/s and 20 Mbit/s, whenever the 4.6 MB payload exceeds the OS TCP send buffer,
   Tornado's `stream.write` awaits TCP drain while holding `ServerSession._lock`, stalling
   concurrent callbacks for **279 ms** at 100 Mbit/s and **502 to 1,183 ms** at 20 Mbit/s.
   (The `background=False` median stayed at 28 ms in this run because macOS dynamically grew
   the loopback socket buffer after the first 237 ms backpressure hit; on real WAN sockets
   with smaller TCP windows, both modes hit TCP backpressure whenever payload > `SO_SNDBUF`.)

### GIL holding

A background Python thread sleeping 0.5 ms in a loop recorded scheduling jitter during 5
consecutive `1600x1200 mean` frames:

| phase | samples | median jitter (ms) | p95 jitter (ms) | max jitter (ms) |
|---|---:|---:|---:|---:|
| idle | 980 | 0.255 | 0.272 | 0.870 |
| `svc.aggregate` + `svc.encode` | 143 | 0.259 | 0.327 | 1.010 |
| Bokeh property set + serialize + WS write | 18 | 0.278 | 0.758 | 0.758 |

`datashader_rs` releases the GIL (`py.detach`) during both `aggregate` and `encode`. On the
Bokeh send side, `_serialize_patches` takes **0.07 to 0.19 ms** and Tornado's `frame += data`
copy of 4.6 MB takes **0.32 ms** in C. GIL contention during send is negligible.

### Memory held by `Bytes` values

Scanning all reachable `b"DSAG"` `bytes` objects across Python's GC containers after 1, 5, and
10 frames on the same session:

- **No per-frame leak:** after 1, 5, and 10 frames, the server held **exactly 1 live DSAG
  buffer per active session** (`renderer._property_values["aggregate_response"]`). Earlier
  frames are freed as soon as the next frame replaces `aggregate_response` and its `PATCH-DOC`
  finishes sending.
- **Idle per-session retention:** during the memory check, 10 sessions were still alive on the
  server (9 recently closed benchmark tabs waiting out Bokeh's default 15 s
  `unused_session_lifetime_milliseconds`, plus the active session), holding **10 live DSAG
  buffers (27.5 MB total)**. Each active session pins its last frame (1 to 5 MB) in Python
  RAM, and BokehJS pins the same `ArrayBuffer` on `model.aggregate_response` in the browser
  until the next frame replaces it.
- **Transient peak during send:** `tracemalloc` over `PATCH-DOC` serialization plus Tornado's
  `WebSocketProtocol13._write_frame` (`frame += data`) peaked at **4,621 KB (1.00x payload)**
  of new allocation on top of the `bytes` object already held by `aggregate_response`. While
  `PropertyDescriptor.__set__` replaces the old frame and Tornado constructs the framed copy,
  peak live memory is **2x to 3x** the DSAG payload size (~9 to 14 MB for a 4.6 MB frame).

## Recommendation

**Keep the Bokeh WebSocket path as the default transport.**

The numbers do not justify moving server frames to a separate HTTP channel right now:
- Bokeh's `Bytes` sync already sends raw binary WebSocket frames with 229 bytes of overhead
  and adds only **1 to 4.4 ms** over plain Tornado HTTP on localhost.
- On slow links (20 to 100 Mbit/s), transfer time is set by the DSAG byte count, which HTTP
  does not reduce.
- Building and maintaining an authenticated HTTP side-channel across `bokeh serve`,
  `panel serve`, JupyterHub proxies, and embedded apps carries real plumbing cost.

Instead, the measurements point to three higher-return improvements in priority order:

1. **Remove the two `throttled_paint` hops in `DatashaderRendererView` (20 to 35 ms win on
   every frame, no protocol change).** Right now `on_response()` finishes decoding and calls
   `request_paint()`, waits for BokehJS's 60 Hz `throttled_paint`, starts `ds_render()`, and
   calls `request_paint()` again right inside the throttle window. Starting `ds_render()`
   directly when decode finishes (and only calling `request_paint()` once the `ImageBitmap`
   is ready) cuts localhost `800x600 count` latency roughly in half (from ~49 ms toward ~20 ms).
2. **Shrink wire bytes for slow links.** At 20 Mbit/s, 80% to 90% of latency is moving DSAG
   bytes. The biggest levers are `server_pixel_ratio=1` while moving (already supported),
   pyramid previews for wide views, and a zstd wire codec (`docs/notes/aggregate-wire-benchmarks.md`
   shows 15% to 35% smaller payloads and 3 to 5x faster encode).
3. **Address `ServerSession._lock` held across `send_message` only when WAN multi-interaction
   stalls matter.** That 279 to 1,183 ms lock freeze on 20 to 100 Mbit/s links is the one
   genuine Bokeh transport problem found here. The cleanest fix is upstream in Bokeh (finish
   `_serialize_patches` under `_lock`, then release `_lock` before awaiting
   `connection.send_message`, using `WSHandler.write_lock` to preserve wire ordering). An
   opt-in HTTP frame endpoint becomes worth building only if we also need `AbortController`
   cancellation of large in-flight WAN frames, CDN/browser caching of tile pyramids, or zero
   per-session `Bytes` retention at high session counts.
