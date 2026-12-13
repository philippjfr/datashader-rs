# Server-frame transport latency (datashader-bokeh)

Where the time goes when `DatashaderRenderer` draws a server frame over Bokeh's property sync
(`aggregate_request` / `aggregate_response`), compared with the same DSAG bytes served over
plain HTTP and over a bare Tornado WebSocket from the same server.

Script: [`benchmarks/bokeh/bench_transport.py`](../../benchmarks/bokeh/bench_transport.py).
Data: [`docs/notes/data/transport_latency_results.json`](data/transport_latency_results.json)
(medians, per-frame send and lock timings, wire and server probes; `--frames-out` writes the
full per-frame trace). Every table below is the output of
`python benchmarks/bokeh/bench_transport.py --markdown docs/notes/data/transport_latency_results.json`.

Reproduce from the repository root after `pixi run build` (the task wraps the run in
`scripts/browser-lock.sh --exclusive` and `scripts/to.sh 3600`; about 7 minutes on the machine below):

```
scripts/check-mem.sh 8 && pixi run --frozen bench-transport --shaper proxy \
    --out docs/notes/data/transport_latency_results.json
```

## Summary

- **Bokeh ships `Bytes` as one binary WebSocket frame.** A `PATCH-DOC` carrying
  `aggregate_response` is 4 small JSON text frames plus 1 binary frame (`opcode=2`, no base64,
  no recompression): **229 bytes** of overhead per response, 0.004% to 0.084% of the payload.
- **Bokeh's protocol cost is a few milliseconds.** On localhost Bokeh's transport time
  (request set to response arrived, minus aggregate and encode) is **0.5 to 5.4 ms** above
  plain HTTP `fetch()` and 0.8 to 3.6 ms above a bare Tornado WebSocket. Through a 100 or
  20 Mbit/s link all three stay within 17 ms of each other (Bokeh minus HTTP: -11.7 to +9.0 ms)
  and within 41 ms of the payload/rate floor: the DSAG byte count sets the time.
- **Paint scheduling costs more than transport on localhost.** The renderer waits on BokehJS's
  throttled repaint twice per frame (rAF1 + rAF2: **7.8 to 43.0 ms** on localhost) while the
  blit itself takes 0.1 ms. Starting the shade straight from `on_response()` saved a measured
  **32 ms median** per localhost frame (-0.9 to 34.1 ms across the 16 configurations).
- **The server-side cost is `ServerSession._lock` held while large frames drain.** Bokeh
  holds the document lock until the WebSocket write completes. Frames up to 0.96 MB fit
  in the kernel buffers and release it in about 1 ms; larger ones hold it for roughly
  (payload - 1.2 MB) / link rate. For a 4.7 MB `1600x1200 mean` frame that is 274 to 299 ms
  per frame at 100 Mbit/s and 1,350 to 1,553 ms at 20 Mbit/s, and concurrent callbacks on the
  session wait just as long.
- **GIL and memory are not problems.** GIL jitter during sends is within 0.05 ms of idle, and each
  session keeps exactly one DSAG buffer alive.
- **Recommendation:** keep the Bokeh path. Fix the paint hop first (about 32 ms per frame, no
  protocol change), shrink slow-link payloads, and treat the document lock on slow links as
  the one reason that could justify a separate HTTP frame channel later.

## Method

### Setup

- **Machine:** Apple Silicon (`arm64`, macOS 26.4), 18 cores, 48 GB RAM.
- **Browser:** headless Chromium 159.0.8154.6 via Playwright with `GPU_ARGS`; WebGPU adapter
  `apple metal-3`, and every frame was shaded on WebGPU.
- **Stack:** Bokeh 3.10.2, Tornado 6.6.2, `datashader-rs` release build, `datashader-bokeh`
  unmodified. All instrumentation is patched in by the benchmark process.
- **Data:** synthetic Gaussian mixture (600 clusters plus 10% uniform background), 5
  categories and a float32 value column, at 1e6 and 1e7 points, with
  `origin=data_origin(x, y)` as in the hybrid apps.
- **Frames:** 800x600 and 1600x1200 device pixels with `max_server_pixels` and
  `max_server_bytes` off, so requests are never downscaled. Reductions `count`, `mean`,
  `count_cat` (`server_color_sum_categories=None`) and `color_sum`
  (`server_color_sum_categories=1`, which forces colour sums on 5 categories).
- **Repeats:** 1 warmup plus 5 measured views per configuration along fixed near-full-extent
  pan/zoom offsets; tables show medians. The HTTP and raw WebSocket controls replay the exact
  requests the renderer sent, on the same page and link, and the run checks that all three
  return the same number of bytes.
- **Server:** the Bokeh server runs in its own subprocess (same Tornado stack as
  `bokeh serve`) with `background=True`, so its event loop, GIL and memory are separate from
  the Playwright driver.

### Clock alignment

Browser stages use `performance.now()` marks patched onto the renderer view; server stages use
`time.perf_counter()`. Before shaping is switched on, each page runs 20 sequential
`GET /bench/clock` requests and keeps the sample with the smallest round trip (Cristian's
algorithm):

```
offset_ms = server_perf_ms - (t_req_start + t_req_end) / 2
t_browser = t_server - offset_ms
```

The median minimum round trip was 0.50 ms (so offsets are good to about 0.25 ms), and a
10-sample check after each configuration found at most 0.18 ms of drift.

### Stages

Each Bokeh frame decomposes additively from `t_req_set` (the renderer assigns
`aggregate_request`, after its 50 ms `REQUEST_DEBOUNCE_MS`) to `t_painted` (`ctx.drawImage`
returns in `_paint`):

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
1 ms in 42 of 48 configurations (1e7 `1600x1200 mean`: 32.1 vs 31.8 ms on localhost, 1,958.7
vs 1,958.9 ms at 20 Mbit/s). The other six differ by up to 11 ms, since a sum of medians is
not the median of the sums.

### Link shaping

Slower links are emulated by a rate-limited TCP proxy inside the server process
(`--shaper proxy`, the default). The page loads through the proxy, so the Bokeh WebSocket, the
HTTP `fetch()` and the raw WebSocket all travel over it. The proxy forwards client-to-server
traffic untouched and paces server-to-client bytes with a token bucket at 100 or 20 Mbit/s
(32 KiB chunks, no burst credit from idle time). It reads from the server with a 64 KiB
`SO_RCVBUF` and a 64 KiB asyncio read limit, so the server sees real TCP backpressure rather
than a proxy that swallows whole responses. The rate is switched on after the page has loaded
and the clocks are aligned, and applies to already open connections. No latency is added, so
the numbers isolate bandwidth; on a real WAN every frame also pays one round trip on any of
these transports.

`--shaper cdp` instead uses Chromium's `Network.emulateNetworkConditions`. I don't use it for
the tables: in an earlier run with it, Bokeh WebSocket frames arrived faster than
payload/rate in four configurations (for example 68 ms for a 267 KiB frame at 20 Mbit/s, floor
110 ms), so CDP does not pace WebSocket frames the way a link does, and the server's
backpressure under it reflects when Chromium's throttler stops reading. `Network.enable` stays
off during timing runs because DevTools then base64-encodes every binary frame; the wire
capture in section 2 is a separate pass.

## 1. Per-frame stage breakdown

Medians in ms, from the request being set to the paint (add the 50 ms debounce for the time
from the user's last pan).

| points | frame | reduction | link | DSAG KiB | req->srv | disp | agg | enc | bk prep | net+rx | decode | rAF1 | shade | rAF2 | blit | total |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | localhost | 158 | 0.5 | 0.2 | 1.2 | 2.8 | 0.6 | 1.0 | 2.8 | 7.9 | 3.8 | 29.2 | 0.0 | 50.3 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 0.5 | 0.3 | 1.3 | 3.0 | 0.6 | 14.6 | 2.9 | 9.2 | 6.0 | 27.3 | 0.1 | 65.5 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 0.5 | 0.3 | 1.3 | 3.1 | 0.6 | 67.6 | 2.8 | 5.7 | 4.9 | 26.5 | 0.0 | 115.0 |
| 1e6 | 800x600 | mean | localhost | 881 | 0.5 | 0.3 | 2.7 | 9.0 | 0.7 | 2.0 | 5.7 | 12.6 | 4.1 | 29.0 | 0.1 | 66.2 |
| 1e6 | 800x600 | mean | 100 Mbit | 881 | 0.5 | 0.2 | 2.4 | 8.8 | 0.7 | 76.7 | 5.5 | 5.4 | 4.6 | 28.8 | 0.1 | 133.3 |
| 1e6 | 800x600 | mean | 20 Mbit | 881 | 0.7 | 0.3 | 2.3 | 9.1 | 0.7 | 365.7 | 5.5 | 14.6 | 4.0 | 29.3 | 0.1 | 433.5 |
| 1e6 | 800x600 | count_cat | localhost | 411 | 0.5 | 0.3 | 3.2 | 3.2 | 0.6 | 1.0 | 8.6 | 16.3 | 6.4 | 27.1 | 0.0 | 67.1 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 0.6 | 0.3 | 3.2 | 3.6 | 0.8 | 35.7 | 8.2 | 13.6 | 6.2 | 24.6 | 0.1 | 98.5 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 0.6 | 0.3 | 3.0 | 3.4 | 0.7 | 172.3 | 8.1 | 13.0 | 6.2 | 26.9 | 0.1 | 233.7 |
| 1e6 | 800x600 | color_sum | localhost | 939 | 0.8 | 0.5 | 7.2 | 17.4 | 1.5 | 2.0 | 10.2 | 13.4 | 6.2 | 26.6 | 0.1 | 82.5 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 939 | 0.8 | 0.5 | 5.3 | 7.4 | 1.6 | 85.5 | 10.2 | 1.8 | 6.3 | 27.0 | 0.1 | 148.7 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 939 | 0.8 | 0.4 | 4.9 | 6.7 | 1.2 | 393.1 | 10.5 | 10.8 | 6.4 | 26.3 | 0.1 | 466.0 |
| 1e6 | 1600x1200 | count | localhost | 366 | 0.4 | 0.3 | 2.7 | 4.0 | 0.7 | 1.0 | 7.4 | 14.7 | 11.8 | 21.7 | 0.0 | 65.4 |
| 1e6 | 1600x1200 | count | 100 Mbit | 366 | 0.6 | 0.3 | 2.6 | 4.3 | 0.7 | 32.2 | 7.4 | 2.9 | 9.6 | 22.8 | 0.1 | 82.3 |
| 1e6 | 1600x1200 | count | 20 Mbit | 366 | 0.5 | 0.3 | 2.2 | 4.2 | 0.9 | 153.6 | 7.2 | 11.3 | 10.3 | 21.8 | 0.0 | 201.1 |
| 1e6 | 1600x1200 | mean | localhost | 1897 | 0.8 | 0.3 | 6.8 | 7.0 | 1.3 | 3.8 | 13.8 | 16.9 | 7.8 | 24.0 | 0.1 | 83.5 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1897 | 0.7 | 0.3 | 7.2 | 6.8 | 1.3 | 161.9 | 13.9 | 6.8 | 8.7 | 24.6 | 0.0 | 233.5 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1897 | 0.4 | 0.2 | 7.3 | 6.3 | 1.0 | 785.8 | 13.7 | 7.7 | 9.6 | 23.6 | 0.1 | 867.1 |
| 1e6 | 1600x1200 | count_cat | localhost | 839 | 0.5 | 0.2 | 4.7 | 7.2 | 0.9 | 1.5 | 25.7 | 9.5 | 13.9 | 18.3 | 0.1 | 82.2 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 839 | 0.6 | 0.3 | 4.6 | 7.8 | 1.0 | 71.9 | 26.1 | 4.0 | 15.5 | 16.6 | 0.1 | 148.8 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 839 | 0.6 | 0.3 | 6.1 | 8.3 | 1.1 | 348.0 | 24.7 | 10.1 | 15.0 | 14.8 | 0.0 | 431.3 |
| 1e6 | 1600x1200 | color_sum | localhost | 1934 | 0.6 | 0.3 | 6.6 | 5.8 | 1.4 | 3.7 | 27.1 | 6.8 | 14.4 | 18.8 | 0.1 | 83.6 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1934 | 0.7 | 0.3 | 7.2 | 6.5 | 1.5 | 167.2 | 27.4 | 10.7 | 14.8 | 2.0 | 0.1 | 250.1 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1934 | 0.8 | 0.4 | 7.0 | 6.8 | 1.4 | 803.4 | 27.5 | 3.8 | 13.6 | 4.7 | 0.1 | 881.4 |
| 1e7 | 800x600 | count | localhost | 267 | 0.6 | 0.3 | 3.0 | 3.2 | 0.9 | 1.1 | 3.1 | 4.4 | 7.1 | 14.4 | 0.1 | 36.4 |
| 1e7 | 800x600 | count | 100 Mbit | 267 | 0.9 | 0.4 | 3.0 | 3.1 | 0.9 | 23.7 | 3.2 | 16.3 | 5.2 | 28.1 | 0.1 | 83.7 |
| 1e7 | 800x600 | count | 20 Mbit | 267 | 0.7 | 0.3 | 2.6 | 3.0 | 0.9 | 111.9 | 3.1 | 10.7 | 4.6 | 28.6 | 0.1 | 166.9 |
| 1e7 | 800x600 | mean | localhost | 1474 | 0.4 | 0.2 | 7.4 | 6.0 | 0.8 | 2.6 | 6.1 | 10.2 | 5.3 | 28.0 | 0.1 | 66.5 |
| 1e7 | 800x600 | mean | 100 Mbit | 1474 | 0.8 | 0.3 | 7.3 | 6.5 | 1.2 | 127.5 | 6.0 | 12.0 | 4.6 | 28.7 | 0.0 | 196.0 |
| 1e7 | 800x600 | mean | 20 Mbit | 1474 | 0.7 | 0.3 | 6.7 | 6.4 | 1.4 | 611.6 | 6.1 | 14.5 | 4.2 | 28.8 | 0.1 | 682.2 |
| 1e7 | 800x600 | count_cat | localhost | 907 | 0.7 | 0.3 | 10.6 | 7.3 | 1.1 | 2.0 | 13.5 | 14.3 | 8.1 | 25.4 | 0.1 | 83.4 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 907 | 0.8 | 0.3 | 9.4 | 7.0 | 1.0 | 78.4 | 12.9 | 4.5 | 6.7 | 25.4 | 0.1 | 147.0 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 907 | 0.7 | 0.3 | 8.4 | 7.4 | 1.0 | 376.7 | 12.5 | 8.7 | 6.5 | 24.7 | 0.0 | 448.4 |
| 1e7 | 800x600 | color_sum | localhost | 2038 | 0.5 | 0.3 | 10.4 | 5.9 | 1.0 | 3.5 | 14.2 | 11.4 | 7.5 | 12.1 | 0.1 | 67.0 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2038 | 0.7 | 0.3 | 11.5 | 6.1 | 1.1 | 174.8 | 14.2 | 8.6 | 5.6 | 27.6 | 0.0 | 247.7 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2038 | 0.7 | 0.4 | 14.9 | 7.4 | 1.1 | 856.8 | 23.8 | 11.7 | 6.0 | 27.1 | 0.1 | 950.3 |
| 1e7 | 1600x1200 | count | localhost | 780 | 0.5 | 0.3 | 4.7 | 6.6 | 0.7 | 1.5 | 10.1 | 6.6 | 11.6 | 21.7 | 0.1 | 65.4 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 0.6 | 0.2 | 4.5 | 6.4 | 0.9 | 67.3 | 10.1 | 8.9 | 7.0 | 26.2 | 0.0 | 133.6 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 0.5 | 0.3 | 4.5 | 6.2 | 0.7 | 323.0 | 9.6 | 5.3 | 8.4 | 24.5 | 0.1 | 382.2 |
| 1e7 | 1600x1200 | mean | localhost | 4633 | 0.4 | 0.2 | 14.1 | 8.5 | 1.4 | 7.2 | 25.0 | 10.6 | 10.2 | 23.0 | 0.1 | 100.3 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4633 | 0.5 | 0.2 | 13.5 | 8.7 | 1.3 | 393.8 | 24.2 | 6.5 | 10.8 | 21.2 | 0.0 | 483.5 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4633 | 0.6 | 0.3 | 13.9 | 8.9 | 1.3 | 1933.9 | 25.6 | 13.5 | 11.5 | 21.7 | 0.0 | 2032.5 |
| 1e7 | 1600x1200 | count_cat | localhost | 2363 | 0.4 | 0.2 | 22.5 | 10.4 | 1.2 | 3.8 | 35.0 | 9.9 | 15.9 | 2.6 | 0.1 | 115.5 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2363 | 0.6 | 0.3 | 28.5 | 10.7 | 1.6 | 204.9 | 45.1 | 8.2 | 15.9 | 15.4 | 0.0 | 330.6 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2363 | 0.6 | 0.3 | 22.1 | 9.9 | 1.3 | 980.5 | 36.0 | 8.7 | 20.1 | 13.4 | 0.0 | 1099.4 |
| 1e7 | 1600x1200 | color_sum | localhost | 5263 | 0.5 | 0.3 | 41.9 | 10.9 | 1.7 | 9.2 | 47.4 | 6.7 | 15.5 | 2.0 | 0.1 | 132.8 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5263 | 0.6 | 0.3 | 39.8 | 11.1 | 1.7 | 449.1 | 45.7 | 7.9 | 17.0 | 1.7 | 0.0 | 584.5 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5263 | 0.8 | 0.4 | 40.7 | 10.5 | 1.8 | 2182.0 | 47.6 | 9.6 | 14.4 | 12.2 | 0.1 | 2317.1 |

- **Bokeh's server work is about 1 ms.** `bk prep` is 0.6 to 1.8 ms. Inside it,
  `_serialize_patches` takes 0.06 to 0.12 ms, setting the property 0.07 to 0.83 ms, and the
  hop through `add_next_tick_callback` 0.3 to 0.8 ms.
- **The two paint hops are the largest browser cost on localhost.** BokehJS throttles
  `PlotView` repaints to one per 16.7 ms window, then waits for the next animation frame.
  `on_response()` asks for a repaint after decoding (rAF1), the repaint starts `ds_render()`,
  and `ds_render()` asks for another one when the bitmap is ready (rAF2). Since the shade
  usually finishes inside the window rAF1 opened, rAF2 waits out the rest of it. Together they
  take 7.8 to 43.0 ms on localhost; `blit` is 0.1 ms or less. rAF2 is short (2 ms) only when
  the shade itself outlasts the window, as for 1e7 1600x1200 `count_cat` and `color_sum`.
  Section 5 measures what removing rAF1 saves.
- **On the shaped links, `net+rx` is the frame.** At 20 Mbit/s it is 59% of the total for
  the smallest frame (158 KiB) and up to 95% for the largest.
- **`color_sum` is about 2.2x the bytes of `count_cat` at 5 categories:** 5,263 vs 2,363 KiB
  at 1e7 1600x1200 and 2,038 vs 907 KiB at 800x600. That is why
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

Checked against the frames Chromium received (CDP `Network.webSocketFrameReceived`, captured in a
separate unshaped pass at 1e7 points) and Tornado's own byte counter
(`WebSocketProtocol13._wire_bytes_out`, which includes frame headers):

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

Every response has CDP binary bytes equal to the DSAG size and exactly 229 bytes of
overhead: 209 bytes of JSON in the 4 text frames and 20 bytes of WebSocket frame headers. The
`OK` reply to the browser's `aggregate_request` patch adds another 84 bytes of JSON.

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

| points | frame | reduction | link | DSAG KiB | payload/rate | Bokeh tx | raw WS tx | HTTP tx | tx diff | HTTP rx | Bokeh total | HTTP total (rAF) | HTTP total (imm) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | localhost | 158 | - | 2.4 | 0.7 | 1.5 | +0.8 | 0.1 | 50.3 | 14.4 | 11.5 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 12.9 | 16.3 | 14.7 | 15.0 | +1.3 | 10.4 | 65.5 | 27.8 | 27.5 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 64.5 | 68.9 | 67.2 | 68.7 | +0.2 | 52.8 | 115.0 | 80.1 | 80.1 |
| 1e6 | 800x600 | mean | localhost | 881 | - | 3.3 | 2.4 | 2.4 | +0.9 | 0.4 | 66.2 | 30.7 | 26.4 |
| 1e6 | 800x600 | mean | 100 Mbit | 881 | 72.2 | 78.2 | 76.4 | 76.3 | +1.9 | 71.2 | 133.3 | 96.8 | 96.7 |
| 1e6 | 800x600 | mean | 20 Mbit | 881 | 360.8 | 368.0 | 366.3 | 368.6 | -0.6 | 350.8 | 433.5 | 393.4 | 393.4 |
| 1e6 | 800x600 | count_cat | localhost | 411 | - | 2.4 | 1.1 | 1.6 | +0.8 | 0.2 | 67.1 | 23.6 | 23.6 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 33.6 | 37.4 | 35.9 | 36.5 | +0.9 | 31.4 | 98.5 | 58.8 | 58.7 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 168.2 | 173.7 | 176.3 | 176.7 | -3.0 | 159.4 | 233.7 | 215.8 | 215.7 |
| 1e6 | 800x600 | color_sum | localhost | 939 | - | 6.4 | 2.8 | 4.0 | +2.4 | 0.4 | 82.5 | 47.5 | 47.5 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 939 | 76.9 | 88.2 | 84.7 | 85.7 | +2.5 | 79.4 | 148.7 | 114.8 | 114.7 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 939 | 384.7 | 395.5 | 389.9 | 390.5 | +5.0 | 373.9 | 466.0 | 417.7 | 417.5 |
| 1e6 | 1600x1200 | count | localhost | 366 | - | 2.4 | 1.2 | 1.6 | +0.8 | 0.3 | 65.4 | 30.3 | 23.5 |
| 1e6 | 1600x1200 | count | 100 Mbit | 366 | 29.9 | 33.7 | 31.8 | 32.8 | +0.9 | 27.4 | 82.3 | 53.6 | 53.5 |
| 1e6 | 1600x1200 | count | 20 Mbit | 366 | 149.7 | 155.3 | 153.0 | 153.2 | +2.0 | 136.2 | 201.1 | 176.2 | 176.1 |
| 1e6 | 1600x1200 | mean | localhost | 1897 | - | 6.2 | 3.9 | 3.2 | +3.0 | 0.5 | 83.5 | 47.2 | 39.3 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1897 | 155.4 | 164.3 | 161.5 | 162.4 | +1.8 | 156.0 | 233.5 | 197.5 | 197.4 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1897 | 777.0 | 787.4 | 784.5 | 785.7 | +1.8 | 767.2 | 867.1 | 824.4 | 824.3 |
| 1e6 | 1600x1200 | count_cat | localhost | 839 | - | 3.1 | 2.3 | 2.6 | +0.5 | 0.4 | 82.2 | 59.1 | 59.1 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 839 | 68.7 | 73.6 | 72.0 | 73.0 | +0.6 | 67.3 | 148.8 | 122.8 | 122.7 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 839 | 343.5 | 349.9 | 348.1 | 347.4 | +2.5 | 329.8 | 431.3 | 401.9 | 401.8 |
| 1e6 | 1600x1200 | color_sum | localhost | 1934 | - | 5.9 | 3.9 | 3.5 | +2.4 | 0.5 | 83.6 | 62.7 | 62.6 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1934 | 158.4 | 169.7 | 166.8 | 166.9 | +2.8 | 160.1 | 250.1 | 219.9 | 219.8 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1934 | 792.1 | 806.1 | 808.1 | 805.9 | +0.2 | 786.8 | 881.4 | 861.6 | 861.5 |
| 1e7 | 800x600 | count | localhost | 267 | - | 2.9 | 1.0 | 1.6 | +1.3 | 0.2 | 36.4 | 17.1 | 17.0 |
| 1e7 | 800x600 | count | 100 Mbit | 267 | 21.9 | 25.7 | 24.0 | 24.5 | +1.2 | 19.4 | 83.7 | 47.8 | 38.3 |
| 1e7 | 800x600 | count | 20 Mbit | 267 | 109.5 | 113.8 | 112.4 | 112.7 | +1.1 | 95.7 | 166.9 | 126.5 | 126.4 |
| 1e7 | 800x600 | mean | localhost | 1474 | - | 4.0 | 2.9 | 2.9 | +1.1 | 0.4 | 66.5 | 27.2 | 26.2 |
| 1e7 | 800x600 | mean | 100 Mbit | 1474 | 120.7 | 130.0 | 129.8 | 128.9 | +1.1 | 122.7 | 196.0 | 153.8 | 153.7 |
| 1e7 | 800x600 | mean | 20 Mbit | 1474 | 603.6 | 614.2 | 612.8 | 612.2 | +2.0 | 594.2 | 682.2 | 635.2 | 635.1 |
| 1e7 | 800x600 | count_cat | localhost | 907 | - | 4.1 | 1.7 | 1.9 | +2.2 | 0.3 | 83.4 | 40.2 | 34.4 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 907 | 74.3 | 80.5 | 80.0 | 78.1 | +2.3 | 72.7 | 147.0 | 114.4 | 114.2 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 907 | 371.6 | 378.7 | 375.5 | 376.9 | +1.8 | 359.7 | 448.4 | 411.5 | 411.4 |
| 1e7 | 800x600 | color_sum | localhost | 2038 | - | 5.3 | 3.7 | 3.3 | +2.0 | 0.5 | 67.0 | 47.8 | 40.6 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2038 | 166.9 | 176.6 | 177.0 | 173.8 | +2.8 | 168.0 | 247.7 | 211.0 | 211.0 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2038 | 834.7 | 859.0 | 853.2 | 850.1 | +9.0 | 830.0 | 950.3 | 902.2 | 902.0 |
| 1e7 | 1600x1200 | count | localhost | 780 | - | 2.9 | 1.6 | 1.7 | +1.2 | 0.3 | 65.4 | 30.9 | 30.8 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 63.9 | 69.0 | 67.5 | 68.1 | +0.9 | 62.7 | 133.6 | 98.8 | 98.8 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 319.3 | 324.5 | 324.1 | 325.1 | -0.6 | 308.8 | 382.2 | 356.3 | 356.3 |
| 1e7 | 1600x1200 | mean | localhost | 4633 | - | 9.5 | 7.2 | 5.2 | +4.2 | 1.4 | 100.3 | 55.7 | 55.5 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4633 | 379.5 | 396.0 | 391.7 | 390.8 | +5.3 | 382.8 | 483.5 | 447.3 | 447.1 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4633 | 1897.7 | 1936.6 | 1931.7 | 1930.5 | +6.1 | 1911.2 | 2032.5 | 1993.6 | 1993.4 |
| 1e7 | 1600x1200 | count_cat | localhost | 2363 | - | 5.7 | 4.0 | 3.3 | +2.5 | 0.7 | 115.5 | 80.7 | 80.6 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2363 | 193.6 | 207.4 | 204.0 | 201.9 | +5.5 | 195.1 | 330.6 | 297.7 | 297.7 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2363 | 968.0 | 982.8 | 981.9 | 981.9 | +0.9 | 963.1 | 1099.4 | 1065.0 | 1064.9 |
| 1e7 | 1600x1200 | color_sum | localhost | 5263 | - | 11.5 | 9.1 | 6.1 | +5.4 | 1.2 | 132.8 | 115.6 | 115.5 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5263 | 431.1 | 451.7 | 448.0 | 444.4 | +7.2 | 435.9 | 584.5 | 558.4 | 558.2 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5263 | 2155.6 | 2185.2 | 2180.1 | 2196.9 | -11.7 | 2176.4 | 2317.1 | 2309.5 | 2309.4 |

On localhost, Bokeh adds 0.5 to 5.4 ms over HTTP. About half of that on the large frames is
the WebSocket itself: the bare WebSocket is itself up to 3.0 ms slower than HTTP on 4 to 5 MB
frames, and Bokeh is 0.8 to 3.6 ms above the bare WebSocket. Through the proxy all three
transports land 1.8 to 41 ms above the floor and within 17 ms of each other, with no
consistent sign between Bokeh and HTTP. The localhost `Bokeh total` vs `HTTP total (rAF)` gap (17 to 44 ms) is almost entirely
the paint hops from section 1, not transport.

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

Bokeh 3.10.2's `ServerSession._needs_document_lock` (`bokeh/server/session.py:122-148`) takes
`self._lock`, runs the callback, and then awaits `_send_pending_patches` before releasing it,
with the comment "Finish response generation and writes before releasing the document lock,
even if the callback was cancelled". `_send_pending_patches` awaits
`connection.send_message()`, which awaits Tornado's `stream.write()`, and that only returns
once the kernel has accepted the last byte. With `background=True` the aggregate and encode run
outside the lock, but the property set and the whole write still run inside it.

Per-frame values from the main run (`background=True`). `lock interval` is from the property
set to the end of the write; `SO_SNDBUF` is the server socket's value right after the send
(median over the 5 frames):

| points | frame | reduction | link | DSAG KiB | SO_SNDBUF KiB | WS write | lock interval during send |
|---:|---|---|---|---:|---:|---|---|
| 1e6 | 800x600 | count | localhost | 158 | 184 | 0.6, 0.5, 0.6, 0.5, 0.4 | 1.0, 0.8, 0.9, 0.8, 0.7 |
| 1e6 | 800x600 | count | 100 Mbit | 158 | 184 | 0.5, 0.6, 0.4, 0.6, 0.6 | 0.9, 1.0, 0.8, 1.0, 0.8 |
| 1e6 | 800x600 | count | 20 Mbit | 158 | 184 | 0.7, 0.4, 1.5, 0.5, 0.5 | 1.1, 0.7, 12.0, 0.8, 0.8 |
| 1e6 | 800x600 | mean | localhost | 881 | 880 | 0.9, 0.7, 0.6, 0.8, 0.7 | 1.2, 1.0, 1.0, 1.8, 1.4 |
| 1e6 | 800x600 | mean | 100 Mbit | 881 | 632 | 0.6, 0.6, 0.8, 0.6, 0.6 | 1.0, 1.0, 1.3, 1.0, 1.0 |
| 1e6 | 800x600 | mean | 20 Mbit | 881 | 584 | 0.7, 0.9, 0.7, 0.7, 0.7 | 1.1, 1.6, 1.1, 1.1, 1.0 |
| 1e6 | 800x600 | count_cat | localhost | 411 | 472 | 0.5, 0.5, 0.5, 0.5, 0.5 | 0.8, 0.8, 0.8, 0.8, 0.7 |
| 1e6 | 800x600 | count_cat | 100 Mbit | 411 | 464 | 0.5, 0.4, 0.5, 0.4, 0.5 | 0.8, 0.8, 0.9, 0.8, 1.0 |
| 1e6 | 800x600 | count_cat | 20 Mbit | 411 | 440 | 0.7, 0.5, 0.7, 0.4, 0.5 | 1.1, 0.8, 1.2, 0.7, 0.9 |
| 1e6 | 800x600 | color_sum | localhost | 939 | 696 | 0.9, 8.4, 0.7, 0.7, 0.6 | 1.7, 9.2, 1.2, 24.2, 1.2 |
| 1e6 | 800x600 | color_sum | 100 Mbit | 939 | 384 | 0.9, 0.8, 0.7, 1.2, 0.6 | 1.9, 1.7, 1.4, 2.3, 1.1 |
| 1e6 | 800x600 | color_sum | 20 Mbit | 939 | 456 | 1.3, 1.2, 1.5, 1.1, 0.7 | 2.2, 1.9, 2.1, 1.5, 1.1 |
| 1e6 | 1600x1200 | count | localhost | 366 | 392 | 0.7, 0.4, 0.5, 0.4, 0.5 | 1.1, 0.7, 0.8, 1.0, 0.8 |
| 1e6 | 1600x1200 | count | 100 Mbit | 366 | 384 | 0.9, 0.6, 0.5, 0.5, 0.5 | 1.2, 1.0, 0.9, 0.8, 0.8 |
| 1e6 | 1600x1200 | count | 20 Mbit | 366 | 424 | 0.4, 0.6, 0.7, 0.4, 0.5 | 0.8, 1.1, 1.1, 0.8, 0.9 |
| 1e6 | 1600x1200 | mean | localhost | 1897 | 1280 | 1.0, 1.2, 1.1, 1.1, 1.0 | 1.7, 1.9, 1.8, 1.8, 1.9 |
| 1e6 | 1600x1200 | mean | 100 Mbit | 1897 | 432 | 60.4, 61.0, 81.9, 39.9, 61.0 | 61.3, 61.6, 82.7, 40.7, 61.6 |
| 1e6 | 1600x1200 | mean | 20 Mbit | 1897 | 608 | 359.5, 293.0, 292.5, 240.8, 294.4 | 360.2, 293.6, 293.0, 241.4, 295.2 |
| 1e6 | 1600x1200 | count_cat | localhost | 839 | 624 | 0.6, 0.6, 0.7, 0.6, 0.7 | 0.9, 0.9, 1.0, 1.0, 1.3 |
| 1e6 | 1600x1200 | count_cat | 100 Mbit | 839 | 536 | 1.0, 0.6, 0.7, 0.6, 0.6 | 1.5, 1.0, 1.1, 1.0, 1.0 |
| 1e6 | 1600x1200 | count_cat | 20 Mbit | 839 | 632 | 0.5, 0.8, 0.6, 0.7, 0.7 | 0.9, 1.4, 1.0, 1.0, 1.3 |
| 1e6 | 1600x1200 | color_sum | localhost | 1934 | 1704 | 1.2, 1.0, 1.2, 1.5, 0.8 | 1.9, 1.7, 2.0, 2.3, 1.3 |
| 1e6 | 1600x1200 | color_sum | 100 Mbit | 1934 | 544 | 62.4, 60.6, 63.4, 81.9, 62.1 | 63.0, 61.6, 64.4, 82.6, 62.8 |
| 1e6 | 1600x1200 | color_sum | 20 Mbit | 1934 | 488 | 305.8, 412.0, 294.3, 398.3, 306.4 | 306.5, 412.8, 295.0, 398.9, 307.0 |
| 1e7 | 800x600 | count | localhost | 267 | 312 | 0.6, 0.6, 0.6, 0.6, 0.7 | 1.0, 1.2, 1.2, 1.1, 1.1 |
| 1e7 | 800x600 | count | 100 Mbit | 267 | 312 | 0.5, 0.7, 0.6, 0.8, 0.6 | 1.0, 1.2, 1.1, 1.2, 1.0 |
| 1e7 | 800x600 | count | 20 Mbit | 267 | 312 | 0.9, 0.6, 0.9, 0.8, 0.6 | 1.4, 1.2, 1.4, 1.3, 1.0 |
| 1e7 | 800x600 | mean | localhost | 1474 | 1584 | 0.7, 0.7, 0.8, 0.6, 0.7 | 1.1, 1.2, 1.2, 1.0, 1.1 |
| 1e7 | 800x600 | mean | 100 Mbit | 1474 | 560 | 39.7, 18.5, 18.1, 41.2, 18.2 | 40.4, 19.2, 18.8, 42.0, 19.0 |
| 1e7 | 800x600 | mean | 20 Mbit | 1474 | 640 | 189.2, 202.7, 96.2, 96.5, 82.8 | 190.1, 203.6, 97.1, 97.3, 83.5 |
| 1e7 | 800x600 | count_cat | localhost | 907 | 640 | 0.8, 0.8, 0.9, 0.8, 0.7 | 1.4, 1.5, 1.3, 1.5, 1.2 |
| 1e7 | 800x600 | count_cat | 100 Mbit | 907 | 496 | 1.2, 0.8, 1.2, 1.0, 0.6 | 1.7, 1.3, 1.9, 1.6, 1.0 |
| 1e7 | 800x600 | count_cat | 20 Mbit | 907 | 408 | 0.8, 0.7, 0.7, 0.9, 0.7 | 1.5, 1.4, 1.2, 1.4, 1.3 |
| 1e7 | 800x600 | color_sum | localhost | 2038 | 2064 | 0.8, 0.8, 1.0, 0.8, 0.7 | 1.4, 1.3, 1.6, 1.5, 1.2 |
| 1e7 | 800x600 | color_sum | 100 Mbit | 2038 | 640 | 76.1, 60.5, 61.8, 60.2, 61.5 | 76.8, 61.0, 62.8, 60.8, 62.4 |
| 1e7 | 800x600 | color_sum | 20 Mbit | 2038 | 640 | 373.2, 374.8, 376.7, 292.2, 293.2 | 374.0, 375.4, 377.4, 292.8, 293.9 |
| 1e7 | 1600x1200 | count | localhost | 780 | 640 | 0.7, 0.6, 0.8, 0.6, 0.7 | 1.0, 0.9, 1.2, 1.0, 1.1 |
| 1e7 | 1600x1200 | count | 100 Mbit | 780 | 544 | 0.5, 0.8, 0.7, 0.6, 1.2 | 1.0, 1.2, 1.0, 1.1, 1.7 |
| 1e7 | 1600x1200 | count | 20 Mbit | 780 | 640 | 0.6, 0.8, 0.7, 0.6, 0.8 | 1.0, 1.1, 1.1, 1.0, 1.4 |
| 1e7 | 1600x1200 | mean | localhost | 4633 | 4096 | 1.4, 2.8, 2.1, 1.9, 1.8 | 2.6, 3.7, 3.1, 2.7, 2.8 |
| 1e7 | 1600x1200 | mean | 100 Mbit | 4633 | 632 | 298.3, 274.3, 273.7, 273.4, 294.7 | 299.4, 275.2, 274.7, 274.4, 295.5 |
| 1e7 | 1600x1200 | mean | 20 Mbit | 4633 | 632 | 1405.5, 1552.7, 1421.7, 1350.3, 1352.9 | 1406.4, 1553.6, 1422.6, 1351.2, 1353.9 |
| 1e7 | 1600x1200 | count_cat | localhost | 2363 | 2560 | 0.8, 0.8, 0.8, 1.3, 1.0 | 1.3, 1.4, 1.4, 2.3, 1.7 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | 2363 | 624 | 103.8, 102.9, 97.2, 105.5, 96.3 | 104.5, 103.5, 97.8, 106.2, 97.2 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | 2363 | 632 | 520.9, 505.2, 384.7, 398.3, 506.2 | 521.5, 505.8, 385.4, 399.0, 507.2 |
| 1e7 | 1600x1200 | color_sum | localhost | 5263 | 4096 | 3.1, 2.1, 2.8, 2.1, 2.2 | 4.0, 3.7, 3.8, 3.1, 3.2 |
| 1e7 | 1600x1200 | color_sum | 100 Mbit | 5263 | 640 | 330.9, 351.7, 345.7, 347.9, 337.5 | 332.0, 352.8, 347.7, 349.0, 338.6 |
| 1e7 | 1600x1200 | color_sum | 20 Mbit | 5263 | 624 | 1791.2, 1666.7, 1667.3, 1688.3, 1670.8 | 1792.3, 1667.8, 1668.5, 1689.6, 1671.6 |

The pattern is consistent across all 48 configurations. Frames up to 962 KB (939 KiB), and
every frame on localhost, never waited on the write: the lock was released in 0.7 to 4.0 ms,
apart from three outliers of 9, 12 and 24 ms. Shaped frames of 1.5 MB and up held it for about (payload - buffered) / rate, where the
amount buffered before Tornado has to wait comes out at 0.86 to 1.46 MB (median 1.20 MB) across
the 70 throttled frames of that size. The server's `SO_SNDBUF` read 432 to 640 KiB on those
frames (macOS sizes it on its own; it reached 4 MiB on unshaped localhost), and the proxy holds at
most 64 KiB in its socket plus 64 KiB in its read buffer and one 32 KiB chunk being paced. I
didn't attribute the remaining 0.3 to 0.5 MB, which presumably sits in loopback TCP buffers
that these counters don't report. On a real link the buffered amount is the server's send
buffer plus whatever the path holds in flight, so the threshold will differ, but the
mechanism is the same.

A separate probe on the same 1e7 `1600x1200 mean` frame (4.72 MB) arms a
`doc.add_next_tick_callback()` once the lock is held and records how long it waits. It runs
for both `background` settings:

| background | link | lock interval per frame (ms) | concurrent callback wait per frame (ms) | SO_SNDBUF KiB |
|---|---|---|---|---:|
| True | localhost | 2.9, 3.4, 3.5, 3.1, 2.5 | 2.2, 2.9, 3.0, 2.4, 2.1 | 4096 |
| True | 100 Mbit | 302.8, 296.9, 300.5, 281.1, 278.0 | 302.0, 296.4, 299.9, 280.0, 277.1 | 544 |
| True | 20 Mbit | 1458.0, 1401.1, 1349.2, 1446.8, 1348.3 | 1456.6, 1400.6, 1348.7, 1446.3, 1347.8 | 640 |
| False | localhost | 26.3, 25.7, 25.9, 25.6, 26.9 | 25.4, 24.8, 25.1, 24.7, 25.9 | 4096 |
| False | 100 Mbit | 319.4, 320.2, 322.4, 298.9, 307.0 | 318.5, 319.3, 321.4, 297.9, 306.0 | 640 |
| False | 20 Mbit | 1789.7, 1434.6, 1455.8, 1426.0, 1376.9 | 1789.1, 1433.6, 1454.8, 1425.0, 1375.9 | 640 |

A callback that arrives during the send waits for the whole interval: up to 303 ms at
100 Mbit/s and 1,458 ms at 20 Mbit/s with `background=True`. On localhost `background=True`
cuts the hold from about 26 ms (aggregate + encode + send) to about 3 ms. On the slow links
both settings are dominated by the write.

### GIL

A thread sleeping 0.5 ms in a loop measured its oversleep over 5 consecutive frames:

| phase | samples | median (ms) | p95 (ms) | max (ms) |
|---|---:|---:|---:|---:|
| idle | 943 | 0.255 | 0.268 | 1.232 |
| `svc.aggregate` + `svc.encode` | 151 | 0.258 | 0.363 | 0.687 |
| Bokeh property set + serialise + WebSocket write | 18 | 0.304 | 0.565 | 0.565 |

`datashader_rs` releases the GIL during `aggregate` and `encode`, and the send side is
short (serialisation 0.22 ms and the frame copy 0.29 ms for this frame).

### Memory held by `Bytes` values

Counting every reachable `bytes` object that starts with `DSAG` after 1, 5 and 10 frames:

| after frames | sessions | live DSAG buffers | live DSAG KiB |
|---:|---:|---:|---:|
| 1 | 10 | 10 | 27,631 |
| 5 | 10 | 10 | 27,492 |
| 10 | 10 | 10 | 27,472 |

- **No per-frame growth.** Each session holds exactly one DSAG buffer, its current
  `aggregate_response`, and the count stayed at 10 across 1, 5 and 10 frames. The
  older buffer is freed once the next one replaces it and its send finishes.
- **Idle sessions keep theirs.** The 10 sessions were the active one plus 9 recently closed
  benchmark pages waiting out Bokeh's 15 s `unused_session_lifetime_milliseconds`, holding
  28.1 MB (26.8 MiB) between them. BokehJS likewise keeps the last `ArrayBuffer` on the model
  in the browser.
- **Transient copy while sending.** Tornado's `WebSocketProtocol13._write_frame` builds the
  frame with `frame += data`. The probe emulates that step (it builds the same header plus
  payload itself rather than calling Tornado) together with the `PATCH-DOC` construction under
  `tracemalloc`: it allocates 1.00x the payload on top of the buffer the property already
  holds. So a send needs about twice the frame size of live memory, briefly. I didn't measure
  the peak around the property swap itself.

## 5. Paint scheduling

To check what the first paint hop costs, the benchmark runs a second Bokeh pass on localhost
with `on_response()` patched in the page: the `request_paint()` it makes right after a new
aggregate is swapped in is suppressed, and `ds_render()` starts as soon as the decode
returns. `ds_render()`'s own `request_paint()` (`datashader_renderer.ts:1919`) is kept, so the
frame still goes through one throttled repaint. Same page, same requests, medians of 5
frames:

| points | frame | reduction | rAF1 | rAF2 | total | direct rAF1 | direct rAF2 | direct total | saved |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1e6 | 800x600 | count | 7.9 | 29.2 | 50.3 | 0.0 | 4.1 | 17.0 | 33.3 |
| 1e6 | 800x600 | mean | 12.6 | 29.0 | 66.2 | 0.0 | 3.5 | 32.1 | 34.1 |
| 1e6 | 800x600 | count_cat | 16.3 | 27.1 | 67.1 | 0.0 | 9.2 | 33.6 | 33.5 |
| 1e6 | 800x600 | color_sum | 13.4 | 26.6 | 82.5 | 0.0 | 11.7 | 65.8 | 16.7 |
| 1e6 | 1600x1200 | count | 14.7 | 21.7 | 65.4 | 0.1 | 7.8 | 32.1 | 33.3 |
| 1e6 | 1600x1200 | mean | 16.9 | 24.0 | 83.5 | 0.0 | 9.8 | 50.2 | 33.3 |
| 1e6 | 1600x1200 | count_cat | 9.5 | 18.3 | 82.2 | 0.1 | 4.9 | 66.9 | 15.3 |
| 1e6 | 1600x1200 | color_sum | 6.8 | 18.8 | 83.6 | 0.0 | 14.1 | 71.6 | 12.0 |
| 1e7 | 800x600 | count | 4.4 | 14.4 | 36.4 | 0.0 | 13.4 | 31.7 | 4.7 |
| 1e7 | 800x600 | mean | 10.2 | 28.0 | 66.5 | 0.0 | 4.8 | 33.6 | 32.9 |
| 1e7 | 800x600 | count_cat | 14.3 | 25.4 | 83.4 | 0.0 | 13.6 | 50.3 | 33.1 |
| 1e7 | 800x600 | color_sum | 11.4 | 12.1 | 67.0 | 0.1 | 6.8 | 50.4 | 16.6 |
| 1e7 | 1600x1200 | count | 6.6 | 21.7 | 65.4 | 0.0 | 4.8 | 33.7 | 31.7 |
| 1e7 | 1600x1200 | mean | 10.6 | 23.0 | 100.3 | 0.0 | 5.7 | 67.2 | 33.1 |
| 1e7 | 1600x1200 | count_cat | 9.9 | 2.6 | 115.5 | 0.0 | 12.4 | 100.2 | 15.3 |
| 1e7 | 1600x1200 | color_sum | 6.7 | 2.0 | 132.8 | 0.0 | 8.3 | 133.7 | -0.9 |

Removing rAF1 saved 32 ms per frame at the median, and 31 to 34 ms in 9 of the 16
configurations. The `color_sum` and 1600x1200 `count_cat` frames saved 12 to 17 ms, except 1e7
1600x1200 `color_sum`, which saved nothing: its shade already outlasts the throttle window, so
the baseline rAF2 was only 2 ms. 1e7 800x600 `count` saved 4.7 ms, but its baseline was
unusually fast in this run (36 ms against 50 ms for the same frame at 1e6). The remaining
`direct rAF2` of 3.5 to 14.1 ms is the one throttled repaint left.

## Recommendation

**Keep the Bokeh WebSocket path as the transport for server frames.** Its overhead over HTTP
is 0.5 to 5.4 ms on localhost and within run-to-run noise on 100 and 20 Mbit/s links, the
wire format is already binary with 229 bytes of framing, and an HTTP channel would add auth,
session routing and deployment work for no speed gain.

In order of payoff:

1. **Start shading from `on_response()`.** Calling `ds_render()` once the decode finishes,
   instead of `request_paint()`, saved a measured 32 ms per localhost frame (section 5).
   This is a renderer-only change.
2. **Send fewer bytes on slow links.** At 20 Mbit/s moving the DSAG bytes is up to 95% of
   a frame. The levers are `server_pixel_ratio` while moving, pyramid previews for wide
   views and a denser wire codec (see
   [`aggregate-wire-benchmarks.md`](aggregate-wire-benchmarks.md)).
3. **Decide whether the document lock on slow links matters.** Frames above about 1.2 MB
   block every other callback on the session for (payload - 1.2 MB) / rate, 1.4 s for a
   4.7 MB frame at 20 Mbit/s. Options:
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
