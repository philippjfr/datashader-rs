# The 2010 census in the hybrid renderer

Measurements behind `examples/bokeh/census_hybrid`: 306,675,004 points (one per person, Web
Mercator float32, race in five groups) served by a Bokeh server with `ViewportHybrid` and
`count_cat`. Desktop: Ryzen 9 5900X (24 threads), 62 GB RAM, NVIDIA TITAN RTX (Vulkan, driver
580). Frames are 2930x1780 or 3000x1800 device pixels (a 1500x900 window at a pixel ratio of 2),
so a count_cat aggregate is 26-27M cells, 104-108 MB of u32.

This desktop flips bits in RAM (known failures 23 and 24): every 1.2 GB copy of the race codes
had 25-35 codes with bit 5 or 6 set. Timings are unaffected; a handful of people land in no
category. `prepare.py` writes checksums so a corrupted conversion is caught.

## Startup

| step | time | notes |
|---|---|---|
| load the .npy columns | 0.4 s | from the page cache; 15 s from parquet with pyarrow |
| float32 offsets from the origin (`AggregationService`) | 1.7 s | |
| spatial index | 0.9 s | |
| GPU upload | 2.4-3.3 s | 306.7M offsets and codes, 3.7 GB on the device |
| per session | 0 s | was 7 s: `quantize` converted float32 columns to float64 to check them |

Server RSS 8.3 GB steady, 11.6 GB peak.

## Server frame time per zoom

Centred on Manhattan except the US view; `rows` is people in view. Medians of three, before ->
after this change.

| zoom | rows | CPU aggregate | GPU aggregate | encode | bytes |
|---|---|---|---|---|---|
| US (7000 km) | 306.7M | 678 -> 524 ms | 131 -> 75 ms | 214 -> 26 ms | 4.9 MB |
| state (800 km) | 43.2M | 578 -> 453 ms | 102 -> 75 ms | 224 -> 26 ms | 5.3 MB |
| metro (80 km) | 10.8M | 579 -> 118 ms | 102 -> 43 ms | 218 -> 26 ms | 5.0 MB |
| neighbourhood (8 km) | 398k | 569 -> 38 ms (index) | same | 185 -> 26 ms | 1.5 MB |
| block (800 m) | 1675 | 578 -> 2 ms (index) | same | 144 -> 26 ms | 0.5 MB |

What changed:

- Views holding few rows aggregate only the rows the spatial index finds (`index_share`), on the
  CPU; the result equals the full scan bit for bit at every zoom. Above that share the backend
  scans everything: the index's gather costs about 13 ns per row against 2 ns per row for a CPU
  scan and less on the GPU (the whole US through the index takes 4.3 s).
- A thread's chunk of points gets its own grid only when it holds at least as many points as the
  grid has cells; 400k points on a 27M-cell grid took 234 ms in parallel and 35 ms serially.
- The wire encoder deflates 1 MiB pieces in parallel and joins them into one zlib stream (as
  pigz does), shuffles and finds the value span in parallel, and no longer copies the grid into
  bytes first. Same format and decoders; payloads at most 1% larger.
- The GPU readback copies the mapped grid on several threads: 83 -> 25 ms for 108 MB. The
  remaining GPU time at wide zooms is the count_cat kernel (40 ms for 306.7M points), which gets
  slower on smaller canvases from atomic contention (95 ms at 750x450).

## Browser

The browser is now the slow side. datashader-js decodes a 104 MB count_cat aggregate in
230-790 ms (DecompressionStream plus unshuffle) and shades it on the CPU in 300-560 ms (Node 26,
same code), on the main thread.

`server_pixel_ratio=1` asks for frames at CSS pixels while the view moves (a quarter of the
cells), and at the device's ratio once the view has rested 300 ms. Requests are answered on a
worker thread, one at a time; answers overtaken by a newer request are not sent.

Scripted trace (`trace.py`: 12 wheel gestures from the US into Manhattan, 4 pans, 12 out),
headless Chromium with WebGPU on the desktop against the desktop server, no throttling:

| | first new frame after a gesture (median / max) | settled at full resolution (median) | longest main-thread gap |
|---|---|---|---|
| before (device pixels, synchronous answers) | 964 / 1480 ms | 966 ms | 983 ms |
| after | 354 / 575 ms | 953 ms | 883 ms |

The first frame after a gesture is the coarse one. Settling waits for the 300 ms rest and the
full-resolution frame, whose browser decode and CPU shade take 500-1300 ms: gestures that needed
it settled in 0.9-1.8 s, the rest within 340 ms. That browser work is the bottleneck now.

Gestures inside a shipped box settle in 1-20 ms. The box ships once the view holds fewer people
than the browser's budget: at about 40-80 km, 5.9-7.9M people (53-71 MB).

Some traces had one frame that failed to inflate in the browser ("invalid distance code") until
the next frame replaced it. That was the parallel deflate, not the transport: a piece that
deflated to a little more than its starting buffer lost output when the sync flush resumed, so
the same view always encoded to the same broken stream (the 2930x1780 frame zooming out of the
Manhattan box, for one). Each piece now gets a buffer for its worst case.

## Server frames on the GPU

Since the decode moved to a Web Worker, the CPU shade was the last step of a server frame on the
main thread. With WebGPU the renderer now copies each decoded frame to the device
(`uploadAggregate`) and shades it there, as it already did for the predominance and entropy
summaries. Measured on a MacBook (Apple M5 Pro, 48 GB, Metal, headless Chromium, dpr 2) with
`trace.py` against a plain server-mode app (no ViewportHybrid): 1e7 synthetic census-like points
in the census coordinates, 5 categories, frames asked for at the device ratio with the frame
caps lifted, so every frame is 2930x1780x5 (104 MB decoded, 4.4 MB on the wire at full extent);
and the fetal atlas (4.06M cells, 77 categories) at the default caps (598x363x77, 67 MB). 28 and
14 gestures, eq_hist and mix shading:

| | longest main-thread task | longest frame gap | shade (median / max) | settled (median) |
|---|---|---|---|---|
| census, main (CPU shade) | 156 ms (22 of 28 gestures over 50 ms) | 150 ms | 62 / 146 ms | 199 ms |
| census, GPU shade | none over 50 ms | 16.8 ms | 21 / 35 ms + 5 ms copy | 118 ms |
| atlas, main (CPU shade) | 109 ms (4 of 14) | 100 ms | 38 / 96 ms | 109 ms |
| atlas, GPU shade | none over 50 ms | 16.8 ms | 10 / 35 ms + 4 ms copy | 95 ms |

Shade times are wall times including the snapshot; the GPU's first frame also compiles its
pipelines (431 ms, asynchronous). The worker decode takes 56 ms median and up to 290 ms for the
census frames, off the main thread in both builds. The M5's CPU shade (62 ms median) is much
faster than the 300-560 ms measured above, so main's stalls are about 150 ms here rather than the
desktop's 870 ms. The desktop is not measured with this change (its census data is unavailable).

Colour sums instead of counts for count_cat frames (4 planes whatever the number of
categories, as client mode aggregates since #77) pay off with many categories only: the same
counts encoded as 4 planes take

| frame | counts: decoded / wire / decode | colour sums: decoded / wire / decode |
|---|---|---|
| census 2930x1780x5, full extent | 104 / 4.4 MB / 163 ms | 83 / 9.7 MB / 158 ms |
| census 2930x1780x5, Manhattan | 104 / 1.2 MB / 131 ms | 83 / 2.2 MB / 115 ms |
| atlas 900x546x77 | 151 / 1.5 MB / 180 ms | 7.9 / 1.1 MB / 17 ms |
| atlas 600x364x77 | 67 / 0.76 MB / 99 ms | 3.5 / 0.58 MB / 8 ms |

(Node 26, `decodeAggregate` on the main thread, best of the shuffle and shuffle+delta filters for
the sums.) Sums of colour channels compress worse than sparse counts, so 5 categories would send
twice the bytes; 77 categories would decode 10x faster and need a 19x smaller frame on the device,
which would also lift the cap that makes atlas frames 598x363. That needs a colour_sum wire
reduction, the colour key in the request, and the hover's category counts from the server.

## Physical spatial ordering

Sorting the columns themselves by a space-filling curve turns a view into a few contiguous row
ranges. Prototype on a 4096x4096 grid (about 18 people per cell), aggregating the ranges'
concatenation on the CPU against today's index gather:

| zoom | index gather | Morton-sorted: runs, time | Hilbert-sorted: runs, time |
|---|---|---|---|
| state | 726 ms | 747, 314 ms | 401, 312 ms |
| metro | 220 ms | 38, 114 ms | 27, 104 ms |
| neighbourhood | 40 ms | 15, 34 ms | 8, 42 ms |
| block | 7 ms | 2, 7 ms | 2, 8 ms |

Sorted columns halve the time at state and metro zoom, and the concatenation could go away with a
kernel that takes ranges. Hilbert order needs about half the runs of Morton order but is within
10% in memory; its fewer runs matter more for row groups on disk.
