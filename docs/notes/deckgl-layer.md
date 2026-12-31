# DatashaderLayer in deck.gl: measurements

Machine: Apple M5 Pro laptop, macOS 26.4, headless Chromium 159 with WebGPU on Metal (ANGLE on
Metal for WebGL), `benchmarks/browser/bench_deckgl.py` under the exclusive browser lock. Data:
three Gaussian clusters around New York in longitude and latitude, generated in the page; the
view is 800x600 CSS pixels at zoom 10.5, so most points are in view. Times are medians of 13
view changes (15 with the first two dropped) and 4 selections.

## View change to drawn frame

From `deck.setProps({initialViewState})` to the first deck.gl render after the layer's new frame,
alternating pans and zooms. aggregate, shade and present are the layer's own times for that
frame (present is creating the texture and copying the shaded image into it).

| points | backend | dpr | grid | view to frame ms | aggregate ms | shade ms | present ms | first frame ms |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 1e6 | webgpu | 1 | 800x600 | 48.5 | 1.4 | 6.1 | 0.1 | 211 |
| 1e6 | webgpu | 2 | 1600x1200 | 49.5 | 1.3 | 7.0 | 0.1 | 181 |
| 1e6 | wasm | 1 | 800x600 | 50.1 | 1.8 | 8.0 | 0.1 | 153 |
| 1e6 | wasm | 2 | 1600x1200 | 62.9 | 3.5 | 27.7 | 0.3 | 181 |
| 1e7 | webgpu | 1 | 800x600 | 49.7 | 5.6 | 6.3 | 0.1 | 355 |
| 1e7 | webgpu | 2 | 1600x1200 | 49.7 | 4.3 | 7.9 | 0.1 | 333 |
| 1e7 | wasm | 1 | 800x600 | 47.9 | 14.6 | 7.9 | 0.1 | 300 |
| 1e7 | wasm | 2 | 1600x1200 | 74.4 | 18.7 | 29.5 | 0.2 | 527 |

The view-to-frame time is mostly deck.gl's animation frames: the view change is applied on the
next frame, the layer renders asynchronously and asks for a redraw, and the image is drawn on the
frame after that, so about three 16.7 ms frames whenever the layer's work fits in one. Only the
WASM backend at device-pixel ratio 2, where shading 1.9M pixels on the CPU takes 28 to 30 ms,
pushes it out by a frame or two. The first frame includes projecting and uploading the points.

## Selection

A five-vertex lasso through `layer.select()`, then the two aggregates (selected and unselected
rows) and two shades, at device-pixel ratio 1. The page has datashader-wasm loaded, so the rows
are selected by datashader-core's index in WASM over float64 copies of the coordinates, the code
`AggregationService.select` runs on the server. The first selection copies the rows and builds
the index (with `selectionTool` set the layer does this ahead of the first drag, when the main
thread is idle); "select ms" is the median of the four after it.

| points | backend | first select ms | select ms | select to frame ms |
|---|---|---:|---:|---:|
| 1e6 | webgpu | 31.5 | 1.4 | 17.8 |
| 1e6 | wasm | 10.9 | 2.3 | 15.2 |
| 1e7 | webgpu | 309.7 | 6.9 | 33.2 |
| 1e7 | wasm | 121.5 | 15.3 | 43.0 |

Without datashader-wasm the layer selects in JavaScript with the same test (datashader-core's
`crosses`: upward edges, half-open in y, the side decided by the sign of one cross product), so
both paths select the same rows as a server holding the same float64 coordinates, points on an
edge included. That loop
takes about 17 ms at 1e6 and 165 ms at 1e7 points on every selection, during which the map
cannot move. The WebGPU `selectPolygon` would be faster still but tests float32 offsets, so
points within f32 rounding of an edge can land on the other side from the server's answer.

## WebGPU to deck.gl texture

One WebGPU aggregate of the same points shaded into a deck.gl (WebGL) texture in four ways,
each followed by a one-pixel `readPixels` of the texture so the copy has finished. shade is the
shading call, hop the `texSubImage2D` (`copyExternalImage`) plus the sync.

| grid | path | shade ms | hop ms | total ms |
|---|---|---:|---:|---:|
| 800x600 | shadeToCanvas, texSubImage2D from the WebGPU canvas (the layer) | 5.0 | 0.6 | 5.6 |
| 800x600 | shadeToCanvas, createImageBitmap | 5.0 | 0.6 | 5.6 |
| 800x600 | shadeGpuToImageData (readback), texSubImage2D | 5.6 | 0.6 | 6.2 |
| 800x600 | read back the aggregate, shade on the CPU | 7.9 | 1.0 | 8.9 |
| 1600x1200 | shadeToCanvas, texSubImage2D from the WebGPU canvas (the layer) | 5.1 | 0.7 | 5.8 |
| 1600x1200 | shadeToCanvas, createImageBitmap | 4.8 | 0.7 | 5.5 |
| 1600x1200 | shadeGpuToImageData (readback), texSubImage2D | 6.5 | 1.8 | 8.3 |
| 1600x1200 | read back the aggregate, shade on the CPU | 32.1 | 1.9 | 34.0 |

(1e7 points; the 1e6 run is within 0.4 ms of these, since the aggregate is the same size.)

Copying straight from the WebGPU canvas stays on the GPU in Chromium and costs well under a
millisecond at either size. An ImageBitmap is no faster and adds an object to close each frame.
Reading the shaded image back costs 2.5 ms more at 1600x1200 and grows with the grid. The layer
copies from the canvas into a texture it owns, created without mipmaps and with nearest
filtering, since deck.gl's own `image` prop path would build mipmaps on every frame.
