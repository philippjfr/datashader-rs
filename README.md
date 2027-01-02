# datashader-rs

[Datashader](https://datashader.org)'s 2D point aggregation, rebuilt for the browser and for native code. Millions of points are binned onto a pixel grid with `count`, `sum`, `mean`, `min`, `max` or a per-category count and shaded with datashader's normalizations and colormaps, giving the same grid as `ds.Canvas(...).points(df, 'x', 'y', agg)`. The aggregation runs on the GPU through WebGPU in the browser or wgpu natively, and on the CPU in Rust, WebAssembly or plain JavaScript everywhere else.

Longitude and latitude can go in directly on every backend: they are projected to Web Mercator metres once, with datashader's `lnglat_to_meters` formula, and kept precise enough for street-level zooms ([docs/notes/geo-projection.md](docs/notes/geo-projection.md)).

Points, lines and polygons can also come from GeoArrow columns and GeoParquet files, read in place when their encoding is native and decoded once from WKB, with longitude and latitude projected automatically, in [Python](python/datashader-rs/README.md#geoarrow-and-geoparquet) (including servers that read only the row groups a view meets), [HoloViews and Bokeh](python/datashader-bokeh/README.md#geoparquet) and [deck.gl](js/datashader-js/README.md) ([docs/notes/geoarrow.md](docs/notes/geoarrow.md)).

Points that share an id, such as ship (AIS) positions, can be drawn as tracks: grouped by id, ordered by time, broken where a ship went dark, and selected whole by box, lasso or tap, in [Python](python/datashader-rs/README.md#tracks), [HoloViews and Bokeh](python/datashader-bokeh/README.md#tracks), [deck.gl](js/datashader-js/README.md#tracks) and [Rust](crates/datashader-core/README.md#tracks) ([docs/notes/tracks.md](docs/notes/tracks.md)).

Points can also be aggregated per polygon, one count, sum, mean, minimum or maximum per region, for a choropleth straight from raw points (pings per county): exactly, in one pass over the points and for thousands of polygons at once, in [Python](python/datashader-rs/README.md#points-in-polygons), on a [Bokeh or HoloViews](python/datashader-bokeh/README.md#choropleths-from-points) server, in the browser through WebAssembly with a [deck.gl layer](js/datashader-js/README.md#points-in-polygons), and in [Rust](crates/datashader-core/README.md#points-in-polygons) ([docs/notes/zonal.md](docs/notes/zonal.md)).

The [Rust](crates/datashader-core/README.md#paths) and [Python](python/datashader-rs/README.md#paths-on-the-cpu) CPU kernels also aggregate paths, and fill [polygons](python/datashader-rs/README.md#polygons-and-point-geometry-on-the-cpu) and bin point geometry. In Python, `datashader_rs.datashader.register()` accelerates eligible `Canvas.points`, `Canvas.line` and `Canvas.polygons` calls.

This repository holds all of the packages, which are versioned and released independently.

| Package | Registry | What it is | Install |
|---|---|---|---|
| [datashader-core](https://github.com/philippjfr/datashader-rs/tree/main/crates/datashader-core) | crates.io | The aggregation kernels in pure Rust, multi-threaded with rayon, dependency-free without default features | `cargo add datashader-core` |
| [datashader-wasm](https://github.com/philippjfr/datashader-rs/tree/main/crates/datashader-wasm) | npm | datashader-core compiled to WebAssembly with JavaScript bindings | `npm install @holoviz/datashader-wasm` |
| [datashader-js](https://github.com/philippjfr/datashader-rs/tree/main/js/datashader-js) | npm | Aggregation and shading in the browser: WebGPU, with WASM and JS CPU fallbacks | `npm install @holoviz/datashader-js` |
| [datashader-rs](https://github.com/philippjfr/datashader-rs/tree/main/python/datashader-rs) | PyPI | Python bindings for numpy arrays, with a GPU backend on wgpu (Vulkan, Metal, DX12) | `pip install datashader-rs` |
| [datashader-bokeh](https://github.com/philippjfr/datashader-rs/tree/main/python/datashader-bokeh) | PyPI | A Bokeh renderer that re-aggregates in the browser on every pan and zoom | `pip install datashader-bokeh` |

## Examples

Rust, with [datashader-core](https://docs.rs/datashader-core):

```rust
use datashader_core::{aggregate, Canvas, Options, Reduction};

let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 600, 400)?;
let grid = aggregate(Reduction::Mean, &x, &y, Some(&values), &canvas, &Options::parallel())?;
let means: &[f64] = grid.data.as_f64().unwrap(); // row-major, NaN where empty
```

JavaScript, with datashader-js:

```js
import { Canvas, shade } from '@holoviz/datashader-js';

const cvs = new Canvas({ width: 600, height: 600, xRange: [-1, 1], yRange: [-1, 1] });
const agg = await cvs.points(x, y, { agg: 'count' }); // WebGPU when available, else the CPU
document.querySelector('canvas').getContext('2d').putImageData(shade(agg, { cmap: 'fire', how: 'eq_hist' }), 0, 0);
```

Bokeh, with datashader-bokeh:

```python
import numpy as np
from bokeh.io import save
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer

x, y = np.random.default_rng(0).normal(size=(2, 1_000_000)).astype(np.float32)
fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-4, 4), active_scroll="wheel_zoom")
fig.renderers.append(DatashaderRenderer(source=ColumnDataSource({"x": x, "y": y}), x="x", y="y", cmap="fire"))
save(fig, "points.html")  # one self-contained file
```

Python, with datashader-rs:

```python
import numpy as np
import datashader_rs

x, y, v = np.random.default_rng(0).random((3, 10_000_000))
counts = datashader_rs.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "count")
means = datashader_rs.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "mean", values=v, parallel=True)
```

Each package's README has the full API.

For a single large column, [zoomable histograms](python/datashader-bokeh/README.md#zoomable-histograms)
recompute the bars over the visible x range. Try the [Panel example](examples/holoviews/histogram.py)
with `pixi run panel serve examples/holoviews/histogram.py`.

For large 1D time series, [server-downsampled curves](python/datashader-bokeh/README.md#server-downsampled-curves)
keep `hv.Curve` as a real Bokeh line using LTTB, MinMax, M4 and MinMaxLTTB on every zoom and pan.
Try the [Panel example](examples/holoviews/curve.py) with `pixi run panel serve examples/holoviews/curve.py`.

Time windows run on every backend: a timestamp column (numpy `datetime64`, pandas, Arrow or
JS times) stays with the points and a half-open window filters the aggregation exactly, moved by
a [Bokeh time slider](python/datashader-bokeh/README.md#time-windows) or deck.gl's `timeWindow`.
Try `pixi run bokeh serve examples/bokeh/time_window.py`; [docs/notes/time-windows.md](docs/notes/time-windows.md)
has the rule, the GPU encoding and timings.

## Browser requirements

WebGPU needs a secure context (https or localhost) and a browser that ships it: Chrome and Edge 113+, Safari 26+, Firefox 141+ on Windows. Without it, datashader-js and datashader-bokeh run on the CPU, in WebAssembly where the WASM backend is loaded and in plain JavaScript otherwise, which needs only ES2022. Points per column are capped by the adapter's storage buffer size, commonly 32M to 1G points.

## More

- [docs/architecture.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/architecture.md): package layout, backends and specifications.
- [CONTRIBUTING.md](https://github.com/philippjfr/datashader-rs/blob/main/CONTRIBUTING.md): development setup, tests and the release process.
- [docs/notes](https://github.com/philippjfr/datashader-rs/tree/main/docs/notes): design notes, precision analyses and benchmarks from the experiments these packages grew out of.
- Each package has a CHANGELOG.md next to its README.

## License

BSD-3-Clause
