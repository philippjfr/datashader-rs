# datashader-bokeh

A Bokeh renderer that aggregates and shades millions of points in the browser with [datashader-js](https://github.com/philippjfr/datashader-web/tree/main/js/datashader-js): on the GPU with WebGPU, or on the CPU where WebGPU is missing. `DatashaderRenderer` goes into a normal `figure`, so axes, grids, tools and ranges are Bokeh's own, and every pan or zoom re-aggregates at the screen's resolution without a round trip to Python. Output matches `datashader.Canvas.points` plus `tf.shade` to within 8/255 on 99.8% of pixels.

## Install

```
pip install datashader-bokeh
```

It requires Bokeh 3.10.x. The package ships a prebuilt BokehJS extension that bundles datashader-js, so no Node.js is needed to install or use it.

## Example

```python
import numpy as np
from bokeh.io import save
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer

rng = np.random.default_rng(0)
x, y = rng.normal(size=(2, 1_000_000)).astype(np.float32)
source = ColumnDataSource({"x": x, "y": y, "v": x * y})

fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-4, 4), active_scroll="wheel_zoom")
fig.renderers.append(DatashaderRenderer(source=source, x="x", y="y", cmap="fire", how="log"))
save(fig, "points.html")
```

`save`, `file_html` and `show` produce a page that works on its own: BokehJS, the extension and the data are inlined with INLINE resources. With CDN resources BokehJS comes from cdn.bokeh.org and the extension is still inlined, since it is not published to npm. `bokeh serve` apps work unchanged; the server serves the extension at `/static/extensions/datashader_bokeh/`.

## Properties

| property | default | |
|---|---|---|
| `source` | | `ColumnDataSource` with the point columns. Float32 columns are used as is, others are converted. |
| `x`, `y` | | Coordinate column names. |
| `values` | `None` | Column reduced by `sum`, `mean`, `min` and `max`. |
| `agg` | `"count"` | `count`, `sum`, `mean`, `min` or `max`. Set `values` before switching away from `count`. |
| `how` | `"eq_hist"` | `linear`, `log`, `cbrt` or `eq_hist`, as in `tf.shade`. |
| `cmap` | `"viridis"` | `fire`, `viridis`, `blues`, `inferno` or `magma`. |
| `background` | `None` | Colour under empty pixels; `None` leaves them transparent. |
| `backend` | `"auto"` | `auto` (WebGPU, falling back to the CPU), `webgpu` or `cpu`. |
| `active_backend` | | Read-only, set by the browser after the first upload: `webgpu` or `cpu`. |

Changing `how`, `cmap` or `background` only re-shades. Changing the data, `x`, `y`, `values`, `agg` or `backend` uploads the points again; streaming and patching the source upload everything again too. `level` defaults to `image`, so grids and glyphs draw on top. Without explicit ranges, `DataRange1d` spans the data.

## Browser requirements

WebGPU needs a secure context (https or `http://localhost`) and a browser that ships it: Chrome and Edge 113+, Safari 26+, Firefox 141+ on Windows. Elsewhere, and for pages opened from `file://`, the CPU backend runs instead, which is slower but needs only ES2022. Points per column are capped by the adapter's storage buffer size (commonly 32M to 1G points).

## Limitations

No hover, selection or legend; no categorical aggregation, spread or dynspread yet; no colorbar for the aggregate. Streaming and patching re-upload the whole source. `log_bounds()` returns the linear bounds. A lost GPU device is not recovered without a reload. The extension is built for one Bokeh minor release, and importing it with another raises an `ImportError`.

## Development

From the repository root:

```
pixi install -e bokeh
pixi run -e bokeh playwright install chromium
pixi run -e bokeh build-js       # npm ci, then bokeh build into src/datashader_bokeh/dist/
pixi run -e bokeh test-bokeh     # Playwright suite, WebGPU and CPU
pixi run -e bokeh demo           # writes examples/bokeh/demo.html
pixi run -e bokeh serve          # examples/bokeh/server_app on port 5080
pixi run -e bokeh dist-bokeh     # sdist and wheel in dist/datashader-bokeh/, twine check
```

The TypeScript view is in `extension/`. `python -m build` runs `bokeh build` through the hatch hook in `hatch_build.py` when the built files are missing or out of date, and the sdist carries them, so building a wheel from the sdist needs no Node.js. Notes from the experiment this package grew out of are in [docs/notes/datashader-bokeh.md](https://github.com/philippjfr/datashader-web/blob/main/docs/notes/datashader-bokeh.md).

## License

BSD 3-Clause.
