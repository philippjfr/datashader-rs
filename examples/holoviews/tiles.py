"""Longitude and latitude over map tiles: hv.Tiles * rasterize(hv.Points) without reprojecting.

`datashader_rs.datashader.register(lnglat=("lon", "lat"))` makes datashader's `Canvas.points`
project that column pair to Web Mercator metres in the Rust kernels (datashader's
`lnglat_to_meters` formula, in float64), so the points stay in degrees in the DataFrame and the
aggregate lines up with the tiles. The ranges rasterize receives from the plot are metres; the
initial ones are given in degrees and projected with `lnglat_to_meters`. Float64 all the way
keeps street-level zooms exact: the 1 m lattice in Times Square stays sharp past zoom 20.

    pixi run panel serve examples/holoviews/tiles.py
    python examples/holoviews/tiles.py   # writes examples/holoviews/tiles.html (no re-aggregation)
"""

from pathlib import Path

import datashader_rs
import holoviews as hv
import numpy as np
import pandas as pd
from datashader_rs.datashader import register
from holoviews.operation.datashader import rasterize

hv.extension("bokeh")
register(lnglat=("lon", "lat"))

HERE = Path(__file__).parent
CITIES = [(-74.0, 40.7), (-0.1, 51.5), (2.35, 48.86), (13.4, 52.5), (139.7, 35.7), (-46.6, -23.5)]


def make_data(n=5_000_000, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(CITIES), n)
    centres = np.array(CITIES)[k]
    lon = centres[:, 0] + rng.normal(0, 0.3, n)
    lat = centres[:, 1] + rng.normal(0, 0.2, n)
    # 2% on a 100 x 100 lattice in Times Square, 1e-5 degrees (1.1 m of longitude) apart.
    lattice = rng.random(n) < 0.02
    i = np.arange(lattice.sum())
    lon[lattice] = -73.98555 + (i % 100) * 1e-5
    lat[lattice] = 40.75795 + (i // 100 % 100) * 1e-5
    return pd.DataFrame({"lon": lon, "lat": lat})


def make_plot(n=5_000_000):
    (x0, x1), (y0, y1) = datashader_rs.lnglat_to_meters(np.array([-80.0, 20.0]), np.array([20.0, 60.0]))
    points = hv.Points(make_data(n), ["lon", "lat"])
    agg = rasterize(points, x_range=(x0, x1), y_range=(y0, y1), dynamic=True).opts(
        cmap="fire", cnorm="eq_hist", alpha=0.85, tools=["hover"]
    )
    return (hv.Tiles("https://tile.openstreetmap.org/{Z}/{X}/{Y}.png", name="OSM") * agg).opts(
        width=900, height=600, xaxis=None, yaxis=None, active_tools=["wheel_zoom"], title=f"{n:,} points"
    )


if __name__ == "__main__":
    hv.save(make_plot(), HERE / "tiles.html", resources="inline")
    print(f"wrote {HERE / 'tiles.html'}")
elif __name__.startswith("bokeh_app"):
    import panel as pn

    pn.pane.HoloViews(make_plot()).servable()
