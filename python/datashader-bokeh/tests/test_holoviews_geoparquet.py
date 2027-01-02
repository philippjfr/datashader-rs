"""GeoParquet sources: points through the hybrid, lines and polygons through server glyphs."""

import holoviews as hv
import numpy as np
import pandas as pd
import pytest

from datashader_bokeh.wire import decode_aggregate
from test_holoviews_curve import served_plot
from test_holoviews_hybrid import OPTS, ds_renderer, mode

pytestmark = [pytest.mark.datashader_rs, pytest.mark.usefixtures("registered")]
gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely", minversion="2")
rs = pytest.importorskip("datashader_rs")

VIEW = {"x_range": [-5e5, 2.5e6], "y_range": [4.5e6, 8e6], "width": 40, "height": 30}


def _frame(kind, n=3000, seed=2):
    rng = np.random.default_rng(seed)
    lon, lat = rng.uniform(-10, 30, n), rng.uniform(35, 60, n)
    if kind == "point":
        geoms = shapely.points(lon, lat)
    elif kind == "linestring":
        geoms = [shapely.LineString([(x, y), (x + 0.5, y + 0.3)]) for x, y in zip(lon, lat, strict=True)]
    else:
        geoms = shapely.buffer(shapely.points(lon, lat), 0.2, quad_segs=2)
    c = pd.Categorical(np.array(["a", "b", "c"])[rng.integers(0, 3, n)])
    return gpd.GeoDataFrame({"v": rng.normal(size=n), "c": c}, geometry=geoms, crs="EPSG:4326")


@pytest.fixture(params=["wkb", "native"])
def writer(request):
    return request.param


def _write(gdf, path, writer):
    if writer == "wkb":
        gdf.to_parquet(path, row_group_size=500, write_covering_bbox=True)
    else:
        rs.write_geoparquet(path, rs.from_arrow(gdf), {"v": gdf.v.to_numpy(), "c": gdf.c}, row_group_rows=500)
    return path


def test_points_source(session_doc, tmp_path, writer, dsh):
    gdf = _frame("point")
    path = _write(gdf, tmp_path / "points.parquet", writer)
    el = dsh.from_geoparquet(path, **OPTS, color="c")
    assert isinstance(el, hv.Points) and [d.name for d in el.vdims] == ["v", "c"]
    plot = served_plot(el, session_doc)
    r = ds_renderer(plot)
    assert mode(plot) == "hybrid" and r.agg == "count_cat" and sorted(r.categories) == ["a", "b", "c"]
    assert plot._hybrid.rows == len(gdf)
    request = {"id": 1, **VIEW, "agg": r.agg, "category": r.category, "categories": r.categories}
    r.set_from_json("aggregate_request", request)
    header, data = decode_aggregate(r.aggregate_response)
    np.testing.assert_array_equal(data.sum(axis=-1), rs.from_arrow(gdf).aggregate(**VIEW))
    # The plot opens on the file's points, in Web Mercator metres.
    xr = plot.handles["x_range"]
    assert xr.start < -1e6 and xr.end > 3e6


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:3857"])
@pytest.mark.parametrize("opener", ["read_geoparquet", "read_parquet"])
def test_points_source_opened(session_doc, tmp_path, opener, crs, dsh):
    """A GeoParquetFile, or read_parquet's GeoParquetPoints in degrees or Web Mercator, serves
    as a path does."""
    gdf = _frame("point").to_crs(crs)
    path = _write(gdf, tmp_path / "points.parquet", "native")
    el = dsh.from_geoparquet(path, **OPTS).opts(source=getattr(rs, opener)(path))
    plot = served_plot(el, session_doc)
    r = ds_renderer(plot)
    assert mode(plot) == "hybrid" and plot._hybrid.rows == len(gdf)
    r.set_from_json("aggregate_request", {"id": 1, **VIEW, "agg": "count"})
    _, data = decode_aggregate(r.aggregate_response)
    np.testing.assert_array_equal(data, rs.from_arrow(gdf).aggregate(**VIEW))


@pytest.mark.parametrize("kind", ["linestring", "polygon"])
@pytest.mark.parametrize("reduction", ["count", "mean", "count_cat"])
def test_glyph_source(session_doc, tmp_path, writer, kind, reduction, dsh):
    gdf = _frame(kind)
    path = _write(gdf, tmp_path / f"{kind}.parquet", writer)
    style = {"count": {}, "mean": {"color": "v"}, "count_cat": {"by": "c"}}[reduction]
    el = dsh.from_geoparquet(path, **style)
    assert isinstance(el, hv.Polygons if kind == "polygon" else hv.Path)
    plot = served_plot(el, session_doc)
    r = plot.handles["aggregate_renderer"]
    assert r.aggregation == "server" and not r.source.data
    request = dict(VIEW, id=3, agg=r.agg, values=r.values, category=r.category, categories=r.categories)
    r.set_from_json("aggregate_request", request)
    header, data = decode_aggregate(r.aggregate_response)
    assert header["id"] == 3 and header["agg"] == reduction
    geom = rs.from_arrow(gdf)
    service = rs.read_geoparquet(path)
    if reduction == "count":
        want = geom.aggregate(**VIEW)
    elif reduction == "mean":
        want = geom.aggregate(reduction="mean", values=gdf.v.to_numpy(), **VIEW)
    else:
        order = [service.categories("c").index(c) for c in gdf.c.cat.categories]
        counts = geom.count_cat(gdf.c.cat.codes.to_numpy(), 3, **VIEW)
        want = np.empty_like(counts)
        want[..., order] = counts
    np.testing.assert_allclose(data, want, equal_nan=True)
    xr = plot.handles["x_range"]
    assert xr.start < -1e6 and xr.end > 3e6


def test_glyph_source_rejects_points(tmp_path):
    from datashader_bokeh.glyphs import GeoParquetGlyphs

    path = _write(_frame("point", n=50), tmp_path / "points.parquet", "native")
    with pytest.raises(ValueError, match="hv.Points"):
        GeoParquetGlyphs(path)
