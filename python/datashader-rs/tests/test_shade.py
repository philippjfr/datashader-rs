from functools import cache

import datashader as ds
import datashader.transfer_functions as dtf
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from datashader.colors import Hot, Sets1to3, inferno, viridis
from datashader_rs import tf

HOWS = ["linear", "log", "cbrt", "eq_hist"]
H, W = 61, 83


def da(data):
    dims = ["y", "x"] if data.ndim == 2 else ["y", "x", "cat"]
    coords = {d: np.arange(n) for d, n in zip(dims, data.shape, strict=True)}
    return xr.DataArray(data, dims=dims, coords=coords)


@cache
def points(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0, 1, n), rng.uniform(-4, 4, n // 10)])
    y = np.concatenate([rng.normal(0, 0.7, n), rng.uniform(-4, 4, n // 10)])
    v = rng.gamma(2.0, 3.0, x.size) - 1.0
    cat = rng.integers(0, 5, x.size)
    df = pd.DataFrame({"x": x, "y": y, "v": v, "cat": pd.Categorical.from_codes(cat, list("abcde"))})
    return df


@cache
def canvas_aggs():
    df = points()
    cvs = ds.Canvas(plot_width=W, plot_height=H, x_range=(-4, 4), y_range=(-4, 4))
    return {
        "count": cvs.points(df, "x", "y", ds.count()),
        "mean": cvs.points(df, "x", "y", ds.mean("v")),
        "sum": cvs.points(df, "x", "y", ds.sum("v")),
        "count_cat": cvs.points(df, "x", "y", ds.by("cat", ds.count())),
    }


def wide_counts(seed=3):
    # Counts spanning more than 2**16 values take eq_hist's histogram path.
    rng = np.random.default_rng(seed)
    a = (rng.pareto(0.6, (H, W)) * 50).astype(np.uint32)
    a[rng.random((H, W)) < 0.3] = 0
    return a


def assert_same(ours, ref):
    ref = np.asarray(ref)
    assert ours.dtype == np.uint32
    assert ours.shape == ref.shape
    diff = np.flatnonzero(ours != ref)
    assert diff.size == 0, (
        f"{diff.size} pixels differ, first at {np.unravel_index(diff[0], ref.shape)}: "
        f"{ours.flat[diff[0]]:#010x} vs {ref.flat[diff[0]]:#010x}"
    )


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("agg", ["count", "mean", "sum"])
@pytest.mark.parametrize(
    "cmap",
    [["lightblue", "darkblue"], viridis, Hot, "#ff8000"],
    ids=["default", "viridis", "hot", "single"],
)
def test_shade_2d(agg, how, cmap):
    a = canvas_aggs()[agg]
    ref = dtf.shade(a, cmap=cmap, how=how)
    assert_same(tf.shade(a, cmap=cmap, how=how), ref)
    assert_same(tf.shade(a, cmap=cmap, how=how, parallel=True), ref)


@pytest.mark.parametrize("how", HOWS)
def test_shade_float32(how):
    a = canvas_aggs()["mean"].astype(np.float32)
    ref = dtf.shade(a, cmap=inferno, how=how)
    ours = tf.shade(a, cmap=inferno, how=how)
    # log1p and pow come from libm in both, numpy's float32 loops may use their own.
    channels = np.abs(ours.view(np.uint8).astype(int) - np.asarray(ref.data).view(np.uint8).astype(int))
    assert channels.max() <= 1
    assert (channels > 0).mean() < 0.01


@pytest.mark.parametrize("how", HOWS)
def test_shade_wide_counts(how):
    a = wide_counts()
    assert_same(tf.shade(a, cmap=viridis, how=how), dtf.shade(da(a), cmap=viridis, how=how))


@pytest.mark.parametrize("how", ["linear", "log", "cbrt"])
@pytest.mark.parametrize("agg", ["count", "mean"])
def test_shade_span(agg, how):
    a = canvas_aggs()[agg]
    span = (2, 40) if agg == "count" else (0.5, 6.0)
    for cmap in (viridis, "red"):
        ref = dtf.shade(a, cmap=cmap, how=how, span=span)
        assert_same(tf.shade(a, cmap=cmap, how=how, span=span), ref)


@pytest.mark.parametrize("agg", ["count", "mean"])
def test_shade_alpha(agg):
    a = canvas_aggs()[agg]
    for kw in ({"alpha": 128}, {"alpha": 200, "min_alpha": 100}):
        assert_same(tf.shade(a, cmap=viridis, **kw), dtf.shade(a, cmap=viridis, **kw))
        assert_same(tf.shade(a, cmap="green", **kw), dtf.shade(a, cmap="green", **kw))


def test_shade_rescale_discrete_levels():
    a = np.zeros((H, W), np.uint32)
    a[::3, ::5] = 1
    a[1::7, ::4] = 2
    a[2::11, 1::3] = 5
    for rescale in (False, True):
        ref = dtf.shade(da(a), cmap=viridis, rescale_discrete_levels=rescale)
        assert_same(tf.shade(a, cmap=viridis, rescale_discrete_levels=rescale), ref)


def test_shade_edge_cases():
    empty = np.zeros((H, W), np.uint32)
    assert_same(tf.shade(empty, cmap=viridis), dtf.shade(da(empty), cmap=viridis))
    nan = np.full((H, W), np.nan)
    assert_same(tf.shade(nan, cmap=viridis), dtf.shade(da(nan), cmap=viridis))
    one = np.zeros((H, W), np.uint32)
    one[5, 7] = 3
    for how in HOWS:
        assert_same(tf.shade(one, cmap=viridis, how=how), dtf.shade(da(one), cmap=viridis, how=how))
    flat = np.full((H, W), 2.5)
    flat[::2] = np.nan
    for how in HOWS:
        assert_same(tf.shade(flat, cmap=viridis, how=how), dtf.shade(da(flat), cmap=viridis, how=how))


@pytest.mark.parametrize("how", HOWS)
def test_shade_categorical(how):
    a = canvas_aggs()["count_cat"]
    assert_same(tf.shade(a, how=how), dtf.shade(a, how=how))
    assert_same(tf.shade(a, how=how, parallel=True), dtf.shade(a, how=how))
    key = {"a": "red", "b": "green", "c": "blue", "d": "#ffff00", "e": "black"}
    for kw in ({"color_key": key}, {"min_alpha": 0, "alpha": 200}, {"color_baseline": 0}):
        assert_same(tf.shade(a, how=how, **kw), dtf.shade(a, how=how, **kw))


@pytest.mark.parametrize("how", ["linear", "log", "cbrt"])
def test_shade_categorical_span(how):
    a = canvas_aggs()["count_cat"]
    assert_same(tf.shade(a, how=how, span=(3, 30)), dtf.shade(a, how=how, span=(3, 30)))


def test_shade_categorical_full():
    # No empty pixels keeps the totals unsigned, taking eq_hist's integer path.
    rng = np.random.default_rng(5)
    a = rng.integers(0, 40, (H, W, 4)).astype(np.uint32)
    a[..., 0] += 1
    for how in HOWS:
        assert_same(tf.shade(a, how=how), dtf.shade(da(a), color_key=Sets1to3, how=how))
    for rescale in (False, True):
        ref = dtf.shade(da(a), color_key=Sets1to3, rescale_discrete_levels=rescale)
        assert_same(tf.shade(a, rescale_discrete_levels=rescale), ref)


def test_set_background():
    a = canvas_aggs()["count"]
    for cmap, bg in ((viridis, "black"), ("red", "#203040")):
        img = dtf.shade(a, cmap=cmap)
        assert_same(tf.set_background(tf.shade(a, cmap=cmap), bg), dtf.set_background(img, bg))


@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("px", [1, 2, 4])
@pytest.mark.parametrize("how", ["over", "add", "saturate", "source"])
def test_spread_image(px, shape, how):
    a = canvas_aggs()["count"]
    img = dtf.shade(a, cmap=viridis, alpha=180)
    ref = dtf.spread(img, px=px, shape=shape, how=how)
    ours = tf.spread(np.asarray(img.data), px=px, shape=shape, how=how, image=True)
    assert_same(ours, ref)
    assert_same(tf.spread(np.asarray(img.data), px=px, shape=shape, how=how, image=True, parallel=True), ref)


def test_spread_categorical_image():
    a = canvas_aggs()["count_cat"]
    img = dtf.shade(a)
    assert_same(tf.spread(np.asarray(img.data), px=2, image=True), dtf.spread(img, px=2))


@pytest.mark.parametrize("px", [1, 3])
@pytest.mark.parametrize("how", ["add", "max", "min", "source"])
@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_spread_agg(agg, px, how):
    a = canvas_aggs()[agg]
    ref = np.asarray(dtf.spread(a, px=px, how=how).data)
    for parallel in (False, True):
        ours = tf.spread(a, px=px, how=how, parallel=parallel)
        assert ours.dtype == ref.dtype
        np.testing.assert_array_equal(ours, ref)


def test_spread_custom_mask():
    a = canvas_aggs()["count"]
    mask = np.array([[0, 1, 0], [1, 1, 1], [0, 0, 1]], bool)
    np.testing.assert_array_equal(tf.spread(a, mask=mask), dtf.spread(a, mask=mask).data)


def sparse(seed, density):
    rng = np.random.default_rng(seed)
    a = np.zeros((H, W), np.uint32)
    hit = rng.random((H, W)) < density
    a[hit] = rng.integers(1, 20, hit.sum())
    return a


@pytest.mark.parametrize("density", [0.002, 0.01, 0.05, 0.3])
@pytest.mark.parametrize("threshold", [0.2, 0.5, 0.9])
def test_dynspread(density, threshold):
    a = da(sparse(7, density))
    ref = dtf.dynspread(a, threshold=threshold, max_px=4)
    np.testing.assert_array_equal(tf.dynspread(a, threshold=threshold, max_px=4), ref.data)
    img = dtf.shade(a, cmap=viridis)
    ref = dtf.dynspread(img, threshold=threshold, max_px=4)
    assert_same(tf.dynspread(np.asarray(img.data), threshold=threshold, max_px=4, image=True), ref)


def test_dynspread_categorical():
    a = canvas_aggs()["count_cat"][::3, ::3]
    for t in (0.2, 0.8):
        np.testing.assert_array_equal(tf.dynspread(a, threshold=t), dtf.dynspread(a, threshold=t).data)


def test_dynspread_px():
    a = sparse(7, 0.002)
    out, px = tf.dynspread(a, threshold=0.5, max_px=3, return_px=True)
    assert px == 3
    out, px = tf.dynspread(np.zeros((4, 4), np.uint32), return_px=True)
    assert px == 0


def test_normalize():
    a = canvas_aggs()["count"]
    values, (lo, hi) = tf.normalize(a, "linear")
    mask = np.asarray(a) == 0
    assert np.isnan(values[mask]).all()
    assert lo == 0 and hi == np.asarray(a).max() - np.asarray(a)[~mask].min()


def test_rgb():
    from datashader.colors import rgb

    for c in ("plum", "#A0b1C2", "lightblue", "darkblue"):
        assert tf.rgb(c) == rgb(c)
    with pytest.raises(ValueError):
        tf.rgb("notacolor")

    class ReversedIterTuple(tuple):
        def __iter__(self):
            return reversed(super().__iter__())

    assert tf.rgb(ReversedIterTuple((255, 0, 0))) == (255, 0, 0)


def test_errors():
    a = canvas_aggs()["count"]
    with pytest.raises(ValueError, match="span is not"):
        tf.shade(a, span=(0, 1))
    with pytest.raises(ValueError, match="unknown how"):
        tf.shade(a, how="sqrt")
    with pytest.raises(ValueError, match="alpha"):
        tf.shade(a, alpha=300)
    with pytest.raises(ValueError, match="Insufficient colors"):
        tf.shade(canvas_aggs()["count_cat"], color_key=["red", "blue"])
    with pytest.raises(ValueError, match="not one of the supported"):
        tf.spread(a, how="over")
    with pytest.raises(ValueError, match="threshold"):
        tf.dynspread(a, threshold=2)


def test_native_shade_rejects_rank_before_copy():
    from datashader_rs._native import _tf

    with pytest.raises(ValueError, match="agg must be 2D"):
        _tf.shade(np.broadcast_to(np.uint32(1), (2, 2, 2)), "red")
    if int(np.__version__.split(".")[0]) >= 2:
        x = np.broadcast_to(np.float64(1), (1,) * 32 + (2,))
        with pytest.raises(ValueError, match="agg must be 2D"):
            _tf.shade(x, "red")


def test_infinite_values():
    a = np.full((4, 4), np.nan)
    a[0, 0], a[1, 1], a[2, 2] = 1.0, np.inf, 3.0
    for how in ["linear", "log", "cbrt"]:
        tf.shade(a, how=how)
    with pytest.raises(ValueError, match="finite"):
        tf.shade(a, how="eq_hist")
    with pytest.raises(ValueError, match="finite"):
        tf.normalize(a, how="eq_hist")


def test_native_tf_fortran_order():
    from datashader_rs._native import _tf

    u = np.arange(12.0).reshape(3, 4)
    uf = np.asfortranarray(u)
    np.testing.assert_array_equal(
        _tf.normalize(uf, how="linear")[0],
        _tf.normalize(u, how="linear")[0],
    )
    np.testing.assert_array_equal(
        _tf.spread(uf, px=1),
        _tf.spread(u, px=1),
    )
    np.testing.assert_array_equal(
        _tf.shade(uf, cmap=[(0, 0, 0), (255, 255, 255)], how="linear"),
        _tf.shade(u, cmap=[(0, 0, 0), (255, 255, 255)], how="linear"),
    )
    counts = np.arange(24, dtype=np.uint32).reshape(2, 4, 3)
    counts_f = np.asfortranarray(counts)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    np.testing.assert_array_equal(
        _tf.shade_categorical(counts_f, colors, how="linear"),
        _tf.shade_categorical(counts, colors, how="linear"),
    )
