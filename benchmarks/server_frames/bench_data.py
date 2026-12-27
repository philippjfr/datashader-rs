"""Data for the server-frame benchmark app, made once per server process.

``BENCH_DATASET=census`` (default): ``BENCH_N`` (1e7) synthetic census-like points in Web Mercator
over the US with 5 categories, densest around Manhattan. ``BENCH_DATASET=atlas``: the fetal atlas
(4,062,980 cells, 77 cell types) from ``BENCH_ATLAS``, a directory with ``x_f32.npy``,
``y_f32.npy`` and ``cat_u8.npy`` (UMAP1, UMAP2 and the cell type codes of
https://datasets.holoviz.org/fetal_atlas_umap/v1/fetal_atlas_umap.parq).
"""

import os
from pathlib import Path

import numpy as np

DATASETS = ("census", "atlas")
CENTRE = (-8_236_000.0, 4_975_000.0)
_cache = {}


def dataset_name():
    """The configured dataset name: ``BENCH_DATASET`` (or legacy ``BENCH_DATA`` when it names a
    known dataset, ignoring directory paths exported for ``scale_1e8``)."""
    name = os.environ.get("BENCH_DATASET")
    if name is None:
        legacy = os.environ.get("BENCH_DATA")
        name = legacy if legacy in DATASETS else "census"
    if name not in DATASETS:
        raise ValueError(f"BENCH_DATASET must be one of {DATASETS}, got {name!r}")
    return name


def census_like(n, seed=0, *, values=False):
    rng = np.random.default_rng(seed)
    k = 600
    cx = rng.uniform(-13.6e6, -7.6e6, k)
    cy = rng.uniform(2.9e6, 6.2e6, k)
    cx[0], cy[0] = CENTRE
    w = rng.lognormal(0, 1.5, k)
    w[0] = w.max() * 3
    w /= w.sum()
    sigma = rng.lognormal(np.log(15e3), 1.0, k)
    sigma[0] = 8e3
    mix = rng.dirichlet(np.full(5, 0.6), k)
    n_bg = n // 10
    m = n - n_bg
    idx = np.repeat(np.arange(k), rng.multinomial(m, w))
    x, y = np.empty(n), np.empty(n)
    x[:m] = cx[idx] + rng.normal(0, 1, m) * sigma[idx]
    y[:m] = cy[idx] + rng.normal(0, 1, m) * sigma[idx] * 0.8
    x[m:] = rng.uniform(-13.9e6, -7.4e6, n_bg)
    y[m:] = rng.uniform(2.7e6, 6.4e6, n_bg)
    cat = np.empty(n, np.int8)
    cat[:m] = (rng.random(m)[:, None] > np.cumsum(mix, axis=1)[idx]).sum(1)
    cat[m:] = rng.integers(0, 5, n_bg)
    names = ["White", "Black", "Asian", "Hispanic", "Other"]
    bounds = (-13.9e6, -7.4e6, 2.7e6, 6.4e6)
    if values:
        cluster_val = rng.normal(50.0, 20.0, k).astype(np.float32)
        v = np.empty(n, dtype=np.float32)
        v[:m] = cluster_val[idx] + rng.normal(0, 5.0, m).astype(np.float32)
        v[m:] = rng.uniform(0.0, 100.0, n_bg).astype(np.float32)
        return x, y, v, cat, names, bounds
    return x, y, cat, names, bounds


def atlas():
    d = Path(os.environ["BENCH_ATLAS"])
    x = np.load(d / "x_f32.npy").astype(np.float64)
    y = np.load(d / "y_f32.npy").astype(np.float64)
    cat = np.load(d / "cat_u8.npy").astype(np.int16)
    names = [f"c{i}" for i in range(int(cat.max()) + 1)]
    return x, y, cat, names, (float(x.min()), float(x.max()), float(y.min()), float(y.max()))


def service():
    """``(AggregationService, category names, (x0, x1, y0, y1), origin)``."""
    if "svc" not in _cache:
        import pandas as pd
        from datashader_rs.server import AggregationService, data_origin

        if dataset_name() == "census":
            x, y, cat, names, bounds = census_like(int(float(os.environ.get("BENCH_N", "1e7"))))
        else:
            x, y, cat, names, bounds = atlas()
        origin = data_origin(x, y)
        codes = pd.Categorical.from_codes(cat, categories=names)
        svc = AggregationService(x, y, {"cat": codes}, origin=origin)
        _cache["svc"] = (svc, names, bounds, origin)
    return _cache["svc"]
