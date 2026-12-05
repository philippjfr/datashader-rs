"""Shared parity fixtures: datasets and views every aggregation path is held to.

Each dataset is generated from a fixed seed with numpy and checked against a pinned SHA-256
of its bytes before use, so a bit flipped while generating it (known failure 24 on the
desktop) fails the fixture instead of showing up as a parity difference.

    from parity import dataset, DATASETS, VIEWS
    data = dataset("edges")   # {"x", "y", "v", "cat"}; x, y float64, v float32, cat int16

Columns: ``x`` and ``y`` float64 coordinates, ``v`` float32 values, ``cat`` int16 codes into
``CATEGORIES`` (``-1`` and ``len(CATEGORIES)`` are invalid codes every path skips).
"""

import hashlib

import numpy as np

CATEGORIES = ["a", "b", "c"]
# The plot frame the views are drawn into, in CSS pixels.
FRAME = (500, 400)
BOUNDS = (-4.0, 4.0, -3.0, 4.0)

# Views as (x_range, y_range): the full extent, two zooms, one partly outside the data and a
# deep zoom where a pixel is about 1e-4 data units wide.
VIEWS = [
    ((-4.0, 4.0), (-3.0, 4.0)),
    ((-0.5, 2.5), (-0.4, 2.1)),
    ((0.3, 3.3), (0.1, 2.6)),
    ((-2.7, -0.9), (-2.2, -0.1)),
    ((1.15, 1.2), (0.78, 0.82)),
]


def _blobs(rng, n):
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, n)
    pts = (
        centers[idx] + rng.normal(0, 1, (n, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    )
    v = (np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0)).astype(np.float32)
    return pts[:, 0], pts[:, 1], v, idx.astype(np.int16)


def _gen_blobs():
    x, y, v, cat = _blobs(np.random.default_rng(5), 100_000)
    return {"x": x, "y": y, "v": v, "cat": cat}


def _gen_edges():
    """Points on and next to the pixel edges of every view, where float rounding decides the bin.

    For each view and axis, every edge ``lo + k * (hi - lo) / n`` (including both bounds) is
    taken with its two float64 neighbours and a float32-sized step either side, paired with
    random coordinates on the other axis.
    """
    rng = np.random.default_rng(11)
    w, h = FRAME
    xs, ys = [], []
    for (x0, x1), (y0, y1) in VIEWS:
        for lo, hi, n, other_lo, other_hi, out in (
            (x0, x1, w, y0, y1, xs),
            (y0, y1, h, x0, x1, ys),
        ):
            edges = lo + np.arange(n + 1) * ((hi - lo) / n)
            ulp32 = np.spacing(np.float32(max(abs(lo), abs(hi)) + 8.0)).astype(
                np.float64
            )
            near = np.concatenate(
                [
                    edges,
                    np.nextafter(edges, -np.inf),
                    np.nextafter(edges, np.inf),
                    edges - ulp32,
                    edges + ulp32,
                ]
            )
            other = rng.uniform(other_lo, other_hi, near.size)
            if out is xs:
                xs.append(near)
                ys.append(other)
            else:
                xs.append(other)
                ys.append(near)
    x, y = np.concatenate(xs), np.concatenate(ys)
    v = rng.normal(0, 1, x.size).astype(np.float32)
    cat = rng.integers(0, 3, x.size).astype(np.int16)
    return {"x": x, "y": y, "v": v, "cat": cat}


def _gen_far():
    """The blobs shifted to x around 1e6, where float32 offsets from the data minimum matter."""
    d = _gen_blobs()
    return {**d, "x": d["x"] + 1e6}


def _gen_dirty():
    """Blobs with NaN coordinates and values and invalid category codes."""
    rng = np.random.default_rng(23)
    x, y, v, cat = _blobs(rng, 50_000)
    n = x.size
    x[rng.random(n) < 0.03] = np.nan
    y[rng.random(n) < 0.03] = np.nan
    v[rng.random(n) < 0.05] = np.nan
    bad = rng.random(n) < 0.04
    cat[bad] = rng.choice(np.array([-1, len(CATEGORIES)], np.int16), bad.sum())
    return {"x": x, "y": y, "v": v, "cat": cat}


_GENERATORS = {
    "blobs": _gen_blobs,
    "edges": _gen_edges,
    "far": _gen_far,
    "dirty": _gen_dirty,
}
# x offset of each dataset's views from VIEWS.
OFFSETS = {"blobs": 0.0, "edges": 0.0, "far": 1e6, "dirty": 0.0}
DATASETS = list(_GENERATORS)

SHA256 = {
    "blobs": "04c0c084523ce66ecd5012fc7cf587115377890c2222a0c29d535f3ec135410f",
    "edges": "a3881a04dbac6e14f029cbc061dc0157fae76006c53fcd1cfa587d299a8feb56",
    "far": "23be8d386f260f822f4b23cf0662c90d4f3318925cc91fc88da77ff224fb6e1b",
    "dirty": "5c0b4dde74dcc99640cdfaf69097e25ac0607f7144853234cade7d19819e97cb",
}


def checksum(data):
    h = hashlib.sha256()
    for k in ("x", "y", "v", "cat"):
        h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()


def dataset(name):
    """The named dataset, after checking its bytes against the pinned checksum."""
    data = _GENERATORS[name]()
    got = checksum(data)
    if got != SHA256[name]:
        raise RuntimeError(
            f"parity dataset {name!r} has checksum {got}, expected {SHA256[name]}"
        )
    return data


def views(name):
    """VIEWS shifted to the dataset's offset."""
    o = OFFSETS[name]
    return [((x0 + o, x1 + o), yr) for (x0, x1), yr in VIEWS]


def bounds(name):
    x0, x1, y0, y1 = BOUNDS
    o = OFFSETS[name]
    return (x0 + o, x1 + o, y0, y1)
