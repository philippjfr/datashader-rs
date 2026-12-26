"""A numpy stand-in for the server aggregation service, binning exactly as datashader-js does.

datashader-js stores coordinates as float32 offsets from the data minimum and bins them with
float32 arithmetic; reproducing that here makes server-mode aggregates equal to client-mode
ones cell for cell, so the parity tests can ask for identical pixels.
"""

import numpy as np


def blobs(n=200_000, seed=5):
    """Three Gaussian blobs with float64 coordinates and category indices, returning (idx, pts)."""
    rng = np.random.default_rng(seed)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    return idx, pts


def aggregate(data, request, x="x", y="y"):
    """The aggregate a DatashaderRenderer request asks for, as a (height, width[, ncat]) array."""
    f = np.float32
    xs = np.asarray(data[x], dtype=np.float64)
    ys = np.asarray(data[y], dtype=np.float64)
    # The renderer's origin when the request carries it, as the browser offsets coordinates from it.
    ox, oy = request.get("origin") or (xs.min(), ys.min())
    px, py = (xs - ox).astype(f), (ys - oy).astype(f)
    (x0, x1), (y0, y1) = request["x_range"], request["y_range"]
    w, h, agg = request["width"], request["height"], request["agg"]
    if agg in ("entropy", "purity"):
        return mixing(aggregate(data, {**request, "agg": "count_cat"}, x, y), agg)
    xlo, xhi, ylo, yhi = f(x0 - ox), f(x1 - ox), f(y0 - oy), f(y1 - oy)
    sx, sy = f(w / (x1 - x0)), f(h / (y1 - y0))
    keep = (xlo <= px) & (px <= xhi) & (ylo <= py) & (py <= yhi)
    values = None
    if request.get("values") is not None:
        values = np.asarray(data[request["values"]], dtype=f)
        if agg != "count_cat":
            keep &= ~np.isnan(values)
    if agg == "count_cat":
        codes = np.asarray(data[request["category"]]).astype(np.int64)
        ncat = len(request["categories"])
        keep &= (codes >= 0) & (codes < ncat)
    xi = np.clip(np.floor((px[keep] - xlo) * sx), 0, w - 1).astype(np.int64)
    yi = np.clip(np.floor((py[keep] - ylo) * sy), 0, h - 1).astype(np.int64)
    cell = yi * w + xi
    if agg == "count":
        return np.bincount(cell, minlength=w * h).astype(np.uint32).reshape(h, w)
    if agg == "count_cat":
        idx = cell * ncat + codes[keep]
        return np.bincount(idx, minlength=w * h * ncat).astype(np.uint32).reshape(h, w, ncat)
    v = values[keep]
    cnt = np.bincount(cell, minlength=w * h)
    if agg in ("sum", "mean"):
        # Float64 sums in point order, as datashader-js's CPU loop.
        acc = np.bincount(cell, weights=v.astype(np.float64), minlength=w * h)
        out = acc / np.maximum(cnt, 1) if agg == "mean" else acc
    else:
        out = np.full(w * h, np.inf if agg == "min" else -np.inf)
        (np.minimum if agg == "min" else np.maximum).at(out, cell, v)
    out = out.astype(f)
    out[cnt == 0] = np.nan
    return out.reshape(h, w)


def mixing(counts, measure):
    """Entropy or purity of each pixel's counts as float32, NaN when empty, summed in category
    order like datashader-js."""
    c = counts.astype(np.float64)
    total = c.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "purity":
            out = c.max(-1) / total
        else:
            h = np.zeros(total.shape)
            for k in range(c.shape[-1]):
                p = c[..., k] / total
                h -= np.where(c[..., k] > 0, p * np.log(np.where(c[..., k] > 0, p, 1)), 0)
            out = np.clip(h / np.log(c.shape[-1]), 0, 1) if c.shape[-1] > 1 else np.zeros(total.shape)
    out = out.astype(np.float32)
    out[total == 0] = np.nan
    return out


def inside_polygon(xs, ys, polygon):
    """Even-odd point-in-polygon for every point, as datashader-core's index fills rings."""
    px, py = np.asarray(polygon, dtype=np.float64).T
    inside = np.zeros(len(xs), dtype=bool)
    for i in range(len(px)):
        x0, y0, x1, y1 = px[i - 1], py[i - 1], px[i], py[i]
        crosses = (y0 > ys) != (y1 > ys)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (ys - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (xs < xc)
    return inside


def select(data, request, x="x", y="y"):
    """The rows a checked selection request selects, as a boolean mask."""
    xs = np.asarray(data[x], dtype=np.float64)
    ys = np.asarray(data[y], dtype=np.float64)
    if request["type"] == "box":
        (x0, x1), (y0, y1) = request["x_range"], request["y_range"]
        return (x0 <= xs) & (xs <= x1) & (y0 <= ys) & (ys <= y1)
    return inside_polygon(xs, ys, request["polygon"])


def nearest_rows(data, request, x="x", y="y"):
    """The nearest rows to a checked hover request, nearest first and ties by row."""
    xs = np.asarray(data[x], dtype=np.float64)
    ys = np.asarray(data[y], dtype=np.float64)
    d2 = (xs - request["x"]) ** 2 + (ys - request["y"]) ** 2
    order = np.lexsort((np.arange(len(xs)), d2))[: request["k"]]
    rows = order[d2[order] <= request["max_dist"] ** 2]
    return {"rows": rows.tolist(), "data": {c: np.asarray(data[c])[rows].tolist() for c in request["columns"]}}


class ScanIndex:
    """A numpy stand-in for ``datashader_rs.SpatialIndex``'s box queries, by full scans."""

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.limits = []

    def _mask(self, x_range, y_range):
        (x0, x1), (y0, y1) = x_range, y_range
        return (x0 <= self.x) & (self.x <= x1) & (y0 <= self.y) & (self.y <= y1)

    def count_box(self, x_range, y_range, limit=None):
        self.limits.append(limit)
        return int(self._mask(x_range, y_range).sum())

    def select_box(self, x_range, y_range):
        mask = self._mask(x_range, y_range)
        bits = np.packbits(mask, bitorder="little")
        bits = np.concatenate([bits, np.zeros(-len(bits) % 8, np.uint8)])
        return bits.view(np.uint64)


def summary(counts, kind):
    """datashader_rs.summary in numpy: the (planes, height, width) uint32 planes of the
    predominance summary (totals, totals minus the largest counts, dominant categories) or of
    the entropy one (totals, entropies scaled to 0-4095)."""
    total = counts.sum(axis=-1, dtype=np.uint32)
    if kind == "predominance":
        top = counts.max(axis=-1)
        dom = np.where(total > 0, counts.argmax(axis=-1), 0).astype(np.uint32)
        return np.stack([total, total - top, dom])
    c = counts.astype(np.float64)
    ncat = counts.shape[-1]
    p = c / np.maximum(total, 1)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(c > 0, p * np.log(p), 0.0).sum(axis=-1)
    e = np.clip(h / np.log(ncat), 0, 1) if ncat > 1 else np.zeros(total.shape)
    q = np.floor(e * 4095 + 0.5).astype(np.uint32)
    q[total == 0] = 0
    return np.stack([total, q])
