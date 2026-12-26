"""Shared cluster generator and Playwright view helper for holoviews_hybrid manual scripts."""

import numpy as np
import pandas as pd


def make_clusters(n):
    """Three Gaussian clusters with categorical labels, generated in chunks to limit peak RSS."""
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, n).astype(np.int8)
    scale = np.array([0.5, 0.35, 0.25])
    x, y = np.empty(n), np.empty(n)
    for start in range(0, n, 1 << 20):
        i = idx[start : start + (1 << 20)]
        z = rng.normal(0, 1, (len(i), 2)) * scale[i, None] + centers[i]
        x[start : start + len(i)], y[start : start + len(i)] = z[:, 0], z[:, 1]
    return pd.DataFrame({"x": x, "y": y, "cat": pd.Categorical.from_codes(idx, ["a", "b", "c"])}, copy=False)


def set_view(page, xr, yr):
    page.evaluate(
        """([xr, yr]) => { const {view} = window.__ds()
          view.frame.x_range.setv({start: xr[0], end: xr[1]}); view.frame.y_range.setv({start: yr[0], end: yr[1]}) }""",
        [list(xr), list(yr)],
    )
