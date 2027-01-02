"""Seeded synthetic regions and pings for the choropleth examples, no real data.

The regions are a jittered grid of quadrilaterals over western and central Europe, so
neighbours share their edges exactly and every ping lands in one region. The pings cluster
around a few dozen made-up towns, peak in the early afternoon local (solar) time, and some
towns grow over the fortnight while others fade, so the map changes as a time window moves.

    from regions import generate, regions
    coords, offsets, names = regions()
    pings = generate(3_000_000)
"""

import numpy as np

BOUNDS = (-5.0, 43.0, 17.0, 56.0)
START = np.datetime64("2026-05-04T00:00", "ms")
DAYS = 14
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
KINDS = ["Phone", "Vehicle", "Sensor"]


def regions(nx=44, ny=30, bounds=BOUNDS, jitter=0.35, seed=3):
    """``nx * ny`` quadrilaterals in longitude and latitude as ``(coords, offsets, names)``:
    ``coords`` an ``(n, 2)`` array of closed rings, ``offsets`` the ring and polygon offsets
    ``datashader_rs.Zones`` takes with them, ``names`` one label per region."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = bounds
    gx = np.linspace(x0, x1, nx + 1)
    gy = np.linspace(y0, y1, ny + 1)
    vx, vy = np.meshgrid(gx, gy)
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    # Move inner vertices only, by less than half a cell, so every quad stays simple and the
    # grid keeps its outline.
    inner = (slice(1, -1), slice(1, -1))
    vx[inner] += rng.uniform(-jitter, jitter, vx[inner].shape) * dx
    vy[inner] += rng.uniform(-jitter, jitter, vy[inner].shape) * dy
    j, i = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    j, i = j.ravel(), i.ravel()
    corners = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i), (j, i)]
    x = np.stack([vx[a, b] for a, b in corners], axis=1).ravel()
    y = np.stack([vy[a, b] for a, b in corners], axis=1).ravel()
    n = nx * ny
    offsets = [np.arange(0, 5 * n + 1, 5, dtype=np.int64), np.arange(n + 1, dtype=np.int64)]
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    names = np.array([f"{letters[b % 26]}{letters[b // 26]}-{a + 1:02d}" for a, b in zip(j, i, strict=True)])
    return np.column_stack((x, y)), offsets, names


def generate(n=3_000_000, seed=7, towns=60, bounds=BOUNDS):
    """``n`` pings: ``lon``, ``lat``, ``time`` (datetime64[ms]), ``kind`` (codes into KINDS)
    and ``signal`` (dBm)."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = bounds
    cx = rng.uniform(x0 + 1, x1 - 1, towns)
    cy = rng.uniform(y0 + 1, y1 - 1, towns)
    size = rng.lognormal(0, 1, towns)
    spread = 0.08 + 0.12 * np.sqrt(size / size.max())
    trend = rng.uniform(-1.5, 1.5, towns)
    town = rng.choice(towns, n, p=size / size.sum())
    background = rng.random(n) < 0.08

    lat = np.where(background, rng.uniform(y0, y1, n), cy[town] + rng.normal(0, 1, n) * spread[town])
    lon = np.where(
        background,
        rng.uniform(x0, x1, n),
        cx[town] + rng.normal(0, 1, n) * spread[town] / np.cos(np.radians(cy[town])),
    )
    # Growing towns send more of their pings late in the fortnight, fading ones early.
    day = np.floor(DAYS * rng.random(n) ** np.exp(np.where(background, 0.0, -trend[town])))
    # Busiest in the early afternoon local solar time, quietest before dawn.
    local_noon = 12.0 - lon / 15.0
    hour = (local_noon + 1.5 + rng.normal(0, 3.5, n)) % 24
    t = START + (day * DAY_MS + hour * HOUR_MS).astype("timedelta64[ms]")
    kind = rng.choice(len(KINDS), n, p=[0.6, 0.25, 0.15]).astype(np.int8)
    signal = -60 - 25 * rng.random(n) - 10 * background + np.where(kind == 2, 8.0, 0.0)
    keep = (lon > x0) & (lon < x1) & (lat > y0) & (lat < y1)
    return {
        "lon": lon[keep],
        "lat": lat[keep],
        "time": t[keep],
        "kind": kind[keep],
        "signal": signal[keep],
    }
