"""A seeded synthetic AIS feed: ships on the North Sea and Channel shipping lanes, no real data.

Cargo ships and tankers shuttle between ports along the lanes (outbound and inbound keep to
opposite sides, as traffic separation schemes have them), berth for a few hours at each end
and report every few minutes; ferries run short crossings; fishing boats wander over their
grounds; tugs and pilot boats potter about the port approaches. One ship in six goes quiet for
a few hours. 5000 ships with 2000 reports each over two weeks make 1e7 reports.

    python examples/ais/ais.py --out examples/ais/data

writes the columns as little-endian binary files (lon.f32, lat.f32, time.f64 in ms since the
epoch, type.u8, mmsi.u32 and meta.json) for the deck.gl page; the Bokeh app calls `generate`.

    python examples/ais/ais.py --geoparquet examples/ais/data/ais.parquet

writes the reports as a GeoParquet file of points in longitude and latitude instead (needs
datashader-rs), which the Bokeh app reads with AIS_GEOPARQUET set to its path.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PORTS = {
    "Rotterdam": (4.05, 51.98),
    "Antwerp": (4.30, 51.30),
    "Vlissingen": (3.58, 51.44),
    "Hamburg": (9.95, 53.54),
    "Bremerhaven": (8.55, 53.55),
    "Felixstowe": (1.33, 51.95),
    "London Gateway": (0.48, 51.50),
    "Dover": (1.33, 51.11),
    "Calais": (1.84, 50.97),
    "Le Havre": (0.10, 49.48),
    "Immingham": (-0.19, 53.63),
    "Aberdeen": (-2.05, 57.14),
    "Bergen": (5.30, 60.40),
    "Esbjerg": (8.43, 55.46),
    "Gothenburg": (11.85, 57.69),
}

# Waypoints (longitude, latitude) at sea, port to port.
LANES = {
    "Dover-Calais": [(1.33, 51.11), (1.6, 51.05), (1.84, 50.97)],
    "Felixstowe-Rotterdam": [(1.33, 51.95), (1.7, 51.93), (3.0, 52.0), (4.05, 51.98)],
    "London-Rotterdam": [(0.48, 51.50), (1.0, 51.52), (1.6, 51.45), (2.6, 51.75), (4.05, 51.98)],
    "Le Havre-Rotterdam": [
        (0.10, 49.48),
        (0.0, 49.8),
        (1.0, 50.5),
        (1.55, 51.0),
        (2.3, 51.35),
        (3.0, 51.75),
        (4.05, 51.98),
    ],
    "Le Havre-Antwerp": [
        (0.10, 49.48),
        (0.0, 49.8),
        (1.0, 50.5),
        (1.55, 51.0),
        (2.5, 51.35),
        (3.3, 51.42),
        (3.58, 51.44),
        (4.0, 51.38),
        (4.30, 51.30),
    ],
    "Felixstowe-Antwerp": [(1.33, 51.95), (1.9, 51.7), (2.8, 51.5), (3.58, 51.44), (4.0, 51.38), (4.30, 51.30)],
    "Rotterdam-Hamburg": [
        (4.05, 51.98),
        (4.3, 52.5),
        (4.4, 53.2),
        (6.0, 53.75),
        (7.8, 54.0),
        (8.3, 53.95),
        (8.7, 53.88),
        (9.3, 53.75),
        (9.95, 53.54),
    ],
    "Rotterdam-Bremerhaven": [
        (4.05, 51.98),
        (4.3, 52.5),
        (4.4, 53.2),
        (6.0, 53.75),
        (7.6, 53.95),
        (8.1, 53.8),
        (8.55, 53.55),
    ],
    "Rotterdam-Immingham": [(4.05, 51.98), (3.0, 52.4), (1.5, 53.2), (0.6, 53.55), (0.15, 53.57), (-0.19, 53.63)],
    "Rotterdam-Aberdeen": [(4.05, 51.98), (3.2, 53.0), (1.0, 55.5), (-1.5, 57.0), (-2.05, 57.14)],
    "Rotterdam-Bergen": [(4.05, 51.98), (3.6, 53.5), (4.0, 57.0), (4.6, 59.5), (4.9, 60.3), (5.30, 60.40)],
    "Hamburg-Gothenburg": [
        (9.95, 53.54),
        (9.3, 53.75),
        (8.7, 53.88),
        (8.2, 54.0),
        (7.8, 55.0),
        (7.8, 56.0),
        (7.9, 57.2),
        (9.5, 57.75),
        (10.6, 57.85),
        (11.85, 57.69),
    ],
    "Esbjerg-Immingham": [(8.43, 55.46), (8.0, 55.45), (4.0, 54.5), (1.0, 53.8), (0.15, 53.57), (-0.19, 53.63)],
    "Gothenburg-Bergen": [
        (11.85, 57.69),
        (10.6, 57.85),
        (9.0, 58.1),
        (6.5, 57.8),
        (5.0, 59.0),
        (4.9, 60.3),
        (5.30, 60.40),
    ],
    "Felixstowe-Le Havre": [(1.33, 51.95), (1.7, 51.6), (1.55, 51.0), (1.0, 50.5), (0.0, 49.8), (0.10, 49.48)],
}
FERRY_LANES = ["Dover-Calais", "Felixstowe-Rotterdam"]
FISHING_GROUNDS = [(2.0, 54.8), (5.5, 56.5), (0.5, 57.8), (3.0, 58.5), (6.5, 55.2)]
SERVICE_PORTS = ["Rotterdam", "Antwerp", "Hamburg", "Felixstowe", "London Gateway", "Le Havre", "Bremerhaven"]

TYPES = ["Cargo", "Tanker", "Passenger", "Fishing", "Service"]
TYPE_SHARE = [0.47, 0.2, 0.08, 0.15, 0.1]
COLORS = ["#4cc9f0", "#f72585", "#fee440", "#80ed99", "#ff9e00"]

START = np.datetime64("2026-06-01T00:00", "ms")
DAYS = 14
KNOT = 0.5144
KM_PER_DEG = 111.32


def _lane(name):
    way = np.array(LANES[name], dtype=np.float64)
    cos = np.cos(np.radians(way[:, 1].mean()))
    km = np.concatenate([[0], np.cumsum(np.hypot(np.diff(way[:, 0]) * cos, np.diff(way[:, 1])) * KM_PER_DEG)])
    # Unit normals (in degrees, scaled for longitude) of each waypoint, for the side a ship keeps to.
    d = np.gradient(way, axis=0)
    d[:, 0] *= cos
    d /= np.hypot(d[:, 0], d[:, 1])[:, None]
    normal = np.stack([-d[:, 1] / cos, d[:, 0]], axis=1)
    return way, km, normal


def _ships(rng, kind, reports, t):
    """Positions (lon, lat) and speeds (knots) of one chunk of ships over report times `t` (s)."""
    n = len(kind)
    lon = np.empty((n, reports))
    lat = np.empty((n, reports))
    speed = np.zeros((n, reports), dtype=np.float32)
    names = list(LANES)

    transit = np.flatnonzero(kind <= 2)
    lane = rng.integers(0, len(names), n)
    ferry = kind == 2
    lane[ferry] = rng.choice([names.index(f) for f in FERRY_LANES], ferry.sum(), p=[0.6, 0.4])
    knots = np.where(ferry, rng.uniform(18, 22, n), np.where(kind == 1, rng.uniform(11, 14, n), rng.uniform(12, 19, n)))
    dwell = np.where(ferry, rng.uniform(0.7, 1.5, n), rng.uniform(6, 30, n)) * 3600
    for k, name in enumerate(names):
        on = transit[lane[transit] == k]
        if on.size == 0:
            continue
        way, km, normal = _lane(name)
        length = km[-1]
        sail = length * 1000 / (knots[on] * KNOT)
        cycle = 2 * (sail + dwell[on])
        phase = (t[on] + rng.uniform(0, 1, (on.size, 1)) * cycle[:, None]) % cycle[:, None]
        # Berthed at the start, sailing out, berthed at the end, sailing back.
        s, d = sail[:, None], dwell[on][:, None]
        out = np.clip((phase - d) / s, 0, 1)
        back = np.clip((phase - 2 * d - s) / s, 0, 1)
        frac = np.where(phase < 2 * d + s, out, 1 - back)
        moving = ((phase >= d) & (phase < d + s)) | (phase >= 2 * d + s)
        along = frac * length
        side = np.where(phase < 2 * d + s, 1.0, -1.0) * (1.2 + np.abs(rng.normal(0, 0.5, (on.size, 1))))
        # Near the ports the two directions merge into the fairway.
        side *= np.clip(np.minimum(along, length - along) / 15, 0, 1)
        nx, ny = np.interp(along, km, normal[:, 0]), np.interp(along, km, normal[:, 1])
        berth = rng.normal(0, 0.6, (on.size, 2)) / KM_PER_DEG
        quay = np.where(moving, 0.0, 1.0)
        lon[on] = (
            np.interp(along, km, way[:, 0]) + side * nx / KM_PER_DEG + quay * berth[:, :1] / np.cos(np.radians(52))
        )
        lat[on] = np.interp(along, km, way[:, 1]) + side * ny / KM_PER_DEG + quay * berth[:, 1:]
        speed[on] = np.where(moving, knots[on][:, None] * (1 + 0.04 * rng.standard_normal((on.size, reports))), 0.0)

    # Fishing boats: slow loops over their ground, a sum of a few circles of different periods.
    fish = np.flatnonzero(kind == 3)
    if fish.size:
        ground = np.array(FISHING_GROUNDS)[rng.integers(0, len(FISHING_GROUNDS), fish.size)]
        home = ground + rng.normal(0, 0.45, (fish.size, 2)) * [1.6, 1.0]
        ox = np.zeros((fish.size, reports))
        oy = np.zeros((fish.size, reports))
        for period_h, km in ((5, 2.5), (31, 7.0), (170, 12.0)):
            period = rng.uniform(0.6, 1.4, (fish.size, 1)) * period_h * 3600
            r = rng.uniform(0.5, 1.0, (fish.size, 1)) * km
            a = 2 * np.pi * t[fish] / period + rng.uniform(0, 2 * np.pi, (fish.size, 1))
            ox += r * np.cos(a)
            oy += r * np.sin(a) * rng.uniform(0.5, 1.0, (fish.size, 1))
        # Trawling zigzags a few hundred metres either side of the loop.
        ox += rng.normal(0, 0.8, (fish.size, reports))
        oy += rng.normal(0, 0.8, (fish.size, reports))
        lon[fish] = home[:, :1] + ox / KM_PER_DEG / np.cos(np.radians(home[:, 1:]))
        lat[fish] = home[:, 1:] + oy / KM_PER_DEG
        speed[fish] = rng.uniform(2, 6, (fish.size, reports))

    # Tugs and pilots: small irregular loops near a port, a few kilometres across.
    svc = np.flatnonzero(kind == 4)
    if svc.size:
        port = np.array([PORTS[p] for p in SERVICE_PORTS])[rng.integers(0, len(SERVICE_PORTS), svc.size)]
        base = port + rng.normal(0, 2.5, (svc.size, 2)) / KM_PER_DEG
        ox = np.zeros((svc.size, reports))
        oy = np.zeros((svc.size, reports))
        for period_h, km in ((1.5, 0.6), (7, 1.5), (40, 2.5)):
            period = rng.uniform(0.6, 1.4, (svc.size, 1)) * period_h * 3600
            r = rng.uniform(0.3, 1.0, (svc.size, 1)) * km
            a = 2 * np.pi * t[svc] / period + rng.uniform(0, 2 * np.pi, (svc.size, 1))
            ox += r * np.cos(a)
            oy += r * np.sin(a)
        lon[svc] = base[:, :1] + ox / KM_PER_DEG / np.cos(np.radians(base[:, 1:]))
        lat[svc] = base[:, 1:] + oy / KM_PER_DEG
        speed[svc] = rng.uniform(0, 10, (svc.size, reports))

    noise = rng.normal(0, 15, (2, n, reports)) / 1000 / KM_PER_DEG
    return lon + noise[0] / np.cos(np.radians(lat)), lat + noise[1], speed


def generate(ships=5000, reports=2000, seed=11, chunk=500):
    """The feed as a dict of columns: mmsi (uint32), time (datetime64[ms]), lon and lat
    (float64), type (uint8 codes into TYPES) and speed (float32 knots), one row per report.
    Rows come ship by ship; each ship's reports are in time order."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(len(TYPES), ships, p=TYPE_SHARE).astype(np.uint8)
    mmsi = rng.choice(np.arange(211_000_000, 279_000_000, 7, dtype=np.uint32), ships, replace=False)
    span = DAYS * 86_400
    parts = {k: [] for k in ("mmsi", "time", "lon", "lat", "type", "speed")}
    for lo in range(0, ships, chunk):
        hi = min(lo + chunk, ships)
        n = hi - lo
        crng = np.random.default_rng([seed, lo])
        # Report intervals vary around the mean that fits `reports` into two weeks.
        dt = crng.exponential(span / reports, (n, reports))
        t = np.cumsum(dt, axis=1)
        t *= span / t[:, -1:] * crng.uniform(0.97, 1.0, (n, 1))
        lon, lat, speed = _ships(crng, kind[lo:hi], reports, t)
        keep = np.ones((n, reports), bool)
        quiet = np.flatnonzero(crng.random(n) < 0.16)
        first = crng.integers(0, reports - reports // 8, quiet.size)
        length = crng.integers(reports // 80, reports // 12, quiet.size)
        cols = np.arange(reports)
        keep[quiet] = ~((cols >= first[:, None]) & (cols < (first + length)[:, None]))
        parts["mmsi"].append(np.broadcast_to(mmsi[lo:hi, None], (n, reports))[keep])
        parts["time"].append(START + (t[keep] * 1000).astype("timedelta64[ms]"))
        parts["lon"].append(lon[keep])
        parts["lat"].append(lat[keep])
        parts["type"].append(np.broadcast_to(kind[lo:hi, None], (n, reports))[keep])
        parts["speed"].append(speed[keep])
    return {k: np.concatenate(v) for k, v in parts.items()}


def write(columns, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    columns["lon"].astype("<f4").tofile(out / "lon.f32")
    columns["lat"].astype("<f4").tofile(out / "lat.f32")
    columns["time"].astype("datetime64[ms]").astype(np.int64).astype("<f8").tofile(out / "time.f64")
    columns["type"].astype(np.uint8).tofile(out / "type.u8")
    columns["mmsi"].astype("<u4").tofile(out / "mmsi.u32")
    end = START + np.timedelta64(DAYS, "D")
    meta = {
        "rows": len(columns["lon"]),
        "ships": len(np.unique(columns["mmsi"])),
        "types": TYPES,
        "colors": COLORS,
        "ports": PORTS,
        "start": int(START.astype(np.int64)),
        "end": int(end.astype(np.int64)),
    }
    (out / "meta.json").write_text(json.dumps(meta))


def write_geoparquet(columns, path):
    """Writes the reports to ``path`` as GeoParquet points (EPSG:4326) with ``type`` (a
    category), ``time`` (ms since the epoch), ``mmsi`` and ``speed`` columns."""
    import datashader_rs as rs
    import pandas as pd

    lon, lat = (np.asarray(columns[k], np.float64) for k in ("lon", "lat"))
    geometry = rs.Geometry("point", lon, lat, [], None, "lnglat")
    rs.write_geoparquet(
        path,
        geometry,
        {
            "type": pd.Categorical.from_codes(columns["type"], TYPES),
            "time": columns["time"].astype("datetime64[ms]").astype(np.int64),
            "mmsi": columns["mmsi"].astype(np.uint32),
            "speed": columns["speed"].astype(np.float32),
        },
        crs="EPSG:4326",
    )


def read_geoparquet(path):
    """The columns `generate` returns, from a GeoParquet file of points with the columns
    `write_geoparquet` writes (in whatever order its rows are)."""
    import datashader_rs as rs

    f = rs.read_geoparquet(path)
    if f.type != "point" or f.coordinates != "lnglat":
        raise ValueError(f"{path} holds {f.type} geometry in {f.coordinates} coordinates, not lon/lat points")
    lon, lat = (np.asarray(c, np.float64) for c in f.geometry().xy())
    names = f.categories("type")
    codes = np.asarray(f.read("type"))
    # The file's categories may be in another order than TYPES.
    type_codes = np.array([TYPES.index(t) for t in names], np.uint8)[codes]
    return {
        "mmsi": np.asarray(f.read("mmsi")).astype(np.uint32),
        "time": np.asarray(f.read("time")).astype(np.int64).astype("datetime64[ms]"),
        "lon": lon,
        "lat": lat,
        "type": type_codes,
        "speed": np.asarray(f.read("speed"), np.float32),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(Path(__file__).parent / "data"))
    p.add_argument("--ships", type=int, default=5000)
    p.add_argument("--reports", type=int, default=2000)
    p.add_argument("--geoparquet", help="write a GeoParquet file to this path instead of the binary columns")
    args = p.parse_args()
    cols = generate(args.ships, args.reports)
    out = args.geoparquet or args.out
    if args.geoparquet:
        write_geoparquet(cols, args.geoparquet)
    else:
        write(cols, args.out)
    print(f"{len(cols['lon']):,} reports of {args.ships:,} ships written to {out}")
