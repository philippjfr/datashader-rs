"""Synthetic AIS ship tracks over map tiles: density, lasso selection of whole tracks, highlight.

A few thousand ships report their position every half minute or so: cargo ships, tankers and
ferries shuttle between North Sea ports at 10 to 22 knots, fishing boats wander near their home
port. Some transponders go quiet for hours, and a few reports are GPS glitches hundreds of
kilometres off course. The rows arrive in time order across the whole fleet, as a feed would
deliver them; the ``track`` option groups them per ship (MMSI), orders each ship by time and
breaks its track where reports are more than 30 minutes apart (``max_gap``) or more than 50 km
apart (``max_jump``), so neither the silences nor the glitches draw lines across the sea.

The map shows how many ships crossed each pixel (``track_density="tracks"``). Lasso a harbour
or a shipping lane: every track with a segment inside the lasso is selected whole, drawn over
the others, and listed on the right. Hover shows the nearest ship's MMSI, reports, time span
and length.

    pixi run panel serve examples/holoviews/ships.py

DS_SHIPS and DS_SHIP_REPORTS set the fleet size and reports per ship (3000 x 1000 by default).
No real AIS data is used.
"""

import os

import datashader_rs as rs
import holoviews as hv
import numpy as np
import pandas as pd

import datashader_bokeh.holoviews as dsh

hv.extension("bokeh")
dsh.register()

# Shipping lanes as (longitude, latitude) waypoints at sea.
LANES = {
    "Dover-Calais": [(1.33, 51.11), (1.6, 51.05), (1.84, 50.97)],
    "Felixstowe-Rotterdam": [(1.35, 51.94), (1.7, 51.93), (3.0, 52.0), (4.05, 51.98)],
    "Le Havre-Rotterdam": [
        (0.1, 49.48),
        (0.0, 49.8),
        (1.0, 50.5),
        (1.55, 51.0),
        (2.3, 51.35),
        (3.0, 51.75),
        (4.05, 51.98),
    ],
    "Vlissingen-Felixstowe": [(3.58, 51.44), (3.0, 51.6), (2.0, 51.8), (1.35, 51.94)],
    "Rotterdam-Hamburg": [
        (4.05, 51.98),
        (4.3, 52.5),
        (4.4, 53.2),
        (6.0, 53.75),
        (7.8, 54.0),
        (8.3, 53.95),
        (8.7, 53.88),
    ],
    "Rotterdam-Immingham": [(4.05, 51.98), (3.0, 52.4), (1.5, 53.2), (0.6, 53.55), (0.15, 53.57), (-0.19, 53.63)],
    "Rotterdam-Aberdeen": [(4.05, 51.98), (3.2, 53.0), (1.0, 55.5), (-1.5, 57.0), (-2.05, 57.14)],
    "Rotterdam-Bergen": [(4.05, 51.98), (3.6, 53.5), (4.0, 57.0), (4.6, 59.5), (4.9, 60.3), (5.3, 60.4)],
    "Hamburg-Skagen": [(8.7, 53.88), (8.2, 54.0), (7.8, 55.0), (7.8, 56.0), (7.8, 57.2), (9.5, 57.75), (10.75, 57.8)],
    "Esbjerg-Immingham": [(8.43, 55.46), (8.0, 55.45), (4.0, 54.5), (1.0, 53.8), (0.15, 53.57), (-0.19, 53.63)],
    "Skagen-Bergen": [(10.75, 57.8), (9.0, 58.1), (6.5, 57.8), (5.0, 59.0), (4.9, 60.3), (5.3, 60.4)],
    "Felixstowe-Le Havre": [(1.35, 51.94), (1.7, 51.6), (1.55, 51.0), (1.0, 50.5), (0.0, 49.8), (0.1, 49.48)],
}
FISHING_GROUNDS = [(2.0, 54.8), (5.5, 56.5), (0.5, 57.8), (3.0, 58.5)]
TYPES = ["Cargo", "Tanker", "Passenger", "Fishing"]
KNOT = 0.5144
KM_PER_DEG = 111.32


def make_ships(ships=3000, reports=1000, seed=7):
    """One row per position report: mmsi, time, lon, lat, type and speed (knots)."""
    rng = np.random.default_rng(seed)
    names = list(LANES)
    kind = rng.choice(4, ships, p=[0.45, 0.2, 0.1, 0.25])
    fishing = kind == 3
    lane = rng.integers(1, len(names), ships)
    # Ferries run short crossings: Dover to Calais and Felixstowe to Rotterdam.
    ferry = kind == 2
    lane[ferry] = np.where(rng.random(ferry.sum()) < 0.6, 0, 1)

    dt = rng.exponential(30.0, (ships, reports)) + 2.0
    t = np.cumsum(dt, axis=1) + rng.uniform(0, 6 * 3600, (ships, 1))
    speed = np.where(ferry, 20.0, np.where(fishing, 4.0, rng.uniform(10, 18, ships)))
    speed = speed[:, None] * KNOT * (1 + 0.05 * rng.standard_normal((ships, reports)))
    travelled = np.cumsum(speed * dt, axis=1) / 1000

    # Transits shuttle along their lane, each ship a few km to one side of it.
    lon = np.empty((ships, reports))
    lat = np.empty((ships, reports))
    for k, name in enumerate(names):
        on = np.flatnonzero(lane == k)
        if on.size == 0:
            continue
        way = np.array(LANES[name])
        cos = np.cos(np.radians(way[:, 1].mean()))
        km = np.concatenate([[0], np.cumsum(np.hypot(np.diff(way[:, 0]) * cos, np.diff(way[:, 1])) * KM_PER_DEG)])
        length = km[-1]
        along = (travelled[on] + rng.uniform(0, 2 * length, (on.size, 1))) % (2 * length)
        along = np.where(along < length, along, 2 * length - along)
        side = rng.normal(0, 1.5, (on.size, 2)) / KM_PER_DEG
        lon[on] = np.interp(along, km, way[:, 0]) + side[:, :1] / cos
        lat[on] = np.interp(along, km, way[:, 1]) + side[:, 1:]

    # Fishing boats wander over their fishing grounds.
    ground = np.array(FISHING_GROUNDS)[rng.integers(0, len(FISHING_GROUNDS), ships)]
    home = ground + rng.normal(0, 0.4, (ships, 2))
    heading = np.cumsum(rng.normal(0, 0.15, (ships, reports)), axis=1) + rng.uniform(0, 2 * np.pi, (ships, 1))
    step = speed * dt / 1000 / KM_PER_DEG
    wx = np.cumsum(step * np.cos(heading), axis=1) / np.cos(np.radians(home[:, 1:]))
    wy = np.cumsum(step * np.sin(heading), axis=1)
    lon = np.where(fishing[:, None], home[:, :1] + wx, lon)
    lat = np.where(fishing[:, None], home[:, 1:] + wy, lat)

    # One ship in five goes quiet for 1 to 4 hours; one in fifty reports a GPS glitch.
    keep = np.ones((ships, reports), bool)
    quiet = np.flatnonzero(rng.random(ships) < 0.2)
    first = rng.integers(0, reports // 2, quiet.size)
    span = rng.integers(120, 480, quiet.size)
    cols = np.arange(reports)
    keep[quiet] = ~((cols >= first[:, None]) & (cols < (first + span)[:, None]))
    glitch = np.flatnonzero(rng.random(ships) < 0.02)
    at = rng.integers(0, reports, glitch.size)
    lon[glitch, at] += rng.choice([-1, 1], glitch.size) * rng.uniform(3, 6, glitch.size)
    lat[glitch, at] += rng.uniform(-2, 2, glitch.size)

    mmsi = (rng.choice(np.arange(211_000_000, 279_000_000, 7), ships, replace=False))[:, None]
    frame = pd.DataFrame(
        {
            "mmsi": np.broadcast_to(mmsi, (ships, reports))[keep],
            "time": pd.Timestamp("2026-06-01").value + (t[keep] * 1e9).astype(np.int64),
            "lon": lon[keep],
            "lat": lat[keep],
            "type": pd.Categorical.from_codes(np.broadcast_to(kind[:, None], (ships, reports))[keep], TYPES),
            "speed": speed[keep] / KNOT,
        }
    )
    frame["time"] = pd.to_datetime(frame["time"])
    # A feed delivers the fleet's reports in time order, not grouped by ship.
    return frame.sort_values("time", kind="stable", ignore_index=True)


def make_plot(ships=3000, reports=1000):
    import panel as pn

    frame = make_ships(ships, reports)
    frame["x"], frame["y"] = rs.lnglat_to_meters(frame["lon"].to_numpy(), frame["lat"].to_numpy())
    (x0, x1), (y0, y1) = rs.lnglat_to_meters(np.array([-4.0, 12.0]), np.array([48.5, 61.0]))
    points = hv.Points(frame, ["x", "y"], ["mmsi", "time", "type", "speed"]).opts(
        track="mmsi",
        track_time="time",
        max_gap=pd.Timedelta("30min"),
        max_jump=50_000,
        track_density="tracks",
        track_coordinates="mercator",
        cmap="fire",
        tools=["lasso_select", "box_select", "tap", "hover"],
        active_tools=["wheel_zoom", "lasso_select"],
        selection_color="#00bbff",
        nonselection_alpha=0.35,
    )
    tiles = hv.Tiles("https://tile.openstreetmap.org/{Z}/{X}/{Y}.png", name="OSM").opts(alpha=0.6)
    overlay = (tiles * points).opts(
        xlim=(x0, x1),
        ylim=(y0, y1),
        responsive=True,
        min_height=650,
        xaxis=None,
        yaxis=None,
        title=f"{frame.mmsi.nunique():,} ships, {len(frame):,} reports",
    )
    selection = hv.streams.Selection1D(source=points)
    mmsi = frame["mmsi"].to_numpy()
    kind = frame["type"].to_numpy()

    def selected(index):
        if not index:
            return pn.pane.Markdown("Lasso a lane or a harbour to select whole tracks.")
        rows = np.asarray(index)
        table = pd.DataFrame({"mmsi": mmsi[rows], "type": kind[rows]}).drop_duplicates("mmsi")
        counts = table["type"].value_counts().reindex(TYPES, fill_value=0)
        summary = ", ".join(f"{n} {k.lower()}" for k, n in counts.items() if n)
        return pn.Column(
            pn.pane.Markdown(f"**{len(table):,} ships** ({summary}), {rows.size:,} reports"),
            pn.widgets.Tabulator(table.sort_values("mmsi"), height=520, show_index=False, disabled=True),
        )

    side = pn.bind(selected, selection.param.index)
    return pn.Row(
        pn.pane.HoloViews(overlay, sizing_mode="stretch_both"), pn.Column(side, width=320), sizing_mode="stretch_both"
    )


if __name__.startswith("bokeh_app"):
    make_plot(int(os.environ.get("DS_SHIPS", 3000)), int(os.environ.get("DS_SHIP_REPORTS", 1000))).servable()
