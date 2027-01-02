"""Write the GeoArrow fixtures and their expected buffers with pyarrow and shapely.

The fixtures are committed, so the readers' tests (Rust core, Python, datashader.js) need
neither. Regenerate with pyarrow >= 12 and shapely >= 2: python tests/fixtures/geoarrow/generate.py

- ``wkb.json``: WKB blobs (hex, null for a missing row) and what decoding them gives, or the
  start of the error message.
- ``crs.json``: CRS values as GeoParquet metadata or GeoArrow extension metadata hold them,
  and the coordinates each resolves to, or the start of the error message.
- ``*.arrows``: Arrow IPC streams with one GeoArrow geometry column (extension name and
  metadata on the field, as geoarrow-pyarrow and GeoPandas write them) and a ``value``
  column; ``expected.json`` holds each file's decoded geometry.

Decoded geometry is ``type`` (point, linestring, polygon, multipoint, multilinestring,
multipolygon), separate ``x`` and ``y`` (null for NaN), ``offsets`` innermost first (polygon:
rings then polygons; multipolygon: rings, polygons, then multipolygons; none for point),
``valid`` (the geometry column's validity, or null without nulls) and ``coordinates``
(cartesian, mercator or lnglat). A null WKB row decodes as an empty geometry (NaN for a point).
"""

import json
import math
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import shapely
from shapely import wkt

HERE = Path(__file__).parent

PROJJSON_4326 = {
    "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
    "type": "GeographicCRS",
    "name": "WGS 84",
    "datum_ensemble": {"name": "World Geodetic System 1984 ensemble", "ellipsoid": {"name": "WGS 84"}},
    "coordinate_system": {"subtype": "ellipsoidal", "axis": []},
    "id": {"authority": "EPSG", "code": 4326},
}
PROJJSON_CRS84 = {
    "type": "GeographicCRS",
    "name": "WGS 84 (CRS84)",
    "id": {"authority": "OGC", "code": "CRS84"},
}
PROJJSON_3857 = {"type": "ProjectedCRS", "name": "WGS 84 / Pseudo-Mercator", "id": {"authority": "EPSG", "code": 3857}}
PROJJSON_27700 = {
    "type": "ProjectedCRS",
    "name": "OSGB36 / British National Grid",
    "id": {"authority": "EPSG", "code": 27700},
}
PROJJSON_NO_ID = {"type": "ProjectedCRS", "name": "Custom Lambert"}
WKT_4326 = (
    'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],'
    'CS[ellipsoidal,2],AXIS["geodetic latitude (Lat)",north],AXIS["geodetic longitude (Lon)",east],'
    'ID["EPSG",4326]]'
)
WKT_27700 = 'PROJCRS["OSGB36 / British National Grid",BASEGEOGCRS["OSGB36"],ID["EPSG",27700]]'
# A projected CRS with no ID of its own: the ID of its base CRS does not identify it.
WKT_CUSTOM = (
    'PROJCRS["Custom grid",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",'
    'ELLIPSOID["WGS 84",6378137,298.257223563]],ID["EPSG",4326]],'
    'CONVERSION["Custom",METHOD["Transverse Mercator",ID["EPSG",9807]]],CS[Cartesian,2],'
    'AXIS["easting",east],AXIS["northing",north],LENGTHUNIT["metre",1]]'
)
WKT_NO_ID = (
    'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],CS[ellipsoidal,2]]'
)
WKT1_4326 = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
)

CRS_CASES = [
    # GeoParquet: a missing crs is OGC:CRS84, null is unknown.
    {"source": "geoparquet", "expected": "lnglat"},
    {"source": "geoparquet", "crs": None, "expected": "cartesian"},
    {"source": "geoparquet", "crs": PROJJSON_4326, "expected": "lnglat"},
    {"source": "geoparquet", "crs": PROJJSON_CRS84, "expected": "lnglat"},
    {"source": "geoparquet", "crs": PROJJSON_3857, "expected": "mercator"},
    {"source": "geoparquet", "crs": PROJJSON_27700, "expected": {"error": "unsupported CRS EPSG:27700"}},
    {"source": "geoparquet", "crs": PROJJSON_NO_ID, "expected": {"error": "unsupported CRS Custom Lambert"}},
    # GeoArrow: a missing crs is unknown; strings may be authority codes, SRIDs or WKT2.
    {"source": "geoarrow", "expected": "cartesian"},
    {"source": "geoarrow", "crs": None, "expected": "cartesian"},
    {"source": "geoarrow", "crs": PROJJSON_4326, "expected": "lnglat"},
    {"source": "geoarrow", "crs": "EPSG:4326", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "epsg:4326", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "OGC:CRS84", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "urn:ogc:def:crs:OGC:1.3:CRS84", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "urn:ogc:def:crs:EPSG::4326", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "EPSG:3857", "expected": "mercator"},
    {"source": "geoarrow", "crs": "ESRI:102100", "expected": "mercator"},
    {"source": "geoarrow", "crs": "4326", "crs_type": "srid", "expected": "lnglat"},
    {"source": "geoarrow", "crs": WKT_4326, "crs_type": "wkt2:2019", "expected": "lnglat"},
    {
        "source": "geoarrow",
        "crs": WKT_27700,
        "crs_type": "wkt2:2019",
        "expected": {"error": "unsupported CRS EPSG:27700"},
    },
    {"source": "geoarrow", "crs": "EPSG:27700", "expected": {"error": "unsupported CRS EPSG:27700"}},
    {
        "source": "geoarrow",
        "crs": WKT_CUSTOM,
        "crs_type": "wkt2:2019",
        "expected": {"error": "unsupported CRS Custom grid"},
    },
    {"source": "geoarrow", "crs": WKT_NO_ID, "crs_type": "wkt2:2019", "expected": {"error": "unsupported CRS WGS 84"}},
    {"source": "geoarrow", "crs": WKT1_4326, "expected": "lnglat"},
    {"source": "geoarrow", "crs": "EPSG:3785", "expected": "mercator"},
    {"source": "geoarrow", "crs": "OGC:84", "expected": "lnglat"},
    {"source": "geoarrow", "crs": "CRS:84", "expected": "lnglat"},
    {"source": "geoarrow", "crs": '{"id": {"authority": "EPSG", "code": 3857}}', "expected": "mercator"},
    {"source": "geoarrow", "crs": "", "expected": "cartesian"},
    # Digits are an EPSG code only when crs_type says so.
    {"source": "geoarrow", "crs": "4326", "expected": {"error": "unsupported CRS 4326"}},
    {"source": "geoarrow", "crs": 4326, "crs_type": "srid", "expected": "lnglat"},
    {"source": "geoarrow", "crs": 4326, "expected": {"error": "unsupported CRS 4326"}},
]


def num(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def hexes(geoms, byte_order=1, **kw):
    return [None if g is None else shapely.to_wkb(g, byte_order=byte_order, **kw).hex() for g in geoms]


def g(*texts):
    return [None if t is None else wkt.loads(t) for t in texts]


def decoded(kind, xy, offsets, valid=None, coordinates="cartesian"):
    return {
        "type": kind,
        "x": [num(float(p[0])) for p in xy],
        "y": [num(float(p[1])) for p in xy],
        "offsets": [[int(o) for o in level] for level in offsets],
        "valid": valid,
    }


def mixed_endian(geoms):
    """Alternate byte orders row by row, and inside multi geometries part by part."""
    out = []
    for i, geom in enumerate(geoms):
        if geom is None:
            out.append(None)
            continue
        order = i % 2
        if shapely.get_type_id(geom) in (4, 5, 6) and not geom.is_empty:
            parts = list(geom.geoms)
            code = {4: 4, 5: 5, 6: 6}[shapely.get_type_id(geom)]
            blob = struct.pack("<BI" if order else ">BI", order, code) + struct.pack(
                "<I" if order else ">I", len(parts)
            )
            for j, p in enumerate(parts):
                blob += shapely.to_wkb(p, byte_order=(order + j + 1) % 2)
            out.append(blob.hex())
        else:
            out.append(shapely.to_wkb(geom, byte_order=order).hex())
    return out


def wkb_cases():
    cases = []

    def case(name, blobs, expected):
        cases.append({"name": name, "wkb": blobs, "expected": expected})

    pts = g("POINT (1 2)", "POINT (-3.5 4.25)", None, "POINT EMPTY", "POINT (1e300 -0.0)")
    nan = float("nan")
    xy = [(1, 2), (-3.5, 4.25), (nan, nan), (nan, nan), (1e300, -0.0)]
    valid = [True, True, False, True, True]
    case("points little endian", hexes(pts, 1), decoded("point", xy, [], valid))
    case("points big endian", hexes(pts, 0), decoded("point", xy, [], valid))
    case(
        "points z dropped",
        hexes(g("POINT Z (1 2 3)", "POINT Z (4 5 6)"), 1, output_dimension=3),
        decoded("point", [(1, 2), (4, 5)], []),
    )
    case(
        "points ewkb with srid",
        hexes(
            [shapely.set_srid(p, 4326) for p in g("POINT Z (1 2 3)", "POINT (7 8)")],
            0,
            include_srid=True,
            output_dimension=3,
        ),
        decoded("point", [(1, 2), (7, 8)], []),
    )
    # ISO M and ZM codes, written by hand (shapely writes no M before 2.1).
    iso_m = struct.pack("<BI3d", 1, 2001, 1.0, 2.0, 9.0).hex()
    iso_zm = struct.pack(">BI4d", 0, 3001, 3.0, 4.0, 9.0, 9.0).hex()
    case("points iso m and zm", [iso_m, iso_zm], decoded("point", [(1, 2), (3, 4)], []))

    mp = g("MULTIPOINT ((0 0), (1 1))", "POINT (5 5)", "MULTIPOINT EMPTY", None, "POINT EMPTY")
    case(
        "points promoted to multipoints",
        mixed_endian(mp),
        decoded("multipoint", [(0, 0), (1, 1), (5, 5)], [[0, 2, 3, 3, 3, 3]], [True, True, True, False, True]),
    )

    ls = g("LINESTRING (0 0, 1 1, 2 0)", "LINESTRING EMPTY", None, "LINESTRING (5 5, 6 6)")
    case(
        "linestrings",
        hexes(ls, 0),
        decoded("linestring", [(0, 0), (1, 1), (2, 0), (5, 5), (6, 6)], [[0, 3, 3, 3, 5]], [True, True, False, True]),
    )
    mls = g("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3, 4 4))", "LINESTRING (9 9, 8 8)", "MULTILINESTRING EMPTY")
    case(
        "linestrings promoted to multilinestrings",
        mixed_endian(mls),
        decoded(
            "multilinestring",
            [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (9, 9), (8, 8)],
            [[0, 2, 5, 7], [0, 2, 3, 3]],
        ),
    )
    poly = g(
        "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 1 1))",
        "POLYGON EMPTY",
        None,
        "POLYGON ((10 10, 11 10, 10 11, 10 10))",
    )
    case(
        "polygons",
        hexes(poly, 1),
        decoded(
            "polygon",
            [
                (0, 0),
                (4, 0),
                (4, 4),
                (0, 4),
                (0, 0),
                (1, 1),
                (1, 2),
                (2, 2),
                (1, 1),
                (10, 10),
                (11, 10),
                (10, 11),
                (10, 10),
            ],
            [[0, 5, 9, 13], [0, 2, 2, 2, 3]],
            [True, True, False, True],
        ),
    )
    mpoly = g(
        "MULTIPOLYGON (((0 0, 1 0, 0 1, 0 0)), ((5 5, 6 5, 5 6, 5 5), (5.1 5.1, 5.2 5.1, 5.1 5.2, 5.1 5.1)))",
        "POLYGON ((10 10, 11 10, 10 11, 10 10))",
        "MULTIPOLYGON EMPTY",
    )
    case(
        "polygons promoted to multipolygons",
        mixed_endian(mpoly),
        decoded(
            "multipolygon",
            [
                (0, 0),
                (1, 0),
                (0, 1),
                (0, 0),
                (5, 5),
                (6, 5),
                (5, 6),
                (5, 5),
                (5.1, 5.1),
                (5.2, 5.1),
                (5.1, 5.2),
                (5.1, 5.1),
                (10, 10),
                (11, 10),
                (10, 11),
                (10, 10),
            ],
            [[0, 4, 8, 12, 16], [0, 1, 3, 4], [0, 2, 3, 3]],
        ),
    )
    # An empty single linestring or polygon in a multi column is an empty multi, no part.
    case(
        "empty linestring in a multilinestring column",
        hexes(g("LINESTRING EMPTY", "MULTILINESTRING ((0 0, 1 1))")),
        decoded("multilinestring", [(0, 0), (1, 1)], [[0, 2], [0, 0, 1]]),
    )
    case(
        "empty polygon in a multipolygon column",
        hexes(g("POLYGON EMPTY", "MULTIPOLYGON (((0 0, 1 0, 0 1, 0 0)))"), 0),
        decoded("multipolygon", [(0, 0), (1, 0), (0, 1), (0, 0)], [[0, 4], [0, 1], [0, 0, 1]]),
    )
    # EWKB's Z flag and ISO's Z code on one point: still three ordinates.
    both_z = struct.pack("<BI3d", 1, 0x80000000 | 1001, 1.0, 2.0, 3.0).hex()
    case("point with ewkb and iso z", [both_z], decoded("point", [(1, 2)], []))
    case("truncated point z", [struct.pack("<BI2d", 1, 1001, 1.0, 2.0).hex()], {"error": "truncated WKB"})
    case(
        "all null",
        [None, None],
        {"type": "point", "x": [None, None], "y": [None, None], "offsets": [], "valid": [False, False]},
    )
    case("no rows", [], {"type": "point", "x": [], "y": [], "offsets": [], "valid": None})
    case("points and lines", hexes(g("POINT (0 0)", "LINESTRING (0 0, 1 1)")), {"error": "mixed geometry types"})
    case(
        "geometry collection", hexes(g("GEOMETRYCOLLECTION (POINT (0 0))")), {"error": "unsupported WKB geometry type"}
    )
    case("truncated", [hexes(g("LINESTRING (0 0, 1 1)"))[0][:-8]], {"error": "truncated WKB"})
    case("bad byte order", ["02" + hexes(g("POINT (0 0)"))[0][2:]], {"error": "invalid WKB byte order"})
    return cases


def geo_field(name, storage_type, ext, crs="absent", nullable=True):
    meta = {} if crs == "absent" else {"crs": crs}
    return pa.field(
        name,
        storage_type,
        nullable=nullable,
        metadata={"ARROW:extension:name": ext, "ARROW:extension:metadata": json.dumps(meta)},
    )


COORD_STRUCT = pa.struct([pa.field("x", pa.float64(), nullable=False), pa.field("y", pa.float64(), nullable=False)])
COORD_INTERLEAVED = pa.list_(pa.field("xy", pa.float64(), nullable=False), 2)


def coords(xy, interleaved):
    flat = [float(v) for p in xy for v in p]
    if interleaved:
        return pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float64()), type=COORD_INTERLEAVED)
    return pa.StructArray.from_arrays(
        [pa.array(flat[0::2], pa.float64()), pa.array(flat[1::2], pa.float64())], fields=list(COORD_STRUCT)
    )


def nest(child, offsets, mask=None, large=False):
    """List levels over ``child`` from offsets innermost first; ``mask`` nulls the outer level."""
    arr = child
    for i, o in enumerate(offsets):
        outer = i == len(offsets) - 1
        cls = pa.LargeListArray if large else pa.ListArray
        kw = {"mask": pa.array(mask)} if outer and mask is not None else {}
        arr = cls.from_arrays(pa.array(o, pa.int64() if large else pa.int32()), arr, **kw)
    return arr


def ipc_cases():
    nan = float("nan")
    files = {}

    def add(file, batches, field, expected_geom, coordinates):
        values = [pa.array([float(i) * 0.5 for i in range(len(b))], pa.float64()) for b in batches]
        schema = pa.schema([field, pa.field("value", pa.float64())])
        with ipc.new_stream(HERE / file, schema) as w:
            for b, v in zip(batches, values, strict=True):
                w.write_batch(
                    pa.RecordBatch.from_arrays([b.cast(field.type) if b.type != field.type else b, v], schema=schema)
                )
        files[file] = {**expected_geom, "coordinates": coordinates, "column": field.name}

    xy = [(13.4, 52.5), (-74.0, 40.7), (nan, nan), (151.2, -33.9)]
    valid = [True, True, False, True]
    arr = coords(xy, False)
    arr = pa.StructArray.from_arrays(arr.flatten(), fields=list(COORD_STRUCT), mask=pa.array([not v for v in valid]))
    add(
        "point_struct.arrows",
        [arr],
        geo_field("geometry", COORD_STRUCT, "geoarrow.point", "OGC:CRS84"),
        decoded("point", xy, [], valid),
        "lnglat",
    )

    xy2 = [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]
    add(
        "point_interleaved.arrows",
        [coords(xy2, True)],
        geo_field("geom", COORD_INTERLEAVED, "geoarrow.point", PROJJSON_3857, nullable=False),
        decoded("point", xy2, []),
        "mercator",
    )

    # Two record batches: readers concatenate them.
    a, b = coords(xy2[:2], False), coords(xy2[2:], False)
    add(
        "point_chunked.arrows",
        [a, b],
        geo_field("geometry", COORD_STRUCT, "geoarrow.point"),
        decoded("point", xy2, []),
        "cartesian",
    )

    mxy = [(0, 0), (1, 1), (5, 5)]
    add(
        "multipoint.arrows",
        [nest(coords(mxy, False), [[0, 2, 3, 3]])],
        geo_field("geometry", pa.list_(pa.field("points", COORD_STRUCT, nullable=False)), "geoarrow.multipoint"),
        decoded("multipoint", mxy, [[0, 2, 3, 3]]),
        "cartesian",
    )

    lxy = [(0, 0), (1, 1), (2, 0), (9, 9), (5, 5), (6, 6)]
    # The null row's span is not empty: readers must use the validity, not the offsets.
    add(
        "linestring.arrows",
        [nest(coords(lxy, True), [[0, 3, 4, 6]], mask=[False, True, False])],
        geo_field(
            "geometry",
            pa.list_(pa.field("vertices", COORD_INTERLEAVED, nullable=False)),
            "geoarrow.linestring",
            "EPSG:4326",
        ),
        decoded("linestring", lxy, [[0, 3, 4, 6]], [True, False, True]),
        "lnglat",
    )

    mlxy = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (9, 9), (8, 8)]
    add(
        "multilinestring.arrows",
        [nest(coords(mlxy, False), [[0, 2, 5, 7], [0, 2, 3]], large=True)],
        geo_field(
            "geometry",
            pa.large_list(
                pa.field(
                    "linestrings", pa.large_list(pa.field("vertices", COORD_STRUCT, nullable=False)), nullable=False
                )
            ),
            "geoarrow.multilinestring",
        ),
        decoded("multilinestring", mlxy, [[0, 2, 5, 7], [0, 2, 3]]),
        "cartesian",
    )

    pxy = [
        (0, 0),
        (4, 0),
        (4, 4),
        (0, 4),
        (0, 0),
        (1, 1),
        (1, 2),
        (2, 2),
        (1, 1),
        (10, 10),
        (11, 10),
        (10, 11),
        (10, 10),
    ]
    poly_type = pa.list_(
        pa.field("rings", pa.list_(pa.field("vertices", COORD_STRUCT, nullable=False)), nullable=False)
    )
    add(
        "polygon.arrows",
        [nest(coords(pxy, False), [[0, 5, 9, 13], [0, 2, 2, 3]])],
        geo_field("geometry", poly_type, "geoarrow.polygon", PROJJSON_4326),
        decoded("polygon", pxy, [[0, 5, 9, 13], [0, 2, 2, 3]]),
        "lnglat",
    )

    # Two batches; the second's offsets start past unused coordinates and rings, which
    # readers must skip when they join the batches.
    first = nest(coords(pxy[:9], False), [[0, 5, 9], [0, 2]])
    pad = [(99, 99)] * 3 + pxy[9:]
    second = nest(coords(pad, False), [[0, 3, 7], [1, 1, 2]])
    add(
        "polygon_chunked.arrows",
        [first, second],
        geo_field("geometry", poly_type, "geoarrow.polygon", None),
        decoded("polygon", pxy, [[0, 5, 9, 13], [0, 2, 2, 3]]),
        "cartesian",
    )

    mpxy = [(0, 0), (1, 0), (0, 1), (0, 0), (5, 5), (6, 5), (5, 6), (5, 5)]
    mpoly_type = pa.list_(
        pa.field(
            "polygons",
            pa.list_(
                pa.field("rings", pa.list_(pa.field("vertices", COORD_INTERLEAVED, nullable=False)), nullable=False)
            ),
            nullable=False,
        )
    )
    add(
        "multipolygon.arrows",
        [nest(coords(mpxy, True), [[0, 4, 8], [0, 1, 2], [0, 2, 2]])],
        geo_field("geometry", mpoly_type, "geoarrow.multipolygon"),
        decoded("multipolygon", mpxy, [[0, 4, 8], [0, 1, 2], [0, 2, 2]]),
        "cartesian",
    )

    wkb_geoms = g("POINT (13.4 52.5)", None, "POINT EMPTY", "POINT (-74 40.7)")
    blobs = [None if h is None else bytes.fromhex(h) for h in mixed_endian(wkb_geoms)]
    add(
        "wkb.arrows",
        [pa.array(blobs, pa.binary())],
        geo_field("geometry", pa.binary(), "geoarrow.wkb", PROJJSON_4326),
        decoded("point", [(13.4, 52.5), (nan, nan), (nan, nan), (-74, 40.7)], [], [True, False, True, True]),
        "lnglat",
    )

    poly_blobs = [
        bytes.fromhex(h) for h in hexes(g("POLYGON ((0 0, 1 0, 0 1, 0 0))", "MULTIPOLYGON (((5 5, 6 5, 5 6, 5 5)))"), 0)
    ]
    add(
        "wkb_large.arrows",
        [pa.array(poly_blobs, pa.large_binary())],
        geo_field("geometry", pa.large_binary(), "geoarrow.wkb", "EPSG:3857", nullable=False),
        decoded(
            "multipolygon",
            [(0, 0), (1, 0), (0, 1), (0, 0), (5, 5), (6, 5), (5, 6), (5, 5)],
            [[0, 4, 8], [0, 1, 2], [0, 1, 2]],
        ),
        "mercator",
    )

    add(
        "unsupported_crs.arrows",
        [coords(xy2, False)],
        geo_field("geometry", COORD_STRUCT, "geoarrow.point", "EPSG:27700"),
        {"error": "unsupported CRS EPSG:27700"},
        None,
    )
    return files


def main():
    (HERE / "wkb.json").write_text(json.dumps({"cases": wkb_cases()}, indent=1) + "\n")
    (HERE / "crs.json").write_text(json.dumps({"cases": CRS_CASES}, indent=1) + "\n")
    expected = {"pyarrow": pa.__version__, "files": ipc_cases()}
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
