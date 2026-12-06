"""Bytes of census predominance frames on the wire: the current 3 x u32 planes against byte planes.

    CENSUS_DATA=~/data/census/npy CENSUS_BACKEND=cpu \
        python benchmarks/summary_packing.py [--out packing.json]

Asks the census service (examples/bokeh/census_hybrid) for predominance summaries of views from
the whole US down to a few blocks of Manhattan, at the frame sizes max_server_pixels allows for
1500x900 and 3840x2160 at pixel ratio 2, and encodes each frame's planes as:

- ``u32x3``: what the service sends, totals, totals minus the largest count and the dominant
  category as u32, byte-shuffled and deflated.
- ``exact``: the same three values in the narrowest type that holds them (u8 category, u16 or
  u32 counts), byte-shuffled and deflated. Decodes to the same planes.
- ``purity_u8``: u8 dominant category, u8 purity (largest count over total, rounded to 255
  levels) and the totals as u16 or u32. Shading is then exact to within one purity level.
"""

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "examples" / "bokeh" / "census_hybrid")
)
from census_data import dataset  # noqa: E402
from datashader_bokeh.renderer import capped_frame_size, frame_bytes_per_pixel  # noqa: E402
from datashader_bokeh.wire import HEADER, decode_aggregate  # noqa: E402

MANHATTAN = (-8_236_000.0, 4_975_000.0)
# Half the width of each view in metres, from the whole US to a few blocks.
VIEWS = {
    "us": None,
    "state": 600_000,
    "metro": 60_000,
    "city": 12_000,
    "neighbourhood": 3_000,
    "blocks": 600,
}
SCREENS = {"1500x900": (3000, 1800), "3840x2160": (7680, 4320)}


def deflate(planes):
    body = b"".join(
        np.frombuffer(p.tobytes(), np.uint8).reshape(-1, p.itemsize).T.tobytes() for p in planes
    )
    return len(zlib.compress(body, 1))


def narrow(a):
    return a.astype(np.uint16) if a.max(initial=0) < 2**16 else a.astype(np.uint32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ds = dataset()
    x0, x1, y0, y1 = ds.bounds
    rows = []
    for screen, (dw, dh) in SCREENS.items():
        w, h = capped_frame_size(
            dw, dh, 4_000_000, 64 * 2**20, frame_bytes_per_pixel("count_cat", 5, "predominance")
        )
        for name, half in VIEWS.items():
            if half is None:
                xr, yr = [x0, x1], [y0, y1]
            else:
                cx, cy = MANHATTAN
                xr, yr = [cx - half, cx + half], [cy - half * h / w, cy + half * h / w]
            req = {
                "id": 1,
                "x_range": xr,
                "y_range": yr,
                "width": w,
                "height": h,
                "reduction": "count_cat",
                "column": "race",
                "summary": "predominance",
            }
            t0 = time.perf_counter()
            buf = ds.service.handle(req)
            ms = (time.perf_counter() - t0) * 1000
            header, planes = decode_aggregate(buf)
            assert header["agg"] == "predominance", header["agg"]
            total, outside, dominant = planes
            largest = total - outside
            purity = np.where(total > 0, np.rint(255 * largest / np.maximum(total, 1)), 0).astype(
                np.uint8
            )
            row = {
                "screen": screen,
                "view": name,
                "size": [w, h],
                "nonempty": round(float((total > 0).mean()), 3),
                "max_total": int(total.max()),
                "u32x3": len(buf) - HEADER.size,
                "exact": deflate([narrow(total), narrow(outside), dominant.astype(np.uint8)]),
                "purity_u8": deflate([narrow(total), purity, dominant.astype(np.uint8)]),
                "raw_u32x3": int(planes.nbytes),
                "handle_ms": round(ms, 1),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
