"""Writes tests/fixtures/aggregate-wire: small aggregates encoded with datashader_rs and a
manifest with their decoded values, read by the Rust, Python and JS round-trip tests.

Run with `pixi run -e rust python scripts/gen_aggregate_wire_fixtures.py` after changing
the format; the encoder is deterministic, so unchanged code rewrites identical files.
"""

import json
import math
from pathlib import Path

import numpy as np
from datashader_rs import color_sum, encode_aggregate, summary

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "aggregate-wire"
NAN = float("nan")


def cases():
    rng = np.random.default_rng(7)
    counts = rng.poisson(2.0, (4, 5)).astype(np.uint32)
    counts[0, :2] = 0
    yield "count", counts, "count", {}
    cat = rng.poisson(1.0, (3, 4, 3)).astype(np.uint32)
    yield "count_cat", cat, "count_cat", {}
    yield "count_cat_delta", cat, "count_cat", {"filters": 1}
    wrap = np.array([[0, 4294967295, 1], [4294967294, 0, 7]], dtype=np.uint32)
    yield "count_wrapping_delta", wrap, "count", {"level": 9, "filters": 3}
    mean = np.round(rng.normal(size=(4, 5)), 6)
    mean[mean < -0.5] = NAN
    yield "mean_f64", mean, "mean", {}
    s = np.array([[0.5, -1.25, NAN], [3.0, NAN, 1e30]], dtype=np.float32)
    yield "sum_f32_raw", s, "sum", {"codec": "none", "filters": 0}
    yield "max_empty_shuffle_raw", np.full((2, 2), NAN), "max", {"codec": "none", "filters": 2}
    mn = np.array([[-0.0, 2.5, -3.75]], dtype=np.float64)
    yield "min_f64_no_filters", mn, "min", {"filters": 0, "level": 6}
    yield "predominance", summary(cat, "predominance"), "predominance", {"ncat": 3}
    yield "entropy_count", summary(cat, "entropy"), "entropy_count", {"ncat": 3}
    key = [(228, 26, 28), (55, 126, 184), (77, 175, 74)]
    yield "color_sum", color_sum(cat, key), "color_sum", {"ncat": 3}


def jsonable(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (name, agg, reduction, opts) in enumerate(cases()):
        x_range, y_range = (-1.5 * (i + 1), 2.25), (10.0, 10.0 + i + 0.5)
        data = encode_aggregate(agg, reduction, x_range, y_range, id=1000 + i, **opts)
        (OUT / f"{name}.dsag").write_bytes(data)
        flat = agg.ravel()
        if reduction in ("predominance", "entropy_count", "color_sum"):
            totals = agg[0]
            nonempty = totals[totals > 0].astype(np.float64)
        elif agg.dtype == np.uint32:
            totals = agg.reshape(agg.shape[0], agg.shape[1], -1).sum(axis=2, dtype=np.uint64)
            nonempty = totals[totals > 0].astype(np.float64)
        else:
            nonempty = flat[~np.isnan(flat)].astype(np.float64)
        span = [float(nonempty.min()), float(nonempty.max())] if nonempty.size else [NAN, NAN]
        manifest.append(
            {
                "name": name,
                "file": f"{name}.dsag",
                "reduction": reduction,
                "dtype": str(agg.dtype),
                "shape": list(agg.shape),
                "id": 1000 + i,
                "x_range": list(x_range),
                "y_range": list(y_range),
                "values": [jsonable(v) for v in flat.tolist()],
                # -0.0 does not survive JSON in every reader; its bit pattern is checked too.
                "signbit": [bool(b) for b in np.signbit(flat)] if agg.dtype != np.uint32 else None,
                "span": [jsonable(v) for v in span],
                "options": opts,
            }
        )
    lines = ",\n".join(" " + json.dumps(entry) for entry in manifest)
    (OUT / "manifest.json").write_text("[\n" + lines + "\n]\n")


if __name__ == "__main__":
    main()
