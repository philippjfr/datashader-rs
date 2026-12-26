"""Generates the shared raster parity fixtures using conda-forge datashader.

Run from the repository root:

    pixi run -e rust python tests/fixtures/parity/raster/generate.py          # rewrite
    pixi run -e rust python tests/fixtures/parity/raster/generate.py --check  # verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import datashader as ds
import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent

DTYPES = {"float32": "<f4", "float64": "<f8"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_le_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=DTYPES[arr.dtype.name]).tobytes()


def _make_datasets() -> dict[str, dict]:
    rng = np.random.default_rng(2026)

    # Multiples of 1/8 so integer-scale reductions have clean binary representations.
    smooth64 = (rng.integers(-32, 64, size=(24, 32)) / 8.0).astype(np.float64)
    smooth64[0, 0] = np.nan
    smooth64[4:7, 6:9] = np.nan
    smooth64[19, 27] = np.nan

    smooth32 = smooth64.astype(np.float32)

    discrete32 = rng.integers(0, 6, size=(24, 32)).astype(np.float32)
    discrete32[4:7, 6:9] = np.nan

    desc_y64 = smooth64[::-1].copy()
    desc_xy32 = smooth32[::-1, ::-1].copy()

    nodata32 = (rng.integers(1, 32, size=(16, 16)) / 4.0).astype(np.float32)
    nodata32[0:4, 0:4] = -999.0
    nodata32[7, 9] = -999.0
    nodata32[11, 3] = np.nan

    # Large magnitudes, where rounding the interpolation differences to float32 matters.
    big32 = rng.normal(1.0e4, 5.0e3, size=(24, 32)).astype(np.float32)
    big32[3, 5] = np.nan
    big32[15:17, 20:23] = np.nan

    return {
        "big_f32": {
            "data": big32,
            "src_x_range": [-100.0, 220.0],
            "src_y_range": [50.0, 290.0],
        },
        "smooth_f64": {
            "data": smooth64,
            "src_x_range": [0.0, 32.0],
            "src_y_range": [0.0, 24.0],
        },
        "smooth_f32": {
            "data": smooth32,
            "src_x_range": [0.0, 32.0],
            "src_y_range": [0.0, 24.0],
        },
        "discrete_f32": {
            "data": discrete32,
            "src_x_range": [0.0, 32.0],
            "src_y_range": [0.0, 24.0],
        },
        "desc_y_f64": {
            "data": desc_y64,
            "src_x_range": [-10.0, 22.0],
            "src_y_range": [24.0, 0.0],
        },
        "desc_xy_f32": {
            "data": desc_xy32,
            "src_x_range": [32.0, 0.0],
            "src_y_range": [24.0, 0.0],
        },
        "nodata_f32": {
            "data": nodata32,
            "src_x_range": [0.0, 16.0],
            "src_y_range": [0.0, 16.0],
        },
    }


def _to_dataarray(arr: np.ndarray, src_x_range, src_y_range) -> xr.DataArray:
    h, w = arr.shape
    dx = (src_x_range[1] - src_x_range[0]) / w
    dy = (src_y_range[1] - src_y_range[0]) / h
    xs = src_x_range[0] + (np.arange(w) + 0.5) * dx
    ys = src_y_range[0] + (np.arange(h) + 0.5) * dy
    return xr.DataArray(arr, dims=["y", "x"], coords={"y": ys, "x": xs})


_DEFAULT_RANGES = {
    "big_f32": ([-100.0, 220.0], [50.0, 290.0]),
    "desc_y_f64": ([-10.0, 22.0], [0.0, 24.0]),
    "nodata_f32": ([0.0, 16.0], [0.0, 16.0]),
}


def _case(
    id: str,
    dataset: str,
    width: int,
    height: int,
    agg: str = "mean",
    *,
    interpolate: str = "linear",
    nodata: float | None = None,
    x_range: list[float] | None = None,
    y_range: list[float] | None = None,
) -> dict:
    dx, dy = _DEFAULT_RANGES.get(dataset, ([0.0, 32.0], [0.0, 24.0]))
    return {
        "id": id,
        "dataset": dataset,
        "width": width,
        "height": height,
        "x_range": dx if x_range is None else x_range,
        "y_range": dy if y_range is None else y_range,
        "agg": agg,
        "interpolate": interpolate,
        "nodata": nodata,
        "tol": 0.0,
    }


CASES = [
    # Downsample integer scale (2x): all 8 methods
    *[
        _case(f"{ds_name}_down_int_{agg}", ds_name, 16, 12, agg)
        for ds_name, aggs in (
            ("smooth_f64", ("mean", "min", "max", "first", "last")),
            ("smooth_f32", ("mean", "min", "max", "first", "last", "var", "std")),
        )
        for agg in aggs
    ],
    _case("discrete_f32_down_int_mode", "discrete_f32", 16, 12, "mode"),
    # Fractional downsample
    *[
        _case(f"{ds_name}_down_frac_{agg}", ds_name, 13, 11, agg)
        for ds_name, aggs in (
            ("smooth_f64", ("mean", "min", "max", "first", "last")),
            ("smooth_f32", ("mean", "var", "std")),
        )
        for agg in aggs
    ],
    # Upsample integer & fractional (nearest and linear)
    _case("smooth_f64_up_int_nearest", "smooth_f64", 64, 48, interpolate="nearest"),
    _case("smooth_f64_up_int_linear", "smooth_f64", 64, 48),
    _case("smooth_f32_up_frac_nearest", "smooth_f32", 51, 37, interpolate="nearest"),
    _case("smooth_f32_up_frac_linear", "smooth_f32", 51, 37),
    # 1:1 copy
    _case("smooth_f64_1to1", "smooth_f64", 32, 24),
    # Mixed-axis (downsample one axis, upsample the other)
    _case("smooth_f64_mixed_dx_uy", "smooth_f64", 13, 37),
    _case("smooth_f64_mixed_ux_dy", "smooth_f64", 51, 11, "max", interpolate="nearest"),
    # Partial overlaps and interior zoom
    _case("smooth_f64_partial_left_bottom", "smooth_f64", 20, 18, x_range=[-8.0, 20.0], y_range=[-6.0, 18.0]),
    _case("smooth_f32_partial_all_sides", "smooth_f32", 24, 20, x_range=[-8.0, 40.0], y_range=[-6.0, 30.0]),
    _case("smooth_f64_zoom_in", "smooth_f64", 25, 19, x_range=[6.0, 22.0], y_range=[4.0, 16.0]),
    # Descending axes
    _case("desc_y_f64_down_frac", "desc_y_f64", 13, 11),
    _case("desc_y_f64_partial", "desc_y_f64", 20, 16, "min", x_range=[-16.0, 16.0], y_range=[-4.0, 28.0]),
    _case("desc_xy_f32_up_linear", "desc_xy_f32", 45, 33),
    # float64 var/std: datashader computes them on the float32-cast window
    *[
        _case(f"smooth_f64_down_{scale}_{agg}", "smooth_f64", w, h, agg)
        for scale, w, h in (("int", 16, 12), ("frac", 13, 11))
        for agg in ("var", "std")
    ],
    # float32 mixed-axis
    _case("smooth_f32_mixed_dx_uy", "smooth_f32", 13, 37),
    _case("smooth_f32_mixed_ux_dy", "smooth_f32", 51, 11, "last"),
    # Large magnitudes
    _case("big_f32_up_frac_linear", "big_f32", 51, 37),
    _case("big_f32_down_frac_std", "big_f32", 13, 11, "std"),
    _case("big_f32_mixed_dx_uy", "big_f32", 13, 37),
    # Descending x with partial overlap
    _case("desc_xy_f32_partial", "desc_xy_f32", 20, 18, "max", x_range=[-8.0, 20.0], y_range=[6.0, 30.0]),
    # Nodata with upsampling
    _case("nodata_f32_up_linear", "nodata_f32", 37, 29, nodata=-999.0),
    _case(
        "nodata_f32_up_nearest",
        "nodata_f32",
        37,
        29,
        interpolate="nearest",
        nodata=-999.0,
        x_range=[-2.0, 16.0],
        y_range=[0.0, 18.0],
    ),
    # Nodata masking (output empty/outside cells normalized to NaN)
    _case("nodata_f32_down_mean", "nodata_f32", 8, 8, nodata=-999.0),
    _case(
        "nodata_f32_partial_max", "nodata_f32", 12, 10, "max", nodata=-999.0, x_range=[-4.0, 16.0], y_range=[0.0, 20.0]
    ),
]


def _compute_expected(ds_entry: dict, case: dict) -> np.ndarray:
    da = _to_dataarray(ds_entry["data"], ds_entry["src_x_range"], ds_entry["src_y_range"])
    cvs = ds.Canvas(
        plot_width=case["width"],
        plot_height=case["height"],
        x_range=tuple(case["x_range"]),
        y_range=tuple(case["y_range"]),
    )
    out = cvs.raster(
        da,
        agg=case["agg"],
        interpolate=case["interpolate"],
        nan_value=case["nodata"],
    ).values
    if case["nodata"] is not None:
        # datashader writes nan_value into empty/padded cells; datashader-core writes NaN.
        out = np.where(out == np.asarray(case["nodata"], dtype=out.dtype), np.nan, out)
    return out


def build(check: bool) -> int:
    data_dir = HERE / "data"
    exp_dir = HERE / "expected"
    if not check:
        data_dir.mkdir(parents=True, exist_ok=True)
        exp_dir.mkdir(parents=True, exist_ok=True)

    datasets_raw = _make_datasets()
    manifest_datasets: dict[str, dict] = {}
    manifest_cases: list[dict] = []
    diffs = 0

    for name, entry in datasets_raw.items():
        rel = f"data/{name}.bin"
        path = HERE / rel
        if check:
            raw_bytes = path.read_bytes()
            arr = np.frombuffer(raw_bytes, dtype=DTYPES[entry["data"].dtype.name]).reshape(entry["data"].shape)
            entry = {**entry, "data": arr}
            datasets_raw[name] = entry
        else:
            raw_bytes = _to_le_bytes(entry["data"])
            path.write_bytes(raw_bytes)
        manifest_datasets[name] = {
            "file": rel,
            "dtype": entry["data"].dtype.name,
            "shape": list(entry["data"].shape),
            "src_x_range": entry["src_x_range"],
            "src_y_range": entry["src_y_range"],
            "sha256": _sha256(raw_bytes),
        }

    for case in CASES:
        out = _compute_expected(datasets_raw[case["dataset"]], case)
        rel = f"expected/{case['id']}.bin"
        path = HERE / rel
        out_bytes = _to_le_bytes(out)
        if check:
            existing = path.read_bytes()
            if existing != out_bytes:
                print(f"MISMATCH: {rel}", file=sys.stderr)
                diffs += 1
        else:
            path.write_bytes(out_bytes)
        manifest_cases.append(
            {
                **case,
                "expected": {
                    "file": rel,
                    "dtype": out.dtype.name,
                    "shape": list(out.shape),
                    "sha256": _sha256(out_bytes),
                },
            }
        )

    manifest = {
        "datashader_version": ds.__version__,
        "datasets": manifest_datasets,
        "cases": manifest_cases,
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    manifest_path = HERE / "manifest.json"
    if check:
        existing_manifest = json.loads(manifest_path.read_text())
        if existing_manifest["datasets"] != manifest["datasets"] or existing_manifest["cases"] != manifest["cases"]:
            print("MISMATCH: manifest.json", file=sys.stderr)
            diffs += 1
    else:
        manifest_path.write_text(manifest_text)
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    diffs = build(args.check)
    if args.check:
        if diffs:
            print(f"{diffs} fixture mismatches", file=sys.stderr)
            return 1
        print(f"OK: {len(CASES)} raster fixtures match datashader {ds.__version__}")
    else:
        print(f"Wrote {len(CASES)} raster fixtures under {HERE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
