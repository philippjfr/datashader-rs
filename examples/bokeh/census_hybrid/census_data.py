"""The census columns and their aggregation service, loaded once per server process."""

import functools
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from datashader_rs.server import AggregationService

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.progressive import quantize

HERE = Path(__file__).parent
DATA = Path(os.environ.get("CENSUS_DATA", Path.home() / "data" / "census" / "npy")).expanduser()
INDEX_ROWS = int(os.environ.get("CENSUS_INDEX_ROWS", 3_000_000))
LABELS = {"w": "White", "b": "Black", "a": "Asian", "h": "Hispanic", "o": "Other"}
COLORS = {"w": "#00c8ff", "b": "#4cff4c", "a": "#ff3c3c", "h": "#ff4cff", "o": "#ffe44c"}


def gpu_backend():
    wanted = os.environ.get("CENSUS_BACKEND")
    if wanted == "cpu":
        return "cpu"
    try:
        import datashader_rs.gpu as gpu
    except ImportError:
        gpu = None
    if gpu is None or not gpu.is_available():
        if wanted == "gpu":
            raise RuntimeError("CENSUS_BACKEND=gpu but no GPU backend is available")
        return "cpu"
    # 306.7M float32 offsets and int32 codes take 3.7 GB on the device.
    gpu.memory_limit(max(gpu.memory_limit(), int(os.environ.get("CENSUS_GPU_BYTES", 8 << 30))))
    return "gpu"


def spatial_order(path):
    """``"hilbert"`` when prepare.py sorted the columns along a Hilbert curve, else ``"grid"``."""
    order = path / "ORDER"
    return "hilbert" if path.is_dir() and order.exists() and order.read_text().strip() == "hilbert" else "grid"


def load(path):
    """x, y and race codes, and the race of each code."""
    if path.is_dir():
        names = (path / "race_names.txt").read_text().split()
        return {k: np.load(path / f"{k}.npy") for k in ("x", "y", "race")}, names
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["easting", "northing", "race"])
    race = table["race"].combine_chunks().dictionary_encode()
    data = {
        "x": table["easting"].to_numpy().astype(np.float32, copy=False),
        "y": table["northing"].to_numpy().astype(np.float32, copy=False),
        "race": race.indices.to_numpy(zero_copy_only=False).astype(np.int8),
    }
    return data, [str(v) for v in race.dictionary.to_pylist()]


@functools.cache
def dataset():
    """Loaded and indexed once per server process, shared by every session."""
    t0 = time.perf_counter()
    raw, codes = load(DATA)
    t1 = time.perf_counter()
    names = [LABELS.get(c, c) for c in codes]
    probe = DatashaderRenderer(x="x", y="y", category="race", categories=names, agg="count_cat")
    columns, _ = quantize(probe, raw)
    del raw
    x, y = columns["x"], columns["y"]
    bounds = (float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmin(y)), float(np.nanmax(y)))
    origin = (bounds[0], bounds[2])
    backend = gpu_backend()
    service = AggregationService(
        columns["x"],
        columns["y"],
        # Codes as they are: the kernels skip codes outside the categories.
        {"race": SimpleNamespace(codes=columns["race"], categories=names)},
        backend=backend,
        origin=origin,
        index_share=min(1.0, INDEX_ROWS / len(columns["x"])),
        spatial_index=spatial_order(DATA),
    )
    t2 = time.perf_counter()
    service.index  # noqa: B018  (built now rather than on the first zoomed-in frame)
    t3 = time.perf_counter()
    if backend == "gpu":
        # Uploads the columns now rather than on the first session's first frame.
        b = bounds
        service.index_share = 0.0
        service.aggregate(
            {"x_range": b[:2], "y_range": b[2:], "width": 1, "height": 1, "reduction": "count_cat", "column": "race"}
        )
        service.index_share = min(1.0, INDEX_ROWS / len(x))
    t4 = time.perf_counter()
    return SimpleNamespace(
        columns=columns,
        names=names,
        colors=[COLORS.get(c, "#bbbbbb") for c in codes],
        origin=origin,
        bounds=bounds,
        service=service,
        backend=backend,
        timings={"load_s": t1 - t0, "quantize_s": t2 - t1, "index_s": t3 - t2, "upload_s": t4 - t3},
    )
