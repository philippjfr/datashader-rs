"""Converts the census parquet to the .npy columns the app maps in (needs pyarrow).

    python prepare.py ~/data/census/census2010.parq ~/data/census/npy [--hilbert] [--parquet]
    python prepare.py ~/data/census/npy ~/data/census/npy-hilbert --hilbert

Writes x.npy and y.npy (float32 Web Mercator), race.npy (int8 codes), race_names.txt and
SHA256SUMS of the arrays. Converting twice and comparing the sums catches a conversion
corrupted in memory.

``--hilbert`` sorts the rows along a Hilbert curve first (``datashader_rs.RowOrder.hilbert``)
and writes ``ORDER`` with ``hilbert`` in it, so the app builds a ``HilbertIndex`` and reads a
view's rows as a few contiguous slices. ``--parquet`` also writes the sorted columns to
``census.parq`` with row groups of ``ROW_GROUP`` rows, whose min/max statistics are the
bounds of spatially compact partitions.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

ROW_GROUP = 1 << 20


def read(src):
    """The columns and race names from the census parquet or a directory this script wrote."""
    if src.is_dir():
        names = (src / "race_names.txt").read_text().split()
        return {k: np.load(src / f"{k}.npy") for k in ("x", "y", "race")}, names
    import pyarrow.parquet as pq

    table = pq.read_table(src, columns=["easting", "northing", "race"])
    race = table["race"].combine_chunks().dictionary_encode()
    columns = {
        "x": table["easting"].to_numpy().astype(np.float32, copy=False),
        "y": table["northing"].to_numpy().astype(np.float32, copy=False),
        "race": race.indices.to_numpy(zero_copy_only=False).astype(np.int8),
    }
    return columns, [str(v) for v in race.dictionary.to_pylist()]


def main(src, out, hilbert=False, parquet=False):
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    columns, names = read(src)
    print(f"read {len(columns['x']):,} rows in {time.perf_counter() - t:.1f} s")
    if hilbert:
        from datashader_rs import RowOrder

        t = time.perf_counter()
        order = RowOrder.hilbert(columns["x"], columns["y"])
        t1 = time.perf_counter()
        columns = {k: order.apply(v) for k, v in columns.items()}
        del order
        print(f"Hilbert order in {t1 - t:.1f} s, columns reordered in {time.perf_counter() - t1:.1f} s")
        (out / "ORDER").write_text("hilbert\n")
    else:
        (out / "ORDER").unlink(missing_ok=True)
    sums = []
    for name, col in columns.items():
        np.save(out / f"{name}.npy", col)
        sums.append(f"{hashlib.sha256(col.tobytes()).hexdigest()}  {name}")
    (out / "race_names.txt").write_text("\n".join(names) + "\n")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        sorted_table = pa.table(
            {
                "x": columns["x"],
                "y": columns["y"],
                "race": pa.DictionaryArray.from_arrays(columns["race"], pa.array(names)),
            }
        )
        pq.write_table(sorted_table, out / "census.parq", row_group_size=ROW_GROUP, write_statistics=True)
    print(f"{len(columns['x']):,} rows, races {names}, in {time.perf_counter() - t:.1f} s")
    print("\n".join(sums))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hilbert", action="store_true", help="sort the rows along a Hilbert curve")
    p.add_argument("--parquet", action="store_true", help="also write census.parq with row groups")
    a = p.parse_args()
    main(a.src.expanduser(), a.out.expanduser(), hilbert=a.hilbert, parquet=a.parquet)
