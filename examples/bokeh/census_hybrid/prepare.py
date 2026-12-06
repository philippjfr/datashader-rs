"""Converts the census parquet to the .npy columns the app maps in (needs pyarrow).

    python prepare.py ~/data/census/census2010.parq ~/data/census/npy

Writes x.npy and y.npy (float32 Web Mercator), race.npy (int8 codes), race_names.txt and
SHA256SUMS of the arrays. Converting twice and comparing the sums catches a conversion
corrupted in memory.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    table = pq.read_table(src, columns=["easting", "northing", "race"])
    race = table["race"].combine_chunks().dictionary_encode()
    columns = {
        "x": table["easting"].to_numpy().astype(np.float32, copy=False),
        "y": table["northing"].to_numpy().astype(np.float32, copy=False),
        "race": race.indices.to_numpy(zero_copy_only=False).astype(np.int8),
    }
    names = [str(v) for v in race.dictionary.to_pylist()]
    sums = []
    for name, col in columns.items():
        np.save(out / f"{name}.npy", col)
        sums.append(f"{hashlib.sha256(col.tobytes()).hexdigest()}  {name}")
    (out / "race_names.txt").write_text("\n".join(names) + "\n")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"{table.num_rows:,} rows, races {names}, in {time.perf_counter() - t:.1f} s")
    print("\n".join(sums))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
