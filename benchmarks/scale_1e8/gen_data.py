"""Writes the 1e8-point benchmark dataset as .npy files.

python gen_data.py [OUT_DIR] [N]   (defaults $BENCH_DATA or ~/scratch/bench-1e8, and 1e8)

Five Gaussian blobs (90% of the points) plus uniform noise over [-8, 8]^2, in random order:
x/y as f64 and f32, one value column (f64, plus an f32 copy) and category codes 0..9 (int32,
plus a uint8 copy). About 4 GB.
"""

import hashlib
import os
import sys
import time

import numpy as np

BLOBS = [
    (2.0, 2.0, 0.1),
    (2.0, -2.0, 0.4),
    (-2.0, -2.0, 1.0),
    (-2.0, 2.0, 2.0),
    (0.0, 0.0, 3.0),
]


def output_dir(argv=None, env=None):
    args = sys.argv[1:] if argv is None else argv
    environ = os.environ if env is None else env
    raw = args[0] if len(args) > 0 else environ.get("BENCH_DATA", "~/scratch/bench-1e8")
    return os.path.expanduser(raw)


def main():
    out = output_dir()
    n = int(float(sys.argv[2])) if len(sys.argv) > 2 else 100_000_000
    os.makedirs(out, exist_ok=True)
    t = time.perf_counter()
    rng = np.random.default_rng(20261205)
    blob = rng.choice(6, size=n, p=[0.18] * 5 + [0.1]).astype(np.int8)  # 5 is noise
    x = np.empty(n, np.float64)
    y = np.empty(n, np.float64)
    for k, (cx, cy, s) in enumerate(BLOBS):
        m = blob == k
        c = int(m.sum())
        x[m] = rng.normal(cx, s, c)
        y[m] = rng.normal(cy, s, c)
    m = blob == 5
    c = int(m.sum())
    x[m] = rng.uniform(-8, 8, c)
    y[m] = rng.uniform(-8, 8, c)
    v = rng.normal(0.0, 10.0, n) + blob
    codes = np.minimum(blob, 4).astype(np.int32) * 2 + rng.integers(0, 2, n, dtype=np.int32)
    codes[m] = rng.integers(0, 10, c, dtype=np.int32)
    columns = [
        ("x_f64", x),
        ("y_f64", y),
        ("x_f32", x.astype(np.float32)),
        ("y_f32", y.astype(np.float32)),
        ("v_f64", v),
        ("cat_i32", codes),
        # The browser benchmark loads these narrower copies.
        ("v_f32", v.astype(np.float32)),
        ("cat_u8", codes.astype(np.uint8)),
    ]
    for name, a in columns:
        np.save(os.path.join(out, f"{name}.npy"), a)
    # The benchmark desktop has flipped bits in memory while writing these files, so read them
    # back, check the invariants that tie the columns together and record checksums.
    back = {name: np.load(os.path.join(out, f"{name}.npy")) for name, _ in columns}
    bad = {
        "codes outside 0..9": int(((back["cat_i32"] < 0) | (back["cat_i32"] > 9)).sum()),
        "cat_u8 != cat_i32": int((back["cat_u8"] != back["cat_i32"]).sum()),
    }
    for c in "xyv":
        f32 = back[f"{c}_f32"]
        bad[f"{c}_f32 != {c}_f64"] = int((back[f"{c}_f64"].astype(np.float32) != f32).sum())
    if any(bad.values()):
        sys.exit(f"data failed validation, regenerate it: {bad}")
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for name, _ in columns:
            with open(os.path.join(out, f"{name}.npy"), "rb") as g:
                f.write(f"{hashlib.file_digest(g, 'sha256').hexdigest()}  {name}.npy\n")
    print(f"wrote {n} points to {out} in {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
