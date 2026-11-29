"""Small tuning sweep for the number of threadgroups and tile slices (2e6 points, count only)."""

import sys

import datashader_rs.metal as dm
import numpy as np

n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 2_000_000
assert n <= 20_000_000, "keep tuning runs small"
rng = np.random.default_rng(0)
x, y = rng.random(n), rng.random(n)
strategies = ["global", "global:groups=1024", "tg", "tg:groups=128", "tg:slices=4", "private"]
for w in (100, 600, 2000):
    pts = dm.GpuPoints(x, y)
    row = []
    for strat in strategies:
        t = min(
            pts.aggregate((0, 1), (0, 1), w, w, "count", strat, True)[1]["gpu"] for _ in range(3)
        )
        row.append(f"{strat}={t * 1e3:.2f}")
    print(w, " ".join(row), flush=True)
