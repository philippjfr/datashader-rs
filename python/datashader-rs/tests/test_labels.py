"""cluster_label_anchors and label_parents, and parity with datashader-wasm's labelAnchors."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import datashader_rs as dsr
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
WASM_PKG = REPO / "crates" / "datashader-wasm" / "pkg" / "datashader_wasm.js"


def islands(n=30_000, seed=1):
    rng = np.random.default_rng(seed)
    centres = [(-3, -2, 0), (3, 2, 0), (0, 3, 1), (-2, 2, 2)]
    k = rng.integers(0, len(centres), n)
    c = np.array(centres)
    x = c[k, 0] + rng.normal(0, 0.4, n)
    y = c[k, 1] + rng.normal(0, 0.4, n)
    return x, y, c[k, 2].astype(np.int32)


def grid(x, y, codes, ncat, w=60, h=40):
    return dsr.points_count_cat(x, y, codes, ncat, (-5, 5), (-4, 5), w, h)


def test_islands_and_previous():
    x, y, codes = islands()
    counts = grid(x, y, codes, 3)
    a = dsr.cluster_label_anchors(counts)
    # Category 0 has two islands, each labelled; 1 and 2 one each.
    assert sorted(a["category"].tolist()) == [0, 0, 1, 2]
    assert (np.diff(a["count"].astype(np.int64)) <= 0).all()
    assert a["count"].sum() > 0.9 * len(x)
    prev = np.column_stack([a["level"], a["category"], a["x"] + 0.5, a["y"]]).astype(np.float64)
    b = dsr.cluster_label_anchors(counts, previous=prev)
    assert b["previous"].tolist() == list(range(4))
    np.testing.assert_array_equal(b["x"], prev[:, 2])


def test_hierarchy_and_parents():
    x, y, codes = islands()
    fine = np.where(x > 0, codes * 2 + 1, codes * 2).astype(np.int32)
    parents = dsr.label_parents(codes, fine, 3, 6)
    assert parents.tolist() == [0, 0, 1, 1, 2, -1]
    # Zoomed onto category 0's island at (3, 2): it covers the view, so its fine category shows.
    cc = dsr.points_count_cat(x, y, codes, 3, (2, 4), (1, 3), 30, 30)
    cf = dsr.points_count_cat(x, y, fine, 6, (2, 4), (1, 3), 30, 30)
    a = dsr.cluster_label_anchors(cc, cf, parents)
    assert (a["level"][0], a["category"][0]) == (1, 1)
    f = dsr.cluster_label_anchors(np.asfortranarray(cc), np.asfortranarray(cf), parents)
    for key in a:
        np.testing.assert_array_equal(f[key], a[key])
    a = dsr.cluster_label_anchors(cc, cf, parents, fine_coverage=1.0)
    assert (a["level"][0], a["category"][0]) == (0, 0)
    with pytest.raises(ValueError):
        dsr.cluster_label_anchors(cc, cf)
    with pytest.raises(ValueError):
        dsr.cluster_label_anchors(cc, threshold=2.0)


# CI builds the package and sets DATASHADER_RS_TEST_WASM=1, so the comparison can't skip there.
@pytest.mark.skipif(
    os.environ.get("DATASHADER_RS_TEST_WASM") != "1" and (shutil.which("node") is None or not WASM_PKG.exists()),
    reason="needs node and the built wasm package",
)
def test_matches_wasm(tmp_path):
    x, y, codes = islands(seed=4)
    counts = grid(x, y, codes, 3)
    fine = np.where(y > 2, codes * 2 + 1, codes * 2).astype(np.int32)
    fcounts = grid(x, y, fine, 6)
    parents = dsr.label_parents(codes, fine, 3, 6)
    opts = dict(smooth=2, threshold=0.1, min_share=0.05, min_count=5, min_purity=0.1, fine_coverage=0.05)
    want = dsr.cluster_label_anchors(counts, fcounts, parents, **opts)
    (tmp_path / "c.bin").write_bytes(counts.tobytes())
    (tmp_path / "f.bin").write_bytes(fcounts.tobytes())
    script = f"""
      import {{ readFileSync }} from 'node:fs';
      const ds = await import({json.dumps(WASM_PKG.as_uri())});
      const bg = {json.dumps(str(WASM_PKG.with_name("datashader_wasm_bg.wasm")))};
      ds.initSync({{ module: readFileSync(bg) }});
      const u32 = (p) => {{
        const b = readFileSync(p);
        return new Uint32Array(b.buffer, b.byteOffset, b.length / 4);
      }};
      const out = ds.labelAnchors(u32({json.dumps(str(tmp_path / "c.bin"))}), 60, 40, 3,
        u32({json.dumps(str(tmp_path / "f.bin"))}), 6, Int32Array.from({parents.tolist()}),
        2, 0.1, 0.05, 5, 0.1, 0.05, new Float64Array());
      console.log(JSON.stringify(Array.from(out)));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    got = np.array(json.loads(out.stdout)).reshape(-1, 7)
    assert len(got) == len(want["x"]) > 3
    for i, key in enumerate(["level", "category", "x", "y", "count", "cells"]):
        np.testing.assert_array_equal(got[:, i], want[key], err_msg=key)
