"""Parity of datashader-wasm's shading and spreading (run in Node) with datashader's tf.

Needs a build in pkg/ (`pixi run -e wasm build-wasm`). Aggregates come from datashader, one
Node process shades and spreads them all, and the results are compared bit for bit with
``tf.shade``, ``tf.spread``, ``tf.dynspread`` and ``tf.set_background``.
"""

import json
import shutil
import subprocess
from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import pytest
from datashader.colors import Sets1to3, rgb, viridis

HERE = Path(__file__).parent
PKG = HERE.parent.parent / "pkg"
NODE = shutil.which("node")

pytestmark = [
    pytest.mark.skipif(NODE is None, reason="node not found"),
    pytest.mark.skipif(not (PKG / "datashader_wasm_bg.wasm").exists(), reason="pkg/ not built"),
]

H, W = 47, 71
HOWS = ["linear", "log", "cbrt", "eq_hist"]


def make_aggs():
    rng = np.random.default_rng(0)
    n = 30_000
    x = np.concatenate([rng.normal(0, 1, n), rng.uniform(-4, 4, n // 10)])
    y = np.concatenate([rng.normal(0, 0.7, n), rng.uniform(-4, 4, n // 10)])
    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "v": rng.gamma(2.0, 3.0, x.size) - 1.0,
            "cat": pd.Categorical.from_codes(rng.integers(0, 4, x.size), list("abcd")),
        }
    )
    cvs = ds.Canvas(plot_width=W, plot_height=H, x_range=(-4, 4), y_range=(-4, 4))
    sparse = cvs.points(df.iloc[::200], "x", "y", ds.count())
    return {
        "count": cvs.points(df, "x", "y", ds.count()),
        "mean": cvs.points(df, "x", "y", ds.mean("v")),
        "mean32": cvs.points(df, "x", "y", ds.mean("v")).astype(np.float32),
        "cat": cvs.points(df, "x", "y", ds.by("cat", ds.count())),
        "sparse": sparse,
        "img": tf.shade(cvs.points(df, "x", "y", ds.count()), cmap=viridis, alpha=180),
        "sparse_img": tf.shade(sparse, cmap=viridis),
    }


def make_cases(aggs):
    cases = []
    stops = [list(rgb(c)) for c in viridis]
    for agg in ["count", "mean", "mean32"]:
        for how in HOWS:
            cases.append(
                dict(
                    fn="shade",
                    agg=agg,
                    cmap=stops,
                    opts={"how": how},
                    ref=lambda a, h=how: tf.shade(a, cmap=viridis, how=h),
                )
            )
            cases.append(
                dict(
                    fn="shade",
                    agg=agg,
                    cmap=[list(rgb("red"))],
                    opts={"how": how, "single": True},
                    ref=lambda a, h=how: tf.shade(a, cmap="red", how=h),
                )
            )
    cases.append(
        dict(
            fn="shade",
            agg="count",
            cmap=stops,
            opts={"how": "log", "span": [2, 40]},
            ref=lambda a: tf.shade(a, cmap=viridis, how="log", span=(2, 40)),
        )
    )
    keys = [list(rgb(c)) for c in Sets1to3[:4]]
    for how in HOWS:
        cases.append(
            dict(
                fn="shadeCategorical", agg="cat", cmap=keys, opts={"how": how}, ref=lambda a, h=how: tf.shade(a, how=h)
            )
        )
    cases.append(
        dict(fn="setBackground", agg="img", opts={"color": "black"}, ref=lambda a: tf.set_background(a, "black"))
    )
    for how in ["over", "add", "saturate", "source"]:
        cases.append(
            dict(
                fn="spreadImage", agg="img", opts={"px": 2, "how": how}, ref=lambda a, h=how: tf.spread(a, px=2, how=h)
            )
        )
    for agg in ["count", "mean", "cat"]:
        for how in ["add", "max"]:
            cases.append(
                dict(
                    fn="spreadAggregate",
                    agg=agg,
                    opts={"px": 1, "shape": "square", "how": how},
                    ref=lambda a, h=how: tf.spread(a, px=1, shape="square", how=h),
                )
            )
    for t in [0.3, 0.9]:
        cases.append(
            dict(
                fn="dynspreadImage",
                agg="sparse_img",
                opts={"threshold": t},
                ref=lambda a, t=t: tf.dynspread(a, threshold=t),
            )
        )
        cases.append(
            dict(
                fn="dynspreadAggregate",
                agg="sparse",
                opts={"threshold": t},
                ref=lambda a, t=t: tf.dynspread(a, threshold=t),
            )
        )
    for i, c in enumerate(cases):
        c["id"] = f"{i:03d}-{c['fn']}-{c['agg']}"
    return cases


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shade")
    aggs = make_aggs()
    spec_aggs = {}
    for name, a in aggs.items():
        data = np.ascontiguousarray(a.data)
        data.tofile(tmp / f"{name}.bin")
        spec_aggs[name] = dict(
            dtype=str(data.dtype),
            height=data.shape[0],
            width=data.shape[1],
            ncat=data.shape[2] if data.ndim == 3 else 0,
        )
    cases = make_cases(aggs)
    spec = dict(aggs=spec_aggs, cases=[{k: v for k, v in c.items() if k != "ref"} for c in cases])
    (tmp / "spec.json").write_text(json.dumps(spec))
    subprocess.run([NODE, str(HERE / "shade_cases.mjs"), str(tmp)], check=True, timeout=600)
    results = json.loads((tmp / "results.json").read_text())
    return tmp, aggs, cases, results


def test_cases(run):
    tmp, aggs, cases, results = run
    failures = []
    for c in cases:
        r = results[c["id"]]
        assert "error" not in r, (c["id"], r)
        ref = c["ref"](aggs[c["agg"]])
        expected = np.asarray(ref.data)
        out = np.fromfile(tmp / f"{c['id']}.bin", dtype=expected.dtype).reshape(expected.shape)
        if not np.array_equal(out, expected, equal_nan=expected.dtype.kind == "f"):
            failures.append(f"{c['id']}: {(out != expected).sum()} cells differ")
    assert not failures, "\n".join(failures)
