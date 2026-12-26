"""The harness at a small size: every scenario runs, results are checked and the JSON is
complete. Run under the browser lock (pixi run -e js test-bench)."""

import json
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import targets  # noqa: E402

N = 20_000


def test_inside_matches_even_odd():
    square = [0, 0, 2, 0, 2, 2, 0, 2]
    x = np.array([1.0, 3.0, 1.0, -0.5])
    y = np.array([1.0, 1.0, 2.5, 1.0])
    assert targets.inside(x, y, square).tolist() == [True, False, False, False]


def test_judge_uses_goal_only_at_its_size():
    assert targets.judge("pan_zoom", "webgpu", 1_000_000, 45.0)["met"] is True
    assert targets.judge("pan_zoom", "webgpu", 1_000_000, 20.0)["met"] is False
    assert targets.judge("pan_zoom", "webgpu", 10_000_000, 120.0)["met"] is False
    assert targets.judge("pan_zoom", "wasm", 1_000_000, 5.0) is None
    assert targets.judge("pan_zoom", "webgpu", N, 5.0) is None
    assert targets.judge("label_edit", "wasm", 10_000_000, None) == {
        "op": "<",
        "value": 100,
        "unit": "ms",
        "met": None,
    }


def test_checksum_mismatch_stops_the_run(tmp_path):
    targets.generate(tmp_path, 1000)
    arr = np.load(tmp_path / "x_f32.npy")
    arr[10] = 99.0
    np.save(tmp_path / "x_f32.npy", arr)
    with pytest.raises(SystemExit, match="SHA256SUMS"):
        targets.open_data(tmp_path, 1000, tmp_path)


def test_server_stays_inside_its_roots():
    srv, _ = targets.server({})
    try:
        for path in ("/_wasm/" + "../" * 12 + "etc/hostname", "/" + "../" * 12 + "etc/hostname"):
            with socket.create_connection(srv.server_address) as s:
                s.sendall(f"GET {path} HTTP/1.0\r\n\r\n".encode())
                status = s.makefile("rb").readline()
            assert b" 404 " in status, (path, status)
    finally:
        srv.shutdown()
        srv.server_close()


def test_js_static_server_stays_inside_its_roots():
    _, srv = targets.browser_utils.js_static_server()
    try:
        for path in (
            "/_fixtures/" + "../" * 12 + "etc/hosts",
            "/_wasm/" + "../" * 12 + "etc/hosts",
            "/_fixtures/" + "%2e%2e/" * 12 + "etc/hosts",
            "/_wasm/" + "%2e%2e/" * 12 + "etc/hosts",
        ):
            with socket.create_connection(srv.server_address) as s:
                s.sendall(f"GET {path} HTTP/1.0\r\n\r\n".encode())
                status = s.makefile("rb").readline()
            assert b" 404 " in status, (path, status)
    finally:
        srv.shutdown()
        srv.server_close()


def test_fold_runs_handles_subaggregate_error():
    from types import SimpleNamespace

    failed = {
        "ncat": 10,
        "width": 6000,
        "height": 6000,
        "summary_frame_ms": None,
    }
    for s, a in targets.SUMMARIES:
        failed[f"{s}:{a}"] = {"error": "aggregate exceeds memory limit"}
        failed[f"{s}:count_cat"] = {"error": "aggregate exceeds memory limit"}

    class FakePage:
        def set_default_timeout(self, _ms):
            pass

        def on(self, _event, _cb):
            pass

        def goto(self, _url):
            pass

        def evaluate(self, script, _arg=None):
            return dict(failed) if "bench.summaries" in script else None

        def close(self):
            pass

    class FakeBrowser:
        def new_page(self):
            return FakePage()

    args = SimpleNamespace(runs=1, page_timeout=10, workers=1, width=6000, height=6000, frames=1, repeats=1)
    ctx = {"ncat": 10, "extent": [0.0, 1.0, 0.0, 1.0]}
    r = targets.run_scenario(FakeBrowser(), "http://127.0.0.1:1", "summaries", "wasm", 1_000_000, args, ctx)
    assert r["status"] == "error"
    assert "memory limit" in r["error"]
    assert len(r["runs"]) == 1
    assert r["runs"][0]["summary_frame_ms"] is None


def test_synthetic_matches_gen_data(tmp_path):
    import os
    import subprocess

    n = 5_000
    gen = Path(__file__).resolve().parent / "scale_1e8" / "gen_data.py"
    env = dict(os.environ)
    env.pop("BENCH_DATA", None)
    subprocess.run([sys.executable, str(gen), str(tmp_path), str(n)], check=True, env=env)
    syn = targets.synthetic(n)
    for col in targets.COLUMNS:
        np.testing.assert_array_equal(syn[col], np.load(tmp_path / f"{col}.npy"))


@pytest.fixture(scope="module")
def doc(tmp_path_factory):
    if not (targets.WASM_PKG / "datashader_wasm_bg.wasm").exists():
        pytest.skip("datashader-wasm is not built (pixi run build-wasm)")
    tmp = tmp_path_factory.mktemp("bench")
    out = tmp / "out.json"
    targets.main(
        [
            *("--sizes", str(N), "--runs", "1", "--frames", "5", "--repeats", "3"),
            *("--width", "300", "--height", "200", "--mbits", "1000", "--latency-ms", "0"),
            *("--generate-into", str(tmp / "data"), "--out", str(out)),
        ]
    )
    return json.loads(out.read_text())


def test_json_header(doc):
    assert doc["schema"] == targets.SCHEMA
    assert doc["version"] == targets.VERSION
    assert doc["config"]["sizes"] == [N]
    assert set(doc["data"]["sha256"]) == {f"{c}.npy" for c in targets.COLUMNS}
    assert doc["machine"]["cpus"] >= 1
    assert doc["git"]["commit"]


def test_every_target_and_backend_reported(doc):
    got = {(r["target"], r["backend"]) for r in doc["results"]}
    assert got == {(t, b) for t in targets.TARGETS for b in targets.BACKENDS}


@pytest.mark.parametrize("backend", ["wasm", "worker", "cpu"])
def test_cpu_backends_run_and_are_correct(doc, backend):
    by = {r["target"]: r for r in doc["results"] if r["backend"] == backend}
    for target in ("pan_zoom", "load"):
        r = by[target]
        assert r["status"] == "ok", r
        assert r["metric"]["value"] > 0
    pan = by["pan_zoom"]["runs"][0]
    assert pan["first_view_count"] == pan["first_view_expected"] == N
    assert by["load"]["runs"][0]["bytes"] == 9 * N
    assert by["load"]["runs"][0]["main_stall_ms"] >= 0


@pytest.mark.parametrize("backend", ["wasm", "worker"])
def test_cpu_lasso_matches_numpy(doc, backend):
    (r,) = [r for r in doc["results"] if r["target"] == "lasso" and r["backend"] == backend]
    assert r["status"] == "ok", r
    run = r["runs"][0]
    assert 0 < run["expected"] < N
    assert abs(run["selected"] - run["expected"]) <= 2
    assert run["bitmask_bytes"] == 8 * -(-N // 64)


def test_webgpu_lasso_matches_numpy(doc):
    (r,) = [r for r in doc["results"] if r["target"] == "lasso" and r["backend"] == "webgpu"]
    if r["status"] == "skipped":
        pytest.skip(r["error"])
    assert r["status"] == "ok", r
    run = r["runs"][0]
    assert abs(run["selected"] - run["expected"]) <= 2


@pytest.mark.parametrize("backend", ["wasm", "worker", "webgpu"])
def test_selection_render_counts_every_row(doc, backend):
    (r,) = [r for r in doc["results"] if r["target"] == "selection_render" and r["backend"] == backend]
    if r["status"] == "skipped":
        pytest.skip(r["error"])
    assert r["status"] == "ok", r
    run = r["runs"][0]
    assert run["split_total"] == N
    assert 0 < run["split_selected"] == run["selected"] < N
    assert run["redraw_ms_median"] > 0 and run["split_agg_ms_median"] > 0


@pytest.mark.parametrize("backend", ["wasm", "worker", "webgpu"])
def test_predicate_matches_numpy(doc, backend):
    (r,) = [r for r in doc["results"] if r["target"] == "predicate" and r["backend"] == backend]
    if r["status"] == "skipped":
        pytest.skip(r["error"])
    assert r["status"] == "ok", r
    run = r["runs"][0]
    assert 0 < run["predicate_selected"] == run["predicate_expected"] < N
    assert 0 < run["query_expected"] < run["predicate_expected"]
    assert abs(run["query_selected"] - run["query_expected"]) <= 2


def test_webgpu_runs_or_says_why_not(doc):
    for r in doc["results"]:
        if r["backend"] == "webgpu" and r["target"] in (
            "pan_zoom",
            "load",
            "lasso",
            "selection_render",
            "predicate",
        ):
            assert r["status"] in ("ok", "skipped"), r
            if r["status"] == "skipped":
                assert r["error"]


def test_pending_rows_name_their_task(doc):
    pending = [r for r in doc["results"] if r["status"] == "pending"]
    assert {r["target"] for r in pending} >= {"label_edit", "selection_to_python"}
    assert all(r["blocked_by"] for r in pending)
    (cpu_lasso,) = [r for r in doc["results"] if r["target"] == "lasso" and r["backend"] == "cpu"]
    assert cpu_lasso["status"] == "unsupported"


def test_markdown_table(doc):
    table = targets.markdown(doc)
    assert table.count("\n|") == 1 + len(targets.TARGETS)
    assert "pending (T16)" in table
