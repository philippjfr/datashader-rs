"""Unit tests for benchmark scripts and helper utilities."""

import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_transport_direct_render_key_matches_renderer():
    transport = (REPO / "benchmarks" / "bokeh" / "bench_transport.py").read_text()
    renderer = (REPO / "python" / "datashader-bokeh" / "extension" / "datashader_renderer.ts").read_text()
    m_renderer = re.search(r"const key = JSON\.stringify\(\[([^\]]+)\]\)\n\s+this\.shade_pending", renderer)
    assert m_renderer is not None
    want = m_renderer.group(1).replace("this.", "r.")
    m_transport = re.search(r"const key = JSON\.stringify\(\[([^\]]+)\]\)\n\s+if \(r\.aggregate != null", transport)
    assert m_transport is not None
    assert m_transport.group(1) == want


def test_bench_layout_available_bytes_works_on_linux(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "datashader_rs", types.ModuleType("datashader_rs"))
    mod = _load_module("bench_layout_test", REPO / "benchmarks" / "cpu" / "bench_layout.py")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32768000 kB\nMemAvailable:   12345678 kB\n")

    def fail_run(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "vm_stat")

    monkeypatch.setattr(mod.subprocess, "run", fail_run)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(mod, "PROC_MEMINFO", meminfo, raising=False)
    assert mod.available_bytes() == 12345678 * 1024


def test_bench_raster_header_matches_default_deflate_level():
    text = (REPO / "benchmarks" / "cpu" / "bench_raster.py").read_text()
    assert "deflate level 2" in text
    assert "deflate level 1" not in text


def test_gen_data_respects_bench_data_env(monkeypatch, tmp_path):
    gen = REPO / "benchmarks" / "scale_1e8" / "gen_data.py"
    home = tmp_path / "home"
    target = tmp_path / "custom_data"
    mod = _load_module("gen_data_test", gen)

    created = []

    class _StopAfterDir(Exception):
        pass

    def record_makedirs(path, exist_ok=False):
        created.append(path)
        raise _StopAfterDir

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("BENCH_DATA", str(target))
    monkeypatch.setattr(sys, "argv", ["gen_data.py"])
    monkeypatch.setattr(mod.os, "makedirs", record_makedirs)
    with pytest.raises(_StopAfterDir):
        mod.main()
    assert created == [str(target)]

    explicit = tmp_path / "explicit"
    created.clear()
    monkeypatch.setattr(sys, "argv", ["gen_data.py", str(explicit)])
    with pytest.raises(_StopAfterDir):
        mod.main()
    assert created == [str(explicit)]


def test_scale_1e8_bench_browser_survives_missing_proc_and_nvidia_smi(monkeypatch):
    mod = _load_module("bench_browser_test", REPO / "benchmarks" / "scale_1e8" / "bench_browser.py")

    def no_nvidia(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")

    def failed_nvidia(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="no GPU")

    def no_proc(path):
        raise FileNotFoundError(2, "No such file or directory", path)

    monkeypatch.setattr(mod.subprocess, "run", no_nvidia)
    monkeypatch.setattr(mod.os, "listdir", no_proc)
    gpu_missing = mod.gpu_used_mb()
    rss = mod.chromium_rss_mb()
    assert gpu_missing is None
    assert rss == {}
    row = {"backend": "cpu", "n": 1000, "chromium_peak_rss_mb": rss, "gpu_used_mb_before_run": gpu_missing}
    encoded = json.dumps(row, allow_nan=False)
    assert json.loads(encoded)["gpu_used_mb_before_run"] is None

    monkeypatch.setattr(mod.subprocess, "run", failed_nvidia)
    gpu_failed = mod.gpu_used_mb()
    assert gpu_failed is None
    assert json.loads(json.dumps({"gpu_used_mb_before_run": gpu_failed}, allow_nan=False)) == {
        "gpu_used_mb_before_run": None
    }


def test_server_frames_bench_data_ignores_scale_1e8_path(monkeypatch):
    class FakeService:
        def __init__(self, x, y, cols, origin=None):
            self.n = len(x)

    fake_rs = types.ModuleType("datashader_rs")
    fake_server = types.ModuleType("datashader_rs.server")
    fake_server.AggregationService = FakeService
    fake_server.data_origin = lambda x, y: (0.0, 0.0)
    monkeypatch.setitem(sys.modules, "datashader_rs", fake_rs)
    monkeypatch.setitem(sys.modules, "datashader_rs.server", fake_server)

    # A directory path in BENCH_DATA (from scale_1e8) must not select atlas and fail with KeyError.
    monkeypatch.delenv("BENCH_DATASET", raising=False)
    monkeypatch.delenv("BENCH_ATLAS", raising=False)
    monkeypatch.setenv("BENCH_DATA", "/tmp/scratch/bench-1e8")
    monkeypatch.setenv("BENCH_N", "64")
    mod = _load_module("bench_data_test", REPO / "benchmarks" / "server_frames" / "bench_data.py")
    svc, names, _, _ = mod.service()
    assert svc.n == 64
    assert len(names) == 5

    # Explicit legacy BENCH_DATA=atlas still works, and BENCH_DATASET takes precedence.
    monkeypatch.setenv("BENCH_DATA", "atlas")
    assert mod.dataset_name() == "atlas"
    monkeypatch.setenv("BENCH_DATASET", "census")
    assert mod.dataset_name() == "census"

    monkeypatch.setenv("BENCH_DATASET", "typo")
    with pytest.raises(ValueError, match="BENCH_DATASET"):
        mod.dataset_name()


def test_jupyter_check_timeout_diagnostic_is_null_safe():
    text = (REPO / "manual_tests" / "holoviews_hybrid" / "jupyter_check.py").read_text()
    assert "window.__ds().r.model.aggregate_request" not in text
    assert "window.__ds()?.r?.model?.aggregate_request" in text
