"""Benchmark harness for the datashader-rs performance targets.

Runs each target scenario in headless Chromium for every backend and point count and writes
one JSON file (schema in docs/benchmarks.md). From the repository root, with
crates/datashader-wasm/pkg built, under the browser lock:

    scripts/browser-lock.sh --exclusive scripts/to.sh 3600 pixi run --frozen -e js \\
        python benchmarks/targets.py [--sizes 1e6 1e7] [--backends webgpu wasm worker cpu]

    pixi run --frozen -e js python benchmarks/targets.py --markdown RESULTS.json

Runs above 1e6 points need 8 GB available and, on a shared machine, the GPU lock (LOCK-gpu).
Data comes from `--data DIR` (x_f32.npy, y_f32.npy and cat_u8.npy, the layout of
benchmarks/scale_1e8/gen_data.py; a real dataset converted to those files works too) or is
generated once into ~/scratch/bench-targets. Files listed in a SHA256SUMS next to them are
verified before every run, because the benchmark desktop flips bits in RAM.
"""

import argparse
import contextlib
import datetime
import hashlib
import http.server
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

import browser_utils  # noqa: E402

JS_ROOT = REPO / "js" / "datashader-js"
WASM_PKG = REPO / "crates" / "datashader-wasm" / "pkg"
HERE = Path(__file__).resolve().parent
SCHEMA = "datashader-rs/bench-targets"
VERSION = 1
COLUMNS = {"x_f32": np.float32, "y_f32": np.float32, "cat_u8": np.uint8}
BACKENDS = ["webgpu", "wasm", "worker", "cpu"]
MAX_POINTS = 100_000_000
# Above this many points a run needs MEM_GB available (AGENTS.md).
MEM_CHECK_POINTS = 1_000_000
MEM_GB = 8

# The target table. `goal` is per backend; None means the number is reported, not judged.
# A goal only applies at its point count; other sizes are reported without one.
TARGETS = {
    "pan_zoom": {
        "title": "Pan/zoom re-aggregate",
        "sizes": {
            1_000_000: {"metric": "fps_median", "unit": "fps", "goal": {"webgpu": (">=", 30)}},
            10_000_000: {"metric": "frame_ms_median", "unit": "ms", "goal": {"webgpu": ("<", 100)}},
        },
        "default_metric": ("frame_ms_median", "ms"),
    },
    "lasso": {
        "title": "Lasso, bitmask ready",
        "sizes": {
            10_000_000: {
                "metric": "lasso_ms_median",
                "unit": "ms",
                "goal": {"webgpu": ("<", 100), "wasm": ("<", 100), "worker": ("<", 100)},
            }
        },
        "default_metric": ("lasso_ms_median", "ms"),
        "unsupported": {"cpu": "JS CPU is a frozen fallback"},
    },
    "selection_render": {
        "title": "Selection redraw (lasso + split frame)",
        "sizes": {},
        "default_metric": ("redraw_ms_median", "ms"),
        "unsupported": {"cpu": "JS CPU is a frozen fallback"},
    },
    "predicate": {
        "title": "Category predicate; lasso and predicate",
        "sizes": {},
        "default_metric": ("predicate_ms_median", "ms"),
        "unsupported": {"cpu": "JS CPU is a frozen fallback"},
    },
    "label_edit": {
        "title": "Label edit visible",
        "sizes": {10_000_000: {"goal": {"webgpu": ("<", 100), "wasm": ("<", 100)}}},
        "pending": "T16",
    },
    "load": {
        "title": "Load points + 1 color column at 100 Mbit/s",
        "sizes": {
            10_000_000: {
                "metric": "total_ms",
                "unit": "ms",
                "goal": {"webgpu": ("<", 5000), "wasm": ("<", 5000), "worker": ("<", 5000)},
            }
        },
        "default_metric": ("total_ms", "ms"),
    },
    "load_quantized": {
        "title": "Load quantized points (u16 x/y) + 1 color column at 100 Mbit/s",
        "sizes": {},
        "default_metric": ("total_ms", "ms"),
    },
    "pan_zoom_quantized": {
        "title": "Pan/zoom re-aggregate, quantized points",
        "sizes": {},
        "default_metric": ("frame_ms_median", "ms"),
    },
    "colour_sums": {
        "title": "count_cat mix frame, colour sums (cube in the run detail)",
        "sizes": {},
        "default_metric": ("sums_frame_ms", "ms"),
    },
    "summaries": {
        "title": "count_cat predominance frame, summary passes (cube, entropy in the detail)",
        "sizes": {},
        "default_metric": ("summary_frame_ms", "ms"),
    },
    "selection_to_python": {
        "title": "Selection reaches Python",
        "sizes": {10_000_000: {"goal": {"webgpu": ("<", 1000), "wasm": ("<", 1000)}}},
        "pending": "T18, T23",
    },
}

# The shadings of the summaries scenario and the aggregate each draws from.
SUMMARIES = (("predominance", "predominance"), ("entropy", "entropy_count"))

# Categories of the predicate scenario: one blob's two codes and a noise-only code.
PREDICATE_CODES = [2, 3, 9]

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@holoviz/datashader-wasm/inline": "/_wasm/datashader_wasm_inline.js"}}'
    b"</script></head><body></body></html>"
)


# ------------------------------------------------------------------------------------- data


def synthetic(n, seed=20261205):
    """Five Gaussian blobs (90%) and uniform noise over [-8, 8]^2, as gen_data.py, in f32."""
    blobs = [(2.0, 2.0, 0.1), (2.0, -2.0, 0.4), (-2.0, -2.0, 1.0), (-2.0, 2.0, 2.0), (0, 0, 3)]
    rng = np.random.default_rng(seed)
    blob = rng.choice(6, size=n, p=[0.18] * 5 + [0.1])
    x = np.empty(n, np.float32)
    y = np.empty(n, np.float32)
    for k, (cx, cy, s) in enumerate(blobs):
        m = blob == k
        x[m] = rng.normal(cx, s, int(m.sum()))
        y[m] = rng.normal(cy, s, int(m.sum()))
    m = blob == 5
    c = int(m.sum())
    x[m] = rng.uniform(-8, 8, c)
    y[m] = rng.uniform(-8, 8, c)
    # Match gen_data.py's RNG stream (it draws the value column before the category codes).
    rng.normal(0.0, 10.0, n)
    cat = (np.minimum(blob, 4).astype(np.int32) * 2 + rng.integers(0, 2, n, dtype=np.int32)).astype(np.uint8)
    cat[m] = rng.integers(0, 10, c, dtype=np.int32)
    return {"x_f32": x, "y_f32": y, "cat_u8": cat}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(out, n):
    """Writes the synthetic columns and SHA256SUMS, then checks the files against a second
    generation: a bit flipped while writing makes the two differ."""
    out.mkdir(parents=True, exist_ok=True)
    for name, a in synthetic(n).items():
        np.save(out / f"{name}.npy", a)
    again = synthetic(n)
    for name in COLUMNS:
        if not np.array_equal(np.load(out / f"{name}.npy"), again[name]):
            sys.exit(f"{out / name}.npy differs from a second generation; rerun")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f'{c}.npy')}  {c}.npy\n" for c in COLUMNS))


def open_data(data, n_max, generate_into):
    """Memory-maps the columns, generating them if needed, and verifies SHA256SUMS."""
    if data is None:
        data = generate_into
        files = [data / f"{c}.npy" for c in COLUMNS]
        if not all(f.exists() for f in files) or len(np.load(files[0], mmap_mode="r")) < n_max:
            print(f"generating {n_max} points into {data}", flush=True)
            generate(data, n_max)
    cols = {c: np.load(data / f"{c}.npy", mmap_mode="r") for c in COLUMNS}
    for c, dtype in COLUMNS.items():
        if cols[c].dtype != dtype or cols[c].ndim != 1:
            sys.exit(f"{data}/{c}.npy must be 1-d {np.dtype(dtype)}, got {cols[c].dtype}")
    rows = min(len(a) for a in cols.values())
    if rows < n_max:
        sys.exit(f"{data} has {rows} rows, fewer than the {n_max} asked for")
    sums = {}
    if (data / "SHA256SUMS").exists():
        for line in (data / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            if name.removesuffix(".npy") in COLUMNS:
                got = sha256(data / name)
                if got != digest:
                    sys.exit(f"{data / name} fails its SHA256SUMS entry; regenerate it")
                sums[name] = digest
    return data, cols, rows, sums


def quantize(x, y):
    """datashader-core's quantize (crates/datashader-core/src/quant.rs) in numpy: one
    `qx | qy << 16` per point over the finite extent, steps with 8 significant bits."""

    def step(extent):
        b = np.float32(extent / 65534).view(np.uint32)
        if b & 0xFFFF:
            b = np.uint32((b | 0xFFFF) + 1)
        while float(b.view(np.float32)) * 65534 < extent:
            b = np.uint32(b + 0x10000)
        return float(b.view(np.float32))

    def codes(v):
        v = np.asarray(v, np.float64)
        ok = np.isfinite(v)
        o = float(v[ok].min())
        s = step(float(v[ok].max()) - o) if v[ok].max() > o else 1.0
        q = np.clip(np.round((v - o) / s), 0, 65534)
        return np.where(ok, q, 65535).astype(np.uint32), o, s

    qx, ox, sx = codes(x)
    qy, oy, sy = codes(y)
    packed = np.where((qx == 65535) | (qy == 65535), np.uint32(0xFFFFFFFF), qx | (qy << 16))
    return packed.astype(np.uint32), [ox, oy], [sx, sy]


def extent(cols, n):
    """The finite data extent of the first n rows, padded so no point sits on an edge."""
    x = np.asarray(cols["x_f32"][:n], np.float64)
    y = np.asarray(cols["y_f32"][:n], np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x0, x1, y0, y1 = x[ok].min(), x[ok].max(), y[ok].min(), y[ok].max()
    px, py = 1e-3 * (x1 - x0 or 1), 1e-3 * (y1 - y0 or 1)
    return [x0 - px, x1 + px, y0 - py, y1 + py], int(ok.sum())


def lasso_polygon(ext):
    """An irregular 12-vertex star over the middle of the extent, as a user's lasso might be."""
    x0, x1, y0, y1 = ext
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    poly = []
    for k in range(12):
        a = 2 * np.pi * k / 12
        r = 0.45 if k % 2 == 0 else 0.25
        poly += [cx + rx * r * np.cos(a), cy + ry * r * np.sin(a)]
    return poly


def inside(x, y, poly):
    """Even-odd point in polygon, the rule datashader-core uses."""
    px, py = np.array(poly[0::2]), np.array(poly[1::2])
    out = np.zeros(len(x), bool)
    for i in range(len(px)):
        ax, ay, bx, by = px[i], py[i], px[i - 1], py[i - 1]
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (y - ay) * (bx - ax) / (by - ay)
        out ^= crosses & (x < xi)
    return out


# ----------------------------------------------------------------------------------- server


def server(cols, derived=None):
    """Serves the first n rows of `cols`, and the columns in `derived` (the quantized codes of
    the current size, set by the suite) whole."""
    derived = {} if derived is None else derived

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(JS_ROOT), **kwargs)

        def translate_path(self, path):
            path = path.split("?")[0]
            if path.startswith("/_wasm/"):
                # Resolved and checked, so "/_wasm/../.." cannot reach files outside the pkg.
                p = (WASM_PKG / path.removeprefix("/_wasm/")).resolve()
                return str(p) if p.is_relative_to(WASM_PKG.resolve()) else ""
            if path.startswith("/_bench/"):
                return str(HERE / Path(path).name)
            return super().translate_path(path)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/blank.html":
                self.send_bytes(PAGE, "text/html")
            elif url.path.startswith("/_data/"):
                name = url.path.removeprefix("/_data/")
                n = int(parse_qs(url.query).get("n", ["0"])[0])
                if name in derived and len(derived[name]) == n:
                    self.send_bytes(memoryview(derived[name]).cast("B"))
                    return
                if name not in cols or not 0 < n <= len(cols[name]):
                    self.send_error(404)
                    return
                self.send_bytes(memoryview(np.ascontiguousarray(cols[name][:n])).cast("B"))
            else:
                super().do_GET()

        def send_bytes(self, body, ctype="application/octet-stream"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


# ---------------------------------------------------------------------------------- machine


def mem_available_gb():
    if sys.platform.startswith("linux"):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    if sys.platform == "darwin":
        ok = subprocess.run([str(REPO / "scripts" / "check-mem.sh"), str(MEM_GB)], check=False)
        return MEM_GB if ok.returncode == 0 else 0.0
    return float("inf")


def machine():
    info = {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpus": os.cpu_count(),
    }
    if sys.platform.startswith("linux"):
        cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        info["cpu"] = cpu.group(1).strip() if cpu else None
        total = re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text())
        info["ram_gb"] = round(int(total.group(1)) / 2**20, 1) if total else None
    elif sys.platform == "darwin":

        def sysctl(k):
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, check=False).stdout.strip()

        info["cpu"] = sysctl("machdep.cpu.brand_string")
        info["ram_gb"] = round(int(sysctl("hw.memsize") or 0) / 2**30, 1)
    if shutil.which("nvidia-smi"):
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if smi.returncode == 0:
            info["gpu"] = smi.stdout.strip()
    return info


def git_info():
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


# ------------------------------------------------------------------------------------- runs


def judge(scenario, backend, n, value):
    """The goal record for one result, or None where the target table has no goal."""
    spec = TARGETS[scenario]["sizes"].get(n)
    goal = spec and spec.get("goal", {}).get(backend)
    if goal is None:
        return None
    op, limit = goal
    met = None if value is None else (value >= limit if op == ">=" else value < limit)
    return {"op": op, "value": limit, "unit": spec.get("unit", "ms"), "met": met}


def metric_for(scenario, n):
    spec = TARGETS[scenario]["sizes"].get(n)
    if spec and "metric" in spec:
        return spec["metric"], spec["unit"]
    return TARGETS[scenario]["default_metric"]


def result(scenario, backend, n, status, **kw):
    return {"target": scenario, "backend": backend, "n": n, "status": status, **kw}


def run_scenario(browser, base, scenario, backend, n, args, ctx):
    """Runs one scenario `args.runs` times, each in a fresh page, and folds the runs into one
    result: the metric is the median over runs, and every run's detail is kept."""
    name, unit = metric_for(scenario, n)
    runs = []
    for _ in range(args.runs):
        page = browser.new_page()
        page.set_default_timeout(args.page_timeout * 1000)
        errors = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        try:
            page.goto(f"{base}/blank.html")
            page.evaluate(
                "async (workers) => { window.bench = await import('/_bench/scenarios.js'); "
                "return bench.init({workers}); }",
                args.workers,
            )
            if scenario in ("load", "load_quantized"):
                cdp = page.context.new_cdp_session(page)
                cdp.send("Network.enable")
                cdp.send(
                    "Network.emulateNetworkConditions",
                    {
                        "offline": False,
                        "latency": args.latency_ms,
                        "downloadThroughput": args.mbits * 1e6 / 8,
                        "uploadThroughput": args.mbits * 1e6 / 8,
                    },
                )
                out = page.evaluate(
                    "(a) => bench.load(a)",
                    {
                        "backend": backend,
                        "n": n,
                        "ncat": ctx["ncat"],
                        "width": args.width,
                        "height": args.height,
                        "extent": ctx["extent"],
                        "quant": ctx.get("quant") if scenario == "load_quantized" else None,
                    },
                )
                out["wire_floor_ms"] = out["bytes"] * 8 / (args.mbits * 1e6) * 1000
            else:
                page.evaluate(
                    "(a) => bench.fetchColumns(a)",
                    {"n": n, "ncat": ctx["ncat"], "quant": ctx.get("quant")},
                )
                if scenario in ("pan_zoom", "pan_zoom_quantized"):
                    out = page.evaluate(
                        "(a) => bench.panZoom(a)",
                        {
                            "backend": backend,
                            "width": args.width,
                            "height": args.height,
                            "extent": ctx["extent"],
                            "frames": args.frames,
                            "warmup": 3,
                            "agg": args.agg,
                            "shading": args.shading,
                            "quantized": scenario == "pan_zoom_quantized",
                        },
                    )
                    out["first_view_expected"] = ctx["finite"]
                    out["correct"] = out["first_view_count"] == ctx["finite"]
                elif scenario == "colour_sums":
                    out = page.evaluate(
                        "(a) => bench.colourSums(a)",
                        {
                            "backend": backend,
                            "width": args.width,
                            "height": args.height,
                            "extent": ctx["extent"],
                            "frames": args.frames,
                            "warmup": 2,
                            "hovers": args.repeats,
                        },
                    )
                    sums = out["color_sum"]
                    # The hovered counts come from the points, the cube's from its cells.
                    out["correct"] = "error" not in sums and (
                        "error" in out["count_cat"] or sums["hover_points"] == out["count_cat"]["hover_points"]
                    )
                elif scenario == "summaries":
                    out = page.evaluate(
                        "(a) => bench.summaries(a)",
                        {
                            "backend": backend,
                            "width": args.width,
                            "height": args.height,
                            "extent": ctx["extent"],
                            "frames": args.frames,
                            "warmup": 2,
                            "hovers": args.repeats,
                        },
                    )
                    # The summaries' hovers count the same points as the cube's cells hold.
                    pairs = [(out[f"{s}:{a}"], out[f"{s}:count_cat"]) for s, a in SUMMARIES]
                    out["correct"] = all(
                        "error" not in got and ("error" in cube or got["hover_points"] == cube["hover_points"])
                        for got, cube in pairs
                    )
                elif scenario == "selection_render":
                    out = page.evaluate(
                        "(a) => bench.selectionRender(a)",
                        {
                            "backend": backend,
                            "width": args.width,
                            "height": args.height,
                            "extent": ctx["extent"],
                            "polygon": ctx["polygon"],
                            "repeats": args.repeats,
                        },
                    )
                    exp = ctx["lasso_expected"]
                    out["expected"] = exp
                    # Every row in the view is counted once; the selected side is the lasso.
                    out["correct"] = (
                        out["split_total"] == ctx["finite"]
                        and out["split_selected"] == out["selected"]
                        and abs(out["selected"] - exp) <= max(2, n // 1_000_000)
                    )
                elif scenario == "predicate":
                    out = page.evaluate(
                        "(a) => bench.predicate(a)",
                        {
                            "backend": backend,
                            "polygon": ctx["polygon"],
                            "codes": PREDICATE_CODES,
                            "repeats": args.repeats,
                        },
                    )
                    exp, exp_q = ctx["predicate_expected"]
                    out["predicate_expected"] = exp
                    out["query_expected"] = exp_q
                    # The predicate is exact; the lasso part can differ within float32
                    # rounding of an edge.
                    out["correct"] = out["predicate_selected"] == exp and abs(out["query_selected"] - exp_q) <= max(
                        2, n // 1_000_000
                    )
                else:
                    out = page.evaluate(
                        "(a) => bench.lasso(a)",
                        {"backend": backend, "polygon": ctx["polygon"], "repeats": args.repeats},
                    )
                    exp = ctx["lasso_expected"]
                    out["expected"] = exp
                    # Points within float32 rounding of an edge can land either way.
                    out["correct"] = abs(out["selected"] - exp) <= max(2, n // 1_000_000)
            runs.append(out)
        except Exception as e:  # noqa: BLE001 (any failure becomes an error result)
            msg = str(e).splitlines()[0]
            if errors:
                msg += f" (page errors: {errors[:3]})"
            return result(scenario, backend, n, "error", error=msg, runs=runs)
        finally:
            with contextlib.suppress(Exception):
                page.close()
    return fold_runs(scenario, backend, n, name, unit, runs)


def fold_runs(scenario, backend, n, name, unit, runs):
    """Folds per-page run dicts into one scenario result, turning missing metrics into an error."""
    values = [r[name] for r in runs]
    if any(v is None for v in values):
        sub_errors = [sub["error"] for r in runs for sub in r.values() if isinstance(sub, dict) and "error" in sub]
        msg = sub_errors[0] if sub_errors else f"missing metric {name}"
        return result(scenario, backend, n, "error", error=msg, runs=runs)
    value = float(np.median(values))
    correct = all(r.get("correct", True) for r in runs)
    return result(
        scenario,
        backend,
        n,
        "ok" if correct else "wrong",
        metric={"name": name, "value": value, "unit": unit, "runs": values},
        goal=judge(scenario, backend, n, value),
        runs=runs,
    )


def suite(args):
    sizes = sorted({int(s) for s in args.sizes})
    if any(not 0 < n <= MAX_POINTS for n in sizes):
        sys.exit(f"sizes must be in (0, {MAX_POINTS:.0e}]")
    if max(sizes) > MEM_CHECK_POINTS:
        avail = mem_available_gb()
        if avail < MEM_GB:
            sys.exit(f"{avail:.1f} GB available, runs above 1e6 points need {MEM_GB} GB")
    data, cols, rows, sums = open_data(args.data, max(sizes), args.generate_into)
    derived = {}
    srv, base = server(cols, derived)
    from playwright.sync_api import sync_playwright

    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=browser_utils.GPU_ARGS)
        page = browser.new_page()
        page.goto(f"{base}/blank.html")
        adapter = page.evaluate(browser_utils.ADAPTER_JS)
        page.close()
        software = adapter is not None and browser_utils.is_software_adapter(adapter)
        if adapter is None:
            gpu_skip = "no WebGPU adapter"
        elif software and os.environ.get("DATASHADER_TEST_SOFTWARE_GPU") != "1":
            gpu_skip = f"software adapter ({browser_utils.describe_adapter(adapter)})"
        else:
            gpu_skip = None
        for n in sizes:
            ext, finite = extent(cols, n)
            ncat = int(np.max(cols["cat_u8"][:n])) + 1
            poly = lasso_polygon(ext)
            ctx = {"extent": ext, "finite": finite, "ncat": ncat, "polygon": poly}
            for scenario in args.targets:
                spec = TARGETS[scenario]
                if scenario.endswith("_quantized") and "quant" not in ctx:
                    codes, origin, step = quantize(cols["x_f32"][:n], cols["y_f32"][:n])
                    derived["xy_q"] = codes
                    ctx["quant"] = {"origin": origin, "step": step}
                if scenario in ("lasso", "selection_render", "predicate") and "inside" not in ctx:
                    x = np.asarray(cols["x_f32"][:n], np.float64)
                    y = np.asarray(cols["y_f32"][:n], np.float64)
                    ctx["inside"] = inside(x, y, poly)
                    ctx["lasso_expected"] = int(ctx["inside"].sum())
                if scenario == "predicate" and "predicate_expected" not in ctx:
                    hit = np.isin(cols["cat_u8"][:n], PREDICATE_CODES)
                    ctx["predicate_expected"] = (int(hit.sum()), int((hit & ctx["inside"]).sum()))
                for backend in args.backends:
                    if "pending" in spec:
                        r = result(scenario, backend, n, "pending", blocked_by=spec["pending"])
                    elif backend in spec.get("pending_for", {}):
                        why = spec["pending_for"][backend]
                        r = result(scenario, backend, n, "pending", blocked_by=why)
                    elif backend in spec.get("unsupported", {}):
                        why = spec["unsupported"][backend]
                        r = result(scenario, backend, n, "unsupported", error=why)
                    elif backend == "webgpu" and gpu_skip:
                        r = result(scenario, backend, n, "skipped", error=gpu_skip)
                    else:
                        t = time.perf_counter()
                        r = run_scenario(browser, base, scenario, backend, n, args, ctx)
                        r["wall_s"] = round(time.perf_counter() - t, 2)
                    if r["status"] == "pending" and n in spec["sizes"]:
                        r["goal"] = judge(scenario, backend, n, None)
                    print(json.dumps({k: v for k, v in r.items() if k != "runs"}), flush=True)
                    results.append(r)
        version = browser.version
        browser.close()
    srv.shutdown()
    srv.server_close()
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git": git_info(),
        "machine": machine(),
        "browser": {"name": "chromium", "version": version, "args": browser_utils.GPU_ARGS},
        "adapter": adapter,
        "data": {
            "path": str(data),
            "rows": rows,
            "sha256": sums,
        },
        "config": {
            "sizes": sizes,
            "backends": args.backends,
            "targets": args.targets,
            "canvas": [args.width, args.height],
            "frames": args.frames,
            "pan_zoom_agg": args.agg,
            "pan_zoom_shading": args.shading,
            "runs": args.runs,
            "workers": args.workers,
            "lasso_repeats": args.repeats,
            "network_mbits": args.mbits,
            "network_latency_ms": args.latency_ms,
        },
        "results": results,
    }


# ----------------------------------------------------------------------------------- report


def fmt(r):
    if r is None:
        return ""
    if r["status"] == "pending":
        return f"pending ({r['blocked_by']})"
    if r["status"] == "unsupported":
        return "not planned"
    if r["status"] != "ok":
        return f"{r['status']}: {r.get('error', 'wrong result')}"[:60]
    m = r["metric"]
    v = m["value"]
    text = f"{v:.0f} {m['unit']}" if v >= 10 else f"{v:.1f} {m['unit']}"
    if r.get("goal"):
        g = r["goal"]
        text += f" ({'meets' if g['met'] else 'misses'} {g['op']}{g['value']})"
    return text


def markdown(doc):
    """The target table: one row per target and size, one column per backend."""
    backends = doc["config"]["backends"]
    lines = [
        "| target | points | " + " | ".join(backends) + " |",
        "|---|---:|" + "---|" * len(backends),
    ]
    by = {(r["target"], r["n"], r["backend"]): r for r in doc["results"]}
    for scenario in doc["config"]["targets"]:
        for n in doc["config"]["sizes"]:
            cells = [fmt(by.get((scenario, n, b))) for b in backends]
            lines.append(f"| {TARGETS[scenario]['title']} | {n:.0e} | " + " | ".join(cells) + " |")
    m = doc["machine"]
    a = doc.get("adapter")
    adapter = " ".join(v for k in ("vendor", "architecture", "description") if (v := (a or {}).get(k)))
    lines.append("")
    lines.append(
        f"{m.get('cpu')}, {m.get('ram_gb')} GB RAM, {m.get('gpu') or 'GPU unknown'}, "
        f"WebGPU adapter: {adapter or 'none'}, "
        f"Chromium {doc['browser']['version']}, commit {doc['git']['commit'][:7]}"
        f"{' (dirty)' if doc['git']['dirty'] else ''}."
    )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", type=float, nargs="+", default=[1e6, 1e7])
    p.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    p.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    p.add_argument("--data", type=Path, help="directory with x_f32/y_f32/cat_u8 .npy files")
    p.add_argument("--generate-into", type=Path, default=Path("~/scratch/bench-targets").expanduser())
    p.add_argument("--out", type=Path, help="JSON output (default: <data>/results/...)")
    p.add_argument("--workers", type=int, help="worker pool size (default: cores, at most 8)")
    p.add_argument("--width", type=int, default=1200)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--frames", type=int, default=30, help="views in the pan/zoom path")
    p.add_argument("--agg", choices=["count", "count_cat", "color_sum"], default="count", help="pan/zoom agg")
    p.add_argument(
        "--shading",
        choices=["mix", "predominance", "entropy"],
        default="mix",
        help="pan/zoom count_cat shading",
    )
    p.add_argument("--repeats", type=int, default=10, help="lassos timed after the first")
    p.add_argument("--runs", type=int, default=2, help="fresh pages per scenario")
    p.add_argument("--mbits", type=float, default=100.0, help="load bandwidth, Mbit/s")
    p.add_argument("--latency-ms", type=float, default=20.0)
    p.add_argument("--page-timeout", type=float, default=600.0, help="seconds")
    p.add_argument("--markdown", type=Path, help="print the table for a results file and exit")
    args = p.parse_args(argv)
    if args.markdown:
        print(markdown(json.loads(args.markdown.read_text())))
        return None
    doc = suite(args)
    out = args.out or (
        Path(doc["data"]["path"])
        / "results"
        / f"targets-{doc['machine']['hostname']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    print(markdown(doc))
    print(f"wrote {out}")
    return doc


if __name__ == "__main__":
    main()
