"""Histogram zoom latency in headless Chromium and on a local Bokeh server.

After pixi run build, build-npm and build-js, from the repository root:

    scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 180 \
        pixi run python benchmarks/bokeh/bench_histogram.py
"""

import shutil
import sys
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "python/datashader-bokeh/tests"))

from browser_utils import ADAPTER_JS, GPU_ARGS, check_real_gpu, describe_adapter  # noqa: E402
from helpers import bokeh_serve, open_page  # noqa: E402

APP = """
from pathlib import Path
import numpy as np
from bokeh.plotting import curdoc, figure
from datashader_bokeh import add_histogram

x = np.fromfile(Path(__file__).parent / "static/x.bin", dtype=np.float64)
p = figure(x_range=(0, 1))
add_histogram(p, {"x": x}, "x", bins=200, server_threshold=0)
curdoc().add_root(p)
"""

# Only the benchmark downloads x, so the two client backends bin the same rows
# as the server. The renderer itself has an empty data source.
MEASURE = """async () => {
    const ds = await import('/histogram/static/bundle.mjs')
    const x = new Float64Array(await (await fetch('/histogram/static/x.bin')).arrayBuffer())
    const ranges = Array.from({length: 25}, (_, i) => {
        const half = 0.5 * 0.96**(i+1)
        return [0.5-half, 0.5+half]
    })
    const baseline = (await ds.gpuStats()).liveBuffers
    const times = {webgpu: [], wasm: [], server: []}
    const counts = []
    function check(i, data) {
        if (data.length !== 200 || data.some((n, k) => n !== counts[i][k]))
            throw Error('different counts at step ' + i)
    }
    for (const backend of ['webgpu', 'wasm']) {
        const h = await ds.uploadHistogram(x, {backend})
        try {
            if (h.backend !== backend) throw Error(backend + ' unavailable')
            for (const [i, [lo, hi]] of ranges.entries()) {
                const t = performance.now()
                const data = await h.rebin(200, lo, hi)
                times[backend].push(performance.now()-t)
                if (backend === 'webgpu') counts.push(data)
                else check(i, data)
            }
        } finally {
            h.destroy()
        }
    }
    if ((await ds.gpuStats()).liveBuffers !== baseline) throw Error('GPU buffer leak')
    const {view, r} = __ds()
    for (const [i, [start, end]] of ranges.entries()) {
        view.frame.x_range.setv({start, end})
        while (r.bars.xr[0] !== start || r.bars.xr[1] !== end || !r.has_finished())
            await new Promise(requestAnimationFrame)
        // Renderer timestamps bracket the request and decoded response, not the debounce or paint.
        const ms = r.stats.stages.at(-1).exact_ms
        if (ms == null) throw Error('no exact response')
        times.server.push(ms)
        check(i, r.bars.data)
    }
    return times
}"""


def measure(browser, n):
    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "histogram"
        static = app / "static"
        static.mkdir(parents=True)
        (app / "main.py").write_text(APP)
        shutil.copyfile(ROOT / "js/datashader-js/dist/datashader-wasm.min.mjs", static / "bundle.mjs")
        np.random.default_rng(42).random(n).tofile(static / "x.bin")
        with bokeh_serve(app, probe="/static/bundle.mjs") as (url, _):
            page = open_page(browser, url)
            try:
                info = page.evaluate(ADAPTER_JS)
                if not info:
                    raise RuntimeError("No WebGPU adapter")
                check_real_gpu(info)
                print(f"Chromium {browser.version}, {describe_adapter(info)}, {n:,} rows")
                times = page.evaluate(MEASURE)
                for name, steps in times.items():
                    print(f"  {name}: {median(steps[5:]):.2f} ms")
                assert not page.errors, page.errors
            finally:
                page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GPU_ARGS)
        for n in (1_000_000, 10_000_000):
            measure(browser, n)
        browser.close()
