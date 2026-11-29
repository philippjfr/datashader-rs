# Pyodide notes (2026-11-29)

## datashader-bokeh

datashader-bokeh is a pure-Python wheel whose `dist/` carries the built BokehJS extension with datashader-js and the `.wasm` inlined, so `micropip.install` of the wheel (plus `bokeh>=3.10,<3.11` from PyPI, which brings Jinja2, narwhals, numpy, Pillow, PyYAML and xyzservices from Pyodide's lockfile; Bokeh skips tornado on emscripten) is all it needs. `examples/pyodide` is the proof: Pyodide 314.0.7 from jsDelivr, Bokeh 3.10.2 from PyPI, 1e6 points from numpy.

Bokeh has no Pyodide-specific embedding path. Its options in the browser:

- `json_item(fig)` plus `Bokeh.embed.embed_item` on the page (what Bokeh documents for PyScript). The page must load BokehJS at the exact version micropip installed, and every extension before embedding, or BokehJS fails with "Model 'datashader_bokeh....DatashaderRenderer' does not exist". `bokeh.embed.bundle.bundle_for_objs_and_resources([fig], CDN)` returns both: `js_files` is BokehJS on cdn.bokeh.org at the installed version, and `js_raw` holds the extension's source read from the wheel in Pyodide's file system (inlined because the package has no `package.json`, so Bokeh has no CDN URL for it). The example loads `js_files` with `<script src>`, appends each `js_raw` as an inline `<script>`, then calls `embed_item`. This is the path the README documents.
- `file_html(fig, CDN)` into an `<iframe srcdoc>` works without any script handling (the extension is inlined into the HTML) but loads BokehJS a second time inside the frame and needs the frame sized by hand. `srcdoc` frames inherit the parent's origin and secure context, so WebGPU still works.
- Panel in Pyodide (`pn.pane.Bokeh`) is out of scope here; Panel's convert step decides which extension resources the page loads.

`DatashaderRenderer` used to register Python `on_change` callbacks (to re-encode string categories), which made every `save`, `file_html` and `json_item` log Bokeh's "real Python callbacks cannot work" warning; in Pyodide that lands on the console as an error-level message. It now hooks `__setattr__` instead.

Timings in headless Chromium on an M-series Mac, with every page load fetching Pyodide, numpy and Bokeh again: page load to first frame 5.5 to 6.5 s at 1e6 points on WebGPU, WASM and CPU. The whole slow test (three page loads, datashader reference, hover checks) took 54 s locally.

## Panel example

`examples/panel/manual_tests/build_pyodide.py` used to stage the five datashader-js source modules and the datashader-wasm inline glue next to the component, which inlined them into one module scope. It now stages the packaged bundle (`js/datashader-js/dist/datashader-wasm.min.mjs`, 197 kB with the `.wasm` embedded) and the component imports it from a blob URL with a top-level `await` (Panel imports component modules with `import()`, so that is allowed). The Pyodide build thereby exercises the artifact npm users get, ships one file instead of six, and the list of modules no longer has to be kept in two places. `panel serve` keeps inlining `src/`, so the Panel tests still run against the sources without a build step. Once datashader-js is on npm, `_importmap` pointing at the CDN copy of the bundle could replace both paths.

## datashader-rs as a Pyodide wheel

Feasible, not worth it yet; left as a follow-up.

What it would take:

- Toolchain: `pyodide-build` pins everything per Pyodide ABI (`pyodide config get emscripten_version`, `rust_toolchain`, `rustflags`). For Python 3.14 (`pyemscripten_2026_0`) that is Emscripten 5.0.3 and a pinned Rust nightly with `-Z` flags for wasm exception handling, not the stable rustc the rest of the workspace uses. maturin builds it for `wasm32-unknown-emscripten` given those; pydantic-core's CI does exactly this with `maturin-action` and `setup-emsdk` and tests the wheel in a `pyodide venv`.
- abi3 buys nothing: a Pyodide release embeds one CPython, and the platform tag already pins the ABI, so it is one wheel per Pyodide ABI (Python 3.12, 3.13 and 3.14 would be three builds). pyo3 accepts `abi3-py310` on emscripten, it just does not shrink the matrix.
- Threads: Pyodide runs without pthreads, so rayon's global pool cannot start. datashader-py enables datashader-core's `parallel` feature unconditionally; it would move under `[target.'cfg(not(target_os = "emscripten"))'.dependencies]` so the emscripten build runs every kernel on the calling thread, as datashader-wasm does. Metal is already macOS-only.
- Distribution: PEP 783 is accepted and PyPI takes `pyemscripten_*_wasm32` wheels, so micropip could install it from PyPI like any other wheel. Maturin releases up to 1.13 still write the older `pyodide_*` tag for 3.12 and 3.13 and need `MATURIN_PYEMSCRIPTEN_PLATFORM_VERSION` set.
- CI cost: one Linux job per Python version, roughly the Rust job's time plus the emsdk download, and a release job alongside `release-datashader-rs.yml`.

Why not now: in the browser, aggregation already runs client side in datashader-js (WebGPU, or the same datashader-core compiled to wasm32-unknown-unknown with its own threads-free build). Shipping points from Pyodide's numpy to datashader-js is a copy into a typed array; aggregating them in Python first would be single-threaded on the thread that also runs the UI, and would need an image round trip for every pan and zoom. The case it would serve is Python code that wants datashader-style aggregates as arrays inside Pyodide (HoloViews' `rasterize` in a Pyodide app, say), where datashader itself cannot run because numba is not available in Pyodide. That is a real gap, but nobody has asked for it, and the cost is a nightly toolchain and an ABI matrix to maintain. If it is picked up: gate rayon on the target, add a `pyemscripten` CI job modelled on pydantic-core's, and run the existing pytest suite in a `pyodide venv` with the Metal and threading tests skipped.
