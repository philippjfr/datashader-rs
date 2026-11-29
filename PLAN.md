# datashader-web: plan

Goal: turn the four experiments (datashader-js, datashader-rs, datashader-metal, datashader-bokeh) into one project that publishes Rust crates to crates.io, a WASM build plus the JS library to npm, and Python packages (Rust wheels and a prebuilt Bokeh extension) to PyPI.

## Layout: one monorepo

```
datashader-web/                     (git repo; originals in ~/development stay untouched)
  Cargo.toml                        cargo workspace
  pixi.toml                         one pixi workspace, features per component
  package.json                      npm workspaces (js/, wasm pkg, bokeh extension)
  to.sh, scripts/browser-lock.sh    timeout wrapper; global lock for browser/server runs
  crates/
    datashader-core/                pure Rust kernels (core.rs, layout.rs, tiled.rs, auto.rs); rayon behind a "parallel" feature
    datashader-metal/               Metal backend, depends on core for mapping/reduction types (macOS only)
    datashader-wasm/                wasm-bindgen bindings to core -> npm @holoviz/datashader-wasm
    datashader-py/                  PyO3 bindings -> PyPI datashader-rs (module datashader_rs), optional metal feature/wheel
  js/datashader/                    datashader.js, gpu_shade, gpu_spread, cmaps (source of truth, moved from datashader-js)
                                    -> npm @holoviz/datashader-js: ESM, .d.ts generated from JSDoc, optional WASM CPU backend
  python/datashader-bokeh/          DatashaderRenderer + bokeh build extension bundling datashader-js -> PyPI datashader-bokeh
  python/datashader-panel/          (later) the Panel JSComponent, built on the same npm package
  examples/                         demo.py, server_app, Panel app, Pyodide build
  .github/workflows/                ci.yml, release-*.yml
```

Why a monorepo: the JS copies already drifted risk-wise (four files copied by hand), the Rust kernels are duplicated between rs and metal, and the WASM and Bokeh bundle both depend on sibling packages at build time. One repo with workspaces makes those dependencies path links instead of copies, and one tag scheme can release each package independently (`core-v0.1.0`, `js-v0.1.0`, `bokeh-v0.1.0`, ...).

## Phases

### Phase 0: bootstrap (me, sequential)
- Create the repo, copy sources in (no .pixi, target, caches, screenshots, 11 MB demo.html), import commit "Import experiments as-is".
- Workspace Cargo.toml, root pixi.toml, root package.json skeletons; to.sh and a browser lock wrapper.
- CLAUDE.md / AGENTS.md for the repo with the safety rules (5e6 test cap, free-memory check, one browser and one server at a time via the lock, bounded WGSL loops, don't touch unrelated chromium/pytest processes, don't stop the 5077 and 5078 servers).
- Commit, then the agents branch from it in worktrees.

### Phase 1 (parallel)
- Agent R, Rust crates: split datashader-rs into datashader-core + datashader-py; make datashader-metal depend on core instead of re-implementing mapping; crate metadata (license BSD-3, repository, docs, keywords), `cargo publish --dry-run` for core and metal, maturin wheel builds, Rust and pytest suites green. No browser needed.
- Agent J, JS package: js/datashader as an npm package (package.json with `exports`, `files`, `sideEffects`), JSDoc -> `.d.ts` via tsc, an esbuild ESM bundle plus unbundled modules, move the datashader-js test suite to run against the package, `npm pack --dry-run`. Uses the browser lock.

### Phase 2 (parallel, after phase 1 merges)
- Agent W, WASM: datashader-wasm with wasm-bindgen (`wasm-pack build --target web`), zero-copy Float32/Float64 views into WASM memory, exposed as an optional CPU backend in datashader.js (`backend: 'wasm'`, lazily loaded; JS CPU path stays as last resort). Tests: parity with datashader and the JS CPU backend; benchmark WASM vs JS CPU so `auto` only prefers WASM where it's faster. Threads/SIMD as a measured follow-up, not v0.1.
- Agent B, Bokeh bundle: `bokeh build` extension in python/datashader-bokeh with package.json depending on the workspace @holoviz/datashader-js, so the bundle contains datashader.js and `file_html`/`save` output is self-contained with no static route. Python packaging (hatchling with a build hook that runs `bokeh build`, built `dist/datashader_bokeh.min.js` included in the wheel), `module_url` and runtime-compile path removed, tests ported, pinned to Bokeh 3.10 with an explicit version check because the extension API isn't stable across minors.

### Phase 3: CI and release (one agent, then my review)
- ci.yml: cargo fmt/clippy/test (linux, macOS), wasm build, npm build + node-level tests, Python tests with CPU backend in headless Chromium on linux (GPU tests are local-only, marked `gpu`), bokeh build check.
- Release workflows triggered by per-package tags: crates.io (trusted publishing), npm with provenance, PyPI trusted publishing via maturin-action (wheels for linux x86_64/aarch64, macOS arm64/x86_64, windows; metal feature macOS only) and a pure wheel for datashader-bokeh.
- Version 0.1.0 for everything, CHANGELOG per package, READMEs rewritten for users rather than as experiment logs (the experiment notes move to docs/notes/).
- Final dry runs locally. Nothing is published until you say so.
- Status (2026-11-29): done locally, not yet run on GitHub. `.github/workflows/ci.yml` plus `release-crates.yml`, `release-npm.yml`, `release-datashader-rs.yml`, `release-datashader-bokeh.yml` (actionlint clean); `scripts/release-check.sh` runs every dry run; the js and panel environments moved into the root pixi.toml; root README, CONTRIBUTING (release steps and the one-time trusted-publisher setup) and a CHANGELOG per package. Tags are `<package>-v<version>` (e.g. `datashader-core-v0.1.0`), not the short names above.

### Phase 4: feature work (from the open list, after release plumbing)
1. sum/mean/min/max tests against datashader in the Bokeh renderer.
2. count_cat and spread/dynspread as renderer properties.
3. Device-loss recovery ported into the view.
4. Append-only upload for streaming.
5. Hover/hit testing (design spike first: invisible companion glyph vs custom hover model vs GPU nearest-point query).
6. Pyodide: datashader-bokeh is pure Python so it works once the bundle is self-contained; a Pyodide wheel of datashader-rs is optional.
7. Datashader colormap parity (generate cmaps.js from datashader/colorcet lists, keep matplotlib ones under their own names).

## Coordination rules for agents
- Each agent works in its own git worktree and branch, commits with clear messages, and reports back; I review the diff and merge to main.
- Browser tests and servers only through `scripts/browser-lock.sh` so at most one Chromium and one server run at a time across agents.
- Free-memory check before any run above 1e6 points; 5e6 cap in tests.
- No publishing, no pushing, no repo creation by agents.

## Decisions (2026-11-29)
- Home: github.com/philippjfr/datashader-web (personal account first, may move to holoviz later). The repo stays local until CI is ready to run, then gets pushed as a private repo.
- Names: crates datashader-core, datashader-metal, datashader-wasm; npm datashader-js, datashader-wasm (unscoped, since a personal account has no @holoviz scope); PyPI datashader-rs, datashader-bokeh.
- Publishing: stop at dry runs; Philipp triggers the first real publish.
- Scope: phases 0-3, then phase 4 in order.
- JS source of truth: js/datashader-js (the Bokeh copies were byte-identical to datashader-js on 2026-11-29).
