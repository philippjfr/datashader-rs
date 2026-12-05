# datashader-rs: rules for agents

See PLAN.md for the layout and phases. Packages: crates datashader-core, datashader-metal, datashader-wasm; npm datashader-js, datashader-wasm; PyPI datashader-rs, datashader-bokeh.

## Safety (an earlier CPU/GPU experiment crashed this machine; cause unknown)
- Run every browser test, Playwright script or server through `scripts/browser-lock.sh`, so only a few Chromium and server runs share the machine (3 slots on Linux, 1 on macOS; `DSW_LOCK_SLOTS` overrides). Use `scripts/browser-lock.sh --exclusive` for benchmarks and anything timing- or GPU-sensitive. Servers in tests bind free ports, never fixed ones. Wrap anything that could hang in `./to.sh SECS cmd...` (macOS has no `timeout`), e.g. `scripts/browser-lock.sh ./to.sh 600 pixi run pytest tests -v`.
- Run `scripts/check-mem.sh 8` before any run above 1e6 points. Tests stay at or below 5e6 points (2e7 only for the Panel app demo).
- WGSL and Metal kernels: bounded loops only, every index bounds-checked.
- Leave alone: unrelated chromium processes, any `tests/ui` pytest process, the Panel demo on port 5077 and the Bokeh server on 5078 (both run from the original directories in ~/development).
- The original directories ~/development/datashader-{js,rs,metal,bokeh} are read-only references. Do not edit them.

## Environment
- Rust from `~/.cargo/bin` (rustc 1.94, wasm32-unknown-unknown target, wasm-pack 0.15). Python and Node from pixi (conda-forge, osx-arm64).
- Tests compare with datashader from conda-forge, not a local checkout.
- WebGPU in headless Chromium needs pages served from localhost and platform flags: `--enable-unsafe-webgpu --use-angle=metal --enable-features=Vulkan` on macOS, `--enable-unsafe-webgpu --ignore-gpu-blocklist --use-angle=vulkan --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan` on Linux. Use `GPU_ARGS` from `js/datashader-js/tests/conftest.py` rather than copying them.
- The Bokeh extension API is not stable across minor versions; target Bokeh 3.10 explicitly.

## Working
- Each agent works in its own worktree and branch, commits with clear messages, and never pushes, publishes or creates remote repositories.
- No AI attribution in commit messages (no Co-Authored-By trailers).
- Comments explain non-obvious logic or design decisions only.
- READMEs are written for users; experiment logs and benchmark notes go under docs/notes/.
