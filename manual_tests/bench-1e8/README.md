# 1e8-point benchmarks

Manual benchmarks behind `docs/notes/bench-1e8.md`. They are an exception to the 5e6-point
test cap and must never become part of a test suite. Each run needs 24 GB available
(`scripts/check-mem.sh 24`) and, for anything on the GPU, the `LOCK-gpu` hub lock.

1. Data (about 4 GB in `~/scratch/bench-1e8`, override with `BENCH_DATA`):
   `pixi run --frozen -e rust python -I manual_tests/bench-1e8/gen_data.py`
2. Rust paths (core CPU, CUDA, native wgpu, spatial index, selection bitmask). The crate is
   outside the workspace and pins the open PR branches by commit. `build.sh` builds it twice
   into `target-a` and `target-b`, `run.sh BIN [POINTS]` runs both builds and a memory pass:

   ```
   cd manual_tests/bench-1e8/rust && ../../../scripts/to.sh 3000 ./build.sh
   ./run.sh cpu        # also: cuda, wgpu, index, selection
   LD_LIBRARY_PATH=/usr/local/cuda/lib64 ./run.sh cuda   # NVRTC from the CUDA toolkit
   ```
3. Python datashader:
   `scripts/to.sh 3600 pixi run --frozen -e rust python -I manual_tests/bench-1e8/bench_datashader.py`
   (add `--mem` with `MALLOC_MMAP_THRESHOLD_=65536` for the memory column).
4. Browser (needs `pixi run -e wasm build-wasm` first):
   `scripts/browser-lock.sh scripts/to.sh 3600 pixi run --frozen -e js python manual_tests/bench-1e8/bench_browser.py`
