import pytest

from conftest import enable_wasm


@pytest.mark.parametrize("backend", ["webgpu", "wasm", "cpu"])
def test_histogram(ds_page, webgpu_available, backend):
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("WebGPU not available")
    if backend == "wasm":
        enable_wasm(ds_page)
    result = ds_page.evaluate(
        """async backend => {
          const base = (await ds.gpuStats())?.liveBuffers;
          const x = Float64Array.of(-1, -0, 0, .5 - Number.EPSILON, .5, 1, NaN, 1.1, .2);
          const categories = Int32Array.of(0, 1, 0, 0, 0, 1, 1, 0, -1);
          const h = await ds.uploadHistogram(x, {backend, categories, ncat: 2});
          const first = await h.rebin(2, 0, 1);
          const next = await h.rebin(1, .5, 1);
          h.destroy();
          return [
            h.backend,
            first instanceof Float64Array && next instanceof Float64Array,
            [...first],
            [...next],
            (await ds.gpuStats())?.liveBuffers === base,
          ];
        }""",
        backend,
    )
    assert result == [backend, True, [2, 1, 1, 1], [1, 1], True]
