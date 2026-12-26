"""The esbuild bundles (dist/datashader.mjs and the minified one) behave like src/.

`ds_page` is overridden here to import a bundle, so the comparisons imported from the other
modules run unchanged against it. Build first: `npm run build` (or `pixi run -e js test-js-bundle`).
To run the whole suite against a bundle, set DATASHADER_JS_MODULE=dist/datashader.mjs.
"""

import pytest

from browser_utils import JS_ROOT
from conftest import BUNDLES, open_ds_page
from test_backends import test_custom_backend_is_selectable  # noqa: F401
from test_categorical import (  # noqa: F401
    test_count_cat_matches_datashader,
    test_end_to_end_gpu_shade_matches_cpu,
)
from test_datashader_js import test_aggregate_matches_datashader  # noqa: F401
from test_gpu_shade import test_gpu_shade_matches_cpu_after_gpu_aggregation
from test_spread import test_aggregate_spread_categorical_layers  # noqa: F401

# test_gpu_shade needs WebGPU through a module-level mark, which does not travel with the import.
test_gpu_shade_matches_cpu_after_gpu_aggregation = pytest.mark.usefixtures("require_webgpu")(
    test_gpu_shade_matches_cpu_after_gpu_aggregation
)


@pytest.fixture(params=BUNDLES, ids=["bundle", "minified"])
def bundle(request):
    return request.param


@pytest.fixture
def ds_page(browser_gpu, static_server, bundle):
    page = open_ds_page(browser_gpu, static_server, bundle)
    yield page
    page.close()


def test_bundle_is_self_contained(bundle):
    """No import statements or sibling-file fetches survive in the bundle."""
    text = (JS_ROOT / bundle).read_text()
    assert "import.meta" not in text
    assert "import(" not in text
    assert not any(line.lstrip().startswith("import ") for line in text.splitlines())


def test_exports_match_src(ds_page, static_server):
    """The bundle exports exactly what src/datashader.js exports."""
    names = ds_page.evaluate(
        f"""async () => {{
          const src = await import('{static_server}/src/datashader.js');
          return [Object.keys(src).sort(), Object.keys(ds).sort()];
        }}"""
    )
    assert names[0] == names[1]
    assert "Canvas" in names[1] and "registerBackend" in names[1]


def test_cpu_pipeline_identical_to_src(ds_page, static_server):
    """Aggregate, shade, spread and categorical shade give byte-identical output to src/."""
    res = ds_page.evaluate(
        f"""async () => {{
          const src = await import('{static_server}/src/datashader.js');
          let seed = 7;
          const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
          const n = 50000;
          const x = Float64Array.from({{length: n}}, () => rnd() * 2 - 1);
          const y = Float64Array.from({{length: n}}, () => rnd() * 2 - 1);
          const v = Float64Array.from({{length: n}}, () => rnd());
          const c = Uint8Array.from({{length: n}}, () => Math.floor(rnd() * 4));
          async function run(m) {{
            const cv = new m.Canvas({{width: 80, height: 60, xRange: [-1, 1], yRange: [-1, 1], backend: 'cpu'}});
            const out = [];
            for (const agg of ['count', 'mean', 'max']) {{
              const a = await cv.points(x, y, {{agg, values: v}});
              out.push(Array.from(a.data));
              const img = m.shade(a, {{how: 'eq_hist', spread: {{mode: 'dynspread', maxPx: 2}}}});
              out.push(Array.from(img.data));
            }}
            const cat = await cv.points(x, y, {{agg: 'count_cat', categories: c, ncat: 4}});
            out.push(Array.from(m.shade(cat, {{how: 'log', background: '#000000'}}).data));
            return JSON.stringify(out);
          }}
          return [await run(src), await run(ds)];
        }}"""
    )
    assert res[0] == res[1]
