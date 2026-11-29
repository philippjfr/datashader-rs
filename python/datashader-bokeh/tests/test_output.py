"""Standalone output: one self-contained HTML file with INLINE resources, and CDN mode."""

import re

import pytest
from bokeh.embed import file_html
from bokeh.io import save
from bokeh.resources import CDN, INLINE

import datashader_bokeh
from conftest import static_server
from demo import make_figure
from helpers import BACKENDS, FRAME_JS, open_page

EXT_JS = datashader_bokeh.__file__.replace("__init__.py", "dist/datashader_bokeh.min.js")


def test_extension_is_bundled():
    js = open(EXT_JS).read()
    assert "DatashaderRenderer" in js
    # datashader-js is linked into the bundle, not fetched at runtime.
    assert "registerBackend" in js
    assert "import(" not in js
    # The WASM backend is bundled with the .wasm inlined, and the URL-based loader is not.
    assert "\"AGFzbQ" in js  # base64 of the "\\0asm" magic
    assert "import.meta" not in js


@pytest.mark.parametrize("backend", BACKENDS)
def test_saved_html_renders_from_an_empty_directory(browser, tmp_path, backend):
    """bokeh.io.save with INLINE resources writes one file that renders with nothing else served.

    The wasm backend instantiates the module embedded in the bundle, without a fetch.
    """
    fig, _, _ = make_figure(100_000, 600, 400, backend=backend)
    out = tmp_path / "site"
    out.mkdir()
    save(fig, out / "plot.html", resources=INLINE, title="standalone")
    assert [p.name for p in out.iterdir()] == ["plot.html"]
    url, served, srv = static_server(out)
    requested = []
    try:
        pg = open_page(browser, f"{url}/plot.html", requests=requested)
        try:
            geo = pg.evaluate(FRAME_JS)
            assert geo["stats"]["frames"] >= 1
            assert geo["active_backend"] == backend
            assert not pg.errors, pg.errors
        finally:
            pg.close()
    finally:
        srv.shutdown()
        srv.server_close()
    assert [p for p in served if p != "/favicon.ico"] == ["/plot.html"]
    assert [r for r in requested if not r.startswith(("data:", "blob:"))] == [f"{url}/plot.html"]


def test_cdn_resources_inline_the_extension():
    """In CDN mode BokehJS comes from cdn.bokeh.org; the extension, which is not on npm, is inlined."""
    fig, _, _ = make_figure(1000, 300, 200)
    html = file_html(fig, CDN, "cdn")
    srcs = re.findall(r'<script[^>]+src="([^"]+)"', html)
    assert srcs and all(s.startswith("https://cdn.bokeh.org/bokeh/release/bokeh-") for s in srcs), srcs
    assert "unpkg.com" not in html
    assert "registerBackend" in html
