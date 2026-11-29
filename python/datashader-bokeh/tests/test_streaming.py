"""Streaming writes only the new rows into the resident points, including rollover."""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from demo import make_data
from helpers import FRAME_JS, WAIT_FRAMES_GT, compare, grab_frame, open_page, reference

# The wasm backend has no Points.write; it is covered by test_wasm_streams_upload_in_full.
BACKENDS = [pytest.param("webgpu", marks=pytest.mark.gpu), "cpu"]

N0 = 200_000
CHUNK = 50_000


def chunks(count, seed):
    x, y, v = make_data(CHUNK * count, seed=seed)
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 3, len(x)).astype(np.int16)
    return [
        {"x": x[i : i + CHUNK], "y": y[i : i + CHUNK], "v": v[i : i + CHUNK], "cat": cat[i : i + CHUNK]}
        for i in range(0, len(x), CHUNK)
    ]


def build_page(backend, server, pages_dir):
    x, y, v = make_data(N0)
    cat = np.random.default_rng(3).integers(0, 3, N0).astype(np.int16)
    data = {"x": x, "y": y, "v": v, "cat": cat}
    source = ColumnDataSource(data)
    fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-3, 4))
    fig.renderers.append(
        DatashaderRenderer(
            source=source, x="x", y="y", values="v", category="cat", categories=["a", "b", "c"], backend=backend
        )
    )
    name = f"streaming_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "data": data, "backend": backend}


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    return build_page(request.param, server, pages_dir)


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


def stream(page, chunk, rollover=None):
    f0 = page.evaluate(FRAME_JS)["stats"]["frames"]
    page.evaluate(
        """([c, rollover]) => {
      const cols = {x: Float32Array.from(c.x), y: Float32Array.from(c.y), v: Float32Array.from(c.v),
                    cat: Int16Array.from(c.cat)}
      window.__ds().r.model.source.stream(cols, rollover ?? undefined)
    }""",
        [{k: a.tolist() for k, a in chunk.items()}, rollover],
    )
    page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
    return page.evaluate(FRAME_JS)["stats"]


def apply(data, chunk, rollover=None):
    out = {k: np.concatenate([data[k], chunk[k]]) for k in data}
    return {k: a[-rollover:] for k, a in out.items()} if rollover else out


def check(page, data, label, **kw):
    page.wait_for_timeout(200)
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert page.evaluate("() => window.__ds().r.model.source.get_length()") == len(data["x"])
    w, h = round(geo["width"]), round(geo["height"])
    if kw.get("agg") == "count_cat":
        kw["categories"] = ["a", "b", "c"]
    same, mae = compare(arr, reference(data, geo["xr"], geo["yr"], w, h, **kw))
    print(f"{label}: {same:.4f} within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


def test_streams_append_without_a_full_upload(page, built):
    data = built["data"]
    parts = chunks(4, seed=11)
    # The first stream re-uploads with room to grow (twice the rows); the rest only append.
    s = stream(page, parts[0])
    data = apply(data, parts[0])
    assert s["uploads"] == 2 and s["appends"] == 0
    for part in parts[1:]:
        s = stream(page, part)
        data = apply(data, part)
    assert s["uploads"] == 2, s
    assert s["appends"] == 3 and s["appended_rows"] == 3 * CHUNK
    check(page, data, f"after 4 streams ({built['backend']})")


@pytest.mark.parametrize("agg", ["mean", "count_cat"])
def test_rollover_overwrites_the_oldest_rows(page, built, agg):
    page.evaluate(f"() => {{ window.__ds().r.model.agg = '{agg}' }}")
    data = built["data"]
    rollover = 300_000
    parts = chunks(6, seed=12)
    uploads = None
    for i, part in enumerate(parts):
        s = stream(page, part, rollover)
        data = apply(data, part, rollover)
        if i == 0:
            uploads = s["uploads"]
    # 250k and 300k rows append; from then on each stream overwrites the oldest 50k rows.
    assert s["uploads"] == uploads, s
    assert s["appends"] == 5
    assert len(data["x"]) == rollover
    check(page, data, f"rollover {agg} ({built['backend']})", agg=agg)
    # A stream longer than the rollover replaces every row.
    big = {k: np.concatenate([p[k] for p in chunks(7, seed=13)]) for k in data}
    s = stream(page, big, rollover)
    data = apply(data, big, rollover)
    assert s["uploads"] == uploads and s["appends"] == 6
    check(page, data, f"rollover longer than the ring {agg} ({built['backend']})", agg=agg)


def test_rollover_that_truncates_reuploads(page, built):
    """A rollover below the resident rows changes the old rows too: a full upload.

    BokehJS keeps a typed column at its length when it is already longer than the rollover,
    so the reference is built from the columns the browser holds.
    """
    s0 = page.evaluate(FRAME_JS)["stats"]
    part = chunks(1, seed=14)[0]
    s = stream(page, part, 100_000)
    assert s["uploads"] == s0["uploads"] + 1 and s["appends"] == 0
    cols = page.evaluate(
        "() => { const s = window.__ds().r.model.source; return [...s.get_column('x')].concat([...s.get_column('y')]) }"
    )
    xy = np.array(cols, dtype=np.float32).reshape(2, -1)
    check(page, {"x": xy[0], "y": xy[1]}, f"truncating rollover ({built['backend']})")


def test_patch_reuploads(page, built):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("() => { window.__ds().r.model.source.patch({x: [[0, 3.5]], y: [[0, 3.5]]}) }")
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    s = page.evaluate(FRAME_JS)["stats"]
    assert s["uploads"] == s0["uploads"] + 1
    data = {k: a.copy() for k, a in built["data"].items()}
    data["x"][0] = data["y"][0] = 3.5
    check(page, data, f"patched ({built['backend']})")


def test_wasm_streams_upload_in_full(browser, server, pages_dir):
    """Backends without Points.write upload everything again on each stream, and stay correct."""
    built = build_page("wasm", server, pages_dir)
    page = open_page(browser, built["url"])
    try:
        data = built["data"]
        for i, part in enumerate(chunks(2, seed=15)):
            s = stream(page, part, 220_000)
            data = apply(data, part, 220_000)
            assert s["uploads"] == i + 2 and s["appends"] == 0
        assert page.evaluate(FRAME_JS)["active_backend"] == "wasm"
        check(page, data, "wasm after 2 streams")
    finally:
        page.close()
