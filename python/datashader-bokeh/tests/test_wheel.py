"""The sdist and wheel carry the built extension, and an install from the wheel renders."""

import os
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.version import Version

from conftest import static_server
from helpers import FRAME_JS, open_page

PROJECT = Path(__file__).resolve().parent.parent

WHEEL_FILES = {
    "datashader_bokeh/__init__.py",
    "datashader_bokeh/renderer.py",
    "datashader_bokeh/bokeh.ext.json",
    "datashader_bokeh/dist/datashader_bokeh.js",
    "datashader_bokeh/dist/datashader_bokeh.min.js",
}


@pytest.fixture(scope="module")
def dists(tmp_path_factory):
    """sdist and wheel from `python -m build`; the wheel is built from the unpacked sdist."""
    out = tmp_path_factory.mktemp("dist")
    # No isolation: the test environment already has hatchling, and no network is needed.
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out), str(PROJECT)],
        check=True,
        capture_output=True,
    )
    (sdist,) = out.glob("*.tar.gz")
    (wheel,) = out.glob("*.whl")
    return sdist, wheel


def test_wheel_contains_the_extension(dists):
    _, wheel = dists
    version = Version(tomllib.loads((PROJECT / "pyproject.toml").read_text())["project"]["version"])
    assert wheel.name == f"datashader_bokeh-{version}-py3-none-any.whl"
    names = set(zipfile.ZipFile(wheel).namelist())
    assert WHEEL_FILES <= names, WHEEL_FILES - names
    # A package.json next to the module would make Bokeh's CDN mode point at unpkg.
    assert not any(n.endswith("package.json") for n in names)
    js = zipfile.ZipFile(wheel).read("datashader_bokeh/dist/datashader_bokeh.min.js").decode()
    assert "registerBackend" in js


def test_sdist_contains_the_built_extension(dists):
    sdist, _ = dists
    names = {n.split("/", 1)[1] for n in tarfile.open(sdist).getnames() if "/" in n}
    assert {f"src/{f}" for f in WHEEL_FILES} <= names
    assert {"extension/index.ts", "extension/datashader_renderer.ts", "hatch_build.py", "LICENSE"} <= names
    assert not any("node_modules" in n for n in names)
    assert not any("test_pyodide" in n for n in names)


def test_installed_wheel_renders(dists, tmp_path, browser):
    _, wheel = dists
    site = tmp_path / "site"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(site), str(wheel)],
        check=True,
    )
    out = tmp_path / "page"
    out.mkdir()
    script = (
        "import numpy as np, datashader_bokeh as d\n"
        "from bokeh.io import save\nfrom bokeh.models import ColumnDataSource\nfrom bokeh.plotting import figure\n"
        "from bokeh.resources import INLINE\n"
        "print(d.__file__)\n"
        "x = np.random.default_rng(0).normal(size=(2, 50_000)).astype('float32')\n"
        "fig = figure(width=400, height=300)\n"
        "fig.renderers.append(d.DatashaderRenderer(source=ColumnDataSource({'x': x[0], 'y': x[1]}), x='x', y='y', backend='cpu'))\n"
        "save(fig, 'plot.html', resources=INLINE, title='wheel')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(site)}
    res = subprocess.run([sys.executable, "-c", script], cwd=out, env=env, check=True, capture_output=True, text=True)
    assert res.stdout.strip().startswith(str(site)), res.stdout
    url, _, srv = static_server(out)
    try:
        pg = open_page(browser, f"{url}/plot.html")
        try:
            assert pg.evaluate(FRAME_JS)["stats"]["frames"] >= 1
            assert not pg.errors, pg.errors
        finally:
            pg.close()
    finally:
        srv.shutdown()
        srv.server_close()
