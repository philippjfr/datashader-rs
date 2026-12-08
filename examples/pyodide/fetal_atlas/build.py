"""Convert app.py to a static Pyodide worker app in dist/ with a locally built datashader-bokeh wheel.

    pixi run -e bokeh build-pyodide-atlas
    pixi run -e bokeh serve-pyodide-atlas    # then open http://localhost:5087/

dist/ holds the page (index.html), the worker (app.js) and app.resources.zip, which carries the
datashader-bokeh wheel; it has to be served over http. Pyodide and its packages, Panel, Bokeh
and the other wheels come from their CDNs and PyPI, the data from datasets.holoviz.org unless
the page is opened with ?data=<url>. `--data PATH` links a local copy of the Parquet file into
dist/ as fetal_atlas_umap.parq, for ?data=fetal_atlas_umap.parq.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
PROJECT = HERE.parent.parent.parent / "python" / "datashader-bokeh"
# Pinned for a reproducible build; Panel and Bokeh follow the installed panel (its CDN wheels).
REQUIREMENTS = ["holoviews==1.23.2", "panel-material-ui==0.17.0", "colorcet", "pandas", "pyarrow"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, help="local fetal_atlas_umap.parq to link into dist/")
    args = parser.parse_args()

    panel = Path(sys.executable).parent / "panel"
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    with tempfile.TemporaryDirectory() as stage:
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", stage, str(PROJECT)],
            check=True,
        )
        (wheel,) = Path(stage).glob("datashader_bokeh-*.whl")
        shutil.copy(HERE / "app.py", stage)
        cmd = [
            str(panel), "convert", "app.py",
            "--to", "pyodide-worker",
            "--out", str(DIST),
            "--title", "Human fetal cell atlas",
            # The app loads its data after the first render, so there is nothing to pre-render.
            "--skip-embed",
            # A path, not a name, so panel packs the wheel into app.resources.zip.
            "--requirements", *REQUIREMENTS, f"./{wheel.name}",
        ]  # fmt: skip
        # panel convert runs the app and inlines the extension of the datashader_bokeh it imports,
        # which must be this checkout's, the one in the wheel, not another editable install.
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(PROJECT / "src"), os.environ.get("PYTHONPATH")]))
        )
        subprocess.run(cmd, cwd=stage, check=True, env=env)
        with zipfile.ZipFile(wheel) as whl:
            bundle = whl.read("datashader_bokeh/dist/datashader_bokeh.min.js").decode()
    if bundle not in (DIST / "app.html").read_text(encoding="utf-8"):
        sys.exit("dist/app.html does not inline the extension in the datashader-bokeh wheel")
    shutil.copy(DIST / "app.html", DIST / "index.html")
    if args.data is not None:
        (DIST / "fetal_atlas_umap.parq").symlink_to(args.data.resolve())
    size = sum(f.stat().st_size for f in DIST.iterdir() if f.is_file() and f.suffix != ".parq")
    print(f"dist/: {sorted(f.name for f in DIST.iterdir())}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
