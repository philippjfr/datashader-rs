"""Stage the Pyodide example in dist/: the page, app.py and a locally built datashader-bokeh wheel.

    pixi run build-pyodide-bokeh
    pixi run serve-pyodide-bokeh     # then open http://localhost:5086/

The page installs the wheel with micropip, so it has to be served over http; Pyodide, its
packages, Bokeh and BokehJS come from their CDNs and PyPI.
"""

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "dist"
PROJECT = HERE.parent.parent / "python" / "datashader-bokeh"


def main():
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(DIST), str(PROJECT)],
        check=True,
    )
    (wheel,) = DIST.glob("datashader_bokeh-*.whl")
    for name in ("index.html", "app.py"):
        shutil.copy(HERE / name, DIST)
    deps = tomllib.loads((PROJECT / "pyproject.toml").read_text())["project"]["dependencies"]
    bokeh = next(d for d in deps if d.startswith("bokeh"))
    (DIST / "requirements.json").write_text(json.dumps([bokeh, wheel.name]))
    print(f"dist/: {wheel.name}, {wheel.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
