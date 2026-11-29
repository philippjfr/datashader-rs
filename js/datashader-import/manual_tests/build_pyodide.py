"""Convert app.py to a static Pyodide app in dist/ (pixi run build-pyodide).

Everything the app imports at runtime is pure Python or a Pyodide package: numpy, param,
panel and panel-material-ui. The component source plus every JS module it inlines are
shipped in app.resources.zip, which the generated worker unpacks into the virtual
filesystem before app.py runs. datashader is never imported at runtime.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
RESOURCES = [
    "datashader_panel.py",
    "datashader_panel.js",
    "datashader.js",
    "datashader_gpu_shade.js",
    "datashader_gpu_spread.js",
    "cmaps.js",
]
# Pinned for a reproducible build; panel-material-ui is a pure-Python wheel from PyPI.
REQUIREMENTS = ["panel==1.11.1", "panel-material-ui==0.17.0", "numpy", "param"]


def main():
    panel = Path(sys.executable).parent / "panel"
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    cmd = [
        str(panel), "convert", "app.py",
        "--to", "pyodide-worker",
        "--out", str(DIST),
        "--title", "datashader.js",
        # The embedded pre-render would ship the 1e6 demo points (15 MB) as base64.
        "--skip-embed",
        "--requirements", *REQUIREMENTS,
        "--resources", *RESOURCES,
    ]  # fmt: skip
    subprocess.run(cmd, cwd=ROOT, check=True)
    # Serve app.html as the entry point of the site.
    shutil.copy(DIST / "app.html", DIST / "index.html")
    size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"dist/: {len(list(DIST.iterdir()))} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
