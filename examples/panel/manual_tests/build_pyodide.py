"""Convert app.py to a static Pyodide app in dist/ (pixi run -e panel build-pyodide).

Everything the app imports at runtime is pure Python or a Pyodide package: numpy, param,
panel and panel-material-ui. The component source and the packaged datashader-js bundle
(js/datashader-js/dist/datashader-wasm.min.mjs, built by `npm run build`, with the .wasm
embedded) are shipped in app.resources.zip, which the generated worker unpacks into the
virtual filesystem before app.py runs. Staged next to the component, the bundle replaces the
modules it otherwise inlines from js/datashader-js/src. datashader is never imported at runtime.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
BUNDLE = ROOT.parent.parent / "js" / "datashader-js" / "dist" / "datashader-wasm.min.mjs"
EXAMPLE_FILES = ["app.py", "datashader_panel.py", "datashader_panel.js"]
# Pinned for a reproducible build; panel-material-ui is a pure-Python wheel from PyPI.
REQUIREMENTS = ["panel==1.11.1", "panel-material-ui==0.17.0", "numpy", "param"]


def main():
    panel = Path(sys.executable).parent / "panel"
    if not BUNDLE.exists():
        sys.exit(f"{BUNDLE} is missing: run `pixi run -e panel build-npm` first")
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    with tempfile.TemporaryDirectory() as stage:
        for name in EXAMPLE_FILES:
            shutil.copy(ROOT / name, stage)
        shutil.copy(BUNDLE, stage)
        cmd = [
            str(panel), "convert", "app.py",
            "--to", "pyodide-worker",
            "--out", str(DIST),
            "--title", "datashader.js",
            # The embedded pre-render would ship the 1e6 demo points (15 MB) as base64.
            "--skip-embed",
            "--requirements", *REQUIREMENTS,
            "--resources", *EXAMPLE_FILES[1:], BUNDLE.name,
        ]  # fmt: skip
        subprocess.run(cmd, cwd=stage, check=True)
    # Serve app.html as the entry point of the site.
    shutil.copy(DIST / "app.html", DIST / "index.html")
    size = sum(f.stat().st_size for f in DIST.rglob("*") if f.is_file())
    print(f"dist/: {len(list(DIST.iterdir()))} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
