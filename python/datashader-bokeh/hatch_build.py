"""Builds the BokehJS extension with `bokeh build` and ships it in the package.

The built files land in src/datashader_bokeh/dist/, where Bokeh looks for an extension's
bundle (dist/<module>.js or .min.js next to the module's bokeh.ext.json marker). They are
rebuilt when any input changed: the extension sources, the datashader-js sources it bundles,
or the Bokeh version.
The sdist carries the built files, so a wheel built from it needs neither Node nor the
datashader-js sources. Run `python hatch_build.py` to build without packaging.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE / "extension"
PKG = HERE / "src" / "datashader_bokeh"
OUT = PKG / "dist"
REPO = HERE.parent.parent
DATASHADER_JS = REPO / "js" / "datashader-js"
STAMP = OUT / "build-info.json"
NAME = "datashader_bokeh"
BOKEH_REQUIREMENT = "bokeh>=3.10,<3.11"
BOKEH_MINOR = "3.10"

EXT_INPUTS = ["index.ts", "datashader_renderer.ts", "package.json", "tsconfig.json", "bokeh.ext.json"]


def sources_available() -> bool:
    return (EXT / "index.ts").exists() and (DATASHADER_JS / "src" / "datashader.js").exists()


def built() -> bool:
    return all((OUT / f"{NAME}{ext}").exists() for ext in (".js", ".min.js"))


def input_hash(bokeh_version: str) -> str:
    h = hashlib.sha256(bokeh_version.encode())
    files = [EXT / f for f in EXT_INPUTS] + [HERE / "LICENSE"]
    files += sorted((DATASHADER_JS / "src").glob("*.js")) + [DATASHADER_JS / "package.json"]
    for f in files:
        h.update(f.relative_to(REPO).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def stale(bokeh_version: str) -> bool:
    if not built() or not STAMP.exists():
        return True
    return json.loads(STAMP.read_text()).get("inputs") != input_hash(bokeh_version)


def _npm(*args: str) -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("building the datashader-bokeh extension needs Node.js and npm on PATH")
    subprocess.run([npm, *args], cwd=REPO, check=True)


def build(force: bool = False) -> bool:
    """Build the extension if it is stale; returns whether a build ran."""
    import bokeh
    from bokeh.ext import build as bokeh_build

    if ".".join(bokeh.__version__.split(".")[:2]) != BOKEH_MINOR:
        raise RuntimeError(f"the extension targets Bokeh {BOKEH_MINOR}.x, found Bokeh {bokeh.__version__}")
    if not force and not stale(bokeh.__version__):
        return False
    if not (EXT / "node_modules" / "datashader-js").exists():
        _npm("ci")
    # The view is type-checked against datashader-js's generated declarations.
    _npm("run", "build:types", "--workspace", "datashader-js")
    if not bokeh_build(EXT, rebuild=force):
        raise RuntimeError("bokeh build failed")
    OUT.mkdir(exist_ok=True)
    for ext in (".js", ".min.js"):
        # `bokeh build` names the bundle after the directory it builds. The source map is not
        # shipped, so its reference goes too.
        js = (EXT / "dist" / f"{EXT.name}{ext}").read_text()
        js = re.sub(r"\n//# sourceMappingURL=\S+\s*$", "\n", js)
        (OUT / f"{NAME}{ext}").write_text(js)
    STAMP.write_text(json.dumps({"bokeh": bokeh.__version__, "inputs": input_hash(bokeh.__version__)}, indent=2) + "\n")
    return True


try:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface
except ImportError:  # running as a script outside a build
    BuildHookInterface = object


class BokehExtensionBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def dependencies(self) -> list[str]:
        return [BOKEH_REQUIREMENT] if sources_available() else []

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name == "wheel" and version == "editable":
            # Editable installs read the files in place; `python hatch_build.py` rebuilds them.
            return
        if sources_available():
            if build():
                self.app.display_info("built the BokehJS extension")
        elif not built():
            raise RuntimeError(
                "src/datashader_bokeh/dist/ has no built extension and the sources to build it are missing"
            )


if __name__ == "__main__":
    built_now = build(force="--force" in sys.argv)
    print(f"{'built' if built_now else 'up to date'}: {OUT.relative_to(REPO)}")
