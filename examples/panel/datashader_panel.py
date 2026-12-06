"""Panel component that renders points through datashader.js in the browser."""

import json
from pathlib import Path

import numpy as np
import param
from panel.custom import JSComponent

HERE = Path(__file__).parent

# Inlined in dependency order into the component's single module scope.
MODULES = (
    "cmaps.js",
    "wgsl.js",
    "oklab.js",
    "gpu_shade.js",
    "gpu_spread.js",
    "gpu_select.js",
    "gpu_label.js",
    "datashader.js",
    "wasm_backend.js",
)
# The inline build of datashader-wasm (the .wasm embedded as base64), built by wasm-pack.
WASM_GLUE = "datashader_wasm_inline.js"
# The packaged datashader-js bundle with the WASM backend registered and the .wasm embedded
# (js/datashader-js/dist after `npm run build`). The Pyodide build ships it next to this file.
BUNDLE = "datashader-wasm.min.mjs"
# What datashader_panel.js uses from datashader-js.
BUNDLE_IMPORTS = (
    "Canvas", "DeviceLostError", "fallbackBackend", "forceDeviceLoss", "gpuInfo", "gpuStats",
    "normalize", "onDeviceLost", "readSpreadPx", "shade", "shadeGpuToImageData", "shadeToCanvas",
    "shadeWithInfo", "upload",
)  # fmt: skip


JS_SRC = HERE.parent.parent / "js" / "datashader-js" / "src"


def _wasm_glue() -> Path | None:
    path = HERE.parent.parent / "crates" / "datashader-wasm" / "pkg" / WASM_GLUE
    return path if path.exists() else None


# Datashader's Sets1to3, the default category colours (same list as SETS1TO3 in datashader.js).
SETS1TO3 = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#ffff33", "#a65628", "#f781bf",
    "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#a6d854", "#ffd92f", "#e5c494", "#ffffb3",
    "#fb8072", "#fdb462", "#fccde5", "#d9d9d9", "#ccebc5", "#ffed6f",
]  # fmt: skip


def _strip_exports(src: str) -> str:
    for kw in ("export async function", "export function", "export class", "export const"):
        src = src.replace(kw, kw.removeprefix("export "))
    return src


def _module_source() -> str:
    """The datashader modules and the frontend as one ES module string.

    Inlining keeps the component working under any `panel serve` invocation without
    --static-dirs or a build step, while the .js files stay standalone ES modules. Imports
    between them are dropped because everything shares one scope here. Next to the packaged
    bundle (the Pyodide build), the component imports that from a blob URL instead.
    """
    frontend = (HERE / "datashader_panel.js").read_text()
    bundle = HERE / BUNDLE
    if bundle.exists():
        code = bundle.read_text().split("\n//# sourceMappingURL=")[0]
        return (
            f"const {{ {', '.join(BUNDLE_IMPORTS)} }} = await import(URL.createObjectURL("
            f"new Blob([{json.dumps(code)}], {{ type: 'text/javascript' }})));\n{frontend}"
        )
    parts = []
    for name in MODULES:
        text = (JS_SRC / name).read_text()
        text = "\n".join(line for line in text.splitlines() if not line.startswith("import "))
        parts.append(_strip_exports(text))
    glue = _wasm_glue()
    if glue is not None:
        # The glue is a module of its own (its names would clash with datashader.js), so it is
        # imported from a blob URL on first use of the wasm backend.
        parts.append(
            f"const DATASHADER_WASM_GLUE = {json.dumps(glue.read_text())};\n"
            "registerWasm({ module: () => import(URL.createObjectURL("
            "new Blob([DATASHADER_WASM_GLUE], { type: 'text/javascript' }))) });"
        )
    return "\n".join(parts) + "\n" + frontend


class DatashaderPoints(JSComponent):
    """Aggregate and shade 2D points on the GPU (WebGPU) or CPU in the browser.

    The point arrays are sent once as typed arrays and stay resident in the browser, so
    panning and zooming never round-trip through Python except for the debounced range sync.
    """

    # Coordinates stay float64 on the wire so the browser can subtract the origin before
    # narrowing to float32 (avoids pixel mismatches for data far from the range origin).
    x = param.Array(doc="x coordinates (float64 or float32)")
    y = param.Array(doc="y coordinates (float64 or float32)")
    values = param.Array(doc="Per-point float32 values for sum, mean, min, max")
    categories = param.Array(doc="Per-point category codes (uint8 or int32) for count_cat")
    category_names = param.List(default=[], doc="Names of the categories, indexed by code")
    color_key = param.List(default=[], doc="'#rrggbb' per category; empty uses the default palette")
    data_version = param.Integer(default=0, doc="Bumped when point data changes")

    agg = param.Selector(
        default="count", objects=["count", "sum", "mean", "min", "max", "count_cat"]
    )
    how = param.Selector(default="eq_hist", objects=["eq_hist", "linear", "log", "cbrt"])
    cmap = param.Selector(
        default="viridis", objects=["viridis", "fire", "blues", "inferno", "magma"]
    )
    backend = param.Selector(default="auto", objects=["auto", "webgpu", "wasm", "cpu"])
    background = param.String(default="#000000", doc="Empty-cell color, '' for transparent")
    spread = param.Selector(
        default="none", objects=["none", "spread", "dynspread"], doc="Image-space spreading"
    )
    spread_px = param.Integer(default=1, bounds=(0, 10), doc="Radius for spread")
    spread_shape = param.Selector(default="circle", objects=["circle", "square"])
    spread_how = param.Selector(default="over", objects=["over", "add", "saturate", "source"])
    dynspread_threshold = param.Number(default=0.5, bounds=(0, 1))
    dynspread_max_px = param.Integer(default=3, bounds=(0, 16))
    spread_px_used = param.Integer(default=0, doc="Radius dynspread chose on the last frame")
    canvas_width = param.Integer(default=600, bounds=(50, 4096), doc="Aggregate width in pixels")
    canvas_height = param.Integer(default=600, bounds=(50, 4096), doc="Aggregate height in pixels")
    x_range = param.Range(default=(0.0, 1.0), doc="Visible x range, synced from the browser")
    y_range = param.Range(default=(0.0, 1.0), doc="Visible y range, synced from the browser")
    home_x_range = param.Range(default=(0.0, 1.0), doc="Range restored by double click")
    home_y_range = param.Range(default=(0.0, 1.0), doc="Range restored by double click")

    status = param.String(
        default="", constant=False, doc="Timing and backend line from the browser"
    )
    used_backend = param.String(default="", doc="Backend that actually ran")
    webgpu_available = param.Boolean(
        default=True, doc="False when the browser has no usable WebGPU (needs a secure context)"
    )
    timings = param.Dict(default={}, doc="aggregate_ms, shade_ms, upload_ms of the last draw")

    _esm = _module_source()

    def set_data(
        self, x, y, values=None, *, categories=None, category_names=None, home_x=None, home_y=None
    ):
        """Replace the points and reset the view to their extent (or home_x/home_y).

        `categories` are integer codes per point (uint8 below 256 categories, else int32);
        codes outside [0, len(category_names)) are skipped by count_cat.
        """
        x = np.ascontiguousarray(x)
        y = np.ascontiguousarray(y)
        vals = (
            np.ascontiguousarray(values, dtype=np.float32)
            if values is not None
            else np.empty(0, np.float32)
        )
        if categories is None:
            cats = np.empty(0, np.uint8)
            names = []
        else:
            names = list(category_names) if category_names is not None else None
            codes = np.ascontiguousarray(categories)
            if names is None:
                names = [str(i) for i in range(int(codes.max()) + 1)] if len(codes) else []
            if len(names) > 256:
                raise ValueError("at most 256 categories are supported")
            # uint8 is 4x smaller on the wire; negative codes (missing) need int32.
            fits = len(codes) == 0 or (codes.min() >= 0 and codes.max() < 256)
            cats = codes.astype(np.uint8 if fits else np.int32, copy=False)
        hx = home_x or (float(np.nanmin(x)), float(np.nanmax(x)))
        hy = home_y or (float(np.nanmin(y)), float(np.nanmax(y)))
        self.param.update(
            x=x,
            y=y,
            values=vals,
            categories=cats,
            category_names=names,
            home_x_range=hx,
            home_y_range=hy,
            x_range=hx,
            y_range=hy,
            data_version=self.data_version + 1,
        )
