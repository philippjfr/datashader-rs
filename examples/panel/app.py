"""Demo: datashader.js through a Panel JSComponent. Serve with `panel serve app.py`.

Also converts to a static Pyodide app (`pixi run -e panel build-pyodide`)."""

import os
import sys

import numpy as np
import panel as pn
import param

from datashader_panel import SETS1TO3, DatashaderPoints

pn.extension(throttled=True)

IN_PYODIDE = sys.platform == "emscripten"

BLOBS = [(-1.2, -0.8, 0.5), (1.0, 0.9, 0.35), (0.2, -0.3, 0.9), (-0.6, 1.2, 0.25)]


# The static Pyodide build keeps data in the wasm heap and sends it through Panel's comm shim,
# so its cap is lower than the server's (see README); override with DATASHADER_JS_MAX_POINTS.
MAX_POINTS = int(
    os.environ.get("DATASHADER_JS_MAX_POINTS", 5_000_000 if IN_PYODIDE else 20_000_000)
)
# Roughly logarithmic so the slider is usable from 1e4 to the cap.
_ALL_STEPS = [
    10_000,
    30_000,
    100_000,
    300_000,
    1_000_000,
    2_000_000,
    3_000_000,
    5_000_000,
    7_500_000,
    10_000_000,
    15_000_000,
    20_000_000,
]
POINT_STEPS = [n for n in _ALL_STEPS if n <= MAX_POINTS]
# Generation chunk: bounds peak temporaries to a few float64 arrays of this size.
CHUNK = 1_000_000


def make_points(n, seed=0):
    """Gaussian blobs with a per-point value, generated directly into float32 arrays.

    Chunking keeps the float64 temporaries small, so 2e7 points peak at about the size of
    the three float32 outputs (240 MB) instead of several times that.
    """
    rng = np.random.default_rng(seed)
    cx, cy, s = np.array(BLOBS).T
    x = np.empty(n, np.float32)
    y = np.empty(n, np.float32)
    values = np.empty(n, np.float32)
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        which = rng.integers(0, len(BLOBS), hi - lo)
        cxx = rng.normal(cx[which], s[which])
        cyy = rng.normal(cy[which], s[which])
        x[lo:hi], y[lo:hi] = cxx, cyy
        values[lo:hi] = np.sin(2 * cxx) + np.cos(3 * cyy) + rng.normal(0, 0.1, hi - lo)
    return x, y, values


# Overlapping classes: centres closer than the spreads, so mixed pixels show blended colours.
CLASSES = [
    ("alpha", (-0.9, -0.4, 0.55)),
    ("beta", (0.0, 0.0, 0.7)),
    ("gamma", (0.9, 0.5, 0.45)),
    ("delta", (-0.2, 1.0, 0.35)),
]


def make_classes(n, seed=0):
    """Points from four overlapping gaussians with unequal sizes, plus the class codes.

    Also returns a per-point value (the class index plus noise) so sum, mean, min and max
    work on this data too.
    """
    rng = np.random.default_rng(seed)
    cx, cy, s = np.array([c for _, c in CLASSES]).T
    probs = np.array([0.4, 0.3, 0.2, 0.1])
    x = np.empty(n, np.float32)
    y = np.empty(n, np.float32)
    codes = np.empty(n, np.uint8)
    values = np.empty(n, np.float32)
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        which = rng.choice(len(CLASSES), hi - lo, p=probs)
        x[lo:hi] = rng.normal(cx[which], s[which])
        y[lo:hi] = rng.normal(cy[which], s[which])
        codes[lo:hi] = which
        values[lo:hi] = which + rng.normal(0, 0.3, hi - lo)
    return x, y, codes, values


def legend_html(names, colors):
    """A row of colour swatches with names, matching the colours the shader uses."""
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin:2px 14px 2px 0">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:{c};'
        f'display:inline-block;margin-right:6px;border:1px solid #0003"></span>{n}</span>'
        for n, c in zip(names, colors, strict=False)
    )
    return f'<div style="font:13px sans-serif;line-height:1.4">{items}</div>'


class Demo(pn.viewable.Viewer):
    n_points = param.Integer(default=1_000_000, bounds=(10_000, MAX_POINTS))
    data_kind = param.Selector(
        default="blobs", objects=["blobs", "classes"], doc="Plain blobs or four overlapping classes"
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._plot = DatashaderPoints(sizing_mode="stretch_width", margin=0)
        self._load()
        w = self._plot
        # from_param widgets come after super().__init__ so they stay bound to the instance.
        self._widgets = [
            pn.ui.Select.from_param(self.param.data_kind, label="Data"),
            pn.ui.Select.from_param(w.param.agg, label="Aggregation"),
            pn.ui.Select.from_param(w.param.how, label="Transfer function"),
            pn.ui.Select.from_param(w.param.cmap, label="Colormap"),
            pn.ui.Select.from_param(w.param.backend, label="Backend"),
            pn.ui.DiscreteSlider(
                label="Points",
                options={f"{n:,}": n for n in POINT_STEPS},
                value=self.n_points,
                margin=(10, 40, 10, 30),
                sizing_mode="stretch_width",
            ),
            pn.ui.IntSlider.from_param(
                w.param.canvas_width,
                label="Canvas width",
                start=200,
                end=1200,
                step=50,
                margin=(10, 40, 10, 30),
                sizing_mode="stretch_width",
            ),
            pn.ui.IntSlider.from_param(
                w.param.canvas_height,
                label="Canvas height",
                start=200,
                end=1200,
                step=50,
                margin=(10, 40, 10, 30),
                sizing_mode="stretch_width",
            ),
            pn.ui.Typography("Spread", variant="subtitle2", margin=(10, 10, 0, 10)),
            pn.ui.Select.from_param(w.param.spread, label="Spread"),
            self._spread_controls(w),
            pn.ui.Typography(
                w.param.status,
                variant="caption",
                sx={"fontFamily": "monospace", "wordBreak": "break-word"},
            ),
        ]
        # The slider holds discrete options; keep it and n_points in sync both ways.
        self._points_slider = self._widgets[5]
        self._points_slider.link(self, value="n_points", bidirectional=True)
        self._gpu_note = pn.pane.HTML(
            self._gpu_note_html, margin=(0, 10), sizing_mode="stretch_width"
        )
        self._legend = pn.pane.HTML(self._legend_html, margin=(5, 10), sizing_mode="stretch_width")
        self._page = pn.ui.Page(
            title="datashader.js",
            # panel-material-ui rewrites the default '/' to '' outside a server, which fires a
            # debounced change callback; in Pyodide the held document cannot serialize the
            # resulting SessionCallbackAdded event. An explicit value skips that rewrite.
            site_url="#",
            sidebar=[*self._widgets, self._gpu_note],
            main=[pn.ui.Column(self._plot, self._legend, margin=10)],
        )

    def _spread_controls(self, w):
        """Controls for the chosen spread mode; each row is shown only when it applies."""
        slider = dict(margin=(10, 40, 10, 30), sizing_mode="stretch_width")
        rows = {
            "px": pn.ui.IntSlider.from_param(w.param.spread_px, label="Radius (px)", **slider),
            "threshold": pn.ui.FloatSlider.from_param(
                w.param.dynspread_threshold, label="Threshold", step=0.05, **slider
            ),
            "max_px": pn.ui.IntSlider.from_param(
                w.param.dynspread_max_px, label="Max px", start=0, end=10, **slider
            ),
            "shape": pn.ui.Select.from_param(w.param.spread_shape, label="Shape"),
            "how": pn.ui.Select.from_param(w.param.spread_how, label="Compositing"),
        }
        show = {
            "px": lambda m: m == "spread",
            "threshold": lambda m: m == "dynspread",
            "max_px": lambda m: m == "dynspread",
            "shape": lambda m: m != "none",
            "how": lambda m: m != "none",
        }
        for key, row in rows.items():
            row.visible = show[key](w.spread)
            w.param.watch(
                lambda e, row=row, key=key: setattr(row, "visible", show[key](e.new)), "spread"
            )
        return pn.ui.Column(*rows.values(), margin=0, sizing_mode="stretch_width")

    @param.depends("n_points", "data_kind", watch=True)
    def _load(self):
        # The component shows Panel's loading overlay while Python generates and sends points.
        self._plot.loading = True
        try:
            home = dict(home_x=(-3.0, 3.0), home_y=(-3.0, 3.0))
            if self.data_kind == "classes":
                x, y, codes, values = make_classes(self.n_points)
                names = [name for name, _ in CLASSES]
                # Order matters: each param change can trigger a render in the browser, and
                # count_cat needs the categories to be there already.
                self._plot.param.update(color_key=SETS1TO3[: len(names)])
                self._plot.set_data(x, y, values, categories=codes, category_names=names, **home)
                # Categorical data is shown with count_cat by default.
                self._plot.agg = "count_cat"
            else:
                # Leave count_cat before the categories disappear, never after.
                if self._plot.agg == "count_cat":
                    self._plot.agg = "count"
                self._plot.set_data(*make_points(self.n_points), **home)
        finally:
            self._plot.loading = False

    @param.depends("_plot.webgpu_available")
    def _gpu_note_html(self):
        """Explain the cpu fallback; WebGPU needs a secure origin (https or localhost)."""
        if self._plot.webgpu_available:
            return ""
        return (
            '<div style="font:12px sans-serif;color:#8a4b00;background:#fff4e0;'
            'border-radius:4px;padding:6px 8px">'
            "WebGPU unavailable (needs https): using CPU backend.</div>"
        )

    @param.depends("_plot.category_names", "_plot.color_key", "_plot.agg")
    def _legend_html(self):
        names = self._plot.category_names
        if self._plot.agg != "count_cat" or not names:
            return ""
        colors = self._plot.color_key or SETS1TO3
        return legend_html(names, colors[: len(names)])

    def __panel__(self):
        return self._page


# Served apps and the Pyodide build both run this module as a script.
if pn.state.served or IN_PYODIDE:
    Demo().servable()
