"""A time-range slider with a play button that drives ``DatashaderRenderer.time_window``."""

from dataclasses import dataclass, field

from bokeh.layouts import row
from bokeh.models import CustomJS, DatetimeRangeSlider, LayoutDOM, Toggle
from bokeh.util.serialization import convert_datetime_type

from .renderer import DatashaderRenderer

# Advances the slider's window by `step` every `interval` ms while the toggle is active, wrapping
# to the start (or stopping, without `loop`) once the window passes the end. The window's width
# is kept. The timer lives on the toggle's JS object, so each toggle has at most one.
_PLAY_JS = """
const stop = () => {
  if (toggle._ds_timer != null) {
    clearInterval(toggle._ds_timer)
    toggle._ds_timer = null
  }
}
stop()
toggle.label = toggle.active ? pause : play
if (!toggle.active) {
  return
}
toggle._ds_timer = setInterval(() => {
  const [a, b] = slider.value
  const width = b - a
  let start = a + step
  if (start + width > slider.end) {
    if (!loop) {
      toggle.active = false
      return
    }
    start = slider.start
  }
  slider.value = [start, start + width]
}, interval)
"""


def _ms(value):
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return float(convert_datetime_type(value))


@dataclass
class TimeSlider:
    """A ``DatetimeRangeSlider`` and a play ``Toggle`` linked to renderers' ``time_window``.

    ``layout`` holds both, for placing next to the plot. ``link(renderer)`` links another
    renderer, and ``hook`` is a HoloViews plot hook that links the plot's DatashaderRenderer.
    """

    slider: DatetimeRangeSlider
    play: Toggle
    layout: LayoutDOM
    renderers: list = field(default_factory=list)

    def link(self, renderer: DatashaderRenderer) -> DatashaderRenderer:
        """Drive ``renderer.time_window`` from the slider, in the browser (``js_link``), and set it
        to the slider's current window."""
        if not isinstance(renderer, DatashaderRenderer):
            raise TypeError(f"time_slider links DatashaderRenderers, got {type(renderer).__name__}")
        if renderer not in self.renderers:
            self.slider.js_link("value", renderer, "time_window")
            self.renderers.append(renderer)
        renderer.time_window = tuple(_ms(v) for v in self.slider.value)
        return renderer

    def hook(self, plot, element):
        """A HoloViews hook: ``hv.Points(...).opts(time="t", hooks=[slider.hook])``."""
        renderer = plot.handles.get("glyph_renderer")
        if isinstance(renderer, DatashaderRenderer):
            self.link(renderer)


def time_slider(
    renderer=None,
    start=None,
    end=None,
    *,
    value=None,
    window=None,
    step=None,
    play_step=None,
    interval=200,
    loop=True,
    title="Time",
    format=None,
    width=None,
    **slider_options,
) -> TimeSlider:
    """A slider over ``[start, end]`` (datetimes or milliseconds since the epoch) whose range is
    the renderer's ``time_window``, with a play button that moves the window.

    Dragging the slider sets ``time_window`` in the browser through ``js_link``, with no round
    trip through Python: in client mode the renderer re-aggregates its resident points for each
    new window, and in server mode it asks for the window's aggregate after the same
    ``REQUEST_DEBOUNCE_MS`` as a pan. ``value`` is the initial window (default: the first
    ``window`` milliseconds, or the first tenth of the range). ``step`` is the slider's step in
    milliseconds; ``play_step`` (default: the window's width) how far the play button moves the
    window every ``interval`` milliseconds. ``renderer`` may be None and linked later with
    ``link`` or ``hook``. Other keywords go to the ``DatetimeRangeSlider``.
    """
    if start is None or end is None:
        raise ValueError("time_slider needs the start and end of the time range")
    t0, t1 = _ms(start), _ms(end)
    if not t0 < t1:
        raise ValueError(f"time_slider needs start < end, got {start!r} and {end!r}")
    if value is None:
        span = float(window) if window is not None else (t1 - t0) / 10
        value = (t0, min(t0 + span, t1))
    value = tuple(_ms(v) for v in value)
    if play_step is None:
        play_step = value[1] - value[0]
    if not play_step > 0:
        raise ValueError(f"play_step must be positive, got {play_step!r}")
    options = {"title": title, **slider_options}
    if step is not None:
        options["step"] = int(step)
    if format is not None:
        options["format"] = format
    if width is not None:
        options["width"] = width
    slider = DatetimeRangeSlider(start=t0, end=t1, value=value, **options)
    play = Toggle(label="▶ Play", active=False, width=90, align="end")
    play.js_on_change(
        "active",
        CustomJS(
            args=dict(
                slider=slider,
                toggle=play,
                step=float(play_step),
                interval=int(interval),
                loop=bool(loop),
                play="▶ Play",
                pause="❚❚ Pause",
            ),
            code=_PLAY_JS,
        ),
    )
    ts = TimeSlider(slider=slider, play=play, layout=row(slider, play))
    if renderer is not None:
        ts.link(renderer)
    return ts
