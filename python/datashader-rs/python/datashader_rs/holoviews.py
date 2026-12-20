"""Run HoloViews' ``downsample1d`` on the Rust kernels.

``register()`` replaces the ``lttb``, ``minmax``, ``m4`` and ``minmax-lttb`` entries of
``holoviews.operation.downsample._ALGORITHMS`` with wrappers that dispatch to
``datashader_rs`` (releasing the GIL and running in parallel where requested) and fall back
to HoloViews' original implementations when an input cannot be handled (for example unsorted
x or non-numeric columns). ``unregister()`` puts the originals back.
"""

from __future__ import annotations

import contextlib

from .downsample import lttb, m4, minmax, minmax_lttb

__all__ = ["accelerated", "is_registered", "register", "unregister"]

_originals: dict = {}


def _algorithms():
    import holoviews.operation.downsample as hv_ds

    return hv_ds._ALGORITHMS


def _make_wrapper(name, fallback):
    def _wrapped(x, y, n_out, parallel=False, **kwargs):
        try:
            if name == "lttb":
                return lttb(x, y, n_out)
            if name == "minmax":
                return minmax(x, y, n_out, parallel=parallel)
            if name == "m4":
                return m4(x, y, n_out, parallel=parallel)
            if name == "minmax-lttb":
                return minmax_lttb(x, y, n_out, minmax_ratio=kwargs.get("minmax_ratio", 4), parallel=parallel)
        except (TypeError, ValueError):
            return fallback(x, y, n_out, parallel=parallel, **kwargs)
        return fallback(x, y, n_out, parallel=parallel, **kwargs)

    _wrapped._datashader_rs = True
    return _wrapped


def register():
    """Route HoloViews' ``downsample1d`` algorithms to ``datashader_rs``.

    Idempotent. The original implementations are kept and restored by ``unregister()``.
    """
    algs = _algorithms()
    for name in ("lttb", "minmax", "m4", "minmax-lttb"):
        if name not in algs:
            continue
        if getattr(algs[name], "_datashader_rs", False):
            continue
        _originals[name] = algs[name]
        algs[name] = _make_wrapper(name, _originals[name])


def unregister():
    """Restore HoloViews' original ``downsample1d`` implementations."""
    algs = _algorithms()
    for name, orig in list(_originals.items()):
        if getattr(algs.get(name), "_datashader_rs", False):
            algs[name] = orig


def is_registered() -> bool:
    """Whether ``register()`` is in effect."""
    algs = _algorithms()
    return any(getattr(algs.get(name), "_datashader_rs", False) for name in ("lttb", "minmax", "m4", "minmax-lttb"))


@contextlib.contextmanager
def accelerated():
    """``register()`` for the duration of a ``with`` block, restoring the prior state on exit."""
    was = is_registered()
    register()
    try:
        yield
    finally:
        if not was:
            unregister()
