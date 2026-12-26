import os

import pytest


def gpu_skip_reason():
    """Return a pytest skip reason if wgpu tests should skip, or None; fail if forced on CI."""
    try:
        import datashader_rs.gpu as dg
    except ImportError:
        return "datashader_rs.gpu not built"
    forced = os.environ.get("DATASHADER_RS_TEST_GPU") == "1"
    if not dg.is_available():
        if forced:
            raise RuntimeError("DATASHADER_RS_TEST_GPU=1 but no wgpu adapter is available")
        return "no wgpu adapter"
    # GitHub's macOS runners expose an "Apple Paravirtual device" that is not a real GPU.
    if "Paravirtual" in dg.device_info()["name"] and not forced:
        return "paravirtual GPU"
    return None


@pytest.fixture
def calls(monkeypatch):
    """Counts calls into datashader's pandas pipeline and into the Rust kernels from
    `datashader_rs.datashader`, which is left unregistered afterwards."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("datashader")
    import datashader_rs.datashader as dsr
    from datashader.core import bypixel

    counts = {"original": 0, "rust": 0}

    def wrap(name, fn):
        def spy(*args, **kwargs):
            counts[name] += 1
            return fn(*args, **kwargs)

        return spy

    dsr.unregister()
    lookup = bypixel.pipeline._lookup
    monkeypatch.setitem(lookup, pd.DataFrame, wrap("original", lookup[pd.DataFrame]))
    monkeypatch.setattr(dsr, "points_aggregate", wrap("rust", dsr.points_aggregate))
    monkeypatch.setattr(dsr, "points_count_cat", wrap("rust", dsr.points_count_cat))
    yield counts
    dsr.unregister()


@pytest.fixture
def always_accelerate(monkeypatch):
    """Lifts the size thresholds below which `datashader_rs.datashader` leaves calls to
    datashader for speed, so small test frames take the Rust path. Returns the defaults."""
    pytest.importorskip("datashader")
    import datashader_rs.datashader as dsr

    defaults = {"BY_MIN_ROWS": dsr.BY_MIN_ROWS, "MIN_POINTS_PER_PIXEL": dsr.MIN_POINTS_PER_PIXEL}
    monkeypatch.setattr(dsr, "BY_MIN_ROWS", 0)
    monkeypatch.setattr(dsr, "MIN_POINTS_PER_PIXEL", {})
    return defaults
