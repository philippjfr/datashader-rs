import pytest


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
