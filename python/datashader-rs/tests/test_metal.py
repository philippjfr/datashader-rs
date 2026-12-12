import pytest


def test_metal_module_points_at_gpu():
    with pytest.raises(ImportError, match="datashader_rs.gpu"):
        import datashader_rs.metal  # noqa: F401
