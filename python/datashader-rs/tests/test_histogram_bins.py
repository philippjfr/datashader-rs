import numpy as np
import pytest

from datashader_rs import histogram_bins


@pytest.mark.parametrize("parallel", [False, True])
def test_histogram_bins(parallel):
    rng = np.random.default_rng(42)
    edges = np.linspace(-1, 2, 31)
    x = np.r_[edges, np.nextafter(edges, -np.inf), np.nan, rng.normal(size=300_000)]
    w = rng.normal(size=x.size)
    w[::41] = np.nan
    codes = rng.integers(-1, 4, size=x.size, dtype=np.int32)
    counts, sums = histogram_bins(x, 30, (-1, 2), parallel=parallel)
    np.testing.assert_array_equal(counts, np.histogram(x, edges)[0])
    assert sums is None
    counts, sums = histogram_bins(x, 30, (-1, 2), categories=codes, ncat=3, weights=w, parallel=parallel)
    for i in range(3):
        mask = (codes == i) & np.isfinite(w)
        np.testing.assert_array_equal(counts[i::3], np.histogram(x[mask], edges)[0])
        np.testing.assert_allclose(sums[i::3], np.histogram(x[mask], edges, weights=w[mask])[0], atol=1e-10)


def test_invalid_histogram():
    with pytest.raises(ValueError, match="length"):
        histogram_bins(np.ones(1), 2, (0, 1), weights=np.ones(2))
