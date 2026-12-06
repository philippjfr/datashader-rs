"""tf.shade(shading='predominance' / 'entropy') against the numpy OKLab reference."""

import sys
from pathlib import Path

import numpy as np
import pytest
from datashader_rs import tf

sys.path.insert(0, str(Path(__file__).parents[3] / "tests" / "fixtures" / "oklab"))
import oklab_reference as ref  # noqa: E402

KEY = [(0, 255, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255), (255, 255, 0)]
RAMP = [(59, 15, 112), (140, 41, 129), (222, 73, 104), (254, 159, 109), (252, 253, 191)]


def counts(ncat, h=30, w=40, seed=3):
    rng = np.random.default_rng(seed)
    # Pure, mixed, sparse and empty pixels: a dominant category with a varying share.
    c = rng.poisson(rng.uniform(0, 6, (h, w, 1)) * rng.dirichlet(np.full(ncat, 0.4), (h, w)))
    c[:3] = 0
    c[5, :, 1 % ncat] = 1000
    return c.astype(np.uint32)


def normalized_totals(c, how):
    values, (lo, hi) = tf.normalize(c.sum(-1, dtype=np.uint32), how)
    return np.clip((values - lo) / (hi - lo), 0, 1) if hi > lo else np.ones_like(values)


def unpack(img):
    return np.asarray(img).view(np.uint8).reshape(*np.shape(img), 4)


@pytest.mark.parametrize("how", ["linear", "log", "cbrt", "eq_hist"])
@pytest.mark.parametrize("ncat", [1, 2, 5])
@pytest.mark.parametrize("shading", ["predominance", "entropy"])
def test_matches_numpy_reference(shading, ncat, how):
    c = counts(ncat)
    palette = dict(color_key=KEY[:ncat]) if shading == "predominance" else dict(cmap=RAMP)
    got = unpack(
        tf.shade(c, how=how, shading=shading, lightness=(0.3, 0.85), alpha=230, **palette)
    )
    t = normalized_totals(c, how)
    want = ref.shade(c, t, shading, KEY if shading == "predominance" else RAMP, (0.3, 0.85), 230)
    assert (got[..., 3] == want[..., 3]).all()
    diff = np.abs(got.astype(int) - want.astype(int))
    assert diff.max() <= 1, diff.max()


def test_purity_and_lightness_read_independently():
    c = np.zeros((1, 4, 2), np.uint32)
    c[0, 0] = [5, 0]
    c[0, 1] = [500, 0]
    c[0, 2] = [250, 250]
    kw = dict(how="linear", shading="predominance", color_key=["red", "blue"], lightness=(0.3, 0.65))
    img = unpack(tf.shade(c, **kw))[0]
    lab = ref.rgb_to_oklab(img[:3, :3])
    assert lab[0, 0] < lab[1, 0]  # more points, lighter
    assert np.hypot(*lab[2, 1:]) < 0.01  # an even split is grey
    assert np.hypot(*lab[1, 1:]) > 0.1


def test_rejects_bad_options():
    c = counts(2)
    with pytest.raises(ValueError, match="lightness"):
        tf.shade(c, shading="predominance", lightness=(0, 2))
    with pytest.raises(ValueError, match="shading"):
        tf.shade(c, shading="bogus")
    with pytest.raises(ValueError, match="count aggregate"):
        tf.shade(c.sum(-1), shading="predominance")
