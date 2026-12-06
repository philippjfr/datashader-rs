"""numpy reference for the OKLab predominance and entropy shadings of count_cat aggregates.

Written from the description (Ottosson's OKLab, purity rescaled from 1/ncat to 1, chroma
bisected into sRGB) rather than ported from datashader-core, so the backends are checked
against an independent implementation. ``t`` is the per-pixel total normalised to [0, 1];
the tests compute it with datashader-core's or datashader-js's ``normalize`` so that only
the colour math is compared here.
"""

import numpy as np

M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
M2_INV = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ]
)
M1_INV = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ]
)


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def rgb_to_oklab(rgb):
    """OKLab of (..., 3) 8-bit sRGB colours."""
    lms = np.cbrt(to_linear(np.asarray(rgb, float) / 255) @ M1.T)
    return lms @ M2.T


def oklab_to_linear(lab):
    return (np.asarray(lab, float) @ M2_INV.T) ** 3 @ M1_INV.T


def oklch_to_rgb(L, ab_dir, chroma, steps=16, eps=1e-5):
    """8-bit sRGB of lightness L (n,), hue directions (n, 2) and chroma (n,), with the chroma
    bisected into the gamut where it does not fit."""

    def lin(c):
        return oklab_to_linear(np.column_stack([L, ab_dir * c[:, None]]))

    def ok(rgb):
        return np.all((rgb >= -eps) & (rgb <= 1 + eps), axis=1)

    chroma = np.asarray(chroma, float)
    rgb = lin(chroma)
    out = ~ok(rgb)
    lo, hi = np.zeros_like(chroma), chroma.copy()
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        good = ok(lin(mid))
        lo = np.where(good, mid, lo)
        hi = np.where(good, hi, mid)
    rgb = np.where(out[:, None], lin(lo), rgb)
    return np.floor(to_srgb(np.clip(rgb, 0, 1)) * 255 + 0.5).astype(np.uint8)


def _hue(lab):
    c = np.hypot(lab[..., 1], lab[..., 2])
    d = np.where(c[..., None] > 0, lab[..., 1:] / np.where(c > 0, c, 1)[..., None], 0)
    return d, c


def shade(counts, t, shading, colors, lightness=(0.35, 0.9), alpha=255):
    """RGBA uint8 ``(height, width, 4)`` of a ``(height, width, ncat)`` count aggregate, row 0
    at the bottom. ``colors`` is the colour key (predominance) or the colormap stops (entropy)
    as ``(r, g, b)`` rows."""
    counts = np.asarray(counts)
    h, w, ncat = counts.shape
    flat = counts.reshape(-1, ncat).astype(np.float64)
    total = flat.sum(1)
    full = total > 0
    out = np.zeros((h * w, 4), np.uint8)
    L = lightness[0] + (lightness[1] - lightness[0]) * np.asarray(t, float).reshape(-1)[full]
    f = flat[full]
    if shading == "predominance":
        d, c = _hue(rgb_to_oklab(np.asarray(colors, float)[:ncat]))
        k = f.argmax(1)
        if ncat > 1:
            p = f.max(1) / f.sum(1)
            s = np.clip((p - 1 / ncat) / (1 - 1 / ncat), 0, 1)
        else:
            s = np.ones(len(f))
        rgb = oklch_to_rgb(L, d[k], c[k] * s)
    elif shading == "entropy":
        p = f / f.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            hsum = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1)
        e = np.clip(hsum / np.log(ncat), 0, 1) if ncat > 1 else np.zeros(len(f))
        stops = np.asarray(colors, float)
        if len(stops) == 1:
            base = np.repeat(stops, len(e), 0)
        else:
            pos = e * (len(stops) - 1)
            k = np.minimum(np.floor(pos).astype(int), len(stops) - 2)
            wgt = (pos - k)[:, None]
            base = stops[k] + (stops[k + 1] - stops[k]) * wgt
        d, c = _hue(rgb_to_oklab(np.floor(base + 0.5)))
        rgb = oklch_to_rgb(L, d, c)
    else:
        raise ValueError(shading)
    out[full, :3] = rgb
    out[full, 3] = alpha
    return out.reshape(h, w, 4)
