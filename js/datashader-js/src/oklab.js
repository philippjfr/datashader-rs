// OKLab lightness shading of count_cat aggregates, the JS counterpart of
// datashader_core::predominance (and of light_shade in shade.wgsl). Lightness comes from the
// per-pixel total normalised with `how`; hue and chroma from the dominant category's colour
// scaled by its purity ('predominance') or from a colormap at the pixel's entropy ('entropy').

/** Default OKLab lightness of the sparsest and densest non-empty pixels. */
export const DEFAULT_LIGHTNESS = Object.freeze([0.35, 0.9]);
/** Shadings of count_cat aggregates: datashader's colour mixing, or one of the OKLab ones. */
export const SHADINGS = Object.freeze(['mix', 'predominance', 'entropy']);

const GAMUT_STEPS = 16;
const GAMUT_EPS = 1e-5;

const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

/**
 * OKLab [L, a, b] of an 8-bit sRGB colour.
 * @param {[number, number, number]} rgb
 * @returns {[number, number, number]}
 */
export function rgbToOklab(rgb) {
  const [r, g, b] = rgb.map((c) => toLinear(c / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToLinear(L, a, b, out) {
  let l = L + 0.3963377774 * a + 0.2158037573 * b;
  let m = L - 0.1055613458 * a - 0.0638541728 * b;
  let s = L - 0.0894841775 * a - 1.291485548 * b;
  l = l * l * l;
  m = m * m * m;
  s = s * s * s;
  out[0] = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  out[1] = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  out[2] = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;
  return out;
}

const inGamut = (c) => c.every((v) => v >= -GAMUT_EPS && v <= 1 + GAMUT_EPS);

/**
 * Hue direction and chroma of an 8-bit sRGB colour in OKLab: [cos h, sin h, chroma].
 * @param {[number, number, number]} rgb
 * @returns {[number, number, number]}
 */
export function hueChroma(rgb) {
  const [, a, b] = rgbToOklab(rgb);
  const c = Math.hypot(a, b);
  return c > 0 ? [a / c, b / c, c] : [0, 0, 0];
}

const scratch = [0, 0, 0];

/**
 * The 8-bit sRGB colour with OKLab lightness `L`, hue direction (cos, sin) and chroma `c`,
 * the chroma bisected into the sRGB gamut when it does not fit. Written to out[o..o+3].
 */
export function oklchToRgb(L, cos, sin, c, out, o = 0) {
  let rgb = oklabToLinear(L, c * cos, c * sin, scratch);
  if (!inGamut(rgb)) {
    let lo = 0;
    let hi = c;
    for (let it = 0; it < GAMUT_STEPS; it++) {
      const mid = 0.5 * (lo + hi);
      if (inGamut(oklabToLinear(L, mid * cos, mid * sin, scratch))) lo = mid;
      else hi = mid;
    }
    rgb = oklabToLinear(L, lo * cos, lo * sin, scratch);
  }
  for (let ch = 0; ch < 3; ch++) out[o + ch] = Math.floor(toSrgb(Math.min(Math.max(rgb[ch], 0), 1)) * 255 + 0.5);
}

/** Normalised entropy of the counts data[i*ncat .. (i+1)*ncat), as datashader_core::Mixing. */
export function entropyAt(data, i, ncat, total) {
  if (ncat < 2) return 0;
  let h = 0;
  for (let k = 0; k < ncat; k++) {
    const c = data[i * ncat + k];
    if (c > 0) {
      const p = c / total;
      h -= p * Math.log(p);
    }
  }
  return Math.min(Math.max(h / Math.log(ncat), 0), 1);
}

// Most pixels repeat a colour: the lightness depends only on the total (t(i) is a function of
// totals[i]) and hue and chroma only on the dominant category and its count, or on the
// entropy. Each distinct (total, hue key) is converted to sRGB once, up to this many.
const MEMO_LIMIT = 1 << 18;

/**
 * Shade a count_cat aggregate (data in cell-major order, ncat counts per cell) in OKLab.
 * `t(i)` is the normalised total of cell i in [0, 1] and must depend on totals[i] only;
 * `colors` the colour key ('predominance') or `stops` the colormap ('entropy'). Returns RGBA
 * bytes with row 0 at the bottom flipped to the top, as ImageData.
 * @returns {Uint8ClampedArray}
 */
export function shadeLightness({ width, height, ncat, data }, totals, t, { shading, colors, stops, lightness, alpha }) {
  const ncell = width * height;
  const img = new Uint8ClampedArray(ncell * 4);
  const [l0, l1] = lightness;
  if (!(l0 >= 0 && l0 <= 1 && l1 >= 0 && l1 <= 1)) throw new Error('lightness must be between 0 and 1');
  const hues = shading === 'predominance' ? colors.map(hueChroma) : null;
  const floorP = 1 / ncat;
  const px = [0, 0, 0];
  const memo = new Map();
  let memoSize = 0;
  let lastTotal = -1;
  let lastKey = NaN;
  let rgb = 0;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      const total = totals[i];
      if (total === 0) continue;
      let best = 0;
      let k = 0;
      let e = 0;
      let key;
      if (hues) {
        for (let j = 0; j < ncat; j++) {
          const v = data[i * ncat + j];
          if (v > best) {
            best = v;
            k = j;
          }
        }
        key = best * ncat + k;
      } else {
        key = e = entropyAt(data, i, ncat, total);
      }
      if (total !== lastTotal || key !== lastKey) {
        let byKey = memo.get(total);
        if (byKey === undefined) {
          byKey = new Map();
          memo.set(total, byKey);
        }
        const hit = byKey.get(key);
        if (hit === undefined) {
          let cos;
          let sin;
          let c;
          if (hues) {
            const s = ncat < 2 ? 1 : Math.min(Math.max((best / total - floorP) / (1 - floorP), 0), 1);
            [cos, sin, c] = hues[k];
            c *= s;
          } else {
            rampAt(stops, e, px);
            [cos, sin, c] = hueChroma(px);
          }
          oklchToRgb(l0 + (l1 - l0) * t(i), cos, sin, c, px);
          rgb = (px[0] << 16) | (px[1] << 8) | px[2];
          if (memoSize < MEMO_LIMIT) {
            byKey.set(key, rgb);
            memoSize++;
          }
        } else {
          rgb = hit;
        }
        lastTotal = total;
        lastKey = key;
      }
      const o = (dst + col) * 4;
      img[o] = rgb >> 16;
      img[o + 1] = (rgb >> 8) & 255;
      img[o + 2] = rgb & 255;
      img[o + 3] = alpha;
    }
  }
  return img;
}

// A colormap at e in [0, 1], interpolated linearly in 8-bit sRGB and rounded (as
// datashader_core::predominance::ramp_at followed by rounding).
function rampAt(stops, e, out) {
  if (stops.length === 1) {
    for (let ch = 0; ch < 3; ch++) out[ch] = stops[0][ch];
    return;
  }
  const pos = Math.min(Math.max(e, 0), 1) * (stops.length - 1);
  const k = Math.min(Math.floor(pos), stops.length - 2);
  const w = pos - k;
  for (let ch = 0; ch < 3; ch++) out[ch] = Math.floor(stops[k][ch] + (stops[k + 1][ch] - stops[k][ch]) * w + 0.5);
}

// The largest quantized entropy of an entropy_count summary (12 bits), standing for 1.
const ENTROPY_SCALE = 4095;
// Lightness levels of the gamut table; the largest chroma that fits is interpolated between.
const GAMUT_LEVELS = 1024;

// The linear value from which each 8-bit sRGB code is the rounded one, so that a channel
// converts with a table lookup and at most a few comparisons instead of a pow.
let srgbThresholds = null;
let srgbStart = null;
const SRGB_INDEX = 4096;

function srgbTables() {
  if (srgbThresholds) return;
  srgbThresholds = new Float64Array(257);
  for (let b = 0; b < 256; b++) srgbThresholds[b] = toLinear((b + 0.5) / 255);
  srgbThresholds[256] = Infinity;
  srgbStart = new Uint8Array(SRGB_INDEX + 1);
  let b = 0;
  for (let i = 0; i <= SRGB_INDEX; i++) {
    while (b < 255 && srgbThresholds[b] <= i / SRGB_INDEX) b++;
    srgbStart[i] = b;
  }
}

// floor(toSrgb(clamp(v, 0, 1)) * 255 + 0.5), as oklchToRgb rounds.
function linearToByte(v) {
  if (!(v > 0)) return 0;
  if (v >= 1) return 255;
  let b = srgbStart[Math.floor(v * SRGB_INDEX)];
  while (v >= srgbThresholds[b]) b++;
  return b;
}

// The largest chroma along (cos, sin) that fits sRGB at lightness L, by the same bisection as
// oklchToRgb, starting from chroma c.
function maxChroma(L, cos, sin, c) {
  if (inGamut(oklabToLinear(L, c * cos, c * sin, scratch))) return c;
  let lo = 0;
  let hi = c;
  for (let it = 0; it < GAMUT_STEPS; it++) {
    const mid = 0.5 * (lo + hi);
    if (inGamut(oklabToLinear(L, mid * cos, mid * sin, scratch))) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * Shades a summary aggregate (planes of the totals, then for predominance the totals minus
 * the largest counts and the dominant categories, for entropy the 12-bit entropies; see
 * datashader_core::mixing::summary) like shadeLightness shades the counts it summarises.
 * `t(i)` is the normalised total. Predominance reads the largest in-gamut chroma of each
 * category's hue from a table over lightness instead of bisecting per pixel, and converts to
 * sRGB through a threshold table; both stay within one 8-bit step.
 * @returns {Uint8ClampedArray}
 */
export function shadeSummaryLightness({ width, height, ncat, data }, t, { shading, colors, stops, lightness, alpha }) {
  srgbTables();
  const n = width * height;
  const img = new Uint8ClampedArray(n * 4);
  const out32 = new Uint32Array(img.buffer);
  const [l0, l1] = lightness;
  if (!(l0 >= 0 && l0 <= 1 && l1 >= 0 && l1 <= 1)) throw new Error('lightness must be between 0 and 1');
  const totals = data.subarray(0, n);
  const second = data.subarray(n, 2 * n);
  const dominant = shading === 'predominance' ? data.subarray(2 * n, 3 * n) : null;
  const floorP = 1 / ncat;
  const dl = l1 - l0;
  let hues = null;
  let gamut = null;
  if (shading === 'predominance') {
    hues = colors.slice(0, ncat).map(hueChroma);
    // gamut[k][j]: largest chroma of hue k at lightness l0 + dl * j / (GAMUT_LEVELS - 1).
    gamut = hues.map(([cos, sin, c]) => {
      const g = new Float64Array(GAMUT_LEVELS + 1);
      for (let j = 0; j < GAMUT_LEVELS; j++) g[j] = maxChroma(l0 + (dl * j) / (GAMUT_LEVELS - 1), cos, sin, c);
      g[GAMUT_LEVELS] = g[GAMUT_LEVELS - 1];
      return g;
    });
  }
  // Entropy: hue and chroma of the 8-bit ramp colour at each quantized entropy.
  const ramp = shading === 'entropy' ? new Float64Array((ENTROPY_SCALE + 1) * 3) : null;
  if (ramp) {
    const px = [0, 0, 0];
    for (let e = 0; e <= ENTROPY_SCALE; e++) {
      rampAt(stops, e / ENTROPY_SCALE, px);
      ramp.set(hueChroma(px), e * 3);
    }
  }
  const lin = [0, 0, 0];
  const a24 = (alpha & 255) * 0x1000000;
  for (let row = 0; row < height; row++) {
    const dst = (height - 1 - row) * width;
    for (let col = 0; col < width; col++) {
      const i = row * width + col;
      const total = totals[i];
      if (total === 0) continue;
      const tt = t(i);
      const L = l0 + dl * tt;
      let cos;
      let sin;
      let c;
      if (hues) {
        const k = Math.min(dominant[i], ncat - 1);
        const p = (total - second[i]) / total;
        const s = ncat < 2 ? 1 : Math.min(Math.max((p - floorP) / (1 - floorP), 0), 1);
        const h = hues[k];
        cos = h[0];
        sin = h[1];
        c = h[2] * s;
        const pos = tt * (GAMUT_LEVELS - 1);
        const j = Math.min(Math.floor(pos), GAMUT_LEVELS - 1);
        const g = gamut[k];
        const cmax = g[j] + (g[j + 1] - g[j]) * (pos - j);
        if (c > cmax) c = cmax;
        oklabToLinear(L, c * cos, c * sin, lin);
      } else {
        const e = Math.min(second[i], ENTROPY_SCALE) * 3;
        cos = ramp[e];
        sin = ramp[e + 1];
        c = maxChroma(L, cos, sin, ramp[e + 2]);
        oklabToLinear(L, c * cos, c * sin, lin);
      }
      out32[dst + col] = (linearToByte(lin[0]) | (linearToByte(lin[1]) << 8) | (linearToByte(lin[2]) << 16)) + a24;
    }
  }
  return img;
}
