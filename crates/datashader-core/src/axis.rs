use crate::Error;

/// One linear axis: a data range, inclusive on both ends, mapped onto `n` bins.
///
/// The mapping reproduces datashader's `LinearAxis.compute_scale_and_translate` and
/// `Point._build_extend`: `scale = n / (hi - lo)`, `translate = -lo * scale`, and the bin of
/// `v` is `int(v * scale + translate)`. Points on `hi` fold into the last bin; NaN and
/// out-of-range values are dropped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    lo: f64,
    hi: f64,
    scale: f64,
    translate: f64,
    pub(crate) n: usize,
    browser: Option<BrowserRule>,
}

/// The float32 pixel rule of datashader.js (JS CPU and WGSL) for coordinates stored as float32
/// offsets from a float64 origin; see [`Axis::browser`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BrowserRule {
    lo: f32,
    hi: f32,
    scale: f32,
}

impl BrowserRule {
    #[inline(always)]
    pub(crate) fn pixel(&self, v: f64, n: usize) -> Option<usize> {
        // Offsets are float32, so this cast is exact for them; float64 input is rounded as the
        // browser rounds it on upload.
        let v = v as f32;
        if !(self.lo <= v && v <= self.hi) {
            return None;
        }
        // Rust does not contract f32 `a * b` after `-` into an FMA, so this is the browser's
        // `fround(fround(v - lo) * scale)`. `v >= lo` makes it non-negative, so the cast's
        // truncation is the browser's floor (and avoids a floorf call on baseline x86-64).
        let f = (v - self.lo) * self.scale;
        Some((f as usize).min(n - 1))
    }
}

impl Axis {
    /// Fails if `n` is zero or the range is not finite with `lo < hi`.
    pub fn new(lo: f64, hi: f64, n: usize) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::NoBins);
        }
        let scale = n as f64 / (hi - lo);
        if !(lo.is_finite() && hi.is_finite() && scale.is_finite() && scale > 0.0) {
            return Err(Error::InvalidRange { lo, hi });
        }
        Ok(Self {
            lo,
            hi,
            scale,
            translate: -lo * scale,
            n,
            browser: None,
        })
    }

    /// An axis that bins like datashader.js in the browser, for coordinates given as float32
    /// offsets from `origin`.
    ///
    /// `lo` and `hi` are absolute. The bounds become `f32(lo - origin)` and
    /// `f32(hi - origin)` (subtracted in float64), the scale `f32(n / (hi - lo))`, and the bin
    /// of an offset `v` is `floor(f32(f32(v - lo) * scale))` in float32 arithmetic, clamped to
    /// the bins. Server and browser give identical aggregates when both offset the points from
    /// the same origin. Fails like [`Axis::new`], and when the float32 scale is not finite.
    pub fn browser(lo: f64, hi: f64, n: usize, origin: f64) -> Result<Self, Error> {
        let mut axis = Self::new(lo, hi, n)?;
        let scale = axis.scale as f32;
        let (blo, bhi) = ((lo - origin) as f32, (hi - origin) as f32);
        if !(origin.is_finite()
            && scale.is_finite()
            && scale > 0.0
            && blo.is_finite()
            && bhi.is_finite())
        {
            return Err(Error::InvalidRange { lo, hi });
        }
        axis.browser = Some(BrowserRule {
            lo: blo,
            hi: bhi,
            scale,
        });
        Ok(axis)
    }

    /// Whether this axis bins with the browser's float32 rule ([`Axis::browser`]).
    #[inline(always)]
    pub fn is_browser(&self) -> bool {
        self.browser.is_some()
    }

    #[inline(always)]
    pub(crate) fn browser_rule(&self) -> Option<&BrowserRule> {
        self.browser.as_ref()
    }

    /// Bin of `v`, or `None` if it is NaN or outside the range. For a [`Axis::browser`] axis
    /// `v` is an offset from the origin.
    #[inline(always)]
    pub fn pixel(&self, v: f64) -> Option<usize> {
        match &self.browser {
            Some(rule) => rule.pixel(v, self.n),
            None => self.exact_pixel(v),
        }
    }

    /// [`pixel`](Self::pixel) for an axis known not to be a browser axis; lets the kernels
    /// keep the check out of their loops.
    #[inline(always)]
    pub(crate) fn exact_pixel(&self, v: f64) -> Option<usize> {
        // NaN fails both comparisons, so it is skipped here.
        if !(self.lo <= v && v <= self.hi) {
            return None;
        }
        // The saturating cast sends the tiny negatives from rounding to 0, like `int()`.
        // The upper bound lands on bin `n` and is folded into the last bin.
        Some(((v * self.scale + self.translate) as usize).min(self.n - 1))
    }

    // Clipping and pixel mapping must use the same coordinate system, including
    // when the vertices are offsets rather than absolute coordinates.
    pub(crate) fn clip_bounds(&self) -> (f64, f64) {
        match self.browser {
            Some(r) => (r.lo as f64, r.hi as f64),
            None => (self.lo, self.hi),
        }
    }

    #[inline]
    pub(crate) fn clipped_pixel(&self, v: f64) -> usize {
        // Clipping can leave an endpoint a few ulps outside the range.
        match self.browser {
            Some(r) => (((v as f32 - r.lo) * r.scale) as usize).min(self.n - 1),
            None => ((v * self.scale + self.translate) as usize).min(self.n - 1),
        }
    }

    /// Continuous pixel coordinate with pixel centres on integers, as datashader's polygon fill
    /// maps vertices. A browser axis computes it in float32.
    #[inline]
    pub(crate) fn centred(&self, v: f64) -> f64 {
        match self.browser {
            Some(r) => ((v as f32 - r.lo) * r.scale - 0.5) as f64,
            None => v * self.scale + self.translate - 0.5,
        }
    }

    /// Bin of a geometry vertex: datashader's `MultiPointGeometry` moves only a value equal to
    /// the upper bound into the previous bin, rather than folding everything at or past `n`.
    #[inline]
    pub(crate) fn vertex_pixel(&self, v: f64) -> Option<usize> {
        if self.browser.is_some() {
            return self.pixel(v);
        }
        if !(self.lo <= v && v <= self.hi) {
            return None;
        }
        let i = (v * self.scale + self.translate) as usize;
        Some(if v == self.hi { i.saturating_sub(1) } else { i }.min(self.n - 1))
    }

    /// Lower bound of the range.
    pub fn lo(&self) -> f64 {
        self.lo
    }

    /// Upper bound of the range.
    pub fn hi(&self) -> f64 {
        self.hi
    }

    /// Bins per data unit, `n / (hi - lo)`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// `-lo * scale`, so that the bin is `v * scale + translate`.
    pub fn translate(&self) -> f64 {
        self.translate
    }

    /// Number of bins.
    pub fn bins(&self) -> usize {
        self.n
    }
}

/// A `width` by `height` grid over explicit x and y ranges, like `ds.Canvas` with linear axes.
///
/// Aggregates are row-major with shape `(height, width)`: row `j` holds the bins of the
/// `j`-th y bin counted from `y_range.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canvas {
    x: Axis,
    y: Axis,
}

impl Canvas {
    /// ```
    /// let canvas = datashader_core::Canvas::new((0.0, 1.0), (0.0, 1.0), 600, 400)?;
    /// assert_eq!(canvas.shape(), [400, 600]);
    /// # Ok::<(), datashader_core::Error>(())
    /// ```
    pub fn new(
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
    ) -> Result<Self, Error> {
        Ok(Self {
            x: Axis::new(x_range.0, x_range.1, width)?,
            y: Axis::new(y_range.0, y_range.1, height)?,
        })
    }

    /// A canvas that bins like datashader.js, for coordinates given as float32 offsets from
    /// `origin`; see [`Axis::browser`].
    pub fn browser(
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        origin: (f64, f64),
    ) -> Result<Self, Error> {
        Ok(Self {
            x: Axis::browser(x_range.0, x_range.1, width, origin.0)?,
            y: Axis::browser(y_range.0, y_range.1, height, origin.1)?,
        })
    }

    pub fn from_axes(x: Axis, y: Axis) -> Self {
        Self { x, y }
    }

    pub fn x(&self) -> &Axis {
        &self.x
    }

    pub fn y(&self) -> &Axis {
        &self.y
    }

    pub fn width(&self) -> usize {
        self.x.n
    }

    pub fn height(&self) -> usize {
        self.y.n
    }

    /// `[height, width]`.
    pub fn shape(&self) -> [usize; 2] {
        [self.y.n, self.x.n]
    }

    /// `width * height`.
    pub fn cells(&self) -> usize {
        self.x.n * self.y.n
    }

    /// Row-major cell of a point, or `None` if it falls outside the canvas.
    #[inline(always)]
    pub fn cell(&self, x: f64, y: f64) -> Option<usize> {
        match (self.x.pixel(x), self.y.pixel(y)) {
            (Some(px), Some(py)) => Some(py * self.x.n + px),
            _ => None,
        }
    }
}
