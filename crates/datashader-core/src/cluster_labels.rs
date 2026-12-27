//! Cluster labels: where to write category names over an aggregated embedding.
//!
//! Labels come from the data rather than from one centroid per category. [`anchors`] takes a
//! coarse per-category count grid of the current view (a [`count_cat`](crate::count_cat)
//! aggregate at a few screen pixels per cell), smooths each category's plane, thresholds it
//! relative to the category's peak and splits it into 8-connected components. Every component
//! that holds enough of the category's visible rows gets an anchor at its smoothed density
//! peak, which stays on the data for curved or ring-shaped clusters where the mean would fall
//! into empty space. A category split into islands gets one anchor per island; fragments get
//! none.
//!
//! [`hierarchical_anchors`] adds a second, finer category column (subtypes of the coarse
//! types): a coarse group that covers enough of the view is replaced by the anchors of its fine
//! categories, so zooming into a cluster labels its parts.
//!
//! [`place`] lays the label boxes out in screen space: in priority order, each label tries its
//! anchor and then eight offsets around it, and is dropped when every position overlaps a
//! label placed before it or leaves the view.
//!
//! Both steps take the previous frame's result, so labels keep their position across small
//! pans and zooms instead of following every shift of the density peak.

use crate::Error;

/// Tuning of [`anchors`] and [`hierarchical_anchors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelOptions {
    /// Radius in cells of the box blur, applied twice per axis (close to a Gaussian). 0 skips
    /// smoothing.
    pub smooth: usize,
    /// Cells whose smoothed density is at least this share of the category's peak belong to
    /// one of its components.
    pub threshold: f64,
    /// Share of the category's visible rows a component needs to be labelled.
    pub min_share: f64,
    /// Rows a component needs to be labelled.
    pub min_count: u64,
    /// Share of all rows in a component's cells (of every category) that must be of its
    /// category, so a category sprinkled through another's cluster gets no label there.
    pub min_purity: f64,
    /// Share of the grid's cells a coarse group's components must cover before
    /// [`hierarchical_anchors`] shows its fine categories instead.
    pub fine_coverage: f64,
}

impl Default for LabelOptions {
    fn default() -> Self {
        Self {
            smooth: 1,
            threshold: 0.15,
            min_share: 0.1,
            min_count: 10,
            min_purity: 0.2,
            fine_coverage: 0.2,
        }
    }
}

/// A per-category count grid, laid out like [`CategoricalGrid`](crate::CategoricalGrid):
/// `height * width * ncat` counts, row-major with the counts of one cell contiguous.
#[derive(Clone, Copy, Debug)]
pub struct CategoryCounts<'a> {
    pub counts: &'a [u32],
    pub width: usize,
    pub height: usize,
    pub ncat: usize,
}

impl<'a> CategoryCounts<'a> {
    pub fn new(counts: &'a [u32], width: usize, height: usize, ncat: usize) -> Result<Self, Error> {
        let grid = Self {
            counts,
            width,
            height,
            ncat,
        };
        grid.check()?;
        Ok(grid)
    }

    fn check(&self) -> Result<(), Error> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(self.ncat))
            .ok_or_else(|| Error::Invalid("label grid is too large".into()))?;
        if self.counts.len() != expected {
            return Err(Error::LengthMismatch {
                name: "counts",
                len: self.counts.len(),
                expected,
            });
        }
        Ok(())
    }
}

/// Where one label goes, in grid coordinates: cell `(col, row)` spans `col..col + 1` in `x`
/// and `row..row + 1` in `y`, with row 0 at the bottom of the y range like the aggregate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    /// 0 for a category of the coarse grid, 1 for one of the fine grid.
    pub level: u8,
    pub category: u32,
    pub x: f64,
    pub y: f64,
    /// Rows counted in the anchor's component.
    pub count: u64,
    /// Cells in the component.
    pub cells: u32,
    /// The entry of `previous` this anchor kept its position from.
    pub previous: Option<usize>,
}

/// An anchor of the previous frame, converted to the current grid's coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviousAnchor {
    pub level: u8,
    pub category: u32,
    pub x: f64,
    pub y: f64,
}

/// A previous anchor stays where it was while its cell's smoothed density is at least this
/// share of its component's peak.
const KEEP_SHARE: f32 = 0.5;

/// Anchors of the categories of `grid`, most rows first (ties by category, then position).
///
/// Fails if the options are out of range.
pub fn anchors(
    grid: CategoryCounts<'_>,
    options: &LabelOptions,
    previous: &[PreviousAnchor],
) -> Result<Vec<Anchor>, Error> {
    grid.check()?;
    check_options(options)?;
    let mut out = Vec::new();
    let mut used = vec![false; previous.len()];
    let mut scratch = Scratch::new(grid);
    for c in 0..grid.ncat {
        category_anchors(
            grid,
            c,
            0,
            options,
            previous,
            &mut used,
            &mut scratch,
            &mut out,
        );
    }
    sort(&mut out);
    Ok(out)
}

/// Anchors with a two-level hierarchy: the coarse categories of `coarse`, except that a coarse
/// group whose components cover at least [`LabelOptions::fine_coverage`] of the grid is
/// replaced by the anchors of its fine categories in `fine` (those whose entry in `parents`
/// is the group). `parents` maps each fine category to its coarse one, -1 for none; see
/// [`parents`]. Both grids must cover the same cells.
pub fn hierarchical_anchors(
    coarse: CategoryCounts<'_>,
    fine: CategoryCounts<'_>,
    parents: &[i32],
    options: &LabelOptions,
    previous: &[PreviousAnchor],
) -> Result<Vec<Anchor>, Error> {
    coarse.check()?;
    fine.check()?;
    check_options(options)?;
    if (coarse.width, coarse.height) != (fine.width, fine.height) {
        return Err(Error::Invalid(format!(
            "the fine grid is {}x{}, the coarse grid {}x{}",
            fine.width, fine.height, coarse.width, coarse.height
        )));
    }
    if parents.len() != fine.ncat {
        return Err(Error::LengthMismatch {
            name: "parents",
            len: parents.len(),
            expected: fine.ncat,
        });
    }
    let total = (coarse.width * coarse.height).max(1) as f64;
    let mut out = Vec::new();
    let mut used = vec![false; previous.len()];
    let mut scratch = Scratch::new(coarse);
    let mut expanded = vec![false; coarse.ncat];
    for (c, exp) in expanded.iter_mut().enumerate() {
        let start = out.len();
        let covered = category_anchors(
            coarse,
            c,
            0,
            options,
            previous,
            &mut used,
            &mut scratch,
            &mut out,
        );
        if covered as f64 >= options.fine_coverage * total && parents.contains(&(c as i32)) {
            *exp = true;
            for a in &out[start..] {
                if let Some(i) = a.previous {
                    used[i] = false;
                }
            }
            out.truncate(start);
        }
    }
    if expanded.iter().any(|&e| e) {
        scratch.set_totals(fine);
        for (f, &p) in parents.iter().enumerate() {
            if p >= 0 && (p as usize) < coarse.ncat && expanded[p as usize] {
                category_anchors(
                    fine,
                    f,
                    1,
                    options,
                    previous,
                    &mut used,
                    &mut scratch,
                    &mut out,
                );
            }
        }
    }
    sort(&mut out);
    Ok(out)
}

/// The coarse category of each fine category: the coarse code most of its rows have (the
/// lowest on ties), or -1 for a fine category without rows. Codes outside `0..ncoarse` and
/// `0..nfine` are skipped.
pub fn parents(
    coarse: &[i32],
    fine: &[i32],
    ncoarse: usize,
    nfine: usize,
) -> Result<Vec<i32>, Error> {
    if coarse.len() != fine.len() {
        return Err(Error::LengthMismatch {
            name: "fine",
            len: fine.len(),
            expected: coarse.len(),
        });
    }
    let n = ncoarse
        .checked_mul(nfine)
        .filter(|&n| n <= 1 << 24)
        .ok_or_else(|| Error::Invalid("too many coarse and fine categories".into()))?;
    let mut counts = vec![0u64; n];
    for (&c, &f) in coarse.iter().zip(fine) {
        if c >= 0 && (c as usize) < ncoarse && f >= 0 && (f as usize) < nfine {
            counts[f as usize * ncoarse + c as usize] += 1;
        }
    }
    Ok((0..nfine)
        .map(|f| {
            let row = &counts[f * ncoarse..(f + 1) * ncoarse];
            let (best, n) =
                row.iter().enumerate().fold(
                    (0, 0u64),
                    |(bi, bn), (i, &n)| if n > bn { (i, n) } else { (bi, bn) },
                );
            if n == 0 {
                -1
            } else {
                best as i32
            }
        })
        .collect())
}

fn check_options(o: &LabelOptions) -> Result<(), Error> {
    // No float formatting: it would grow the wasm build.
    let share = |name: &str, v: f64| {
        if (0.0..=1.0).contains(&v) {
            Ok(())
        } else {
            Err(Error::Invalid(format!("{name} must be in [0, 1]")))
        }
    };
    share("threshold", o.threshold)?;
    share("min_share", o.min_share)?;
    share("min_purity", o.min_purity)?;
    share("fine_coverage", o.fine_coverage)?;
    if o.smooth > 64 {
        return Err(Error::Invalid(format!(
            "smooth must be at most 64 cells, got {}",
            o.smooth
        )));
    }
    Ok(())
}

fn sort(out: &mut [Anchor]) {
    out.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then(a.level.cmp(&b.level))
            .then(a.category.cmp(&b.category))
            .then(a.y.total_cmp(&b.y))
            .then(a.x.total_cmp(&b.x))
    });
}

/// Buffers reused across categories.
struct Scratch {
    w: usize,
    h: usize,
    raw: Vec<f32>,
    density: Vec<f32>,
    tmp: Vec<f32>,
    label: Vec<u32>,
    stack: Vec<usize>,
    /// Rows of every category per cell.
    all: Vec<u64>,
}

impl Scratch {
    fn new(grid: CategoryCounts<'_>) -> Self {
        let (w, h) = (grid.width, grid.height);
        let n = w * h;
        let mut s = Self {
            all: vec![0; n],
            w,
            h,
            raw: vec![0.0; n],
            density: vec![0.0; n],
            tmp: vec![0.0; n],
            label: vec![0; n],
            stack: Vec::new(),
        };
        s.set_totals(grid);
        s
    }

    fn set_totals(&mut self, grid: CategoryCounts<'_>) {
        if grid.ncat == 0 {
            self.all.fill(0);
        } else {
            for (dst, cell) in self.all.iter_mut().zip(grid.counts.chunks_exact(grid.ncat)) {
                *dst = cell.iter().map(|&v| v as u64).sum();
            }
        }
    }
}

struct Component {
    count: u64,
    all: u64,
    cells: u32,
    peak: f32,
    peak_cell: usize,
}

/// Appends the anchors of category `c` of `grid` to `out` and returns how many cells its
/// components cover.
#[allow(clippy::too_many_arguments)]
fn category_anchors(
    grid: CategoryCounts<'_>,
    c: usize,
    level: u8,
    options: &LabelOptions,
    previous: &[PreviousAnchor],
    used: &mut [bool],
    s: &mut Scratch,
    out: &mut Vec<Anchor>,
) -> usize {
    let (w, h, k) = (s.w, s.h, grid.ncat);
    let mut total = 0u64;
    for (i, r) in s.raw.iter_mut().enumerate() {
        let v = grid.counts[i * k + c];
        total += v as u64;
        *r = v as f32;
    }
    if total == 0 || total < options.min_count {
        return 0;
    }
    s.density.copy_from_slice(&s.raw);
    for _ in 0..2 {
        blur(&mut s.density, &mut s.tmp, w, h, options.smooth);
    }
    let peak = s.density.iter().copied().fold(0.0f32, f32::max);
    if peak <= 0.0 {
        return 0;
    }
    // At least some density, so cells that blurring only grazed stay out.
    let cut = (options.threshold as f32 * peak).max(peak * 1e-6);
    s.label.fill(0);
    let mut comps: Vec<Component> = Vec::new();
    let mut covered = 0usize;
    for start in 0..w * h {
        if s.label[start] != 0 || s.density[start] < cut {
            continue;
        }
        let id = comps.len() as u32 + 1;
        let mut comp = Component {
            count: 0,
            all: 0,
            cells: 0,
            peak: 0.0,
            peak_cell: start,
        };
        s.label[start] = id;
        s.stack.clear();
        s.stack.push(start);
        while let Some(i) = s.stack.pop() {
            comp.count += s.raw[i] as u64;
            comp.all += s.all[i];
            comp.cells += 1;
            if s.density[i] > comp.peak || (s.density[i] == comp.peak && i < comp.peak_cell) {
                comp.peak = s.density[i];
                comp.peak_cell = i;
            }
            let (col, row) = ((i % w) as isize, (i / w) as isize);
            for dr in -1..=1isize {
                for dc in -1..=1isize {
                    let (cc, rr) = (col + dc, row + dr);
                    if cc < 0 || rr < 0 || cc >= w as isize || rr >= h as isize {
                        continue;
                    }
                    let j = rr as usize * w + cc as usize;
                    if s.label[j] == 0 && s.density[j] >= cut {
                        s.label[j] = id;
                        s.stack.push(j);
                    }
                }
            }
        }
        covered += comp.cells as usize;
        comps.push(comp);
    }
    let min = (options.min_share * total as f64).max(options.min_count as f64);
    for (ci, comp) in comps.iter().enumerate() {
        if (comp.count as f64) < min
            || comp.count == 0
            || (comp.count as f64) < options.min_purity * comp.all as f64
        {
            continue;
        }
        let id = ci as u32 + 1;
        let kept = previous.iter().enumerate().position(|(pi, p)| {
            if used[pi] || p.level != level || p.category as usize != c {
                return false;
            }
            if !(p.x >= 0.0 && p.y >= 0.0 && p.x < w as f64 && p.y < h as f64) {
                return false;
            }
            let j = p.y as usize * w + p.x as usize;
            s.label[j] == id && s.density[j] >= KEEP_SHARE * comp.peak
        });
        let (x, y) = match kept {
            Some(pi) => {
                used[pi] = true;
                (previous[pi].x, previous[pi].y)
            }
            None => refine(&s.density, &s.label, id, comp.peak_cell, w, h),
        };
        out.push(Anchor {
            level,
            category: c as u32,
            x,
            y,
            count: comp.count,
            cells: comp.cells,
            previous: kept,
        });
    }
    covered
}

/// The density-weighted centre of the peak cell's 3x3 neighbourhood within its component, so
/// the anchor moves smoothly between cells instead of snapping to cell centres.
fn refine(density: &[f32], label: &[u32], id: u32, peak: usize, w: usize, h: usize) -> (f64, f64) {
    let (col, row) = ((peak % w) as isize, (peak / w) as isize);
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for dr in -1..=1isize {
        for dc in -1..=1isize {
            let (cc, rr) = (col + dc, row + dr);
            if cc < 0 || rr < 0 || cc >= w as isize || rr >= h as isize {
                continue;
            }
            let j = rr as usize * w + cc as usize;
            if label[j] != id {
                continue;
            }
            let d = density[j] as f64;
            sx += d * (cc as f64 + 0.5);
            sy += d * (rr as f64 + 0.5);
            sw += d;
        }
    }
    if sw > 0.0 {
        (sx / sw, sy / sw)
    } else {
        (col as f64 + 0.5, row as f64 + 0.5)
    }
}

/// One box blur of radius `r` along rows, then along columns, with the window clipped at the
/// edges (normalised by the cells it covers).
fn blur(data: &mut [f32], tmp: &mut [f32], w: usize, h: usize, r: usize) {
    if r == 0 {
        return;
    }
    for row in 0..h {
        let line = &data[row * w..(row + 1) * w];
        let out = &mut tmp[row * w..(row + 1) * w];
        box_line(line, out, w, r);
    }
    for col in 0..w {
        box_column(tmp, data, col, w, h, r);
    }
}

fn box_line(src: &[f32], dst: &mut [f32], n: usize, r: usize) {
    let mut sum = 0.0f64;
    let mut lo = 0usize;
    let mut hi = 0usize;
    for (i, d) in dst.iter_mut().enumerate().take(n) {
        let want_hi = (i + r + 1).min(n);
        while hi < want_hi {
            sum += src[hi] as f64;
            hi += 1;
        }
        let want_lo = i.saturating_sub(r);
        while lo < want_lo {
            sum -= src[lo] as f64;
            lo += 1;
        }
        *d = (sum / (hi - lo) as f64) as f32;
    }
}

fn box_column(src: &[f32], dst: &mut [f32], col: usize, w: usize, h: usize, r: usize) {
    let mut sum = 0.0f64;
    let mut lo = 0usize;
    let mut hi = 0usize;
    for i in 0..h {
        let want_hi = (i + r + 1).min(h);
        while hi < want_hi {
            sum += src[hi * w + col] as f64;
            hi += 1;
        }
        let want_lo = i.saturating_sub(r);
        while lo < want_lo {
            sum -= src[lo * w + col] as f64;
            lo += 1;
        }
        dst[i * w + col] = (sum / (hi - lo) as f64) as f32;
    }
}

/// A label to place, in screen pixels with `y` growing downwards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelBox {
    /// The anchor.
    pub x: f64,
    pub y: f64,
    /// The text's box.
    pub width: f64,
    pub height: f64,
    /// The offset this label had in the previous frame, tried first.
    pub previous_offset: Option<u8>,
}

/// Tuning of [`place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceOptions {
    /// The view, `0..width` by `0..height`.
    pub width: f64,
    pub height: f64,
    /// Space kept between boxes. An offset box sits next to where the centred box would be,
    /// this far from it.
    pub gap: f64,
    /// Most labels placed.
    pub max_labels: usize,
    /// Try the eight offsets around the anchor when the centred box does not fit.
    pub offsets: bool,
}

impl Default for PlaceOptions {
    fn default() -> Self {
        Self {
            width: 0.0,
            height: 0.0,
            gap: 3.0,
            max_labels: 200,
            offsets: true,
        }
    }
}

/// A placed label: `index` into the boxes, the `offset` it took (0 centred on the anchor, 1 to
/// 8 above, below, right, left, above right, above left, below right, below left) and the
/// centre of its box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub index: usize,
    pub offset: u8,
    pub x: f64,
    pub y: f64,
}

/// Number of offsets [`place`] tries, the centred one included.
pub const OFFSETS: u8 = 9;

const DIRECTIONS: [(f64, f64); OFFSETS as usize] = [
    (0.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (-1.0, 0.0),
    (1.0, -1.0),
    (-1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
];

/// Greedy placement of `boxes`, which are in priority order. Each box tries its previous
/// offset, then the centred position, then (with [`PlaceOptions::offsets`]) the eight offsets;
/// a position is taken when the box lies inside the view, keeps `gap` from every box placed
/// before it, and (when offset) covers no anchor of a placed label. Boxes with a non-finite
/// anchor or size are skipped.
pub fn place(boxes: &[LabelBox], options: &PlaceOptions) -> Vec<Placed> {
    let mut placed: Vec<(Placed, [f64; 4])> = Vec::new();
    let tries = if options.offsets { OFFSETS } else { 1 };
    let g = options.gap.max(0.0);
    for (index, b) in boxes.iter().enumerate() {
        if placed.len() >= options.max_labels {
            break;
        }
        if ![b.x, b.y, b.width, b.height].iter().all(|v| v.is_finite())
            || b.width < 0.0
            || b.height < 0.0
        {
            continue;
        }
        let order = b
            .previous_offset
            .filter(|&o| o < tries)
            .into_iter()
            .chain((0..tries).filter(|&o| Some(o) != b.previous_offset));
        for offset in order {
            let (dx, dy) = DIRECTIONS[offset as usize];
            let cx = b.x + dx * (b.width + g);
            let cy = b.y + dy * (b.height + g);
            let rect = [
                cx - b.width / 2.0,
                cy - b.height / 2.0,
                cx + b.width / 2.0,
                cy + b.height / 2.0,
            ];
            if rect[0] < 0.0 || rect[1] < 0.0 || rect[2] > options.width || rect[3] > options.height
            {
                continue;
            }
            let clash = placed.iter().any(|(p, r)| {
                let apart = rect[2] + g <= r[0]
                    || r[2] + g <= rect[0]
                    || rect[3] + g <= r[1]
                    || r[3] + g <= rect[1];
                let anchor = &boxes[p.index];
                let covers = offset != 0
                    && anchor.x >= rect[0]
                    && anchor.x <= rect[2]
                    && anchor.y >= rect[1]
                    && anchor.y <= rect[3];
                !apart || covers
            });
            if !clash {
                placed.push((
                    Placed {
                        index,
                        offset,
                        x: cx,
                        y: cy,
                    },
                    rect,
                ));
                break;
            }
        }
    }
    placed.into_iter().map(|(p, _)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w x h x ncat` grid from per-category point lists `(col, row, count)`.
    fn grid(w: usize, h: usize, ncat: usize, cells: &[(usize, usize, usize, u32)]) -> Vec<u32> {
        let mut g = vec![0u32; w * h * ncat];
        for &(c, col, row, n) in cells {
            g[(row * w + col) * ncat + c] += n;
        }
        g
    }

    fn blob(c: usize, cx: usize, cy: usize, r: usize, n: u32) -> Vec<(usize, usize, usize, u32)> {
        let mut out = Vec::new();
        for row in cy - r..=cy + r {
            for col in cx - r..=cx + r {
                out.push((c, col, row, n));
            }
        }
        out
    }

    #[test]
    fn two_islands_of_one_category_get_two_labels() {
        let (w, h) = (40, 30);
        let mut cells = blob(0, 8, 8, 2, 10);
        cells.extend(blob(0, 30, 20, 2, 6));
        let g = grid(w, h, 1, &cells);
        let a = anchors(
            CategoryCounts::new(&g, w, h, 1).unwrap(),
            &LabelOptions::default(),
            &[],
        )
        .unwrap();
        assert_eq!(a.len(), 2, "{a:?}");
        assert!(a[0].count > a[1].count);
        assert!(
            (a[0].x - 8.5).abs() < 0.5 && (a[0].y - 8.5).abs() < 0.5,
            "{a:?}"
        );
        assert!(
            (a[1].x - 30.5).abs() < 0.5 && (a[1].y - 20.5).abs() < 0.5,
            "{a:?}"
        );
    }

    #[test]
    fn small_fragments_get_no_label() {
        let (w, h) = (40, 30);
        let mut cells = blob(0, 10, 10, 3, 20);
        cells.push((0, 35, 25, 3));
        let g = grid(w, h, 1, &cells);
        let a = anchors(
            CategoryCounts::new(&g, w, h, 1).unwrap(),
            &LabelOptions::default(),
            &[],
        )
        .unwrap();
        assert_eq!(a.len(), 1);
    }

    #[test]
    fn curved_cluster_is_labelled_on_its_density_not_its_mean() {
        // A half ring around (30, 10): its mean lies near the empty centre.
        let (w, h) = (60, 40);
        let mut cells = Vec::new();
        let (mut mx, mut my, mut n) = (0.0, 0.0, 0.0);
        for step in 0..=60 {
            let t = std::f64::consts::PI * step as f64 / 60.0;
            let col = (30.0 + 20.0 * t.cos()).round() as usize;
            let row = (10.0 + 20.0 * t.sin()).round() as usize;
            // Denser towards one end, so the peak is well defined.
            let count = 5 + step as u32 / 4;
            cells.push((0, col, row, count));
            mx += (col as f64 + 0.5) * count as f64;
            my += (row as f64 + 0.5) * count as f64;
            n += count as f64;
        }
        let g = grid(w, h, 1, &cells);
        let a = anchors(
            CategoryCounts::new(&g, w, h, 1).unwrap(),
            &LabelOptions::default(),
            &[],
        )
        .unwrap();
        assert_eq!(a.len(), 1, "{a:?}");
        let (mx, my) = (mx / n, my / n);
        // The mean is far from the ring, the anchor within a cell of it.
        let ring = |x: f64, y: f64| (((x - 30.5).powi(2) + (y - 10.5).powi(2)).sqrt() - 20.0).abs();
        assert!(ring(mx, my) > 5.0, "mean ({mx}, {my})");
        assert!(ring(a[0].x, a[0].y) < 1.5, "{a:?}");
    }

    #[test]
    fn categories_are_labelled_separately_and_ranked_by_count() {
        let (w, h) = (40, 30);
        let mut cells = blob(0, 10, 10, 2, 3);
        cells.extend(blob(1, 28, 18, 3, 9));
        cells.extend(blob(2, 10, 22, 1, 2));
        let g = grid(w, h, 3, &cells);
        let a = anchors(
            CategoryCounts::new(&g, w, h, 3).unwrap(),
            &LabelOptions::default(),
            &[],
        )
        .unwrap();
        let cats: Vec<u32> = a.iter().map(|a| a.category).collect();
        assert_eq!(cats, [1, 0, 2]);
    }

    #[test]
    fn a_category_sprinkled_through_another_cluster_is_not_labelled_there() {
        let (w, h) = (40, 30);
        let mut cells = blob(0, 15, 15, 6, 20);
        // Category 1: one row in every other cell of category 0's cluster, plus its own blob.
        for row in (9..=21).step_by(2) {
            for col in (9..=21).step_by(2) {
                cells.push((1, col, row, 1));
            }
        }
        cells.extend(blob(1, 33, 6, 2, 1));
        let g = grid(w, h, 2, &cells);
        let counts = CategoryCounts::new(&g, w, h, 2).unwrap();
        let opts = LabelOptions {
            min_share: 0.0,
            ..Default::default()
        };
        let a = anchors(counts, &opts, &[]).unwrap();
        let ones: Vec<_> = a.iter().filter(|a| a.category == 1).collect();
        assert_eq!(ones.len(), 1, "{a:?}");
        assert!((ones[0].x - 33.5).abs() < 1.0);
        let any = LabelOptions {
            min_purity: 0.0,
            ..opts
        };
        assert_eq!(
            anchors(counts, &any, &[])
                .unwrap()
                .iter()
                .filter(|a| a.category == 1)
                .count(),
            2
        );
    }

    #[test]
    fn previous_anchors_are_kept_while_they_stay_on_the_density() {
        let (w, h) = (40, 30);
        let g = grid(w, h, 1, &blob(0, 15, 15, 4, 10));
        let counts = CategoryCounts::new(&g, w, h, 1).unwrap();
        let opts = LabelOptions::default();
        let a = anchors(counts, &opts, &[]).unwrap();
        // A previous anchor a cell and a half off the peak, still inside the cluster.
        let prev = [PreviousAnchor {
            level: 0,
            category: 0,
            x: a[0].x + 1.5,
            y: a[0].y - 1.0,
        }];
        let b = anchors(counts, &opts, &prev).unwrap();
        assert_eq!(b[0].previous, Some(0));
        assert_eq!((b[0].x, b[0].y), (prev[0].x, prev[0].y));
        // Off the cluster, or of another category: the peak again.
        for p in [
            PreviousAnchor {
                x: 35.0,
                y: 2.0,
                ..prev[0]
            },
            PreviousAnchor {
                category: 1,
                ..prev[0]
            },
            PreviousAnchor {
                level: 1,
                ..prev[0]
            },
        ] {
            let c = anchors(counts, &opts, &[p]).unwrap();
            assert_eq!(c[0].previous, None);
            assert_eq!((c[0].x, c[0].y), (a[0].x, a[0].y));
        }
    }

    #[test]
    fn a_coarse_group_that_fills_the_view_shows_its_fine_categories() {
        let (w, h) = (40, 30);
        // Coarse 0 is made of fine 0 and 1 (two lobes), coarse 1 is fine 2 and small.
        let mut coarse = blob(0, 12, 15, 8, 4);
        coarse.extend(blob(0, 26, 15, 8, 4));
        coarse.extend(blob(1, 36, 4, 1, 4));
        let mut fine = blob(0, 12, 15, 8, 4);
        fine.extend(blob(1, 26, 15, 8, 4));
        fine.extend(blob(2, 36, 4, 1, 4));
        let (gc, gf) = (grid(w, h, 2, &coarse), grid(w, h, 3, &fine));
        let (c, f) = (
            CategoryCounts::new(&gc, w, h, 2).unwrap(),
            CategoryCounts::new(&gf, w, h, 3).unwrap(),
        );
        let parents = [0, 0, 1];
        let opts = LabelOptions::default();
        let a = hierarchical_anchors(c, f, &parents, &opts, &[]).unwrap();
        let mut got: Vec<(u8, u32)> = a.iter().map(|a| (a.level, a.category)).collect();
        got.sort();
        assert_eq!(got, [(0, 1), (1, 0), (1, 1)]);
        // With a higher coverage the coarse group stays.
        let opts = LabelOptions {
            fine_coverage: 0.9,
            ..opts
        };
        let a = hierarchical_anchors(c, f, &parents, &opts, &[]).unwrap();
        let mut got: Vec<(u8, u32)> = a.iter().map(|a| (a.level, a.category)).collect();
        got.sort();
        assert_eq!(got, [(0, 0), (0, 1)]);
    }

    #[test]
    fn parents_are_the_dominant_coarse_code() {
        let coarse = [0, 0, 1, 1, 1, 2, -1, 0];
        let fine = [0, 0, 1, 1, 0, 3, 2, 9];
        assert_eq!(parents(&coarse, &fine, 3, 4).unwrap(), [0, 1, -1, 2]);
        assert!(parents(&coarse, &fine[..3], 3, 4).is_err());
        assert!(parents(&coarse, &fine, usize::MAX, 2).is_err());
        assert!(parents(&coarse, &fine, 1 << 13, 1 << 13).is_err());
    }

    #[test]
    fn bad_inputs_are_errors() {
        assert!(CategoryCounts::new(&[0; 5], 2, 2, 1).is_err());
        let g = [0u32; 4];
        let c = CategoryCounts::new(&g, 2, 2, 1).unwrap();
        let bad = LabelOptions {
            threshold: 1.5,
            ..Default::default()
        };
        assert!(anchors(c, &bad, &[]).is_err());
        assert!(anchors(c, &LabelOptions::default(), &[])
            .unwrap()
            .is_empty());
        let f = CategoryCounts::new(&g, 4, 1, 1).unwrap();
        assert!(hierarchical_anchors(c, f, &[0], &LabelOptions::default(), &[]).is_err());
    }

    fn overlaps(a: &Placed, b: &Placed, boxes: &[LabelBox]) -> bool {
        let (ba, bb) = (&boxes[a.index], &boxes[b.index]);
        (a.x - b.x).abs() * 2.0 < ba.width + bb.width
            && (a.y - b.y).abs() * 2.0 < ba.height + bb.height
    }

    /// A deterministic xorshift generator for the placement tests.
    fn rng(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn random_boxes(n: usize, seed: u64) -> Vec<LabelBox> {
        let mut s = seed;
        (0..n)
            .map(|_| LabelBox {
                x: rng(&mut s) * 600.0,
                y: rng(&mut s) * 400.0,
                width: 30.0 + rng(&mut s) * 90.0,
                height: 14.0,
                previous_offset: None,
            })
            .collect()
    }

    #[test]
    fn placed_labels_never_overlap_and_stay_in_view() {
        let opts = PlaceOptions {
            width: 600.0,
            height: 400.0,
            ..Default::default()
        };
        for seed in 1..20u64 {
            let boxes = random_boxes(120, seed * 7919);
            let placed = place(&boxes, &opts);
            assert!(!placed.is_empty());
            for (i, a) in placed.iter().enumerate() {
                let b = &boxes[a.index];
                assert!(a.x - b.width / 2.0 >= 0.0 && a.x + b.width / 2.0 <= 600.0);
                assert!(a.y - b.height / 2.0 >= 0.0 && a.y + b.height / 2.0 <= 400.0);
                for c in &placed[i + 1..] {
                    assert!(!overlaps(a, c, &boxes), "{a:?} {c:?}");
                }
            }
            // Earlier boxes win: the first box always fits somewhere in an empty view.
            assert_eq!(placed[0].index, 0);
        }
    }

    #[test]
    fn crowded_labels_move_to_offsets_and_the_rest_is_dropped() {
        // Anchors 4 px apart in a column: only the first fits centred.
        let boxes: Vec<LabelBox> = (0..30)
            .map(|i| LabelBox {
                x: 300.0,
                y: 150.0 + 4.0 * i as f64,
                width: 60.0,
                height: 14.0,
                previous_offset: None,
            })
            .collect();
        let opts = PlaceOptions {
            width: 600.0,
            height: 400.0,
            ..Default::default()
        };
        let placed = place(&boxes, &opts);
        assert_eq!(placed[0].offset, 0);
        assert!(placed.len() > 1 && placed.len() < 30, "{placed:?}");
        assert!(placed[1..].iter().any(|p| p.offset != 0));
        let none = place(
            &boxes,
            &PlaceOptions {
                offsets: false,
                ..opts
            },
        );
        assert!(none.len() < placed.len() && none.iter().all(|p| p.offset == 0));
        let few = place(
            &boxes,
            &PlaceOptions {
                max_labels: 2,
                ..opts
            },
        );
        assert_eq!(few.len(), 2);
    }

    #[test]
    fn placement_is_stable_under_small_pans() {
        let opts = PlaceOptions {
            width: 600.0,
            height: 400.0,
            ..Default::default()
        };
        let boxes = random_boxes(60, 12345);
        let first = place(&boxes, &opts);
        // Pan by a few pixels, passing the previous offsets back.
        let mut moved = boxes.clone();
        for b in &mut moved {
            b.x += 4.0;
            b.y -= 3.0;
        }
        for p in &first {
            moved[p.index].previous_offset = Some(p.offset);
        }
        let second = place(&moved, &opts);
        let kept = first
            .iter()
            .filter(|p| {
                second
                    .iter()
                    .any(|q| q.index == p.index && q.offset == p.offset)
            })
            .count();
        // Only labels pushed against the view's edge may change.
        assert!(kept + 3 >= first.len(), "{kept} of {} kept", first.len());
    }

    #[test]
    fn anchors_are_stable_under_small_pans() {
        // The same cluster shifted by one cell, with the previous anchor shifted alike.
        let (w, h) = (40, 30);
        let mut cells = blob(0, 15, 15, 4, 10);
        cells.extend(blob(0, 16, 16, 1, 3));
        let g0 = grid(w, h, 1, &cells);
        let a0 = anchors(
            CategoryCounts::new(&g0, w, h, 1).unwrap(),
            &LabelOptions::default(),
            &[],
        )
        .unwrap();
        let shifted: Vec<_> = cells
            .iter()
            .map(|&(c, col, row, n)| (c, col + 1, row, n))
            .collect();
        let g1 = grid(w, h, 1, &shifted);
        let prev = [PreviousAnchor {
            level: 0,
            category: 0,
            x: a0[0].x + 1.0,
            y: a0[0].y,
        }];
        let a1 = anchors(
            CategoryCounts::new(&g1, w, h, 1).unwrap(),
            &LabelOptions::default(),
            &prev,
        )
        .unwrap();
        assert_eq!(a1[0].previous, Some(0));
        assert_eq!(a1[0].x, a0[0].x + 1.0);
    }

    #[test]
    fn hierarchical_fine_purity_uses_fine_totals() {
        let (w, h) = (40, 30);
        let mut coarse = vec![0u32; w * h];
        let mut fine = vec![0u32; w * h];
        for row in 5..22 {
            for col in 5..22 {
                coarse[row * w + col] = 10;
                fine[row * w + col] = 1;
            }
        }
        let cc = CategoryCounts::new(&coarse, w, h, 1).unwrap();
        let cf = CategoryCounts::new(&fine, w, h, 1).unwrap();
        let out = hierarchical_anchors(cc, cf, &[0], &LabelOptions::default(), &[]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].level, 1);
        assert_eq!(out[0].category, 0);
        assert_eq!(out[0].count, 17 * 17);
    }

    #[test]
    fn struct_literal_category_counts_is_validated() {
        let short = [0u32; 3];
        let bad = CategoryCounts {
            counts: &short,
            width: 2,
            height: 2,
            ncat: 1,
        };
        assert!(matches!(
            anchors(bad, &LabelOptions::default(), &[]),
            Err(Error::LengthMismatch {
                name: "counts",
                len: 3,
                expected: 4
            })
        ));
        let ok_buf = [0u32; 4];
        let ok = CategoryCounts::new(&ok_buf, 2, 2, 1).unwrap();
        assert!(hierarchical_anchors(bad, ok, &[0], &LabelOptions::default(), &[]).is_err());
        assert!(hierarchical_anchors(ok, bad, &[0], &LabelOptions::default(), &[]).is_err());
    }
}
