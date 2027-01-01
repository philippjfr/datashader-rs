//! Tracks: paths built from points that share a track id, such as ship (AIS) or vehicle
//! positions.
//!
//! [`Tracks::build`] groups rows by id, orders each group by time and breaks it into parts
//! where consecutive points are further apart than a time gap or a distance, so a ship that
//! goes dark is not joined across the map. The result is an index of `u32` positions over the
//! borrowed columns, never a copy of them: when the rows are already grouped by id and ordered
//! by time (the usual layout of a Parquet file of tracks) it holds only the offsets of tracks
//! and parts. Otherwise it holds one `u32` per row, the rows in track order.
//!
//! [`Tracks::lines`] is a [`Glyph`] over those parts for [`glyph::aggregate`](crate::glyph::aggregate)
//! and [`glyph::count_cat`](crate::glyph::count_cat): segment `a -> b` takes the value and
//! category of row `a`, as for [`Lines::columns`](crate::line::Lines::columns), so a track
//! aggregates as datashader's `Canvas.line` over the ordered points with a NaN row at every
//! break. [`count_tracks`] counts the tracks crossing each pixel instead of the segments.
//!
//! Selections are whole tracks: [`Tracks::select`] returns every track with a segment that
//! intersects a region, [`Tracks::expand`] every track with a selected row, both as a
//! [`Selection`] over track indices, which [`Tracks::rows`] turns into the usual selection
//! over rows and [`TrackLines::only`] uses to draw only those tracks.

use std::ops::Range;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::glyph::Glyph;
use crate::index::{Circle, Polygon, Rect};
use crate::line::{finite, path, Point};
use crate::projection::HALF_WORLD;
use crate::selection::{Selection, MAX_LEN};
use crate::{check_len, Canvas, Error, Float, Grid, Options, Output};

/// The track id of every row.
#[derive(Clone, Copy, Debug)]
pub enum TrackIds<'a> {
    /// Integer ids, such as a ship's MMSI.
    I64(&'a [i64]),
    /// Integer ids.
    I32(&'a [i32]),
    /// Category codes (pandas or Arrow dictionary codes). A negative code is a missing id,
    /// and its row belongs to no track.
    Codes(&'a [i32]),
}

impl TrackIds<'_> {
    fn len(&self) -> usize {
        match self {
            Self::I64(v) => v.len(),
            Self::I32(v) | Self::Codes(v) => v.len(),
        }
    }

    #[inline]
    fn at(&self, i: usize) -> Option<i64> {
        match self {
            Self::I64(v) => Some(v[i]),
            Self::I32(v) => Some(v[i] as i64),
            Self::Codes(v) => (v[i] >= 0).then_some(v[i] as i64),
        }
    }
}

/// The time of every row, in any unit: epoch nanoseconds or milliseconds as `i64`, seconds
/// as `f64`. `max_gap` is in the same unit.
#[derive(Clone, Copy, Debug)]
pub enum TrackTimes<'a> {
    I64(&'a [i64]),
    F64(&'a [f64]),
}

impl TrackTimes<'_> {
    fn len(&self) -> usize {
        match self {
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Whether row `a` comes no later than row `b`. False for NaN, which makes a track with
    /// a NaN time get sorted, NaN last.
    #[inline]
    fn ordered(&self, a: usize, b: usize) -> bool {
        match self {
            Self::I64(v) => v[a] <= v[b],
            Self::F64(v) => v[a] <= v[b],
        }
    }

    #[inline]
    fn cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        match self {
            Self::I64(v) => v[a].cmp(&v[b]),
            Self::F64(v) => v[a].total_cmp(&v[b]),
        }
    }

    /// `t[b] - t[a]`, computed in the column's type so that epoch nanoseconds keep their
    /// precision; NaN if either time is NaN.
    #[inline]
    fn gap(&self, a: usize, b: usize) -> f64 {
        match self {
            Self::I64(v) => v[b].saturating_sub(v[a]) as f64,
            Self::F64(v) => v[b] - v[a],
        }
    }
}

/// How [`Tracks::build`] breaks tracks into parts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackOptions {
    /// Break between consecutive points more than this far apart in time (in the unit of the
    /// time column). Ignored without times.
    pub max_gap: Option<f64>,
    /// Break between consecutive points more than this far apart in the coordinates' units:
    /// Web Mercator metres for projected longitudes and latitudes, which overstate distances
    /// on the ground by `1 / cos(latitude)`.
    pub max_jump: Option<f64>,
    /// Build on rayon's global thread pool. Ignored without the `parallel` feature.
    pub parallel: bool,
}

/// An index of tracks over `len` rows of borrowed columns. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct Tracks {
    len: usize,
    /// Rows in track order, or `None` when that is `0..len`.
    order: Option<Vec<u32>>,
    /// Track `t` is positions `tracks[t]..tracks[t + 1]`.
    tracks: Vec<u32>,
    /// Part `p` is positions `parts[p]..parts[p + 1]`.
    parts: Vec<u32>,
    /// Track `t` is parts `track_parts[t]..track_parts[t + 1]`.
    track_parts: Vec<u32>,
    ids: Vec<i64>,
    /// Bounds of each track's finite vertices; inverted (`x0 > x1`) when it has none.
    bounds: Vec<Rect>,
}

const EMPTY: Rect = Rect::new(
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
);

/// Summary of one track for hover and tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackSummary {
    pub id: i64,
    /// Number of rows.
    pub points: usize,
    /// Number of parts after breaking at gaps and jumps.
    pub parts: usize,
    /// The first and last rows in track order (the earliest and latest times when the
    /// track has times), to read the time span from the caller's own column.
    pub first: usize,
    pub last: usize,
    /// Sum of the segment lengths within parts. In coordinate units, or in metres on the
    /// ground for Web Mercator coordinates when asked.
    pub length: f64,
}

/// Maximal runs of rows with the same id: `(id, rows)`, rows with a missing id left out.
fn runs(ids: TrackIds) -> Vec<(i64, Range<u32>)> {
    let mut out: Vec<(i64, Range<u32>)> = Vec::new();
    let mut prev = None;
    for i in 0..ids.len() {
        let id = ids.at(i);
        match (id, out.last_mut()) {
            (Some(id), Some(last)) if prev == Some(Some(id)) => last.1.end = i as u32 + 1,
            (Some(id), _) => out.push((id, i as u32..i as u32 + 1)),
            (None, _) => {}
        }
        prev = Some(id);
    }
    out
}

/// Splits `v` into consecutive mutable pieces at `offsets` (the first offset is 0).
fn pieces<'a>(mut v: &'a mut [u32], offsets: &[u32]) -> Vec<&'a mut [u32]> {
    let mut out = Vec::with_capacity(offsets.len().saturating_sub(1));
    for w in offsets.windows(2) {
        let (head, tail) = v.split_at_mut((w[1] - w[0]) as usize);
        out.push(head);
        v = tail;
    }
    out
}

fn for_each<T: Send>(items: Vec<T>, parallel: bool, f: impl Fn(T) + Sync + Send) {
    #[cfg(feature = "parallel")]
    if parallel {
        items.into_par_iter().for_each(f);
        return;
    }
    let _ = parallel;
    items.into_iter().for_each(f);
}

fn map<R: Send>(n: usize, parallel: bool, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    if parallel {
        return (0..n).into_par_iter().map(f).collect();
    }
    let _ = parallel;
    (0..n).map(f).collect()
}

impl Tracks {
    /// Groups the rows of `x` and `y` by `ids`, orders each track by `times` and breaks it
    /// where `options` say.
    ///
    /// Tracks are numbered in the order their ids first appear. The order within a track is
    /// that of the rows, stably sorted by time when times are given and some track is not
    /// already in order. Checking that costs one pass; a track is sorted only when needed.
    ///
    /// Fails if the columns differ in length, there are more than [`MAX_LEN`] rows, or
    /// `max_gap` or `max_jump` is negative or NaN.
    pub fn build<T: Float>(
        x: &[T],
        y: &[T],
        ids: TrackIds,
        times: Option<TrackTimes>,
        options: &TrackOptions,
    ) -> Result<Self, Error> {
        let len = x.len();
        check_len("y", y.len(), len)?;
        check_len("ids", ids.len(), len)?;
        if let Some(t) = times {
            check_len("times", t.len(), len)?;
        }
        if len as u64 > MAX_LEN as u64 {
            return Err(Error::Invalid("tracks hold at most 2^32 - 1 rows".into()));
        }
        for v in [options.max_gap, options.max_jump].into_iter().flatten() {
            if v.is_nan() || v < 0.0 {
                return Err(Error::Invalid("max_gap and max_jump must be >= 0".into()));
            }
        }
        let parallel = options.parallel;
        let runs = runs(ids);
        let mut sorted: Vec<(i64, u32)> = runs
            .iter()
            .enumerate()
            .map(|(r, (id, _))| (*id, r as u32))
            .collect();
        sorted.sort_unstable();
        let grouped = sorted.windows(2).all(|w| w[0].0 != w[1].0);
        let covered: usize = runs.iter().map(|(_, r)| r.len()).sum();

        let (ids, tracks, mut order) = if grouped {
            let mut tracks = Vec::with_capacity(runs.len() + 1);
            tracks.push(0u32);
            let mut end = 0u32;
            for (_, r) in &runs {
                end += r.len() as u32;
                tracks.push(end);
            }
            let order = (covered != len).then(|| {
                runs.iter()
                    .flat_map(|(_, r)| r.clone())
                    .collect::<Vec<u32>>()
            });
            (runs.iter().map(|(id, _)| *id).collect(), tracks, order)
        } else {
            // Number tracks by first appearance: the smallest run index of each id, which
            // leads its group since `sorted` orders by (id, run).
            let groups: Vec<&[(i64, u32)]> = sorted.chunk_by(|a, b| a.0 == b.0).collect();
            let mut by_first: Vec<u32> = (0..groups.len() as u32).collect();
            by_first.sort_unstable_by_key(|&u| groups[u as usize][0].1);
            let mut rank = vec![0u32; groups.len()];
            for (t, &u) in by_first.iter().enumerate() {
                rank[u as usize] = t as u32;
            }
            let mut track_of_run = vec![0u32; runs.len()];
            for (u, g) in groups.iter().enumerate() {
                for (_, r) in *g {
                    track_of_run[*r as usize] = rank[u];
                }
            }
            let firsts: Vec<i64> = by_first.iter().map(|&u| groups[u as usize][0].0).collect();
            let mut tracks = vec![0u32; firsts.len() + 1];
            for ((_, r), &t) in runs.iter().zip(&track_of_run) {
                tracks[t as usize + 1] += r.len() as u32;
            }
            for t in 0..firsts.len() {
                tracks[t + 1] += tracks[t];
            }
            let mut fill = tracks.clone();
            let mut order = vec![0u32; covered];
            for ((_, r), &t) in runs.iter().zip(&track_of_run) {
                let f = &mut fill[t as usize];
                order[*f as usize..*f as usize + r.len()]
                    .iter_mut()
                    .zip(r.clone())
                    .for_each(|(o, row)| *o = row);
                *f += r.len() as u32;
            }
            (firsts, tracks, Some(order))
        };

        if let Some(times) = times {
            let row = |o: &Option<Vec<u32>>, k: usize| o.as_ref().map_or(k, |o| o[k] as usize);
            let unsorted: Vec<bool> = map(ids_len(&tracks), parallel, |t| {
                let r = tracks[t] as usize..tracks[t + 1] as usize;
                (r.start + 1..r.end).any(|k| !times.ordered(row(&order, k - 1), row(&order, k)))
            });
            if unsorted.iter().any(|&u| u) {
                let order = order.get_or_insert_with(|| (0..len as u32).collect());
                let slices: Vec<&mut [u32]> = pieces(order, &tracks)
                    .into_iter()
                    .zip(&unsorted)
                    .filter_map(|(s, &u)| u.then_some(s))
                    .collect();
                for_each(slices, parallel, |s| {
                    s.sort_by(|&a, &b| times.cmp(a as usize, b as usize))
                });
            }
        }

        let row = |k: usize| order.as_ref().map_or(k, |o| o[k] as usize);
        let at = |k: usize| {
            let r = row(k);
            (x[r].to_f64(), y[r].to_f64())
        };
        let max_gap = options.max_gap.filter(|_| times.is_some());
        let max_jump2 = options.max_jump.map(|d| d * d);
        let per_track: Vec<(Vec<u32>, Rect)> = map(ids_len(&tracks), parallel, |t| {
            let r = tracks[t] as usize..tracks[t + 1] as usize;
            let mut breaks = Vec::new();
            let mut b = EMPTY;
            let mut prev: Option<Point> = None;
            for k in r.clone() {
                let p = at(k);
                if finite(p) {
                    b.x0 = b.x0.min(p.0);
                    b.x1 = b.x1.max(p.0);
                    b.y0 = b.y0.min(p.1);
                    b.y1 = b.y1.max(p.1);
                }
                if k > r.start {
                    let gap = max_gap
                        .is_some_and(|g| times.is_some_and(|tm| tm.gap(row(k - 1), row(k)) > g));
                    let jump = !gap
                        && max_jump2.is_some_and(|d2| {
                            prev.is_some_and(|a| {
                                let (dx, dy) = (p.0 - a.0, p.1 - a.1);
                                dx * dx + dy * dy > d2
                            })
                        });
                    if gap || jump {
                        breaks.push(k as u32);
                    }
                }
                prev = Some(p);
            }
            (breaks, b)
        });
        let mut parts =
            Vec::with_capacity(tracks.len() + per_track.iter().map(|p| p.0.len()).sum::<usize>());
        let mut track_parts = Vec::with_capacity(tracks.len());
        let mut bounds = Vec::with_capacity(per_track.len());
        for (t, (breaks, b)) in per_track.into_iter().enumerate() {
            track_parts.push(parts.len() as u32);
            parts.push(tracks[t]);
            parts.extend(breaks);
            bounds.push(b);
        }
        track_parts.push(parts.len() as u32);
        parts.push(*tracks.last().unwrap());
        if order
            .as_ref()
            .is_some_and(|o| o.len() == len && o.iter().enumerate().all(|(i, &r)| r as usize == i))
        {
            order = None;
        }
        Ok(Self {
            len,
            order,
            tracks,
            parts,
            track_parts,
            ids,
            bounds,
        })
    }

    /// Number of rows the index was built over.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of tracks.
    pub fn count(&self) -> usize {
        self.ids.len()
    }

    /// Number of parts, at least one per track.
    pub fn num_parts(&self) -> usize {
        self.parts.len() - 1
    }

    /// The id of each track, in track order.
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }

    /// The rows in track order, or `None` when that is every row in input order, so the
    /// index borrowed the columns' order as it is.
    pub fn order(&self) -> Option<&[u32]> {
        self.order.as_deref()
    }

    /// Bytes held by the index.
    pub fn memory_bytes(&self) -> usize {
        4 * (self.order.as_ref().map_or(0, Vec::len)
            + self.tracks.len()
            + self.parts.len()
            + self.track_parts.len())
            + 8 * self.ids.len()
            + std::mem::size_of::<Rect>() * self.bounds.len()
    }

    /// The bounds of a track's finite vertices, or `None` when it has none.
    pub fn bounds(&self, track: usize) -> Option<Rect> {
        let b = self.bounds[track];
        (b.x0 <= b.x1).then_some(b)
    }

    #[inline]
    fn row(&self, k: usize) -> usize {
        self.order.as_ref().map_or(k, |o| o[k] as usize)
    }

    /// The rows of track `t`, in track order.
    pub fn rows_of(&self, track: usize) -> impl Iterator<Item = usize> + '_ {
        (self.tracks[track] as usize..self.tracks[track + 1] as usize).map(|k| self.row(k))
    }

    /// The position ranges of the parts of track `t`.
    fn parts_of(&self, track: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        let p = self.track_parts[track] as usize..self.track_parts[track + 1] as usize;
        p.map(|p| self.parts[p] as usize..self.parts[p + 1] as usize)
    }

    fn check<T: Float>(&self, x: &[T], y: &[T]) -> Result<(), Error> {
        check_len("x", x.len(), self.len)?;
        check_len("y", y.len(), self.len)
    }

    /// The tracks as a [`Glyph`] over the columns they were built from.
    pub fn lines<'a, T: Float>(
        &'a self,
        x: &'a [T],
        y: &'a [T],
    ) -> Result<TrackLines<'a, T>, Error> {
        self.check(x, y)?;
        Ok(TrackLines {
            x,
            y,
            tracks: self,
            only: None,
        })
    }

    /// Every row of the selected tracks, as a selection over rows.
    pub fn rows(&self, tracks: &Selection) -> Result<Selection, Error> {
        check_len("tracks", tracks.len(), self.count())?;
        let mut out = Selection::new(self.len);
        for t in tracks.iter().map(|t| t as usize) {
            let r = self.tracks[t] as usize..self.tracks[t + 1] as usize;
            match &self.order {
                None => out.set_range(r, true),
                Some(o) => o[r].iter().for_each(|&row| out.insert(row as usize)),
            }
        }
        Ok(out)
    }

    /// The tracks with at least one selected row: a predicate or a point selection widened
    /// to whole tracks.
    pub fn expand(&self, rows: &Selection) -> Result<Selection, Error> {
        check_len("selection", rows.len(), self.len)?;
        let mut out = Selection::new(self.count());
        for t in 0..self.count() {
            if self.rows_of(t).any(|r| rows.get(r)) {
                out.insert(t);
            }
        }
        Ok(out)
    }

    /// The ids of the selected tracks, in track order.
    pub fn selected_ids(&self, tracks: &Selection) -> Result<Vec<i64>, Error> {
        check_len("tracks", tracks.len(), self.count())?;
        Ok(tracks.iter().map(|t| self.ids[t as usize]).collect())
    }

    /// The tracks whose id is in `ids`; unknown ids are ignored.
    pub fn with_ids(&self, ids: &[i64]) -> Selection {
        let mut wanted = ids.to_vec();
        wanted.sort_unstable();
        let mut out = Selection::new(self.count());
        for (t, id) in self.ids.iter().enumerate() {
            if wanted.binary_search(id).is_ok() {
                out.insert(t);
            }
        }
        out
    }

    /// Calls `f(a, b)` for each segment between consecutive finite vertices of a part of
    /// `track`, and `f(a, a)` for each finite vertex that has no such segment, until `f`
    /// returns true.
    fn any_segment<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        track: usize,
        mut f: impl FnMut(Point, Point) -> bool,
    ) -> bool {
        let at = |k: usize| {
            let r = self.row(k);
            (x[r].to_f64(), y[r].to_f64())
        };
        for part in self.parts_of(track) {
            let mut prev: Option<Point> = None;
            let mut lone: Option<Point> = None;
            for k in part {
                let p = at(k);
                if finite(p) {
                    if let Some(a) = prev {
                        if f(a, p) {
                            return true;
                        }
                        lone = None;
                    } else {
                        lone = Some(p);
                    }
                    prev = Some(p);
                } else {
                    if let Some(l) = lone.take() {
                        if f(l, l) {
                            return true;
                        }
                    }
                    prev = None;
                }
            }
            if let Some(l) = lone {
                if f(l, l) {
                    return true;
                }
            }
        }
        false
    }

    /// The tracks with a segment that intersects `region`, boundary included, as a selection
    /// over tracks. A finite vertex with no finite neighbour in its part counts as a segment
    /// of length zero. Segments never join the parts of a track.
    pub fn select<T: Float, R: SegmentRegion + ?Sized>(
        &self,
        x: &[T],
        y: &[T],
        region: &R,
        parallel: bool,
    ) -> Result<Selection, Error> {
        self.check(x, y)?;
        let rb = region.bounds();
        let hits = map(self.count(), parallel, |t| {
            let Some(b) = self.bounds(t) else {
                return false;
            };
            if rb.is_some_and(|r| r.disjoint(&b)) {
                return false;
            }
            if region.covers(&b) {
                return true;
            }
            self.any_segment(x, y, t, |a, b| region.intersects(a, b))
        });
        let mut out = Selection::new(self.count());
        for (t, hit) in hits.into_iter().enumerate() {
            if hit {
                out.insert(t);
            }
        }
        Ok(out)
    }

    /// The track nearest to `(px, py)` within `max_dist` (in coordinate units) and its
    /// distance, measured to its segments as [`select`](Self::select) sees them. Ties go to
    /// the first track.
    pub fn nearest<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        px: f64,
        py: f64,
        max_dist: f64,
    ) -> Result<Option<(usize, f64)>, Error> {
        self.check(x, y)?;
        let mut best: Option<(usize, f64)> = None;
        let near = Rect::new(px - max_dist, py - max_dist, px + max_dist, py + max_dist);
        let p = (px, py);
        for t in 0..self.count() {
            let Some(b) = self.bounds(t) else { continue };
            if near.disjoint(&b) {
                continue;
            }
            let mut d2 = f64::INFINITY;
            self.any_segment(x, y, t, |a, b| {
                d2 = d2.min(segment_dist2(p, a, b));
                false
            });
            let d = d2.sqrt();
            if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((t, d));
            }
        }
        Ok(best)
    }

    /// Summary of one track. With `ground`, coordinates are Web Mercator metres and the
    /// length is in metres on the ground (each segment scaled by the cosine of the latitude
    /// at its midpoint); otherwise it is in coordinate units.
    pub fn summary<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        track: usize,
        ground: bool,
    ) -> Result<TrackSummary, Error> {
        self.check(x, y)?;
        if track >= self.count() {
            return Err(Error::Invalid("track index out of range".into()));
        }
        Ok(self.summary_unchecked(x, y, track, ground))
    }

    fn summary_unchecked<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        t: usize,
        ground: bool,
    ) -> TrackSummary {
        let mut length = 0.0;
        self.any_segment(x, y, t, |a, b| {
            let d = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            length += if ground {
                d / (0.5 * (a.1 + b.1) * std::f64::consts::PI / HALF_WORLD).cosh()
            } else {
                d
            };
            false
        });
        let r = self.tracks[t] as usize..self.tracks[t + 1] as usize;
        TrackSummary {
            id: self.ids[t],
            points: r.len(),
            parts: (self.track_parts[t + 1] - self.track_parts[t]) as usize,
            first: self.row(r.start),
            last: self.row(r.end - 1),
            length,
        }
    }

    /// [`summary`](Self::summary) of every track.
    pub fn summaries<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        ground: bool,
        parallel: bool,
    ) -> Result<Vec<TrackSummary>, Error> {
        self.check(x, y)?;
        Ok(map(self.count(), parallel, |t| {
            self.summary_unchecked(x, y, t, ground)
        }))
    }
}

fn ids_len(tracks: &[u32]) -> usize {
    tracks.len() - 1
}

/// Tracks drawn as paths; see [`Tracks::lines`]. Rows are the input rows, for values,
/// category codes and row selections, and workers draw whole tracks.
pub struct TrackLines<'a, T> {
    x: &'a [T],
    y: &'a [T],
    tracks: &'a Tracks,
    only: Option<&'a Selection>,
}

impl<'a, T: Float> TrackLines<'a, T> {
    /// Draw only the selected tracks (a selection over tracks, as [`Tracks::select`]
    /// returns), skipping the others without reading their rows: the highlight of a
    /// whole-track selection.
    pub fn only(mut self, tracks: &'a Selection) -> Result<Self, Error> {
        check_len("tracks", tracks.len(), self.tracks.count())?;
        self.only = Some(tracks);
        Ok(self)
    }

    fn draw_track(&self, canvas: &Canvas, t: usize, emit: &mut impl FnMut(usize, usize)) {
        let tracks = self.tracks;
        let (x, y) = (self.x, self.y);
        for part in tracks.parts_of(t) {
            path::<T>(
                canvas,
                part.start..part.end.saturating_sub(1),
                true,
                |k| {
                    let r = tracks.row(k);
                    (x[r].to_f64(), y[r].to_f64())
                },
                |k, c| emit(tracks.row(k), c),
            );
        }
    }
}

impl<T: Float> Glyph for TrackLines<'_, T> {
    fn rows(&self) -> usize {
        self.tracks.len
    }

    fn work(&self) -> usize {
        *self.tracks.tracks.last().unwrap() as usize
    }

    fn units(&self) -> usize {
        self.tracks.count()
    }

    fn draw(&self, canvas: &Canvas, units: Range<usize>, mut emit: impl FnMut(usize, usize)) {
        for t in units {
            if self.only.is_none_or(|s| s.get(t)) {
                self.draw_track(canvas, t, &mut emit);
            }
        }
    }
}

/// Counts the tracks that cross each pixel: a track that visits a pixel several times, in
/// one part or several, counts once, so the density is of ships rather than of segments.
/// `selection` is over rows, as for [`glyph::aggregate`](crate::glyph::aggregate): a track
/// counts where one of its selected segments does.
pub fn count_tracks<T: Float>(
    lines: &TrackLines<T>,
    canvas: &Canvas,
    options: &Options,
    selection: Option<&Selection>,
) -> Result<Grid, Error> {
    if let Some(s) = selection {
        check_len("selection", s.len(), lines.rows())?;
    }
    let cells = canvas.cells();
    let n = lines.units();
    let accumulate = |units: Range<usize>| {
        let mut counts = vec![0u32; cells];
        let mut stamps = vec![u32::MAX; cells];
        for t in units {
            if lines.only.is_some_and(|s| !s.get(t)) {
                continue;
            }
            let stamp = t as u32;
            lines.draw_track(canvas, t, &mut |row, cell| {
                if selection.is_none_or(|s| s.get(row)) && stamps[cell] != stamp {
                    stamps[cell] = stamp;
                    counts[cell] += 1;
                }
            });
        }
        counts
    };
    let grid = |data| Grid {
        data: Output::U32(data),
        height: canvas.height(),
        width: canvas.width(),
    };
    #[cfg(feature = "parallel")]
    if options.parallel {
        let chunks = crate::kernels::grid_count(lines.work(), cells).min(n);
        if chunks > 1 {
            let size = n.div_ceil(chunks);
            let grids: Vec<Vec<u32>> = (0..n)
                .into_par_iter()
                .step_by(size)
                .map(|s| accumulate(s..(s + size).min(n)))
                .collect();
            let mut out = vec![0u32; cells];
            out.par_chunks_mut(1 << 14)
                .enumerate()
                .for_each(|(i, chunk)| {
                    let start = i << 14;
                    for g in &grids {
                        for (o, v) in chunk.iter_mut().zip(&g[start..]) {
                            *o += v;
                        }
                    }
                });
            return Ok(grid(out));
        }
    }
    let _ = options;
    Ok(grid(accumulate(0..n)))
}

/// A region that tests segments, for whole-track selection: [`Rect`], [`Circle`] and
/// [`Polygon`] implement it with the boundary included, as shapely's `intersects`.
pub trait SegmentRegion: Sync {
    /// Bounding box of the region, or `None` if unbounded.
    fn bounds(&self) -> Option<Rect>;
    /// Whether the segment from `a` to `b` (a point when equal) meets the region.
    fn intersects(&self, a: Point, b: Point) -> bool;
    /// Whether every point of `rect` is in the region; may answer false when unsure.
    fn covers(&self, _rect: &Rect) -> bool {
        false
    }
}

impl SegmentRegion for Rect {
    fn bounds(&self) -> Option<Rect> {
        Some(*self)
    }

    fn intersects(&self, a: Point, b: Point) -> bool {
        segment_hits_rect(self, a, b)
    }

    fn covers(&self, rect: &Rect) -> bool {
        self.x0 <= rect.x0 && rect.x1 <= self.x1 && self.y0 <= rect.y0 && rect.y1 <= self.y1
    }
}

impl SegmentRegion for Circle {
    fn bounds(&self) -> Option<Rect> {
        Some(Rect::new(
            self.cx - self.r,
            self.cy - self.r,
            self.cx + self.r,
            self.cy + self.r,
        ))
    }

    fn intersects(&self, a: Point, b: Point) -> bool {
        segment_dist2((self.cx, self.cy), a, b) <= self.r * self.r
    }
}

impl SegmentRegion for Polygon {
    fn bounds(&self) -> Option<Rect> {
        Some(self.bbox())
    }

    fn intersects(&self, a: Point, b: Point) -> bool {
        use crate::index::Region;
        if self.contains(a.0, a.1) || self.contains(b.0, b.1) {
            return true;
        }
        let r = Rect::new(a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1));
        self.edges_near(&r, |e| segments_meet(a, b, (e[0], e[1]), (e[2], e[3])))
    }
}

/// Squared distance from `p` to the segment `a`-`b`.
#[inline]
fn segment_dist2(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    qx * qx + qy * qy
}

/// Liang-Barsky against a closed rectangle.
#[inline]
fn segment_hits_rect(r: &Rect, a: Point, b: Point) -> bool {
    if r.contains(a.0, a.1) || r.contains(b.0, b.1) {
        return true;
    }
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-dx, a.0 - r.x0),
        (dx, r.x1 - a.0),
        (-dy, a.1 - r.y0),
        (dy, r.y1 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            if lo > hi {
                return false;
            }
        }
    }
    true
}

#[inline]
fn orient(a: Point, b: Point, c: Point) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[inline]
fn on_segment(a: Point, b: Point, p: Point) -> bool {
    a.0.min(b.0) <= p.0 && p.0 <= a.0.max(b.0) && a.1.min(b.1) <= p.1 && p.1 <= a.1.max(b.1)
}

/// Whether two closed segments share a point.
#[inline]
fn segments_meet(p1: Point, p2: Point, q1: Point, q2: Point) -> bool {
    let (d1, d2) = (orient(q1, q2, p1), orient(q1, q2, p2));
    let (d3, d4) = (orient(p1, p2, q1), orient(p1, p2, q2));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    (d1 == 0.0 && on_segment(q1, q2, p1))
        || (d2 == 0.0 && on_segment(q1, q2, p2))
        || (d3 == 0.0 && on_segment(p1, p2, q1))
        || (d4 == 0.0 && on_segment(p1, p2, q2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyph;
    use crate::line::Lines;
    use crate::Reduction;

    fn canvas() -> Canvas {
        Canvas::new((0.0, 10.0), (0.0, 10.0), 20, 20).unwrap()
    }

    /// Rows of `tracks` in track order with a NaN row at every break, as the datashader
    /// oracle draws them.
    fn separated(tracks: &Tracks, x: &[f64], y: &[f64], v: &[f64]) -> [Vec<f64>; 3] {
        let (mut xs, mut ys, mut vs) = (vec![], vec![], vec![]);
        for t in 0..tracks.count() {
            for part in tracks.parts_of(t) {
                for k in part {
                    let r = tracks.row(k);
                    xs.push(x[r]);
                    ys.push(y[r]);
                    vs.push(v[r]);
                }
                xs.push(f64::NAN);
                ys.push(f64::NAN);
                vs.push(f64::NAN);
            }
        }
        [xs, ys, vs]
    }

    fn close(a: &Grid, b: &Grid, tol: f64) -> bool {
        match (&a.data, &b.data) {
            (Output::F64(a), Output::F64(b)) => a
                .iter()
                .zip(b)
                .all(|(p, q)| p.to_bits() == q.to_bits() || (p - q).abs() <= tol),
            _ => a == b,
        }
    }

    type Sample = (Vec<f64>, Vec<f64>, Vec<i64>, Vec<i64>, Vec<f64>);

    fn sample() -> Sample {
        let mut rng = crate::test_rng::Xorshift(0x9E37_79B9_7F4A_7C15);
        let n = 600;
        let ids: Vec<i64> = (0..n).map(|_| (rng.next() % 9) as i64 * 11).collect();
        let times: Vec<i64> = (0..n).map(|_| (rng.next() % 1000) as i64).collect();
        let x: Vec<f64> = (0..n).map(|_| rng.uniform() * 12.0 - 1.0).collect();
        let y: Vec<f64> = (0..n).map(|_| rng.uniform() * 12.0 - 1.0).collect();
        let v: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
        (x, y, ids, times, v)
    }

    #[test]
    fn grouped_and_sorted_borrows_the_order() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [0.0; 6];
        let ids = [5i64, 5, 5, 2, 2, 9];
        let t = [1i64, 2, 3, 1, 5, 0];
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::I64(&t)),
            &TrackOptions::default(),
        )
        .unwrap();
        assert!(tr.order().is_none());
        assert_eq!(tr.ids(), [5, 2, 9]);
        assert_eq!(tr.count(), 3);
        assert_eq!(tr.num_parts(), 3);
        assert_eq!(tr.rows_of(1).collect::<Vec<_>>(), [3, 4]);
    }

    #[test]
    fn unsorted_times_and_interleaved_ids() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [0.0; 6];
        let ids = [5i64, 2, 5, 2, 5, 7];
        let t = [3.0, 1.0, 1.0, 0.5, 2.0, 0.0];
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::F64(&t)),
            &TrackOptions::default(),
        )
        .unwrap();
        assert_eq!(tr.ids(), [5, 2, 7]);
        assert_eq!(tr.rows_of(0).collect::<Vec<_>>(), [2, 4, 0]);
        assert_eq!(tr.rows_of(1).collect::<Vec<_>>(), [3, 1]);
        assert_eq!(tr.rows_of(2).collect::<Vec<_>>(), [5]);
    }

    #[test]
    fn missing_codes_and_stable_ties() {
        let x = [0.0; 5];
        let codes = [0, -1, 0, 1, 0];
        let t = [1i64, 0, 1, 0, 0];
        let tr = Tracks::build(
            &x,
            &x,
            TrackIds::Codes(&codes),
            Some(TrackTimes::I64(&t)),
            &TrackOptions::default(),
        )
        .unwrap();
        assert_eq!(tr.ids(), [0, 1]);
        assert_eq!(tr.rows_of(0).collect::<Vec<_>>(), [4, 0, 2]);
        let all = tr.rows(&Selection::full(2)).unwrap();
        assert_eq!(all.to_indices(), [0, 2, 3, 4]);
    }

    #[test]
    fn gaps_and_jumps_break_parts() {
        let x = [0.0, 1.0, 2.0, 9.0, 10.0, 11.0];
        let y = [0.0; 6];
        let ids = [1i64; 6];
        let t = [0.0, 1.0, 2.0, 3.0, 30.0, 31.0];
        let opts = TrackOptions {
            max_gap: Some(10.0),
            max_jump: Some(5.0),
            parallel: false,
        };
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::F64(&t)),
            &opts,
        )
        .unwrap();
        assert_eq!(tr.num_parts(), 3);
        assert_eq!(tr.parts_of(0).collect::<Vec<_>>(), [0..3, 3..4, 4..6]);
        let s = tr.summary(&x, &y, 0, false).unwrap();
        assert_eq!(
            (s.points, s.parts, s.first, s.last, s.length),
            (6, 3, 0, 5, 3.0)
        );
    }

    #[test]
    fn rejects_bad_options() {
        let x = [0.0];
        let opts = TrackOptions {
            max_gap: Some(-1.0),
            ..Default::default()
        };
        assert!(Tracks::build(&x, &x, TrackIds::I64(&[0]), None, &opts).is_err());
    }

    #[test]
    fn aggregate_matches_lines_with_nan_separators() {
        let (x, y, ids, times, v) = sample();
        for parallel in [false, true] {
            let opts = TrackOptions {
                max_gap: Some(150.0),
                max_jump: Some(6.0),
                parallel,
            };
            let tr = Tracks::build(
                &x,
                &y,
                TrackIds::I64(&ids),
                Some(TrackTimes::I64(&times)),
                &opts,
            )
            .unwrap();
            assert!(tr.num_parts() > tr.count());
            let [xs, ys, vs] = separated(&tr, &x, &y, &v);
            let oracle = Lines::columns(&xs, &ys, xs.len()).unwrap();
            let lines = tr.lines(&x, &y).unwrap();
            let o = Options {
                parallel,
                ..Options::serial()
            };
            for red in [Reduction::Count, Reduction::Sum, Reduction::Max] {
                let a = glyph::aggregate(&lines, red, Some(&v), &canvas(), &o, None).unwrap();
                let b = glyph::aggregate(&oracle, red, Some(&vs), &canvas(), &o, None).unwrap();
                let tol = if parallel && red == Reduction::Sum {
                    1e-9
                } else {
                    0.0
                };
                assert!(close(&a, &b, tol), "{red:?} {parallel}");
            }
            let codes: Vec<i32> = (0..x.len() as i32).map(|i| i % 3).collect();
            let codes_sep: Vec<i32> = {
                let [_, _, idx] = separated(
                    &tr,
                    &x,
                    &y,
                    &(0..x.len()).map(|i| i as f64).collect::<Vec<_>>(),
                );
                idx.iter()
                    .map(|&i| if i.is_nan() { -1 } else { codes[i as usize] })
                    .collect()
            };
            let a = glyph::count_cat(&lines, &codes, 3, &canvas(), &o, None).unwrap();
            let b = glyph::count_cat(&oracle, &codes_sep, 3, &canvas(), &o, None).unwrap();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn count_tracks_counts_each_track_once() {
        let (x, y, ids, times, _) = sample();
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::I64(&times)),
            &TrackOptions::default(),
        )
        .unwrap();
        let lines = tr.lines(&x, &y).unwrap();
        let serial = count_tracks(&lines, &canvas(), &Options::serial(), None).unwrap();
        let parallel = count_tracks(&lines, &canvas(), &Options::parallel(), None).unwrap();
        assert_eq!(serial, parallel);
        let Output::U32(counts) = &serial.data else {
            panic!()
        };
        // The oracle: per track, the set of pixels its count aggregate touches.
        let mut expected = vec![0u32; 400];
        for t in 0..tr.count() {
            let one = Selection::from_indices(tr.count(), &[t as u32]).unwrap();
            let g = glyph::aggregate(
                &tr.lines(&x, &y).unwrap().only(&one).unwrap(),
                Reduction::Count,
                None::<&[f64]>,
                &canvas(),
                &Options::serial(),
                None,
            )
            .unwrap();
            let Output::U32(g) = g.data else { panic!() };
            for (e, c) in expected.iter_mut().zip(&g) {
                *e += (*c > 0) as u32;
            }
        }
        assert_eq!(counts, &expected);
        assert!(counts.iter().max().unwrap() <= &(tr.count() as u32));
    }

    fn brute<R: SegmentRegion>(tr: &Tracks, x: &[f64], y: &[f64], region: &R) -> Vec<u32> {
        (0..tr.count() as u32)
            .filter(|&t| tr.any_segment(x, y, t as usize, |a, b| region.intersects(a, b)))
            .collect()
    }

    #[test]
    fn select_whole_tracks() {
        let (x, y, ids, times, _) = sample();
        let opts = TrackOptions {
            max_gap: Some(100.0),
            ..Default::default()
        };
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::I64(&times)),
            &opts,
        )
        .unwrap();
        let rect = Rect::new(2.0, 2.0, 2.5, 2.3);
        let s = tr.select(&x, &y, &rect, false).unwrap();
        assert_eq!(s.to_indices(), brute(&tr, &x, &y, &rect));
        assert_eq!(s, tr.select(&x, &y, &rect, true).unwrap());
        let rows = tr.rows(&s).unwrap();
        for t in 0..tr.count() {
            assert!(tr.rows_of(t).all(|r| rows.get(r) == s.get(t)));
        }
        let circle = Circle::new(5.0, 5.0, 0.2).unwrap();
        assert_eq!(
            tr.select(&x, &y, &circle, false).unwrap().to_indices(),
            brute(&tr, &x, &y, &circle)
        );
        let poly = Polygon::from_rings([[[3.0, 3.0], [4.0, 3.2], [3.5, 4.0]]]).unwrap();
        assert_eq!(
            tr.select(&x, &y, &poly, false).unwrap().to_indices(),
            brute(&tr, &x, &y, &poly)
        );
        assert_eq!(tr.expand(&rows).unwrap(), s);
    }

    #[test]
    fn segment_not_vertex_selects() {
        // Both vertices outside the box, the segment through it.
        let x = [0.0, 10.0, 0.0, 10.0];
        let y = [0.0, 10.0, 10.0, 10.0];
        let ids = [1i64, 1, 2, 2];
        let tr =
            Tracks::build(&x, &y, TrackIds::I64(&ids), None, &TrackOptions::default()).unwrap();
        let rect = Rect::new(4.0, 4.0, 6.0, 6.0);
        let s = tr.select(&x, &y, &rect, false).unwrap();
        assert_eq!(tr.selected_ids(&s).unwrap(), [1]);
        let poly = Polygon::from_rings([[[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]]]).unwrap();
        assert_eq!(tr.select(&x, &y, &poly, false).unwrap(), s);
        let c = Circle::new(5.0, 5.0, 0.1).unwrap();
        assert_eq!(tr.select(&x, &y, &c, false).unwrap(), s);
        assert_eq!(tr.nearest(&x, &y, 5.0, 9.0, 2.0).unwrap(), Some((1, 1.0)));
        assert_eq!(tr.with_ids(&[2, 99]).to_indices(), [1]);
    }

    #[test]
    fn segments_across_a_gap_do_not_select() {
        let x = [0.0, 1.0, 9.0, 10.0];
        let y = [5.0; 4];
        let ids = [1i64; 4];
        let t = [0.0, 1.0, 100.0, 101.0];
        let opts = TrackOptions {
            max_gap: Some(10.0),
            ..Default::default()
        };
        let tr = Tracks::build(
            &x,
            &y,
            TrackIds::I64(&ids),
            Some(TrackTimes::F64(&t)),
            &opts,
        )
        .unwrap();
        let rect = Rect::new(4.0, 4.0, 6.0, 6.0);
        assert!(tr.select(&x, &y, &rect, false).unwrap().none());
        let joined =
            Tracks::build(&x, &y, TrackIds::I64(&ids), None, &TrackOptions::default()).unwrap();
        assert!(joined.select(&x, &y, &rect, false).unwrap().all());
    }
}
