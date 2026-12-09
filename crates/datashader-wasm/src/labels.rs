//! Cluster labels: anchors from per-category count grids and greedy placement of label boxes,
//! from [`datashader_core::cluster_labels`]. Inputs and results are flat typed arrays with a
//! fixed stride, so a frame's labels cross the boundary in one copy each way.

use datashader_core::cluster_labels::{
    self as core, CategoryCounts, LabelBox, LabelOptions, PlaceOptions, PreviousAnchor,
};
use js_sys::{Float64Array, Int32Array};
use wasm_bindgen::prelude::*;

use crate::{core_err, js_err, to_usize};

/// Values per anchor returned by [`label_anchors`]: level, category, x, y, count, cells and
/// the index of the previous anchor it kept (-1 for none).
pub const ANCHOR_STRIDE: usize = 7;
/// Values per previous anchor passed to [`label_anchors`]: level, category, x, y.
pub const PREVIOUS_STRIDE: usize = 4;
/// Values per box passed to [`place_labels`]: anchor x, y, width, height and the previous
/// offset (-1 for none).
pub const BOX_STRIDE: usize = 5;
/// Values per placed label returned by [`place_labels`]: box index, offset, centre x, y.
pub const PLACED_STRIDE: usize = 4;

/// Anchors for the labels of a `count_cat` grid (`height * width * ncat` counts, the layout
/// of `Points.aggregate('count_cat', ...)`), in grid coordinates with row 0 at the bottom,
/// most rows first. With `fine` (a second grid of the same size with `fineNcat` categories)
/// and `parents` (the coarse category of each fine one, see `labelParents`), a coarse group
/// covering at least `fineCoverage` of the grid is replaced by its fine categories.
/// `previous` holds the last frame's anchors in this grid's coordinates, `PREVIOUS_STRIDE`
/// values each; the result has `ANCHOR_STRIDE` values per anchor.
#[wasm_bindgen(js_name = labelAnchors)]
#[allow(clippy::too_many_arguments)]
pub fn label_anchors(
    counts: &[u32],
    width: f64,
    height: f64,
    ncat: f64,
    fine: Option<Vec<u32>>,
    #[wasm_bindgen(js_name = fineNcat)] fine_ncat: Option<f64>,
    parents: Option<Vec<i32>>,
    smooth: f64,
    threshold: f64,
    #[wasm_bindgen(js_name = minShare)] min_share: f64,
    #[wasm_bindgen(js_name = minCount)] min_count: f64,
    #[wasm_bindgen(js_name = minPurity)] min_purity: f64,
    #[wasm_bindgen(js_name = fineCoverage)] fine_coverage: f64,
    previous: &[f64],
) -> Result<Float64Array, JsError> {
    let (w, h, k) = (
        to_usize("width", width)?,
        to_usize("height", height)?,
        to_usize("ncat", ncat)?,
    );
    let err = |e| js_err(core_err(e));
    let grid = CategoryCounts::new(counts, w, h, k).map_err(err)?;
    let options = LabelOptions {
        smooth: to_usize("smooth", smooth)?,
        threshold,
        min_share,
        min_count: to_usize("minCount", min_count)? as u64,
        min_purity,
        fine_coverage,
    };
    if !previous.len().is_multiple_of(PREVIOUS_STRIDE) {
        return Err(js_err(format!(
            "previous holds {PREVIOUS_STRIDE} values per anchor"
        )));
    }
    let prev: Vec<PreviousAnchor> = previous
        .chunks_exact(PREVIOUS_STRIDE)
        .map(|p| PreviousAnchor {
            level: p[0] as u8,
            category: p[1] as u32,
            x: p[2],
            y: p[3],
        })
        .collect();
    let anchors = match (fine, parents) {
        (Some(fine), Some(parents)) => {
            let nf = to_usize("fineNcat", fine_ncat.unwrap_or(parents.len() as f64))?;
            let fine = CategoryCounts::new(&fine, w, h, nf).map_err(err)?;
            core::hierarchical_anchors(grid, fine, &parents, &options, &prev).map_err(err)?
        }
        (None, None) => core::anchors(grid, &options, &prev).map_err(err)?,
        _ => return Err(js_err("fine and parents go together".into())),
    };
    let mut out = Vec::with_capacity(anchors.len() * ANCHOR_STRIDE);
    for a in anchors {
        out.extend([
            a.level as f64,
            a.category as f64,
            a.x,
            a.y,
            a.count as f64,
            a.cells as f64,
            a.previous.map_or(-1.0, |i| i as f64),
        ]);
    }
    Ok(Float64Array::from(&out[..]))
}

/// The coarse category of each of `nfine` fine categories: the coarse code most of its rows
/// have, -1 for a fine category without rows.
#[wasm_bindgen(js_name = labelParents)]
pub fn label_parents(
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] coarse: &[i32],
    #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] fine: &[i32],
    ncoarse: f64,
    nfine: f64,
) -> Result<Int32Array, JsError> {
    let p = core::parents(
        coarse,
        fine,
        to_usize("ncoarse", ncoarse)?,
        to_usize("nfine", nfine)?,
    )
    .map_err(|e| js_err(core_err(e)))?;
    Ok(Int32Array::from(&p[..]))
}

/// Greedy placement of label boxes (`BOX_STRIDE` values each, in priority order, screen
/// pixels with y down) in a `width` x `height` view.
#[wasm_bindgen(js_name = placeLabels)]
pub fn place_labels(
    boxes: &[f64],
    width: f64,
    height: f64,
    gap: f64,
    #[wasm_bindgen(js_name = maxLabels)] max_labels: f64,
    offsets: bool,
) -> Result<Float64Array, JsError> {
    if !boxes.len().is_multiple_of(BOX_STRIDE) {
        return Err(js_err(format!("boxes hold {BOX_STRIDE} values per label")));
    }
    let boxes: Vec<LabelBox> = boxes
        .chunks_exact(BOX_STRIDE)
        .map(|b| LabelBox {
            x: b[0],
            y: b[1],
            width: b[2],
            height: b[3],
            previous_offset: (b[4] >= 0.0 && b[4] < core::OFFSETS as f64).then_some(b[4] as u8),
        })
        .collect();
    let options = PlaceOptions {
        width,
        height,
        gap,
        max_labels: to_usize("maxLabels", max_labels)?,
        offsets,
    };
    let placed = core::place(&boxes, &options);
    let mut out = Vec::with_capacity(placed.len() * PLACED_STRIDE);
    for p in placed {
        out.extend([p.index as f64, p.offset as f64, p.x, p.y]);
    }
    Ok(Float64Array::from(&out[..]))
}
