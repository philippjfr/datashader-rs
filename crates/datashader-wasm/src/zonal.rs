//! [`Zones`]: polygons that resident [`Points`] aggregate into, one value per polygon. See
//! `datashader_core::zonal`.

use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::zonal::{ZonalPoints, ZonalValues, Zones as CoreZones, DEFAULT_MAX_CELLS};
use datashader_core::{Float, Reduction};
use js_sys::{Array, Float64Array, Int32Array};
use wasm_bindgen::prelude::*;

use crate::selection::Selection;
use crate::{err, js_err, to_usize, Coords, Points};

/// Polygons with holes, or multipolygons, and the raster of their ids that aggregates points
/// into them exactly: a point on an edge belongs to the polygon on its right, or above a
/// horizontal edge, so polygons sharing an edge never both count it. Built once; call `free()`
/// to release the memory.
#[wasm_bindgen]
pub struct Zones {
    zones: CoreZones,
    coordinates: String,
}

fn offsets(name: &str, v: &[i32]) -> Result<(), JsError> {
    if v.is_empty() {
        return Err(js_err(format!("{name} offsets must not be empty")));
    }
    Ok(())
}

#[wasm_bindgen]
impl Zones {
    /// GeoArrow buffers: interleaved `coords` `[x0, y0, x1, y1, ...]`, ring offsets into the
    /// vertices, polygon offsets into the rings and, for multipolygons, zone offsets into the
    /// polygons. `coordinates` says what the vertices are: 'cartesian' (the points' units,
    /// the default), 'lnglat' degrees or 'mercator' metres. The raster holds at most
    /// `maxCells` cells (2^23 by default, 32 MB).
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] coords: &[f64],
        #[wasm_bindgen(js_name = ringOffsets)] ring_offsets: Vec<i32>,
        #[wasm_bindgen(js_name = polygonOffsets)] polygon_offsets: Vec<i32>,
        #[wasm_bindgen(js_name = multipolygonOffsets)] multipolygon_offsets: Option<Vec<i32>>,
        #[wasm_bindgen(unchecked_param_type = "'cartesian' | 'lnglat' | 'mercator'")]
        coordinates: Option<String>,
        #[wasm_bindgen(js_name = maxCells)] max_cells: Option<f64>,
    ) -> Result<Zones, JsError> {
        offsets("ring", &ring_offsets)?;
        offsets("polygon", &polygon_offsets)?;
        let coordinates = coordinates.unwrap_or_else(|| "cartesian".into());
        if !matches!(coordinates.as_str(), "cartesian" | "lnglat" | "mercator") {
            return Err(js_err(format!(
                "coordinates must be 'cartesian', 'lnglat' or 'mercator', got {coordinates:?}"
            )));
        }
        let max_cells = match max_cells {
            Some(m) => to_usize("maxCells", m)?,
            None => DEFAULT_MAX_CELLS,
        };
        let zones = CoreZones::with_max_cells(
            Vertices::interleaved(coords).map_err(err)?,
            Offsets::I32(&ring_offsets),
            Offsets::I32(&polygon_offsets),
            multipolygon_offsets.as_deref().map(Offsets::I32),
            max_cells,
        )
        .map_err(err)?;
        Ok(Self { zones, coordinates })
    }

    /// Number of zones.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.zones.len()
    }

    /// What the vertices are: 'cartesian', 'lnglat' or 'mercator'.
    #[wasm_bindgen(getter)]
    pub fn coordinates(&self) -> String {
        self.coordinates.clone()
    }

    /// `[width, height]` of the raster in cells.
    #[wasm_bindgen(getter, js_name = gridShape)]
    pub fn grid_shape(&self) -> Vec<u32> {
        self.zones.grid_shape().iter().map(|&v| v as u32).collect()
    }

    /// `[x0, y0, x1, y1]` of all zones, undefined without a vertex.
    #[wasm_bindgen(getter)]
    pub fn extent(&self) -> Option<Vec<f64>> {
        self.zones.extent().map(|r| vec![r.x0, r.y0, r.x1, r.y1])
    }

    /// Raster cells whose points are tested against zone boundaries.
    #[wasm_bindgen(getter, js_name = mixedCells)]
    pub fn mixed_cells(&self) -> usize {
        self.zones.mixed_cells()
    }

    /// The zones containing one point, given in the zones' coordinates.
    #[wasm_bindgen(js_name = zonesAt)]
    pub fn zones_at(&self, x: f64, y: f64) -> Array {
        self.zones
            .zones_at(x, y)
            .into_iter()
            .map(|z| JsValue::from(z as u32))
            .collect()
    }
}

impl Points {
    fn zonal_points<'a, T: Float>(
        &self,
        zones: &Zones,
        x: &'a [T],
        y: &'a [T],
        selection: Option<&'a Selection>,
    ) -> Result<ZonalPoints<'a, T>, datashader_core::Error> {
        let units = if self.map { "mercator" } else { "cartesian" };
        let mut p = ZonalPoints::new(x, y)?
            .origin(self.origin_x, self.origin_y)
            .units(&zones.coordinates, units)?;
        if let Some(s) = selection {
            p = p.selection(&s.0)?;
        }
        Ok(p)
    }
}

#[wasm_bindgen]
impl Points {
    /// One value per zone: `agg` is 'count' (of the points, or of the non-NaN values when the
    /// points have values), 'sum', 'min', 'max' or 'mean' (NaN for a zone without values), or
    /// 'count_cat', `ncat` counts per zone with the categories of one zone contiguous. Counts
    /// are exact up to 2^53. Points stored as Web Mercator metres ('lnglat' or 'mercator')
    /// land in zones in degrees as their longitude and latitude would.
    pub fn zonal(&self, zones: &Zones, agg: &str) -> Result<Float64Array, JsError> {
        self.zonal_impl(zones, agg, None)
    }

    /// `zonal` over the rows of `selection` only (a time window from `selectTime`, a lasso, or
    /// both combined). The selection is borrowed: it stays usable and the caller frees it.
    #[wasm_bindgen(js_name = zonalSelected)]
    pub fn zonal_selected(
        &self,
        selection: &Selection,
        zones: &Zones,
        agg: &str,
    ) -> Result<Float64Array, JsError> {
        self.zonal_impl(zones, agg, Some(selection))
    }

    /// The first zone (lowest id) containing each point, or -1.
    #[wasm_bindgen(js_name = locateZones)]
    pub fn locate_zones(&self, zones: &Zones) -> Result<Int32Array, JsError> {
        let mut out = vec![-1i64; self.len];
        match &self.coords {
            Coords::F32(c) => {
                let p = self.zonal_points(zones, &c.x, &c.y, None).map_err(err)?;
                zones.zones.locate(&p, &mut out)
            }
            Coords::F64(c) => {
                let p = self.zonal_points(zones, &c.x, &c.y, None).map_err(err)?;
                zones.zones.locate(&p, &mut out)
            }
        }
        .map_err(err)?;
        let out: Vec<i32> = out.into_iter().map(|z| z as i32).collect();
        Ok(Int32Array::from(&out[..]))
    }
}

impl Points {
    fn zonal_impl(
        &self,
        zones: &Zones,
        agg: &str,
        sel: Option<&Selection>,
    ) -> Result<Float64Array, JsError> {
        let out: Vec<f64> = if agg == "count_cat" {
            let codes = self
                .codes
                .as_deref()
                .ok_or_else(|| js_err("count_cat needs points created with ncat > 0".into()))?;
            let counts = match &self.coords {
                Coords::F32(c) => {
                    let p = self.zonal_points(zones, &c.x, &c.y, sel).map_err(err)?;
                    zones.zones.count_cat(&p, codes, self.ncat)
                }
                Coords::F64(c) => {
                    let p = self.zonal_points(zones, &c.x, &c.y, sel).map_err(err)?;
                    zones.zones.count_cat(&p, codes, self.ncat)
                }
            }
            .map_err(err)?;
            counts.into_iter().map(|c| c as f64).collect()
        } else {
            let red: Reduction = agg.parse().map_err(|_| {
                js_err(format!(
                    "unknown zonal agg {agg:?}, expected count, sum, min, max, mean or count_cat"
                ))
            })?;
            let values = match &self.coords {
                Coords::F32(c) => {
                    let mut p = self.zonal_points(zones, &c.x, &c.y, sel).map_err(err)?;
                    if let Some(v) = &c.values {
                        p = p.values(v).map_err(err)?;
                    }
                    zones.zones.aggregate(&p, red)
                }
                Coords::F64(c) => {
                    let mut p = self.zonal_points(zones, &c.x, &c.y, sel).map_err(err)?;
                    if let Some(v) = &c.values {
                        p = p.values(v).map_err(err)?;
                    }
                    zones.zones.aggregate(&p, red)
                }
            }
            .map_err(err)?;
            match values {
                ZonalValues::Count(c) => c.into_iter().map(|c| c as f64).collect(),
                ZonalValues::Float(v) => v,
            }
        };
        Ok(Float64Array::from(&out[..]))
    }
}
