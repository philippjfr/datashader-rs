//! Spatial selection on resident points: box, polygon (lasso) and radius queries into a
//! bitmask, and k-nearest rows.
//!
//! The bitmask is a `Uint32Array` of `2 * ceil(length / 64)` words: bit `i % 32` of word
//! `i >> 5` is row `i`, byte for byte the little-endian `u64` words of datashader-core's
//! selection bitmask.

use datashader_core::index::{
    words_for, Circle, Coordinates, Geographic, Haversine, Polygon, PolygonRings, Rect, Region,
    DEFAULT_POINTS_PER_CELL,
};
use datashader_core::{GridIndex, Projection};
use js_sys::{Float64Array, Object, Uint32Array, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::{core_err, err, halves_to_words, js_err, num, set_prop, to_usize, Coords, Points};

fn polygon_rings(input: &JsValue) -> Result<PolygonRings, JsError> {
    if let Some(bytes) = input.dyn_ref::<Uint8Array>() {
        return PolygonRings::from_wkb(&bytes.to_vec()).map_err(err);
    }
    let text = match input.as_string() {
        Some(text) => text,
        None => js_sys::JSON::stringify(input)
            .ok()
            .and_then(|s| s.as_string())
            .ok_or_else(|| JsError::new("expected a GeoJSON object, WKT or WKB"))?,
    };
    if text.trim_start().starts_with('{') {
        PolygonRings::from_geojson(&text).map_err(err)
    } else {
        PolygonRings::from_wkt(&text).map_err(err)
    }
}

/// GeoJSON, WKT or WKB as interleaved vertices and ring offsets for selectPolygon.
#[wasm_bindgen(js_name = parsePolygon, unchecked_return_type = "{coords: Float64Array, ringOffsets: Uint32Array}")]
pub fn parse_polygon(input: &JsValue) -> Result<Object, JsError> {
    let rings = polygon_rings(input)?;
    let out = Object::new();
    set_prop(&out, "coords", Float64Array::from(&rings.coords[..]))?;
    set_prop(
        &out,
        "ringOffsets",
        Uint32Array::from(&rings.ring_offsets[..]),
    )?;
    Ok(out)
}

impl Points {
    pub fn ensure_index(&mut self) -> Result<&GridIndex, String> {
        if self.index.is_none() {
            self.rebuild_index(None)?;
        }
        Ok(self.index.as_ref().unwrap())
    }

    pub fn rebuild_index(&mut self, cells: Option<usize>) -> Result<(), String> {
        let index = match &self.coords {
            Coords::F32(c) => GridIndex::with_cells(
                &c.x,
                &c.y,
                cells.unwrap_or(c.x.len() / DEFAULT_POINTS_PER_CELL),
            ),
            Coords::F64(c) => GridIndex::with_cells(
                &c.x,
                &c.y,
                cells.unwrap_or(c.x.len() / DEFAULT_POINTS_PER_CELL),
            ),
        }
        .map_err(core_err)?;
        self.index = Some(index);
        Ok(())
    }

    /// ORs the rows in `region` (in coordinates relative to the origin) into `words`.
    pub fn select_into(&mut self, region: &dyn Region, words: &mut [u64]) -> Result<usize, String> {
        self.ensure_index()?;
        let index = self.index.as_ref().unwrap();
        match &self.coords {
            Coords::F32(c) => index.select(&c.x, &c.y, region, words),
            Coords::F64(c) => index.select(&c.x, &c.y, region, words),
        }
        .map_err(core_err)
    }

    /// A box in absolute coordinates, bounds included.
    pub fn box_region(&self, x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Rect {
        Rect::new(
            x_min - self.origin_x,
            y_min - self.origin_y,
            x_max - self.origin_x,
            y_max - self.origin_y,
        )
    }

    /// A polygon from interleaved absolute coordinates and GeoArrow ring offsets.
    pub fn polygon_region(&self, coords: &[f64], ring_offsets: &[u32]) -> Result<Polygon, String> {
        if !coords.len().is_multiple_of(2) {
            return Err(format!(
                "polygon coordinates have odd length {}",
                coords.len()
            ));
        }
        let rel: Vec<f64> = coords
            .chunks_exact(2)
            .flat_map(|p| [p[0] - self.origin_x, p[1] - self.origin_y])
            .collect();
        Polygon::from_interleaved(&rel, ring_offsets).map_err(core_err)
    }

    pub fn circle_region(&self, cx: f64, cy: f64, r: f64) -> Result<Circle, String> {
        Circle::new(cx - self.origin_x, cy - self.origin_y, r).map_err(|_| {
            format!(
                "selectRadius needs a finite center and radius >= 0, got ({}, {}), {}",
                num(cx),
                num(cy),
                num(r)
            )
        })
    }

    pub fn nearest_rows(
        &mut self,
        px: f64,
        py: f64,
        k: usize,
        max_dist: Option<f64>,
    ) -> Result<Vec<u32>, String> {
        self.ensure_index()?;
        let index = self.index.as_ref().unwrap();
        let (px, py) = (px - self.origin_x, py - self.origin_y);
        match &self.coords {
            Coords::F32(c) => index.nearest(&c.x, &c.y, px, py, k, max_dist),
            Coords::F64(c) => index.nearest(&c.x, &c.y, px, py, k, max_dist),
        }
        .map_err(|_| {
            format!(
                "nearest needs a finite point and maxDist >= 0, got ({}, {}), {}",
                num(px + self.origin_x),
                num(py + self.origin_y),
                max_dist.map_or("undefined".into(), num)
            )
        })
    }

    fn select_js(
        &mut self,
        region: &dyn Region,
        out: Option<Uint32Array>,
    ) -> Result<Uint32Array, JsError> {
        let nwords = words_for(self.len);
        let mut words = if let Some(out) = &out {
            if out.length() as usize != 2 * nwords {
                return Err(js_err(format!(
                    "out has length {}, expected {} for {} points",
                    out.length(),
                    2 * nwords,
                    self.len
                )));
            }
            let mut halves = vec![0u32; 2 * nwords];
            out.copy_to(&mut halves);
            halves_to_words(&halves)
        } else {
            vec![0u64; nwords]
        };
        self.select_into(region, &mut words).map_err(js_err)?;
        let halves: Vec<u32> = words
            .iter()
            .flat_map(|&w| [w as u32, (w >> 32) as u32])
            .collect();
        let out = out.unwrap_or_else(|| Uint32Array::new_with_length(halves.len() as u32));
        out.copy_from(&halves);
        Ok(out)
    }
}

#[wasm_bindgen]
impl Points {
    /// (Re)builds the spatial index the selection methods use, with about `cells` grid cells
    /// (default: one per 8 points). The first selection builds it on demand; `setX` and
    /// `setY` drop it, but writes through the `x()`/`y()` views do not, so call this again
    /// after them.
    #[wasm_bindgen(js_name = buildIndex)]
    pub fn build_index(&mut self, cells: Option<f64>) -> Result<(), JsError> {
        let cells = cells.map(|c| to_usize("cells", c)).transpose()?;
        self.rebuild_index(cells).map_err(js_err)
    }

    /// Bytes held by the spatial index (0 before it is built).
    #[wasm_bindgen(getter, js_name = indexByteLength)]
    pub fn index_byte_length(&self) -> f64 {
        self.index.as_ref().map_or(0, |i| i.bytes()) as f64
    }

    /// Rows in the box `[xMin, xMax] x [yMin, yMax]` (bounds included) as a bitmask (see the
    /// module docs). With `out`, the rows are ORed into that bitmask and it is returned.
    #[wasm_bindgen(js_name = selectBox)]
    pub fn select_box(
        &mut self,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        out: Option<Uint32Array>,
    ) -> Result<Uint32Array, JsError> {
        let rect = self.box_region(x_min, x_max, y_min, y_max);
        self.select_js(&rect, out)
    }

    /// Rows inside a polygon as a bitmask. `coords` holds interleaved vertices
    /// `[x0, y0, x1, y1, ...]`; `ringOffsets` (GeoArrow style, `nrings + 1` vertex offsets)
    /// splits them into rings, one ring if omitted. Rings are filled with the even-odd rule,
    /// so holes, multipolygons and self-intersecting lassos all work.
    /// Set `strict` to exclude points exactly on an edge.
    #[wasm_bindgen(js_name = selectPolygon)]
    pub fn select_polygon(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] coords: &[f64],
        #[wasm_bindgen(js_name = ringOffsets)] ring_offsets: Option<Vec<u32>>,
        out: Option<Uint32Array>,
        strict: Option<bool>,
    ) -> Result<Uint32Array, JsError> {
        let poly = self
            .polygon_region(coords, ring_offsets.as_deref().unwrap_or_default())
            .map_err(js_err)?;
        self.select_js(&poly.strict(strict.unwrap_or(false)), out)
    }

    /// Select a GeoJSON object or string, WKT string or WKB Uint8Array, in the units of the
    /// stored points. With `rangeCoordinates` 'lnglat' the geometry is in longitude and
    /// latitude degrees and the points in Web Mercator metres (as 'lnglat' points store
    /// them): each point is tested in degrees, so it selects what it would before projection.
    #[wasm_bindgen(js_name = selectGeometry)]
    pub fn select_geometry(
        &mut self,
        input: &JsValue,
        out: Option<Uint32Array>,
        strict: Option<bool>,
        #[wasm_bindgen(
            js_name = rangeCoordinates,
            unchecked_param_type = "'cartesian' | 'mercator' | 'lnglat'"
        )]
        range_coordinates: Option<String>,
    ) -> Result<Uint32Array, JsError> {
        let rings = polygon_rings(input)?;
        let strict = strict.unwrap_or(false);
        let projection: Projection = range_coordinates
            .as_deref()
            .unwrap_or("cartesian")
            .parse()
            .map_err(err)?;
        if projection == Projection::WebMercator {
            let poly = Polygon::from_interleaved(&rings.coords, &rings.ring_offsets)
                .map_err(err)?
                .strict(strict);
            let region = Geographic::new(poly, Coordinates::WebMercator)
                .with_origin(self.origin_x, self.origin_y);
            return self.select_js(&region, out);
        }
        let poly = self
            .polygon_region(&rings.coords, &rings.ring_offsets)
            .map_err(js_err)?;
        self.select_js(&poly.strict(strict), out)
    }

    /// Great-circle distance in metres from a center in degrees. `coordinates` says what
    /// the points hold: 'lnglat' degrees (the default) or 'mercator' metres. Points created
    /// with 'lnglat' or 'mercator' coordinates are stored as Web Mercator metres, which is
    /// used whatever `coordinates` says.
    #[wasm_bindgen(js_name = selectRadiusMeters)]
    pub fn select_radius_meters(
        &mut self,
        lon: f64,
        lat: f64,
        meters: f64,
        #[wasm_bindgen(unchecked_param_type = "'lnglat' | 'mercator'")] coordinates: Option<String>,
        out: Option<Uint32Array>,
    ) -> Result<Uint32Array, JsError> {
        let coordinates = if self.map {
            Coordinates::WebMercator
        } else {
            coordinates
                .as_deref()
                .unwrap_or("lnglat")
                .parse()
                .map_err(err)?
        };
        let cap = Haversine::new(lon, lat, meters, coordinates)
            .map_err(err)?
            .with_origin(self.origin_x, self.origin_y);
        self.select_js(&cap, out)
    }

    /// Rows within distance `r` of `(cx, cy)` in data units, boundary included.
    #[wasm_bindgen(js_name = selectRadius)]
    pub fn select_radius(
        &mut self,
        cx: f64,
        cy: f64,
        r: f64,
        out: Option<Uint32Array>,
    ) -> Result<Uint32Array, JsError> {
        let circle = self.circle_region(cx, cy, r).map_err(js_err)?;
        self.select_js(&circle, out)
    }

    /// Rows of the `k` points nearest to `(x, y)`, nearest first, ties by row; with
    /// `maxDist`, only those at most that far away.
    pub fn nearest(
        &mut self,
        x: f64,
        y: f64,
        k: f64,
        #[wasm_bindgen(js_name = maxDist)] max_dist: Option<f64>,
    ) -> Result<Uint32Array, JsError> {
        let k = to_usize("k", k)?;
        let rows = self.nearest_rows(x, y, k, max_dist).map_err(js_err)?;
        Ok(Uint32Array::from(&rows[..]))
    }
}

#[cfg(test)]
mod tests {
    use crate::{Dtype, Points};
    use datashader_core::index::words_for;

    fn points(dtype: Dtype, origin: f64) -> (Points, Vec<f64>, Vec<f64>) {
        let n = 2_000;
        let x: Vec<f64> = (0..n)
            .map(|i| origin + ((i * 37) % 101) as f64 / 10.0)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| ((i * 53) % 97) as f64 / 10.0).collect();
        let mut p = Points::try_new(n, dtype, false, 0).unwrap();
        p.origin_x = origin;
        p.write_coords(0, &x, 0).unwrap();
        p.write_coords(1, &y, 0).unwrap();
        (p, x, y)
    }

    fn rows(words: &[u64]) -> Vec<usize> {
        (0..words.len() * 64)
            .filter(|i| words[i / 64] >> (i % 64) & 1 == 1)
            .collect()
    }

    #[test]
    fn selections_in_absolute_coordinates() {
        for dtype in [Dtype::F32, Dtype::F64] {
            for origin in [0.0, 1e6] {
                let (mut p, x, y) = points(dtype, origin);
                let mut w = vec![0; words_for(x.len())];
                let rect = p.box_region(origin + 2.0, origin + 5.0, 1.0, 3.0);
                p.select_into(&rect, &mut w).unwrap();
                let expected: Vec<usize> = (0..x.len())
                    .filter(|&i| {
                        (2.0..=5.0).contains(&(x[i] - origin)) && (1.0..=3.0).contains(&y[i])
                    })
                    .collect();
                assert_eq!(rows(&w), expected);

                let tri = [origin, 0.0, origin + 10.0, 0.0, origin, 10.0];
                let poly = p.polygon_region(&tri, &[]).unwrap();
                let mut w = vec![0; words_for(x.len())];
                let c = p.select_into(&poly, &mut w).unwrap();
                assert_eq!(c, rows(&w).len());
                assert!(rows(&w)
                    .iter()
                    .all(|&i| (x[i] - origin) + y[i] <= 10.0 + 1e-4));

                let near = p.nearest_rows(origin + 5.0, 5.0, 3, None).unwrap();
                assert_eq!(near.len(), 3);
                let circle = p.circle_region(origin + 5.0, 5.0, 0.5).unwrap();
                let mut w = vec![0; words_for(x.len())];
                p.select_into(&circle, &mut w).unwrap();
                assert!(near.iter().all(|&i| rows(&w).contains(&(i as usize))));
            }
        }
    }

    #[test]
    fn writes_drop_the_index_and_errors() {
        let (mut p, x, _) = points(Dtype::F64, 0.0);
        p.ensure_index().unwrap();
        assert!(p.index.is_some());
        p.write_coords(0, &x[..10], 0).unwrap();
        assert!(p.index.is_none());
        assert!(p.polygon_region(&[0.0, 1.0, 2.0], &[]).is_err());
        assert!(p.polygon_region(&[0.0, 1.0, 2.0, 3.0], &[0, 5]).is_err());
        assert!(p.circle_region(0.0, 0.0, -1.0).is_err());
        assert!(p.nearest_rows(f64::NAN, 0.0, 1, None).is_err());
    }
}
