//! Longitude and latitude to Web Mercator (EPSG:3857), as a float64 pre-pass at ingest.
//!
//! The kernels never project: the y mapping is nonlinear, so a kernel cannot bin degrees
//! with a linear scale, and `tan` and `ln` in float32 (WGSL has nothing wider) lose metres at
//! street level. Projecting once in float64 when the points are uploaded keeps every kernel
//! linear and every backend on the same metres. See `docs/notes/geo-projection.md`.
use std::f64::consts::PI;

use crate::{Error, Float};

/// Half the width of the Web Mercator square in metres (`pi * 6378137`).
pub const HALF_WORLD: f64 = PI * 6_378_137.0;
/// Latitude in degrees of the north edge of the Web Mercator square, where the map is square.
#[allow(clippy::excessive_precision)]
pub const MAX_LATITUDE: f64 = 85.051_128_779_806_6;

/// How coordinates (or, separately, canvas ranges) are given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Projection {
    /// Used as they are: cartesian data units, or Web Mercator metres.
    #[default]
    None,
    /// Longitude and latitude in degrees, projected to Web Mercator metres.
    WebMercator,
}

impl std::str::FromStr for Projection {
    type Err = Error;

    /// `"lnglat"` is [`Projection::WebMercator`]; `"cartesian"` and `"mercator"` are
    /// [`Projection::None`].
    fn from_str(name: &str) -> Result<Self, Error> {
        match name {
            "cartesian" | "mercator" => Ok(Self::None),
            "lnglat" => Ok(Self::WebMercator),
            _ => Err(Error::Invalid(format!(
                "coordinates must be 'cartesian', 'mercator' or 'lnglat', got {name:?}"
            ))),
        }
    }
}

/// Web Mercator easting in metres of a longitude in degrees.
#[inline]
pub fn easting(lng: f64) -> f64 {
    lng * HALF_WORLD / 180.0
}

/// Web Mercator northing in metres of a latitude in degrees, with the operations of
/// `datashader.utils.lnglat_to_meters` in the same order. Like it, latitudes are not clamped:
/// beyond [`MAX_LATITUDE`] they land outside the square, +90 far north of it and -90 at
/// negative infinity, and NaN and infinities give NaN.
#[inline]
pub fn northing(lat: f64) -> f64 {
    ((90.0 + lat) * PI / 360.0).tan().ln() * HALF_WORLD / PI
}

/// Longitude in degrees of a Web Mercator easting; the inverse of [`easting`] up to rounding.
#[inline]
pub fn longitude(x: f64) -> f64 {
    x / HALF_WORLD * 180.0
}

/// Latitude in degrees of a Web Mercator northing; the inverse of [`northing`] up to rounding.
/// Non-decreasing in `y`, so the latitudes of a box's edges bound those of its points.
#[inline]
pub fn latitude(y: f64) -> f64 {
    (2.0 * (y / 6_378_137.0).exp().atan() - PI / 2.0).to_degrees()
}

/// Longitude and latitude in degrees of Web Mercator metres; the inverse of [`easting`] and
/// [`northing`] up to rounding.
pub fn lnglat(x: f64, y: f64) -> (f64, f64) {
    (longitude(x), latitude(y))
}

impl Projection {
    /// Projected x of one coordinate.
    #[inline]
    pub fn x(self, x: f64) -> f64 {
        match self {
            Self::None => x,
            Self::WebMercator => easting(x),
        }
    }

    /// Projected y of one coordinate ([`northing`], not clamped).
    #[inline]
    pub fn y(self, y: f64) -> f64 {
        match self {
            Self::None => y,
            Self::WebMercator => northing(y),
        }
    }

    /// Projected canvas ranges. Latitudes are clamped to [`MAX_LATITUDE`] first, so
    /// `(-180, 180), (-90, 90)` is the Web Mercator square.
    pub fn ranges(self, x: (f64, f64), y: (f64, f64)) -> ((f64, f64), (f64, f64)) {
        let lat = |v: f64| match self {
            Self::None => v,
            Self::WebMercator => northing(v.clamp(-MAX_LATITUDE, MAX_LATITUDE)),
        };
        ((self.x(x.0), self.x(x.1)), (lat(y.0), lat(y.1)))
    }

    /// Projects one column into `out`, on rayon's pool when `parallel` (and the `parallel`
    /// feature is on). `y` selects the northing.
    pub fn project_into<T: Float>(self, src: &[T], y: bool, out: &mut [f64], parallel: bool) {
        assert_eq!(src.len(), out.len());
        let f = |v: T| {
            if y {
                self.y(v.to_f64())
            } else {
                self.x(v.to_f64())
            }
        };
        #[cfg(feature = "parallel")]
        if parallel && src.len() > 1 << 16 {
            use rayon::prelude::*;
            out.par_chunks_mut(1 << 14)
                .zip(src.par_chunks(1 << 14))
                .for_each(|(o, s)| o.iter_mut().zip(s).for_each(|(o, &v)| *o = f(v)));
            return;
        }
        let _ = parallel;
        out.iter_mut().zip(src).for_each(|(o, &v)| *o = f(v));
    }

    /// Projected float64 copies of `x` and `y`. Fails if they differ in length.
    pub fn project<T: Float>(
        self,
        x: &[T],
        y: &[T],
        parallel: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        crate::check_len("y", y.len(), x.len())?;
        let (mut px, mut py) = (vec![0.0; x.len()], vec![0.0; y.len()]);
        self.project_into(x, false, &mut px, parallel);
        self.project_into(y, true, &mut py, parallel);
        Ok((px, py))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_and_missing() {
        let p = Projection::WebMercator;
        let ((x0, x1), (y0, y1)) = p.ranges((-180., 180.), (-90., 90.));
        assert_eq!((x0, x1), (-HALF_WORLD, HALF_WORLD));
        assert!((y0 + HALF_WORLD).abs() < 1e-6 && (y1 - HALF_WORLD).abs() < 1e-6);
        assert!(p.y(f64::INFINITY).is_nan());
        assert!(p.y(f64::NAN).is_nan());
        assert_eq!(p.y(-90.0), f64::NEG_INFINITY);
        assert!(p.y(90.0) > 10.0 * HALF_WORLD);
        assert!(p.y(85.1) > HALF_WORLD);
        assert!(p.project(&[1.0], &[], false).is_err());
        assert_eq!(Projection::None.y(90.), 90.);
        assert_eq!(
            Projection::None.ranges((0., 1.), (90., 91.)),
            ((0., 1.), (90., 91.))
        );
    }

    #[test]
    fn inverse_and_parallel() {
        let lng: Vec<f64> = (0..200_000).map(|i| -180.0 + i as f64 * 0.0018).collect();
        let lat: Vec<f64> = (0..200_000).map(|i| -85.0 + i as f64 * 0.00085).collect();
        let p = Projection::WebMercator;
        let (sx, sy) = p.project(&lng, &lat, false).unwrap();
        let (px, py) = p.project(&lng, &lat, true).unwrap();
        assert_eq!((&sx, &sy), (&px, &py));
        for i in (0..lng.len()).step_by(997) {
            let (a, b) = lnglat(sx[i], sy[i]);
            assert!((a - lng[i]).abs() < 1e-9 && (b - lat[i]).abs() < 1e-9);
        }
        assert_eq!("lnglat".parse::<Projection>().unwrap(), p);
        assert!("wgs84".parse::<Projection>().is_err());
    }
}
