use std::f64::consts::{FRAC_PI_2, PI, TAU};

use super::{Coverage, Rect, Region};
use crate::projection::{easting, latitude, longitude, northing};
use crate::Error;

const MEAN_RADIUS: f64 = 6_371_008.8;

/// What the indexed point coordinates are, for regions given in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    /// Longitude and latitude in degrees (`"lnglat"`).
    LngLat,
    /// Web Mercator metres (`"mercator"`), as datashader-core's
    /// [`Projection::WebMercator`](crate::Projection::WebMercator) makes them from `"lnglat"`
    /// points; converted back to degrees with [`crate::projection::lnglat`].
    WebMercator,
}

impl Coordinates {
    /// Longitude in degrees of a stored x.
    #[inline]
    pub fn lng(self, x: f64) -> f64 {
        match self {
            Self::LngLat => x,
            Self::WebMercator => longitude(x),
        }
    }

    /// Latitude in degrees of a stored y.
    #[inline]
    pub fn lat(self, y: f64) -> f64 {
        match self {
            Self::LngLat => y,
            Self::WebMercator => latitude(y),
        }
    }

    /// Stored x of a longitude in degrees.
    #[inline]
    pub fn x(self, lng: f64) -> f64 {
        match self {
            Self::LngLat => lng,
            Self::WebMercator => easting(lng),
        }
    }

    /// Stored y of a latitude in degrees; for Web Mercator, +-infinity at and past the poles.
    #[inline]
    pub fn y(self, lat: f64) -> f64 {
        match self {
            Self::LngLat => lat,
            Self::WebMercator if lat >= 90.0 => f64::INFINITY,
            Self::WebMercator if lat <= -90.0 => f64::NEG_INFINITY,
            Self::WebMercator => northing(lat),
        }
    }
}

impl std::str::FromStr for Coordinates {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        match name {
            "lnglat" => Ok(Self::LngLat),
            "mercator" => Ok(Self::WebMercator),
            _ => Err(Error::InvalidQuery(format!(
                "coordinates must be 'lnglat' or 'mercator', got {name:?}"
            ))),
        }
    }
}

/// A closed spherical cap on a sphere of mean Earth radius 6,371,008.8 m.
#[derive(Clone, Copy, Debug)]
pub struct Haversine {
    coordinates: Coordinates,
    origin: (f64, f64),
    pole: f64,
    lon: f64,
    lat: f64,
    cos_lat: f64,
    angle: f64,
    threshold: f64,
}

fn hav(angle: f64) -> f64 {
    (0.5 * angle).sin().powi(2)
}

fn cos_lat(lat: f64) -> f64 {
    if lat.abs() == FRAC_PI_2 {
        0.0
    } else {
        lat.cos()
    }
}

impl Haversine {
    /// `lon` and `lat` in degrees, `meters` measured along a great circle.
    pub fn new(lon: f64, lat: f64, meters: f64, coordinates: Coordinates) -> Result<Self, Error> {
        if !(-180.0..=180.0).contains(&lon)
            || !(-90.0..=90.0).contains(&lat)
            || !meters.is_finite()
            || meters < 0.0
        {
            return Err(Error::InvalidQuery(
                "expected longitude in [-180, 180], latitude in [-90, 90] and a finite radius >= 0"
                    .into(),
            ));
        }
        let angle = (meters / MEAN_RADIUS).min(PI);
        let lat = lat.to_radians();
        Ok(Self {
            coordinates,
            origin: (0.0, 0.0),
            pole: FRAC_PI_2,
            lon: lon.to_radians(),
            lat,
            cos_lat: cos_lat(lat),
            angle,
            threshold: hav(angle),
        })
    }

    /// For an index storing offsets from an origin in data coordinates.
    pub fn with_origin(mut self, x: f64, y: f64) -> Self {
        self.origin = (x, y);
        // A float32 offset from a nonzero origin can land a pole up to half an ulp of 180
        // degrees (about 1.1e-5) past it. Treat that as the pole, still rejecting 90.001.
        self.pole = if (x, y) == (0.0, 0.0) {
            FRAC_PI_2
        } else {
            FRAC_PI_2 + 1e-4_f64.to_radians()
        };
        self
    }

    fn distance_hav(&self, lon: f64, lat: f64) -> f64 {
        let dlon = (lon - self.lon).abs() % TAU;
        hav(lat - self.lat) + self.cos_lat * cos_lat(lat) * hav(dlon.min(TAU - dlon))
    }
}

impl Region for Haversine {
    fn bounds(&self) -> Option<Rect> {
        // Longitude is periodic. Leave it to classify, even for wrapped copies of the world.
        let span = self.angle + 1e-12;
        let y = |lat: f64| self.coordinates.y(lat.to_degrees()) - self.origin.1;
        Some(Rect::new(
            f64::NEG_INFINITY,
            if self.lat - span <= -FRAC_PI_2 {
                f64::NEG_INFINITY
            } else {
                y(self.lat - span)
            },
            f64::INFINITY,
            if self.lat + span >= FRAC_PI_2 {
                f64::INFINITY
            } else {
                y(self.lat + span)
            },
        ))
    }

    fn classify(&self, rect: &Rect) -> Coverage {
        let (ox, oy) = self.origin;
        let south = self.coordinates.lat(rect.y0 + oy).to_radians();
        let north = self.coordinates.lat(rect.y1 + oy).to_radians();
        if south > self.pole || north < -self.pole {
            return Coverage::Outside;
        }
        if south < -FRAC_PI_2 || north > FRAC_PI_2 {
            return Coverage::Partial;
        }
        let west = self.coordinates.lng(rect.x0 + ox).to_radians();
        let east = self.coordinates.lng(rect.x1 + ox).to_radians();
        let lat = south.midpoint(north);
        // From the angular midpoint, walk along its parallel and then a meridian.
        // This bounds the distance to every point, including across the date line.
        let reach = (north - south) * 0.5 + cos_lat(lat) * ((east - west) * 0.5).min(PI);
        let distance = self.distance_hav(west.midpoint(east), lat);
        let margin = 32.0 * f64::EPSILON;
        if self.angle + reach < PI && distance > hav(self.angle + reach) + margin {
            Coverage::Outside
        } else if self.angle > reach && distance < hav(self.angle - reach) - margin {
            Coverage::Inside
        } else {
            Coverage::Partial
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        let lon = self.coordinates.lng(x + self.origin.0).to_radians();
        let lat = self.coordinates.lat(y + self.origin.1).to_radians();
        x.is_finite()
            && y.is_finite()
            && lon.is_finite()
            && lat.abs() <= self.pole
            && self
                .distance_hav(lon, lat.clamp(-FRAC_PI_2, FRAC_PI_2))
                .min(1.0)
                <= self.threshold
    }
}
