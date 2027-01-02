//! GeoArrow and GeoParquet geometry: metadata, coordinate reference systems, WKB decoding
//! and the glyph for each geometry type.
//!
//! Native GeoArrow encodings (`geoarrow.point`, `geoarrow.linestring`, `geoarrow.polygon`
//! and their `multi` forms, with separate `x`/`y` or interleaved coordinates) are already
//! the layout the glyphs read, so [`Geometry`] borrows their buffers. WKB
//! (`geoarrow.wkb`, GeoParquet's `WKB` encoding) is decoded once by [`decode_wkb`] into
//! [`GeoBuffers`] of the same layout.
//!
//! Coordinates are drawn in Web Mercator metres when the CRS is longitude and latitude
//! (EPSG:4326 or OGC:CRS84), as Web Mercator metres when it is EPSG:3857, and as they are when
//! it is unknown; [`Coordinates`] says which. Other CRSs are refused by name: there is no
//! reprojection here.

use std::borrow::Cow;
use std::ops::Range;

use crate::geometry::{Offsets, Vertices};
use crate::glyph::Glyph;
use crate::line::Lines;
use crate::multipoint::MultiPoints;
use crate::polygon::Polygons;
use crate::{Canvas, Error, Float};

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidGeometry(msg.into())
}

// ---------------------------------------------------------------------------
// JSON, enough for GeoParquet metadata and PROJJSON.
// ---------------------------------------------------------------------------

/// A parsed JSON value. Objects keep their keys in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

const JSON_DEPTH: usize = 128;

impl Json {
    pub fn parse(text: &str) -> Result<Json, Error> {
        let mut p = JsonParser {
            s: text.as_bytes(),
            i: 0,
        };
        let v = p.value(0)?;
        p.ws();
        if p.i != p.s.len() {
            return Err(err("invalid JSON: trailing characters"));
        }
        Ok(v)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn bad(&self) -> Error {
        err(format!("invalid JSON at byte {}", self.i))
    }

    fn eat(&mut self, lit: &str) -> Result<(), Error> {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(self.bad())
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, Error> {
        if depth > JSON_DEPTH {
            return Err(err("JSON nested too deeply"));
        }
        self.ws();
        match self.s.get(self.i).copied() {
            Some(b'n') => self.eat("null").map(|_| Json::Null),
            Some(b't') => self.eat("true").map(|_| Json::Bool(true)),
            Some(b'f') => self.eat("false").map(|_| Json::Bool(false)),
            Some(b'"') => self.string().map(Json::String),
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(self.bad()),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Object(items));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err(self.bad());
                    }
                    let key = self.string()?;
                    self.ws();
                    if self.s.get(self.i) != Some(&b':') {
                        return Err(self.bad());
                    }
                    self.i += 1;
                    items.push((key, self.value(depth + 1)?));
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Object(items));
                        }
                        _ => return Err(self.bad()),
                    }
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(
                        self.s[self.i],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.i += 1;
                }
                std::str::from_utf8(&self.s[start..self.i])
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .map(Json::Number)
                    .ok_or_else(|| self.bad())
            }
            _ => Err(self.bad()),
        }
    }

    fn hex4(&mut self) -> Result<u32, Error> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| self.bad())?;
        let v = std::str::from_utf8(h)
            .ok()
            .and_then(|t| u32::from_str_radix(t, 16).ok())
            .ok_or_else(|| self.bad())?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, Error> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = *self.s.get(self.i).ok_or_else(|| self.bad())?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or_else(|| self.bad())?;
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi)
                                && self.s[self.i..].starts_with(b"\\u")
                            {
                                self.i += 2;
                                let lo = self.hex4()?;
                                0x10000 + ((hi - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF)
                            } else {
                                hi
                            };
                            char::from_u32(code).unwrap_or('\u{FFFD}')
                        }
                        _ => return Err(self.bad()),
                    };
                    let mut b = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut b).as_bytes());
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| err("invalid UTF-8 in JSON string"))
    }
}

// ---------------------------------------------------------------------------
// Coordinate reference systems.
// ---------------------------------------------------------------------------

/// What the coordinates of a geometry column are, as far as drawing them goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    /// Unknown or undefined CRS: drawn as they are.
    Cartesian,
    /// Web Mercator metres (EPSG:3857).
    Mercator,
    /// Longitude and latitude in degrees (EPSG:4326, OGC:CRS84), projected to Web Mercator.
    LngLat,
}

impl Coordinates {
    /// `"cartesian"`, `"mercator"` or `"lnglat"`, the names the rest of the API uses.
    pub fn name(self) -> &'static str {
        match self {
            Coordinates::Cartesian => "cartesian",
            Coordinates::Mercator => "mercator",
            Coordinates::LngLat => "lnglat",
        }
    }
}

fn authority_code(authority: &str, code: &str) -> Result<Coordinates, Error> {
    let a = authority.trim().to_ascii_uppercase();
    let c = code.trim().to_ascii_uppercase();
    match (a.as_str(), c.as_str()) {
        ("EPSG", "4326") | ("OGC", "CRS84") | ("CRS", "84") | ("OGC", "84") => {
            Ok(Coordinates::LngLat)
        }
        ("EPSG", "3857" | "900913" | "3785") | ("ESRI", "102100" | "102113") => {
            Ok(Coordinates::Mercator)
        }
        _ => Err(err(format!(
            "unsupported CRS {a}:{c}: only longitude and latitude (EPSG:4326, OGC:CRS84) and \
             Web Mercator (EPSG:3857) are drawn; reproject the data first"
        ))),
    }
}

fn unsupported(name: &str) -> Error {
    err(format!(
        "unsupported CRS {name}: only longitude and latitude (EPSG:4326, OGC:CRS84) and Web \
         Mercator (EPSG:3857) are drawn; reproject the data first"
    ))
}

/// The root's own `ID["AUTH",CODE]` (WKT2) or `AUTHORITY["AUTH","CODE"]` (WKT1), the last if
/// it has several, and its name. Identifiers nested in its children (a base CRS, a datum, an
/// ellipsoid, a unit) do not identify it.
fn wkt_root(wkt: &str) -> (Option<(String, String)>, Option<&str>) {
    let mut depth = 0usize;
    let mut quoted = false;
    let mut word = 0usize;
    let mut child = None;
    let mut id = None;
    let mut name_start = None;
    let mut name = None;
    for (i, c) in wkt.char_indices() {
        if quoted {
            if c == '"' {
                quoted = false;
                if depth == 1 && name.is_none() {
                    name = name_start.map(|s| &wkt[s..i]);
                }
            }
            continue;
        }
        match c {
            '"' => {
                quoted = true;
                if depth == 1 && name_start.is_none() {
                    name_start = Some(i + 1);
                }
            }
            '[' | '(' => {
                depth += 1;
                let keyword = wkt[word..i].trim();
                if depth == 2
                    && (keyword.eq_ignore_ascii_case("ID")
                        || keyword.eq_ignore_ascii_case("AUTHORITY"))
                {
                    child = Some(i + 1);
                }
                word = i + 1;
            }
            ']' | ')' => {
                if depth == 2 {
                    if let Some(s) = child.take() {
                        let mut parts = wkt[s..i]
                            .split(',')
                            .map(|p| p.trim().trim_matches('"').to_string());
                        if let (Some(a), Some(c)) = (parts.next(), parts.next()) {
                            id = Some((a, c));
                        }
                    }
                }
                depth = depth.saturating_sub(1);
                word = i + 1;
            }
            ',' => word = i + 1,
            _ => {}
        }
    }
    (id, name)
}

/// An EPSG code given as a bare number, which only `crs_type` `"srid"` makes one.
fn srid(code: &str, crs_type: Option<&str>) -> Result<Coordinates, Error> {
    if crs_type == Some("srid") {
        authority_code("EPSG", code)
    } else {
        Err(unsupported(code))
    }
}

fn crs_string(s: &str, crs_type: Option<&str>) -> Result<Coordinates, Error> {
    let t = s.trim();
    if t.is_empty() {
        return Ok(Coordinates::Cartesian);
    }
    if t.starts_with('{') {
        if let Ok(json @ Json::Object(_)) = Json::parse(t) {
            return crs_coordinates(Some(&json), crs_type);
        }
    }
    if t.bytes().all(|b| b.is_ascii_digit()) {
        return srid(t, crs_type);
    }
    let upper = t.to_ascii_uppercase();
    if let Some(rest) = upper.strip_prefix("URN:OGC:DEF:CRS:") {
        // urn:ogc:def:crs:AUTHORITY:VERSION:CODE, the version often empty.
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() >= 2 {
            return authority_code(parts[0], parts[parts.len() - 1]);
        }
    }
    if let Some((a, c)) = t.split_once(':') {
        if !a.contains(['[', ' ']) && !c.contains(':') {
            return authority_code(a, c);
        }
    }
    if t.contains(['[', '(']) {
        return match wkt_root(t) {
            (Some((a, c)), _) => authority_code(&a, &c),
            (None, Some(name)) => Err(unsupported(name)),
            (None, None) => Err(unsupported(t)),
        };
    }
    Err(unsupported(t))
}

/// Resolves a CRS as GeoArrow extension metadata or GeoParquet column metadata holds it: a
/// PROJJSON object (by its `id`) or such an object as a JSON string, or a string that is an
/// `AUTHORITY:CODE`, an OGC URN, an EPSG code (digits, with `crs_type` `"srid"`) or WKT (by
/// the root's own `ID`). `None`, JSON null and the empty string are an unknown CRS
/// ([`Coordinates::Cartesian`]); callers apply their format's default for a missing one.
/// datashader-js's `crsCoordinates` follows the same rules.
pub fn crs_coordinates(crs: Option<&Json>, crs_type: Option<&str>) -> Result<Coordinates, Error> {
    match crs {
        None | Some(Json::Null) => Ok(Coordinates::Cartesian),
        Some(Json::String(s)) => crs_string(s, crs_type),
        Some(Json::Number(n)) => srid(&format!("{n}"), crs_type),
        Some(obj @ Json::Object(_)) => {
            let id = obj.get("id").or_else(|| {
                obj.get("ids")
                    .and_then(Json::as_array)
                    .and_then(|a| a.first())
            });
            if let Some(id) = id {
                let authority = id.get("authority").and_then(Json::as_str);
                let code = match id.get("code") {
                    Some(Json::String(s)) => Some(s.clone()),
                    Some(Json::Number(n)) => Some(format!("{n}")),
                    _ => None,
                };
                if let (Some(a), Some(c)) = (authority, code) {
                    return authority_code(a, &c);
                }
            }
            let name = obj
                .get("name")
                .and_then(Json::as_str)
                .unwrap_or("without an id");
            Err(unsupported(name))
        }
        Some(_) => Err(err("CRS must be a PROJJSON object or a string")),
    }
}

// ---------------------------------------------------------------------------
// Geometry types and metadata.
// ---------------------------------------------------------------------------

/// The geometry type of a column, which picks the glyph: points, lines or polygons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GeometryType {
    Point,
    LineString,
    Polygon,
    MultiPoint,
    MultiLineString,
    MultiPolygon,
}

impl GeometryType {
    /// `point`, `linestring`, ... as in the GeoArrow extension names.
    pub fn name(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::LineString => "linestring",
            Self::Polygon => "polygon",
            Self::MultiPoint => "multipoint",
            Self::MultiLineString => "multilinestring",
            Self::MultiPolygon => "multipolygon",
        }
    }

    /// Parses a GeoArrow name or a GeoParquet `geometry_types` entry (any case, a ` Z`, ` M`
    /// or ` ZM` suffix ignored).
    pub fn parse(name: &str) -> Option<Self> {
        let n = name.trim().to_ascii_lowercase();
        let n = n
            .strip_suffix(" zm")
            .or_else(|| n.strip_suffix(" z"))
            .or_else(|| n.strip_suffix(" m"))
            .unwrap_or(&n);
        Some(match n {
            "point" => Self::Point,
            "linestring" => Self::LineString,
            "polygon" => Self::Polygon,
            "multipoint" => Self::MultiPoint,
            "multilinestring" => Self::MultiLineString,
            "multipolygon" => Self::MultiPolygon,
            _ => return None,
        })
    }

    /// Offset levels of the GeoArrow layout, innermost first: 0 for points, 1 for
    /// linestrings and multipoints, 2 for polygons and multilinestrings, 3 for multipolygons.
    pub fn levels(self) -> usize {
        match self {
            Self::Point => 0,
            Self::LineString | Self::MultiPoint => 1,
            Self::Polygon | Self::MultiLineString => 2,
            Self::MultiPolygon => 3,
        }
    }

    fn family(self) -> u8 {
        match self {
            Self::Point | Self::MultiPoint => 0,
            Self::LineString | Self::MultiLineString => 1,
            Self::Polygon | Self::MultiPolygon => 2,
        }
    }

    fn is_multi(self) -> bool {
        matches!(
            self,
            Self::MultiPoint | Self::MultiLineString | Self::MultiPolygon
        )
    }

    fn multi(self) -> Self {
        match self.family() {
            0 => Self::MultiPoint,
            1 => Self::MultiLineString,
            _ => Self::MultiPolygon,
        }
    }

    fn wkb_name(self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::LineString => "LineString",
            Self::Polygon => "Polygon",
            Self::MultiPoint => "MultiPoint",
            Self::MultiLineString => "MultiLineString",
            Self::MultiPolygon => "MultiPolygon",
        }
    }

    /// The one type that holds every geometry of `types`: a single type, or its multi form
    /// when the column mixes them. `None` for no types; an error for several families.
    pub fn common(types: impl IntoIterator<Item = GeometryType>) -> Result<Option<Self>, Error> {
        let mut out: Option<GeometryType> = None;
        for t in types {
            out = Some(match out {
                None => t,
                Some(o) if o == t => o,
                Some(o) if o.family() == t.family() => o.multi(),
                Some(o) => {
                    return Err(err(format!(
                        "mixed geometry types: {} and {} in one column",
                        o.wkb_name(),
                        t.wkb_name()
                    )))
                }
            });
        }
        Ok(out)
    }
}

/// How a geometry column is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Well-known binary, one blob per row.
    Wkb,
    /// A native GeoArrow layout of this type.
    Native(GeometryType),
}

impl Encoding {
    /// Parses a GeoParquet `encoding` (`WKB`, `point`, ...) or a GeoArrow extension name
    /// (`geoarrow.wkb`, `geoarrow.point`, ...; `geoarrow.wkt` and box types are refused).
    pub fn parse(name: &str) -> Result<Self, Error> {
        let n = name.strip_prefix("geoarrow.").unwrap_or(name);
        if n.eq_ignore_ascii_case("wkb") {
            return Ok(Self::Wkb);
        }
        GeometryType::parse(n)
            .map(Self::Native)
            .ok_or_else(|| err(format!("unsupported geometry encoding {name:?}")))
    }
}

/// A GeoArrow extension type read from an Arrow field's `ARROW:extension:name` and
/// `ARROW:extension:metadata`.
#[derive(Clone, Debug, PartialEq)]
pub struct Extension {
    pub encoding: Encoding,
    /// The CRS resolved, or why it cannot be drawn. A missing CRS is unknown.
    pub coordinates: Result<Coordinates, Error>,
    /// `edges: "spherical"` in the metadata; edges are drawn straight in either case.
    pub spherical: bool,
}

/// The GeoArrow extension of a field, `None` if its extension name is not `geoarrow.*`.
pub fn extension(name: &str, metadata: Option<&str>) -> Result<Option<Extension>, Error> {
    if !name.starts_with("geoarrow.") {
        return Ok(None);
    }
    let encoding = Encoding::parse(name)?;
    let meta = match metadata.map(str::trim) {
        None | Some("") => Json::Object(Vec::new()),
        Some(m) => Json::parse(m)?,
    };
    let crs_type = meta.get("crs_type").and_then(Json::as_str);
    Ok(Some(Extension {
        encoding,
        coordinates: crs_coordinates(meta.get("crs"), crs_type),
        spherical: meta.get("edges").and_then(Json::as_str) == Some("spherical"),
    }))
}

/// The columns of a GeoParquet covering bbox struct, as dotted Parquet paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Covering {
    pub xmin: String,
    pub ymin: String,
    pub xmax: String,
    pub ymax: String,
}

/// One geometry column of GeoParquet `geo` metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct GeoColumn {
    pub name: String,
    pub encoding: Encoding,
    /// `geometry_types` as given (possibly empty: unknown).
    pub geometry_types: Vec<String>,
    /// The CRS resolved, or why it cannot be drawn. A missing CRS is OGC:CRS84.
    pub coordinates: Result<Coordinates, Error>,
    /// `[xmin, ymin, xmax, ymax]` of the whole column, if given.
    pub bbox: Option<[f64; 4]>,
    pub covering: Option<Covering>,
}

impl GeoColumn {
    /// The geometry type the column decodes to: the native encoding's, or for WKB the common
    /// type of `geometry_types` (`None` when they are not given).
    pub fn geometry_type(&self) -> Result<Option<GeometryType>, Error> {
        match self.encoding {
            Encoding::Native(t) => Ok(Some(t)),
            Encoding::Wkb => {
                let mut types = Vec::new();
                for t in &self.geometry_types {
                    match GeometryType::parse(t) {
                        Some(g) => types.push(g),
                        None => {
                            return Err(err(format!(
                                "unsupported geometry type {t:?} in GeoParquet metadata"
                            )))
                        }
                    }
                }
                GeometryType::common(types)
            }
        }
    }
}

/// GeoParquet file metadata (the `geo` key of the footer).
#[derive(Clone, Debug, PartialEq)]
pub struct GeoMetadata {
    pub version: String,
    pub primary_column: String,
    pub columns: Vec<GeoColumn>,
}

impl GeoMetadata {
    /// Parses the JSON of the `geo` key.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let root = Json::parse(text)?;
        let bad = |what: &str| err(format!("invalid GeoParquet metadata: {what}"));
        let primary = root
            .get("primary_column")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("no primary_column"))?;
        let Some(Json::Object(cols)) = root.get("columns") else {
            return Err(bad("no columns"));
        };
        let mut columns = Vec::with_capacity(cols.len());
        for (name, c) in cols {
            let encoding = c
                .get("encoding")
                .and_then(Json::as_str)
                .ok_or_else(|| bad("a column without an encoding"))?;
            let geometry_types = c
                .get("geometry_types")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect();
            let coordinates = match c.get("crs") {
                None => Ok(Coordinates::LngLat),
                crs => crs_coordinates(crs, None),
            };
            let bbox = c.get("bbox").and_then(Json::as_array).and_then(|b| {
                let v: Vec<f64> = b.iter().filter_map(Json::as_f64).collect();
                // 3D boxes are [xmin, ymin, zmin, xmax, ymax, zmax].
                match v.len() {
                    4 => Some([v[0], v[1], v[2], v[3]]),
                    6 => Some([v[0], v[1], v[3], v[4]]),
                    _ => None,
                }
            });
            let covering = c
                .get("covering")
                .and_then(|cv| cv.get("bbox"))
                .and_then(|b| {
                    let path = |k: &str| {
                        let parts: Vec<&str> = b
                            .get(k)?
                            .as_array()?
                            .iter()
                            .map(Json::as_str)
                            .collect::<Option<_>>()?;
                        Some(parts.join("."))
                    };
                    Some(Covering {
                        xmin: path("xmin")?,
                        ymin: path("ymin")?,
                        xmax: path("xmax")?,
                        ymax: path("ymax")?,
                    })
                });
            columns.push(GeoColumn {
                name: name.clone(),
                encoding: Encoding::parse(encoding)?,
                geometry_types,
                coordinates,
                bbox,
                covering,
            });
        }
        if !columns.iter().any(|c| c.name == primary) {
            return Err(bad("primary_column is not among the columns"));
        }
        Ok(Self {
            version: root
                .get("version")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string(),
            primary_column: primary.to_string(),
            columns,
        })
    }

    /// The metadata of a column; the primary column for `None`.
    pub fn column(&self, name: Option<&str>) -> Option<&GeoColumn> {
        let name = name.unwrap_or(&self.primary_column);
        self.columns.iter().find(|c| c.name == name)
    }
}

// ---------------------------------------------------------------------------
// Owned buffers and WKB.
// ---------------------------------------------------------------------------

/// Decoded geometry in the GeoArrow layout the glyphs read: separate `x` and `y`, offsets
/// innermost first ([`GeometryType::levels`] of them; for polygons the rings, then the
/// polygons, then the multipolygons). Points have one vertex per row, NaN for an empty or
/// missing one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeoBuffers {
    pub geometry_type: Option<GeometryType>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub offsets: Vec<Vec<i64>>,
    /// Rows that are not null, `None` when none is.
    pub valid: Option<Vec<bool>>,
}

impl GeoBuffers {
    /// The type, points for a column with no geometry at all.
    pub fn kind(&self) -> GeometryType {
        self.geometry_type.unwrap_or(GeometryType::Point)
    }

    /// The glyph over these buffers.
    pub fn glyph(&self) -> Result<Geometry<'_, f64>, Error> {
        let offsets: Vec<Offsets<'_>> = self.offsets.iter().map(|o| Offsets::I64(o)).collect();
        Geometry::new(self.kind(), Vertices::separate(&self.x, &self.y)?, &offsets)
    }
}

/// GeoArrow offsets, borrowed from the input when they can be.
#[derive(Clone, Debug, PartialEq)]
pub enum OffsetBuffer<'a> {
    I32(Cow<'a, [i32]>),
    I64(Cow<'a, [i64]>),
}

impl OffsetBuffer<'_> {
    pub fn as_offsets(&self) -> Offsets<'_> {
        match self {
            OffsetBuffer::I32(v) => Offsets::I32(v),
            OffsetBuffer::I64(v) => Offsets::I64(v),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            OffsetBuffer::I32(v) => v.len(),
            OffsetBuffer::I64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_borrowed(&self) -> bool {
        matches!(
            self,
            OffsetBuffer::I32(Cow::Borrowed(_)) | OffsetBuffer::I64(Cow::Borrowed(_))
        )
    }
}

/// A geometry column read from Arrow or Parquet: native GeoArrow buffers borrowed from the
/// input where they are aligned and in one piece, or copied (several batches, WKB).
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryColumn<'a> {
    pub geometry_type: GeometryType,
    pub coordinates: Coordinates,
    /// Separate x, or interleaved xy pairs when `interleaved`.
    pub x: Cow<'a, [f64]>,
    /// Separate y; empty when `interleaved`.
    pub y: Cow<'a, [f64]>,
    pub interleaved: bool,
    /// Innermost first, [`GeometryType::levels`] of them.
    pub offsets: Vec<OffsetBuffer<'a>>,
    /// Rows that are not null, `None` when none is. A null row's offsets may span vertices
    /// (Arrow does not require them empty), so aggregate with it as a selection.
    pub valid: Option<Vec<bool>>,
}

impl<'a> GeometryColumn<'a> {
    /// Buffers decoded from WKB.
    pub fn from_buffers(b: GeoBuffers, coordinates: Coordinates) -> Self {
        Self {
            geometry_type: b.kind(),
            coordinates,
            x: Cow::Owned(b.x),
            y: Cow::Owned(b.y),
            interleaved: false,
            offsets: b
                .offsets
                .into_iter()
                .map(|o| OffsetBuffer::I64(Cow::Owned(o)))
                .collect(),
            valid: b.valid,
        }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        match self.offsets.last() {
            Some(o) => o.len().saturating_sub(1),
            None if self.interleaved => self.x.len() / 2,
            None => self.x.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn vertices(&self) -> Result<Vertices<'_, f64>, Error> {
        if self.interleaved {
            Vertices::interleaved(&self.x)
        } else {
            Vertices::separate(&self.x, &self.y)
        }
    }

    /// The glyph over the buffers, in the column's own coordinates.
    pub fn glyph(&self) -> Result<Geometry<'_, f64>, Error> {
        let offsets: Vec<Offsets<'_>> = self.offsets.iter().map(|o| o.as_offsets()).collect();
        Geometry::new(self.geometry_type, self.vertices()?, &offsets)
    }
}

#[derive(Clone, Copy)]
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    le: bool,
}

fn truncated() -> Error {
    err("truncated WKB")
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8, Error> {
        let v = *self.b.get(self.at).ok_or_else(truncated)?;
        self.at += 1;
        Ok(v)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        let s: [u8; 4] = self
            .b
            .get(self.at..self.at + 4)
            .ok_or_else(truncated)?
            .try_into()
            .unwrap();
        self.at += 4;
        Ok(if self.le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    }

    fn f64(&mut self) -> Result<f64, Error> {
        let s: [u8; 8] = self
            .b
            .get(self.at..self.at + 8)
            .ok_or_else(truncated)?
            .try_into()
            .unwrap();
        self.at += 8;
        Ok(if self.le {
            f64::from_le_bytes(s)
        } else {
            f64::from_be_bytes(s)
        })
    }

    /// Reads a geometry header: byte order, type and dimensions (EWKB flags and ISO codes),
    /// skipping an EWKB SRID. Returns the type and the number of ordinates per vertex.
    fn header(&mut self) -> Result<(GeometryType, usize), Error> {
        self.le = match self.u8()? {
            0 => false,
            1 => true,
            b => return Err(err(format!("invalid WKB byte order {b}"))),
        };
        let t = self.u32()?;
        let (z, m, srid) = (
            t & 0x8000_0000 != 0,
            t & 0x4000_0000 != 0,
            t & 0x2000_0000 != 0,
        );
        let base = t & 0x0FFF_FFFF;
        let (iso, code) = (base / 1000, base % 1000);
        if srid {
            self.u32()?;
        }
        let dims =
            2 + usize::from(z || iso == 1 || iso == 3) + usize::from(m || iso == 2 || iso == 3);
        let kind = match (iso <= 3, code) {
            (true, 1) => GeometryType::Point,
            (true, 2) => GeometryType::LineString,
            (true, 3) => GeometryType::Polygon,
            (true, 4) => GeometryType::MultiPoint,
            (true, 5) => GeometryType::MultiLineString,
            (true, 6) => GeometryType::MultiPolygon,
            _ => return Err(err(format!("unsupported WKB geometry type {t}"))),
        };
        Ok((kind, dims))
    }

    fn count(&mut self, min_bytes: usize) -> Result<usize, Error> {
        let n = self.u32()? as usize;
        // A count larger than the bytes left could hold is truncated, not an allocation.
        if n.saturating_mul(min_bytes) > self.b.len() - self.at {
            return Err(truncated());
        }
        Ok(n)
    }
}

struct Sink {
    x: Vec<f64>,
    y: Vec<f64>,
    // Innermost first, each starting with 0.
    offsets: Vec<Vec<i64>>,
}

impl Sink {
    fn vertex(&mut self, r: &mut Reader<'_>, dims: usize) -> Result<(), Error> {
        let (x, y) = (r.f64()?, r.f64()?);
        for _ in 2..dims {
            r.f64()?;
        }
        self.x.push(x);
        self.y.push(y);
        Ok(())
    }

    fn close(&mut self, level: usize) {
        let n = if level == 0 {
            self.x.len()
        } else {
            self.offsets[level - 1].len() - 1
        };
        self.offsets[level].push(n as i64);
    }

    fn line(&mut self, r: &mut Reader<'_>, dims: usize, level: usize) -> Result<(), Error> {
        let n = r.count(8 * dims)?;
        for _ in 0..n {
            self.vertex(r, dims)?;
        }
        self.close(level);
        Ok(())
    }

    fn polygon(&mut self, r: &mut Reader<'_>, dims: usize, level: usize) -> Result<(), Error> {
        let rings = r.count(4)?;
        for _ in 0..rings {
            self.line(r, dims, level)?;
        }
        self.close(level + 1);
        Ok(())
    }

    /// One row into a column of `kind` (the common type, so single geometries of a multi
    /// column become one-part multis).
    fn row(&mut self, blob: &[u8], kind: GeometryType) -> Result<(), Error> {
        let mut r = Reader {
            b: blob,
            at: 0,
            le: true,
        };
        let (t, dims) = r.header()?;
        match t {
            GeometryType::Point => {
                let (x, y) = (r.f64()?, r.f64()?);
                for _ in 2..dims {
                    r.f64()?;
                }
                let empty = x.is_nan() && y.is_nan();
                if kind == GeometryType::Point || !empty {
                    self.x.push(x);
                    self.y.push(y);
                }
            }
            // An empty linestring or polygon in a multi column is an empty multi (no part),
            // as an empty point in a multipoint column is.
            GeometryType::LineString | GeometryType::Polygon
                if kind.is_multi() && Reader { at: r.at, ..r }.u32()? == 0 => {}
            GeometryType::LineString => self.line(&mut r, dims, 0)?,
            GeometryType::Polygon => self.polygon(&mut r, dims, 0)?,
            multi => {
                let parts = r.count(5)?;
                let single = match multi {
                    GeometryType::MultiPoint => GeometryType::Point,
                    GeometryType::MultiLineString => GeometryType::LineString,
                    _ => GeometryType::Polygon,
                };
                for _ in 0..parts {
                    let mut p = Reader { at: r.at, ..r };
                    let (pt, pdims) = p.header()?;
                    if pt != single {
                        return Err(err(format!(
                            "unsupported WKB geometry type {} inside a {}",
                            pt.wkb_name(),
                            multi.wkb_name()
                        )));
                    }
                    match single {
                        GeometryType::Point => {
                            let (x, y) = (p.f64()?, p.f64()?);
                            for _ in 2..pdims {
                                p.f64()?;
                            }
                            if !(x.is_nan() && y.is_nan()) {
                                self.x.push(x);
                                self.y.push(y);
                            }
                        }
                        GeometryType::LineString => self.line(&mut p, pdims, 0)?,
                        _ => self.polygon(&mut p, pdims, 0)?,
                    }
                    r.at = p.at;
                }
            }
        }
        // A LineString or Polygon row is the line or polygon just closed; a multi column's
        // row closes its outer level.
        if kind.is_multi() {
            self.close(kind.levels() - 1);
        }
        Ok(())
    }

    fn empty_row(&mut self, kind: GeometryType) {
        if kind == GeometryType::Point {
            self.x.push(f64::NAN);
            self.y.push(f64::NAN);
        } else {
            self.close(kind.levels() - 1);
        }
    }
}

/// The geometry type of one WKB blob, without decoding its coordinates.
pub fn wkb_type(blob: &[u8]) -> Result<GeometryType, Error> {
    let mut r = Reader {
        b: blob,
        at: 0,
        le: true,
    };
    r.header().map(|(t, _)| t)
}

/// Decodes `n` WKB rows (`blob(i)`, `None` for a missing row) into one [`GeoBuffers`] of
/// their common type ([`GeometryType::common`]; points for no geometries). Both byte orders,
/// ISO and EWKB Z/M/ZM (the extra ordinates dropped) and EWKB SRIDs are read. An empty point
/// is NaN in a point column and no vertex in a multipoint one; a missing row is an empty
/// geometry, marked in `valid`.
pub fn decode_wkb<'a>(
    n: usize,
    blob: impl Fn(usize) -> Option<&'a [u8]> + Sync,
    parallel: bool,
) -> Result<GeoBuffers, Error> {
    decode_wkb_as(n, blob, parallel, None)
}

/// [`decode_wkb`] into at least `column_type`, the type of the whole column (from GeoParquet
/// metadata, say), so that a batch of only nulls, or only the single type of a column that
/// mixes single and multi types, decodes as the rest of the column does.
pub fn decode_wkb_as<'a>(
    n: usize,
    blob: impl Fn(usize) -> Option<&'a [u8]> + Sync,
    parallel: bool,
    column_type: Option<GeometryType>,
) -> Result<GeoBuffers, Error> {
    let mut types = [false; 6];
    let mut nulls = false;
    for i in 0..n {
        match blob(i) {
            None => nulls = true,
            Some(b) => types[wkb_type(b)? as usize] = true,
        }
    }
    let all = [
        GeometryType::Point,
        GeometryType::LineString,
        GeometryType::Polygon,
        GeometryType::MultiPoint,
        GeometryType::MultiLineString,
        GeometryType::MultiPolygon,
    ];
    let geometry_type = GeometryType::common(
        column_type
            .into_iter()
            .chain(all.into_iter().filter(|&t| types[t as usize])),
    )?;
    let kind = geometry_type.unwrap_or(GeometryType::Point);
    let valid = nulls.then(|| (0..n).map(|i| blob(i).is_some()).collect());
    if kind == GeometryType::Point {
        let (x, y) = decode_points(n, &blob, parallel)?;
        return Ok(GeoBuffers {
            geometry_type,
            x,
            y,
            offsets: Vec::new(),
            valid,
        });
    }
    let mut sink = Sink {
        x: Vec::new(),
        y: Vec::new(),
        offsets: vec![vec![0]; kind.levels()],
    };
    for i in 0..n {
        match blob(i) {
            None => sink.empty_row(kind),
            Some(b) => sink.row(b, kind)?,
        }
    }
    Ok(GeoBuffers {
        geometry_type,
        x: sink.x,
        y: sink.y,
        offsets: sink.offsets,
        valid,
    })
}

fn decode_points<'a>(
    n: usize,
    blob: &(impl Fn(usize) -> Option<&'a [u8]> + Sync),
    parallel: bool,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let mut x = vec![f64::NAN; n];
    let mut y = vec![f64::NAN; n];
    let fill = |start: usize, xs: &mut [f64], ys: &mut [f64]| -> Result<(), Error> {
        for (k, (xo, yo)) in xs.iter_mut().zip(ys.iter_mut()).enumerate() {
            if let Some(b) = blob(start + k) {
                let mut r = Reader { b, at: 0, le: true };
                let (_, dims) = r.header()?;
                *xo = r.f64()?;
                *yo = r.f64()?;
                for _ in 2..dims {
                    r.f64()?;
                }
            }
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    if parallel && n > 1 << 16 {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 14;
        return x
            .par_chunks_mut(CHUNK)
            .zip(y.par_chunks_mut(CHUNK))
            .enumerate()
            .try_for_each(|(c, (xs, ys))| fill(c * CHUNK, xs, ys))
            .map(|_| (x, y));
    }
    let _ = parallel;
    fill(0, &mut x, &mut y)?;
    Ok((x, y))
}

// ---------------------------------------------------------------------------
// The glyph of a geometry column.
// ---------------------------------------------------------------------------

/// Points, lines or polygons by geometry type, over borrowed GeoArrow buffers. Use with
/// [crate::glyph::aggregate] or [crate::glyph::count_cat]; rows are geometries.
pub enum Geometry<'a, T> {
    Points(MultiPoints<'a, T>),
    Lines(Lines<'a, T>),
    Polygons(Polygons<'a, T>),
}

impl<'a, T: Float> Geometry<'a, T> {
    /// `offsets` innermost first, [`GeometryType::levels`] of them.
    pub fn new(
        kind: GeometryType,
        vertices: Vertices<'a, T>,
        offsets: &[Offsets<'a>],
    ) -> Result<Self, Error> {
        if offsets.len() != kind.levels() {
            return Err(err(format!(
                "{} geometry needs {} offset levels, got {}",
                kind.name(),
                kind.levels(),
                offsets.len()
            )));
        }
        Ok(match (kind, offsets) {
            (GeometryType::Point, []) => Self::Points(MultiPoints::points(vertices)),
            (GeometryType::MultiPoint, &[o]) => Self::Points(MultiPoints::multi(vertices, o)?),
            (GeometryType::LineString, &[o]) => Self::Lines(Lines::geometry(vertices, o, None)?),
            (GeometryType::MultiLineString, &[o, p]) => {
                Self::Lines(Lines::geometry(vertices, o, Some(p))?)
            }
            (GeometryType::Polygon, &[r, p]) => Self::Polygons(Polygons::new(vertices, r, p)?),
            (GeometryType::MultiPolygon, &[r, p, m]) => {
                Self::Polygons(Polygons::multi(vertices, r, p, m)?)
            }
            _ => unreachable!("levels checked above"),
        })
    }
}

impl<T: Float> Glyph for Geometry<'_, T> {
    fn rows(&self) -> usize {
        match self {
            Self::Points(g) => g.rows(),
            Self::Lines(g) => g.rows(),
            Self::Polygons(g) => g.rows(),
        }
    }

    fn work(&self) -> usize {
        match self {
            Self::Points(g) => g.work(),
            Self::Lines(g) => g.work(),
            Self::Polygons(g) => g.work(),
        }
    }

    fn draw(&self, canvas: &Canvas, rows: Range<usize>, emit: impl FnMut(usize, usize)) {
        match self {
            Self::Points(g) => g.draw(canvas, rows, emit),
            Self::Lines(g) => g.draw(canvas, rows, emit),
            Self::Polygons(g) => g.draw(canvas, rows, emit),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_values() {
        let v = Json::parse(r#" {"a": [1, -2.5e3, true, null], "b\u00e9": "x\"\n\ud83d\ude00"} "#)
            .unwrap();
        assert_eq!(
            v.get("a").unwrap().as_array().unwrap()[1].as_f64(),
            Some(-2500.0)
        );
        assert_eq!(v.get("bé").unwrap().as_str(), Some("x\"\n\u{1F600}"));
        for bad in ["", "{", "[1,]", "{\"a\" 1}", "nul", "1 2", "\"\\x\""] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert!(Json::parse(&deep).is_err());
    }

    #[test]
    fn geo_metadata() {
        let m = GeoMetadata::parse(
            r#"{"version": "1.1.0", "primary_column": "geom", "columns": {
                "geom": {"encoding": "WKB", "geometry_types": ["Polygon", "MultiPolygon Z"],
                         "bbox": [0, 1, 2, 3],
                         "covering": {"bbox": {"xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"],
                                               "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"]}}},
                "pts": {"encoding": "point", "geometry_types": [], "crs": null}}}"#,
        )
        .unwrap();
        let g = m.column(None).unwrap();
        assert_eq!(g.geometry_type(), Ok(Some(GeometryType::MultiPolygon)));
        assert_eq!(g.coordinates, Ok(Coordinates::LngLat));
        assert_eq!(g.bbox, Some([0.0, 1.0, 2.0, 3.0]));
        assert_eq!(g.covering.as_ref().unwrap().ymax, "bbox.ymax");
        let p = m.column(Some("pts")).unwrap();
        assert_eq!(p.encoding, Encoding::Native(GeometryType::Point));
        assert_eq!(p.coordinates, Ok(Coordinates::Cartesian));
        assert!(GeoMetadata::parse(r#"{"primary_column": "g", "columns": {}}"#).is_err());
    }

    #[test]
    fn extension_names() {
        let e = extension("geoarrow.multipolygon", Some(r#"{"crs": "EPSG:3857"}"#))
            .unwrap()
            .unwrap();
        assert_eq!(e.encoding, Encoding::Native(GeometryType::MultiPolygon));
        assert_eq!(e.coordinates, Ok(Coordinates::Mercator));
        assert_eq!(extension("arrow.uuid", None), Ok(None));
        assert!(extension("geoarrow.wkt", None).is_err());
    }

    #[test]
    fn multilinestrings_draw_each_part() {
        use crate::glyph::aggregate;
        use crate::{Options, Reduction};
        let x = [0.1, 0.9, 0.1, 0.9, 0.5, 0.5];
        let y = [0.1, 0.9, 0.9, 0.1, 0.0, 1.0];
        let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 8, 8).unwrap();
        let v = Vertices::separate(&x[..], &y[..]).unwrap();
        // Two rows: an X of two lines, and one vertical line.
        let lines = [0i64, 2, 4, 6];
        let multi = Geometry::new(
            GeometryType::MultiLineString,
            v,
            &[Offsets::I64(&lines), Offsets::I64(&[0, 2, 3])],
        )
        .unwrap();
        assert_eq!(multi.rows(), 2);
        let single = Geometry::new(GeometryType::LineString, v, &[Offsets::I64(&lines)]).unwrap();
        let o = Options::default();
        let a = aggregate::<f64>(&multi, Reduction::Count, None, &canvas, &o, None).unwrap();
        let b = aggregate::<f64>(&single, Reduction::Count, None, &canvas, &o, None).unwrap();
        assert_eq!(a.data, b.data);
        let vals = [1.0, 10.0];
        let s = aggregate(&multi, Reduction::Sum, Some(&vals[..]), &canvas, &o, None).unwrap();
        let sums = s.data.as_f64().unwrap();
        // The diagonal cells hold the first row, the vertical line's the second.
        assert_eq!(sums[0], 1.0);
        assert_eq!(sums[7 * 8 + 4], 10.0);
        assert!(Geometry::new(GeometryType::Polygon, v, &[Offsets::I64(&lines)]).is_err());
    }
}
