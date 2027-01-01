//! Polygon readers for selection. All rings share the lasso's even-odd fill.

use super::Polygon;
use crate::Error;

fn invalid() -> Error {
    Error::InvalidQuery("expected a Polygon or MultiPolygon with finite coordinates".into())
}

/// Interleaved XY vertices and vertex offsets, for hosts that need to translate
/// the vertices before indexing them or send them to a GPU.
#[derive(Default, Debug)]
pub struct PolygonRings {
    pub coords: Vec<f64>,
    pub ring_offsets: Vec<u32>,
}

impl PolygonRings {
    fn point(&mut self, x: f64, y: f64) -> Result<(), Error> {
        if !x.is_finite() || !y.is_finite() {
            return Err(invalid());
        }
        self.coords.extend([x, y]);
        Ok(())
    }

    fn end_ring(&mut self) -> Result<(), Error> {
        if self.ring_offsets.is_empty() {
            self.ring_offsets.push(0);
        }
        let end = u32::try_from(self.coords.len() / 2).map_err(|_| invalid())?;
        if end - self.ring_offsets.last().unwrap() < 3 {
            return Err(invalid());
        }
        self.ring_offsets.push(end);
        Ok(())
    }

    pub fn polygon(&self) -> Result<Polygon, Error> {
        Polygon::from_interleaved(&self.coords, &self.ring_offsets)
    }

    /// GeoJSON geometry, Feature or FeatureCollection. Properties are ignored.
    pub fn from_geojson(text: &str) -> Result<Self, Error> {
        let mut parser = Json { text, pos: 0 };
        let root = parser.value(0)?;
        parser.space();
        if parser.pos != text.len() {
            return Err(syntax());
        }
        let mut rings = Self::default();
        match root.get("type").and_then(Value::str) {
            Some("FeatureCollection") => {
                for feature in root.get("features").ok_or_else(invalid)?.array()? {
                    if feature.get("type").and_then(Value::str) != Some("Feature") {
                        return Err(invalid());
                    }
                    rings.geometry(feature.get("geometry"))?;
                }
            }
            Some("Feature") => rings.geometry(root.get("geometry"))?,
            _ => rings.geometry(Some(&root))?,
        }
        Ok(rings)
    }

    fn geometry(&mut self, value: Option<&Value>) -> Result<(), Error> {
        let value = value.ok_or_else(invalid)?;
        let coords = value.get("coordinates").ok_or_else(invalid)?;
        let polygons = match value.get("type").and_then(Value::str) {
            Some("Polygon") => std::slice::from_ref(coords),
            Some("MultiPolygon") => coords.array()?,
            _ => return Err(invalid()),
        };
        for polygon in polygons {
            for ring in polygon.array()? {
                for point in ring.array()? {
                    match point.array()? {
                        [x, y, ..] => self.point(x.number()?, y.number()?)?,
                        _ => return Err(invalid()),
                    }
                }
                self.end_ring()?;
            }
        }
        Ok(())
    }

    /// WKB in either byte order, including ISO and EWKB Z/M ordinates and EWKB SRIDs.
    pub fn from_wkb(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = Wkb {
            bytes,
            little: false,
        };
        let mut rings = Self::default();
        let (kind, extra) = input.header()?;
        match kind {
            3 => input.polygon(extra, &mut rings)?,
            6 => {
                for _ in 0..input.uint()? {
                    let (kind, extra) = input.header()?;
                    if kind != 3 {
                        return Err(invalid());
                    }
                    input.polygon(extra, &mut rings)?;
                }
            }
            _ => return Err(invalid()),
        }
        if !input.bytes.is_empty() {
            return Err(invalid());
        }
        Ok(rings)
    }

    /// WKT Polygon or MultiPolygon, with optional Z, M or ZM ordinates.
    pub fn from_wkt(text: &str) -> Result<Self, Error> {
        let mut input = Wkt(text);
        let multi = input.take("MULTIPOLYGON");
        if !multi {
            input.expect("POLYGON")?;
        }
        let extra = if input.take("ZM") {
            2
        } else {
            usize::from(input.take("Z") || input.take("M"))
        };
        let mut rings = Self::default();
        if !input.take("EMPTY") {
            if multi {
                input.expect("(")?;
            }
            loop {
                input.polygon(extra, &mut rings)?;
                if !multi || !input.take(",") {
                    break;
                }
            }
            if multi {
                input.expect(")")?;
            }
        }
        if !input.0.trim().is_empty() {
            return Err(invalid());
        }
        Ok(rings)
    }
}

impl Polygon {
    pub fn from_geojson(text: &str) -> Result<Self, Error> {
        PolygonRings::from_geojson(text)?.polygon()
    }

    pub fn from_wkb(bytes: &[u8]) -> Result<Self, Error> {
        PolygonRings::from_wkb(bytes)?.polygon()
    }

    pub fn from_wkt(text: &str) -> Result<Self, Error> {
        PolygonRings::from_wkt(text)?.polygon()
    }
}

fn syntax() -> Error {
    Error::InvalidQuery("invalid JSON".into())
}

/// A parsed JSON value. Strings keep their escapes: GeoJSON's type names have none, and
/// other strings are only skipped.
enum Value<'a> {
    Null,
    Bool,
    Number(f64),
    String(&'a str),
    Array(Vec<Value<'a>>),
    Object(Vec<(&'a str, Value<'a>)>),
}

impl<'a> Value<'a> {
    /// The last value of `key`, as Python's json module and JavaScript keep duplicates.
    fn get(&self, key: &str) -> Option<&Value<'a>> {
        match self {
            Self::Object(members) => members
                .iter()
                .rev()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    fn str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    fn array(&self) -> Result<&[Value<'a>], Error> {
        match self {
            Self::Array(items) => Ok(items),
            _ => Err(invalid()),
        }
    }

    fn number(&self) -> Result<f64, Error> {
        match self {
            Self::Number(v) => Ok(*v),
            _ => Err(invalid()),
        }
    }
}

const MAX_JSON_DEPTH: usize = 64;

struct Json<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Json<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        self.space();
        let found = self.peek() == Some(byte);
        self.pos += usize::from(found);
        found
    }

    fn expect(&mut self, byte: u8) -> Result<(), Error> {
        if self.eat(byte) {
            Ok(())
        } else {
            Err(syntax())
        }
    }

    fn literal(&mut self, word: &str, value: Value<'a>) -> Result<Value<'a>, Error> {
        if self.text[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err(syntax())
        }
    }

    fn string(&mut self) -> Result<&'a str, Error> {
        self.expect(b'"')?;
        let start = self.pos;
        loop {
            // Only ever stops on an ASCII quote, so the slice is on char boundaries.
            match self.peek().ok_or_else(syntax)? {
                b'"' => break,
                b'\\' => self.pos += 2,
                0..0x20 => return Err(syntax()),
                _ => self.pos += 1,
            }
        }
        let s = &self.text[start..self.pos];
        self.pos += 1;
        Ok(s)
    }

    fn value(&mut self, depth: usize) -> Result<Value<'a>, Error> {
        if depth > MAX_JSON_DEPTH {
            return Err(syntax());
        }
        self.space();
        match self.peek().ok_or_else(syntax)? {
            b'{' => {
                self.pos += 1;
                let mut members = Vec::new();
                if self.eat(b'}') {
                    return Ok(Value::Object(members));
                }
                loop {
                    let key = self.string()?;
                    self.expect(b':')?;
                    members.push((key, self.value(depth + 1)?));
                    if !self.eat(b',') {
                        self.expect(b'}')?;
                        return Ok(Value::Object(members));
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.eat(b']') {
                    return Ok(Value::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    if !self.eat(b',') {
                        self.expect(b']')?;
                        return Ok(Value::Array(items));
                    }
                }
            }
            b'"' => Ok(Value::String(self.string()?)),
            b't' => self.literal("true", Value::Bool),
            b'f' => self.literal("false", Value::Bool),
            b'n' => self.literal("null", Value::Null),
            _ => {
                let start = self.pos;
                while matches!(
                    self.peek(),
                    Some(b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E')
                ) {
                    self.pos += 1;
                }
                self.text[start..self.pos]
                    .parse()
                    .map(Value::Number)
                    .map_err(|_| syntax())
            }
        }
    }
}

struct Wkb<'a> {
    bytes: &'a [u8],
    little: bool,
}

impl Wkb<'_> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let (word, rest) = self.bytes.split_first_chunk::<N>().ok_or_else(invalid)?;
        self.bytes = rest;
        let mut word = *word;
        if !self.little {
            word.reverse();
        }
        Ok(word)
    }

    fn uint(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    fn header(&mut self) -> Result<(u32, u32), Error> {
        self.little = match self.read()? {
            [0] => false,
            [1] => true,
            _ => return Err(invalid()),
        };
        let tag = self.uint()?;
        if tag & 0x2000_0000 != 0 {
            self.uint()?;
        }
        let kind = tag & 0x1fff_ffff;
        let extra = match kind / 1000 {
            0 => (tag >> 30).count_ones(),
            1 | 2 => 1,
            3 => 2,
            _ => return Err(invalid()),
        };
        Ok((kind % 1000, extra))
    }

    fn polygon(&mut self, extra: u32, rings: &mut PolygonRings) -> Result<(), Error> {
        // Never reserve or multiply by a count from the input.
        for _ in 0..self.uint()? {
            for _ in 0..self.uint()? {
                rings.point(
                    f64::from_le_bytes(self.read()?),
                    f64::from_le_bytes(self.read()?),
                )?;
                for _ in 0..extra {
                    self.read::<8>()?;
                }
            }
            rings.end_ring()?;
        }
        Ok(())
    }
}

struct Wkt<'a>(&'a str);

impl Wkt<'_> {
    fn take(&mut self, token: &str) -> bool {
        let text = self.0.trim_start();
        if text
            .get(..token.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(token))
        {
            self.0 = &text[token.len()..];
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), Error> {
        if self.take(token) {
            Ok(())
        } else {
            Err(invalid())
        }
    }

    fn number(&mut self) -> Result<f64, Error> {
        let text = self.0.trim_start();
        let end = text
            .find(|c: char| c.is_whitespace() || c == ',' || c == ')')
            .unwrap_or(text.len());
        self.0 = &text[end..];
        text[..end].parse().map_err(|_| invalid())
    }

    fn polygon(&mut self, extra: usize, rings: &mut PolygonRings) -> Result<(), Error> {
        self.expect("(")?;
        loop {
            self.expect("(")?;
            loop {
                rings.point(self.number()?, self.number()?)?;
                for _ in 0..extra {
                    self.number()?;
                }
                if !self.take(",") {
                    break;
                }
            }
            self.expect(")")?;
            rings.end_ring()?;
            if !self.take(",") {
                break;
            }
        }
        self.expect(")")
    }
}
