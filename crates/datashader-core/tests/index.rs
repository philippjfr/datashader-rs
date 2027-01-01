//! GridIndex queries against brute-force scans.

use datashader_core::index::{words_for, Circle, Polygon, Rect, Region};
use datashader_core::{Error, Float, GridIndex, Projection};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn uniform(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    (0..n)
        .map(|_| (r.range(-1.0, 1.0), r.range(-0.5, 0.5)))
        .unzip()
}

/// Gaussian blobs of very different sizes and densities, like an embedding.
fn clustered(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    let centers: Vec<(f64, f64, f64)> = (0..12)
        .map(|_| {
            (
                r.range(-10.0, 10.0),
                r.range(-10.0, 10.0),
                r.range(0.01, 1.5),
            )
        })
        .collect();
    (0..n)
        .map(|_| {
            let (cx, cy, s) = centers[(r.next() % 12) as usize];
            (cx + s * r.normal(), cy + s * r.normal())
        })
        .unzip()
}

/// A lasso: a noisy loop around `(cx, cy)`, self-intersecting when `wild`.
fn lasso(r: &mut Rng, cx: f64, cy: f64, rad: f64, nv: usize, wild: bool) -> Vec<[f64; 2]> {
    (0..nv)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / nv as f64;
            let rr = if wild {
                rad * r.range(0.1, 1.5)
            } else {
                rad * (1.0 + 0.3 * (5.0 * t).sin() + 0.05 * r.normal())
            };
            [cx + rr * t.cos(), cy + rr * t.sin()]
        })
        .collect()
}

fn scan<R: Region + ?Sized, T: Float>(x: &[T], y: &[T], region: &R) -> (Vec<u64>, usize) {
    let mut w = vec![0u64; words_for(x.len())];
    let c = GridIndex::select_scan(x, y, region, &mut w).unwrap();
    (w, c)
}

fn check<R: Region + ?Sized, T: Float>(index: &GridIndex, x: &[T], y: &[T], region: &R) -> usize {
    let mut w = vec![0u64; words_for(x.len())];
    let c = index.select(x, y, region, &mut w).unwrap();
    let (ws, cs) = scan(x, y, region);
    assert_eq!(c, cs);
    assert_eq!(w, ws);
    assert_eq!(index.count(x, y, region, None).unwrap(), c);
    let mut rows = index.rows(x, y, region).unwrap();
    rows.sort_unstable();
    let set: Vec<u32> = (0..x.len() as u32)
        .filter(|&i| ws[(i >> 6) as usize] >> (i & 63) & 1 == 1)
        .collect();
    assert_eq!(rows, set);
    assert_eq!(index.count(x, y, region, Some(c)).unwrap(), c);
    if c > 0 {
        let over = index.count(x, y, region, Some(c / 2)).unwrap();
        assert!(
            over > c / 2 && over <= c,
            "count with limit {} gave {over} of {c}",
            c / 2
        );
    }
    c
}

fn knn_scan<T: Float>(x: &[T], y: &[T], px: f64, py: f64, k: usize, max: Option<f64>) -> Vec<u32> {
    let mut all: Vec<(f64, u32)> = x
        .iter()
        .zip(y)
        .enumerate()
        .filter_map(|(i, (a, b))| {
            let (dx, dy) = (a.to_f64() - px, b.to_f64() - py);
            let d2 = dx * dx + dy * dy;
            (d2.is_finite() && max.is_none_or(|m| d2 <= m * m)).then_some((d2, i as u32))
        })
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all.into_iter().map(|(_, i)| i).collect()
}

fn run_queries(x: &[f64], y: &[f64], seed: u64) {
    let index = GridIndex::new(x, y).unwrap();
    let ext = index.extent().unwrap();
    let (w, h) = (ext.x1 - ext.x0, ext.y1 - ext.y0);
    let mut r = Rng(seed);
    let mut nonempty = 0;
    for _ in 0..40 {
        let (ax, bx) = (r.range(ext.x0, ext.x1), r.range(ext.x0, ext.x1));
        let (ay, by) = (r.range(ext.y0, ext.y1), r.range(ext.y0, ext.y1));
        let rect = Rect::new(ax.min(bx), ay.min(by), ax.max(bx), ay.max(by));
        nonempty += (check(&index, x, y, &rect) > 0) as usize;
        let c = Circle::new(ax, ay, r.range(0.0, 0.3) * w.max(h)).unwrap();
        check(&index, x, y, &c);
        let rad = r.range(0.01, 0.4) * w.min(h);
        let nv = 3 + (r.next() % 200) as usize;
        let wild = r.next().is_multiple_of(3);
        let ring = lasso(&mut r, ax, ay, rad, nv, wild);
        let poly = Polygon::from_rings([ring]).unwrap();
        nonempty += (check(&index, x, y, &poly) > 0) as usize;
        let i = (r.next() % x.len() as u64) as usize;
        let k = 1 + (r.next() % 50) as usize;
        let got = index.nearest(x, y, x[i], y[i], k, None).unwrap();
        assert_eq!(got, knn_scan(x, y, x[i], y[i], k, None));
        let (px, py) = (r.range(ext.x0 - w, ext.x1 + w), r.range(ext.y0, ext.y1));
        let md = Some(r.range(0.0, 0.2) * w);
        assert_eq!(
            index.nearest(x, y, px, py, k, md).unwrap(),
            knn_scan(x, y, px, py, k, md)
        );
    }
    assert!(nonempty > 20, "too few queries hit any points: {nonempty}");
    let all = Rect::new(ext.x0, ext.y0, ext.x1, ext.y1);
    assert_eq!(check(&index, x, y, &all), index.indexed());
}

#[test]
fn uniform_queries_match_scan() {
    let (x, y) = uniform(30_000, 1);
    run_queries(&x, &y, 2);
}

#[test]
fn clustered_queries_match_scan() {
    let (x, y) = clustered(30_000, 3);
    run_queries(&x, &y, 4);
}

#[test]
fn far_from_origin_queries_match_scan() {
    // Web Mercator meters around a city: large offsets, small extent.
    let (x, y) = uniform(20_000, 5);
    let x: Vec<f64> = x.iter().map(|v| 1.3e6 + 2e3 * v).collect();
    let y: Vec<f64> = y.iter().map(|v| 6.8e6 + 2e3 * v).collect();
    run_queries(&x, &y, 6);
}

#[test]
fn index_resolutions_agree() {
    let (x, y) = clustered(10_000, 7);
    let mut r = Rng(8);
    let ring = lasso(&mut r, 0.0, 0.0, 6.0, 150, false);
    let poly = Polygon::from_rings([ring]).unwrap();
    let expected = scan(&x, &y, &poly);
    for cells in [0, 1, 2, 7, 64, 1000, 1 << 16, 1 << 30] {
        let index = GridIndex::with_cells(&x, &y, cells).unwrap();
        let mut w = vec![0; words_for(x.len())];
        let c = index.select_polygon(&x, &y, &poly, &mut w).unwrap();
        assert_eq!((w, c), expected, "cells = {cells}");
    }
}

#[test]
fn lattice_points_on_edges_and_vertices() {
    // Integer lattice with polygons whose vertices and edges pass through lattice points.
    let (x, y): (Vec<f64>, Vec<f64>) = (0..41 * 41)
        .map(|i| ((i % 41) as f64 - 20.0, (i / 41) as f64 - 20.0))
        .unzip();
    let index = GridIndex::with_cells(&x, &y, 64).unwrap();
    let shapes: Vec<Vec<Vec<[f64; 2]>>> = vec![
        vec![vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]]],
        vec![vec![[0.0, -10.0], [10.0, 0.0], [0.0, 10.0], [-10.0, 0.0]]],
        // Square with a square hole sharing its corner lattice points.
        vec![
            vec![
                [-8.0, -8.0],
                [8.0, -8.0],
                [8.0, 8.0],
                [-8.0, 8.0],
                [-8.0, -8.0],
            ],
            vec![[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]],
        ],
        // Bow tie (self-intersecting at the origin).
        vec![vec![[-6.0, -6.0], [6.0, 6.0], [6.0, -6.0], [-6.0, 6.0]]],
        // Two islands, one with an island in its hole.
        vec![
            vec![[-20.0, -20.0], [-2.0, -20.0], [-2.0, -2.0], [-20.0, -2.0]],
            vec![[-15.0, -15.0], [-7.0, -15.0], [-7.0, -7.0], [-15.0, -7.0]],
            vec![
                [-12.0, -12.0],
                [-10.0, -12.0],
                [-10.0, -10.0],
                [-12.0, -10.0],
            ],
            vec![[2.0, 2.0], [20.0, 2.0], [20.0, 20.0]],
        ],
    ];
    for rings in shapes {
        let poly = Polygon::from_rings(rings.clone()).unwrap();
        check(&index, &x, &y, &poly);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(poly.contains(*xi, *yi), poly.contains_scan(*xi, *yi));
        }
    }
    // The square's half-open rule: left and bottom edges in, right and top out.
    let sq = Polygon::from_rings([[[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]]]).unwrap();
    assert!(sq.contains(-5.0, 0.0) && sq.contains(0.0, -5.0) && sq.contains(-5.0, -5.0));
    assert!(!sq.contains(5.0, 0.0) && !sq.contains(0.0, 5.0));
    let interior = sq.clone().strict(true);
    check(&index, &x, &y, &interior);
    for (&xi, &yi) in x.iter().zip(&y) {
        let expected = xi.abs() < 5.0 && yi.abs() < 5.0;
        assert_eq!(interior.contains(xi, yi), expected);
        assert_eq!(interior.contains_scan(xi, yi), expected);
    }
    // Two squares sharing an edge split its points between them.
    let right = Polygon::from_rings([[[5.0, -5.0], [9.0, -5.0], [9.0, 5.0], [5.0, 5.0]]]).unwrap();
    for t in -4..5 {
        assert!(sq.contains(5.0, t as f64) ^ right.contains(5.0, t as f64));
    }
    for (a, b) in [(-5.0, 5.0), (-5.0, -5.0), (-20.0, 20.0)] {
        let rect = Rect::new(a, a, b, b);
        check(&index, &x, &y, &rect);
        check(&index, &x, &y, &Circle::new(0.0, 0.0, b.abs()).unwrap());
    }
    // Ties at equal distances resolve by row.
    for k in [1, 4, 5, 9, 13, 100] {
        let got = index.nearest(&x, &y, 0.0, 0.0, k, None).unwrap();
        assert_eq!(got, knn_scan(&x, &y, 0.0, 0.0, k, None));
        let got = index.nearest(&x, &y, 0.5, 0.5, k, Some(2.0)).unwrap();
        assert_eq!(got, knn_scan(&x, &y, 0.5, 0.5, k, Some(2.0)));
    }
}

#[test]
fn degenerate_polygons() {
    let (x, y) = uniform(5_000, 9);
    let index = GridIndex::new(&x, &y).unwrap();
    let cases: Vec<Vec<Vec<[f64; 2]>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![[0.0, 0.0]]],
        vec![vec![[0.0, 0.0], [0.5, 0.2]]],
        vec![vec![[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]],
        vec![vec![[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]]],
        vec![vec![[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [0.2, 0.1]]],
        // Far outside the data, and enclosing all of it.
        vec![vec![[10.0, 10.0], [11.0, 10.0], [11.0, 11.0]]],
        vec![vec![[-9.0, -9.0], [9.0, -9.0], [9.0, 9.0], [-9.0, 9.0]]],
        // The same ring twice cancels out.
        vec![
            vec![[-0.5, -0.2], [0.5, -0.2], [0.0, 0.3]],
            vec![[-0.5, -0.2], [0.5, -0.2], [0.0, 0.3]],
        ],
    ];
    let counts: Vec<usize> = cases
        .into_iter()
        .map(|rings| check(&index, &x, &y, &Polygon::from_rings(rings).unwrap()))
        .collect();
    assert_eq!(&counts[..8], &[0; 8]);
    assert_eq!(counts[8], x.len());
    assert_eq!(counts[9], 0);
    assert!(Polygon::from_rings([[[0.0, 0.0], [f64::NAN, 1.0], [1.0, 1.0]]]).is_err());
    assert!(Polygon::from_interleaved(&[0.0, 0.0, 1.0], &[]).is_err());
    assert!(Polygon::from_interleaved(&[0.0, 0.0, 1.0, 1.0], &[0, 3]).is_err());
    assert!(Polygon::from_interleaved(&[0.0, 0.0, 1.0, 1.0], &[2, 1]).is_err());
    assert!(Circle::new(0.0, 0.0, -1.0).is_err());
    assert!(Circle::new(f64::NAN, 0.0, 1.0).is_err());
    // Thin box and zero-radius circle on a point.
    check(&index, &x, &y, &Rect::new(x[0], -1.0, x[0], 1.0));
    assert_eq!(
        check(&index, &x, &y, &Circle::new(x[3], y[3], 0.0).unwrap()),
        1
    );
    // Inverted box selects nothing.
    assert_eq!(check(&index, &x, &y, &Rect::new(0.5, 0.5, -0.5, -0.5)), 0);
}

#[test]
fn interleaved_matches_rings() {
    let coords = [
        0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0, 1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0,
    ];
    let a = Polygon::from_interleaved(&coords, &[0, 4, 8]).unwrap();
    let b = Polygon::from_rings([
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
        [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]],
    ])
    .unwrap();
    for (px, py) in [(0.5, 0.5), (2.0, 2.0), (3.5, 2.0), (5.0, 1.0)] {
        assert_eq!(a.contains(px, py), b.contains(px, py));
    }
    assert!(a.contains(0.5, 0.5) && !a.contains(2.0, 2.0));
    let one = Polygon::from_interleaved(&coords[..8], &[]).unwrap();
    assert!(one.contains(2.0, 2.0));
}

/// An admin-boundary-like multipolygon: a mainland with thousands of vertices, lakes and
/// islands, some islands inside lakes.
fn country(r: &mut Rng) -> Vec<Vec<[f64; 2]>> {
    let mut rings = vec![lasso(r, 0.0, 0.0, 7.0, 4000, false)];
    for _ in 0..30 {
        let (cx, cy) = (r.range(-5.0, 5.0), r.range(-5.0, 5.0));
        let rad = r.range(0.1, 1.0);
        let nv = 50 + (r.next() % 400) as usize;
        rings.push(lasso(r, cx, cy, rad, nv, false));
        if r.next().is_multiple_of(3) {
            rings.push(lasso(r, cx, cy, rad * 0.3, 40, false));
        }
    }
    for _ in 0..20 {
        let (cx, cy) = (r.range(-12.0, 12.0), r.range(9.0, 12.0));
        let rad = r.range(0.05, 0.8);
        rings.push(lasso(r, cx, cy, rad, 200, false));
    }
    rings
}

#[test]
fn spherical_caps_match_great_circle_distance() {
    use datashader_core::index::{Coordinates, Coverage, Haversine};
    use datashader_core::selection::{Query, Shape, Table};
    let mut rng = Rng(2507);
    let points: Vec<_> = (0..40_000)
        .map(|_| (rng.range(-180., 180.), rng.range(-89.99, 89.99)))
        .collect();
    for coordinates in [Coordinates::LngLat, Coordinates::WebMercator] {
        let (lng, lat): (Vec<_>, Vec<_>) = points.iter().copied().unzip();
        let (x, y) = match coordinates {
            Coordinates::LngLat => (lng, lat),
            Coordinates::WebMercator => Projection::WebMercator.project(&lng, &lat, false).unwrap(),
        };
        let idx = GridIndex::new(&x, &y).unwrap();
        let table = Table::new(x.len()).coords(&x, &y, &idx).unwrap();
        for (lon, lat, r) in [
            (0., 0., 1e6),
            (179.8, 60., 3e5),
            (-179.9, -80., 2e6),
            (10., 89.8, 1e5),
            (0., -90., 1e6),
            (5., 40., 1.9e7),
            (5., 40., 3e7),
        ] {
            let cap = Haversine::new(lon, lat, r, coordinates).unwrap();
            let rows = Query::Within(Shape::Haversine(cap))
                .evaluate(&table, false)
                .unwrap();
            let mut expected = vec![0; words_for(x.len())];
            for (i, &(x, y)) in points.iter().enumerate() {
                // Spherical law of cosines, independent of the haversine test.
                let a = lat.to_radians();
                let b = y.to_radians();
                let dot = a.sin() * b.sin() + a.cos() * b.cos() * (x - lon).to_radians().cos();
                if dot.acos() * 6_371_008.8 <= r {
                    expected[i / 64] |= 1 << (i % 64);
                }
            }
            assert_eq!(rows.words(), expected);
        }
    }
    let cap = Haversine::new(180., 0., 1e5, Coordinates::LngLat).unwrap();
    assert_eq!(
        cap.classify(&Rect::new(-180., -0.1, -179.9, 0.1)),
        Coverage::Inside
    );
    assert_eq!(
        cap.classify(&Rect::new(-1., -1., 1., 1.)),
        Coverage::Outside
    );
    assert!(Haversine::new(0., 90., 0., Coordinates::LngLat)
        .unwrap()
        .contains(180., 90.));
    assert!(Haversine::new(180., 0., 0., Coordinates::LngLat)
        .unwrap()
        .contains(-180., 0.));
    // Poles stored as float32 offsets from a nonzero origin round a few ulps past 90.
    for (pole, oy) in [(90.0, -85.3), (90.0, -45.1), (90.0, -0.3), (-90.0, 45.1)] {
        let y = f64::from((pole - oy) as f32);
        assert_ne!(y + oy, pole);
        let cap = Haversine::new(0., pole, 1e6, Coordinates::LngLat)
            .unwrap()
            .with_origin(0., oy);
        assert!(cap.contains(0., y), "{pole} from {oy}");
        assert_ne!(cap.classify(&Rect::new(0., y, 0., y)), Coverage::Outside);
        let (xs, ys) = ([0f32, 0.], [0f32, y as f32]);
        let mut words = vec![0u64; 1];
        GridIndex::new(&xs, &ys)
            .unwrap()
            .select(&xs, &ys, &cap, &mut words)
            .unwrap();
        assert_eq!(words[0], 0b10, "{pole} from {oy}");
        assert!(!cap.contains(0., pole - oy + pole.signum() * 1e-3));
    }
}

/// A WKB MultiPolygon written independently of datashader-core's reader.
fn wkb(
    little: bool,
    outer: u32,
    inner: u32,
    srid: Option<u32>,
    extra: usize,
    inner_little: bool,
    parts: &[&[&[[f64; 2]]]],
) -> Vec<u8> {
    fn header(out: &mut Vec<u8>, little: bool, tag: u32) {
        out.push(little as u8);
        out.extend(if little {
            tag.to_le_bytes()
        } else {
            tag.to_be_bytes()
        });
    }
    let u32_ = |out: &mut Vec<u8>, little: bool, v: u32| {
        out.extend(if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        })
    };
    let f64_ = |out: &mut Vec<u8>, little: bool, v: f64| {
        out.extend(if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        })
    };
    let mut out = Vec::new();
    header(&mut out, little, outer);
    if let Some(srid) = srid {
        u32_(&mut out, little, srid);
    }
    u32_(&mut out, little, parts.len() as u32);
    for rings in parts {
        let le = inner_little;
        header(&mut out, le, inner);
        u32_(&mut out, le, rings.len() as u32);
        for ring in *rings {
            u32_(&mut out, le, ring.len() as u32);
            for &[px, py] in *ring {
                f64_(&mut out, le, px);
                f64_(&mut out, le, py);
                for k in 0..extra {
                    f64_(&mut out, le, 7.0 + k as f64);
                }
            }
        }
    }
    out
}

#[test]
fn polygon_readers_preserve_rings_and_boundaries() {
    let wkt = "MULTIPOLYGON (((0 0,6 0,6 6,0 6,0 0),(2 2,4 2,4 4,2 4,2 2)),((8 0,10 0,8 2,8 0)))";
    let json = r#"{"type":"FeatureCollection","features":[
        {"type":"Feature","geometry":{"type":"Polygon","coordinates":[[[0,0],[6,0],[6,6],[0,6],[0,0]],[[2,2],[4,2],[4,4],[2,4],[2,2]]]}},
        {"type":"Feature","geometry":{"type":"MultiPolygon","coordinates":[[[[8,0],[10,0],[8,2],[8,0]]]]}}
    ]}"#;
    let x = [1., 3., 5., 8.5, 9., 0., 2., 4., 6.];
    let y = [1., 3., 3., 0.5, 1., 1., 3., 3., 1.];
    for p in [
        Polygon::from_geojson(json).unwrap(),
        Polygon::from_wkt(wkt).unwrap(),
    ] {
        assert_eq!(scan(&x, &y, &p).0, [0b010101101]);
        // shapely.contains_xy(shapely.from_wkt(wkt), x, y)
        assert_eq!(scan(&x, &y, &p.strict(true)).0, [0b000001101]);
    }
    assert!(Polygon::from_wkb(&[1, 3, 0, 0, 0, 1, 0, 0, 0, 255, 255, 255, 255]).is_err());
    // The WKT's multipolygon as WKB in each byte order and dimension flavour; inner headers
    // may use another byte order than the outer one.
    let shell = [[0., 0.], [6., 0.], [6., 6.], [0., 6.], [0., 0.]];
    let hole = [[2., 2.], [4., 2.], [4., 4.], [2., 4.], [2., 2.]];
    let island = [[8., 0.], [10., 0.], [8., 2.], [8., 0.]];
    let parts: [&[&[[f64; 2]]]; 2] = [&[&shell, &hole], &[&island]];
    const EWKB_Z: u32 = 0x8000_0000;
    const EWKB_M: u32 = 0x4000_0000;
    const EWKB_SRID: u32 = 0x2000_0000;
    for (outer, inner, srid, extra, inner_little) in [
        (6, 3, None, 0, true),
        (6, 3, None, 0, false),
        (1006, 1003, None, 1, true),
        (2006, 2003, None, 1, false),
        (3006, 3003, None, 2, true),
        (EWKB_SRID | EWKB_Z | 6, EWKB_Z | 3, Some(4326), 1, true),
        (
            EWKB_SRID | EWKB_Z | EWKB_M | 6,
            EWKB_Z | EWKB_M | 3,
            Some(3857),
            2,
            false,
        ),
    ] {
        for little in [true, false] {
            let bytes = wkb(little, outer, inner, srid, extra, inner_little, &parts);
            let p = Polygon::from_wkb(&bytes).unwrap();
            assert_eq!(scan(&x, &y, &p).0, [0b010101101], "{outer:#x} {little}");
            assert_eq!(scan(&x, &y, &p.strict(true)).0, [0b000001101]);
            assert!(Polygon::from_wkb(&bytes[..bytes.len() - 1]).is_err());
        }
    }
    let single = wkb(true, 3, 3, None, 0, true, &parts[..1]);
    // A Polygon is the first part alone: its header, then the body of the inner one.
    let single = [&single[..5], &single[14..]].concat();
    let holed = Polygon::from_wkt("POLYGON ((0 0,6 0,6 6,0 6,0 0),(2 2,4 2,4 4,2 4,2 2))").unwrap();
    assert_eq!(
        scan(&x, &y, &Polygon::from_wkb(&single).unwrap()).0,
        [0b010100101]
    );
    assert_eq!(scan(&x, &y, &holed).0, [0b010100101]);
    assert!(Polygon::from_geojson(r#"{"type":"Point","coordinates":[0,1]}"#).is_err());
    let props = r#" {"properties": {"name": "a \"quoted\" \\ name", "n": [null, true, -1.5e3]},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0, 7], [6, 0, 7], [0, 6, 7]]]},
        "type": "Feature"} "#;
    assert_eq!(
        scan(&x, &y, &Polygon::from_geojson(props).unwrap()).0,
        [0b001100001]
    );
    let deep = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    for text in [
        &props[..props.len() - 3],
        "{\"type\": \"Polygon\"} x",
        &deep,
    ] {
        assert!(Polygon::from_geojson(text).is_err());
    }
    for text in [
        "POLYGON ((1 2,3 4))",
        "POLYGON ((0 0,1 0,0 1)",
        "POLYGON EMPTY trailing",
    ] {
        assert!(Polygon::from_wkt(text).is_err());
    }
}

#[test]
fn multipolygon_with_holes() {
    let (x, y) = clustered(40_000, 10);
    let index = GridIndex::new(&x, &y).unwrap();
    let mut r = Rng(11);
    let poly = Polygon::from_rings(country(&mut r)).unwrap();
    assert!(poly.num_edges() > 10_000);
    let c = check(&index, &x, &y, &poly);
    assert!(c > 1000 && c < x.len(), "{c}");
    for (xi, yi) in x.iter().zip(&y).take(5000) {
        assert_eq!(poly.contains(*xi, *yi), poly.contains_scan(*xi, *yi));
    }
}

#[test]
fn polygons_in_degrees_on_projected_points() {
    use datashader_core::index::{Coordinates, Geographic};
    let mut r = Rng(31);
    let (lng, lat): (Vec<f64>, Vec<f64>) = (0..60_000)
        .map(|_| (r.range(-40.0, 60.0), r.range(-20.0, 88.0)))
        .unzip();
    // A country-like multipolygon with holes, scaled to span 20 to 80 degrees north.
    let rings: Vec<Vec<[f64; 2]>> = country(&mut Rng(12))
        .into_iter()
        .map(|ring| {
            ring.into_iter()
                .map(|[x, y]| [10.0 + 3.0 * x, 50.0 + 2.5 * y])
                .collect()
        })
        .collect();
    let poly = Polygon::from_rings(rings).unwrap();
    let inside: Vec<bool> = lng
        .iter()
        .zip(&lat)
        .map(|(&a, &b)| poly.contains(a, b))
        .collect();
    let expected = inside.iter().filter(|&&v| v).count();
    assert!(expected > 5000, "{expected}");
    let (mx, my) = Projection::WebMercator.project(&lng, &lat, false).unwrap();
    for (ox, oy) in [(0.0, 0.0), (-4.4e6, -2.3e6), (1.2e6, 9.5e6)] {
        let x: Vec<f64> = mx.iter().map(|v| v - ox).collect();
        let y: Vec<f64> = my.iter().map(|v| v - oy).collect();
        let index = GridIndex::new(&x, &y).unwrap();
        let region = Geographic::new(poly.clone(), Coordinates::WebMercator).with_origin(ox, oy);
        assert_eq!(check(&index, &x, &y, &region), expected);
        let mut words = vec![0u64; words_for(x.len())];
        index.select(&x, &y, &region, &mut words).unwrap();
        for (i, &v) in inside.iter().enumerate() {
            assert_eq!(
                words[i / 64] >> (i % 64) & 1 == 1,
                v,
                "row {i} from ({ox}, {oy})"
            );
        }
    }
    // Degrees stored as degrees need no conversion.
    let index = GridIndex::new(&lng, &lat).unwrap();
    let region = Geographic::new(poly, Coordinates::LngLat);
    assert_eq!(check(&index, &lng, &lat, &region), expected);
}

#[test]
fn nan_and_infinite_coordinates_are_dropped() {
    let (mut x, mut y) = uniform(3_000, 12);
    for i in (0..x.len()).step_by(7) {
        x[i] = f64::NAN;
    }
    for i in (0..y.len()).step_by(11) {
        y[i] = f64::INFINITY;
    }
    x[5] = f64::NEG_INFINITY;
    let index = GridIndex::new(&x, &y).unwrap();
    let dropped = x
        .iter()
        .zip(&y)
        .filter(|(a, b)| !(a.is_finite() && b.is_finite()))
        .count();
    assert_eq!(index.indexed(), x.len() - dropped);
    let huge = Rect::new(-1e300, -1e300, 1e300, 1e300);
    assert_eq!(check(&index, &x, &y, &huge), index.indexed());
    let mut r = Rng(13);
    for _ in 0..20 {
        let cx = r.range(-0.5, 0.5);
        let ring = lasso(&mut r, cx, 0.0, 0.3, 60, false);
        check(&index, &x, &y, &Polygon::from_rings([ring]).unwrap());
        let (px, py) = (r.range(-1.0, 1.0), r.range(-0.5, 0.5));
        assert_eq!(
            index.nearest(&x, &y, px, py, 20, None).unwrap(),
            knn_scan(&x, &y, px, py, 20, None)
        );
    }
}

#[test]
fn empty_and_tiny_inputs() {
    let e: [f64; 0] = [];
    let index = GridIndex::new(&e, &e).unwrap();
    assert_eq!((index.len(), index.indexed(), index.extent()), (0, 0, None));
    let mut w: Vec<u64> = vec![];
    let all = Rect::new(-1.0, -1.0, 1.0, 1.0);
    assert_eq!(index.select(&e, &e, &all, &mut w).unwrap(), 0);
    assert!(index.nearest(&e, &e, 0.0, 0.0, 3, None).unwrap().is_empty());

    // All NaN.
    let n = [f64::NAN; 70];
    let index = GridIndex::new(&n, &n).unwrap();
    let mut w = vec![0u64; 2];
    assert_eq!(index.select(&n, &n, &all, &mut w).unwrap(), 0);
    assert_eq!(w, [0, 0]);

    // One point, identical points, points on a horizontal and a vertical line.
    let one = [0.25];
    let index = GridIndex::new(&one, &one).unwrap();
    assert_eq!(check(&index, &one, &one, &all), 1);
    assert_eq!(index.nearest(&one, &one, 9.0, 9.0, 3, None).unwrap(), [0]);
    let same = vec![3.0; 500];
    let index = GridIndex::new(&same, &same).unwrap();
    assert_eq!(index.grid_shape(), [1, 1]);
    assert_eq!(
        check(&index, &same, &same, &Circle::new(3.0, 3.0, 0.0).unwrap()),
        500
    );
    assert_eq!(
        index.nearest(&same, &same, 0.0, 0.0, 2, None).unwrap(),
        [0, 1]
    );
    let (lx, _) = uniform(2_000, 14);
    let ly = vec![1.0; lx.len()];
    for (a, b) in [(&lx, &ly), (&ly, &lx)] {
        let index = GridIndex::new(a, b).unwrap();
        assert_eq!(index.grid_shape().iter().product::<usize>(), 256);
        check(&index, a, b, &Rect::new(-0.3, 0.0, 0.4, 2.0));
        check(&index, a, b, &Rect::new(0.0, -0.3, 2.0, 0.4));
        check(&index, a, b, &Circle::new(0.9, 0.9, 0.3).unwrap());
    }
}

#[test]
fn f32_coordinates() {
    let (x, y) = clustered(20_000, 15);
    let (x, y): (Vec<f32>, Vec<f32>) = x
        .iter()
        .zip(&y)
        .map(|(a, b)| (*a as f32, *b as f32))
        .unzip();
    let index = GridIndex::new(&x, &y).unwrap();
    let mut r = Rng(16);
    for _ in 0..10 {
        let (cx, cy) = (r.range(-8.0, 8.0), r.range(-8.0, 8.0));
        let ring = lasso(&mut r, cx, cy, 4.0, 100, true);
        check(&index, &x, &y, &Polygon::from_rings([ring]).unwrap());
        let (px, py) = (r.range(-8.0, 8.0), r.range(-8.0, 8.0));
        assert_eq!(
            index.nearest(&x, &y, px, py, 10, None).unwrap(),
            knn_scan(&x, &y, px, py, 10, None)
        );
    }
}

#[test]
fn queries_accumulate_and_check_lengths() {
    let (x, y) = uniform(1_000, 17);
    let index = GridIndex::new(&x, &y).unwrap();
    let a = Rect::new(-1.0, -0.5, 0.0, 0.5);
    let b = Rect::new(-0.2, -0.5, 1.0, 0.5);
    let mut w = vec![0u64; words_for(x.len())];
    index.select(&x, &y, &a, &mut w).unwrap();
    index.select(&x, &y, &b, &mut w).unwrap();
    let ones: u32 = w.iter().map(|v| v.count_ones()).sum();
    assert_eq!(ones as usize, x.len());
    // Tail bits past the last row stay clear.
    assert_eq!(w.last().unwrap() >> (x.len() % 64), 0);

    let mut short = vec![0u64; words_for(x.len()) - 1];
    assert!(matches!(
        index.select(&x, &y, &a, &mut short),
        Err(Error::LengthMismatch { name: "words", .. })
    ));
    assert!(matches!(
        index.select(&x[1..], &y[1..], &a, &mut w),
        Err(Error::LengthMismatch { name: "x", .. })
    ));
    assert!(GridIndex::new(&x, &y[1..]).is_err());
    assert!(index.nearest(&x, &y, f64::NAN, 0.0, 1, None).is_err());
    assert!(index.nearest(&x, &y, 0.0, 0.0, 1, Some(-1.0)).is_err());
    let all = index.nearest(&x, &y, 0.0, 0.0, usize::MAX, None).unwrap();
    assert_eq!(all.len(), index.indexed());
}

#[test]
fn polygon_projected_to_web_mercator() {
    use datashader_core::projection::{easting, northing};
    let ring = [[3.9, 54.9], [4.1, 54.9], [4.1, 55.2], [3.9, 55.2]];
    let degrees = Polygon::from_rings([ring]).unwrap();
    let metres = degrees.projected(Projection::WebMercator).unwrap();
    let want = Polygon::from_rings([ring.map(|[x, y]| [easting(x), northing(y)])]).unwrap();
    assert_eq!(metres.edges(), want.edges());
    assert_eq!(
        degrees.projected(Projection::None).unwrap().edges(),
        degrees.edges()
    );
    let pole = Polygon::from_rings([[[0.0, 0.0], [1.0, 0.0], [1.0, 100.0]]]).unwrap();
    assert!(pole.projected(Projection::WebMercator).is_err());
}
