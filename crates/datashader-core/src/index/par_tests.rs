//! The parallel build and query against the serial ones.

use super::*;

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

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

fn uniform(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    (0..n)
        .map(|_| (r.range(-1.0, 1.0), r.range(-0.5, 0.5)))
        .unzip()
}

fn clustered(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    let centers: Vec<(f64, f64, f64)> = (0..12)
        .map(|_| (r.range(-1.0, 1.0), r.range(-1.0, 1.0), r.range(0.001, 0.2)))
        .collect();
    (0..n)
        .map(|_| {
            let (cx, cy, s) = centers[(r.next() % 12) as usize];
            (cx + s * r.normal(), cy + s * r.normal())
        })
        .unzip()
}

/// Points on a coarse lattice, so many sit exactly on query edges, with some non-finite
/// coordinates mixed in.
fn lattice(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    (0..n)
        .map(|i| {
            let (x, y) = (
                (r.next() % 21) as f64 * 0.1 - 1.0,
                (r.next() % 11) as f64 * 0.1 - 0.5,
            );
            match i % 97 {
                0 => (f64::NAN, y),
                1 => (x, f64::INFINITY),
                _ => (x, y),
            }
        })
        .unzip()
}

fn regions(seed: u64) -> Vec<Box<dyn Region>> {
    let mut r = Rng(seed);
    let mut out: Vec<Box<dyn Region>> = vec![
        Box::new(Rect::new(-0.3, -0.2, 0.5, 0.3)),
        Box::new(Rect::new(-10.0, -10.0, 10.0, 10.0)),
        Box::new(Rect::new(0.2, 0.1, 0.2, 0.1)),
        Box::new(Rect::new(5.0, 5.0, 6.0, 6.0)),
        Box::new(Circle::new(0.1, 0.0, 0.4).unwrap()),
        Box::new(Circle::new(0.0, 0.0, 0.0).unwrap()),
    ];
    for (rad, nv, wild) in [(0.1, 50, false), (0.5, 200, false), (0.6, 120, true)] {
        let ring: Vec<[f64; 2]> = (0..nv)
            .map(|i| {
                let t = std::f64::consts::TAU * i as f64 / nv as f64;
                let rr = if wild {
                    rad * r.range(0.1, 1.5)
                } else {
                    rad * (1.0 + 0.3 * (3.0 * t).sin())
                };
                [rr * t.cos(), 0.7 * rr * t.sin()]
            })
            .collect();
        out.push(Box::new(Polygon::from_rings([ring]).unwrap()));
    }
    // Lattice-aligned square with a hole: edges and vertices on lattice points.
    out.push(Box::new(
        Polygon::from_rings([
            vec![[-0.5, -0.3], [0.5, -0.3], [0.5, 0.3], [-0.5, 0.3]],
            vec![[-0.2, -0.1], [0.2, -0.1], [0.2, 0.1], [-0.2, 0.1]],
        ])
        .unwrap(),
    ));
    out
}

fn serial(index: &GridIndex, x: &[f64], y: &[f64], region: &dyn Region) -> (Vec<u64>, usize) {
    let mut words = vec![0u64; words_for(x.len())];
    let mut q = Query {
        index,
        x,
        y,
        region,
        sink: words.as_mut_slice(),
        count: 0,
    };
    q.visit(0, index.kx + index.ky);
    let count = q.count;
    (words, count)
}

fn check_queries(x: &[f64], y: &[f64], cells: usize) {
    let index = GridIndex::with_cells(x, y, cells).unwrap();
    let p = pool(4);
    for (k, region) in regions(cells as u64 + 1).iter().enumerate() {
        let region = region.as_ref();
        let (want, n) = serial(&index, x, y, region);
        let mut scan = vec![0u64; words_for(x.len())];
        let ns = GridIndex::select_scan(x, y, region, &mut scan).unwrap();
        assert_eq!((&want, n), (&scan, ns), "serial vs scan, region {k}");
        for min_work in [0, 1000, usize::MAX] {
            let mut words = vec![0u64; words_for(x.len())];
            let got = p.install(|| index.select_par(x, y, region, &mut words, min_work));
            assert_eq!(got, n, "count, region {k}, min_work {min_work}");
            assert!(words == want, "bits, region {k}, min_work {min_work}");
        }
        // The public entry point on the pool, accumulating into set words.
        let mut words = vec![u64::MAX; words_for(x.len())];
        let got = p
            .install(|| index.select(x, y, region, &mut words))
            .unwrap();
        assert_eq!(got, n);
        assert!(words.iter().all(|&w| w == u64::MAX));
    }
}

#[test]
fn parallel_queries_match_serial() {
    for n in [0, 1, 63, 64, 65, 1000, 70_000] {
        for (name, (x, y)) in [
            ("uniform", uniform(n, 3)),
            ("clustered", clustered(n, 4)),
            ("lattice", lattice(n, 5)),
        ] {
            for cells in [1, 64, n / 8, 1 << 16] {
                eprintln!("{name} n={n} cells={cells}");
                check_queries(&x, &y, cells);
            }
        }
    }
}

#[test]
fn parallel_queries_on_identical_points() {
    let (x, y) = (vec![0.25; 100_000], vec![-0.1; 100_000]);
    check_queries(&x, &y, 1 << 12);
}

#[test]
fn parallel_sort_matches_serial() {
    let p = pool(4);
    let mut r = Rng(9);
    for bits in [0, 1, 5, 12, 13, 20] {
        for n in [0, 1, 1000, 16_384, 16_385, 200_000] {
            let keys: Vec<u32> = (0..n)
                .map(|_| {
                    if r.next().is_multiple_of(50) {
                        u32::MAX
                    } else if r.next().is_multiple_of(3) {
                        // A hot cell, as in clustered data.
                        ((1u64 << bits) / 3) as u32
                    } else {
                        (r.next() % (1u64 << bits)) as u32
                    }
                })
                .collect();
            let want = counting_sort(&keys, bits);
            let got = p.install(|| counting_sort_par(&keys, bits));
            assert!(got == want, "bits {bits}, n {n}");
        }
    }
}

#[test]
fn parallel_build_matches_serial() {
    for (x, y) in [clustered(300_000, 6), lattice(300_000, 7)] {
        let a = pool(1).install(|| GridIndex::new(&x, &y).unwrap());
        let b = pool(4).install(|| GridIndex::new(&x, &y).unwrap());
        assert_eq!(a.extent, b.extent);
        assert_eq!((a.kx, a.ky), (b.kx, b.ky));
        assert!(a.perm == b.perm);
        assert!(a.offsets == b.offsets);
    }
}
