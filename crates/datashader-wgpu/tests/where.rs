//! Parity of the predicate kernel with datashader-core's `select`: exact on the f32 values and
//! i32 codes the points hold, including NaN, signed zeros, subnormals and infinities. Skips
//! without a GPU.

use std::sync::OnceLock;

use datashader_core::selection::{select, Predicate};
use datashader_wgpu::{Context, Points, Selector, WhereColumn};

fn gpu() -> Option<&'static (Context, Selector)> {
    static GPU: OnceLock<Option<(Context, Selector)>> = OnceLock::new();
    GPU.get_or_init(|| match Context::new() {
        Ok(c) => {
            let forced = std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_some();
            if c.adapter_info().name.contains("Paravirtual") && !forced {
                eprintln!("skipping GPU tests on a paravirtual device");
                return None;
            }
            let s = Selector::new(&c);
            Some((c, s))
        }
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            None
        }
    })
    .as_ref()
}

const SPECIAL: [f32; 12] = [
    f32::NAN,
    -0.0,
    0.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    1e-45,
    -1e-45,
    f32::MAX,
    0.1,
    3.0,
    -3.0,
    16_777_217.0,
];

fn columns(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>) {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let v: Vec<f32> = (0..n)
        .map(|_| {
            let k = r();
            if k % 7 == 0 {
                SPECIAL[(k >> 8) as usize % SPECIAL.len()]
            } else {
                ((k >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0) as f32
            }
        })
        .collect();
    let c: Vec<i32> = (0..n)
        .map(|_| match r() % 50 {
            0 => -1,
            1 => i32::MAX,
            k => (k % 9) as i32,
        })
        .collect();
    (x.clone(), x, v, c)
}

fn predicates() -> Vec<Predicate> {
    use Predicate::*;
    let mut ps = vec![
        IsNan,
        NotNan,
        In(vec![0, 3, -1, 16_777_217, 16_777_216, i64::MAX]),
        In(vec![]),
        IntBetween(-3, 3),
        IntBetween(i128::MIN, -4),
        IntBetween(16_777_217, i128::MAX),
        Between(f64::NAN, 1.0),
    ];
    for t in [
        0.0,
        -0.0,
        0.1,
        -2.5,
        1e-50,
        -1e-50,
        3.0,
        1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        ps.extend([Gt(t), Ge(t), Lt(t), Le(t), Between(-t.abs(), t.abs())]);
    }
    ps
}

#[test]
fn where_matches_core() {
    let Some((ctx, sel)) = gpu() else { return };
    // Crosses a chunk boundary of the kernel and ends mid-word.
    for n in [1, 31, 100_003, (1 << 22) + 77] {
        let (x, y, v, c) = columns(n);
        let pts = Points::new(ctx, &x, &y, Some(&v))
            .unwrap()
            .with_codes(ctx, &c)
            .unwrap();
        for p in predicates() {
            let (got, _) = sel
                .select_where(ctx, &pts, WhereColumn::Values, &p)
                .unwrap();
            assert_eq!(got, select(&v, &p, true), "values {p:?} n={n}");
            let (got, _) = sel.select_where(ctx, &pts, WhereColumn::Codes, &p).unwrap();
            assert_eq!(got, select(&c, &p, true), "codes {p:?} n={n}");
        }
    }
}

#[test]
fn where_needs_the_column() {
    let Some((ctx, sel)) = gpu() else { return };
    let x = [0.0f32, 1.0];
    let pts = Points::new(ctx, &x, &x, None).unwrap();
    let p = Predicate::Gt(0.0);
    assert!(sel
        .select_where(ctx, &pts, WhereColumn::Values, &p)
        .is_err());
    assert!(sel.select_where(ctx, &pts, WhereColumn::Codes, &p).is_err());
}
