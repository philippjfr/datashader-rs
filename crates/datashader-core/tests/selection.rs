//! Selection set operations against a `Vec<bool>` model on random inputs, encode/decode
//! round trips, and the cross-language fixture `tests/fixtures/selections.json`, which the
//! WASM and Python tests also check.

use datashader_core::selection::{select, Predicate, Selection};

/// xorshift64*, so the tests need no dependencies and run the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random mask mixing the shapes real selections have: scattered rows, runs and
/// solid stretches.
fn random_bools(rng: &mut Rng, len: usize) -> Vec<bool> {
    let mut v = vec![false; len];
    let density = rng.unit();
    let mut i = 0;
    while i < len {
        let span = 1 + rng.below(1 + len / 4);
        let end = (i + span).min(len);
        match rng.below(4) {
            0 => {}
            1 => v[i..end].fill(true),
            _ => v[i..end].iter_mut().for_each(|b| *b = rng.unit() < density),
        }
        i = end;
    }
    v
}

fn indices(v: &[bool]) -> Vec<u32> {
    (0..v.len() as u32).filter(|&i| v[i as usize]).collect()
}

const LENGTHS: [usize; 12] = [0, 1, 2, 63, 64, 65, 127, 1000, 4097, 65535, 65536, 140_001];

#[test]
fn set_ops_match_bool_model() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for &len in &LENGTHS {
        for _ in 0..8 {
            let (a, b) = (random_bools(&mut rng, len), random_bools(&mut rng, len));
            let (sa, sb) = (Selection::from_bools(&a), Selection::from_bools(&b));
            let model = |f: fn(bool, bool) -> bool| -> Vec<bool> {
                a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect()
            };
            assert_eq!(sa.to_indices(), indices(&a));
            assert_eq!(sa.count(), indices(&a).len());
            assert_eq!(sa.any(), a.contains(&true));
            assert_eq!(sa.all(), !a.contains(&false));
            assert_eq!(
                Selection::from_indices(len, &indices(&a)).unwrap(),
                sa,
                "from_indices"
            );
            assert_eq!((&sa & &sb).to_indices(), indices(&model(|x, y| x & y)));
            assert_eq!((&sa | &sb).to_indices(), indices(&model(|x, y| x | y)));
            assert_eq!((&sa ^ &sb).to_indices(), indices(&model(|x, y| x ^ y)));
            assert_eq!(sa.andnot(&sb).to_indices(), indices(&model(|x, y| x & !y)));
            assert_eq!((!&sa).to_indices(), indices(&model(|x, _| !x)));
            let mut c = sa.clone();
            c |= &sb;
            c &= &sa;
            assert_eq!(c, sa, "absorption");
            for s in [&sa, &(!&sa), &(&sa ^ &sb)] {
                assert_eq!(&Selection::decode(&s.encode(), s.len()).unwrap(), s);
                assert_eq!(Selection::from_words(len, s.words().to_vec()).unwrap(), *s);
            }
            if len > 0 {
                let i = rng.below(len);
                let mut s = sa.clone();
                s.set(i, !a[i]);
                assert_eq!(s.get(i), !a[i]);
                assert_eq!(
                    s.count(),
                    sa.count() + usize::from(!a[i]) - usize::from(a[i])
                );
            }
        }
    }
}

#[test]
fn predicates_compose_with_set_ops() {
    let mut rng = Rng(42);
    let n = 10_000;
    let expr: Vec<f32> = (0..n)
        .map(|_| {
            if rng.below(10) == 0 {
                f32::NAN
            } else {
                (rng.unit() * 10.0) as f32
            }
        })
        .collect();
    let codes: Vec<i32> = (0..n).map(|_| rng.below(12) as i32 - 1).collect();
    let high = select(&expr, &Predicate::Gt(7.5), true);
    let cats = select(&codes, &Predicate::In(vec![2, 5, -1]), true);
    let both = &high & &cats;
    let want: Vec<u32> = (0..n as u32)
        .filter(|&i| expr[i as usize] > 7.5 && [2, 5, -1].contains(&codes[i as usize]))
        .collect();
    assert_eq!(both.to_indices(), want);
    let nan = select(&expr, &Predicate::IsNan, false);
    assert_eq!(nan.not(), select(&expr, &Predicate::NotNan, false));
}

struct Case {
    name: &'static str,
    len: usize,
    ranges: Vec<(usize, usize)>,
    indices: Vec<u32>,
}

impl Case {
    fn selection(&self) -> Selection {
        let mut s = Selection::from_indices(self.len, &self.indices).unwrap();
        for &(a, b) in &self.ranges {
            s.set_range(a..b, true);
        }
        s
    }
}

/// The fixture cases: one per container type and the masks selections typically produce.
fn cases() -> Vec<Case> {
    let mut rng = Rng(7);
    let chunk = 1 << 16;
    let scatter: Vec<u32> = {
        let mut v: Vec<u32> = (0..400).map(|_| rng.below(200_000) as u32).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    // A lasso over rows in arbitrary order selects a random ~10% of them.
    let lasso: Vec<u32> = (0..70_000u32).filter(|_| rng.below(10) == 0).collect();
    vec![
        Case {
            name: "zero_length",
            len: 0,
            ranges: vec![],
            indices: vec![],
        },
        Case {
            name: "none",
            len: 200_000,
            ranges: vec![],
            indices: vec![],
        },
        Case {
            name: "all",
            len: 200_000,
            ranges: vec![(0, 200_000)],
            indices: vec![],
        },
        Case {
            name: "sparse_scatter",
            len: 200_000,
            ranges: vec![],
            indices: scatter,
        },
        Case {
            name: "lasso_unordered",
            len: 70_000,
            ranges: vec![],
            indices: lasso,
        },
        Case {
            name: "clustered_predicate",
            len: 200_000,
            ranges: vec![
                (100, 2_000),
                (50_000, 50_001),
                (60_000, 90_000),
                (131_071, 131_073),
                (150_000, 199_999),
            ],
            indices: vec![],
        },
        Case {
            name: "every_container",
            len: 3 * chunk + 17,
            ranges: vec![(chunk, 2 * chunk), (2 * chunk + 10, 2 * chunk + 4000)],
            indices: (0..3000u32)
                .map(|i| i * 21)
                .chain([3, 7, 3 * chunk as u32 + 16])
                .collect(),
        },
    ]
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn list<T: std::fmt::Display>(v: impl IntoIterator<Item = T>) -> String {
    v.into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn fixture_json() -> String {
    let mut out = String::from("{\n  \"format_version\": 1,\n  \"cases\": [\n");
    let cases = cases();
    for (k, c) in cases.iter().enumerate() {
        let s = c.selection();
        out += &format!(
            "    {{\n      \"name\": \"{}\",\n      \"len\": {},\n      \"count\": {},\n      \
             \"ranges\": [{}],\n      \"indices\": [{}],\n      \"encoded\": \"{}\"\n    }}{}\n",
            c.name,
            c.len,
            s.count(),
            list(c.ranges.iter().map(|(a, b)| format!("[{a},{b}]"))),
            list(&c.indices),
            hex(&s.encode()),
            if k + 1 < cases.len() { "," } else { "" }
        );
    }
    out + "  ]\n}\n"
}

#[test]
fn cross_language_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/selections.json"
    );
    let want = fixture_json();
    if std::env::var_os("DATASHADER_REGEN_FIXTURES").is_some() {
        std::fs::write(path, &want).unwrap();
    }
    let have = std::fs::read_to_string(path)
        .expect("missing fixture; run with DATASHADER_REGEN_FIXTURES=1 to write it");
    assert!(
        have == want,
        "{path} is out of date; the encoding changed or the fixture was edited. If the format \
         change is intended, bump FORMAT_VERSION and regenerate with DATASHADER_REGEN_FIXTURES=1"
    );
    for c in cases() {
        let s = c.selection();
        assert_eq!(
            Selection::decode(&s.encode(), s.len()).unwrap(),
            s,
            "{}",
            c.name
        );
    }
}
