//! Live labeling on the GPU against datashader-core's assign_label. Skips without a GPU.

use std::sync::{Mutex, MutexGuard, OnceLock};

use datashader_core::selection::{assign_label, Selection};
use datashader_core::{self as core, Options};
use datashader_wgpu::{count_cat, Canvas, Context, Error, Labeler, Mask, Points};

/// The shared context and labeler, or `None` without a usable adapter (see tests/mask.rs). The
/// guard serializes the tests so the allocation check is not raced by other tests' buffers.
fn gpu() -> Option<(MutexGuard<'static, ()>, &'static Context, &'static Labeler)> {
    static LOCK: Mutex<()> = Mutex::new(());
    static GPU: OnceLock<Option<(Context, Labeler)>> = OnceLock::new();
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, labeler) = GPU
        .get_or_init(|| match Context::new() {
            Ok(c) => {
                let forced = std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_some();
                if c.adapter_info().name.contains("Paravirtual") && !forced {
                    eprintln!("skipping GPU tests on a paravirtual device");
                    return None;
                }
                let l = Labeler::new(&c);
                Some((c, l))
            }
            Err(e) => {
                eprintln!("skipping GPU tests: {e}");
                None
            }
        })
        .as_ref()?;
    Some((guard, ctx, labeler))
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A selection of about `density / 8` of `n` rows; 8 selects every row.
    fn selection(&mut self, n: usize, density: u64) -> Selection {
        let mut s = Selection::new(n);
        for i in 0..n {
            if self.next() % 8 < density {
                s.insert(i);
            }
        }
        s
    }
}

/// `n` points at the cell centres of a 16 x 16 canvas, so the GPU's f32 mapping bins them
/// exactly like core.
fn points(n: usize) -> (Vec<f64>, Vec<f64>, Canvas) {
    let x = (0..n).map(|i| (i % 16) as f64 + 0.5).collect();
    let y = (0..n).map(|i| (i / 16 % 16) as f64 + 0.5).collect();
    let canvas = Canvas::new((0.0, 16.0), (0.0, 16.0), 16, 16).unwrap();
    (x, y, canvas)
}

#[test]
fn edits_match_core() {
    let Some((_g, ctx, labeler)) = gpu() else {
        return;
    };
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    // The last size crosses a dispatch chunk of the kernel and ends mid-word.
    for n in [1, 31, 32, 33, 1000, 70_001, (1 << 22) + 77] {
        let (x, y, _) = points(n);
        let mut expected: Vec<i32> = (0..n).map(|_| (rng.next() % 6) as i32 - 1).collect();
        let pts = Points::new(ctx, &x, &y, None)
            .unwrap()
            .with_codes(ctx, &expected)
            .unwrap();
        let mut mask = Mask::new(ctx, &Selection::new(n)).unwrap();
        for (density, label) in [(0, 3), (1, 2), (4, -1), (8, 0), (7, 5), (2, i32::MAX)] {
            let sel = rng.selection(n, density);
            mask.update(ctx, &sel).unwrap();
            labeler.assign(ctx, &pts, &mask, label).unwrap();
            assign_label(&mut expected, &sel, label).unwrap();
            let got = pts.read_codes(ctx).unwrap().unwrap();
            assert_eq!(got, expected, "n {n} density {density} label {label}");
        }
    }
}

#[test]
fn count_cat_shows_the_new_labels_without_reuploading() {
    let Some((_g, ctx, labeler)) = gpu() else {
        return;
    };
    let n = 20_000;
    let ncat = 4;
    let (x, y, canvas) = points(n);
    let mut rng = Rng(7);
    let mut labels: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
    let pts = Points::new(ctx, &x, &y, None)
        .unwrap()
        .with_codes(ctx, &labels)
        .unwrap();
    let sel = rng.selection(n, 3);
    let mask = Mask::new(ctx, &sel).unwrap();
    let allocated = ctx.allocated();
    labeler.assign(ctx, &pts, &mask, 3).unwrap();
    assert_eq!(
        ctx.allocated(),
        allocated,
        "assigning a label allocated GPU memory"
    );
    assign_label(&mut labels, &sel, 3).unwrap();
    let (gpu, _) = count_cat(ctx, &pts, ncat, &canvas).unwrap();
    let cpu = core::count_cat(&x, &y, &labels, ncat, &canvas, &Options::serial()).unwrap();
    assert_eq!(gpu.data, cpu.data);
    assert_eq!(
        gpu.data.iter().skip(3).step_by(ncat).sum::<u32>() as usize,
        sel.count()
    );
}

#[test]
fn needs_codes_and_a_matching_mask() {
    let Some((_g, ctx, labeler)) = gpu() else {
        return;
    };
    let (x, y, _) = points(40);
    let plain = Points::new(ctx, &x, &y, None).unwrap();
    let mask = Mask::new(ctx, &Selection::full(40)).unwrap();
    let r = labeler.assign(ctx, &plain, &mask, 1);
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    assert_eq!(plain.read_codes(ctx).unwrap(), None);

    let pts = plain.with_codes(ctx, &[0; 40]).unwrap();
    let short = Mask::new(ctx, &Selection::full(39)).unwrap();
    assert!(labeler.assign(ctx, &pts, &short, 1).is_err());
    assert_eq!(pts.read_codes(ctx).unwrap().unwrap(), [0; 40]);

    let none = Points::new(ctx, &[] as &[f64], &[], None)
        .unwrap()
        .with_codes(ctx, &[])
        .unwrap();
    let empty = Mask::new(ctx, &Selection::new(0)).unwrap();
    labeler.assign(ctx, &none, &empty, 1).unwrap();
    assert_eq!(none.read_codes(ctx).unwrap().unwrap(), [] as [i32; 0]);
}
