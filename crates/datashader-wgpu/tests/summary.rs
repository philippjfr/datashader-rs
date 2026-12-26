//! The summary pass of mixing.wgsl against datashader-core's `mixing::summary` of the same
//! count_cat aggregate. Skips without a usable adapter.

use datashader_core::mixing::summary as core_summary;
use datashader_wgpu::{count_cat, summary, Canvas, Context, Points, SummaryKind};

fn ctx() -> Option<Context> {
    match Context::new() {
        Ok(c)
            if c.adapter_info().name.contains("Paravirtual")
                && std::env::var_os("DATASHADER_WGPU_FORCE_TESTS").is_none() =>
        {
            eprintln!("skipping GPU tests on a paravirtual device");
            None
        }
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipping GPU tests: {e}");
            None
        }
    }
}

// Clustered points, so pixels range from empty through sparse and mixed to dense and pure.
fn points(n: usize, ncat: usize) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
    let mut state = 0x9e37_79b9_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32
    };
    let (mut x, mut y, mut codes) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let cluster = (i % 7) as f32;
        let spread = 0.02 + 0.1 * next();
        x.push(cluster / 7.0 + spread * (next() - 0.5));
        y.push((cluster * 3.0 % 7.0) / 7.0 + spread * (next() - 0.5));
        let pure = (cluster as usize) % ncat;
        codes.push(if next() < 0.6 {
            pure
        } else {
            (next() * ncat as f32) as usize % ncat
        } as i32);
    }
    (x, y, codes)
}

#[test]
fn summary_matches_core() {
    let Some(ctx) = ctx() else { return };
    for ncat in [1usize, 2, 5] {
        let (x, y, codes) = points(200_000, ncat);
        let pts = Points::new(&ctx, &x, &y, None)
            .unwrap()
            .with_codes(&ctx, &codes)
            .unwrap();
        let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 211, 97).unwrap();
        let (counts, _) = count_cat(&ctx, &pts, ncat, &canvas).unwrap();
        let n = 211 * 97;
        let kind = SummaryKind::Predominance;
        let want = core_summary(&counts.data, ncat, kind, false).unwrap();
        let (got, _) = summary(&ctx, &pts, ncat, &canvas, kind).unwrap();
        assert_eq!(got, want, "predominance, ncat {ncat}");
        assert!(want[..n].iter().any(|&t| t > 50) && want[..n].contains(&0));
        assert!(ncat == 1 || want[n..2 * n].iter().any(|&o| o > 0));
        let kind = SummaryKind::Entropy;
        let want = core_summary(&counts.data, ncat, kind, false).unwrap();
        let (got, _) = summary(&ctx, &pts, ncat, &canvas, kind).unwrap();
        assert_eq!(got.len(), 2 * n);
        assert_eq!(&got[..n], &want[..n], "totals, ncat {ncat}");
        for i in 0..n {
            // The kernel computes the entropy in f32.
            let (a, b) = (got[n + i], want[n + i]);
            assert!(
                a.abs_diff(b) <= 1,
                "entropy of pixel {i}: {a} vs {b}, ncat {ncat}"
            );
        }
    }
}

#[test]
fn summary_refuses_too_many_categories() {
    let Some(ctx) = ctx() else { return };
    let pts = Points::new(&ctx, &[0.5f32], &[0.5], None)
        .unwrap()
        .with_codes(&ctx, &[0])
        .unwrap();
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 4, 4).unwrap();
    assert!(summary(&ctx, &pts, 257, &canvas, SummaryKind::Predominance).is_err());
}

#[test]
fn entropy_scale_matches_core() {
    assert_eq!(
        datashader_wgsl::ENTROPY_SCALE,
        datashader_core::mixing::ENTROPY_SCALE
    );
}
