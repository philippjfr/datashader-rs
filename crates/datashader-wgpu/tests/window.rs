//! Time windows on the GPU against datashader-core's `TimeColumn`: the same rows bit for bit
//! at every window edge and in every unit, and windowed aggregates equal to aggregating the
//! selected rows on the CPU. Skips without a GPU.

mod common;

use std::sync::OnceLock;

use common::{ctx, Rng};
use datashader_core::selection::{
    aggregate_selected, Selection, TimeColumn, TimeUnit, TimeWindow, NAT,
};
use datashader_core::Options;
use datashader_wgpu::{
    aggregate_filtered, Canvas, Combine, Context, Filter, Mask, Points, Reduction, Windower,
};

fn windower(ctx: &'static Context) -> &'static Windower {
    static W: OnceLock<Windower> = OnceLock::new();
    W.get_or_init(|| Windower::new(ctx))
}

/// Times that straddle the edges a window in any unit can have: whole seconds,
/// milliseconds and microseconds +-1, the 32-bit word boundary of the GPU planes, decades
/// apart (1970 to 2100 in nanoseconds crosses 2^62) and the int64 extremes and NaT.
fn edge_times() -> Vec<i64> {
    let mut t = vec![NAT, NAT + 1, i64::MAX, i64::MAX - 1, 0, -1, 1];
    let bases = [
        1_000,
        1_000_000,
        1_000_000_000,
        (1 << 32) - 1,
        1 << 32,
        1_704_067_200,             // 2024-01-01 in s
        1_704_067_200_000,         // in ms
        1_704_067_200_000_000,     // in us
        1_704_067_200_000_000_000, // in ns
        4_102_444_800_000_000_000, // 2100-01-01 in ns
    ];
    for b in bases {
        for d in -3..=3 {
            t.push(b + d);
            t.push(-b + d);
            t.push(b + d * 1_000);
            t.push(b + d * 1_000_000);
        }
    }
    t
}

#[test]
fn window_rows_match_core_at_the_edges() {
    let Some(ctx) = ctx() else { return };
    let w = windower(ctx);
    let times = edge_times();
    let n = times.len();
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    for unit in TimeUnit::ALL {
        let pts = Points::new(ctx, &x, &x, None)
            .unwrap()
            .with_times(ctx, &times, unit)
            .unwrap();
        assert_eq!(pts.time_unit(), Some(unit));
        let col = TimeColumn::new(&times, unit);
        let mut bounds: Vec<i64> = times.iter().copied().filter(|&t| t != NAT).collect();
        bounds.sort_unstable();
        bounds.dedup();
        for wu in TimeUnit::ALL {
            for (i, &a) in bounds.iter().enumerate().step_by(7) {
                let b = bounds[(i * 13 + 5) % bounds.len()];
                for win in [
                    TimeWindow::between(a, b, wu),
                    TimeWindow::between(a, a.saturating_add(1), wu),
                    TimeWindow::before(a, wu),
                    TimeWindow::after(a, wu),
                ] {
                    let got = w.select(ctx, &pts, &win).unwrap();
                    assert_eq!(got, col.select(&win, false), "{unit} {win:?}");
                }
            }
        }
    }
}

#[test]
fn windowed_aggregation_matches_the_cpu() {
    let Some(ctx) = ctx() else { return };
    let w = windower(ctx);
    let n = 200_003;
    let mut rng = Rng(7);
    let x: Vec<f32> = (0..n).map(|_| rng.next() as f32).collect();
    let y: Vec<f32> = (0..n).map(|_| rng.next() as f32).collect();
    // A week of events in milliseconds, unsorted, with some NaT.
    let t0 = 1_704_067_200_000_i64;
    let times: Vec<i64> = (0..n)
        .map(|i| {
            if i % 997 == 0 {
                NAT
            } else {
                t0 + (rng.next() * 7.0 * 86_400_000.0) as i64
            }
        })
        .collect();
    let pts = Points::new(ctx, &x, &y, None)
        .unwrap()
        .with_times(ctx, &times, TimeUnit::Millis)
        .unwrap();
    let col = TimeColumn::new(&times, TimeUnit::Millis);
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 64, 48).unwrap();
    let mut some = Selection::new(n);
    some.set_range(n / 4..n / 2, true);
    let mut mask = Mask::new(ctx, &some).unwrap();
    for day in 0..7 {
        let win = TimeWindow::between(
            t0 + day * 86_400_000,
            t0 + (day + 1) * 86_400_000,
            TimeUnit::Millis,
        );
        for combine in [Combine::Replace, Combine::And, Combine::AndNot] {
            mask.update(ctx, &some).unwrap();
            w.apply(ctx, &pts, &win, &mut mask, combine).unwrap();
            let rows = col.select(&win, false);
            let want_rows = match combine {
                Combine::Replace => rows,
                Combine::And => &rows & &some,
                Combine::AndNot => rows.andnot(&some),
            };
            assert_eq!(mask.read(ctx).unwrap(), want_rows);
            let (got, _) = aggregate_filtered(
                ctx,
                &pts,
                Reduction::Count,
                &canvas,
                Filter::Selected(&mask),
            )
            .unwrap();
            let want = aggregate_selected(
                Reduction::Count,
                &x,
                &y,
                None,
                &want_rows,
                &canvas,
                &Options::default(),
            )
            .unwrap();
            assert_eq!(got.data, want.data, "day {day} {combine:?}");
        }
    }
}

#[test]
fn points_without_times_refuse_a_window() {
    let Some(ctx) = ctx() else { return };
    let pts = Points::new(ctx, &[0.0_f32], &[0.0], None).unwrap();
    let mut mask = Mask::new(ctx, &Selection::new(1)).unwrap();
    let win = TimeWindow::all(TimeUnit::Seconds);
    assert!(windower(ctx)
        .apply(ctx, &pts, &win, &mut mask, Combine::Replace)
        .is_err());
}
