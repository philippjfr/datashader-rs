//! Isolated allocator tests for selection stats:
//! - `color_sum_selected` allocates a single colour grid for a sparse selection under Rayon.
//! - `category_counts` and `histogram` propagate counter-buffer allocation failure as `Err`
//!   (both serial and parallel) instead of aborting, without rejecting feasible bucket counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use datashader_core::color_sum::COLOR_SUM_PLANES;
use datashader_core::selection::{category_counts, color_sum_selected, histogram, Selection};
use datashader_core::{Canvas, Options};

struct InstrumentedAlloc;

static FAIL_EXACT_BYTES: AtomicUsize = AtomicUsize::new(0);
static COUNT_EXACT_BYTES: AtomicUsize = AtomicUsize::new(0);
static COUNT_HITS: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for InstrumentedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        if size != 0 && size == FAIL_EXACT_BYTES.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        if size != 0 && size == COUNT_EXACT_BYTES.load(Ordering::Relaxed) {
            COUNT_HITS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        if size != 0 && size == FAIL_EXACT_BYTES.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        if size != 0 && size == COUNT_EXACT_BYTES.load(Ordering::Relaxed) {
            COUNT_HITS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size != 0 && new_size == FAIL_EXACT_BYTES.load(Ordering::Relaxed) {
            return std::ptr::null_mut();
        }
        if new_size != 0 && new_size == COUNT_EXACT_BYTES.load(Ordering::Relaxed) {
            COUNT_HITS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: InstrumentedAlloc = InstrumentedAlloc;

struct ResetGuard;

impl Drop for ResetGuard {
    fn drop(&mut self) {
        FAIL_EXACT_BYTES.store(0, Ordering::Relaxed);
        COUNT_EXACT_BYTES.store(0, Ordering::Relaxed);
    }
}

#[test]
fn sparse_color_sum_selected_allocates_one_grid() {
    let _lock = TEST_LOCK.lock().unwrap();
    let _reset = ResetGuard;

    let n = 400_000usize;
    let x: Vec<f32> = (0..n).map(|i| (i % 100) as f32).collect();
    let y: Vec<f32> = (0..n).map(|i| ((i / 100) % 100) as f32).collect();
    let codes: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
    let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
    let sel = Selection::from_indices(n, &[0, 150_000, 399_999]).unwrap();
    let canvas = Canvas::new((0.0, 100.0), (0.0, 100.0), 100, 100).unwrap();
    let grid_bytes = canvas.cells() * COLOR_SUM_PLANES * std::mem::size_of::<u32>();

    let ser = color_sum_selected(
        &x,
        &y,
        &codes,
        3,
        &colors,
        &sel,
        &canvas,
        &Options::serial(),
    )
    .unwrap();

    let run = || {
        COUNT_HITS.store(0, Ordering::Relaxed);
        COUNT_EXACT_BYTES.store(grid_bytes, Ordering::Relaxed);
        let par = color_sum_selected(
            &x,
            &y,
            &codes,
            3,
            &colors,
            &sel,
            &canvas,
            &Options::parallel(),
        )
        .unwrap();
        let allocs = COUNT_HITS.load(Ordering::Relaxed);
        COUNT_EXACT_BYTES.store(0, Ordering::Relaxed);
        (par, allocs)
    };

    #[cfg(feature = "parallel")]
    let (par, allocs) = {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(run)
    };
    #[cfg(not(feature = "parallel"))]
    let (par, allocs) = run();

    assert_eq!(allocs, 1, "expected 1 grid allocation, got {allocs}");
    assert_eq!(par, ser);
    assert_eq!(par.totals().iter().sum::<u32>(), 3);
}

#[test]
fn stats_propagate_counter_allocation_failure() {
    let _lock = TEST_LOCK.lock().unwrap();
    let _reset = ResetGuard;

    // 4093 * 8 = 32744 bytes: histogram edges (4094 * 8 = 32752 bytes) succeed while the
    // actual counter buffer allocation fails, exercising both serial and Rayon folds.
    const BUCKETS: usize = 4093;
    const COUNTER_BYTES: usize = BUCKETS * std::mem::size_of::<u64>();

    let n = 400_000usize;
    let values = vec![0.5f64; n];
    let codes = vec![0i32; n];
    let sel = Selection::full(n);

    let check = |parallel: bool| {
        FAIL_EXACT_BYTES.store(COUNTER_BYTES, Ordering::Relaxed);
        let cat = category_counts(&codes, BUCKETS, &sel, parallel);
        let hist = histogram(&values, &sel, BUCKETS, (0.0, 1.0), parallel);
        FAIL_EXACT_BYTES.store(0, Ordering::Relaxed);
        assert!(
            cat.is_err(),
            "category_counts(parallel={parallel}) must fail"
        );
        assert!(hist.is_err(), "histogram(parallel={parallel}) must fail");
    };

    check(false);
    #[cfg(feature = "parallel")]
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| check(true));
    }
    #[cfg(not(feature = "parallel"))]
    check(true);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn category_counts_allows_over_2_pow_24_buckets() {
    let _lock = TEST_LOCK.lock().unwrap();
    let _reset = ResetGuard;

    let ncat = (1 << 24) + 1;
    let counts = category_counts(&[0i32], ncat, &Selection::full(1), false).unwrap();
    assert_eq!(counts.len(), ncat);
    assert_eq!(counts[0], 1);
}
