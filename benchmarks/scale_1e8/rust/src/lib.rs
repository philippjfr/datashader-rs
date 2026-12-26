//! Shared helpers: .npy loading, timing and memory readings.

use rayon::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

pub const CANVASES: [(usize, usize); 2] = [(800, 600), (1600, 1200)];
pub const RANGE: (f64, f64) = (-8.0, 8.0);
pub const REPS: usize = 5;

pub trait Dtype: Copy + Default {
    const DESCR: &'static str;
}
impl Dtype for f64 {
    const DESCR: &'static str = "<f8";
}
impl Dtype for f32 {
    const DESCR: &'static str = "<f4";
}
impl Dtype for i32 {
    const DESCR: &'static str = "<i4";
}

pub fn data_dir() -> PathBuf {
    std::env::var_os("BENCH_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join("scratch/bench-1e8"))
}

/// Reads a 1-D little-endian C-order .npy array; `limit` keeps only the first rows.
pub fn load<T: Dtype>(name: &str, limit: Option<usize>) -> Vec<T> {
    let path = data_dir().join(format!("{name}.npy"));
    let mut f = File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut pre = [0u8; 10];
    f.read_exact(&mut pre).unwrap();
    assert_eq!(&pre[..6], b"\x93NUMPY");
    let hlen = match pre[6] {
        1 => u16::from_le_bytes([pre[8], pre[9]]) as usize,
        _ => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b).unwrap();
            u32::from_le_bytes([pre[8], pre[9], b[0], b[1]]) as usize
        }
    };
    let mut h = vec![0u8; hlen];
    f.read_exact(&mut h).unwrap();
    let h = String::from_utf8(h).unwrap();
    assert!(
        h.contains(&format!("'descr': '{}'", T::DESCR)),
        "{name}: {h}"
    );
    assert!(h.contains("'fortran_order': False"), "{name}: {h}");
    let shape = &h[h.find("'shape': (").unwrap() + 10..];
    let n: usize = shape[..shape.find(',').unwrap()].trim().parse().unwrap();
    let n = limit.map_or(n, |l| l.min(n));
    let mut v = vec![T::default(); n];
    // SAFETY: T is a plain numeric type, every bit pattern is valid.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>())
    };
    f.read_exact(bytes).unwrap();
    v
}

/// Point count from the first argument (default: all rows).
pub fn limit_arg() -> Option<usize> {
    std::env::args()
        .nth(1)
        .map(|a| a.parse::<f64>().expect("point count") as usize)
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median wall time in ms of `REPS` runs after one warm-up.
pub fn time<R>(mut f: impl FnMut() -> R) -> f64 {
    std::hint::black_box(f());
    median(
        (0..REPS)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(f());
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

fn status(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

/// Peak resident set size of this process in MB.
pub fn peak_rss_mb() -> f64 {
    status("VmHWM:")
}

/// Packs row predicate results into 64-row bitmask words over rayon and returns the set-bit count.
pub fn par_mask(n: usize, words: &mut [u64], pred: impl Fn(usize) -> bool + Sync) -> usize {
    words
        .par_iter_mut()
        .enumerate()
        .map(|(w, word)| {
            let (lo, hi) = (w * 64, ((w + 1) * 64).min(n));
            let mut bits = 0u64;
            for i in lo..hi {
                if pred(i) {
                    bits |= 1 << (i - lo);
                }
            }
            *word |= bits;
            bits.count_ones() as usize
        })
        .sum()
}

/// Runs `f` once and returns the extra peak memory it held, in MB. Only measured when
/// `MALLOC_MMAP_THRESHOLD_` is set (run.sh does that in a separate pass): otherwise glibc keeps
/// freed blocks resident and reuses them, so the reading is too low. With it set, every large
/// allocation faults in fresh pages, which slows the timings, hence the separate pass.
pub fn extra_peak_mb<R>(f: impl FnOnce() -> R) -> f64 {
    if std::env::var_os("MALLOC_MMAP_THRESHOLD_").is_none() {
        return f64::NAN;
    }
    let base = rss_mb();
    std::fs::write("/proc/self/clear_refs", "5").expect("reset VmHWM");
    std::hint::black_box(f());
    peak_rss_mb() - base
}

pub fn rss_mb() -> f64 {
    status("VmRSS:")
}

pub fn header(title: &str) {
    println!(
        "\n## {title}\n\n{} CPU threads, rayon pool {}, RSS {:.0} MB",
        std::thread::available_parallelism().map_or(1, |n| n.get()),
        rayon::current_num_threads(),
        rss_mb()
    );
}
