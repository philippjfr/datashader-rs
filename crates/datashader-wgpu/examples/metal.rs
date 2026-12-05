//! Compares datashader-wgpu on wgpu's Metal backend with datashader-metal on resident data
//! (PLAN.md K7). macOS only.
//!
//! cargo run -p datashader-wgpu --release --example metal -- [n ...]
//!
//! Uploads are timed separately (median of 5). Both sides then upload once and are timed per call, wall clock from request to a decoded
//! host grid (dispatch, wait, readback), median of the runs. The GPU column is kernel time:
//! wgpu timestamp queries and Metal's GPUEndTime - GPUStartTime.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("datashader-metal only runs on macOS");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    imp::main()
}

#[cfg(target_os = "macos")]
mod imp {
    use std::time::Instant;

    use datashader_core::{self as core, Options, Output};
    use datashader_metal as metal;
    use datashader_wgpu::{aggregate, Canvas, Context, Points, Reduction};

    const RUNS: usize = 21;
    const UPLOADS: usize = 5;

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// Calls `f` for at least 300 ms so the GPU is at full clocks, then times `RUNS` calls.
    /// `f` returns its kernel and readback times in ms; the result is the medians of wall,
    /// kernel and readback time.
    fn bench<E>(mut f: impl FnMut() -> Result<[f64; 2], E>) -> Result<[f64; 3], E> {
        let t = Instant::now();
        while t.elapsed().as_millis() < 300 {
            f()?;
        }
        let (mut wall, mut gpu, mut read) = (vec![], vec![], vec![]);
        for _ in 0..RUNS {
            let t = Instant::now();
            let [g, r] = f()?;
            wall.push(t.elapsed().as_secs_f64() * 1e3);
            gpu.push(g);
            read.push(r);
        }
        Ok([median(wall), median(gpu), median(read)])
    }

    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
        }
    }

    /// The five gaussian blobs of the datashader-wgpu bench example.
    fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let blobs = [
            (2.0, 2.0, 0.1),
            (2.0, -2.0, 0.4),
            (-2.0, -2.0, 1.0),
            (-2.0, 2.0, 2.0),
            (0.0, 0.0, 3.0),
        ];
        let mut rng = Rng(42);
        let (mut x, mut y, mut v) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for i in 0..n {
            let k = i % blobs.len();
            let (cx, cy, s) = blobs[k];
            x.push(cx + s * rng.normal());
            y.push(cy + s * rng.normal());
            v.push(rng.normal() * 10.0 + k as f64);
        }
        (x, y, v)
    }

    /// Cells whose value differs from core: counts exactly, floats beyond `rel` relative
    /// error, or NaN on one side only.
    fn mismatches(a: &Output, b: &Output, rel: f64) -> usize {
        match (a, b) {
            (Output::U32(a), Output::U32(b)) => a.iter().zip(b).filter(|(a, b)| a != b).count(),
            (Output::F64(a), Output::F64(b)) => a
                .iter()
                .zip(b)
                .filter(|(a, b)| {
                    if a.is_nan() || b.is_nan() {
                        a.is_nan() != b.is_nan()
                    } else {
                        (*a - *b).abs() > rel * a.abs().max(b.abs()).max(1e-12)
                    }
                })
                .count(),
            _ => usize::MAX,
        }
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let sizes: Vec<usize> = std::env::args()
            .skip(1)
            .map(|a| a.parse::<f64>().map(|v| v as usize))
            .collect::<Result<_, _>>()?;
        let sizes = if sizes.is_empty() {
            vec![1_000_000]
        } else {
            sizes
        };
        let wctx = Context::new()?;
        let info = wctx.adapter_info();
        println!(
            "wgpu adapter: {} ({:?}, driver {:?})",
            info.name, info.backend, info.driver_info
        );
        let mctx = metal::ctx()?;
        println!();
        println!("| points | canvas | reduction | metal wall | metal GPU | metal readback | wgpu wall | wgpu GPU | wgpu readback | wgpu / metal (wall) | cells off core (metal / wgpu) |");
        println!("|---|---|---|---|---|---|---|---|---|---|---|");
        for &n in &sizes {
            let (x, y, v) = data(n);
            let (xs, ys, vs) = (
                metal::Src::F64(&x),
                metal::Src::F64(&y),
                metal::Src::F64(&v),
            );
            let upload_metal = || {
                let origin = metal::data_origin(&xs, &ys);
                metal::Points::new(
                    mctx,
                    &xs,
                    &ys,
                    Some(&vs),
                    metal::Mapping::Offset,
                    origin,
                    false,
                )
                .map(|p| p.0)
            };
            let upload_wgpu = || {
                let p = Points::new(&wctx, &x, &y, Some(&v))?;
                wctx.finish()?;
                Ok::<_, datashader_wgpu::Error>(p)
            };
            let (mut mup, mut wup) = (vec![], vec![]);
            for _ in 0..UPLOADS {
                let t = Instant::now();
                drop(upload_metal()?);
                mup.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                drop(upload_wgpu()?);
                wup.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let (mup, wup) = (median(mup), median(wup));
            let mpts = upload_metal()?;
            let wpts = upload_wgpu()?;
            println!(
                "| {n:.0e} | | upload (f64, x y v) | {mup:.2} | | | {wup:.2} | | | {:.2}x | |",
                wup / mup
            );
            let wide = |w, h| Canvas::new((-8.0, 8.0), (-8.0, 8.0), w, h);
            let mut cases = vec![];
            for (w, h) in [(800, 600), (1600, 1200)] {
                for red in [
                    Reduction::Count,
                    Reduction::Sum,
                    Reduction::Mean,
                    Reduction::Max,
                ] {
                    cases.push((format!("{red:?}").to_lowercase(), red, wide(w, h)?));
                }
            }
            cases.push((
                "count, deep zoom".into(),
                Reduction::Count,
                Canvas::new((0.0, 0.01), (0.0, 0.01), 800, 600)?,
            ));
            for (name, red, canvas) in &cases {
                let (w, h) = (canvas.width(), canvas.height());
                let req = metal::Request {
                    red: *red,
                    strategy: metal::Strategy::AUTO,
                    canvas: *canvas,
                };
                let [mwall, mgpu, mread] = bench(|| {
                    metal::aggregate(mctx, &mpts, &req).map(|r| [r.1.gpu * 1e3, r.1.readback * 1e3])
                })?;
                let [wwall, wgpu_ms, wread] = bench(|| {
                    aggregate(&wctx, &wpts, *red, canvas)
                        .map(|r| [r.1.kernel_ms.unwrap_or(f64::NAN), r.1.readback_ms])
                })?;
                let vals = (*red != Reduction::Count).then_some(&v[..]);
                let want = core::aggregate(*red, &x, &y, vals, canvas, &Options::parallel())?;
                let mgot = metal::aggregate(mctx, &mpts, &req)?.0;
                let wgot = aggregate(&wctx, &wpts, *red, canvas)?.0;
                let rel = 1e-3;
                println!(
                    "| {n:.0e} | {w}x{h} | {name} | {mwall:.2} | {mgpu:.2} | {mread:.2} | {wwall:.2} | {wgpu_ms:.2} | {wread:.2} | {:.2}x | {} / {} |",
                    wwall / mwall,
                    mismatches(&want.data, &mgot, rel),
                    mismatches(&want.data, &wgot.data, rel),
                );
            }
            // Worst case for atomic contention: every point in one cell.
            let zeros = vec![0.0_f64; n];
            let zs = metal::Src::F64(&zeros);
            let (mhot, _) = metal::Points::new(
                mctx,
                &zs,
                &zs,
                Some(&vs),
                metal::Mapping::Offset,
                (0.0, 0.0),
                false,
            )?;
            let whot = Points::new(&wctx, &zeros, &zeros, Some(&v))?;
            let canvas = wide(800, 600)?;
            let req = metal::Request {
                red: Reduction::Mean,
                strategy: metal::Strategy::AUTO,
                canvas,
            };
            let [mwall, mgpu, mread] = bench(|| {
                metal::aggregate(mctx, &mhot, &req).map(|r| [r.1.gpu * 1e3, r.1.readback * 1e3])
            })?;
            let [wwall, wgpu_ms, wread] = bench(|| {
                aggregate(&wctx, &whot, Reduction::Mean, &canvas)
                    .map(|r| [r.1.kernel_ms.unwrap_or(f64::NAN), r.1.readback_ms])
            })?;
            println!(
                "| {n:.0e} | 800x600 | mean, all in one cell | {mwall:.2} | {mgpu:.2} | {mread:.2} | {wwall:.2} | {wgpu_ms:.2} | {wread:.2} | {:.2}x | |",
                wwall / mwall,
            );
            drop((whot, mhot, zeros));
            drop(wpts);
            drop(mpts);
            wctx.release_scratch();
        }
        Ok(())
    }
}
