//! In its own test binary because the memory limit is process-wide.
mod common;

use datashader_cuda::{set_memory_limit, Canvas, Error, Reduction};

#[test]
fn memory_limit_is_checked_before_allocating() {
    let Some(gpu) = common::gpu() else { return };
    set_memory_limit(1 << 20);
    let big = vec![0.5f64; 100_000];
    assert!(matches!(
        gpu.upload(&big, &big, None),
        Err(Error::Memory(_))
    ));
    let points = gpu
        .upload(&big[..10], &big[..10], Some(&big[..10]))
        .unwrap();
    let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 1000, 1000).unwrap();
    for red in Reduction::ALL {
        assert!(matches!(
            gpu.aggregate(red, &points, &canvas),
            Err(Error::Memory(_))
        ));
    }
    let small = Canvas::new((0.0, 1.0), (0.0, 1.0), 100, 100).unwrap();
    assert!(gpu.aggregate(Reduction::Mean, &points, &small).is_ok());
    let codes = gpu.upload_codes(&[0; 10]).unwrap();
    assert!(matches!(
        gpu.count_cat(&points, &codes, 1000, &small),
        Err(Error::Memory(_))
    ));
    set_memory_limit(2 << 30);
}
