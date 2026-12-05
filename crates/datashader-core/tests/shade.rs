//! Shading and spreading on small hand-checked cases; the Python and WASM suites compare
//! larger aggregates with datashader's transfer functions.

use datashader_core::shade::{
    normalize, pack, set_background, shade, shade_categorical, Cells, Colormap, How, ShadeOptions,
};
use datashader_core::spread::{
    dynspread, dynspread_image, spread, spread_image, ArrayOp, ImageOp, SpreadMask,
};

fn opts(how: How) -> ShadeOptions {
    ShadeOptions {
        how,
        ..ShadeOptions::default()
    }
}

#[test]
fn linear_ramp() {
    let counts = [0u32, 1, 3, 5];
    let cmap = Colormap::Ramp(vec![[0, 0, 0], [200, 100, 0]]);
    let img = shade(Cells::U32(&counts), 2, 2, &cmap, &opts(How::Linear)).unwrap();
    // Offset by the minimum 1: 0, 2 and 4 out of a span of 4.
    assert_eq!(
        img.data,
        vec![
            0,
            pack(0, 0, 0, 255),
            pack(100, 50, 0, 255),
            pack(200, 100, 0, 255)
        ]
    );
}

#[test]
fn eq_hist_counts_are_exact() {
    let counts = [0u32, 1, 1, 2, 10];
    let n = normalize(Cells::U32(&counts), How::EqHist, None, false)
        .unwrap()
        .unwrap();
    assert!(n.values[0].is_nan());
    assert_eq!(&n.values[1..], &[0.5, 0.5, 0.75, 1.0]);
    assert_eq!(n.span, (0.5, 1.0));
    assert_eq!(n.discrete_levels, Some(3));
}

#[test]
fn float_nan_is_empty_and_span_clips() {
    let v = [f64::NAN, -1.0, 0.5, 3.0];
    let o = ShadeOptions {
        how: How::Linear,
        span: Some((0.0, 1.0)),
        ..ShadeOptions::default()
    };
    let n = normalize(Cells::F64(&v), o.how, o.span, false)
        .unwrap()
        .unwrap();
    assert!(n.values[0].is_nan());
    assert_eq!(&n.values[1..], &[0.0, 0.5, 1.0]);
    assert_eq!(n.span, (0.0, 1.0));
    let alpha = shade(Cells::F64(&v), 1, 4, &Colormap::Alpha([255, 0, 0]), &o).unwrap();
    assert_eq!(alpha.data[0] >> 24, 0);
    assert_eq!(alpha.data[1] >> 24, 40);
    assert_eq!(alpha.data[3] >> 24, 255);
}

#[test]
fn all_empty_is_transparent() {
    let cmap = Colormap::Ramp(vec![[1, 2, 3]]);
    let img = shade(Cells::U32(&[0; 6]), 2, 3, &cmap, &opts(How::EqHist)).unwrap();
    assert_eq!(img.data, vec![0; 6]);
}

#[test]
fn categorical_mixes_colours() {
    // One pixel with 3 red and 1 blue, one empty.
    let counts = [3u32, 1, 0, 0];
    let colors = [[255, 0, 0], [0, 0, 255]];
    let img = shade_categorical(&counts, 1, 2, 2, &colors, None, &opts(How::Linear)).unwrap();
    assert_eq!(img.data[0], pack(191, 0, 63, 255));
    // Empty pixels keep the mean colour with alpha 0, as datashader does.
    assert_eq!(img.data[1], pack(127, 0, 127, 0));
}

#[test]
fn errors() {
    let cmap = Colormap::Ramp(vec![[0, 0, 0]]);
    let span = ShadeOptions {
        span: Some((0.0, 1.0)),
        ..ShadeOptions::default()
    };
    assert!(shade(Cells::U32(&[1]), 1, 1, &cmap, &span).is_err());
    assert!(shade(Cells::U32(&[1, 2]), 1, 1, &cmap, &opts(How::Log)).is_err());
    assert!(shade(
        Cells::U32(&[1]),
        1,
        1,
        &Colormap::Ramp(vec![]),
        &opts(How::Log)
    )
    .is_err());
    assert!("sqrt".parse::<How>().is_err());
    assert!(SpreadMask::circle(1000).is_err());
}

#[test]
fn spread_image_over() {
    let red = pack(255, 0, 0, 255);
    let half_blue = pack(0, 0, 255, 128);
    let mut img = vec![0u32; 9];
    img[0] = red;
    img[1] = half_blue;
    let m = SpreadMask::square(1).unwrap();
    let out = spread_image(&img, 3, 3, &m, ImageOp::Over, false).unwrap();
    // Pixel 2 is reached only by the blue source, pixel 6 by nothing.
    assert_eq!(out[2], half_blue);
    assert_eq!(out[6], 0);
    // Pixel 4 gets red first, then blue over it.
    assert_eq!(out[4], ImageOp::Over.apply(half_blue, red));
    assert_eq!(
        out,
        spread_image(&img, 3, 3, &m, ImageOp::Over, true).unwrap()
    );
}

#[test]
fn spread_categories_separately() {
    // 1x3 pixels, 2 categories.
    let data = [1u32, 0, 0, 0, 0, 2];
    let m = SpreadMask::square(1).unwrap();
    let out = spread(&data, 1, 3, 2, &m, ArrayOp::Add, false).unwrap();
    assert_eq!(out, vec![1, 0, 1, 2, 0, 2]);
}

#[test]
fn dynspread_picks_radius() {
    let mut data = vec![0u32; 100];
    data[0] = 1;
    data[99] = 1;
    let (_, px) = dynspread(&data, 10, 10, 1, 0.5, 3, "circle", ArrayOp::Add, false).unwrap();
    assert_eq!(px, 3);
    data[1] = 1;
    let (_, px) = dynspread(&data, 10, 10, 1, 0.5, 3, "circle", ArrayOp::Add, false).unwrap();
    // Two of three pixels have a neighbour within radius 2 already.
    assert_eq!(px, 0);
    let (img, px) = dynspread_image(&[0; 4], 2, 2, 0.5, 3, "square", ImageOp::Over, false).unwrap();
    assert_eq!((img, px), (vec![0; 4], 0));
}

#[test]
fn background() {
    let mut img = vec![0, pack(255, 0, 0, 255), pack(255, 255, 255, 51)];
    set_background(&mut img, [0, 0, 0]);
    assert_eq!(
        img,
        vec![
            pack(0, 0, 0, 255),
            pack(255, 0, 0, 255),
            pack(51, 51, 51, 255)
        ]
    );
}

#[test]
fn infinite_values_do_not_panic() {
    let data = [f64::NAN, 1.0, f64::INFINITY, 3.0];
    let cmap = Colormap::Ramp(vec![[255, 255, 255], [0, 0, 0]]);
    for how in [How::Linear, How::Log, How::Cbrt] {
        shade(Cells::F64(&data), 2, 2, &cmap, &opts(how)).unwrap();
    }
    assert!(shade(Cells::F64(&data), 2, 2, &cmap, &opts(How::EqHist)).is_err());
    assert!(normalize(Cells::F64(&data), How::EqHist, None, false).is_err());
    // Finite f32 values whose difference overflows to infinity.
    let wide = [-3e38f32, f32::NAN, 3e38, f32::NAN];
    for how in [How::Linear, How::EqHist] {
        shade(Cells::F32(&wide), 2, 2, &cmap, &opts(how)).unwrap();
    }
}

#[test]
fn empty_categorical() {
    let img = shade_categorical(&[], 0, 0, 3, &[[255, 0, 0]; 3], None, &opts(How::EqHist));
    assert!(img.unwrap().data.is_empty());
}
