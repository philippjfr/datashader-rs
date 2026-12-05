//! `pack_polygon` on the CPU: select.wgsl's `in_polygon` replayed in f32 over the packed
//! buffers must agree with the f64 even-odd rule away from the boundary, so a strip that misses
//! an edge fails here without a GPU. js/datashader-js/tests/node/gpu_select.test.mjs runs the
//! same checks on the JS port and pins the same small packing.

use datashader_wgsl::{pack_polygon, split, PackedPolygon};

fn edges_of(rings: &[Vec<[f64; 2]>]) -> Vec<[f64; 4]> {
    let mut out = Vec::new();
    for ring in rings {
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            out.push(if a[1] <= b[1] {
                [a[0], a[1], b[0], b[1]]
            } else {
                [b[0], b[1], a[0], a[1]]
            });
        }
    }
    out
}

fn contains(edges: &[[f64; 4]], x: f64, y: f64) -> bool {
    let mut inside = false;
    for &[ax, ay, bx, by] in edges {
        if ay <= y && y < by && (bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0.0 {
            inside = !inside;
        }
    }
    inside
}

/// select.wgsl's `in_polygon` for a point stored as f32 offset `p` plus residual `r`.
fn kernel(pk: &PackedPolygon, p: [f32; 2], r: [f32; 2]) -> bool {
    if pk.nstrips == 0 {
        return false;
    }
    let diff = |p: f32, r: f32, q: f32, q_lo: f32| (p - q) + (r - q_lo);
    let s = (((p[1] - pk.sy0) * pk.sscale).floor().max(0.0) as u32).min(pk.nstrips - 1) as usize;
    let mut inside = false;
    for &e in &pk.strips[pk.strips[s] as usize..pk.strips[s + 1] as usize] {
        let h = &pk.edges[8 * e as usize..8 * e as usize + 4];
        let l = &pk.edges[8 * e as usize + 4..8 * e as usize + 8];
        let ty = diff(p[1], r[1], h[1], l[1]);
        let tb = diff(p[1], r[1], h[2], l[2]);
        if ty >= 0.0 && tb < 0.0 {
            let tx = diff(p[0], r[0], h[0], l[0]);
            if h[3] * ty - tx * l[3] > 0.0 {
                inside = !inside;
            }
        }
    }
    inside
}

fn seg_dist(e: &[f64; 4], x: f64, y: f64) -> f64 {
    let (dx, dy) = (e[2] - e[0], e[3] - e[1]);
    let t = (((x - e[0]) * dx + (y - e[1]) * dy) / (dx * dx + dy * dy).max(1e-300)).clamp(0.0, 1.0);
    (x - e[0] - t * dx).hypot(y - e[1] - t * dy)
}

fn star(cx: f64, cy: f64, r: f64, k: usize, inner: f64) -> Vec<[f64; 2]> {
    (0..2 * k)
        .map(|i| {
            let a = std::f64::consts::PI * i as f64 / k as f64;
            let rr = if i % 2 == 0 { r } else { inner * r };
            [cx + rr * a.cos(), cy + rr * a.sin()]
        })
        .collect()
}

/// Random points over `[x0, x0 + w] x [y0, y0 + w]` stored relative to `origin` with residuals;
/// returns how many disagree with f64, after asserting none is farther than `tol` from an edge.
fn check(rings: &[Vec<[f64; 2]>], origin: (f64, f64), x0: f64, y0: f64, w: f64, tol: f64) -> usize {
    let edges = edges_of(rings);
    let pk = pack_polygon(&edges, origin);
    assert!(pk.nstrips >= 1);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut differ = 0;
    for _ in 0..200_000 {
        let (x, y) = (x0 + rand() * w, y0 + rand() * w);
        let (px, rx) = split(x - origin.0);
        let (py, ry) = split(y - origin.1);
        let want = contains(&edges, x, y);
        if kernel(&pk, [px, py], [rx, ry]) != want {
            let d = edges
                .iter()
                .map(|e| seg_dist(e, x, y))
                .fold(f64::INFINITY, f64::min);
            assert!(
                d <= tol,
                "({x}, {y}) inside={want} is {d} from the boundary"
            );
            differ += 1;
        }
    }
    differ
}

#[test]
fn many_edges_use_every_strip() {
    let ring = star(0.45, 0.55, 0.5, 1500, 0.9);
    let pk = pack_polygon(&edges_of(std::slice::from_ref(&ring)), (0.0, 0.0));
    assert!(pk.nstrips > 100, "{}", pk.nstrips);
    assert_eq!(check(&[ring], (0.0, 0.0), 0.0, 0.0, 1.0, 1e-6), 0);
}

#[test]
fn holes_far_from_the_origin_and_deep_zoom() {
    for (x0, y0, w, origin) in [
        (0.0, 0.0, 1.0, (0.0, 0.0)),
        (1.0e6 + 0.123, -2.5e5 - 0.456, 1000.0, (1.0e6, -2.5e5)),
        (5e5, 5e5, 1e-3, (0.0, 0.0)),
        (-3.0, 7.0, 2.0, (-3.0, 7.0)),
    ] {
        let (cx, cy) = (x0 + 0.45 * w, y0 + 0.55 * w);
        let rings = [
            star(cx, cy, 0.45 * w, 40, 0.45),
            star(cx, cy, 0.15 * w, 25, 0.45),
        ];
        let tol = (x0.abs().max(y0.abs()).max(w)) * 2f64.powi(-36);
        let differ = check(&rings, origin, x0, y0, w, tol);
        assert!(differ <= 2, "{differ} rows differ at {x0}, {y0}");
    }
}

#[test]
fn packing_is_pinned() {
    // The JS port (packPolygon) asserts the same arrays.
    let ring = vec![[0.0, 0.0], [4.0, 1.0], [3.0, 4.0], [1.0, 3.0]];
    let pk = pack_polygon(&edges_of(&[ring]), (0.5, 0.25));
    assert_eq!(
        (pk.nedges, pk.nstrips, pk.sy0, pk.sscale),
        (4, 4, -0.25, 1.0)
    );
    assert_eq!(
        pk.strips,
        [5, 8, 11, 14, 17, 0, 1, 3, 0, 1, 3, 1, 2, 3, 1, 2, 3]
    );
    assert_eq!(&pk.edges[..8], [-0.5, -0.25, 0.75, 4.0, 0.0, 0.0, 0.0, 1.0]);
}
