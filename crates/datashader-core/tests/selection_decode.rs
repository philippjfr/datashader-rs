//! Decoding untrusted selection bytes: malformed input fails with an error instead of a
//! panic, and a header claiming more rows than the caller allows is rejected before the
//! decoder allocates for them. A counting allocator measures the largest allocation each
//! decode makes on the test's own thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use datashader_core::selection::{Selection, MAX_LEN};

struct Counting;

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = LARGEST.try_with(|m| m.set(m.get().max(layout.size())));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = LARGEST.try_with(|m| m.set(m.get().max(layout.size())));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = LARGEST.try_with(|m| m.set(m.get().max(new_size)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// The result of decoding and the largest single allocation the decode made.
fn decode_measured(bytes: &[u8], max_len: usize) -> (Result<Selection, String>, usize) {
    LARGEST.with(|m| m.set(0));
    let r = Selection::decode(bytes, max_len).map_err(|e| e.to_string());
    (r, LARGEST.with(|m| m.get()))
}

fn header(len: u64) -> Vec<u8> {
    let mut b = b"DSEL\x01\x00\x00\x00".to_vec();
    b.extend_from_slice(&len.to_le_bytes());
    b
}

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
}

#[test]
fn tiny_input_claiming_2_pow_32_rows() {
    let (r, largest) = decode_measured(&header(1 << 32), MAX_LEN);
    assert!(r.unwrap_err().contains("at most"));
    assert!(largest < 1024, "allocated {largest} bytes");
}

#[test]
fn full_chunks_beyond_max_len_are_rejected_before_allocating() {
    // 64 KB of 'full' tags is a valid encoding of 2^32 - 1 selected rows, 512 MB as words.
    let mut b = header(MAX_LEN as u64);
    b.resize(16 + MAX_LEN.div_ceil(1 << 16), 1);
    let (r, largest) = decode_measured(&b, 5_000_000);
    let err = r.unwrap_err();
    assert!(err.contains("more than the 5000000 allowed"), "{err}");
    assert!(largest < 1024, "allocated {largest} bytes");

    // The same shape at a length the caller allows decodes, allocating only its words.
    let len = 1 << 22;
    let mut b = header(len as u64);
    b.resize(16 + (len >> 16), 1);
    let (r, largest) = decode_measured(&b, len);
    assert_eq!(r.unwrap().count(), len);
    assert!(largest <= len / 8 + 1024, "allocated {largest} bytes");
}

#[test]
fn length_without_chunk_bytes_is_rejected_before_allocating() {
    let mut b = header(1_000_000_000);
    b.extend_from_slice(&[1; 100]);
    let (r, largest) = decode_measured(&b, MAX_LEN);
    assert!(r.unwrap_err().contains("truncated"));
    assert!(largest < 1024, "allocated {largest} bytes");
}

#[test]
fn inconsistent_container_counts() {
    let cases: &[(&str, Vec<u8>)] = &[
        // An array of 3 offsets with 2 present.
        (
            "short array",
            [header(100), vec![2, 2, 0, 1, 0, 5, 0]].concat(),
        ),
        // 65536 offsets claimed for a 100-row chunk: they cannot be in range and increasing.
        (
            "array longer than the chunk",
            [
                header(100),
                vec![2, 0xff, 0xff],
                (0..101u16).flat_map(|i| i.to_le_bytes()).collect(),
            ]
            .concat(),
        ),
        (
            "array offset past the chunk",
            [header(100), vec![2, 0, 0, 100, 0]].concat(),
        ),
        (
            "repeated array offset",
            [header(100), vec![2, 1, 0, 7, 0, 7, 0]].concat(),
        ),
        (
            "short runs",
            [header(100), vec![3, 1, 0, 0, 0, 1, 0]].concat(),
        ),
        (
            "run past the chunk",
            [header(100), vec![3, 0, 0, 90, 0, 10, 0]].concat(),
        ),
        (
            "overlapping runs",
            [header(100), vec![3, 1, 0, 0, 0, 9, 0, 5, 0, 1, 0]].concat(),
        ),
        ("short bitmap", [header(100), vec![4], vec![0; 15]].concat()),
        (
            "bitmap tail bits",
            [
                header(100),
                vec![4],
                vec![0; 8],
                vec![0, 0, 0, 0, 0x10, 0, 0, 0],
            ]
            .concat(),
        ),
        ("missing chunk", [header(70_000), vec![1]].concat()),
        ("extra chunk", [header(100), vec![1, 1]].concat()),
        ("unknown container", [header(100), vec![5]].concat()),
    ];
    for (name, b) in cases {
        let (r, largest) = decode_measured(b, 1 << 20);
        assert!(r.is_err(), "{name} decoded");
        assert!(largest < 64 * 1024, "{name} allocated {largest} bytes");
    }
}

#[test]
fn every_truncation_fails() {
    let mut s = Selection::new(200_000);
    s.set_range(10..20, true);
    s.set_range(70_000..130_000, true);
    for i in (140_000..200_000).step_by(3) {
        s.insert(i);
    }
    s.insert(199_999);
    let b = s.encode();
    for cut in 0..b.len() {
        assert!(
            Selection::decode(&b[..cut], s.len()).is_err(),
            "cut at {cut}"
        );
    }
    assert_eq!(Selection::decode(&b, s.len()).unwrap(), s);
    assert!(Selection::decode(&b, s.len() - 1).is_err());
}

#[test]
fn random_mutations_never_panic() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut base = Selection::new(150_000);
    for i in (0..150_000).step_by(7) {
        base.insert(i);
    }
    base.set_range(65_536..131_072, true);
    base.set_range(140_000..140_500, true);
    let mut seeds = vec![base.encode()];
    let mut sparse = Selection::new(300);
    for i in [0, 5, 6, 7, 200, 299] {
        sparse.insert(i);
    }
    seeds.push(sparse.encode());
    let max_len = 1 << 20;
    for _ in 0..20_000 {
        let mut b = seeds[rng.below(seeds.len())].clone();
        for _ in 0..1 + rng.below(4) {
            match rng.below(4) {
                0 if !b.is_empty() => {
                    let i = rng.below(b.len());
                    b[i] = rng.next() as u8;
                }
                1 if b.len() >= 16 => {
                    // Header length bytes, where a flip changes the claimed row count.
                    let i = 8 + rng.below(8);
                    b[i] ^= 1 << rng.below(8);
                }
                2 => b.truncate(rng.below(b.len() + 1)),
                _ => {
                    let i = rng.below(b.len() + 1);
                    b.insert(i, rng.next() as u8);
                }
            }
        }
        let (r, largest) = decode_measured(&b, max_len);
        assert!(
            largest <= max_len / 8 + 64 * 1024,
            "allocated {largest} bytes"
        );
        if let Ok(s) = r {
            assert!(s.len() <= max_len);
            assert!(s.count() <= s.len());
            assert_eq!(Selection::decode(&s.encode(), s.len()).unwrap(), s);
        }
    }
}
