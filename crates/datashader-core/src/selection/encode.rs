//! The compressed wire format of a [`Selection`]; the specification is
//! `docs/selection-format.md`.

use super::{tail_mask, word_count, Selection, MAX_LEN};
use crate::Error;

/// The version byte written by [`Selection::encode`].
pub const FORMAT_VERSION: u8 = 1;

const MAGIC: &[u8; 4] = b"DSEL";
const HEADER: usize = 16;
const CHUNK_BITS: usize = 1 << 16;
const CHUNK_WORDS: usize = CHUNK_BITS / 64;

const EMPTY: u8 = 0;
const FULL: u8 = 1;
const ARRAY: u8 = 2;
const RUNS: u8 = 3;
const BITMAP: u8 = 4;

fn chunk_words(sel: &Selection, k: usize) -> &[u64] {
    let start = k * CHUNK_WORDS;
    &sel.words[start..(start + CHUNK_WORDS).min(sel.words.len())]
}

/// The number of maximal runs of set bits, counting run starts across word boundaries.
fn run_count(words: &[u64]) -> usize {
    let mut carry = 0u64;
    let mut n = 0;
    for &w in words {
        n += (w & !(w << 1 | carry)).count_ones() as usize;
        carry = w >> 63;
    }
    n
}

pub(super) fn encode(sel: &Selection) -> Vec<u8> {
    // Bits past the length can be set through `words_mut` or a live view in the bindings;
    // encode as if they were clear so the bytes always decode.
    if sel
        .words
        .last()
        .is_some_and(|w| w & !tail_mask(sel.len) != 0)
    {
        let mut clean = sel.clone();
        clean.clear_tail();
        return encode(&clean);
    }
    let mut out = Vec::with_capacity(HEADER + 64);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[FORMAT_VERSION, 0, 0, 0]);
    out.extend_from_slice(&(sel.len as u64).to_le_bytes());
    let chunks = sel.len.div_ceil(CHUNK_BITS);
    for k in 0..chunks {
        let bits = CHUNK_BITS.min(sel.len - k * CHUNK_BITS);
        let words = chunk_words(sel, k);
        let count: usize = words.iter().map(|w| w.count_ones() as usize).sum();
        if count == 0 {
            out.push(EMPTY);
            continue;
        }
        if count == bits {
            out.push(FULL);
            continue;
        }
        let runs = run_count(words);
        let (runs_size, array_size, bitmap_size) = (4 * runs, 2 * count, 8 * words.len());
        if runs_size <= array_size && runs_size <= bitmap_size {
            out.push(RUNS);
            out.extend_from_slice(&((runs - 1) as u16).to_le_bytes());
            write_runs(words, &mut out);
        } else if array_size <= bitmap_size {
            out.push(ARRAY);
            out.extend_from_slice(&((count - 1) as u16).to_le_bytes());
            for (j, &w) in words.iter().enumerate() {
                let mut w = w;
                while w != 0 {
                    let bit = j * 64 + w.trailing_zeros() as usize;
                    out.extend_from_slice(&(bit as u16).to_le_bytes());
                    w &= w - 1;
                }
            }
        } else {
            out.push(BITMAP);
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    out
}

/// Writes `(start, length - 1)` of each maximal run of set bits as two `u16`s.
fn write_runs(words: &[u64], out: &mut Vec<u8>) {
    let mut start: Option<usize> = None;
    let emit = |s: usize, e: usize, out: &mut Vec<u8>| {
        out.extend_from_slice(&(s as u16).to_le_bytes());
        out.extend_from_slice(&((e - s - 1) as u16).to_le_bytes());
    };
    for (j, &w) in words.iter().enumerate() {
        let base = j * 64;
        let mut pos = 0usize;
        while pos < 64 {
            let rest = w >> pos;
            match start {
                None => {
                    if rest == 0 {
                        break;
                    }
                    pos += rest.trailing_zeros() as usize;
                    start = Some(base + pos);
                }
                Some(s) => {
                    let ones = (!rest).trailing_zeros() as usize;
                    // A run reaching bit 63 continues into the next word.
                    if pos + ones >= 64 {
                        break;
                    }
                    pos += ones;
                    emit(s, base + pos, out);
                    start = None;
                }
            }
        }
    }
    if let Some(s) = start {
        emit(s, words.len() * 64, out);
    }
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidSelection(msg.into())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| invalid("truncated selection"))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<usize, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
    }
}

pub(super) fn decode(bytes: &[u8], max_len: usize) -> Result<Selection, Error> {
    if bytes.len() < HEADER || &bytes[..4] != MAGIC {
        return Err(invalid("not an encoded selection"));
    }
    if bytes[4] != FORMAT_VERSION {
        return Err(invalid(format!(
            "selection format version {} is not supported (expected {FORMAT_VERSION})",
            bytes[4]
        )));
    }
    if bytes[5..8] != [0, 0, 0] {
        return Err(invalid("reserved header bytes are not zero"));
    }
    let len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if len > MAX_LEN as u64 {
        return Err(invalid(format!(
            "a selection holds at most {MAX_LEN} rows, got {len}"
        )));
    }
    if len > max_len as u64 {
        return Err(invalid(format!(
            "the selection has {len} rows, more than the {max_len} allowed"
        )));
    }
    let len = len as usize;
    let chunks = len.div_ceil(CHUNK_BITS);
    // Each chunk takes at least its tag byte, so a short input cannot claim more chunks than
    // it has bytes. A full chunk is one byte for 65536 rows, though, which is why the caller
    // also bounds the length before we allocate for it.
    if chunks > bytes.len() - HEADER {
        return Err(invalid(format!(
            "truncated selection: {len} rows need at least {chunks} chunk bytes, got {}",
            bytes.len() - HEADER
        )));
    }
    let mut words = vec![0u64; word_count(len)];
    let mut r = Reader { bytes, pos: HEADER };
    for k in 0..chunks {
        let bits = CHUNK_BITS.min(len - k * CHUNK_BITS);
        let start = k * CHUNK_WORDS;
        let dst = &mut words[start..start + bits.div_ceil(64)];
        match r.u8()? {
            EMPTY => {}
            FULL => {
                dst.fill(!0);
                *dst.last_mut().unwrap() &= tail_mask(bits);
            }
            ARRAY => {
                let n = r.u16()? + 1;
                let mut prev: Option<usize> = None;
                for _ in 0..n {
                    let b = r.u16()?;
                    if b >= bits || prev.is_some_and(|p| b <= p) {
                        return Err(invalid("array container offsets out of order or range"));
                    }
                    dst[b >> 6] |= 1 << (b & 63);
                    prev = Some(b);
                }
            }
            RUNS => {
                let n = r.u16()? + 1;
                let mut next_free = 0usize;
                for _ in 0..n {
                    let s = r.u16()?;
                    let e = s + r.u16()? + 1;
                    if s < next_free || e > bits {
                        return Err(invalid("run container runs out of order or range"));
                    }
                    set_bits(dst, s, e);
                    next_free = e;
                }
            }
            BITMAP => {
                for w in dst.iter_mut() {
                    *w = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
                }
                if dst.last().unwrap() & !tail_mask(bits) != 0 {
                    return Err(invalid("bitmap container sets bits past the length"));
                }
            }
            t => return Err(invalid(format!("unknown container type {t}"))),
        }
    }
    if r.pos != bytes.len() {
        return Err(invalid("trailing bytes after the selection"));
    }
    Ok(Selection { len, words })
}

fn set_bits(words: &mut [u64], start: usize, end: usize) {
    let (first, last) = (start >> 6, (end - 1) >> 6);
    let lo = !0u64 << (start & 63);
    let hi = !0u64 >> (63 - ((end - 1) & 63));
    if first == last {
        words[first] |= lo & hi;
        return;
    }
    words[first] |= lo;
    words[first + 1..last].fill(!0);
    words[last] |= hi;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(s: &Selection) -> Vec<u8> {
        let b = s.encode();
        assert_eq!(&Selection::decode(&b, MAX_LEN).unwrap(), s);
        b
    }

    #[test]
    fn container_choice() {
        let n = 3 * CHUNK_BITS + 100;
        let mut s = Selection::new(n);
        s.insert(5);
        s.insert(9);
        s.set_range(CHUNK_BITS..2 * CHUNK_BITS, true);
        s.set_range(2 * CHUNK_BITS + 10..2 * CHUNK_BITS + 4000, true);
        s.set_range(3 * CHUNK_BITS..n, true);
        let b = roundtrip(&s);
        assert_eq!(b[HEADER], ARRAY);
        assert_eq!(b[HEADER + 7], FULL);
        assert_eq!(b[HEADER + 8], RUNS);
        assert_eq!(b[HEADER + 8 + 7], FULL);
        assert_eq!(b.len(), HEADER + 7 + 1 + 7 + 1);

        let mut dense = Selection::new(CHUNK_BITS);
        for i in (0..CHUNK_BITS).step_by(3) {
            dense.insert(i);
        }
        assert_eq!(roundtrip(&dense)[HEADER], BITMAP);
    }

    #[test]
    fn edge_lengths() {
        for len in [0, 1, 63, 64, 65, CHUNK_BITS - 1, CHUNK_BITS, CHUNK_BITS + 1] {
            roundtrip(&Selection::new(len));
            roundtrip(&Selection::full(len));
            if len > 0 {
                let mut s = Selection::new(len);
                s.insert(len - 1);
                roundtrip(&s);
                let mut s = Selection::full(len);
                s.remove(0);
                roundtrip(&s);
            }
        }
        assert_eq!(Selection::new(0).encode().len(), HEADER);
    }

    #[test]
    fn runs_across_words() {
        let mut s = Selection::new(1000);
        for r in [
            0..1,
            60..70,
            127..129,
            200..400,
            500..511,
            512..513,
            999..1000,
        ] {
            s.set_range(r, true);
        }
        roundtrip(&s);
    }

    #[test]
    fn ignores_bits_past_the_length() {
        for len in [70, CHUNK_BITS + 70] {
            let mut s = Selection::new(len);
            s.insert(len - 1);
            let want = s.encode();
            *s.words_mut().last_mut().unwrap() = !0;
            let b = s.encode();
            let mut clean = s.clone();
            clean.clear_tail();
            assert_eq!(b, clean.encode());
            assert_eq!(Selection::decode(&b, MAX_LEN).unwrap(), clean);
            assert_ne!(b, want);
        }
    }

    #[test]
    fn rejects_bad_input() {
        let s = Selection::from_indices(100, &[3, 4, 50]).unwrap();
        let b = s.encode();
        assert!(Selection::decode(&b[..b.len() - 1], 100).is_err());
        let mut extra = b.clone();
        extra.push(0);
        assert!(Selection::decode(&extra, MAX_LEN).is_err());
        let mut version = b.clone();
        version[4] = 2;
        assert!(Selection::decode(&version, MAX_LEN).is_err());
        let mut huge = Selection::new(0).encode();
        huge[8..16].copy_from_slice(&(MAX_LEN as u64).to_le_bytes());
        assert!(Selection::decode(&huge, MAX_LEN).is_err());
        let mut tag = b.clone();
        tag[HEADER] = 9;
        assert!(Selection::decode(&tag, MAX_LEN).is_err());
        assert!(Selection::decode(b"nope", MAX_LEN).is_err());
    }
}
