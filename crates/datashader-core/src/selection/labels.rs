//! Live labeling: a category code column edited in place by selections.
//!
//! The label column is an ordinary `i32` code column, the one [`count_cat`](crate::count_cat)
//! reads, so a re-render after an edit needs nothing but the column. The GPU hosts keep the
//! same column resident and write it with the `assign_label` kernel of datashader-wgsl, which
//! must give the same codes as [`assign_label`].

use super::{tail_mask, Selection};
use crate::Error;

/// Sets `codes[i] = label` for every row `i` of `selection` and returns how many codes
/// changed. Negative labels (and labels at or above the `ncat` of a later count_cat) are
/// stored like any other code and leave the row out of categorical aggregates, so `-1` works
/// as "unlabeled". Fails if `codes` and the selection differ in length.
///
/// ```
/// use datashader_core::selection::{assign_label, Selection};
///
/// let mut labels = vec![-1, -1, 0, 0, 1];
/// let lasso = Selection::from_indices(5, &[1, 2, 3])?;
/// assert_eq!(assign_label(&mut labels, &lasso, 0)?, 1);
/// assert_eq!(labels, [-1, 0, 0, 0, 1]);
/// # Ok::<(), datashader_core::Error>(())
/// ```
pub fn assign_label(codes: &mut [i32], selection: &Selection, label: i32) -> Result<usize, Error> {
    crate::check_len("codes", codes.len(), selection.len())?;
    let words = selection.words();
    let last = words.len().saturating_sub(1);
    let mut changed = 0;
    for (w, &word) in words.iter().enumerate() {
        let mut bits = if w == last {
            word & tail_mask(selection.len())
        } else {
            word
        };
        if bits == 0 {
            continue;
        }
        let base = w * 64;
        if bits == !0 {
            for c in &mut codes[base..base + 64] {
                changed += (*c != label) as usize;
                *c = label;
            }
            continue;
        }
        while bits != 0 {
            let c = &mut codes[base + bits.trailing_zeros() as usize];
            changed += (*c != label) as usize;
            *c = label;
            bits &= bits - 1;
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(codes: &mut [i32], sel: &Selection, label: i32) -> usize {
        let mut changed = 0;
        for (i, c) in codes.iter_mut().enumerate() {
            if sel.get(i) {
                changed += (*c != label) as usize;
                *c = label;
            }
        }
        changed
    }

    #[test]
    fn matches_a_row_by_row_loop() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [0, 1, 63, 64, 65, 200, 1000] {
            for density in [0, 1, 4, 8] {
                let mut sel = Selection::new(len);
                for i in 0..len {
                    // density/8 of the rows, with whole words set at density 8.
                    if (rand() % 8) < density {
                        sel.insert(i);
                    }
                }
                let codes: Vec<i32> = (0..len).map(|_| (rand() % 5) as i32 - 1).collect();
                let (mut a, mut b) = (codes.clone(), codes);
                let label = (rand() % 4) as i32;
                assert_eq!(
                    assign_label(&mut a, &sel, label).unwrap(),
                    reference(&mut b, &sel, label)
                );
                assert_eq!(a, b, "len {len} density {density}");
            }
        }
    }

    #[test]
    fn ignores_bits_past_the_end() {
        let mut sel = Selection::new(70);
        sel.words_mut()[1] = !0;
        let mut codes = vec![0; 70];
        assert_eq!(assign_label(&mut codes, &sel, 3).unwrap(), 6);
        assert_eq!(&codes[64..], [3; 6]);
        assert!(codes[..64].iter().all(|&c| c == 0));
    }

    #[test]
    fn rejects_a_length_mismatch() {
        let mut codes = vec![0; 3];
        assert!(assign_label(&mut codes, &Selection::full(4), 1).is_err());
    }
}
