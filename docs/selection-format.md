# Selection wire format, version 1

How a `Selection` (a bitmask over the rows `0..len` of a dataset) is written by
`Selection::encode` in datashader-core, `Selection.encode()` in datashader-wasm and
datashader-js, and `Selection.encode()` in datashader-rs. All of them write the same bytes for
the same selection; `crates/datashader-core/tests/fixtures/selections.json` holds reference
encodings that every implementation's tests check.

All integers are little-endian.

## Header (16 bytes)

| offset | size | value |
|---|---|---|
| 0 | 4 | magic `DSEL` (`44 53 45 4c`) |
| 4 | 1 | format version, `1` |
| 5 | 3 | reserved, zero |
| 8 | 8 | `len`, the number of rows (u64, at most 2^32 - 1) |

## Chunks

The rows are split into `ceil(len / 65536)` chunks of 65536 rows; the last chunk holds the
remaining `len - 65536 * k` rows. Row `r` of chunk `k` is row `65536 * k + r`. Each chunk is a
one-byte container type followed by its payload:

| type | name | payload |
|---|---|---|
| 0 | empty | none: no row of the chunk is selected |
| 1 | full | none: every row of the chunk is selected |
| 2 | array | u16 `n - 1`, then `n` u16 row offsets in strictly increasing order |
| 3 | runs | u16 `m - 1`, then `m` pairs of u16 (`start`, `length - 1`), in increasing order and not overlapping |
| 4 | bitmap | `ceil(rows / 64)` u64 words, row `r` in bit `r % 64` of word `r / 64`, bits past the chunk's rows zero |

Offsets and runs must lie inside the chunk. The input ends right after the last chunk.

## Decoding untrusted input

A full chunk is one byte for 65536 rows, so 64 KB of input can describe 2^32 - 1 rows, 512 MB
of words once decoded. Every decoder therefore takes a maximum length, the row count of the
data the selection applies to, and rejects a header above it before allocating. It also
rejects a header claiming more chunks than there are bytes left, and any container that is
truncated, out of order, out of range or followed by trailing bytes.

## Choosing a container

Decoders accept any valid container for a chunk, but encoders pick deterministically so that
every implementation writes the same bytes. With `count` selected rows, `runs` maximal runs of
consecutive selected rows and `words = ceil(rows / 64)`:

1. `count == 0`: empty.
2. `count == rows`: full.
3. Otherwise compare the payload sizes without the count field, `4 * runs` (runs),
   `2 * count` (array) and `8 * words` (bitmap), and take runs if it is smallest or tied,
   else array if it is not larger than bitmap, else bitmap.

Maximal runs means two runs never touch: a run ends at a row that is not selected or at the end
of the chunk.

Spatial selections only compress well when nearby points have nearby row numbers; reorder rows
with `RowOrder` at load for that (see `docs/notes/row-order.md`).

## Versioning

A decoder rejects a version it does not know. A change to the bytes written for any selection
needs a new version number and regenerated fixtures.
