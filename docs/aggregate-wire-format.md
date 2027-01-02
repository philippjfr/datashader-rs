# Aggregate wire format (v1)

The format a server uses to send an aggregate to a browser that shades it itself. The
server aggregates with `datashader_rs` and encodes with `datashader_rs.encode_aggregate` (or
`AggregationService.handle`); the browser decodes with `decodeAggregate` or
`aggregateFromWire` from datashader-js. The reference implementation is the Rust core's
`wire` module (feature `wire`); Python and the browser read the same bytes, checked against
the shared fixtures in `tests/fixtures/aggregate-wire`.

## Layout

A fixed header, then the payload. All integers and floats are little-endian.

| Offset | Type     | Field           | Meaning |
|-------:|----------|-----------------|---------|
| 0      | 4 bytes  | magic           | `DSAG` |
| 4      | u16      | version         | 1 |
| 6      | u16      | header_bytes    | Offset of the payload; 96 in v1. Readers skip to it, so later versions can append header fields. |
| 8      | u8       | reduction       | 0 count, 1 sum, 2 min, 3 max, 4 mean, 5 count_cat, 6 entropy, 7 purity, 8 predominance, 9 entropy_count, 10 color_sum |
| 9      | u8       | dtype           | 0 uint32, 1 float32, 2 float64 |
| 10     | u8       | codec           | 0 none, 1 deflate (zlib stream, RFC 1950), 2 zstd (Zstandard stream, RFC 8878) |
| 11     | u8       | filters         | Bitmask: 1 delta, 2 byte shuffle |
| 12     | u32      | width           | |
| 16     | u32      | height          | |
| 20     | u32      | ncat            | 0 for a `(height, width)` grid; the number of categories for count_cat, predominance, entropy_count and color_sum |
| 24     | u64      | id              | Request id, echoed so the client can drop stale responses |
| 32     | f64 x 2  | x_range         | Range covered by the columns |
| 48     | f64 x 2  | y_range         | Range covered by the rows; row 0 is `y_range[0]` (datashader orientation) |
| 64     | f64 x 2  | span            | Min and max over non-empty cells, NaN if every cell is empty |
| 80     | u64      | raw_bytes       | Size of the decoded payload: `height * width * max(ncat, 1) * dtype size`, or `height * width * planes * 4` for a summary or color_sum |
| 88     | u64      | payload_bytes   | Size of the payload as stored |
| 96     | bytes    | payload         | |

Values are row-major `(height, width)`, or `(height, width, ncat)` for count_cat with the
categories of one pixel contiguous, as `ds.Canvas.points(...).values` and datashader-js
`Aggregate.data` lay them out.

count and count_cat are uint32 with 0 for empty cells. sum, min, max and mean, and entropy and
purity (in [0, 1], reduced from the per-category counts of each pixel) are float32 or
float64 with NaN for empty cells; the server sends float64 by default (bit-exact against
datashader) and float32 with `AggregationService(value_dtype="float32")`. Any other
reduction/dtype pairing is invalid.

predominance and entropy_count are summaries of a count_cat aggregate with what one shading
needs, so a client that only shades does not receive every category's count. Their uint32
payload is `planes` planes of `height * width` values, each row-major, all 0 for an empty
pixel. predominance has three: the totals, the totals minus the largest count (0 for a pure
pixel) and the dominant category (the first with the largest count); its predominance
shading equals that of the counts used for the summary. entropy_count has two: the totals
and the normalised entropy as `floor(e * 4095 + 0.5)`. They take at most 256 categories, no
delta filter, and `span` is that of the totals. On census frames of 5 categories,
predominance is 64 to 75% of the count_cat bytes on the wire and entropy_count 70 to 88%.

If a pixel's total exceeds 2^32 - 1, the encoder right-shifts all its category counts by
the smallest number of bits that makes the total fit, keeping every nonzero count at
least 1. Both summaries use the scaled counts for all planes, including the total. Sparse
inputs add the contributions to each category before scaling. Other pixels are unchanged.

color_sum is what count_cat shaded with datashader's default colour mixing needs: four uint32
planes laid out like a summary's, the totals and the sums over the categories of the count
times the red, green and blue components (0-255) of the category's colour. The colours are not
in the frame; the client sends them with its request and keeps them. Shading the sums gives the
pixels of shading the counts as long as the `color_baseline` clips no count, which holds for
any baseline at or below 0 and for datashader's default once some pixel holds fewer points
than there are categories. Like the summaries it takes no delta filter and `span` is that of
the totals; `ncat` may be any positive count. Its size does not grow with the categories: a
900x546 frame of the 77-category fetal atlas is 7.9 MB decoded where count_cat is 151 MB.

A cell is non-empty for `span` when its count is above 0, its float value is not NaN, or,
for count_cat, the sum of its categories is above 0. The span lets the client set up a
linear or log colormap before it has read the payload.

A zonal result (`AggregationService.handle_zonal`, one value per polygon) is an ordinary
frame of height 1 and width the number of polygons, with `x_range` `[0, N]`: counts as uint32,
sums, means, minima and maxima as float, count_cat with `ncat` counts per polygon.

## Filters and codec

The encoder applies delta first, then shuffle, then the codec; the decoder inverts them in
reverse order.

- **delta** (uint32 only): each element minus the one `max(ncat, 1)` elements before it,
  wrapping modulo 2^32, so count_cat compares the same category in neighbouring pixels.
- **shuffle**: byte `b` of element `i` moves to `b * n + i` (n elements, 4 or 8 planes).
- **deflate** (codec 1): a zlib stream (RFC 1950), which the browser reads natively with
  `DecompressionStream('deflate')`.
- **zstd** (codec 2): a Zstandard stream (RFC 8878) of one or more concatenated frames.
  Readers must accept several frames, and skip skippable frames (RFC 8878 3.1.2): the native
  encoder (libzstd) compresses payloads of 4 MiB and above in 2 MiB pieces on the rayon pool,
  each its own frame. datashader-js decodes
  it with datashader-wasm (ruzstd), on the main thread or in the decode Worker, and rejects
  codec 2 with a clear error when datashader-wasm is not loaded.

The encoder default is shuffle and deflate at level 2 for every dtype (zstd's default level
is 1). Delta is in the format but off by default: on the sparse grids typical of point data
it turns runs of zeros into noise and makes the payload 1.5-3x larger (numbers in
`docs/notes/aggregate-wire-benchmarks.md`). The decoded values are bit-identical to the
encoded ones whichever filters or codec are used, NaN payloads and -0.0 included.

## Codec negotiation

Deflate is the default codec, since every browser decodes it natively. Browsers decode zstd
only through datashader-wasm, so a server uses it only when the client says it can read it.

In datashader-bokeh's server mode the browser adds `codecs` to each `aggregate_request`, the
codecs it can decode in order of preference. It sends `["zstd", "deflate"]` only when the
renderer opts in with `DatashaderRenderer(server_codec="zstd")` and the datashader-wasm
decoder has loaded, and `["deflate"]` otherwise; with the default `server_codec` it never
loads the decoder. The renderer answers with zstd only when it opted in, the request lists
`"zstd"` and Python has a zstd encoder (datashader-rs or Python 3.14's `compression.zstd`);
otherwise with deflate. When it picks zstd it passes `codec: "zstd"` to the aggregation
callback in the request; otherwise the request has no `codec` and its `codecs` leave out
`"zstd"`. Bytes an aggregation or preview callback returns already encoded keep their codec,
except that zstd bytes for a request without `codec: "zstd"` (from a cache of frames, say)
are recompressed with deflate, with every other header field kept.

`AggregationService` (and `ParquetAggregationService`) treat requests as untrusted and follow
the same rule. zstd goes only to a request whose `codecs` lists `"zstd"`: a service built with
`codec="zstd"` answers any other request, including one without `codecs`, with deflate. A
request with `codec: "zstd"` and `"zstd"` in `codecs` gets zstd from a service of any codec.
Every other `codec` value on a request is ignored, so a client can never ask for `"none"`.

zstd stays opt-in. It makes payloads 1-27% smaller and is faster to encode, but in Chromium
the WASM decoder takes about twice as long as `DecompressionStream('deflate')`. At 1600x1200
that costs more than the saved bytes on links of 100 Mbit/s and faster for every measured
frame: zstd breaks even between about 27 Mbit/s (count_cat) and 95 Mbit/s (mean f64). At
800x600, where both codecs encode on one thread, zstd wins at 100 Mbit/s on count and mean
frames and loses on count_cat and color_sum. It wins for Python clients. The WASM decoder also decodes into WebAssembly memory, which never shrinks: after a
zstd frame the page keeps memory about the size of the largest decoded frame, once on the
main thread and once in the decode Worker (about 80 MB each after a 1600x1200 count_cat frame
of 10 categories). Deflate decodes into ordinary JS buffers.

## Validation

Decoders reject a buffer whose magic, version, codes or filter bits are unknown, whose
reduction and dtype do not match, whose `ncat` is non-zero for anything but count_cat and the
summaries (or 0 for them, or above 256 for a summary), whose `raw_bytes` does not equal the size implied by the shape and dtype,
whose payload is shorter than `payload_bytes`, or whose payload does not inflate to exactly
`raw_bytes`. zstd decoders also reject a frame whose output differs from its declared content
size, or whose checksum, when present, does not match. Payloads above 2^31 bytes are rejected before any allocation, and inflation
stops as soon as the output passes `raw_bytes`.

## Versioning

Readers check `version` and refuse versions they do not know. Fields appended to the header
keep version 1 and raise `header_bytes`, which v1 readers skip; a new codec gets a new codec
code, which older readers reject with a clear error. Codec 2 (zstd) keeps format version 1
and the 96-byte header unchanged.
