//! Pure-Rust Zstandard decompression for the aggregate wire format (codec 2), shared between
//! `wire` (on `wasm32`) and `datashader-wasm`.

use std::io::Read;

use ruzstd::decoding::{FrameDecoder, StreamingDecoder};

/// Decompresses a Zstandard stream (one or more RFC 8878 frames) into `dst`, which must be
/// sized to the exact expected byte length. Stops as soon as output would pass `dst.len()`.
pub fn decompress_zstd_into(mut src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if src.is_empty() {
        return Err("corrupt zstd payload: empty stream".into());
    }
    let mut written = 0usize;
    let mut frame = FrameDecoder::new();
    while !src.is_empty() {
        let mut dec = StreamingDecoder::new_with_decoder(src, &mut frame)
            .map_err(|e| format!("corrupt zstd payload: {e}"))?;
        while written < dst.len() {
            match dec.read(&mut dst[written..]) {
                Ok(0) => break,
                Ok(n) => written += n,
                Err(e) => return Err(format!("corrupt zstd payload: {e}")),
            }
        }
        let mut extra = [0u8; 1];
        match dec.read(&mut extra) {
            Ok(0) => {}
            Ok(_) => {
                return Err(format!("payload decodes to more than {} bytes", dst.len()));
            }
            Err(e) => return Err(format!("corrupt zstd payload: {e}")),
        }
        src = dec.into_inner();
    }
    if written != dst.len() {
        return Err(format!(
            "payload decodes to {written} bytes, expected {}",
            dst.len()
        ));
    }
    Ok(())
}

/// Decompresses a Zstandard stream into a newly allocated buffer of `expected` bytes.
pub fn decompress_zstd(src: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; expected];
    decompress_zstd_into(src, &mut out)?;
    Ok(out)
}
