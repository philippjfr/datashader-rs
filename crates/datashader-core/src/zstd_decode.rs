//! Pure-Rust Zstandard decompression for the aggregate wire format (codec 2), shared between
//! `wire` (on `wasm32`) and `datashader-wasm`.

use std::io::Read;

use ruzstd::decoding::{FrameDecoder, StreamingDecoder};

/// Reads up to `dst.len() - *written` bytes from `r` into `dst[*written..]`, failing if `r`
/// yields more than `dst.len()` total bytes or returns an I/O error.
pub(crate) fn read_bounded(
    r: &mut impl Read,
    dst: &mut [u8],
    written: &mut usize,
) -> Result<(), String> {
    while *written < dst.len() {
        match r.read(&mut dst[*written..]) {
            Ok(0) => break,
            Ok(n) => *written += n,
            Err(e) => return Err(format!("corrupt zstd payload: {e}")),
        }
    }
    let mut extra = [0u8; 1];
    match r.read(&mut extra) {
        Ok(0) => Ok(()),
        Ok(_) => Err(format!("payload decodes to more than {} bytes", dst.len())),
        Err(e) => Err(format!("corrupt zstd payload: {e}")),
    }
}

/// Decompresses a Zstandard stream (one or more RFC 8878 frames) into `dst`, which must be
/// sized to the exact expected byte length. Stops as soon as output would pass `dst.len()`.
pub fn decompress_zstd_into(mut src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if src.is_empty() {
        return Err("corrupt zstd payload: empty stream".into());
    }
    let mut written = 0usize;
    let mut frame = FrameDecoder::new();
    while !src.is_empty() {
        // Skippable frames (RFC 8878 3.1.2): magic 0x184D2A50-0x184D2A5F, a u32 length, then
        // that many bytes of user data. libzstd skips them; ruzstd's StreamingDecoder rejects them.
        if src.len() >= 4
            && u32::from_le_bytes([src[0], src[1], src[2], src[3]]) & 0xFFFF_FFF0 == 0x184D_2A50
        {
            if src.len() < 8 {
                return Err("corrupt zstd payload: truncated skippable frame".into());
            }
            let len = u32::from_le_bytes([src[4], src[5], src[6], src[7]]) as usize;
            if src.len() - 8 < len {
                return Err("corrupt zstd payload: truncated skippable frame".into());
            }
            src = &src[8 + len..];
            continue;
        }
        // Frame header descriptor: a content size is present when its flag is non-zero or the
        // frame is single-segment. ruzstd reports an absent size as 0, so this tells them apart.
        let descriptor = src.get(4).copied().unwrap_or(0);
        let has_content_size = descriptor & 0xC0 != 0 || descriptor & 0x20 != 0;
        let start = written;
        let mut dec = StreamingDecoder::new_with_decoder(src, &mut frame)
            .map_err(|e| format!("corrupt zstd payload: {e}"))?;
        read_bounded(&mut dec, dst, &mut written)?;
        src = dec.into_inner();
        // ruzstd checks neither the declared content size nor the checksum; libzstd does.
        let produced = (written - start) as u64;
        if has_content_size && frame.content_size() != produced {
            return Err(format!(
                "corrupt zstd payload: frame declares {} bytes but holds {produced}",
                frame.content_size()
            ));
        }
        if let Some(stored) = frame.get_checksum_from_data() {
            if frame.get_calculated_checksum() != Some(stored) {
                return Err("corrupt zstd payload: frame checksum mismatch".into());
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn skippable(magic_low: u8, data: &[u8]) -> Vec<u8> {
        let mut out = (0x184D_2A50u32 | magic_low as u32).to_le_bytes().to_vec();
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
        out
    }

    // A raw-block frame of `data`: magic, descriptor (single segment, 1-byte content size),
    // content size, then one last raw block.
    fn raw_frame(data: &[u8]) -> Vec<u8> {
        let mut out = 0xFD2F_B528u32.to_le_bytes().to_vec();
        out.extend([0x20, data.len() as u8]);
        let header = ((data.len() as u32) << 3) | 1;
        out.extend(&header.to_le_bytes()[..3]);
        out.extend(data);
        out
    }

    #[test]
    fn skips_skippable_frames() {
        let mut src = skippable(0, &[9, 9, 9, 9]);
        src.extend(raw_frame(&[0, 1, 2]));
        src.extend(skippable(0xF, &[]));
        src.extend(raw_frame(&[3, 4]));
        assert_eq!(decompress_zstd(&src, 5).unwrap(), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn rejects_truncated_skippable_frame() {
        let mut src = raw_frame(&[0, 1]);
        src.extend(&skippable(0, &[1, 2, 3, 4])[..10]);
        assert!(decompress_zstd(&src, 2)
            .unwrap_err()
            .contains("truncated skippable"));
    }
}
