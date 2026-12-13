//! Zstandard decompression for the aggregate wire format (codec 2).

use std::alloc::{alloc, dealloc, Layout};

use datashader_core::zstd_decode::decompress_zstd_into;
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use crate::{js_err, to_usize};

/// Same 2 GiB cap as the aggregate wire format (`MAX_RAW_BYTES`).
const MAX_RAW_BYTES: usize = 1 << 31;

/// Decompresses a Zstandard payload (one or more RFC 8878 frames) into a `Uint8Array` of
/// exactly `expectedBytes` bytes. Rejects corrupt, truncated, or oversized streams.
#[wasm_bindgen(js_name = decompressZstd)]
pub fn decompress_zstd(
    payload: &[u8],
    #[wasm_bindgen(js_name = expectedBytes)] expected_bytes: f64,
) -> Result<Uint8Array, JsError> {
    let expected = to_usize("expectedBytes", expected_bytes)?;
    if expected > MAX_RAW_BYTES {
        return Err(js_err(format!(
            "aggregate payload of {expected} bytes exceeds the limit of {MAX_RAW_BYTES}"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected).map_err(|_| {
        js_err(format!(
            "could not allocate {expected} bytes in WASM memory"
        ))
    })?;
    out.resize(expected, 0);
    decompress_zstd_into(payload, &mut out).map_err(js_err)?;
    Ok(Uint8Array::from(&out[..]))
}

/// Allocates `size` bytes (8-byte aligned) in WASM memory for raw C-ABI callers such as
/// datashader-js's decode Web Worker, which instantiates the compiled `WebAssembly.Module`
/// directly without wasm-bindgen JS glue. Returns null on allocation failure.
#[no_mangle]
pub extern "C" fn ds_zstd_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let Ok(layout) = Layout::from_size_align(size, 8) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `size > 0` and alignment 8 is a valid power of two.
    unsafe { alloc(layout) }
}

/// Frees a buffer allocated by [`ds_zstd_alloc`].
///
/// # Safety
/// `ptr` must have been returned by `ds_zstd_alloc(size)` (or `size == 0`) and not freed before.
#[no_mangle]
pub unsafe extern "C" fn ds_zstd_free(ptr: *mut u8, size: usize) {
    if size == 0 || ptr.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, 8) {
        // SAFETY: caller guarantees `ptr` was allocated with this size and alignment.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Decompresses `src[..src_len]` into `dst[..dst_len]` without touching any wasm-bindgen JS
/// imports. Returns 0 on success; on error writes up to `err_cap` UTF-8 bytes of the message
/// into `err_ptr` and returns the byte count written (or -1 if `err_cap == 0`).
///
/// # Safety
/// `src_ptr` must be valid for reads of `src_len` bytes, `dst_ptr` for writes of `dst_len`
/// bytes (which need not be initialized), and `err_ptr` for writes of `err_cap` bytes; none of the ranges may overlap.
#[no_mangle]
pub unsafe extern "C" fn ds_zstd_decompress(
    src_ptr: *const u8,
    src_len: usize,
    dst_ptr: *mut u8,
    dst_len: usize,
    err_ptr: *mut u8,
    err_cap: usize,
) -> i32 {
    if dst_len > MAX_RAW_BYTES {
        return write_err(
            &format!("aggregate payload of {dst_len} bytes exceeds the limit of {MAX_RAW_BYTES}"),
            err_ptr,
            err_cap,
        );
    }
    // SAFETY: caller guarantees non-overlapping valid pointers for the given lengths.
    let src = if src_len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(src_ptr, src_len) }
    };
    // `ds_zstd_alloc` hands out uninitialized memory and `Read::read` needs initialized bytes,
    // so the destination is zeroed before it becomes a slice.
    let dst = if dst_len == 0 {
        &mut []
    } else {
        unsafe {
            std::ptr::write_bytes(dst_ptr, 0, dst_len);
            std::slice::from_raw_parts_mut(dst_ptr, dst_len)
        }
    };
    match decompress_zstd_into(src, dst) {
        Ok(()) => 0,
        Err(msg) => write_err(&msg, err_ptr, err_cap),
    }
}

fn write_err(msg: &str, err_ptr: *mut u8, err_cap: usize) -> i32 {
    if err_cap == 0 || err_ptr.is_null() {
        return -1;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap);
    // SAFETY: caller guarantees `err_ptr` is valid for writes of `err_cap` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_ptr, n) };
    n as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_abi_decodes_and_reports_errors() {
        // Empty zstd frame (valid 0-byte payload): magic + FHD (single segment, FCS=0) + empty last raw block.
        let empty_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 0x00, 0x01, 0x00, 0x00];
        let src = ds_zstd_alloc(empty_frame.len());
        let err = ds_zstd_alloc(256);
        assert!(!src.is_null() && !err.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(empty_frame.as_ptr(), src, empty_frame.len());
            assert_eq!(
                ds_zstd_decompress(src, empty_frame.len(), std::ptr::null_mut(), 0, err, 256),
                0
            );
            // Expecting 4 bytes from a 0-byte frame returns an error message.
            let dst = ds_zstd_alloc(4);
            let n = ds_zstd_decompress(src, empty_frame.len(), dst, 4, err, 256);
            assert!(n > 0);
            let msg = std::str::from_utf8(std::slice::from_raw_parts(err, n as usize)).unwrap();
            assert!(msg.contains("expected 4"), "{msg}");
            ds_zstd_free(dst, 4);

            // A reused destination: decode [1], free it, then decode into a fresh allocation of
            // the same size, and a short destination for a 4-byte frame reports the overflow.
            let one = [
                0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 0x04, 0x21, 0x00, 0x00, 1, 0, 0, 0,
            ];
            let src1 = ds_zstd_alloc(one.len());
            std::ptr::copy_nonoverlapping(one.as_ptr(), src1, one.len());
            for _ in 0..2 {
                let dst = ds_zstd_alloc(4);
                std::ptr::write_bytes(dst, 0xAB, 4);
                assert_eq!(ds_zstd_decompress(src1, one.len(), dst, 4, err, 256), 0);
                assert_eq!(std::slice::from_raw_parts(dst, 4), &[1, 0, 0, 0]);
                ds_zstd_free(dst, 4);
            }
            let short = ds_zstd_alloc(2);
            let n = ds_zstd_decompress(src1, one.len(), short, 2, err, 256);
            assert!(n > 0);
            let msg = std::str::from_utf8(std::slice::from_raw_parts(err, n as usize)).unwrap();
            assert!(msg.contains("more than 2"), "{msg}");
            ds_zstd_free(short, 2);
            ds_zstd_free(src1, one.len());
            ds_zstd_free(src, empty_frame.len());
            ds_zstd_free(err, 256);
        }
    }
}
