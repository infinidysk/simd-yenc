//! Fast yEnc decoding, yEnc encoding and CRC-32.
//!
//! - [`decode_incremental`] is the fast incremental decoder. It picks a SIMD kernel for the
//!   CPU at run time: AVX-512 VBMI2, AVX2, AVX, SSSE3 or SSE2 on x86-64, NEON on arm64, and
//!   scalar code on other targets. It reads a dot-stuffed NNTP article body and stops at the
//!   `=yend` line or the NNTP terminator.
//! - [`decode`] decodes any chunk of yEnc data, with or without dot-stuffing, without
//!   stopping at end markers. It uses the fastest SIMD kernel on x86-64 and arm64, with a
//!   SWAR scalar fallback for short inputs and other targets.
//! - [`encode`] and [`encode_into`] encode data as yEnc body lines with the fastest SIMD
//!   kernel for the CPU (AVX-512 VBMI2, AVX2, AVX, SSSE3 or SSE2 on x86-64, NEON on arm64,
//!   and scalar code on other targets).
//! - [`crc32`] picks a CRC-32 implementation for the CPU at run time.
//!
//! ```
//! use simd_yenc::{DecodeEnd, DecoderState, crc32, decode_incremental, encode};
//!
//! let data = b"binary data \x00\x0d\x0a\x3d";
//! let mut wire = encode(data, 128);
//! wire.extend_from_slice(b"\r\n=yend size=16\r\n");
//!
//! let mut out = Vec::with_capacity(wire.len());
//! let mut state = DecoderState::default();
//! let (used, end) = decode_incremental(&wire, &mut out, &mut state);
//! assert_eq!(end, DecodeEnd::Control);
//! assert_eq!(&wire[used..], b"end size=16\r\n");
//! assert_eq!(out, data);
//! assert_eq!(crc32(0, &out), crc32(0, data));
//! ```
//!
//! The decoder and encoder are Rust ports of the algorithms of
//! [rapidyenc](https://github.com/animetosho/rapidyenc) (public domain / CC0), which remove
//! `=`, CR and LF inside the vector on decode and expand escape sequences inside the vector
//! on encode. They give the same output, consumed counts and carried state as rapidyenc on
//! every input the tests in `parity.rs` cover, except one escaped-CR case in decode at a
//! 64-byte alignment boundary where rapidyenc's AVX2 path drops the byte and this decoder
//! keeps it (see `plain_decode_ignores_chunk_address`).
#![allow(unsafe_code)] // SIMD intrinsics and writes into spare `Vec` capacity.

mod block;
#[cfg(target_arch = "aarch64")]
mod crc_chain;
#[cfg(target_arch = "x86_64")]
mod crc_fold;
mod encode;
#[cfg(target_arch = "x86_64")]
mod encode_avx2;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod encode_neon;
#[cfg(target_arch = "x86_64")]
mod encode_x86;
#[cfg(all(
    test,
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod guard_tests;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(test)]
mod parity;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Decoder line state carried across chunks of one article body.
///
/// Start each article with [`DecoderState::default`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DecoderState(i32);

/// Decodes yEnc data from `src` into `dst` and returns the number of bytes written.
///
/// Picks the fastest SIMD kernel for the CPU at run time on x86-64 and arm64, and falls
/// back to a SWAR scalar loop for short inputs and other targets. Unlike
/// [`decode_incremental`], this does not stop at `=y` control lines or the NNTP terminator.
///
/// With `raw`, NNTP dot-stuffing is undone too. `state` carries escape and
/// line-start context so a body can be decoded in arbitrary chunks.
///
/// Bytes in `dst[written..src.len()]` may be overwritten with unspecified values during
/// decoding; bytes at or past `src.len()` are never touched.
///
/// For rapidyenc parity, one malformed-input quirk is kept when `raw` is `true`: if a
/// chunk is only `b"\r"` or `b"\r\n"` immediately after a carried escape, the escaped CR
/// byte is written to `dst[0]` but `decode` returns `0`.
///
/// # Panics
///
/// If `dst` is shorter than `src` (decoded output never exceeds the input).
pub fn decode(raw: bool, src: &[u8], dst: &mut [u8], state: &mut DecoderState) -> usize {
    block::decode(block::best(), raw, src, dst, state)
}

/// Where [`decode_incremental`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeEnd {
    /// Input exhausted (or `dst` spare capacity filled) without an end sequence.
    None,
    /// A line starts with `=y` (or with `.=y`, the dot being stuffed); input was consumed
    /// through the `y`. The body start counts as a line start.
    Control,
    /// A line is a single `.`, the NNTP terminator; input was consumed through its `\n`.
    /// The body start counts as a line start.
    Article,
}

/// Decodes dot-stuffed yEnc from `src` into the spare capacity of `dst`, stopping at
/// a `=y` control line or the NNTP terminator.
///
/// Consumes at most `dst.capacity() - dst.len()` bytes, so reserve before calling.
/// Returns the number of `src` bytes consumed.
pub fn decode_incremental(
    src: &[u8],
    dst: &mut Vec<u8>,
    state: &mut DecoderState,
) -> (usize, DecodeEnd) {
    block::decode_incremental(block::best(), src, dst, state)
}

/// Encodes `src` as yEnc body lines of `line_size` characters separated by CRLF.
///
/// Output has no `=ybegin`/`=yend` headers and no trailing CRLF. Picks the fastest SIMD
/// encoder kernel for the CPU at run time (`line_size >= 12` on arm64 and AVX2, `>= 16` on
/// other x86-64 tiers; shorter lines and short inputs use scalar code).
pub fn encode(src: &[u8], line_size: u16) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(src, line_size, &mut out);
    out
}

/// Appends the yEnc body encoding of `src` (lines of `line_size` characters separated by
/// CRLF, no headers and no trailing CRLF) to `dst`.
///
/// Picks the fastest SIMD encoder kernel for the CPU at run time (`line_size >= 12` on arm64
/// and AVX2, `>= 16` on other x86-64 tiers; shorter lines and short inputs use scalar code)
/// and writes directly into `dst`'s spare capacity without zero-filling or growing a buffer
/// that already fits the encoded output.
pub fn encode_into(src: &[u8], line_size: u16, dst: &mut Vec<u8>) {
    encode::encode_into(encode::best(), src, line_size, dst);
}

/// Continues a standard CRC-32 (IEEE, as used by yEnc and PAR2) over `data`.
///
/// Pass `0` as `crc` for the first chunk.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    use std::sync::atomic::{AtomicPtr, Ordering};

    type CrcFn = fn(u32, &[u8]) -> u32;

    fn crc32fast_crc(crc: u32, data: &[u8]) -> u32 {
        let mut hasher = crc32fast::Hasher::new_with_initial(crc);
        hasher.update(data);
        hasher.finalize()
    }

    fn resolve(crc: u32, data: &[u8]) -> u32 {
        let selected: CrcFn = {
            #[cfg(target_arch = "aarch64")]
            {
                crc_chain::select().unwrap_or(crc32fast_crc)
            }
            #[cfg(target_arch = "x86_64")]
            {
                crc_fold::select().unwrap_or(crc32fast_crc)
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                crc32fast_crc
            }
        };
        CRC_FN.store(selected as *mut (), Ordering::Relaxed);
        selected(crc, data)
    }

    static CRC_FN: AtomicPtr<()> = AtomicPtr::new(resolve as *mut ());
    let ptr = CRC_FN.load(Ordering::Relaxed);
    // SAFETY: `CRC_FN` is only ever initialized or written with a valid `CrcFn` pointer.
    let func: CrcFn = unsafe { core::mem::transmute(ptr) };
    func(crc, data)
}

#[cfg(any(
    feature = "fuzz",
    all(
        test,
        target_pointer_width = "64",
        any(target_os = "macos", target_os = "linux"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) type CrcFn = fn(u32, &[u8]) -> u32;

/// Internal hooks for fuzzing every SIMD kernel supported by the host CPU.
/// Not part of the public API and subject to change without notice.
#[doc(hidden)]
#[cfg(feature = "fuzz")]
pub mod fuzz_hooks {
    use crate::{CrcFn, DecodeEnd, DecoderState, block, encode};

    #[derive(Clone, Copy)]
    pub struct DecodeKernel(block::Supported);

    #[derive(Clone, Copy)]
    pub struct EncodeKernel(encode::Supported);

    pub fn decode_kernels() -> Vec<(&'static str, DecodeKernel)> {
        block::available_all()
            .into_iter()
            .map(|(name, kernel)| (name, DecodeKernel(kernel)))
            .collect()
    }

    pub fn decode_incremental_with(
        kernel: Option<DecodeKernel>,
        src: &[u8],
        dst: &mut Vec<u8>,
        state: &mut DecoderState,
    ) -> (usize, DecodeEnd) {
        block::decode_incremental(kernel.map(|k| k.0), src, dst, state)
    }

    pub fn decode_with(
        kernel: Option<DecodeKernel>,
        raw: bool,
        src: &[u8],
        dst: &mut [u8],
        state: &mut DecoderState,
    ) -> usize {
        block::decode(kernel.map(|k| k.0), raw, src, dst, state)
    }

    pub fn encode_kernels() -> Vec<(&'static str, EncodeKernel)> {
        encode::available_all()
            .into_iter()
            .map(|(name, kernel)| (name, EncodeKernel(kernel)))
            .collect()
    }

    pub fn encode_into_with(
        kernel: Option<EncodeKernel>,
        src: &[u8],
        line_size: u16,
        dst: &mut Vec<u8>,
    ) {
        encode::encode_into(kernel.map(|k| k.0), src, line_size, dst);
    }

    pub fn crc32_kernels() -> Vec<(&'static str, CrcFn)> {
        let mut out: Vec<(&'static str, CrcFn)> = vec![("default", crate::crc32)];
        #[cfg(target_arch = "aarch64")]
        if let Some(entry) = crate::crc_chain::available() {
            out.push(entry);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(entry) = crate::crc_fold::available() {
            out.push(entry);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_check_value() {
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xCBF4_3926);
    }

    #[test]
    fn decode_carries_state_across_chunk_splits() {
        let data: Vec<u8> = (0..=255u8).cycle().take(2048).collect();
        let encoded = encode(&data, 128);
        for split in 0..=encoded.len() {
            let (a, b) = encoded.split_at(split);
            let mut out = vec![0; encoded.len()];
            let mut state = DecoderState::default();
            let n = decode(false, a, &mut out, &mut state);
            let n = n + decode(false, b, &mut out[n..], &mut state);
            assert_eq!(&out[..n], data, "split at {split}");
        }
    }

    #[test]
    fn incremental_decode_stops_at_control_and_terminator() {
        let data: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        let wire = [encode(&data, 128).as_slice(), b"\r\n=yend\r\n"].concat();
        let mut out = Vec::with_capacity(wire.len());
        let mut state = DecoderState::default();
        let mut pos = 0;
        let end = loop {
            let chunk = &wire[pos..(pos + 7).min(wire.len())];
            let (used, end) = decode_incremental(chunk, &mut out, &mut state);
            pos += used;
            if end != DecodeEnd::None {
                break end;
            }
        };
        assert_eq!((end, &wire[pos..]), (DecodeEnd::Control, &b"end\r\n"[..]));
        assert_eq!(out, data);

        let mut state = DecoderState::default();
        let (used, end) = decode_incremental(b".\r\nrest", &mut out, &mut state);
        assert_eq!((used, end), (3, DecodeEnd::Article));
    }

    #[test]
    fn raw_decode_undoes_dot_stuffing() {
        let mut out = [0; 3];
        let n = decode(true, b"..*", &mut out, &mut DecoderState::default());
        assert_eq!(&out[..n], [b'.'.wrapping_sub(42), 0]);
    }

    #[test]
    fn decode_unescapes_carried_line_eq_state() {
        let mut out = Vec::with_capacity(4);
        let mut state = DecoderState::default();
        let (used, end) = decode_incremental(b"=", &mut out, &mut state);
        assert_eq!((used, end), (1, DecodeEnd::None));

        let mut buf = [0; 1];
        let n = decode(false, b"@", &mut buf, &mut state);
        assert_eq!((n, buf[0]), (1, b'@'.wrapping_sub(106)));
    }
}
