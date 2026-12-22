//! Shared SIMD yEnc encoder driver, lookup tables and CPU dispatch.
//!
//! Each architecture kernel encodes directly into spare `Vec` capacity; AVX2 and NEON
//! consume the whole chunk while older x86 kernels hand any short tail to
//! [`encode_scalar_tail`]. Output matches rapidyenc byte for byte.

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
use std::sync::LazyLock;

use crate::scalar;

/// Minimum line size handled by the SIMD driver; shorter lines use [`scalar::encode_into`].
const MIN_SIMD_LINE: usize = 12;

/// Minimum input length any SIMD encoder kernel can process; shorter inputs use
/// [`scalar::encode_into`] directly without reserving SIMD overhang.
const MIN_SIMD_LEN: usize = 64;

/// Extra writable bytes kept past the worst-case encoded output so SIMD kernels and the
/// scalar tail can issue overlapping 4/16/32-byte stores without bounds checks.
const STORE_OVERHANG: usize = 64;

/// Minimum input bytes worth dispatching per chunk before growing `dst`.
const MIN_CHUNK_IN: usize = 512;

/// Lookup table for mid-line bytes: `0` when the byte must be escaped (`\0`, `\n`, `\r`,
/// `=`), otherwise the encoded wire byte `(byte + 42) & 0xff`.
pub(crate) const ESCAPE_LUT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0u8;
    loop {
        let wire = i.wrapping_add(42);
        table[i as usize] = if matches!(wire, 0 | b'\r' | b'\n' | b'=') {
            0
        } else {
            wire
        };
        if i == u8::MAX {
            break;
        }
        i += 1;
    }
    table
};

/// Lookup table for line-edge bytes: `[b'=', wire + 64]` when the byte must be escaped at
/// line start (`\0`, `\t`, `\n`, `\r`, `' '`, `'.'`, `'='`), otherwise `[0, 0]`.
pub(crate) const ESCAPED_LUT: [[u8; 2]; 256] = {
    let mut table = [[0u8; 2]; 256];
    let mut i = 0u8;
    loop {
        let wire = i.wrapping_add(42);
        if matches!(wire, 0 | b'\t' | b'\n' | b'\r' | b' ' | b'.' | b'=') {
            table[i as usize] = [b'=', wire.wrapping_add(64)];
        }
        if i == u8::MAX {
            break;
        }
        i += 1;
    }
    table
};

/// Encodes a prefix of `src` into `dst`, advancing `*col`. Returns `(consumed, written)`.
///
/// SAFETY: `src` is readable for `len` bytes, `dst` is writable for
/// `max_encoded_len(len, line_size)` bytes, `line_size >= MIN_SIMD_LINE`, and the CPU
/// supports this kernel.
type EncodeFn = unsafe fn(usize, &mut usize, *const u8, usize, *mut u8) -> (usize, usize);

/// An encoder kernel for one CPU feature level.
pub(crate) struct Kernel {
    pub(crate) encode: EncodeFn,
}

/// An encoder kernel this CPU supports. Only [`available`] constructs one after checking CPU
/// features, so safe code cannot run a kernel the CPU lacks.
#[derive(Clone, Copy)]
pub(crate) struct Supported(&'static Kernel);

#[cfg(all(
    test,
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
impl Supported {
    pub(crate) const fn kernel(self) -> &'static Kernel {
        self.0
    }
}

#[cfg(test)]
impl PartialEq for Supported {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

#[cfg(test)]
impl Eq for Supported {}

/// The encoder kernels this CPU supports, best first.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(dead_code) // Called by parity tests on aarch64; `best` returns NEON directly.
)]
pub(crate) fn available() -> Vec<(&'static str, Supported)> {
    available_filtered(true)
}

/// Every encoder kernel the host CPU's instruction set supports, without production
/// performance exclusions (such as `slow_shuffle`).
#[cfg(feature = "fuzz")]
pub(crate) fn available_all() -> Vec<(&'static str, Supported)> {
    available_filtered(false)
}

#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(dead_code) // Called by `available` (parity tests) and `available_all` (`fuzz` feature).
)]
fn available_filtered(apply_perf_exclusions: bool) -> Vec<(&'static str, Supported)> {
    #[cfg(target_arch = "x86_64")]
    let found = {
        use std::arch::is_x86_feature_detected as has;
        let shuffle_ok = has!("ssse3") && (!apply_perf_exclusions || !crate::x86::slow_shuffle());
        let kernels = [
            (
                "vbmi2",
                has!("avx2")
                    && has!("popcnt")
                    && has!("bmi1")
                    && has!("bmi2")
                    && has!("lzcnt")
                    && has!("avx512f")
                    && has!("avx512bw")
                    && has!("avx512vl")
                    && has!("avx512vbmi2"),
                &crate::encode_x86::VBMI2,
            ),
            (
                "avx2",
                has!("avx2") && has!("popcnt"),
                &crate::encode_avx2::AVX2,
            ),
            (
                "avx",
                has!("avx") && has!("ssse3") && has!("popcnt"),
                &crate::encode_x86::AVX,
            ),
            (
                "ssse3-popcnt",
                shuffle_ok && has!("popcnt"),
                &crate::encode_x86::SSSE3_POPCNT,
            ),
            ("ssse3", shuffle_ok, &crate::encode_x86::SSSE3),
            // Every `x86_64` CPU has SSE2.
            ("sse2", true, &crate::encode_x86::SSE2),
        ];
        kernels
            .into_iter()
            .filter(|kernel| kernel.1)
            .map(|(name, _, kernel)| (name, Supported(kernel)))
            .collect()
    };
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let found = {
        let _ = apply_perf_exclusions;
        // NEON is part of the aarch64 base architecture.
        vec![("neon", Supported(&crate::encode_neon::NEON))]
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )))]
    let found = {
        let _ = apply_perf_exclusions;
        Vec::new()
    };
    found
}

/// The encoder kernel [`encode_into`] uses, or `None` for the scalar encoder.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(clippy::unnecessary_wraps) // Non-aarch64 targets return `None` when no SIMD kernel is available.
)]
pub(crate) fn best() -> Option<Supported> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // NEON is part of the aarch64 base architecture, so no runtime dispatch is needed.
        Some(Supported(&crate::encode_neon::NEON))
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        static BEST: LazyLock<Option<Supported>> =
            LazyLock::new(|| available().first().map(|&(_, kernel)| kernel));
        *BEST
    }
}

/// Upper bound on writable bytes needed to encode `len` bytes with `line_size >= MIN_SIMD_LINE`,
/// including SIMD store overhang and an optional leading CRLF when resuming at end of line.
#[inline]
pub(crate) const fn max_encoded_len(len: usize, line_size: usize) -> usize {
    let escaped = len.saturating_mul(2);
    let breaks = escaped / line_size + 1;
    escaped
        .saturating_add(breaks.saturating_mul(2))
        .saturating_add(STORE_OVERHANG)
}

/// Largest input chunk `n` such that `max_encoded_len(n, line_size) <= spare`, for
/// `line_size >= MIN_SIMD_LINE`.
#[inline]
const fn max_input_for_spare(spare: usize, line_size: usize) -> usize {
    let Some(avail) = spare.checked_sub(STORE_OVERHANG + 2) else {
        return 0;
    };
    let num = (avail as u128) * (line_size as u128);
    let den = (line_size as u128) * 2 + 4;
    let fit = num / den;
    if fit > usize::MAX as u128 {
        usize::MAX
    } else {
        // `fit <= usize::MAX` was checked above.
        #[allow(clippy::cast_possible_truncation)]
        {
            fit as usize
        }
    }
}

/// Encodes `src` into `dst` starting at `*col`, for `line_size >= MIN_SIMD_LINE`.
/// Returns the number of bytes written.
///
/// SAFETY: `dst` must be writable for at least `max_encoded_len(src.len(), line_size)` bytes.
pub(crate) unsafe fn encode_scalar_tail(
    line_size: usize,
    col: &mut usize,
    src: &[u8],
    dst: *mut u8,
) -> usize {
    let mut p = dst;
    let mut i = 0;
    let mut c_col = *col;
    if c_col == 0 && i < src.len() {
        let byte = src[i];
        i += 1;
        let esc = ESCAPED_LUT[usize::from(byte)];
        if esc[0] != 0 {
            // SAFETY: caller guarantees capacity.
            unsafe {
                p.cast::<[u8; 2]>().write(esc);
                p = p.add(2);
            }
            c_col = 2;
        } else {
            // SAFETY: caller guarantees capacity.
            unsafe {
                p.write(byte.wrapping_add(42));
                p = p.add(1);
            }
            c_col = 1;
        }
    }
    while i < src.len() {
        let mut byte = src[i];
        i += 1;
        if c_col < line_size - 1 {
            let wire = ESCAPE_LUT[usize::from(byte)];
            if wire == 0 {
                // SAFETY: caller guarantees capacity.
                unsafe {
                    p.cast::<[u8; 2]>().write([b'=', byte.wrapping_add(106)]);
                    p = p.add(2);
                }
                c_col += 2;
            } else {
                // SAFETY: caller guarantees capacity.
                unsafe {
                    p.write(wire);
                    p = p.add(1);
                }
                c_col += 1;
            }
        } else {
            if c_col < line_size {
                let esc = ESCAPED_LUT[usize::from(byte)];
                if esc[0] != 0 && byte != b'.'.wrapping_sub(42) {
                    // SAFETY: caller guarantees capacity.
                    unsafe {
                        p.cast::<[u8; 2]>().write(esc);
                        p = p.add(2);
                    }
                    c_col += 2;
                } else {
                    // SAFETY: caller guarantees capacity.
                    unsafe {
                        p.write(byte.wrapping_add(42));
                        p = p.add(1);
                    }
                    c_col += 1;
                }
                if i == src.len() {
                    break;
                }
                byte = src[i];
                i += 1;
            }
            // Handle EOL: write CRLF + first char of the next line.
            let esc = ESCAPED_LUT[usize::from(byte)];
            if esc[0] != 0 {
                // SAFETY: caller guarantees capacity.
                unsafe {
                    p.cast::<[u8; 4]>().write([b'\r', b'\n', esc[0], esc[1]]);
                    p = p.add(4);
                }
                c_col = 2;
            } else {
                // SAFETY: caller guarantees capacity.
                unsafe {
                    p.cast::<[u8; 4]>()
                        .write([b'\r', b'\n', byte.wrapping_add(42), 0]);
                    p = p.add(3);
                }
                c_col = 1;
            }
        }
    }
    *col = c_col;
    // SAFETY: `p` started at `dst` and advanced within the caller's writable buffer.
    unsafe { p.offset_from_unsigned(dst) }
}

/// Appends `src` to `dst` using safe bounds-checked pushes, starting at `*col`, for
/// `line_size >= MIN_SIMD_LINE`. Used for the small tail when `dst`'s remaining spare
/// capacity is below worst-case SIMD headroom so close-fitting buffers are not doubled.
fn encode_scalar_push(line_size: usize, col: &mut usize, src: &[u8], dst: &mut Vec<u8>) {
    let mut i = 0;
    let mut c_col = *col;
    if c_col == 0 && i < src.len() {
        let byte = src[i];
        i += 1;
        let esc = ESCAPED_LUT[usize::from(byte)];
        if esc[0] != 0 {
            dst.extend_from_slice(&esc);
            c_col = 2;
        } else {
            dst.push(byte.wrapping_add(42));
            c_col = 1;
        }
    }
    while i < src.len() {
        let mut byte = src[i];
        i += 1;
        if c_col < line_size - 1 {
            let wire = ESCAPE_LUT[usize::from(byte)];
            if wire == 0 {
                dst.extend_from_slice(&[b'=', byte.wrapping_add(106)]);
                c_col += 2;
            } else {
                dst.push(wire);
                c_col += 1;
            }
        } else {
            if c_col < line_size {
                let esc = ESCAPED_LUT[usize::from(byte)];
                if esc[0] != 0 && byte != b'.'.wrapping_sub(42) {
                    dst.extend_from_slice(&esc);
                    c_col += 2;
                } else {
                    dst.push(byte.wrapping_add(42));
                    c_col += 1;
                }
                if i == src.len() {
                    break;
                }
                byte = src[i];
                i += 1;
            }
            let esc = ESCAPED_LUT[usize::from(byte)];
            if esc[0] != 0 {
                dst.extend_from_slice(&[b'\r', b'\n', esc[0], esc[1]]);
                c_col = 2;
            } else {
                dst.extend_from_slice(&[b'\r', b'\n', byte.wrapping_add(42)]);
                c_col = 1;
            }
        }
    }
    *col = c_col;
}

/// Appends the yEnc encoding of `src` to `dst` using `kernel`, or scalar code when `kernel`
/// is `None` or `line_size < MIN_SIMD_LINE`.
#[inline]
pub(crate) fn encode_into(
    kernel: Option<Supported>,
    src: &[u8],
    line_size: u16,
    dst: &mut Vec<u8>,
) {
    if src.is_empty() {
        return;
    }
    let width = usize::from(line_size);
    let Some(Supported(kernel)) = kernel else {
        scalar::encode_into(src, line_size, dst);
        return;
    };
    if width < MIN_SIMD_LINE || src.len() < MIN_SIMD_LEN {
        scalar::encode_into(src, line_size, dst);
        return;
    }

    // Reserve for typical expansion (~3.2% at line_size 128) only when `dst` provably cannot
    // fit even 1:1 output. Otherwise keep the caller's pre-sized buffer: geometric chunking
    // runs SIMD while worst-case headroom exists, and `encode_scalar_push` finishes any small
    // remainder without doubling a close-fitting buffer.
    if dst.capacity() - dst.len() < src.len() {
        let typical = src.len() + src.len() / 20 + (src.len() * 2) / width + STORE_OVERHANG + 64;
        dst.reserve(typical);
    }

    let mut pos = 0;
    let mut col = 0usize;
    while pos < src.len() {
        let rest = src.len() - pos;
        let spare = dst.capacity() - dst.len();
        let mut take = max_input_for_spare(spare, width).min(rest);
        if take < rest && take < MIN_CHUNK_IN {
            if rest > spare {
                // yEnc output is always at least `rest` bytes, so `dst` must grow. Reserve
                // enough for the remainder even in the worst case so we grow at most once.
                dst.reserve(max_encoded_len(rest, width));
                take = rest;
            } else {
                // Only a small tail remains (`rest <= spare` and `take < MIN_CHUNK_IN`).
                // Finish with bounds-checked pushes so a close-fitting buffer is not doubled
                // when the output actually fits.
                encode_scalar_push(width, &mut col, &src[pos..], dst);
                break;
            }
        }

        let chunk = &src[pos..pos + take];
        let base_len = dst.len();
        let bound = max_encoded_len(take, width);
        debug_assert!(dst.capacity() - base_len >= bound);
        // SAFETY: `take <= max_input_for_spare(spare, width)` (or we just reserved
        // `max_encoded_len(rest, width)`), so `dst`'s spare capacity is at least `bound`.
        // `width >= MIN_SIMD_LINE`, and `kernel` came from `available`.
        let written = unsafe {
            let out = dst.as_mut_ptr().add(base_len);
            let (consumed, simd_written) =
                (kernel.encode)(width, &mut col, chunk.as_ptr(), chunk.len(), out);
            let tail_written =
                encode_scalar_tail(width, &mut col, &chunk[consumed..], out.add(simd_written));
            simd_written + tail_written
        };
        debug_assert!(written <= bound);
        debug_assert!(base_len + written <= dst.capacity());
        // SAFETY: `kernel.encode` and `encode_scalar_tail` initialized `written` bytes of
        // spare capacity, and `written <= bound <= dst.capacity() - base_len`.
        unsafe { dst.set_len(base_len + written) };
        pos += take;
    }

    // Trailing space or tab at the end of the encoded body must be escaped.
    if let Some(&last @ (b' ' | b'\t')) = dst.last() {
        let last_idx = dst.len() - 1;
        dst[last_idx] = b'=';
        dst.push(last.wrapping_add(64));
    }
}

/// Runs `kernel` and `encode_scalar_tail` into a buffer with `CANARY` guard bytes immediately
/// past `max_encoded_len(src.len(), line_size)`, returning the encoded bytes and asserting no
/// store crossed the promised bound.
#[cfg(test)]
pub(crate) fn encode_checked_bounds(kernel: Supported, src: &[u8], line_size: u16) -> Vec<u8> {
    const CANARY: u8 = 0xA5;
    const GUARD: usize = 256;
    let width = usize::from(line_size);
    assert!(width >= MIN_SIMD_LINE);
    let bound = max_encoded_len(src.len(), width);
    let mut buf = vec![CANARY; bound + GUARD];
    let mut col = 0;
    // SAFETY: `buf` is writable for `bound` bytes (plus `GUARD`), `width >= MIN_SIMD_LINE`,
    // and `kernel` came from `available`.
    let written = unsafe {
        let (consumed, simd_written) =
            (kernel.0.encode)(width, &mut col, src.as_ptr(), src.len(), buf.as_mut_ptr());
        let tail_written = encode_scalar_tail(
            width,
            &mut col,
            &src[consumed..],
            buf.as_mut_ptr().add(simd_written),
        );
        simd_written + tail_written
    };
    assert!(
        written <= bound,
        "written {written} exceeded max_encoded_len {bound}"
    );
    assert!(
        buf[bound..].iter().all(|&b| b == CANARY),
        "kernel wrote past max_encoded_len ({bound}) into guard region"
    );
    buf.truncate(written);
    if let Some(&last @ (b' ' | b'\t')) = buf.last() {
        let last_idx = buf.len() - 1;
        buf[last_idx] = b'=';
        buf.push(last.wrapping_add(64));
    }
    buf
}
