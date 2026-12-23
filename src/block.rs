//! The 64-byte block decoder that the SIMD kernels share.
//!
//! A kernel removes `=`, CR and LF inside the vector and compacts what is left, as
//! rapidyenc does. This file holds what is the same on every CPU: the compaction table, the
//! line-start checks and the loop that hands blocks to a kernel.

use std::sync::LazyLock;

use crate::scalar::{self, CR, DATA, DOT, ESC, LINE, LINE_EQ};
use crate::{DecodeEnd, DecoderState};

pub(crate) const BLOCK: usize = 64;
/// One block plus the byte after it, which a line-start `=` or `.` at the end of the block
/// needs.
pub(crate) const NEED: usize = BLOCK + 1;
/// Shortest tail decoded as a block instead of by scalar steps.
const MIN_TAIL: usize = 8;

/// One 16-byte shuffle entry in the compaction table, 16-byte aligned so legacy SSE
/// instructions can fold table loads directly into `pshufb`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct LutEntry([u8; 16]);

/// rapidyenc's compaction table, 32768 entries: for a 15-bit delete mask, the shuffle that
/// moves the bytes to keep to the front.
pub(crate) type Lut = *const LutEntry;
type BlocksFn = unsafe fn(*const u8, usize, *mut u8, Lut) -> (usize, usize, bool);
type TailFn = unsafe fn(*const u8, usize, *mut u8, Lut) -> Option<(usize, bool)>;

/// The block routines of one CPU feature level.
pub(crate) struct Kernel {
    /// Decodes whole blocks starting in the DATA state, while a block and its look-ahead
    /// byte remain. Returns the input consumed, the output written, and
    /// whether the last consumed byte was an unescaped `=`. Stops early at a block that
    /// scalar code must decide.
    ///
    /// SAFETY: `src` is readable for `len` bytes, `dst` is writable for `len` bytes, and
    /// the CPU supports the kernel.
    pub(crate) blocks: BlocksFn,
    /// Decodes the last `64 - skip` bytes of a call, which start in the DATA state, from
    /// the 64-byte window that ends where the call ends. Returns the output written and
    /// the escape carry, or `None` when scalar code must decide.
    ///
    /// SAFETY: `window` is readable for 64 bytes, `dst` is writable for `max(64 - skip, 16)`
    /// bytes, `skip` is below 64, and the CPU supports the kernel.
    pub(crate) tail: TailFn,
    /// Decodes whole 64-byte blocks starting in the DATA state with `raw = false` (no
    /// dot-unstuffing or end-marker checks; only unescaped `=`, CR and LF are removed).
    /// Returns the input consumed (leaving fewer than `BLOCK` bytes unconsumed), the output
    /// written, and whether the last consumed byte was an unescaped `=`.
    ///
    /// SAFETY: `src` is readable for `len` bytes, `dst` is writable for `len` bytes, and
    /// the CPU supports the kernel.
    pub(crate) plain_blocks: BlocksFn,
    /// Decodes the last `64 - skip` bytes of a `raw = false` call starting in the DATA
    /// state, from the 64-byte window that ends where the call ends. Returns the output
    /// written and the escape carry, or `None` when scalar code must run.
    ///
    /// SAFETY: `window` is readable for 64 bytes, `dst` is writable for `max(64 - skip, 16)`
    /// bytes, `skip` is below 64, and the CPU supports the kernel.
    pub(crate) plain_tail: TailFn,
    /// Whether the routines read the compaction table. Without it they get a null pointer
    /// and the 512 KiB table is never built.
    pub(crate) table: bool,
}

/// A kernel this CPU supports. Only [`available`] makes one, after the feature check, so
/// safe code cannot hand [`decode_incremental`] a kernel the CPU lacks.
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

#[cfg(all(
    test,
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn lut() -> Lut {
    LUT.as_ptr()
}

#[cfg(test)]
impl PartialEq for Supported {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

#[cfg(test)]
impl Eq for Supported {}

/// The kernels this CPU supports with their names. The first is the one that the crate
/// uses; the others are in the order of their feature levels.
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(dead_code) // Called by parity tests on little-endian aarch64; `best` returns NEON directly.
)]
pub(crate) fn available() -> Vec<(&'static str, Supported)> {
    available_filtered(true)
}

/// Every decode kernel the host CPU's instruction set supports, without production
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
        // Like rapidyenc, production skips SSSE3 on CPUs whose byte shuffle is slow.
        let shuffle_ok = has!("ssse3") && (!apply_perf_exclusions || !crate::x86::slow_shuffle());
        let popcnt = shuffle_ok && has!("popcnt");
        let plain = ("ssse3-popcnt", popcnt, &crate::x86::SSSE3_POPCNT);
        let ahead = (
            "ssse3-popcnt-ahead",
            popcnt,
            &crate::x86::SSSE3_POPCNT_AHEAD,
        );
        // The look-ahead kernel is the faster one on Tremont only. The other CPUs list it
        // after the kernel that they select, so that their tests still run it.
        let [popcnt_first, popcnt_second] = if crate::x86::look_ahead_cpu() {
            [ahead, plain]
        } else {
            [plain, ahead]
        };
        let kernels = [
            (
                "vbmi2",
                has!("avx2")
                    && has!("popcnt")
                    && has!("bmi1")
                    && has!("avx512f")
                    && has!("avx512bw")
                    && has!("avx512vl")
                    && has!("avx512vbmi2"),
                &crate::x86::VBMI2,
            ),
            (
                "avx2",
                has!("avx2") && has!("popcnt") && has!("bmi1"),
                &crate::x86::AVX2,
            ),
            (
                "avx",
                has!("avx") && has!("ssse3") && has!("popcnt"),
                &crate::x86::AVX,
            ),
            popcnt_first,
            popcnt_second,
            ("ssse3", shuffle_ok, &crate::x86::SSSE3),
            // Every `x86_64` CPU has SSE2.
            ("sse2", true, &crate::x86::SSE2),
        ];
        let supported = kernels.into_iter().filter(|kernel| kernel.1);
        supported
            .map(|(name, _, kernel)| (name, Supported(kernel)))
            .collect()
    };
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let found = {
        let _ = apply_perf_exclusions;
        // NEON is part of the aarch64 base architecture (little-endian lane layout).
        vec![("neon", Supported(&crate::neon::NEON))]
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

/// The kernel `decode` and `decode_incremental` use, or `None` for the scalar decoder.
#[inline]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little"),
    allow(clippy::unnecessary_wraps) // Non-NEON targets return `None` when no SIMD kernel is available.
)]
pub(crate) fn best() -> Option<Supported> {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // NEON is part of the aarch64 base architecture, so no runtime dispatch is needed.
        Some(Supported(&crate::neon::NEON))
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        static BEST: LazyLock<Option<Supported>> =
            LazyLock::new(|| available().first().map(|&(_, kernel)| kernel));
        *BEST
    }
}

/// The table behind [`Lut`], built on first use.
static LUT: LazyLock<Box<[LutEntry]>> = LazyLock::new(|| {
    let mut table = vec![LutEntry([0x80u8; 16]); 1 << 15].into_boxed_slice();
    for (mask, entry) in table.iter_mut().enumerate() {
        let mut kept = 0;
        for bit in 0..16u8 {
            if mask & (1 << bit) == 0 {
                entry.0[kept] = bit;
                kept += 1;
            }
        }
    }
    table
});

/// The population count of each byte of `mask`, in place.
#[cfg(target_arch = "x86_64")]
pub(crate) const fn byte_popcounts(mask: u64) -> u64 {
    let pairs = mask - ((mask >> 1) & 0x5555_5555_5555_5555);
    let nibbles = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    (nibbles + (nibbles >> 4)) & 0x0f0f_0f0f_0f0f_0f0f
}

/// Finds the stuffed dots among the line-start candidates in `starts`: bit `n` is set when
/// byte `n - 2` of the block is CR or LF. A stuffed dot is a `.` directly after CRLF.
/// Returns the dots to delete, or `None` when scalar code must decide: a possible `=y`
/// control line, or a `.` that may start the article terminator.
///
/// With `last_in_call`, the block ends where the call ends. Its last byte then has no
/// byte after it, and the state after the call lets the next call decide.
///
/// SAFETY: every candidate is inside the block and has two readable bytes before it. A
/// candidate also has one readable byte after it, unless `last_in_call` is set.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[cold]
#[inline(never)]
pub(crate) unsafe fn stuffed_dots(
    block: *const u8,
    starts: u64,
    last_in_call: bool,
) -> Option<u64> {
    // SAFETY: passed on from the caller.
    unsafe { line_starts(block, starts, last_in_call) }.ok()
}

/// [`stuffed_dots`], with the first candidate that scalar code must decide as the error.
///
/// SAFETY: as for [`stuffed_dots`].
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline]
pub(crate) unsafe fn line_starts(
    block: *const u8,
    mut starts: u64,
    last_in_call: bool,
) -> Result<u64, usize> {
    let mut dots = 0u64;
    while starts != 0 {
        let at = starts.trailing_zeros() as usize;
        let has_next = !(last_in_call && at + 1 == BLOCK);
        // SAFETY: the caller guarantees the bytes at `at - 2`, `at - 1` and `at`, and the
        // byte at `at + 1` when `has_next` is set.
        let (before, first, next) = unsafe {
            let here = block.add(at);
            let next = if has_next { *here.add(1) } else { 0 };
            ([*here.sub(2), *here.sub(1)], *here, next)
        };
        if first == b'=' && next == b'y' {
            return Err(at);
        }
        if first == b'.' && before == *b"\r\n" {
            if matches!(next, b'\r' | b'=') {
                return Err(at);
            }
            dots |= 1 << at;
        }
        starts &= starts - 1;
    }
    Ok(dots)
}

/// The state after a kernel run, from the escape carry and the last three bytes consumed.
fn exit_state(esc: bool, last: &[u8]) -> i32 {
    match (esc, last) {
        (true, [b'\r', b'\n', _]) => LINE_EQ,
        (true, _) => ESC,
        (false, [_, b'\r', b'\n']) => LINE,
        (false, [_, _, b'\r']) => CR,
        (false, [b'\r', b'\n', b'.']) => DOT,
        (false, _) => DATA,
    }
}

/// The `decode` state after a kernel run (no end-marker states).
fn decode_exit_state(esc: bool, last: [u8; 2]) -> i32 {
    match (esc, last) {
        (true, _) => ESC,
        (false, [b'\r', b'\n']) => LINE,
        (false, [_, b'\r']) => CR,
        (false, _) => DATA,
    }
}

/// Decodes `raw = false` yEnc from `src` (at least `BLOCK` bytes) into `dst` (exactly
/// `src.len()` bytes) using `kernel`.
#[inline]
fn decode_plain(
    kernel: &'static Kernel,
    src: &[u8],
    dst: &mut [u8],
    state: &mut DecoderState,
    lut: Lut,
) -> usize {
    let mut used = 0usize;
    let mut written = 0usize;
    if matches!(state.0, ESC | LINE_EQ) {
        dst[0] = src[0].wrapping_sub(106);
        used = 1;
        written = 1;
    }
    let rest = src.len() - used;
    if rest >= BLOCK {
        // SAFETY: `src[used..]` is readable for `rest` bytes, `dst[written..]` is writable
        // for at least `rest` bytes (`dst.len() == src.len()` and `written <= used`), and
        // `kernel` came from `available`.
        let (consumed, more_out, esc) = unsafe {
            (kernel.plain_blocks)(
                src.as_ptr().add(used),
                rest,
                dst.as_mut_ptr().add(written),
                lut,
            )
        };
        used += consumed;
        written += more_out;
        if esc {
            if used < src.len() {
                dst[written] = src[used].wrapping_sub(106);
                used += 1;
                written += 1;
            } else {
                state.0 = ESC;
                return written;
            }
        }
    }
    let rest = src.len() - used;
    let spare = dst.len() - written;
    if (MIN_TAIL..BLOCK).contains(&rest) && spare >= rest.max(16) {
        // SAFETY: `src.len() >= BLOCK` so `window` is the last 64 bytes of `src`,
        // `rest` is in `MIN_TAIL..BLOCK` so `skip` is in `1..64`, `spare >= rest.max(16)`,
        // and `kernel` came from `available`.
        let done = unsafe {
            let window = src.as_ptr().add(src.len() - BLOCK);
            (kernel.plain_tail)(window, BLOCK - rest, dst.as_mut_ptr().add(written), lut)
        };
        if let Some((more_out, esc)) = done {
            written += more_out;
            state.0 = if esc { ESC } else { DATA };
            return written;
        }
    }
    state.0 = DATA;
    written + scalar::decode(false, &src[used..], &mut dst[written..], state)
}

/// Decodes yEnc from `src` into `dst` (which must be at least `src.len()` bytes) without
/// stopping at end markers. Uses `kernel` when the input is at least one block; falls back
/// to the SWAR scalar decoder otherwise.
///
/// Never writes past `dst[..src.len()]`.
#[inline]
pub(crate) fn decode(
    kernel: Option<Supported>,
    raw: bool,
    src: &[u8],
    dst: &mut [u8],
    state: &mut DecoderState,
) -> usize {
    assert!(dst.len() >= src.len(), "yEnc decode buffer too small");
    let dst = &mut dst[..src.len()];
    if src.len() < BLOCK {
        return scalar::decode(raw, src, dst, state);
    }
    let Some(Supported(kernel)) = kernel else {
        return scalar::decode(raw, src, dst, state);
    };
    let lut = if kernel.table {
        LUT.as_ptr()
    } else {
        std::ptr::null()
    };
    if !raw {
        return decode_plain(kernel, src, dst, state, lut);
    }
    let mut phase = match state.0 {
        ESC | LINE_EQ => ESC,
        LINE | CR => state.0,
        _ => DATA,
    };
    let mut used = 0usize;
    let mut written = 0usize;
    loop {
        while used < src.len() && phase != DATA {
            let byte = src[used];
            used += 1;
            phase = match (phase, byte) {
                (ESC, _) => {
                    dst[written] = byte.wrapping_sub(106);
                    written += 1;
                    if byte == b'\r' { CR } else { DATA }
                }
                (CR, b'\n') => LINE,
                (LINE, b'.') | (_, b'\n') => DATA,
                (_, b'=') => ESC,
                (_, b'\r') => CR,
                _ => {
                    dst[written] = byte.wrapping_sub(42);
                    written += 1;
                    DATA
                }
            };
        }
        let rest = src.len() - used;
        if rest < NEED {
            let spare = dst.len() - written;
            if rest >= MIN_TAIL && spare >= rest.max(16) {
                // SAFETY: `window` is the last 64 bytes of `src`, `rest` is in
                // `MIN_TAIL..=BLOCK` so `skip` is below 64, `spare >= rest.max(16)`, and
                // `kernel` came from `available`.
                let done = unsafe {
                    let window = src.as_ptr().add(src.len() - BLOCK);
                    (kernel.tail)(window, BLOCK - rest, dst.as_mut_ptr().add(written), lut)
                };
                if let Some((more_out, esc)) = done {
                    written += more_out;
                    // `src.len() >= BLOCK >= 2`, so `last_chunk::<2>()` is always `Some`.
                    let last = *src.last_chunk::<2>().expect("src.len() >= BLOCK >= 2");
                    state.0 = decode_exit_state(esc, last);
                    return written;
                }
            }
            break;
        }
        // SAFETY: `src[used..]` is readable for `rest` bytes and `dst[written..]` is writable
        // for at least `rest` bytes because `dst.len() == src.len()` and output never exceeds
        // input. `kernel` came from `available`.
        let (consumed, more_out, esc) = unsafe {
            (kernel.blocks)(
                src.as_ptr().add(used),
                rest,
                dst.as_mut_ptr().add(written),
                lut,
            )
        };
        written += more_out;
        if consumed > 0 {
            used += consumed;
            phase = if let Some(&last) = src[..used].last_chunk::<2>() {
                decode_exit_state(esc, last)
            } else {
                decode_exit_state(esc, [b'x', src[0]])
            };
        }
        if src.len() - used >= NEED {
            let mut sub_state = DecoderState(phase);
            written += scalar::decode(
                true,
                &src[used..used + BLOCK],
                &mut dst[written..],
                &mut sub_state,
            );
            phase = sub_state.0;
            used += BLOCK;
        }
    }
    state.0 = phase;
    written + scalar::decode(true, &src[used..], &mut dst[written..], state)
}

/// Decodes dot-stuffed yEnc from `src` into the spare capacity of `dst` with `kernel`, or
/// with the scalar decoder when there is none.
#[inline]
pub(crate) fn decode_incremental(
    kernel: Option<Supported>,
    src: &[u8],
    dst: &mut Vec<u8>,
    state: &mut DecoderState,
) -> (usize, DecodeEnd) {
    // Like rapidyenc, consume no more input than the spare output capacity.
    let src = &src[..src.len().min(dst.capacity() - dst.len())];
    let Some(Supported(kernel)) = kernel else {
        return scalar::decode_incremental(src, dst, state);
    };
    // No kernel takes less than a block, so such a call does not build the table either.
    if src.len() < BLOCK {
        return scalar::decode_incremental(src, dst, state);
    }
    let lut = if kernel.table {
        LUT.as_ptr()
    } else {
        std::ptr::null()
    };
    let mut used = 0;
    loop {
        // The kernels start in the DATA state.
        if used < src.len() && state.0 != DATA {
            let base_len = dst.len();
            // SAFETY: `base_len <= dst.capacity()`.
            let start = unsafe { dst.as_mut_ptr().add(base_len) };
            let mut ptr = start;
            while used < src.len() && state.0 != DATA {
                // SAFETY: `src` was capped to initial spare capacity, and output never exceeds
                // input, so `ptr` stays within `dst`'s spare capacity.
                let end = unsafe { scalar::step_ptr(src[used], &mut ptr, state) };
                used += 1;
                if end != DecodeEnd::None {
                    // SAFETY: `ptr` initialized `ptr - start` bytes in spare capacity.
                    unsafe { dst.set_len(base_len + ptr.offset_from_unsigned(start)) };
                    return (used, end);
                }
            }
            // SAFETY: `ptr` initialized `ptr - start` bytes in spare capacity.
            unsafe { dst.set_len(base_len + ptr.offset_from_unsigned(start)) };
        }
        let rest = src.len() - used;
        if rest < NEED {
            // The last bytes of the call have no look-ahead byte, so `blocks` cannot take
            // them. Decode them from the window that ends where the call ends.
            let spare = dst.capacity() - dst.len();
            if rest >= MIN_TAIL && src.len() >= BLOCK && spare >= rest.max(16) {
                // SAFETY: the window is the last 64 bytes of `src`, `rest` is 1..=64 so
                // the skip is below 64, the spare capacity was checked above, and the
                // kernel came from `available`.
                let done = unsafe {
                    let window = src.as_ptr().add(src.len() - BLOCK);
                    (kernel.tail)(window, BLOCK - rest, dst.as_mut_ptr().add(dst.len()), lut)
                };
                if let Some((written, esc)) = done {
                    // SAFETY: the kernel initialised `written` bytes of spare capacity.
                    unsafe { dst.set_len(dst.len() + written) };
                    used = src.len();
                    state.0 = exit_state(esc, &src[used - 3..]);
                    return (used, DecodeEnd::None);
                }
            }
            break;
        }
        // SAFETY: `src[used..]` is readable for `rest` bytes. The cap on `src` leaves at
        // least `rest` bytes of spare capacity, because the output so far is no longer
        // than the input so far. The kernel came from `available`.
        let (consumed, written, esc) = unsafe {
            (kernel.blocks)(
                src.as_ptr().add(used),
                rest,
                dst.as_mut_ptr().add(dst.len()),
                lut,
            )
        };
        // SAFETY: the kernel initialised `written` bytes of spare capacity.
        unsafe { dst.set_len(dst.len() + written) };
        if consumed > 0 {
            used += consumed;
            state.0 = if let Some(last) = src[..used].last_chunk::<3>() {
                exit_state(esc, last)
            } else {
                // The kernel stopped less than three bytes into the call. It started in
                // the DATA state, so the bytes before the call count as data.
                let mut last = [b'x'; 3];
                last[3 - used..].copy_from_slice(&src[..used]);
                exit_state(esc, &last)
            };
        }
        // With a block and its look-ahead byte still unread, the kernel stopped at a
        // block it would not take. Scalar code decodes that block.
        if src.len() - used >= NEED {
            let (more, end) = scalar::decode_incremental(&src[used..used + BLOCK], dst, state);
            used += more;
            if end != DecodeEnd::None {
                return (used, end);
            }
        }
    }
    let (more, end) = scalar::decode_incremental(&src[used..], dst, state);
    (used + more, end)
}
