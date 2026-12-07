//! The SSE2, SSSE3, AVX, AVX2 and AVX-512 VBMI2 yEnc encoder kernels (`x86_64`).
//! `encode.rs` holds the driver and scalar tail.
#![allow(clippy::cast_possible_truncation)] // 64-bit only: values are bounded by vector/line lengths.

use std::sync::LazyLock;

use core::arch::x86_64::{
    __m128i, _mm_abs_epi8, _mm_add_epi8, _mm_adds_epi8, _mm_alignr_epi8, _mm_and_si128,
    _mm_andnot_si128, _mm_cmpeq_epi8, _mm_cvtsi32_si128, _mm_extract_epi8, _mm_load_si128,
    _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi8, _mm_shuffle_epi8,
    _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_sub_epi8, _mm256_abs_epi8,
    _mm256_add_epi8, _mm256_adds_epi8, _mm256_andnot_si256, _mm256_blendv_epi8,
    _mm256_broadcastsi128_si256, _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi8,
    _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_load_si256, _mm256_loadu_si256,
    _mm256_mask_expand_epi8, _mm256_movemask_epi8, _mm256_permute2x128_si256, _mm256_set_epi64x,
    _mm256_set1_epi8, _mm256_shuffle_epi8, _mm256_storeu_si256, _mm256_ternarylogic_epi32,
    _pdep_u64, _pext_u64,
};

use crate::encode::{ESCAPED_LUT, Kernel};

pub(crate) static SSE2: Kernel = Kernel {
    encode: encode_sse2,
};
pub(crate) static SSSE3: Kernel = Kernel {
    encode: encode_ssse3,
};
pub(crate) static SSSE3_POPCNT: Kernel = Kernel {
    encode: encode_ssse3_popcnt,
};
pub(crate) static AVX: Kernel = Kernel { encode: encode_avx };
pub(crate) static AVX2: Kernel = Kernel {
    encode: encode_avx2,
};
pub(crate) static VBMI2: Kernel = Kernel {
    encode: encode_vbmi2,
};

/// 16-byte aligned shuffle + add-mix pair for expanding 8 bytes into up to 16 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ShufMix {
    shuf: [u8; 16],
    mix: [u8; 16],
}

/// 16-byte aligned 32-byte mask + 32-byte add-mix entry for the 1-escape fast path.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ExpandEntry16 {
    mask_a: [i8; 16],
    mask_b: [i8; 16],
    mix_a: [u8; 16],
    mix_b: [u8; 16],
}

/// 32-byte aligned 32-byte shuffle entry for AVX2 16-byte expansion.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Shuf32([u8; 32]);

/// 32-byte aligned 32-byte merge-mask + 32-byte add-mix entry for the AVX2 1-escape path.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct ExpandEntry32 {
    mask: [i8; 32],
    mix: [u8; 32],
}

/// Packed little-endian EOL last-char + CRLF output: either `[b'=', wire + 64, b'\r', b'\n']`
/// (bit 27 set, length 4) or `[wire, b'\r', b'\n', 0]` (bit 27 clear, length 3).
const EOL_LAST_CHAR: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let wire = (i as u8).wrapping_add(42);
        let bytes = if matches!(wire, 0 | b'\t' | b'\n' | b'\r' | b' ' | b'=') {
            [b'=', wire.wrapping_add(64), b'\r', b'\n']
        } else {
            [wire, b'\r', b'\n', 0]
        };
        table[i] = u32::from_le_bytes(bytes);
        i += 1;
    }
    table
};

/// `1` if the byte must be escaped only at line start (`' '`, `'\t'`, `'.'`), else `0`.
const EOL_FIRST_MASK: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let wire = (i as u8).wrapping_add(42);
        table[i] = if matches!(wire, b'\t' | b' ' | b'.') {
            1
        } else {
            0
        };
        i += 1;
    }
    table
};

/// `8 + popcnt(i)` for every byte `i`.
const BITS_SET_PLUS8: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = 8 + (i as u8).count_ones() as u8;
        i += 1;
    }
    table
};

/// `pshufb` lookup table indexed by `abs(byte) & 15` (mid-line) or `adds(abs(byte), 88) & 15`
/// (line start, lane 0). Matches rapidyenc's `encoder_sse_base.h` / `encoder_avx_base.h`.
#[repr(C, align(16))]
struct Aligned16([i8; 16]);

static CMP_TBL: Aligned16 = Aligned16([
    b'\n'.wrapping_sub(42).cast_signed(),
    (-42i8),
    b' '.wrapping_sub(42).cast_signed(),
    b'='.wrapping_sub(42).cast_signed(),
    (-42i8),
    b'\r'.wrapping_sub(42).cast_signed(),
    (-42i8),
    (-42i8),
    b'\n'.wrapping_sub(42).cast_signed(),
    b'\t'.wrapping_sub(42).cast_signed(),
    0u8.wrapping_sub(42).cast_signed(),
    b'='.wrapping_sub(42).cast_signed(),
    b'.'.wrapping_sub(42).cast_signed(),
    b'\r'.wrapping_sub(42).cast_signed(),
    (-42i8),
    0u8.wrapping_sub(42).cast_signed(),
]);

struct SseTables {
    shuf_mix: [ShufMix; 256],
    expand_mask: [u16; 256],
    expand_maskmix: [ExpandEntry16; 33],
    expand_shufmaskmix: [ExpandEntry16; 33],
}

static SSE_TABLES: LazyLock<SseTables> = LazyLock::new(|| {
    let mut shuf_mix = [ShufMix {
        shuf: [0; 16],
        mix: [0; 16],
    }; 256];
    let mut expand_mask = [0u16; 256];
    for i in 0..256usize {
        let mut k = i;
        let mut expand = 0u16;
        let mut p = 0usize;
        for j in 0..8usize {
            if k & 1 != 0 {
                shuf_mix[i].shuf[j + p] = 0xf0 + j as u8;
                p += 1;
            }
            expand |= 1u16 << (j + p);
            shuf_mix[i].shuf[j + p] = j as u8;
            k >>= 1;
        }
        while p < 8 {
            shuf_mix[i].shuf[8 + p] = (8 + p + 0x40) as u8;
            p += 1;
        }
        expand_mask[i] = expand;
        let mut prev_esc = false;
        for pos in 0..16usize {
            let is_esc = (shuf_mix[i].shuf[pos] & 0xf0) == 0xf0;
            let mut add = 42u8;
            if is_esc {
                add = b'=';
            } else if prev_esc {
                add = 42 + 64;
            }
            shuf_mix[i].mix[pos] = add;
            prev_esc = is_esc;
        }
    }

    let mut expand_maskmix = [ExpandEntry16 {
        mask_a: [0; 16],
        mask_b: [0; 16],
        mix_a: [0; 16],
        mix_b: [0; 16],
    }; 33];
    let mut expand_shufmaskmix = expand_maskmix;
    // Indexed by `idx = 0` when `mask == 0` (`n = 32`), or `idx = bit + 1` (`n = bit`).
    for idx in 0..33usize {
        let n = if idx == 0 { 32 } else { idx - 1 };
        for j in 0..32usize {
            let m = if n > j { -1i8 } else { 0i8 };
            let mix = if n == j {
                b'='
            } else if n + 1 == j {
                42 + 64
            } else {
                42
            };
            if j < 16 {
                expand_maskmix[idx].mask_a[j] = m;
                expand_maskmix[idx].mix_a[j] = mix;
                expand_shufmaskmix[idx].mask_a[j] = if n == j {
                    -1i8
                } else {
                    (j - usize::from(n < j)) as i8
                };
                expand_shufmaskmix[idx].mix_a[j] = mix;
            } else {
                let k = j - 16;
                expand_maskmix[idx].mask_b[k] = m;
                expand_maskmix[idx].mix_b[k] = mix;
                expand_shufmaskmix[idx].mask_b[k] = if n >= j { -1i8 } else { 0i8 };
                expand_shufmaskmix[idx].mix_b[k] = mix;
            }
        }
    }

    SseTables {
        shuf_mix,
        expand_mask,
        expand_maskmix,
        expand_shufmaskmix,
    }
});

/// 32-byte aligned merge-mask + add-mix table for the AVX2 0/1-escape fast path.
/// Indexed by `mask.leading_zeros()` (`32` when `mask == 0`, else `31 - bit`).
static AVX2_MERGEMIX: [ExpandEntry32; 33] = {
    let mut table = [ExpandEntry32 {
        mask: [0; 32],
        mix: [0; 32],
    }; 33];
    let mut i = 0usize;
    while i < 33 {
        let n = if i == 32 { 32 } else { 31 - i };
        let mut j = 0usize;
        while j < 32 {
            table[i].mask[j] = if n >= j { -1i8 } else { 0i8 };
            table[i].mix[j] = if n == j {
                b'='
            } else if n + 1 == j {
                42 + 64
            } else {
                42
            };
            j += 1;
        }
        i += 1;
    }
    table
};

/// 2 MiB AVX2 16-byte expansion table, initialized lazily on first use of the dense path
/// (`>= 2` escapes in a 32-byte half) so sparse-only callers never allocate it.
static AVX2_SHUF_EXPAND: LazyLock<Box<[Shuf32]>> = LazyLock::new(|| {
    let mut shuf_expand = vec![Shuf32([0; 32]); 65536].into_boxed_slice();
    for (i, entry) in shuf_expand.iter_mut().enumerate() {
        let mut k = i;
        let mut p = 0usize;
        for j in 0..16usize {
            if k & 1 != 0 {
                entry.0[j + p] = 0xff;
                p += 1;
            }
            entry.0[j + p] = j as u8;
            k >>= 1;
        }
        while p < 16 {
            entry.0[16 + p] = 0x40;
            p += 1;
        }
    }
    shuf_expand
});

/// Writes `EOL_LAST_CHAR[byte]` to `p` and returns the advanced pointer (by 3 or 4 bytes).
///
/// SAFETY: `p` is writable for at least 4 bytes.
#[inline]
unsafe fn write_eol_last_char(p: *mut u8, byte: u8) -> *mut u8 {
    let v = EOL_LAST_CHAR[usize::from(byte)];
    // SAFETY: caller guarantees 4 writable bytes at `p`.
    unsafe {
        p.cast::<u32>().write_unaligned(v);
        p.add(3 + ((v >> 27) as usize))
    }
}

/// Handles initial column state before entering an x86 SIMD encode loop.
///
/// SAFETY: `es.offset(*i)` has at least 4 readable bytes and `p` has at least 8 writable bytes.
#[inline]
unsafe fn handle_initial_col(
    line_size_i: isize,
    es: *const u8,
    i: &mut isize,
    p: &mut *mut u8,
    col: &mut isize,
    consume_midline_byte: bool,
) {
    // SAFETY: caller guarantees readable input and writable output.
    unsafe {
        if consume_midline_byte && *col < 0 && *col != -line_size_i + 1 {
            // AVX2's 1-escape fast path loads at `es + i - 1`, so consume one byte first to
            // keep that `-1` load inside `src`.
            let c = *es.offset(*i);
            *i += 1;
            let wire = c.wrapping_add(42);
            if matches!(wire, 0 | b'\n' | b'\r' | b'=') {
                (*p).cast::<[u8; 2]>().write([b'=', wire.wrapping_add(64)]);
                *p = (*p).add(2);
                *col += 2;
            } else {
                (*p).write(wire);
                *p = (*p).add(1);
                *col += 1;
            }
        }
        if *col >= 0 {
            let c = *es.offset(*i);
            *i += 1;
            if *col == 0 {
                *p = write_eol_last_char(*p, c);
                *col = -line_size_i + 1;
            } else {
                let esc = ESCAPED_LUT[usize::from(c)];
                if esc[0] != 0 {
                    (*p).cast::<[u8; 4]>().write([b'\r', b'\n', esc[0], esc[1]]);
                    *p = (*p).add(4);
                    *col = 2 - line_size_i + 1;
                } else {
                    (*p).cast::<[u8; 4]>()
                        .write([b'\r', b'\n', c.wrapping_add(42), 0]);
                    *p = (*p).add(3);
                    *col = 2 - line_size_i;
                }
            }
        }
        if *col == -line_size_i + 1 {
            let c = *es.offset(*i);
            *i += 1;
            let esc = ESCAPED_LUT[usize::from(c)];
            if esc[0] != 0 {
                (*p).cast::<[u8; 2]>().write(esc);
                *p = (*p).add(2);
                *col += 2;
            } else {
                (*p).write(c.wrapping_add(42));
                *p = (*p).add(1);
                *col += 1;
            }
        }
    }
}

/// Expands up to 8 bytes in the low half of `data` by inserting zero bytes before every lane
/// whose bit is set in `mask` (lowest 8 bits).
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sse2_expand_bytes(mut mask: u32, mut data: __m128i, tables: &SseTables) -> __m128i {
    while mask != 0 {
        let bit = 31 - mask.leading_zeros() as usize;
        // SAFETY: `bit < 32`, so `bit + 1 < 33` and `mask_a` is 16-byte aligned.
        let merge_mask =
            unsafe { _mm_load_si128(tables.expand_maskmix[bit + 1].mask_a.as_ptr().cast()) };
        mask ^= 1 << bit;
        data = _mm_or_si128(
            _mm_and_si128(merge_mask, data),
            _mm_slli_si128::<1>(_mm_andnot_si128(merge_mask, data)),
        );
    }
    data
}

/// Expands and stores one 16-byte SSE2 vector, returning `(shuf_len_p1, total_len)`.
///
/// SAFETY: `p` is writable for at least 32 bytes.
#[inline]
#[target_feature(enable = "sse2")]
unsafe fn sse2_expand_store_vector(
    data: __m128i,
    mask: u32,
    m1: usize,
    m2: usize,
    p: *mut u8,
    tables: &SseTables,
) -> (usize, usize) {
    // SAFETY: caller guarantees 32 writable bytes at `p` and `shuf_mix` is 16-byte aligned.
    unsafe {
        if mask != 0 {
            let mut data_a = sse2_expand_bytes(m1 as u32, data, tables);
            let mut data_b = sse2_expand_bytes(m2 as u32, _mm_srli_si128::<8>(data), tables);
            data_a = _mm_add_epi8(
                data_a,
                _mm_load_si128(tables.shuf_mix[m1].mix.as_ptr().cast()),
            );
            data_b = _mm_add_epi8(
                data_b,
                _mm_load_si128(tables.shuf_mix[m2].mix.as_ptr().cast()),
            );
            let len1 = usize::from(BITS_SET_PLUS8[m1]);
            let len2 = len1 + usize::from(BITS_SET_PLUS8[m2]);
            _mm_storeu_si128(p.cast(), data_a);
            _mm_storeu_si128(p.add(len1).cast(), data_b);
            (len1, len2)
        } else {
            _mm_storeu_si128(p.cast(), _mm_sub_epi8(data, _mm_set1_epi8(-42)));
            (8, 16)
        }
    }
}

/// Generates one 128-bit encoder kernel compiled directly under its exact target features:
/// `sse2` (no SSSE3 / POPCNT), `ssse3`, `ssse3,popcnt`, or `avx,ssse3,popcnt`.
macro_rules! define_ssse3_kernel {
    ($name:ident, $features:literal, $has_popcnt:expr) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(
            line_size: usize,
            col_offset: &mut usize,
            src: *const u8,
            len: usize,
            dst: *mut u8,
        ) -> (usize, usize) {
            const INPUT_OFFSET: usize = 64;
            const HAS_POPCNT: bool = $has_popcnt;
            if len <= INPUT_OFFSET || line_size < 16 {
                return (0, 0);
            }

            let tables = &*SSE_TABLES;
            let line_size_i = line_size.cast_signed();
            let line_size_offset = -line_size_i + 1;
            let mut col = (*col_offset).cast_signed() + line_size_offset;
            let mut p = dst;
            // SAFETY: `len > INPUT_OFFSET`.
            let es = unsafe { src.add(len - INPUT_OFFSET) };
            let mut i = -((len - INPUT_OFFSET).cast_signed());

            // SAFETY: `i < 0` guarantees >= 65 readable bytes and `p` is within capacity.
            unsafe { handle_initial_col(line_size_i, es, &mut i, &mut p, &mut col, false) };

            // SAFETY: `CMP_TBL` is 16-byte aligned.
            let cmp_tbl = unsafe { _mm_load_si128(CMP_TBL.0.as_ptr().cast()) };
            let v8 = _mm_set1_epi8(8);

            let mut at_line_start = false;
            while i < 0 {
                // SAFETY: `i < 0` guarantees >= 65 bytes readable at `es.offset(i)` and `p` stays
                // within the caller's worst-case buffer plus 64-byte overhang.
                unsafe {
                    let base = es.offset(i);
                    let mut data_a = _mm_loadu_si128(base.cast());
                    let mut data_b = _mm_loadu_si128(base.add(16).cast());
                    i += 32;

                    let cmp_a = if at_line_start {
                        at_line_start = false;
                        _mm_cmpeq_epi8(
                            _mm_shuffle_epi8(
                                cmp_tbl,
                                _mm_adds_epi8(_mm_abs_epi8(data_a), _mm_cvtsi32_si128(88)),
                            ),
                            data_a,
                        )
                    } else {
                        _mm_cmpeq_epi8(_mm_shuffle_epi8(cmp_tbl, _mm_abs_epi8(data_a)), data_a)
                    };
                    let mask_a = _mm_movemask_epi8(cmp_a).cast_unsigned();
                    let cmp_b =
                        _mm_cmpeq_epi8(_mm_shuffle_epi8(cmp_tbl, _mm_abs_epi8(data_b)), data_b);
                    let mask_b = _mm_movemask_epi8(cmp_b).cast_unsigned();
                    let mask = (mask_b << 16) | mask_a;

                    let (many_bits, mut output_bytes) = if HAS_POPCNT {
                        let bits = mask.count_ones() as usize;
                        (bits > 1, bits + 32)
                    } else {
                        (
                            (mask & mask.wrapping_sub(1)) != 0,
                            32 + usize::from(mask != 0),
                        )
                    };

                    if many_bits {
                        let m1 = (mask_a & 0xff) as usize;
                        let m2 = (mask_a >> 8) as usize;
                        let m3 = (mask_b & 0xff) as usize;
                        let m4 = (mask_b >> 8) as usize;

                        let shuf1_a = _mm_load_si128(tables.shuf_mix[m1].shuf.as_ptr().cast());
                        let shuf2_a = _mm_or_si128(
                            _mm_load_si128(tables.shuf_mix[m2].shuf.as_ptr().cast()),
                            v8,
                        );
                        let shuf1_b = _mm_load_si128(tables.shuf_mix[m3].shuf.as_ptr().cast());
                        let shuf2_b = _mm_or_si128(
                            _mm_load_si128(tables.shuf_mix[m4].shuf.as_ptr().cast()),
                            v8,
                        );

                        let data2_a = _mm_add_epi8(
                            _mm_shuffle_epi8(data_a, shuf2_a),
                            _mm_load_si128(tables.shuf_mix[m2].mix.as_ptr().cast()),
                        );
                        let data1_a = _mm_add_epi8(
                            _mm_shuffle_epi8(data_a, shuf1_a),
                            _mm_load_si128(tables.shuf_mix[m1].mix.as_ptr().cast()),
                        );
                        let data2_b = _mm_add_epi8(
                            _mm_shuffle_epi8(data_b, shuf2_b),
                            _mm_load_si128(tables.shuf_mix[m4].mix.as_ptr().cast()),
                        );
                        let data1_b = _mm_add_epi8(
                            _mm_shuffle_epi8(data_b, shuf1_b),
                            _mm_load_si128(tables.shuf_mix[m3].mix.as_ptr().cast()),
                        );

                        let (shuf1_len, shuf2_len, shuf3_len);
                        if HAS_POPCNT {
                            shuf2_len = mask_a.count_ones() as usize + 16;
                            shuf1_len = usize::from(BITS_SET_PLUS8[m1]);
                            shuf3_len = usize::from(BITS_SET_PLUS8[m3]) + shuf2_len;
                        } else {
                            shuf1_len = usize::from(BITS_SET_PLUS8[m1]);
                            shuf2_len = shuf1_len + usize::from(BITS_SET_PLUS8[m2]);
                            shuf3_len = shuf2_len + usize::from(BITS_SET_PLUS8[m3]);
                            output_bytes = shuf3_len + usize::from(BITS_SET_PLUS8[m4]);
                        }
                        _mm_storeu_si128(p.cast(), data1_a);
                        _mm_storeu_si128(p.add(shuf1_len).cast(), data2_a);
                        _mm_storeu_si128(p.add(shuf2_len).cast(), data1_b);
                        _mm_storeu_si128(p.add(shuf3_len).cast(), data2_b);
                        p = p.add(output_bytes);
                        col += output_bytes.cast_signed();

                        if col >= 0 {
                            let mut shift_amt = (output_bytes - shuf2_len).cast_signed() - col - 1;
                            let mut eq_mask: u32 = if shift_amt < 0 {
                                shift_amt += shuf2_len.cast_signed();
                                i -= 16;
                                i += (output_bytes - shuf2_len).cast_signed();
                                (_mm_movemask_epi8(shuf2_a).cast_unsigned() << shuf1_len)
                                    | _mm_movemask_epi8(shuf1_a).cast_unsigned()
                            } else {
                                (_mm_movemask_epi8(shuf2_b).cast_unsigned()
                                    << (shuf3_len - shuf2_len))
                                    | _mm_movemask_epi8(shuf1_b).cast_unsigned()
                            };

                            eq_mask >>= shift_amt;
                            col += isize::from(eq_mask & 1 != 0);
                            let bit_count = if HAS_POPCNT {
                                (eq_mask.count_ones() as usize).cast_signed()
                            } else {
                                let cnt = usize::from(BITS_SET_PLUS8[(eq_mask & 0xff) as usize])
                                    + usize::from(BITS_SET_PLUS8[((eq_mask >> 8) & 0xff) as usize])
                                    + usize::from(
                                        BITS_SET_PLUS8[((eq_mask >> 16) & 0xff) as usize],
                                    )
                                    + usize::from(
                                        BITS_SET_PLUS8[((eq_mask >> 24) & 0xff) as usize],
                                    )
                                    - 32;
                                cnt.cast_signed()
                            };
                            i += bit_count;
                            p = p.offset(-col);
                            i -= col;

                            p = write_eol_last_char(p, *es.offset(i));
                            i += 1;
                            col = line_size_offset;
                            at_line_start = true;
                        }
                    } else {
                        let idx = if mask == 0 {
                            0usize
                        } else {
                            (32 - mask.leading_zeros()) as usize
                        };
                        let entry = &tables.expand_shufmaskmix[idx];
                        let shuf_mask_a = _mm_load_si128(entry.mask_a.as_ptr().cast());
                        let merge_mask_b = _mm_load_si128(entry.mask_b.as_ptr().cast());
                        let data_b_shifted = _mm_alignr_epi8::<15>(data_b, data_a);
                        data_b = _mm_andnot_si128(cmp_b, data_b);
                        data_a = _mm_shuffle_epi8(data_a, shuf_mask_a);
                        data_b = _mm_or_si128(
                            _mm_and_si128(merge_mask_b, data_b),
                            _mm_andnot_si128(merge_mask_b, data_b_shifted),
                        );
                        data_a = _mm_add_epi8(data_a, _mm_load_si128(entry.mix_a.as_ptr().cast()));
                        data_b = _mm_add_epi8(data_b, _mm_load_si128(entry.mix_b.as_ptr().cast()));

                        let last_byte = (*es.offset(i - 1))
                            .wrapping_add(42)
                            .wrapping_add((64 & (mask >> 25)) as u8);
                        p.add(32).write(last_byte);
                        _mm_storeu_si128(p.cast(), data_a);
                        _mm_storeu_si128(p.add(16).cast(), data_b);
                        p = p.add(output_bytes);
                        col += output_bytes.cast_signed();

                        if col >= 0 {
                            let bit_pos = if idx == 0 {
                                33isize
                            } else {
                                (33 - idx).cast_signed()
                            };
                            if col == bit_pos {
                                p = p.sub(1);
                            } else {
                                i += isize::from(col > bit_pos);
                            }
                            p = p.offset(-col);
                            i -= col;
                            p = write_eol_last_char(p, *es.offset(i));
                            i += 1;
                            col = line_size_offset;
                            at_line_start = true;
                        }
                    }
                }
            }

            *col_offset = (col + line_size_i - 1).cast_unsigned();
            let remaining = (-(i - INPUT_OFFSET.cast_signed())).cast_unsigned();
            // SAFETY: `p` started at `dst` and advanced within the caller's writable buffer.
            let written = unsafe { p.offset_from_unsigned(dst) };
            (len - remaining, written)
        }
    };
}

define_ssse3_kernel!(encode_ssse3, "ssse3", false);
define_ssse3_kernel!(encode_ssse3_popcnt, "ssse3,popcnt", true);
define_ssse3_kernel!(encode_avx, "avx,ssse3,popcnt", true);

/// Baseline `x86_64` SSE2 encoder kernel (no SSSE3, no POPCNT).
#[target_feature(enable = "sse2")]
unsafe fn encode_sse2(
    line_size: usize,
    col_offset: &mut usize,
    src: *const u8,
    len: usize,
    dst: *mut u8,
) -> (usize, usize) {
    const INPUT_OFFSET: usize = 64;
    if len <= INPUT_OFFSET || line_size < 16 {
        return (0, 0);
    }

    let tables = &*SSE_TABLES;
    let line_size_i = line_size.cast_signed();
    let line_size_offset = -line_size_i + 1;
    let mut col = (*col_offset).cast_signed() + line_size_offset;
    let mut p = dst;
    // SAFETY: `len > INPUT_OFFSET`.
    let es = unsafe { src.add(len - INPUT_OFFSET) };
    let mut i = -((len - INPUT_OFFSET).cast_signed());

    // SAFETY: `i < 0` guarantees >= 65 readable bytes and `p` is within capacity.
    unsafe { handle_initial_col(line_size_i, es, &mut i, &mut p, &mut col, false) };

    let v_nul = _mm_set1_epi8(0u8.wrapping_sub(42).cast_signed());
    let v_lf = _mm_set1_epi8(b'\n'.wrapping_sub(42).cast_signed());
    let v_eq_sub42 = _mm_set1_epi8(b'='.wrapping_sub(42).cast_signed());
    let v_cr = _mm_set1_epi8(b'\r'.wrapping_sub(42).cast_signed());
    let v_neg42 = _mm_set1_epi8(-42);

    let mut at_line_start = false;
    while i < 0 {
        // SAFETY: `i < 0` guarantees >= 65 bytes readable at `es.offset(i)` and `p` stays
        // within the caller's worst-case buffer plus 64-byte overhang.
        unsafe {
            let base = es.offset(i);
            let mut data_a = _mm_loadu_si128(base.cast());
            let mut data_b = _mm_loadu_si128(base.add(16).cast());
            i += 32;

            let cmp_a = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(data_a, v_nul), _mm_cmpeq_epi8(data_a, v_lf)),
                _mm_or_si128(
                    _mm_cmpeq_epi8(data_a, v_eq_sub42),
                    _mm_cmpeq_epi8(data_a, v_cr),
                ),
            );
            let mut mask_a = _mm_movemask_epi8(cmp_a).cast_unsigned();
            if at_line_start {
                at_line_start = false;
                mask_a |= EOL_FIRST_MASK[usize::from(*base)];
            }
            let cmp_b = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(data_b, v_nul), _mm_cmpeq_epi8(data_b, v_lf)),
                _mm_or_si128(
                    _mm_cmpeq_epi8(data_b, v_eq_sub42),
                    _mm_cmpeq_epi8(data_b, v_cr),
                ),
            );
            let mask_b = _mm_movemask_epi8(cmp_b).cast_unsigned();
            let mask = (mask_b << 16) | mask_a;

            if (mask & mask.wrapping_sub(1)) != 0 {
                let m1 = (mask_a & 0xff) as usize;
                let m2 = (mask_a >> 8) as usize;
                let m3 = (mask_b & 0xff) as usize;
                let m4 = (mask_b >> 8) as usize;

                let (shuf1_len, shuf2_len) =
                    sse2_expand_store_vector(data_a, mask_a, m1, m2, p, tables);
                p = p.add(shuf2_len);
                let (l3, l4) = sse2_expand_store_vector(data_b, mask_b, m3, m4, p, tables);
                p = p.add(l4);
                let shuf3_len = shuf2_len + l3;
                let output_bytes = shuf2_len + l4;
                col += output_bytes.cast_signed();

                if col >= 0 {
                    let mut shift_amt = (output_bytes - shuf2_len).cast_signed() - col - 1;
                    let mut eq_mask: u32 = if shift_amt < 0 {
                        shift_amt += shuf2_len.cast_signed();
                        i -= 16;
                        (u32::from(tables.expand_mask[m2]) << shuf1_len)
                            | u32::from(tables.expand_mask[m1])
                    } else {
                        (u32::from(tables.expand_mask[m4]) << (shuf3_len - shuf2_len))
                            | u32::from(tables.expand_mask[m3])
                    };

                    eq_mask >>= shift_amt;
                    let cnt = usize::from(BITS_SET_PLUS8[(eq_mask & 0xff) as usize])
                        + usize::from(BITS_SET_PLUS8[((eq_mask >> 8) & 0xff) as usize])
                        + usize::from(BITS_SET_PLUS8[((eq_mask >> 16) & 0xff) as usize])
                        + usize::from(BITS_SET_PLUS8[((eq_mask >> 24) & 0xff) as usize])
                        - 32;
                    p = p.offset(-col);
                    if (eq_mask & 1) == 1 {
                        i += 1;
                    } else {
                        p = p.sub(1);
                    }
                    i -= cnt.cast_signed();

                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            } else if mask == 0 {
                _mm_storeu_si128(p.cast(), _mm_sub_epi8(data_a, v_neg42));
                _mm_storeu_si128(p.add(16).cast(), _mm_sub_epi8(data_b, v_neg42));
                p = p.add(32);
                col += 32;
                if col >= 0 {
                    p = p.offset(-col);
                    i -= col;
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            } else {
                let idx = (32 - mask.leading_zeros()) as usize;
                let entry = &tables.expand_maskmix[idx];
                let merge_mask_a = _mm_load_si128(entry.mask_a.as_ptr().cast());
                let merge_mask_b = _mm_load_si128(entry.mask_b.as_ptr().cast());
                let data_a_masked = _mm_andnot_si128(merge_mask_a, data_a);
                let data_b_masked = _mm_andnot_si128(merge_mask_b, data_b);
                let data_a_shifted = _mm_slli_si128::<1>(data_a_masked);
                let data_b_shifted = _mm_or_si128(
                    _mm_slli_si128::<1>(data_b_masked),
                    _mm_srli_si128::<15>(data_a_masked),
                );
                data_a = _mm_or_si128(_mm_and_si128(merge_mask_a, data_a), data_a_shifted);
                data_b = _mm_or_si128(_mm_and_si128(merge_mask_b, data_b), data_b_shifted);
                data_a = _mm_add_epi8(data_a, _mm_load_si128(entry.mix_a.as_ptr().cast()));
                data_b = _mm_add_epi8(data_b, _mm_load_si128(entry.mix_b.as_ptr().cast()));

                let last_byte = (*es.offset(i - 1))
                    .wrapping_add(42)
                    .wrapping_add((64 & (mask >> 25)) as u8);
                p.add(32).write(last_byte);
                _mm_storeu_si128(p.cast(), data_a);
                _mm_storeu_si128(p.add(16).cast(), data_b);
                p = p.add(33);
                col += 33;

                if col >= 0 {
                    let bit_pos = (33 - idx).cast_signed();
                    if col == bit_pos {
                        p = p.sub(1);
                    } else {
                        i += isize::from(col > bit_pos);
                    }
                    p = p.offset(-col);
                    i -= col;
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            }
        }
    }

    *col_offset = (col + line_size_i - 1).cast_unsigned();
    let remaining = (-(i - INPUT_OFFSET.cast_signed())).cast_unsigned();
    // SAFETY: `p` started at `dst` and advanced within the caller's writable buffer.
    let written = unsafe { p.offset_from_unsigned(dst) };
    (len - remaining, written)
}

/// 256-bit AVX2 encoder kernel (64 input bytes per iteration).
#[target_feature(enable = "avx2,popcnt,bmi1,lzcnt")]
unsafe fn encode_avx2(
    line_size: usize,
    col_offset: &mut usize,
    src: *const u8,
    len: usize,
    dst: *mut u8,
) -> (usize, usize) {
    const YMM_SIZE: usize = 32;
    const INPUT_OFFSET: usize = YMM_SIZE * 4;
    if len <= INPUT_OFFSET || line_size < 16 {
        return (0, 0);
    }

    let mut shuf_expand: Option<&[Shuf32]> = None;
    let line_size_i = line_size.cast_signed();
    let line_size_offset = -line_size_i + 1;
    let mut col = (*col_offset).cast_signed() + line_size_offset;
    let mut p = dst;
    // SAFETY: `len > INPUT_OFFSET`.
    let es = unsafe { src.add(len - INPUT_OFFSET) };
    let mut i = -((len - INPUT_OFFSET).cast_signed());

    // Consume at least 1 byte so the `-1` offset load in the fast path stays inside `src`.
    // SAFETY: `i < 0` guarantees >= 129 readable bytes and `p` is within capacity.
    unsafe { handle_initial_col(line_size_i, es, &mut i, &mut p, &mut col, true) };

    // SAFETY: `CMP_TBL` is 16-byte aligned.
    let cmp_tbl = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(CMP_TBL.0.as_ptr().cast())) };
    let v42 = _mm256_set1_epi8(42);
    let v106 = _mm256_set1_epi8(42 + 64);
    let v_eq = _mm256_set1_epi8(b'='.cast_signed());
    let sol_add = _mm256_set_epi64x(0, 0, 0, 88);

    let mut at_line_start = false;
    while i < 0 {
        // SAFETY: `i < 0` guarantees >= 129 bytes readable at `es.offset(i)` and `p` stays
        // within the caller's worst-case buffer plus 64-byte overhang.
        unsafe {
            let base = es.offset(i);
            let mut data_a = _mm256_loadu_si256(base.cast());
            let mut data_b = _mm256_loadu_si256(base.add(YMM_SIZE).cast());
            i += (YMM_SIZE * 2).cast_signed();

            let cmp_a = if at_line_start {
                at_line_start = false;
                _mm256_cmpeq_epi8(
                    _mm256_shuffle_epi8(
                        cmp_tbl,
                        _mm256_adds_epi8(_mm256_abs_epi8(data_a), sol_add),
                    ),
                    data_a,
                )
            } else {
                _mm256_cmpeq_epi8(
                    _mm256_shuffle_epi8(cmp_tbl, _mm256_abs_epi8(data_a)),
                    data_a,
                )
            };
            let cmp_b = _mm256_cmpeq_epi8(
                _mm256_shuffle_epi8(cmp_tbl, _mm256_abs_epi8(data_b)),
                data_b,
            );

            let mask_a = _mm256_movemask_epi8(cmp_a).cast_unsigned();
            let mask_b = _mm256_movemask_epi8(cmp_b).cast_unsigned();
            let mask_bits_a = mask_a.count_ones() as usize;
            let mask_bits_b = mask_b.count_ones() as usize;
            let output_bytes_a = mask_bits_a + YMM_SIZE;

            if (mask_bits_a | mask_bits_b) > 1 {
                data_a = _mm256_add_epi8(data_a, _mm256_blendv_epi8(v42, v106, cmp_a));
                data_b = _mm256_add_epi8(data_b, _mm256_blendv_epi8(v42, v106, cmp_b));

                let m1 = (mask_a & 0xffff) as usize;
                let m2 = (mask_a >> 16) as usize;
                let m3 = (mask_b & 0xffff) as usize;
                let m4 = (mask_b >> 16) as usize;

                let dup1_a = _mm256_inserti128_si256::<1>(data_a, _mm256_castsi256_si128(data_a));
                let dup1_b = _mm256_inserti128_si256::<1>(data_b, _mm256_castsi256_si128(data_b));
                let dup2_a = _mm256_permute2x128_si256::<0x11>(data_a, data_a);
                let dup2_b = _mm256_permute2x128_si256::<0x11>(data_b, data_b);

                let shuf_tbl = *shuf_expand.get_or_insert_with(|| &AVX2_SHUF_EXPAND);
                let shuf1_a = _mm256_load_si256(shuf_tbl[m1].0.as_ptr().cast());
                let shuf2_a = _mm256_load_si256(shuf_tbl[m2].0.as_ptr().cast());
                let shuf1_b = _mm256_load_si256(shuf_tbl[m3].0.as_ptr().cast());
                let shuf2_b = _mm256_load_si256(shuf_tbl[m4].0.as_ptr().cast());

                let data1_a =
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(dup1_a, shuf1_a), v_eq, shuf1_a);
                let data2_a =
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(dup2_a, shuf2_a), v_eq, shuf2_a);
                let data1_b =
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(dup1_b, shuf1_b), v_eq, shuf1_b);
                let data2_b =
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(dup2_b, shuf2_b), v_eq, shuf2_b);

                let shuf1_len = (m1 as u32).count_ones() as usize + 16;
                let shuf3_len = (m3 as u32).count_ones() as usize + 16;
                _mm256_storeu_si256(p.cast(), data1_a);
                _mm256_storeu_si256(p.add(shuf1_len).cast(), data2_a);
                _mm256_storeu_si256(p.add(output_bytes_a).cast(), data1_b);
                _mm256_storeu_si256(p.add(output_bytes_a + shuf3_len).cast(), data2_b);
                let output_bytes = YMM_SIZE + output_bytes_a + mask_bits_b;
                p = p.add(output_bytes);
                col += output_bytes.cast_signed();

                if col >= 0 {
                    let mut shift_amt = (mask_bits_b + YMM_SIZE).cast_signed() - 1 - col;
                    let mut eq_mask: u64 = if shift_amt < 0 {
                        shift_amt += output_bytes_a.cast_signed();
                        i += mask_bits_b.cast_signed();
                        let lo = u64::from(_mm256_movemask_epi8(shuf1_a).cast_unsigned());
                        let hi = u64::from(_mm256_movemask_epi8(shuf2_a).cast_unsigned());
                        lo | (hi << shuf1_len)
                    } else {
                        let lo = u64::from(_mm256_movemask_epi8(shuf1_b).cast_unsigned());
                        let hi = u64::from(_mm256_movemask_epi8(shuf2_b).cast_unsigned());
                        lo | (hi << shuf3_len)
                    };

                    eq_mask >>= shift_amt;
                    let bit_count = (eq_mask.count_ones() as usize).cast_signed();
                    i += bit_count;
                    let revert = col + isize::from(eq_mask & 1 != 0);
                    p = p.offset(-revert);
                    i -= revert;
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            } else {
                let output_bytes_b = mask_bits_b + YMM_SIZE;
                let mut bit_index_a = mask_a.leading_zeros() as usize;
                let mut bit_index_b = mask_b.leading_zeros() as usize;

                let entry_a = &AVX2_MERGEMIX[bit_index_a];
                let entry_b = &AVX2_MERGEMIX[bit_index_b];
                let merge_a = _mm256_load_si256(entry_a.mask.as_ptr().cast());
                let merge_b = _mm256_load_si256(entry_b.mask.as_ptr().cast());

                // SAFETY: `handle_initial_col` consumed >= 1 byte before the loop, so
                // `es.offset(i - 65)` is >= `src`.
                let shifted_a = _mm256_loadu_si256(es.offset(i - 65).cast());
                let shifted_b = _mm256_loadu_si256(es.offset(i - 33).cast());

                data_a = _mm256_andnot_si256(cmp_a, data_a);
                data_a = _mm256_blendv_epi8(shifted_a, data_a, merge_a);
                data_a = _mm256_add_epi8(data_a, _mm256_load_si256(entry_a.mix.as_ptr().cast()));
                _mm256_storeu_si256(p.cast(), data_a);
                p.add(YMM_SIZE).write(
                    (*es.offset(i - 1 - YMM_SIZE.cast_signed()))
                        .wrapping_add(42)
                        .wrapping_add((64 & (mask_a >> 25)) as u8),
                );
                p = p.add(output_bytes_a);

                data_b = _mm256_andnot_si256(cmp_b, data_b);
                data_b = _mm256_blendv_epi8(shifted_b, data_b, merge_b);
                data_b = _mm256_add_epi8(data_b, _mm256_load_si256(entry_b.mix.as_ptr().cast()));
                _mm256_storeu_si256(p.cast(), data_b);
                p.add(YMM_SIZE).write(
                    (*es.offset(i - 1))
                        .wrapping_add(42)
                        .wrapping_add((64 & (mask_b >> 25)) as u8),
                );
                p = p.add(output_bytes_b);
                col += (output_bytes_a + output_bytes_b).cast_signed();

                if col >= 0 {
                    if col > output_bytes_b.cast_signed() {
                        bit_index_a += 1 + output_bytes_b;
                        i += (output_bytes_b - YMM_SIZE).cast_signed();
                        if col == bit_index_a.cast_signed() {
                            p = p.sub(1);
                        } else {
                            i += isize::from(col > bit_index_a.cast_signed());
                        }
                    } else {
                        bit_index_b += 1;
                        if col == bit_index_b.cast_signed() {
                            p = p.sub(1);
                        } else {
                            i += isize::from(col > bit_index_b.cast_signed());
                        }
                    }
                    i -= col;
                    p = p.offset(-col);
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            }
        }
    }

    *col_offset = (col + line_size_i - 1).cast_unsigned();
    let remaining = (-(i - INPUT_OFFSET.cast_signed())).cast_unsigned();
    // SAFETY: `p` started at `dst` and advanced within the caller's writable buffer.
    let written = unsafe { p.offset_from_unsigned(dst) };
    (len - remaining, written)
}

/// 256-bit AVX-512 VBMI2 encoder kernel (64 input bytes per iteration, no large LUT).
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2,lzcnt,avx512f,avx512bw,avx512vl,avx512vbmi2")]
unsafe fn encode_vbmi2(
    line_size: usize,
    col_offset: &mut usize,
    src: *const u8,
    len: usize,
    dst: *mut u8,
) -> (usize, usize) {
    const YMM_SIZE: usize = 32;
    const INPUT_OFFSET: usize = YMM_SIZE * 4;
    const ALT_BITS: u64 = 0xaaaa_aaaa_aaaa_aaaa;
    if len <= INPUT_OFFSET || line_size < 16 {
        return (0, 0);
    }

    let line_size_i = line_size.cast_signed();
    let line_size_offset = -line_size_i + 1;
    let mut col = (*col_offset).cast_signed() + line_size_offset;
    let mut p = dst;
    // SAFETY: `len > INPUT_OFFSET`.
    let es = unsafe { src.add(len - INPUT_OFFSET) };
    let mut i = -((len - INPUT_OFFSET).cast_signed());

    // SAFETY: `i < 0` guarantees >= 129 readable bytes and `p` is within capacity.
    unsafe { handle_initial_col(line_size_i, es, &mut i, &mut p, &mut col, false) };

    // SAFETY: `CMP_TBL` is 16-byte aligned.
    let cmp_tbl = unsafe { _mm256_broadcastsi128_si256(_mm_load_si128(CMP_TBL.0.as_ptr().cast())) };
    let v42 = _mm256_set1_epi8(42);
    let v64 = _mm256_set1_epi8(64);
    let v_eq = _mm256_set1_epi8(b'='.cast_signed());
    let sol_add = _mm256_set_epi64x(0, 0, 0, 88);

    let mut at_line_start = false;
    while i < 0 {
        // SAFETY: `i < 0` guarantees >= 129 bytes readable at `es.offset(i)` and `p` stays
        // within the caller's worst-case buffer plus 64-byte overhang.
        unsafe {
            let base = es.offset(i);
            let mut data_a = _mm256_loadu_si256(base.cast());
            let mut data_b = _mm256_loadu_si256(base.add(YMM_SIZE).cast());
            i += (YMM_SIZE * 2).cast_signed();

            let cmp_a = if at_line_start {
                at_line_start = false;
                _mm256_cmpeq_epi8(
                    _mm256_shuffle_epi8(
                        cmp_tbl,
                        _mm256_adds_epi8(_mm256_abs_epi8(data_a), sol_add),
                    ),
                    data_a,
                )
            } else {
                _mm256_cmpeq_epi8(
                    _mm256_shuffle_epi8(cmp_tbl, _mm256_abs_epi8(data_a)),
                    data_a,
                )
            };
            let cmp_b = _mm256_cmpeq_epi8(
                _mm256_shuffle_epi8(cmp_tbl, _mm256_abs_epi8(data_b)),
                data_b,
            );

            data_a = _mm256_add_epi8(data_a, v42);
            data_a = _mm256_ternarylogic_epi32::<0xf8>(data_a, cmp_a, v64);
            data_b = _mm256_add_epi8(data_b, v42);
            data_b = _mm256_ternarylogic_epi32::<0xf8>(data_b, cmp_b, v64);

            let mask_a = _mm256_movemask_epi8(cmp_a).cast_unsigned();
            let mask_b = _mm256_movemask_epi8(cmp_b).cast_unsigned();
            let mask_bits_a = mask_a.count_ones() as usize;
            let mask_bits_b = mask_b.count_ones() as usize;
            let output_bytes_a = mask_bits_a + YMM_SIZE;

            if (mask_bits_a | mask_bits_b) > 1 {
                let expand_a = _pdep_u64(u64::from(mask_a), !ALT_BITS) | ALT_BITS;
                let expand_b = _pdep_u64(u64::from(mask_b), !ALT_BITS) | ALT_BITS;
                let eq_mask_a = _pext_u64(ALT_BITS, expand_a);
                let eq_mask_b = _pext_u64(ALT_BITS, expand_b);
                let xm1 = eq_mask_a as u32;
                let xm2 = _pext_u64(ALT_BITS, expand_a >> 32) as u32;
                let xm3 = eq_mask_b as u32;
                let xm4 = _pext_u64(ALT_BITS, expand_b >> 32) as u32;

                let data1_a = _mm256_mask_expand_epi8(v_eq, xm1, data_a);
                let data2_a = _mm256_mask_expand_epi8(
                    v_eq,
                    xm2,
                    _mm256_castsi128_si256(_mm256_extracti128_si256::<1>(data_a)),
                );
                let data1_b = _mm256_mask_expand_epi8(v_eq, xm3, data_b);
                let data2_b = _mm256_mask_expand_epi8(
                    v_eq,
                    xm4,
                    _mm256_castsi128_si256(_mm256_extracti128_si256::<1>(data_b)),
                );

                let shuf1_len = (mask_a & 0xffff).count_ones() as usize + 16;
                let shuf3_len = (mask_b & 0xffff).count_ones() as usize + 16;
                _mm256_storeu_si256(p.cast(), data1_a);
                _mm256_storeu_si256(p.add(shuf1_len).cast(), data2_a);
                _mm256_storeu_si256(p.add(output_bytes_a).cast(), data1_b);
                _mm256_storeu_si256(p.add(output_bytes_a + shuf3_len).cast(), data2_b);
                let output_bytes = YMM_SIZE + output_bytes_a + mask_bits_b;
                p = p.add(output_bytes);
                col += output_bytes.cast_signed();

                if col >= 0 {
                    let mut shift_amt = (mask_bits_b + YMM_SIZE).cast_signed() - 1 - col;
                    let mut eq_mask: u64 = if shift_amt < 0 {
                        shift_amt += output_bytes_a.cast_signed();
                        i -= YMM_SIZE.cast_signed();
                        eq_mask_a
                    } else {
                        eq_mask_b
                    };

                    eq_mask >>= shift_amt;
                    let bit_count = (eq_mask.count_ones() as usize).cast_signed();
                    i -= bit_count;
                    p = p.offset(-col);
                    if (eq_mask & 1) == 1 {
                        i += 1;
                    } else {
                        p = p.sub(1);
                    }
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            } else {
                let output_bytes_b = mask_bits_b + YMM_SIZE;
                let top_a = _mm256_extracti128_si256::<1>(data_a);
                let exp_a = _mm256_mask_expand_epi8(v_eq, !mask_a, data_a);
                _mm256_storeu_si256(p.cast(), exp_a);
                p.add(32)
                    .write(_mm_extract_epi8::<15>(top_a).cast_unsigned() as u8);
                p = p.add(output_bytes_a);

                let top_b = _mm256_extracti128_si256::<1>(data_b);
                let exp_b = _mm256_mask_expand_epi8(v_eq, !mask_b, data_b);
                _mm256_storeu_si256(p.cast(), exp_b);
                p.add(32)
                    .write(_mm_extract_epi8::<15>(top_b).cast_unsigned() as u8);
                p = p.add(output_bytes_b);
                col += (output_bytes_a + output_bytes_b).cast_signed();

                if col >= 0 {
                    if col > output_bytes_b.cast_signed() {
                        let bit_index_a = mask_a.leading_zeros() as usize + 1 + output_bytes_b;
                        i += (output_bytes_b - YMM_SIZE).cast_signed();
                        if col == bit_index_a.cast_signed() {
                            p = p.sub(1);
                        } else {
                            i += isize::from(col > bit_index_a.cast_signed());
                        }
                    } else {
                        let bit_index_b = mask_b.leading_zeros() as usize + 1;
                        if col == bit_index_b.cast_signed() {
                            p = p.sub(1);
                        } else {
                            i += isize::from(col > bit_index_b.cast_signed());
                        }
                    }
                    i -= col;
                    p = p.offset(-col);
                    p = write_eol_last_char(p, *es.offset(i));
                    i += 1;
                    col = line_size_offset;
                    at_line_start = true;
                }
            }
        }
    }

    *col_offset = (col + line_size_i - 1).cast_unsigned();
    let remaining = (-(i - INPUT_OFFSET.cast_signed())).cast_unsigned();
    // SAFETY: `p` started at `dst` and advanced within the caller's writable buffer.
    let written = unsafe { p.offset_from_unsigned(dst) };
    (len - remaining, written)
}
