//! The NEON yEnc encoder kernel (aarch64). `encode.rs` holds the driver and scalar tail.
#![allow(clippy::cast_possible_truncation)] // 64-bit only: values are bounded by vector/line lengths.

use std::sync::LazyLock;

use core::arch::aarch64::{
    int8x16_t, int8x16x2_t, uint8x16_t, vaddq_u8, vandq_u8, vbicq_u8, vbslq_u8, vceqq_u8, vcgeq_u8,
    vcgtq_u8, vcnt_u8, vdupq_n_s8, vdupq_n_u8, vextq_u8, vget_lane_u32, vget_low_u8, vgetq_lane_u8,
    vgetq_lane_u64, vhaddq_s8, vld1q_s8, vld1q_u8, vmov_n_u32, vorrq_u8, vpadd_u8, vpaddq_u8,
    vqtbx1q_u8, vqtbx2q_s8, vreinterpret_u8_u32, vreinterpret_u32_u8, vreinterpretq_s8_u8,
    vreinterpretq_u8_s8, vreinterpretq_u64_u8, vst1q_lane_u8, vst1q_u8,
};

use crate::encode::{ESCAPED_LUT, Kernel};

pub(crate) static NEON: Kernel = Kernel { encode };

/// 16-byte aligned shuffle entry for expanding 8 input bytes into up to 16 output bytes,
/// inserting `'='` before every byte whose bit is set in the 8-bit mask.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ShufEntry([u8; 16]);

struct Tables {
    shuf_lo: [ShufEntry; 256],
    shuf_hi: [ShufEntry; 256],
    expand: [u16; 256],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut shuf_lo = [ShufEntry([0; 16]); 256];
    let mut shuf_hi = [ShufEntry([0; 16]); 256];
    let mut expand = [0u16; 256];
    for i in 0..256usize {
        let mut k = i;
        let mut exp = 0u16;
        let mut p = 0usize;
        for j in 0..8usize {
            if k & 1 != 0 {
                shuf_lo[i].0[j + p] = b'=';
                shuf_hi[i].0[j + p] = b'=';
                exp |= 1u16 << (j + p);
                p += 1;
            }
            shuf_lo[i].0[j + p] = j as u8;
            shuf_hi[i].0[j + p] = (j + 8) as u8;
            k >>= 1;
        }
        while p < 8 {
            // Indices >= 16 fall through in `vqtbx1q_u8`; `shuf` itself holds the fallback byte.
            let pad = (8 + p + 0x80) as u8;
            shuf_lo[i].0[8 + p] = pad;
            shuf_hi[i].0[8 + p] = pad;
            p += 1;
        }
        expand[i] = exp;
    }
    Tables {
        shuf_lo,
        shuf_hi,
        expand,
    }
});

/// Bit weights for turning compare masks into 8-bit lane masks via `vpaddq_u8`.
const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Lookup table on wire bytes (`+42`): `0xff` at `\0`, `\n` and `\r`.
const SPECIAL_TBL: [u8; 16] = [255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0];

/// `vhaddq_s8` + `vqtbx2q_s8` lookup tables for checking lane 0 (EOL), lane 1 (SOL) and
/// lanes 2..15 (mid-line) in one shot, matching rapidyenc's `encode_eol_handle_pre`.
const EOL_TBL_LO: [i8; 16] = [
    0u8.wrapping_sub(42).cast_signed(),
    -128,
    -128,
    0u8.wrapping_sub(42).cast_signed(),
    b'\t'.wrapping_sub(42).cast_signed(),
    b'\n'.wrapping_sub(42).cast_signed(),
    b'\r'.wrapping_sub(42).cast_signed(),
    b'\t'.wrapping_sub(42).cast_signed(),
    b'\n'.wrapping_sub(42).cast_signed(),
    b'\r'.wrapping_sub(42).cast_signed(),
    -128,
    -128,
    0u8.wrapping_sub(42).cast_signed(),
    -128,
    -128,
    -128,
];
const EOL_TBL_HI: [i8; 16] = [
    b' '.wrapping_sub(42).cast_signed(),
    b'\n'.wrapping_sub(42).cast_signed(),
    b'\r'.wrapping_sub(42).cast_signed(),
    b' '.wrapping_sub(42).cast_signed(),
    -128,
    -128,
    -128,
    -128,
    -128,
    -128,
    b'.'.wrapping_sub(42).cast_signed(),
    -128,
    -128,
    -128,
    b'='.wrapping_sub(42).cast_signed(),
    -128,
];
const EOL_HADD_OFF: [i8; 16] = [
    42, 48, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66,
];

const BIT0_MASK: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

const CLZ_A: [u8; 16] = [
    63, 62, 61, 60, 51, 50, 49, 48, 47, 46, 45, 44, 35, 34, 33, 32,
];
const CLZ_B: [u8; 16] = [31, 30, 29, 28, 19, 18, 17, 16, 15, 14, 13, 12, 3, 2, 1, 0];

/// Handles an end-of-line boundary: writes the last char of the current line (at `src[pos]`),
/// emits `\r\n`, and encodes the first 31 chars of the next line (`src[pos + 1..pos + 32]`).
///
/// SAFETY: `src.offset(*pos)` is readable for at least 32 bytes, `*p` is writable for at least
/// 68 bytes, and `tables` is initialized.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn encode_eol_handle_pre(
    src: *const u8,
    pos: &mut isize,
    p: &mut *mut u8,
    col: &mut isize,
    line_size_offset: isize,
    tables: &Tables,
) {
    // SAFETY: caller guarantees 32 readable bytes at `src.offset(*pos)` and writable `p`.
    unsafe {
        let base = src.offset(*pos);
        let o_data_a = vld1q_u8(base);
        let o_data_b = vld1q_u8(base.add(16));

        let eol_tbl = int8x16x2_t(vld1q_s8(EOL_TBL_LO.as_ptr()), vld1q_s8(EOL_TBL_HI.as_ptr()));
        let hadd = vhaddq_s8(
            vreinterpretq_s8_u8(o_data_a),
            vld1q_s8(EOL_HADD_OFF.as_ptr()),
        );
        let cmp_a_s8: int8x16_t = vqtbx2q_s8(
            vdupq_n_s8(b'='.wrapping_sub(42).cast_signed()),
            eol_tbl,
            vreinterpretq_u8_s8(hadd),
        );
        let cmp_a = vceqq_u8(vreinterpretq_u8_s8(cmp_a_s8), o_data_a);

        let mut data_b = vaddq_u8(o_data_b, vdupq_n_u8(42));
        let cmp_b = vqtbx1q_u8(
            vceqq_u8(o_data_b, vdupq_n_u8(b'='.wrapping_sub(42))),
            vld1q_u8(SPECIAL_TBL.as_ptr()),
            data_b,
        );
        let mut data_a = vaddq_u8(
            o_data_a,
            vbslq_u8(cmp_a, vdupq_n_u8(64 + 42), vdupq_n_u8(42)),
        );
        data_b = vorrq_u8(data_b, vandq_u8(cmp_b, vdupq_n_u8(64)));

        let bits = vld1q_u8(BITS.as_ptr());
        let cmp_a_masked = vandq_u8(cmp_a, bits);
        let cmp_b_masked = vandq_u8(cmp_b, bits);
        let mut cmp_merge = vpaddq_u8(cmp_a_masked, cmp_b_masked);
        cmp_merge = vpaddq_u8(cmp_merge, cmp_merge);
        let mut mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(cmp_merge));

        // Write last character of the ending line + CRLF.
        let first_char = vgetq_lane_u8::<0>(data_a);
        if mask & 1 != 0 {
            (*p).cast::<[u8; 4]>()
                .write([b'=', first_char, b'\r', b'\n']);
            *p = (*p).add(4);
            mask ^= 1;
            cmp_merge = vbicq_u8(cmp_merge, vld1q_u8(BIT0_MASK.as_ptr()));
        } else {
            (*p).cast::<[u8; 4]>().write([first_char, b'\r', b'\n', 0]);
            *p = (*p).add(3);
        }

        if (mask & mask.wrapping_sub(1)) != 0 {
            let m = mask | (mask >> 8);
            let cmp_packed = vpadd_u8(vget_low_u8(cmp_merge), vget_low_u8(cmp_merge));
            let m1 = (m & 0xff) as usize;
            let m2 = ((m >> 16) & 0xff) as usize;
            let m3 = ((m >> 32) & 0xff) as usize;
            let m4 = ((m >> 48) & 0xff) as usize;

            let shuf1 = vld1q_u8(tables.shuf_lo[m1].0.as_ptr());
            let shuf2 = vld1q_u8(tables.shuf_hi[m2].0.as_ptr());
            let shuf3 = vld1q_u8(tables.shuf_lo[m3].0.as_ptr());
            let shuf4 = vld1q_u8(tables.shuf_hi[m4].0.as_ptr());

            let mut data1_a = vqtbx1q_u8(shuf1, data_a, shuf1);
            let data2_a = vqtbx1q_u8(shuf2, data_a, shuf2);
            let data1_b = vqtbx1q_u8(shuf3, data_b, shuf3);
            let data2_b = vqtbx1q_u8(shuf4, data_b, shuf4);
            // Shift out lane 0, which was already emitted before CRLF.
            data1_a = vextq_u8::<1>(data1_a, data1_a);

            let counts = vget_lane_u32::<0>(vreinterpret_u32_u8(vcnt_u8(cmp_packed)))
                .wrapping_add(0x0808_0807);
            let shuf1_len = (counts & 0xff) as usize;
            let shuf2_len = ((counts >> 8) & 0xff) as usize;
            let shuf3_len = ((counts >> 16) & 0xff) as usize;
            let shuf4_len = (counts >> 24) as usize;
            let shuf_total_len = counts.wrapping_mul(0x0101_0101) >> 24;

            let p0 = *p;
            let p1 = p0.add(shuf1_len);
            let p2 = p1.add(shuf2_len);
            let p3 = p2.add(shuf3_len);
            vst1q_u8(p0, data1_a);
            vst1q_u8(p1, data2_a);
            vst1q_u8(p2, data1_b);
            vst1q_u8(p3, data2_b);
            *p = p3.add(shuf4_len);
            *col = (shuf_total_len as usize).cast_signed() + 1 + line_size_offset - 32;
        } else {
            let bit_index = mask.leading_zeros();
            let v_clz = vdupq_n_u8((bit_index & !64) as u8);
            let blend_a = vcgtq_u8(vld1q_u8(CLZ_A.as_ptr()), v_clz);
            let blend_b = vcgtq_u8(vld1q_u8(CLZ_B.as_ptr()), v_clz);

            let mut data_a_shifted = vbslq_u8(cmp_a, vdupq_n_u8(b'='), data_a);
            let mut data_b_shifted = vbslq_u8(cmp_b, vdupq_n_u8(b'='), data_b);
            data_a_shifted = vextq_u8::<1>(data_a_shifted, data_b_shifted);
            data_b_shifted = vextq_u8::<1>(data_b_shifted, data_b_shifted);
            data_a = vbslq_u8(blend_a, data_a_shifted, data_a);
            data_b = vbslq_u8(blend_b, data_b_shifted, data_b);

            vst1q_u8(*p, data_a);
            vst1q_u8((*p).add(16), data_b);
            let has_esc = usize::from(mask != 0);
            *p = (*p).add(31 + has_esc);
            *col = line_size_offset + has_esc.cast_signed();
        }
        *pos += 32;
    }
}

/// Encodes `len` bytes from `src` into `dst` using aarch64 NEON, advancing `*col_offset`.
/// Returns `(consumed, written)`.
///
/// SAFETY: `src` is readable for `len` bytes, `dst` is writable for `max_encoded_len(len, line_size)`
/// bytes, and `line_size >= 12`.
#[target_feature(enable = "neon")]
unsafe fn encode(
    line_size: usize,
    col_offset: &mut usize,
    src: *const u8,
    len: usize,
    dst: *mut u8,
) -> (usize, usize) {
    // 64 bytes look-ahead: 32 for the main iteration plus 32 for `encode_eol_handle_pre`.
    // `encode_eol_handle_pre` encodes 31 bytes onto the new line (up to 62 output bytes if
    // every byte is escaped) without re-checking `col >= 0`, so NEON requires `line_size >= 64`
    // (shorter lines return `(0, 0)` and fall back to the scalar tail, matching rapidyenc).
    const INPUT_OFFSET: usize = 63;
    if len <= INPUT_OFFSET || line_size < 64 {
        return (0, 0);
    }

    let tables = &*TABLES;
    let line_size_i = line_size.cast_signed();
    let line_size_offset = -line_size_i + 32;
    let mut col = (*col_offset).cast_signed() - line_size_i + 1;
    let mut p = dst;

    // `es` sits `INPUT_OFFSET` bytes before `src + len`, and `i` runs from `-(len - INPUT_OFFSET)`
    // up toward `0`, so while `i < 0` at least 64 bytes remain readable at `es.offset(i)`.
    // SAFETY: `len > INPUT_OFFSET`, so `src + len - INPUT_OFFSET` is inside `src[..len]`.
    let es = unsafe { src.add(len - INPUT_OFFSET) };
    let mut i = -((len - INPUT_OFFSET).cast_signed());

    // SAFETY: static 16-byte arrays are valid for 16-byte NEON loads.
    let (bits, special_tbl, clz_a, clz_b) = unsafe {
        (
            vld1q_u8(BITS.as_ptr()),
            vld1q_u8(SPECIAL_TBL.as_ptr()),
            vld1q_u8(CLZ_A.as_ptr()),
            vld1q_u8(CLZ_B.as_ptr()),
        )
    };
    let v_eq_sub42 = vdupq_n_u8(b'='.wrapping_sub(42));
    let v42 = vdupq_n_u8(42);
    let v64 = vdupq_n_u8(64);
    let v_eq = vdupq_n_u8(b'=');

    // Handle initial line-start or line-end state before entering the mid-line loop.
    if col == -line_size_i + 1 {
        // SAFETY: `i < 0` guarantees readable input and writable `p`.
        unsafe {
            let c = *es.offset(i);
            i += 1;
            let esc = ESCAPED_LUT[usize::from(c)];
            if esc[0] != 0 {
                p.cast::<[u8; 2]>().write(esc);
                p = p.add(2);
                col += 2;
            } else {
                p.write(c.wrapping_add(42));
                p = p.add(1);
                col += 1;
            }
        }
    }
    if col >= 0 {
        if col == 0 {
            // SAFETY: at least 63 bytes remain at `es.offset(i)` and `p` is within capacity.
            unsafe {
                encode_eol_handle_pre(es, &mut i, &mut p, &mut col, line_size_offset, tables);
            }
        } else {
            // SAFETY: at least 63 bytes remain at `es.offset(i)` and `p` is within capacity.
            unsafe {
                let c = *es.offset(i);
                i += 1;
                let esc = ESCAPED_LUT[usize::from(c)];
                if esc[0] != 0 {
                    p.cast::<[u8; 4]>().write([b'\r', b'\n', esc[0], esc[1]]);
                    p = p.add(4);
                    col = 2 - line_size_i + 1;
                } else {
                    p.cast::<[u8; 4]>()
                        .write([b'\r', b'\n', c.wrapping_add(42), 0]);
                    p = p.add(3);
                    col = 2 - line_size_i;
                }
            }
        }
    }

    while i < 0 {
        // SAFETY: `i < 0` guarantees >= 64 bytes readable at `es.offset(i)` and `p` is inside
        // the caller's worst-case capacity plus 64-byte overhang.
        unsafe {
            let base = es.offset(i);
            let mut data_a: uint8x16_t = vld1q_u8(base);
            let mut data_b: uint8x16_t = vld1q_u8(base.add(16));
            i += 32;

            let cmp_eq_a = vceqq_u8(data_a, v_eq_sub42);
            let cmp_eq_b = vceqq_u8(data_b, v_eq_sub42);
            data_a = vaddq_u8(data_a, v42);
            data_b = vaddq_u8(data_b, v42);
            let cmp_a = vqtbx1q_u8(cmp_eq_a, special_tbl, data_a);
            let cmp_b = vqtbx1q_u8(cmp_eq_b, special_tbl, data_b);

            data_a = vorrq_u8(data_a, vandq_u8(cmp_a, v64));
            data_b = vorrq_u8(data_b, vandq_u8(cmp_b, v64));

            let cmp_a_masked = vandq_u8(cmp_a, bits);
            let cmp_b_masked = vandq_u8(cmp_b, bits);
            let mut cmp_merge = vpaddq_u8(cmp_a_masked, cmp_b_masked);
            cmp_merge = vpaddq_u8(cmp_merge, cmp_merge);
            let mask = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(cmp_merge));

            if (mask & mask.wrapping_sub(1)) != 0 {
                // Slow path: 2 or more escapes in this 32-byte block.
                let m = mask | (mask >> 8);
                let cmp_packed = vpadd_u8(vget_low_u8(cmp_merge), vget_low_u8(cmp_merge));
                let m1 = (m & 0xff) as usize;
                let m2 = ((m >> 16) & 0xff) as usize;
                let m3 = ((m >> 32) & 0xff) as usize;
                let m4 = ((m >> 48) & 0xff) as usize;

                let shuf1 = vld1q_u8(tables.shuf_lo[m1].0.as_ptr());
                let shuf2 = vld1q_u8(tables.shuf_hi[m2].0.as_ptr());
                let shuf3 = vld1q_u8(tables.shuf_lo[m3].0.as_ptr());
                let shuf4 = vld1q_u8(tables.shuf_hi[m4].0.as_ptr());

                let data1_a = vqtbx1q_u8(shuf1, data_a, shuf1);
                let data2_a = vqtbx1q_u8(shuf2, data_a, shuf2);
                let data1_b = vqtbx1q_u8(shuf3, data_b, shuf3);
                let data2_b = vqtbx1q_u8(shuf4, data_b, shuf4);

                let counts = vget_lane_u32::<0>(vreinterpret_u32_u8(vcnt_u8(cmp_packed)))
                    .wrapping_add(0x0808_0808);
                let shuf1_len = (counts & 0xff) as usize;
                let shuf2_len = ((counts >> 8) & 0xff) as usize;
                let shuf3_len = ((counts >> 16) & 0xff) as usize;
                let shuf4_len = (counts >> 24) as usize;
                let shuf_total_len = (counts.wrapping_mul(0x0101_0101) >> 24) as usize;

                let p1 = p.add(shuf1_len);
                let p2 = p1.add(shuf2_len);
                let p3 = p2.add(shuf3_len);
                vst1q_u8(p, data1_a);
                vst1q_u8(p1, data2_a);
                vst1q_u8(p2, data1_b);
                vst1q_u8(p3, data2_b);
                p = p3.add(shuf4_len);
                col += shuf_total_len.cast_signed();

                if col >= 0 {
                    // Rewind back to the line-end boundary.
                    let mut revert = col;
                    let len_2nd_half = (shuf3_len + shuf4_len).cast_signed();
                    let shift_amt = len_2nd_half - col - 1;
                    let eq_mask_half: u32 = if shift_amt < 0 {
                        let mask_lo = (u32::from(tables.expand[m2]) << shuf1_len)
                            | u32::from(tables.expand[m1]);
                        i += len_2nd_half - 16;
                        mask_lo >> (shuf_total_len.cast_signed() - col - 1)
                    } else {
                        let mask_hi = (u32::from(tables.expand[m4]) << shuf3_len)
                            | u32::from(tables.expand[m3]);
                        mask_hi >> shift_amt
                    };
                    revert += isize::from(eq_mask_half & 1 != 0);

                    let v_cnt = vcnt_u8(vreinterpret_u8_u32(vmov_n_u32(eq_mask_half)));
                    let cnt = vget_lane_u32::<0>(vreinterpret_u32_u8(v_cnt))
                        .wrapping_mul(0x0101_0101)
                        >> 24;
                    i += (cnt as usize).cast_signed();
                    p = p.offset(-revert);
                    i -= revert;
                    encode_eol_handle_pre(es, &mut i, &mut p, &mut col, line_size_offset, tables);
                }
            } else {
                // Fast path: 0 or 1 escape in this 32-byte block.
                let clz = mask.leading_zeros();
                let mut bit_index = (clz as usize).cast_signed();
                let v_clz = vdupq_n_u8((clz & !64) as u8);
                let blend_a = vcgeq_u8(clz_a, v_clz);
                let blend_b = vcgeq_u8(clz_b, v_clz);

                let data_a_shifted = vextq_u8::<15>(data_a, data_a);
                let data_b_shifted = vextq_u8::<15>(data_a, data_b);
                let out_a = vbslq_u8(blend_a, vbslq_u8(cmp_a, v_eq, data_a), data_a_shifted);
                let out_b = vbslq_u8(blend_b, vbslq_u8(cmp_b, v_eq, data_b), data_b_shifted);

                vst1q_u8(p, out_a);
                vst1q_u8(p.add(16), out_b);
                vst1q_lane_u8::<15>(p.add(32), data_b);
                let has_esc = usize::from(mask != 0);
                p = p.add(32 + has_esc);
                col += (32 + has_esc).cast_signed();

                if col >= 0 {
                    // Convert 64-bit padded CLZ index to 0..=32 bit index.
                    bit_index -= ((bit_index + 4) >> 4) << 3;
                    bit_index += 1;
                    if col == bit_index {
                        // Line boundary landed on an escape '='; rewind one extra output byte.
                        p = p.sub(1);
                    } else {
                        i += isize::from(col > bit_index);
                    }
                    p = p.offset(-col);
                    i -= col;
                    encode_eol_handle_pre(es, &mut i, &mut p, &mut col, line_size_offset, tables);
                }
            }
        }
    }

    *col_offset = (col + line_size_i - 1).cast_unsigned();
    let remaining = (-(i - INPUT_OFFSET.cast_signed())).cast_unsigned();
    // SAFETY: `p` started at `dst` and only moved forward (net across every iteration).
    let written = unsafe { p.offset_from_unsigned(dst) };
    (len - remaining, written)
}
