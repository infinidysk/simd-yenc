//! The NEON yEnc encoder kernel (`aarch64`).
//!
//! Uses a two-pass L1-resident pipeline:
//! 1. `expand` encodes 32-byte blocks unconditionally with an 8 KiB compile-time
//!    `SHUF_LUT` (zero runtime setup and no sparse/dense branch mispredictions) into a
//!    stack buffer that stays hot in L1D.
//! 2. `fold` copies whole lines from the stack buffer into `dst`, inserting CRLFs and
//!    handling line-edge escapes (`=`, space, tab, leading dot).
//! 3. When a chunk of at least 256 bytes has no escapes and ends on a line boundary,
//!    `encode_clean_128` / `encode_clean_any` streams subsequent escape-free lines directly
//!    from `src` to `dst` in a single pass.
#![allow(clippy::cast_possible_truncation)] // 64-bit only: values are bounded by vector/line lengths.

use core::arch::aarch64::{
    uint8x16_t, vaddq_u8, vandq_u8, vceqq_u8, vcnt_u8, vdupq_n_u8, vget_lane_u32, vget_low_u8,
    vld1q_u8, vmaxvq_u8, vorrq_u8, vpadd_u8, vpaddq_u8, vqtbx1q_u8, vreinterpret_u32_u8,
    vrsraq_n_u8, vst1q_u8,
};
use core::mem::MaybeUninit;

use crate::encode::Kernel;

pub(crate) static NEON: Kernel = Kernel { encode };

const BLOCK: usize = 32;
const CHUNK: usize = 2048;
/// Stack scratch buffer capacity: worst-case 2× expansion plus 64-byte SIMD store/copy overhang.
const BUF_LEN: usize = 2 * CHUNK + 64;

#[repr(C, align(64))]
struct Align64<T>(T);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Align16([u8; 16]);

/// 32-byte aligned shuffle pair for expanding 8 bytes (low or high half of a 16-byte vector)
/// via `vqtbx1q_u8`. Out-of-range lanes hold `b'='` (61) for escape positions and `0x80` past
/// the expanded length.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct ShufPair {
    lo: [u8; 16],
    hi: [u8; 16],
}

static SHUF_LUT: [ShufPair; 256] = {
    let mut table = [ShufPair {
        lo: [0x80; 16],
        hi: [0x80; 16],
    }; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut p = 0usize;
        let mut j = 0usize;
        while j < 8 {
            if (i >> j) & 1 != 0 {
                table[i].lo[j + p] = b'=';
                table[i].hi[j + p] = b'=';
                p += 1;
            }
            table[i].lo[j + p] = j as u8;
            table[i].hi[j + p] = (j + 8) as u8;
            j += 1;
        }
        i += 1;
    }
    table
};

static BITS: Align16 = Align16([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]);
static SPECIAL_TBL: Align16 = Align16([255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0]);

const fn raw(wire: u8) -> u8 {
    wire.wrapping_sub(42)
}

const ESCAPE: u8 = 1;
const BAD_LAST: u8 = 2;
const BAD_FIRST: u8 = 4;

static CLASS: [u8; 256] = {
    let mut t = [0; 256];
    t[b'=' as usize] = ESCAPE;
    t[b'\t' as usize] = BAD_LAST | BAD_FIRST;
    t[b' ' as usize] = BAD_LAST | BAD_FIRST;
    t[b'.' as usize] = BAD_FIRST;
    t
};

static RAW_CLASS: [u8; 256] = {
    let mut t = [0; 256];
    t[raw(b'\t') as usize] = BAD_LAST | BAD_FIRST;
    t[raw(b' ') as usize] = BAD_LAST | BAD_FIRST;
    t[raw(b'.') as usize] = BAD_FIRST;
    t
};

/// Expands one 32-byte input block (`d_a`, `d_b`) at `p` using middle-of-line rules and
/// returns `(escape_count, total_written)`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn put_block(
    d_a: uint8x16_t,
    d_b: uint8x16_t,
    p: *mut u8,
    bits: uint8x16_t,
    special_tbl: uint8x16_t,
    v_eq_sub42: uint8x16_t,
    v42: uint8x16_t,
) -> (usize, usize) {
    // SAFETY: caller guarantees `p` is writable for 64 bytes; `SHUF_LUT` has 256 entries.
    unsafe {
        let eq_a = vceqq_u8(d_a, v_eq_sub42);
        let eq_b = vceqq_u8(d_b, v_eq_sub42);
        let d42_a = vaddq_u8(d_a, v42);
        let d42_b = vaddq_u8(d_b, v42);
        let esc_a = vqtbx1q_u8(eq_a, special_tbl, d42_a);
        let esc_b = vqtbx1q_u8(eq_b, special_tbl, d42_b);
        // `(0xff + 2) >> 2 == 64`, adding `+64` to escaped lanes in one instruction.
        let de_a = vrsraq_n_u8::<2>(d42_a, esc_a);
        let de_b = vrsraq_n_u8::<2>(d42_b, esc_b);

        let merge = vpaddq_u8(vandq_u8(esc_a, bits), vandq_u8(esc_b, bits));
        let merge = vpaddq_u8(merge, merge);
        let packed = vpadd_u8(vget_low_u8(merge), vget_low_u8(merge));
        let m32 = vget_lane_u32::<0>(vreinterpret_u32_u8(packed));

        let s0 = vld1q_u8(SHUF_LUT.get_unchecked((m32 & 0xff) as usize).lo.as_ptr());
        let s1 = vld1q_u8(
            SHUF_LUT
                .get_unchecked(((m32 >> 8) & 0xff) as usize)
                .hi
                .as_ptr(),
        );
        let s2 = vld1q_u8(
            SHUF_LUT
                .get_unchecked(((m32 >> 16) & 0xff) as usize)
                .lo
                .as_ptr(),
        );
        let s3 = vld1q_u8(SHUF_LUT.get_unchecked((m32 >> 24) as usize).hi.as_ptr());

        let o0 = vqtbx1q_u8(s0, de_a, s0);
        let o1 = vqtbx1q_u8(s1, de_a, s1);
        let o2 = vqtbx1q_u8(s2, de_b, s2);
        let o3 = vqtbx1q_u8(s3, de_b, s3);

        let counts =
            vget_lane_u32::<0>(vreinterpret_u32_u8(vcnt_u8(packed))).wrapping_add(0x0808_0808);
        let l0 = (counts & 0xff) as usize;
        let l1 = ((counts >> 8) & 0xff) as usize;
        let l2 = ((counts >> 16) & 0xff) as usize;
        let total = (counts.wrapping_mul(0x0101_0101) >> 24) as usize;

        vst1q_u8(p, o0);
        let p1 = p.add(l0);
        vst1q_u8(p1, o1);
        let p2 = p1.add(l1);
        vst1q_u8(p2, o2);
        vst1q_u8(p2.add(l2), o3);
        (total - BLOCK, total)
    }
}

/// Expands `len` bytes as if all were in the middle of a line.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn expand(mut s: *const u8, len: usize, mut p: *mut u8) -> *mut u8 {
    // SAFETY: caller guarantees `s` is readable for `len` bytes and `p` has `2 * len + 64` bytes.
    unsafe {
        let bits = vld1q_u8(BITS.0.as_ptr());
        let special_tbl = vld1q_u8(SPECIAL_TBL.0.as_ptr());
        let v_eq_sub42 = vdupq_n_u8(raw(b'='));
        let v42 = vdupq_n_u8(42);
        let end = s.add(len);

        while end.offset_from_unsigned(s) >= BLOCK {
            let d_a = vld1q_u8(s);
            let d_b = vld1q_u8(s.add(16));
            let (_, total) = put_block(d_a, d_b, p, bits, special_tbl, v_eq_sub42, v42);
            p = p.add(total);
            s = s.add(BLOCK);
        }

        let left = end.offset_from_unsigned(s);
        if left > 0 {
            // Zero-padding is safe: `0u8.wrapping_add(42) == b'*'`, which never escapes,
            // so padding lanes contribute zero bits to the escape count.
            let mut last = [0u8; BLOCK];
            core::ptr::copy_nonoverlapping(s, last.as_mut_ptr(), left);
            let d_a = vld1q_u8(last.as_ptr());
            let d_b = vld1q_u8(last.as_ptr().add(16));
            let (escapes, _) = put_block(d_a, d_b, p, bits, special_tbl, v_eq_sub42, v42);
            p = p.add(left + escapes);
        }
        // Initialize the 32-byte read overhang past `p` so `copy_any` never loads
        // uninitialized bytes from the `MaybeUninit` stack buffer (`p <= start + 2 * CHUNK`
        // and `BUF_LEN == 2 * CHUNK + 64`).
        let zero = vdupq_n_u8(0);
        vst1q_u8(p, zero);
        vst1q_u8(p.add(16), zero);
        p
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn copy_128(from: *const u8, to: *mut u8) {
    // SAFETY: caller guarantees 128 readable/writable bytes.
    unsafe {
        let v0 = vld1q_u8(from);
        let v1 = vld1q_u8(from.add(16));
        let v2 = vld1q_u8(from.add(32));
        let v3 = vld1q_u8(from.add(48));
        let v4 = vld1q_u8(from.add(64));
        let v5 = vld1q_u8(from.add(80));
        let v6 = vld1q_u8(from.add(96));
        let v7 = vld1q_u8(from.add(112));
        vst1q_u8(to, v0);
        vst1q_u8(to.add(16), v1);
        vst1q_u8(to.add(32), v2);
        vst1q_u8(to.add(48), v3);
        vst1q_u8(to.add(64), v4);
        vst1q_u8(to.add(80), v5);
        vst1q_u8(to.add(96), v6);
        vst1q_u8(to.add(112), v7);
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn copy_any(from: *const u8, to: *mut u8, len: usize) {
    // SAFETY: caller guarantees `from` has 32 bytes of initialized read overhang past `len`
    // and `to` has 32 bytes of writable overhang past `len`.
    unsafe {
        let mut i = 0;
        while i + 128 <= len {
            copy_128(from.add(i), to.add(i));
            i += 128;
        }
        while i < len {
            let a = vld1q_u8(from.add(i));
            let b = vld1q_u8(from.add(i + 16));
            vst1q_u8(to.add(i), a);
            vst1q_u8(to.add(i + 16), b);
            i += BLOCK;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn handle_edge_slow(
    t: &mut *const u8,
    q: &mut *mut u8,
    cur_left: usize,
    last_b: u8,
    next_b: u8,
) -> usize {
    // SAFETY: caller guarantees valid pointers inside the scratch/output buffers with overhang.
    unsafe {
        let mut t_cur = *t;
        let mut q_cur = *q;
        let escape = usize::from(last_b == b'=');
        let after = *t_cur.add(cur_left + escape);
        if CLASS[usize::from(last_b)] & BAD_LAST != 0 {
            q_cur
                .add(cur_left - 1)
                .cast::<[u8; 4]>()
                .write([b'=', last_b + 64, b'\r', b'\n']);
            q_cur = q_cur.add(cur_left + 3);
            t_cur = t_cur.add(cur_left);
        } else if escape != 0 {
            q_cur
                .add(cur_left)
                .cast::<[u8; 4]>()
                .write([next_b, b'\r', b'\n', 0]);
            q_cur = q_cur.add(cur_left + 3);
            t_cur = t_cur.add(cur_left + 1);
        } else {
            q_cur.add(cur_left).cast::<[u8; 2]>().write(*b"\r\n");
            q_cur = q_cur.add(cur_left + 2);
            t_cur = t_cur.add(cur_left);
        }
        let next_col = if CLASS[usize::from(after)] & BAD_FIRST != 0 {
            q_cur.cast::<[u8; 2]>().write([b'=', after + 64]);
            q_cur = q_cur.add(2);
            t_cur = t_cur.add(1);
            2
        } else {
            0
        };
        *t = t_cur;
        *q = q_cur;
        next_col
    }
}

/// Breaks expanded bytes into lines. Returns `(new_q, had_edge_escape)`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn fold(
    line_size: usize,
    col: &mut usize,
    mut t: *const u8,
    end: *const u8,
    mut q: *mut u8,
) -> (*mut u8, bool) {
    // SAFETY: caller guarantees `t..end` has 32 bytes of initialized read overhang and `q`
    // has `STORE_OVERHANG` writable bytes past the encoded output.
    unsafe {
        let mut c = *col;
        let mut had_edge = false;
        while t < end {
            if c >= line_size {
                q.cast::<[u8; 2]>().write(*b"\r\n");
                q = q.add(2);
                c = 0;
            }
            if c == 0 && CLASS[usize::from(*t)] & BAD_FIRST != 0 {
                q.cast::<[u8; 2]>().write([b'=', *t + 64]);
                q = q.add(2);
                t = t.add(1);
                c = 2;
                had_edge = true;
            }
            let left = line_size - c;
            if line_size == 128 && c == 0 {
                while end.offset_from_unsigned(t) > 129 {
                    copy_128(t, q);
                    let last_b = *t.add(127);
                    let next_b = *t.add(128);
                    if ((CLASS[usize::from(last_b)] & (ESCAPE | BAD_LAST))
                        | (CLASS[usize::from(next_b)] & BAD_FIRST))
                        == 0
                    {
                        q.add(128).cast::<[u8; 2]>().write(*b"\r\n");
                        q = q.add(130);
                        t = t.add(128);
                        continue;
                    }
                    if last_b != b'=' {
                        had_edge = true;
                    }
                    c = handle_edge_slow(&mut t, &mut q, 128, last_b, next_b);
                    if c != 0 {
                        had_edge = true;
                        break;
                    }
                }
                if c != 0 {
                    continue;
                }
            }
            let mut cur_left = left;
            while end.offset_from_unsigned(t) > cur_left + 1 {
                copy_any(t, q, cur_left);
                let last_b = *t.add(cur_left - 1);
                let next_b = *t.add(cur_left);
                let escape = usize::from(last_b == b'=');
                let tail = if escape != 0 {
                    [next_b, b'\r', b'\n', 0]
                } else {
                    [b'\r', b'\n', 0, 0]
                };
                let after = *t.add(cur_left + escape);
                if ((CLASS[usize::from(last_b)] & BAD_LAST)
                    | (CLASS[usize::from(after)] & BAD_FIRST))
                    == 0
                {
                    q.add(cur_left).cast::<[u8; 4]>().write(tail);
                    q = q.add(cur_left + 2 + escape);
                    t = t.add(cur_left + escape);
                    cur_left = line_size;
                    continue;
                }
                had_edge = true;
                let next_c = handle_edge_slow(&mut t, &mut q, cur_left, last_b, next_b);
                cur_left = line_size - next_c;
            }
            c = line_size - cur_left;
            let n = end.offset_from_unsigned(t);
            if n < cur_left {
                copy_any(t, q, n);
                q = q.add(n);
                c += n;
                break;
            }
            copy_any(t, q, cur_left);
            t = t.add(cur_left);
            q = q.add(cur_left);
            c = line_size;
            let last = *t.sub(1);
            if last == b'=' {
                q.write(*t);
                t = t.add(1);
                q = q.add(1);
                c += 1;
            } else if CLASS[usize::from(last)] & BAD_LAST != 0 {
                q.sub(1).cast::<[u8; 2]>().write([b'=', last + 64]);
                q = q.add(1);
                c += 1;
                had_edge = true;
            }
        }
        *col = c;
        (q, had_edge)
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn classify_add(
    d: uint8x16_t,
    v_eq_sub42: uint8x16_t,
    v42: uint8x16_t,
    special_tbl: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    let eq = vceqq_u8(d, v_eq_sub42);
    let d42 = vaddq_u8(d, v42);
    let esc = vqtbx1q_u8(eq, special_tbl, d42);
    (d42, esc)
}

/// Direct single-pass encoder for escape-free 128-byte lines.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn encode_clean_128(
    col: &mut usize,
    src: *const u8,
    done: &mut usize,
    len: usize,
    mut q: *mut u8,
) -> *mut u8 {
    // SAFETY: caller guarantees `src..src+len` is readable and `q` has `max_encoded_len`
    // capacity for the remaining `len - *done` input bytes (so when `>= 128` input bytes
    // remain, at least `256 + 2 + STORE_OVERHANG` bytes are writable at `q`).
    unsafe {
        let mut c = *col;
        if c > 0 && c < 128 {
            return q;
        }
        let mut s = src.add(*done);
        let end = src.add(len);
        let v_eq_sub42 = vdupq_n_u8(raw(b'='));
        let v42 = vdupq_n_u8(42);
        let special_tbl = vld1q_u8(SPECIAL_TBL.0.as_ptr());
        while end.offset_from_unsigned(s) >= 128 {
            let (w0, e0) = classify_add(vld1q_u8(s), v_eq_sub42, v42, special_tbl);
            let (w1, e1) = classify_add(vld1q_u8(s.add(16)), v_eq_sub42, v42, special_tbl);
            let (w2, e2) = classify_add(vld1q_u8(s.add(32)), v_eq_sub42, v42, special_tbl);
            let (w3, e3) = classify_add(vld1q_u8(s.add(48)), v_eq_sub42, v42, special_tbl);
            let (w4, e4) = classify_add(vld1q_u8(s.add(64)), v_eq_sub42, v42, special_tbl);
            let (w5, e5) = classify_add(vld1q_u8(s.add(80)), v_eq_sub42, v42, special_tbl);
            let (w6, e6) = classify_add(vld1q_u8(s.add(96)), v_eq_sub42, v42, special_tbl);
            let (w7, e7) = classify_add(vld1q_u8(s.add(112)), v_eq_sub42, v42, special_tbl);
            let any = vorrq_u8(
                vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3)),
                vorrq_u8(vorrq_u8(e4, e5), vorrq_u8(e6, e7)),
            );
            let edge_bad = (RAW_CLASS[usize::from(*s)] & BAD_FIRST)
                | (RAW_CLASS[usize::from(*s.add(127))] & BAD_LAST);
            if (vmaxvq_u8(any) | edge_bad) != 0 {
                break;
            }
            if c >= 128 {
                q.cast::<[u8; 2]>().write(*b"\r\n");
                q = q.add(2);
            }
            vst1q_u8(q, w0);
            vst1q_u8(q.add(16), w1);
            vst1q_u8(q.add(32), w2);
            vst1q_u8(q.add(48), w3);
            vst1q_u8(q.add(64), w4);
            vst1q_u8(q.add(80), w5);
            vst1q_u8(q.add(96), w6);
            vst1q_u8(q.add(112), w7);
            q = q.add(128);
            s = s.add(128);
            c = 128;
        }
        *done = s.offset_from_unsigned(src);
        *col = c;
        q
    }
}

/// Direct single-pass encoder for escape-free lines of arbitrary `line_size >= 16`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn encode_clean_any(
    line_size: usize,
    col: &mut usize,
    src: *const u8,
    done: &mut usize,
    len: usize,
    mut q: *mut u8,
) -> *mut u8 {
    // SAFETY: caller guarantees `src..src+len` is readable and `q` has `max_encoded_len`
    // capacity for the remaining `len - *done` input bytes; when `end - s >= line_size`,
    // `2 + line_size` writable bytes exist at `q` even if the speculative line bails out.
    unsafe {
        let mut c = *col;
        if c > 0 && c < line_size {
            return q;
        }
        let mut s = src.add(*done);
        let end = src.add(len);
        let v_eq_sub42 = vdupq_n_u8(raw(b'='));
        let v42 = vdupq_n_u8(42);
        let special_tbl = vld1q_u8(SPECIAL_TBL.0.as_ptr());
        while end.offset_from_unsigned(s) >= line_size {
            let edge_bad = (RAW_CLASS[usize::from(*s)] & BAD_FIRST)
                | (RAW_CLASS[usize::from(*s.add(line_size - 1))] & BAD_LAST);
            if edge_bad != 0 {
                break;
            }
            let base_q = if c >= line_size {
                q.cast::<[u8; 2]>().write(*b"\r\n");
                q.add(2)
            } else {
                q
            };
            let mut any = vdupq_n_u8(0);
            let mut pos = 0;
            while pos + 16 <= line_size {
                let (wire, esc) = classify_add(vld1q_u8(s.add(pos)), v_eq_sub42, v42, special_tbl);
                any = vorrq_u8(any, esc);
                vst1q_u8(base_q.add(pos), wire);
                pos += 16;
            }
            if pos < line_size {
                let off = line_size - 16;
                let (wire, esc) = classify_add(vld1q_u8(s.add(off)), v_eq_sub42, v42, special_tbl);
                any = vorrq_u8(any, esc);
                vst1q_u8(base_q.add(off), wire);
            }
            if vmaxvq_u8(any) != 0 {
                break;
            }
            q = base_q.add(line_size);
            s = s.add(line_size);
            c = line_size;
        }
        *done = s.offset_from_unsigned(src);
        *col = c;
        q
    }
}

/// Encodes `len` bytes from `src` into `dst` using aarch64 NEON, advancing `*col`.
/// Returns `(consumed, written)`.
///
/// SAFETY: `src` is readable for `len` bytes, `dst` is writable for `max_encoded_len(len, line_size)`
/// bytes, and `line_size >= 12`.
#[target_feature(enable = "neon")]
unsafe fn encode(
    line_size: usize,
    col: &mut usize,
    src: *const u8,
    len: usize,
    dst: *mut u8,
) -> (usize, usize) {
    // SAFETY: caller guarantees `src` is readable for `len` bytes and `dst` has `max_encoded_len`.
    unsafe {
        let mut buffer = MaybeUninit::<Align64<[u8; BUF_LEN]>>::uninit();
        let start = buffer.as_mut_ptr().cast::<u8>();
        let mut q = dst;
        let mut done = 0;
        let mut clean = false;
        let mut chunk_cap = 256;
        while done < len {
            if clean && len - done >= line_size && line_size >= 16 {
                q = if line_size == 128 {
                    encode_clean_128(col, src, &mut done, len, q)
                } else {
                    encode_clean_any(line_size, col, src, &mut done, len, q)
                };
                if done >= len {
                    break;
                }
            }
            let n = chunk_cap.min(len - done);
            chunk_cap = CHUNK;
            let end = expand(src.add(done), n, start);
            let (new_q, had_edge) = fold(line_size, col, start, end, q);
            q = new_q;
            done += n;
            clean = !had_edge && end.offset_from_unsigned(start) == n && n >= 256;
        }
        (len, q.offset_from_unsigned(dst))
    }
}
