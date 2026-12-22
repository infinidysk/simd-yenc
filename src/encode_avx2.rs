//! The AVX2 yEnc encoder kernel (`x86_64`).
//!
//! Uses a two-pass L1-resident pipeline:
//! 1. `expand` encodes 32-byte blocks unconditionally with a 16 KiB compile-time
//!    `EXPAND_LUT` (no 2 MiB table and no sparse/dense branch mispredictions) into a
//!    stack buffer that stays hot in L1D.
//! 2. `fold` copies whole lines from the stack buffer into `dst`, inserting CRLFs and
//!    handling line-edge escapes (`=`, space, tab, leading dot).
//! 3. When a chunk of at least 256 bytes has no escapes and ends on a line boundary,
//!    `encode_clean_128` / `encode_clean_any` streams subsequent escape-free lines directly
//!    from `src` to `dst` in a single pass.
#![allow(clippy::cast_possible_truncation)] // 64-bit only: values are bounded by block and line lengths.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi8, _mm_load_si128, _mm_shuffle_epi8, _mm_storeu_si128,
    _mm256_abs_epi8, _mm256_add_epi8, _mm256_broadcastsi128_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_movemask_epi8,
    _mm256_or_si256, _mm256_set1_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_storeu_si256,
};
use core::mem::MaybeUninit;

use crate::encode::Kernel;

pub(crate) static AVX2: Kernel = Kernel {
    encode: encode_avx2,
};

const BLOCK: usize = 32;
const CHUNK: usize = 2048;
/// Stack scratch buffer capacity: worst-case 2× expansion plus 64-byte SIMD store/copy overhang.
const BUF_LEN: usize = 2 * CHUNK + 64;

#[repr(C, align(64))]
struct Align64<T>(T);

const fn raw(wire: u8) -> u8 {
    wire.wrapping_sub(42)
}

const fn by_abs(set: &[u8]) -> [u8; 16] {
    // An unused slot holds the first byte of the set, whose own slot is another one.
    let mut table = [raw(set[0]); 16];
    let mut i = 0;
    while i < set.len() {
        let byte = raw(set[i]);
        table[(byte.cast_signed().unsigned_abs() & 15) as usize] = byte;
        i += 1;
    }
    table
}

static MIDDLE: Align64<[u8; 16]> = Align64(by_abs(b"\0\r\n="));

/// One 64-byte cache-line-aligned expansion entry for an 8-bit escape mask:
/// - `shuf_lo`: `pshufb` control expanding bytes `0..8` of a 16-byte vector
/// - `shuf_hi`: `pshufb` control expanding bytes `8..16` directly (avoids `psrldq`)
/// - `mix`: byte addend turning `0x80`-zeroed escape lanes into `'='` and adding `42` or `42+64`
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct ExpandEntry {
    shuf_lo: [u8; 16],
    shuf_hi: [u8; 16],
    mix: [u8; 16],
    _pad: [u8; 16],
}

static EXPAND_LUT: [ExpandEntry; 256] = {
    let mut table = [ExpandEntry {
        shuf_lo: [0; 16],
        shuf_hi: [0; 16],
        mix: [0; 16],
        _pad: [0; 16],
    }; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut p = 0usize;
        let mut j = 0usize;
        while j < 8 {
            if (i >> j) & 1 != 0 {
                table[i].shuf_lo[j + p] = 0x80;
                table[i].shuf_hi[j + p] = 0x80;
                table[i].mix[j + p] = b'=';
                p += 1;
                table[i].shuf_lo[j + p] = j as u8;
                table[i].shuf_hi[j + p] = (j + 8) as u8;
                table[i].mix[j + p] = 42 + 64;
            } else {
                table[i].shuf_lo[j + p] = j as u8;
                table[i].shuf_hi[j + p] = (j + 8) as u8;
                table[i].mix[j + p] = 42;
            }
            j += 1;
        }
        i += 1;
    }
    table
};

/// Bits of `CLASS` (indexed by encoded wire byte) and `RAW_CLASS` (indexed by raw input byte).
const BAD_LAST: u8 = 2;
const BAD_FIRST: u8 = 4;

static CLASS: [u8; 256] = {
    let mut t = [0; 256];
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

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn put16(data: __m128i, mask: u32, dst: *mut u8) {
    // SAFETY: caller guarantees `dst` is writable for 32 bytes; `EXPAND_LUT` is 64-byte aligned.
    unsafe {
        let lo = EXPAND_LUT.get_unchecked((mask & 0xff) as usize);
        let hi = EXPAND_LUT.get_unchecked(((mask >> 8) & 0xff) as usize);
        let out_lo = _mm_add_epi8(
            _mm_shuffle_epi8(data, _mm_load_si128(lo.shuf_lo.as_ptr().cast())),
            _mm_load_si128(lo.mix.as_ptr().cast()),
        );
        let out_hi = _mm_add_epi8(
            _mm_shuffle_epi8(data, _mm_load_si128(hi.shuf_hi.as_ptr().cast())),
            _mm_load_si128(hi.mix.as_ptr().cast()),
        );
        let lo_len = 8 + (mask & 0xff).count_ones() as usize;
        _mm_storeu_si128(dst.cast(), out_lo);
        _mm_storeu_si128(dst.add(lo_len).cast(), out_hi);
    }
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn put_dense(d: __m256i, m: u32, p: *mut u8) {
    // SAFETY: caller guarantees `p` is writable for 64 bytes.
    unsafe {
        let n = 16 + (m & 0xffff).count_ones() as usize;
        put16(_mm256_castsi256_si128(d), m & 0xffff, p);
        put16(_mm256_extracti128_si256::<1>(d), m >> 16, p.add(n));
    }
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn escapes(d: __m256i, middle: __m256i) -> u32 {
    _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_shuffle_epi8(middle, _mm256_abs_epi8(d)),
        d,
    ))
    .cast_unsigned()
}

/// Expands `len` bytes as if all were in the middle of a line.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn expand(mut s: *const u8, len: usize, mut p: *mut u8, middle: __m256i) -> *mut u8 {
    // SAFETY: caller guarantees `s` is readable for `len` bytes and `p` has `2 * len + 64` bytes.
    unsafe {
        let end = s.add(len);
        while end.offset_from_unsigned(s) >= BLOCK {
            let d = _mm256_loadu_si256(s.cast());
            let m = escapes(d, middle);
            put_dense(d, m, p);
            p = p.add(BLOCK + m.count_ones() as usize);
            s = s.add(BLOCK);
        }
        let left = end.offset_from_unsigned(s);
        if left > 0 {
            // Zero-padding is safe: `0u8.wrapping_add(42) == b'*'`, which never escapes,
            // so padding lanes contribute zero bits to `m`.
            let mut last = [0u8; BLOCK];
            core::ptr::copy_nonoverlapping(s, last.as_mut_ptr(), left);
            let d = _mm256_loadu_si256(last.as_ptr().cast());
            let m = escapes(d, middle);
            put_dense(d, m, p);
            p = p.add(left + m.count_ones() as usize);
        }
        // Initialize the 32-byte read overhang past `p` so `copy_any` never loads
        // uninitialized bytes from the `MaybeUninit` stack buffer (`p <= start + 2 * CHUNK`
        // and `BUF_LEN == 2 * CHUNK + 64`).
        _mm256_storeu_si256(p.cast(), _mm256_setzero_si256());
        p
    }
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn copy_128(from: *const u8, to: *mut u8) {
    // SAFETY: caller guarantees 128 readable/writable bytes.
    unsafe {
        let v0 = _mm256_loadu_si256(from.cast());
        let v1 = _mm256_loadu_si256(from.add(32).cast());
        let v2 = _mm256_loadu_si256(from.add(64).cast());
        let v3 = _mm256_loadu_si256(from.add(96).cast());
        _mm256_storeu_si256(to.cast(), v0);
        _mm256_storeu_si256(to.add(32).cast(), v1);
        _mm256_storeu_si256(to.add(64).cast(), v2);
        _mm256_storeu_si256(to.add(96).cast(), v3);
    }
}

#[inline]
#[target_feature(enable = "avx2,popcnt")]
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
            _mm256_storeu_si256(to.add(i).cast(), _mm256_loadu_si256(from.add(i).cast()));
            i += BLOCK;
        }
    }
}

/// Cold handler for line boundaries where `last_b` is a trailing space/tab or `after` is a
/// leading space/tab/dot. Returns the starting column of the next line (`0` or `2`).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,popcnt")]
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
            let eword = u32::from(b'=') | (u32::from(last_b + 64) << 8) | (0x0a0d_u32 << 16);
            q_cur.add(cur_left - 1).cast::<u32>().write_unaligned(eword);
            q_cur = q_cur.add(cur_left + 3);
            t_cur = t_cur.add(cur_left);
        } else if escape != 0 {
            let word = (0x0a0d_u32 << 8) | u32::from(next_b);
            q_cur.add(cur_left).cast::<u32>().write_unaligned(word);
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
#[target_feature(enable = "avx2,popcnt")]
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
                    let escape = usize::from(last_b == b'=');
                    let word = if escape != 0 {
                        (0x0a0d_u32 << 8) | u32::from(next_b)
                    } else {
                        0x0a0d
                    };
                    let after = *t.add(128 + escape);
                    if ((CLASS[usize::from(last_b)] & BAD_LAST)
                        | (CLASS[usize::from(after)] & BAD_FIRST))
                        == 0
                    {
                        q.add(128).cast::<u32>().write_unaligned(word);
                        q = q.add(130 + escape);
                        t = t.add(128 + escape);
                        continue;
                    }
                    had_edge = true;
                    c = handle_edge_slow(&mut t, &mut q, 128, last_b, next_b);
                    if c != 0 {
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
                let word = if escape != 0 {
                    (0x0a0d_u32 << 8) | u32::from(next_b)
                } else {
                    0x0a0d
                };
                let after = *t.add(cur_left + escape);
                if ((CLASS[usize::from(last_b)] & BAD_LAST)
                    | (CLASS[usize::from(after)] & BAD_FIRST))
                    == 0
                {
                    q.add(cur_left).cast::<u32>().write_unaligned(word);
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

/// Direct single-pass encoder for escape-free 128-byte lines.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn encode_clean_128(
    col: &mut usize,
    src: *const u8,
    done: &mut usize,
    len: usize,
    mut q: *mut u8,
    middle: __m256i,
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
        let v42 = _mm256_set1_epi8(42);
        while end.offset_from_unsigned(s) >= 128 {
            let d0 = _mm256_loadu_si256(s.cast());
            let d1 = _mm256_loadu_si256(s.add(32).cast());
            let d2 = _mm256_loadu_si256(s.add(64).cast());
            let d3 = _mm256_loadu_si256(s.add(96).cast());
            let e0 = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(d0)), d0);
            let e1 = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(d1)), d1);
            let e2 = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(d2)), d2);
            let e3 = _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(d3)), d3);
            let any = _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3));
            let edge_bad = (RAW_CLASS[usize::from(*s)] & BAD_FIRST)
                | (RAW_CLASS[usize::from(*s.add(127))] & BAD_LAST);
            if (_mm256_movemask_epi8(any) | i32::from(edge_bad)) != 0 {
                break;
            }
            if c >= 128 {
                q.cast::<[u8; 2]>().write(*b"\r\n");
                q = q.add(2);
            }
            _mm256_storeu_si256(q.cast(), _mm256_add_epi8(d0, v42));
            _mm256_storeu_si256(q.add(32).cast(), _mm256_add_epi8(d1, v42));
            _mm256_storeu_si256(q.add(64).cast(), _mm256_add_epi8(d2, v42));
            _mm256_storeu_si256(q.add(96).cast(), _mm256_add_epi8(d3, v42));
            q = q.add(128);
            s = s.add(128);
            c = 128;
        }
        *done = s.offset_from_unsigned(src);
        *col = c;
        q
    }
}

/// Direct single-pass encoder for escape-free lines of arbitrary `line_size >= 32`.
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn encode_clean_any(
    line_size: usize,
    col: &mut usize,
    src: *const u8,
    done: &mut usize,
    len: usize,
    mut q: *mut u8,
    middle: __m256i,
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
        let v42 = _mm256_set1_epi8(42);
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
            let mut any = _mm256_set1_epi8(0);
            let mut pos = 0;
            while pos + BLOCK <= line_size {
                let data = _mm256_loadu_si256(s.add(pos).cast());
                let esc =
                    _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(data)), data);
                any = _mm256_or_si256(any, esc);
                _mm256_storeu_si256(base_q.add(pos).cast(), _mm256_add_epi8(data, v42));
                pos += BLOCK;
            }
            if pos < line_size {
                let off = line_size - BLOCK;
                let data = _mm256_loadu_si256(s.add(off).cast());
                let esc =
                    _mm256_cmpeq_epi8(_mm256_shuffle_epi8(middle, _mm256_abs_epi8(data)), data);
                any = _mm256_or_si256(any, esc);
                _mm256_storeu_si256(base_q.add(off).cast(), _mm256_add_epi8(data, v42));
            }
            if _mm256_movemask_epi8(any) != 0 {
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

/// Encodes `len` bytes from `src` into `dst` using AVX2, advancing `*col`.
/// Returns `(consumed, written)`.
///
/// SAFETY: `src` is readable for `len` bytes, `dst` is writable for
/// `max_encoded_len(len, line_size)` bytes, and `line_size >= 12`.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn encode_avx2(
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
        let middle = _mm256_broadcastsi128_si256(_mm_load_si128(MIDDLE.0.as_ptr().cast()));
        let mut q = dst;
        let mut done = 0;
        let mut clean = false;
        let mut chunk_cap = 256;
        while done < len {
            if clean && len - done >= line_size && line_size >= 32 {
                q = if line_size == 128 {
                    encode_clean_128(col, src, &mut done, len, q, middle)
                } else {
                    encode_clean_any(line_size, col, src, &mut done, len, q, middle)
                };
                if done >= len {
                    break;
                }
            }
            let n = chunk_cap.min(len - done);
            chunk_cap = CHUNK;
            let end = expand(src.add(done), n, start, middle);
            let (new_q, had_edge) = fold(line_size, col, start, end, q);
            q = new_q;
            done += n;
            clean = !had_edge && end.offset_from_unsigned(start) == n && n >= 256;
        }
        (len, q.offset_from_unsigned(dst))
    }
}
