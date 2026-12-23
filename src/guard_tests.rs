//! Hardware `PROT_NONE` guard-page bounds tests for every SIMD/assembly kernel.
//!
//! Each test places input and output buffers directly against unreadable/unwritable
//! `PROT_NONE` pages on both ends using raw POSIX `mmap`/`mprotect`. A single 1-byte
//! over-read, under-read, over-write, or under-write triggers an immediate `SIGSEGV`/`SIGBUS`,
//! including inside inline assembly (`crc_fold`) and under Intel SDE in CI.

use core::ffi::{c_int, c_long, c_void};
use core::ptr;

use crate::{block, encode, scalar};

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;

#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(target_os = "linux")]
const MAP_ANON: c_int = 0x20;

#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
#[cfg(target_os = "linux")]
const SC_PAGESIZE: c_int = 30;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: c_long,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, length: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

fn page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let size = unsafe { sysconf(SC_PAGESIZE) };
    usize::try_from(size).expect("system page size must be positive")
}

/// A read/write region bracketed immediately before and after by `PROT_NONE` guard pages.
struct GuardedRegion {
    base: *mut u8,
    total_len: usize,
    page: usize,
    usable_len: usize,
}

impl GuardedRegion {
    fn new(min_bytes: usize) -> Self {
        let page = page_size();
        let data_pages = min_bytes.max(1).div_ceil(page);
        let usable_len = data_pages * page;
        let total_len = usable_len + 2 * page;
        // SAFETY: anonymous private mapping of `total_len` bytes.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                total_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(raw, usize::MAX as *mut c_void, "mmap failed");
        let base = raw.cast::<u8>();
        // SAFETY: leading and trailing pages are page-aligned inside the mapping.
        unsafe {
            assert_eq!(
                mprotect(base.cast(), page, PROT_NONE),
                0,
                "leading mprotect failed"
            );
            assert_eq!(
                mprotect(base.add(page + usable_len).cast(), page, PROT_NONE),
                0,
                "trailing mprotect failed"
            );
        }
        Self {
            base,
            total_len,
            page,
            usable_len,
        }
    }

    fn data_start(&self) -> *mut u8 {
        // SAFETY: `page` is the start of the writable region.
        unsafe { self.base.add(self.page) }
    }

    fn data_end(&self) -> *mut u8 {
        // SAFETY: `page + usable_len` is one past the end of the writable region.
        unsafe { self.base.add(self.page + self.usable_len) }
    }

    /// Places `bytes` starting `offset` bytes after the leading guard page.
    fn place_at_start(&mut self, offset: usize, bytes: &[u8]) -> &[u8] {
        assert!(offset + bytes.len() <= self.usable_len);
        // SAFETY: `offset + bytes.len() <= usable_len`, inside the writable region.
        unsafe {
            let dst = self.data_start().add(offset);
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            core::slice::from_raw_parts(dst, bytes.len())
        }
    }

    /// Places `bytes` so the last byte sits immediately before the trailing guard page.
    fn place_at_end(&mut self, bytes: &[u8]) -> &[u8] {
        assert!(bytes.len() <= self.usable_len);
        // SAFETY: `bytes.len() <= usable_len`, inside the writable region.
        unsafe {
            let dst = self.data_end().sub(bytes.len());
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            core::slice::from_raw_parts(dst, bytes.len())
        }
    }

    /// Returns a mutable slice of `len` bytes starting `offset` bytes after the leading guard page.
    fn mut_at_start(&mut self, offset: usize, len: usize) -> &mut [u8] {
        assert!(offset + len <= self.usable_len);
        // SAFETY: `offset + len <= usable_len`, inside the writable region.
        unsafe {
            let dst = self.data_start().add(offset);
            core::slice::from_raw_parts_mut(dst, len)
        }
    }

    /// Returns a mutable slice of `len` bytes ending immediately before the trailing guard page.
    fn mut_at_end(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.usable_len);
        // SAFETY: `len <= usable_len`, inside the writable region.
        unsafe {
            let dst = self.data_end().sub(len);
            core::slice::from_raw_parts_mut(dst, len)
        }
    }
}

impl Drop for GuardedRegion {
    fn drop(&mut self) {
        // SAFETY: `base` and `total_len` came from `mmap` in `Self::new`.
        let rc = unsafe { munmap(self.base.cast(), self.total_len) };
        assert_eq!(rc, 0, "munmap failed");
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next().to_le_bytes()[0]).collect()
    }
}

fn finish_encoded_tail(out: &mut Vec<u8>) {
    if let Some(&last @ (b' ' | b'\t')) = out.last() {
        let last_idx = out.len() - 1;
        out[last_idx] = b'=';
        out.push(last.wrapping_add(64));
    }
}

fn check_encode_guarded(
    name: &str,
    kernel: encode::Supported,
    width: u16,
    initial_col: usize,
    src_slice: &[u8],
    dst_slice: &mut [u8],
) {
    let line_size = usize::from(width);
    let mut col = initial_col;
    // SAFETY: `src_slice` is readable for `src_slice.len()`, `dst_slice` is writable for
    // `max_encoded_len(src_slice.len(), line_size)`, `line_size >= 12`, and `kernel` is supported.
    let written = unsafe {
        let (consumed, simd_written) = (kernel.kernel().encode)(
            line_size,
            &mut col,
            src_slice.as_ptr(),
            src_slice.len(),
            dst_slice.as_mut_ptr(),
        );
        assert!(
            consumed <= src_slice.len(),
            "{name} consumed {consumed} > len {}",
            src_slice.len()
        );
        let tail_written = encode::encode_scalar_tail(
            line_size,
            &mut col,
            &src_slice[consumed..],
            dst_slice.as_mut_ptr().add(simd_written),
        );
        simd_written + tail_written
    };
    assert!(
        written <= dst_slice.len(),
        "{name} wrote {written} > bound {}",
        dst_slice.len()
    );

    if initial_col == 0 {
        let mut got = dst_slice[..written].to_vec();
        finish_encoded_tail(&mut got);
        let expected = scalar::encode(src_slice, width);
        assert_eq!(
            got,
            expected,
            "{name} mismatch width={width} len={}",
            src_slice.len()
        );
    } else {
        let mut ref_col = initial_col;
        let mut ref_buf = vec![0u8; dst_slice.len()];
        // SAFETY: `ref_buf` has `max_encoded_len` bytes.
        let ref_written = unsafe {
            encode::encode_scalar_tail(line_size, &mut ref_col, src_slice, ref_buf.as_mut_ptr())
        };
        assert_eq!(
            (&dst_slice[..written], col),
            (&ref_buf[..ref_written], ref_col),
            "{name} mismatch width={width} initial_col={initial_col} len={}",
            src_slice.len()
        );
    }
}

#[test]
fn encode_kernels_respect_guard_pages() {
    let mut rng = Rng(0x600D_E4C0);
    let max_len = 8192;
    let max_bound = encode::max_encoded_len(max_len, 12);
    let mut src_guard = GuardedRegion::new(max_len + 64);
    let mut dst_guard = GuardedRegion::new(max_bound + 64);

    let random = rng.bytes(max_len);
    let all_esc = vec![0u8.wrapping_sub(42); max_len];
    let no_esc = vec![1u8; max_len];
    let all_spaces = vec![b' '.wrapping_sub(42); max_len];
    let all_dots = vec![b'.'.wrapping_sub(42); max_len];
    let profiles: [&[u8]; 5] = [&random, &all_esc, &no_esc, &all_spaces, &all_dots];

    for (name, kernel) in encode::available() {
        // Sweep every length `0..=300` with both `src` and `dst` flush against trailing guard pages.
        for len in 0..=300 {
            let data = &random[..len];
            for width in [12u16, 16, 64, 128] {
                let bound = encode::max_encoded_len(len, usize::from(width));
                let s = src_guard.place_at_end(data);
                let d = dst_guard.mut_at_end(bound);
                check_encode_guarded(name, kernel, width, 0, s, d);
            }
        }

        // Sweep head alignments `0..64` (offset 0 sits flush against the leading guard page).
        for offset in 0..64 {
            let data = &random[..320];
            let bound = encode::max_encoded_len(data.len(), 128);
            let s = src_guard.place_at_start(offset, data);
            let d = dst_guard.mut_at_start(offset, bound);
            check_encode_guarded(name, kernel, 128, 0, s, d);
        }

        // Test chunk boundaries, adversarial profiles, and non-zero resume columns.
        for profile in profiles {
            for &width in &[12u16, 16, 32, 63, 64, 65, 128, 255] {
                let line = usize::from(width);
                for &len in &[64, 128, 255, 256, 257, 512, 2047, 2048, 2049, 4096, 8192] {
                    let data = &profile[..len];
                    let bound = encode::max_encoded_len(len, line);
                    let s = src_guard.place_at_end(data);
                    let d = dst_guard.mut_at_end(bound);
                    check_encode_guarded(name, kernel, width, 0, s, d);
                }
                for &init_col in &[1, line - 2, line - 1, line, line + 1] {
                    let data = &profile[..513];
                    let bound = encode::max_encoded_len(data.len(), line);
                    let s = src_guard.place_at_end(data);
                    let d = dst_guard.mut_at_end(bound);
                    check_encode_guarded(name, kernel, width, init_col, s, d);
                }
            }
        }
    }
}

#[test]
fn decode_kernels_respect_guard_pages() {
    let mut rng = Rng(0x600D_DEC0);
    let raw_payload = rng.bytes(4096);
    let encoded = crate::encode(&raw_payload, 128);
    let all_esc = crate::encode(&vec![0u8.wrapping_sub(42); 2048], 128);
    let with_dots = [b"x\r\n..".repeat(256), b"\r\n=yend\r\n".to_vec()].concat();
    // Long escape-free prefix (> FIRST_WINDOW = 4096 B) so adaptive loops enter their sparse
    // paths (`plain_sparse_avx2`, `plain_sparse_vbmi2`, NEON `plain_blocks_sparse`) under
    // hardware `PROT_NONE` guard pages, followed by a short dense tail.
    let sparse_clean = [vec![b'A'; 8192], encoded[..256].to_vec()].concat();
    let max_len = encoded
        .len()
        .max(all_esc.len())
        .max(with_dots.len())
        .max(sparse_clean.len());

    let mut src_guard = GuardedRegion::new(max_len + 64);
    let mut dst_guard = GuardedRegion::new(max_len + 64);
    let lut = block::lut();

    for (name, supported) in block::available() {
        let k = supported.kernel();
        let k_lut = if k.table { lut } else { ptr::null() };

        // Sweep `blocks` and `plain_blocks` with `src`/`dst` flush-right.
        for wire in [&encoded, &all_esc, &with_dots, &sparse_clean] {
            for len in (block::BLOCK..=320).chain([512, 1024, 2048, wire.len()]) {
                let slice = &wire[..len.min(wire.len())];
                let s = src_guard.place_at_end(slice);
                let d = dst_guard.mut_at_end(slice.len());
                if slice.len() >= block::NEED {
                    // SAFETY: `s` is readable for `s.len()` and `d` is writable for `s.len()`.
                    let (consumed, written, _) =
                        unsafe { (k.blocks)(s.as_ptr(), s.len(), d.as_mut_ptr(), k_lut) };
                    assert!(consumed <= s.len(), "{name} blocks over-consumed");
                    assert!(written <= d.len(), "{name} blocks over-wrote");
                }
                // SAFETY: `s` is readable for `s.len()` and `d` is writable for `s.len()`.
                let (consumed, written, _) =
                    unsafe { (k.plain_blocks)(s.as_ptr(), s.len(), d.as_mut_ptr(), k_lut) };
                assert!(consumed <= s.len(), "{name} plain_blocks over-consumed");
                assert!(written <= d.len(), "{name} plain_blocks over-wrote");
            }
        }

        // Sweep head alignments `0..64` (offset 0 sits flush against the leading guard page).
        for offset in 0..64 {
            let slice = &encoded[..513];
            let s = src_guard.place_at_start(offset, slice);
            let d = dst_guard.mut_at_start(offset, slice.len());
            // SAFETY: `s` and `d` have `slice.len()` valid bytes.
            let (consumed, written, _) =
                unsafe { (k.blocks)(s.as_ptr(), s.len(), d.as_mut_ptr(), k_lut) };
            assert!(consumed <= s.len(), "{name} blocks head over-consumed");
            assert!(written <= d.len(), "{name} blocks head over-wrote");
            // SAFETY: `s` and `d` have `slice.len()` valid bytes.
            let (consumed, written, _) =
                unsafe { (k.plain_blocks)(s.as_ptr(), s.len(), d.as_mut_ptr(), k_lut) };
            assert!(
                consumed <= s.len(),
                "{name} plain_blocks head over-consumed"
            );
            assert!(written <= d.len(), "{name} plain_blocks head over-wrote");
        }

        // Sweep `tail` and `plain_tail` for every `skip` in `0..64` with 64-byte `window`
        // flush-left & flush-right and `dst` flush-right at exact `rest.max(16)`.
        for wire in [&encoded, &all_esc, &with_dots] {
            let window = &wire[..block::BLOCK];
            for skip in 0..block::BLOCK {
                let rest = block::BLOCK - skip;
                let dst_len = rest.max(16);
                let s_end = src_guard.place_at_end(window);
                let d_end = dst_guard.mut_at_end(dst_len);
                // SAFETY: `s_end` is 64 bytes, `d_end` is `rest.max(16)` bytes, `skip < 64`.
                let res = unsafe { (k.tail)(s_end.as_ptr(), skip, d_end.as_mut_ptr(), k_lut) };
                if let Some((written, _)) = res {
                    assert!(written <= rest, "{name} tail over-wrote at skip={skip}");
                }
                // SAFETY: `s_end` is 64 bytes, `d_end` is `rest.max(16)` bytes, `skip < 64`.
                let res =
                    unsafe { (k.plain_tail)(s_end.as_ptr(), skip, d_end.as_mut_ptr(), k_lut) };
                if let Some((written, _)) = res {
                    assert!(
                        written <= rest,
                        "{name} plain_tail over-wrote at skip={skip}"
                    );
                }
                let s_start = src_guard.place_at_start(0, window);
                let d_start = dst_guard.mut_at_start(0, dst_len);
                // SAFETY: `s_start` is 64 bytes, `d_start` is `rest.max(16)` bytes, `skip < 64`.
                let res = unsafe { (k.tail)(s_start.as_ptr(), skip, d_start.as_mut_ptr(), k_lut) };
                if let Some((written, _)) = res {
                    assert!(
                        written <= rest,
                        "{name} tail start over-wrote at skip={skip}"
                    );
                }
                // SAFETY: `s_start` is 64 bytes, `d_start` is `rest.max(16)` bytes, `skip < 64`.
                let res =
                    unsafe { (k.plain_tail)(s_start.as_ptr(), skip, d_start.as_mut_ptr(), k_lut) };
                if let Some((written, _)) = res {
                    assert!(
                        written <= rest,
                        "{name} plain_tail start over-wrote at skip={skip}"
                    );
                }
            }
        }

        // Sweep full `block::decode` for both `raw = false` and `raw = true` flush-right and
        // flush-left across lengths `0..=320`, sparse windows, head offsets `0..64`, and both
        // `LINE` and carried `ESC` initial states (covering `len == 64`, `used = 1`, `skip = 1`).
        for raw in [false, true] {
            for wire in [&encoded, &all_esc, &with_dots, &sparse_clean] {
                for len in (0..=320).chain([512, 1024, wire.len()]) {
                    let slice = &wire[..len.min(wire.len())];
                    let s = src_guard.place_at_end(slice);
                    let d = dst_guard.mut_at_end(slice.len());
                    let mut state = crate::DecoderState::default();
                    let written = block::decode(Some(supported), raw, s, d, &mut state);
                    assert!(
                        written <= d.len(),
                        "{name} decode(raw={raw}) over-wrote len={len}"
                    );
                }
                for len in [64, 65, 128, 129, 513, wire.len()] {
                    let slice = &wire[..len.min(wire.len())];
                    let s = src_guard.place_at_end(slice);
                    let d = dst_guard.mut_at_end(slice.len());
                    let mut state = crate::DecoderState(scalar::ESC);
                    let written = block::decode(Some(supported), raw, s, d, &mut state);
                    assert!(
                        written <= d.len(),
                        "{name} decode(raw={raw}, ESC) over-wrote len={len}"
                    );
                }
            }
            for init in [scalar::LINE, scalar::ESC] {
                for offset in 0..64 {
                    let slice = &all_esc[..513];
                    let s = src_guard.place_at_start(offset, slice);
                    let d = dst_guard.mut_at_start(offset, slice.len());
                    let mut state = crate::DecoderState(init);
                    let written = block::decode(Some(supported), raw, s, d, &mut state);
                    assert!(
                        written <= d.len(),
                        "{name} decode(raw={raw}, init={init}) head over-wrote offset={offset}"
                    );
                }
            }
        }
    }
}

#[test]
fn crc32_respects_guard_pages() {
    let mut rng = Rng(0x600D_C4C3);
    let max_len = 65_536;
    let payload = rng.bytes(max_len);
    let mut guard = GuardedRegion::new(max_len + 64);

    let reference = |data: &[u8]| {
        let mut h = crc32fast::Hasher::new();
        h.update(data);
        h.finalize()
    };

    #[cfg(target_arch = "aarch64")]
    let extra = crate::crc_chain::available();
    #[cfg(target_arch = "x86_64")]
    let extra = crate::crc_fold::available();

    for (name, crc_fn) in [("default", crate::crc32 as crate::CrcFn)]
        .into_iter()
        .chain(extra)
    {
        // Sweep every length `0..=512` plus large buffers flush against the trailing guard page.
        for len in (0..=512).chain([1024, 2047, 2048, 2049, 4096, 4097, 16_384, max_len]) {
            let slice = guard.place_at_end(&payload[..len]);
            assert_eq!(crc_fn(0, slice), reference(slice), "{name} end len={len}");
        }

        // Sweep head alignments `0..64` (offset 0 sits flush against the leading guard page).
        for offset in 0..64 {
            for len in [0, 1, 15, 16, 31, 32, 63, 64, 65, 128, 255, 256, 513, 4096] {
                let slice = guard.place_at_start(offset, &payload[..len]);
                assert_eq!(
                    crc_fn(0, slice),
                    reference(slice),
                    "{name} start offset={offset} len={len}"
                );
            }
        }
    }
}
