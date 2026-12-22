//! Shared fuzz-target helpers for 64-byte-aligned head-misalignment buffers and variable chunking.

use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;

const ALIGN: usize = 64;

#[repr(align(64))]
struct Align64;

/// Decodes a fuzz-provided head-alignment selector.
///
/// Half of all inputs get `0` so byte `0` sits immediately after the leading ASan redzone;
/// the other half span `0..64` to exercise every offset within a 64-byte cache line.
pub fn head_offset(raw: u8) -> usize {
    if raw & 0x80 == 0 {
        0
    } else {
        usize::from(raw & 0x3f)
    }
}

/// Heap allocation aligned to 64 bytes whose exposed slice starts `head` bytes past that
/// boundary (`0..64`) and ends flush against the allocation's end.
///
/// For non-empty allocations (`head + data.len() > 0`), under AddressSanitizer any read past
/// `len` hits the trailing redzone, and at `head == 0` any read before byte `0` hits the
/// leading redzone. When `head > 0`, the lead padding ends with `lead` so under-reads into
/// the padding observe hostile bytes rather than benign filler. When `head == 0` and `data`
/// is empty, no heap allocation is made (a 64-byte-aligned dangling pointer is returned, so
/// there is no ASan redzone around the zero-length slice).
pub struct AlignedTailBuf {
    ptr: NonNull<u8>,
    layout: Layout,
    head: usize,
    len: usize,
}

impl AlignedTailBuf {
    pub fn from_slice(head: usize, data: &[u8], lead: &[u8]) -> Self {
        let head = head & (ALIGN - 1);
        let size = head
            .checked_add(data.len())
            .expect("fuzz input length cannot overflow usize");
        if size == 0 {
            return Self {
                ptr: NonNull::<Align64>::dangling().cast(),
                layout: Layout::from_size_align(0, ALIGN).expect("zero-size aligned layout"),
                head: 0,
                len: 0,
            };
        }
        let layout = Layout::from_size_align(size, ALIGN)
            .expect("64-byte aligned layout fits in isize::MAX");
        // SAFETY: `size > 0`, so `layout` has non-zero size.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        // SAFETY: `ptr` is valid for `size = head + data.len()` bytes.
        unsafe {
            if head > 0 {
                let lead = if lead.is_empty() { b"=" } else { lead };
                // Right-align `lead` against `head` so byte `-1` is always `lead[lead.len() - 1]`.
                for i in 0..head {
                    let from_end = head - i;
                    let idx = lead.len() - 1 - ((from_end - 1) % lead.len());
                    ptr.as_ptr().add(i).write(lead[idx]);
                }
            }
            if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr().add(head), data.len());
            }
        }
        Self {
            ptr,
            layout,
            head,
            len: data.len(),
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr + head` is valid and initialized for `self.len` bytes (or `len == 0`
        // with a dangling non-null aligned pointer).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(self.head), self.len) }
    }
}

impl Drop for AlignedTailBuf {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: `ptr` was allocated by `alloc(self.layout)` in `from_slice`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

/// Decodes a fuzz-provided list of chunk specification bytes into chunk lengths summing to `total`.
///
/// Encoding per byte:
/// - `0` consumes the remainder as one final chunk.
/// - `1..=191` selects that exact chunk length (covering every small block/tail boundary).
/// - `192..=255` selects `(byte - 191) * 128` bytes (`128..=8192`), allowing chunked calls to
///   cross multi-kilobyte adaptive thresholds without spending thousands of tiny calls.
#[allow(dead_code)] // Shared across fuzz targets; `encode_roundtrip` does not chunk input.
pub fn chunk_plan(total: usize, spec: &[u8]) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(spec.len() + 1);
    let mut left = total;
    for &raw in spec {
        if left == 0 {
            break;
        }
        let step = match raw {
            0 => left,
            1..=191 => usize::from(raw),
            192..=255 => (usize::from(raw) - 191) * 128,
        };
        let take = step.min(left);
        out.push(take);
        left -= take;
    }
    if left > 0 {
        out.push(left);
    }
    out
}
