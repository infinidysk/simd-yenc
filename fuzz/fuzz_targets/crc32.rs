#![no_main]

mod common;

use common::{AlignedTailBuf, chunk_plan, head_offset};
use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::crc32_kernels;

const CRC_LEAD: &[u8] = &[0x5A, 0xA5, 0xFF, 0x3D];

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        let expected = crc32fast::hash(data);
        for (name, func) in crc32_kernels() {
            assert_eq!(func(0, data), expected, "crc32 kernel {name} mismatch");
        }
        return;
    }

    let init = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let head = head_offset(data[4]);
    let n_splits = usize::from(data[5] & 0x0f);
    let rest = &data[6..];
    let (split_spec, payload) = rest.split_at(n_splits.min(rest.len()));
    let chunks = chunk_plan(payload.len(), split_spec);

    // Allocate exact-end aligned read-only buffers once and reuse across all CRC kernels.
    let aligned_buf = AlignedTailBuf::from_slice(head, payload, CRC_LEAD);
    let aligned_slice = aligned_buf.as_slice();
    let chunk_bufs: Vec<AlignedTailBuf> = if chunks.len() > 1 {
        let mut pos = 0usize;
        chunks
            .iter()
            .map(|&chunk_len| {
                let chunk_head = if head == 0 { 0 } else { (head + pos) & 0x3f };
                let buf = AlignedTailBuf::from_slice(
                    chunk_head,
                    &payload[pos..pos + chunk_len],
                    CRC_LEAD,
                );
                pos += chunk_len;
                buf
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut hasher = crc32fast::Hasher::new_with_initial(init);
    hasher.update(aligned_slice);
    let expected = hasher.finalize();

    for (name, func) in crc32_kernels() {
        let whole = func(init, aligned_slice);
        assert_eq!(
            whole,
            expected,
            "crc32 kernel {name} whole mismatch (head={head}, len={})",
            aligned_slice.len()
        );

        if !chunk_bufs.is_empty() {
            let mut running = init;
            for chunk_buf in &chunk_bufs {
                running = func(running, chunk_buf.as_slice());
            }
            assert_eq!(
                running, expected,
                "crc32 kernel {name} chunked({chunks:?}) mismatch (head={head})"
            );
        }
    }
});
