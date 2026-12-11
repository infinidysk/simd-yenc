#![no_main]

use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::crc32_kernels;

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        let expected = crc32fast::hash(data);
        for (name, func) in crc32_kernels() {
            assert_eq!(func(0, data), expected, "crc32 kernel {name} mismatch");
        }
        return;
    }

    let init = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let align_offset = usize::from(data[4] & 0x0f);
    let split_size = usize::from(data[5]).max(1);
    let payload = &data[6..];

    // Place the end of the slice flush against the ASan redzone while varying start alignment.
    let mut backing = vec![0x5Au8; align_offset + payload.len()].into_boxed_slice();
    backing[align_offset..].copy_from_slice(payload);
    let aligned_slice = &backing[align_offset..];

    let mut hasher = crc32fast::Hasher::new_with_initial(init);
    hasher.update(aligned_slice);
    let expected = hasher.finalize();

    for (name, func) in crc32_kernels() {
        let whole = func(init, aligned_slice);
        assert_eq!(
            whole,
            expected,
            "crc32 kernel {name} whole mismatch (align={align_offset}, len={})",
            aligned_slice.len()
        );

        let mut running = init;
        for chunk in aligned_slice.chunks(split_size) {
            running = func(running, chunk);
        }
        assert_eq!(
            running, expected,
            "crc32 kernel {name} chunked({split_size}) mismatch"
        );
    }
});
