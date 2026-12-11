#![no_main]

use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::{encode_into_with, encode_kernels};
use simd_yenc::{DecodeEnd, DecoderState, crc32, decode, decode_incremental, encode, encode_into};

const INTERESTING_LINE_SIZES: &[u16] = &[0, 1, 4, 11, 12, 15, 16, 31, 32, 63, 64, 65, 128, 256];

fn pick_line_size(lo: u8, hi: u8) -> u16 {
    if hi & 1 == 0 {
        INTERESTING_LINE_SIZES[usize::from(lo) % INTERESTING_LINE_SIZES.len()]
    } else {
        u16::from_le_bytes([lo, hi >> 1])
    }
}

fn dot_stuff(encoded: &[u8]) -> Vec<u8> {
    let mut wire = Vec::with_capacity(encoded.len() + 32);
    let mut line_start = true;
    for &byte in encoded {
        if line_start && byte == b'.' {
            wire.push(b'.');
        }
        wire.push(byte);
        line_start = byte == b'\n';
    }
    wire.extend_from_slice(b"\r\n=yend\r\n");
    wire
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 {
        let encoded = encode(data, 128);
        let mut decoded = vec![0u8; encoded.len()];
        let n = decode(false, &encoded, &mut decoded, &mut DecoderState::default());
        assert_eq!(&decoded[..n], data);
        return;
    }

    let line_size = pick_line_size(data[0], data[1]);
    let prefix_len = usize::from(data[2] & 0x3f);
    let pre_cap_slack = usize::from((data[2] >> 6) * 64);
    let payload = &data[3..];
    let exact_src: Box<[u8]> = payload.into();
    let prefix = vec![0xA5u8; prefix_len];

    // Scalar reference via `encode_into_with(None, ...)`.
    let mut scalar_out = prefix.clone();
    encode_into_with(None, &exact_src, line_size, &mut scalar_out);
    assert_eq!(&scalar_out[..prefix_len], prefix.as_slice());

    // Every SIMD encoder kernel must match scalar byte-for-byte, both fresh and with
    // pre-reserved tight/non-empty buffers.
    for (name, kernel) in encode_kernels() {
        let mut fresh = prefix.clone();
        encode_into_with(Some(kernel), &exact_src, line_size, &mut fresh);
        assert_eq!(
            fresh, scalar_out,
            "encode kernel {name} diverged from scalar (line_size={line_size})"
        );

        let exact_cap = scalar_out.len().saturating_add(pre_cap_slack);
        let mut pre = Vec::with_capacity(exact_cap);
        pre.extend_from_slice(&prefix);
        encode_into_with(Some(kernel), &exact_src, line_size, &mut pre);
        assert_eq!(
            pre, scalar_out,
            "encode kernel {name} pre-reserved diverged (line_size={line_size})"
        );
    }

    // Public `encode` / `encode_into` dispatchers must match scalar.
    let pub_encoded = encode(&exact_src, line_size);
    assert_eq!(pub_encoded.as_slice(), &scalar_out[prefix_len..]);
    let mut pub_into = prefix.clone();
    encode_into(&exact_src, line_size, &mut pub_into);
    assert_eq!(pub_into, scalar_out);

    // Round-trip via scalar `decode(false, ...)`.
    let mut decoded = vec![0u8; pub_encoded.len()];
    let n = decode(
        false,
        &pub_encoded,
        &mut decoded,
        &mut DecoderState::default(),
    );
    assert_eq!(&decoded[..n], exact_src.as_ref());

    // Round-trip via SIMD `decode_incremental` over dot-stuffed wire framing + CRC check.
    let wire: Box<[u8]> = dot_stuff(&pub_encoded).into();
    let mut inc_out = Vec::with_capacity(wire.len());
    let mut state = DecoderState::default();
    let (used, end) = decode_incremental(&wire, &mut inc_out, &mut state);
    assert_eq!(end, DecodeEnd::Control);
    assert_eq!(&wire[used..], b"end\r\n");
    assert_eq!(inc_out.as_slice(), exact_src.as_ref());
    assert_eq!(crc32(0, &inc_out), crc32fast::hash(&exact_src));
});
