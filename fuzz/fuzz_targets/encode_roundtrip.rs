#![no_main]

mod common;

use common::{AlignedTailBuf, head_offset};
use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::{encode_into_with, encode_kernels};
use simd_yenc::{DecodeEnd, DecoderState, crc32, decode, decode_incremental, encode, encode_into};

// Raw bytes that map (+42 mod 256) to always-escaped wire bytes (NUL, LF, CR, '=').
const ENCODE_LEAD: &[u8] = &[0xD6, 0xE0, 0xE3, 0x13];
const DECODE_LEAD: &[u8] = b"\r\n=";

const INTERESTING_LINE_SIZES: &[u16] = &[
    0,
    1,
    4,
    11,
    12,
    15,
    16,
    31,
    32,
    63,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    u16::MAX,
];

fn pick_line_size(lo: u8, hi: u8, raw: bool) -> u16 {
    if !raw {
        INTERESTING_LINE_SIZES[usize::from(lo) % INTERESTING_LINE_SIZES.len()]
    } else {
        u16::from_le_bytes([lo, hi])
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

fn pre_reserved_capacity(
    mode: u8,
    prefix_len: usize,
    payload_len: usize,
    exact_len: usize,
) -> usize {
    match mode & 3 {
        // Exact fit: verifies no unnecessary reallocation on exact-sized buffers.
        0 => exact_len,
        // Tight buffer (1:1 payload len): exercises geometric chunking, non-zero carry columns,
        // growth, and `encode_scalar_push`.
        1 => prefix_len.saturating_add(payload_len),
        // Close-fitting buffer: exercises `encode_scalar_push` without doubling when it fits.
        2 => prefix_len.saturating_add(payload_len).saturating_add(32),
        // Roomy buffer with 64 bytes of slack.
        _ => exact_len.saturating_add(64),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        let encoded = encode(data, 128);
        let mut decoded = vec![0u8; encoded.len()];
        let n = decode(false, &encoded, &mut decoded, &mut DecoderState::default());
        assert_eq!(&decoded[..n], data);
        return;
    }

    let head = head_offset(data[2]);
    let raw_line_size = data[2] & 0x40 != 0;
    let line_size = pick_line_size(data[0], data[1], raw_line_size);
    let prefix_len = usize::from(data[3] & 0x3f);
    let pre_cap_mode = data[3] >> 6;
    let payload = &data[4..];
    let exact_src = AlignedTailBuf::from_slice(head, payload, ENCODE_LEAD);
    let src = exact_src.as_slice();
    let prefix = vec![0xA5u8; prefix_len];

    // Scalar reference via `encode_into_with(None, ...)`.
    let mut scalar_out = prefix.clone();
    encode_into_with(None, src, line_size, &mut scalar_out);
    assert_eq!(&scalar_out[..prefix_len], prefix.as_slice());

    let pre_cap = pre_reserved_capacity(pre_cap_mode, prefix_len, src.len(), scalar_out.len());

    // Every SIMD encoder kernel must match scalar byte-for-byte, both fresh and with
    // exact/tight/roomy pre-reserved non-empty buffers.
    for (name, kernel) in encode_kernels() {
        let mut fresh = prefix.clone();
        encode_into_with(Some(kernel), src, line_size, &mut fresh);
        assert_eq!(
            fresh, scalar_out,
            "encode kernel {name} diverged from scalar (line_size={line_size}, head={head})"
        );

        let mut pre = Vec::with_capacity(pre_cap);
        pre.extend_from_slice(&prefix);
        let cap_before = pre.capacity();
        encode_into_with(Some(kernel), src, line_size, &mut pre);
        assert_eq!(
            pre, scalar_out,
            "encode kernel {name} pre-reserved(mode={pre_cap_mode}) diverged (line_size={line_size}, head={head})"
        );
        if cap_before >= scalar_out.len() {
            assert_eq!(
                pre.capacity(),
                cap_before,
                "encode kernel {name} reallocated a buffer that already fit (mode={pre_cap_mode}, line_size={line_size})"
            );
        }
    }

    // Public `encode` / `encode_into` dispatchers must match scalar.
    let pub_encoded = encode(src, line_size);
    assert_eq!(pub_encoded.as_slice(), &scalar_out[prefix_len..]);
    let mut pub_into = prefix.clone();
    encode_into(src, line_size, &mut pub_into);
    assert_eq!(pub_into, scalar_out);

    // Round-trip via scalar `decode(false, ...)`.
    let mut decoded = vec![0u8; pub_encoded.len()];
    let n = decode(
        false,
        &pub_encoded,
        &mut decoded,
        &mut DecoderState::default(),
    );
    assert_eq!(&decoded[..n], src);

    // Round-trip via SIMD `decode_incremental` over dot-stuffed wire framing + CRC check.
    let wire_vec = dot_stuff(&pub_encoded);
    let wire_head = if head == 0 { 0 } else { (head + 7) & 0x3f };
    let wire = AlignedTailBuf::from_slice(wire_head, &wire_vec, DECODE_LEAD);
    let wire_slice = wire.as_slice();
    let mut inc_out = Vec::with_capacity(wire_slice.len());
    let mut state = DecoderState::default();
    let (used, end) = decode_incremental(wire_slice, &mut inc_out, &mut state);
    assert_eq!(end, DecodeEnd::Control);
    assert_eq!(&wire_slice[used..], b"end\r\n");
    assert_eq!(inc_out.as_slice(), src);
    assert_eq!(crc32(0, &inc_out), crc32fast::hash(src));
});
