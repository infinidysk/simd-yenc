#![no_main]

use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::{DecodeKernel, decode_incremental_with, decode_kernels};
use simd_yenc::{DecodeEnd, DecoderState, decode};

const BLOCK: usize = 64;
const PREFIX: &[u8] = b"prefix!";

const INIT_PREFIXES: &[&[u8]] = &[
    b"", b"=", b"\r", b"\n", b"\r\n", b"\r\n.", b"\r\n=", b"\r\n.\r", b"a", b"a=", b"a\r",
    b"a\r\n", b"a\r\n.", b"a\r\n=",
];

fn initial_state(selector: u8) -> DecoderState {
    let prefix = INIT_PREFIXES[usize::from(selector) % INIT_PREFIXES.len()];
    let mut state = DecoderState::default();
    if !prefix.is_empty() {
        let mut scratch = Vec::with_capacity(prefix.len() + 16);
        let _ = decode_incremental_with(None, prefix, &mut scratch, &mut state);
    }
    state
}

fn step_capacity(mode: u8, remaining: usize) -> usize {
    match mode % 10 {
        0 => 1,
        1 => 7,
        2 => 16,
        3 => 63,
        4 => 64,
        5 => 65,
        6 => 128,
        7 => remaining.max(1),
        8 => remaining.saturating_add(1),
        _ => remaining.saturating_add(64),
    }
}

fn dst_prefix(mode: u8) -> &'static [u8] {
    let len = usize::from(mode / 10) % (PREFIX.len() + 1);
    &PREFIX[..len]
}

fn prepare_step_buf(step_buf: &mut Vec<u8>, prefix: &[u8], cap: usize) -> usize {
    let needed_cap = prefix.len().saturating_add(cap);
    if step_buf.capacity() != needed_cap {
        *step_buf = Vec::with_capacity(needed_cap);
        step_buf.extend_from_slice(prefix);
    } else {
        step_buf.truncate(prefix.len());
    }
    needed_cap
}

/// Runs `decode_incremental_with` on exact-size heap allocations so ASan catches
/// any SIMD over-read or over-write past `src` or `dst.capacity()`.
fn run_whole(
    kernel: Option<DecodeKernel>,
    payload: &[u8],
    init: DecoderState,
    cap_mode: u8,
) -> (Vec<u8>, usize, DecodeEnd, DecoderState) {
    let exact_src: Box<[u8]> = payload.into();
    let prefix = dst_prefix(cap_mode);
    let mut state = init;
    let mut out = Vec::new();
    let mut step_buf = Vec::new();
    let mut pos = 0usize;

    // Exercise 0 spare capacity at start without writing past capacity.
    let (used0, end0) = decode_incremental_with(kernel, &exact_src, &mut out, &mut state);
    assert_eq!(used0, 0);
    assert_eq!(end0, DecodeEnd::None);
    assert_eq!(state, init);

    loop {
        let rem = exact_src.len() - pos;
        let cap = step_capacity(cap_mode, rem);
        let needed_cap = prepare_step_buf(&mut step_buf, prefix, cap);
        let tail = &exact_src[pos..];
        let (used, end) = decode_incremental_with(kernel, tail, &mut step_buf, &mut state);
        assert_eq!(step_buf.capacity(), needed_cap, "kernel reallocated dst");
        assert_eq!(
            &step_buf[..prefix.len()],
            prefix,
            "kernel clobbered dst prefix"
        );
        assert!(used <= tail.len(), "kernel consumed past src len");
        out.extend_from_slice(&step_buf[prefix.len()..]);
        pos += used;
        if end != DecodeEnd::None || pos >= exact_src.len() {
            return (out, pos, end, state);
        }
        assert!(used > 0, "kernel stalled with spare capacity");
    }
}

fn run_chunked(
    kernel: Option<DecodeKernel>,
    payload: &[u8],
    chunk_size: usize,
    init: DecoderState,
    cap_mode: u8,
) -> (Vec<u8>, usize, DecodeEnd, DecoderState) {
    let prefix = dst_prefix(cap_mode);
    let mut state = init;
    let mut out = Vec::new();
    let mut step_buf = Vec::new();
    let mut exact_chunk = Vec::new();
    let mut pos = 0usize;

    while pos < payload.len() {
        let slice_end = pos.saturating_add(chunk_size).min(payload.len());
        let chunk_len = slice_end - pos;
        if exact_chunk.capacity() != chunk_len {
            exact_chunk = Vec::with_capacity(chunk_len);
        }
        exact_chunk.clear();
        exact_chunk.extend_from_slice(&payload[pos..slice_end]);

        let mut off = 0usize;
        while off < exact_chunk.len() {
            let rem = exact_chunk.len() - off;
            let cap = step_capacity(cap_mode, rem);
            let needed_cap = prepare_step_buf(&mut step_buf, prefix, cap);
            let sub = &exact_chunk[off..];
            let (used, end) = decode_incremental_with(kernel, sub, &mut step_buf, &mut state);
            assert_eq!(step_buf.capacity(), needed_cap, "kernel reallocated dst");
            assert_eq!(
                &step_buf[..prefix.len()],
                prefix,
                "kernel clobbered dst prefix"
            );
            assert!(used <= sub.len(), "kernel consumed past chunk len");
            out.extend_from_slice(&step_buf[prefix.len()..]);
            off += used;
            pos += used;
            if end != DecodeEnd::None {
                return (out, pos, end, state);
            }
            assert!(used > 0, "kernel stalled with spare capacity");
        }
    }
    (out, pos, DecodeEnd::None, state)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 3 {
        let mut out = Vec::with_capacity(data.len());
        let mut state = DecoderState::default();
        let _ = simd_yenc::decode_incremental(data, &mut out, &mut state);
        return;
    }

    let chunk_size = usize::from(data[0]).max(1);
    let cap_mode = data[1];
    let init = initial_state(data[2]);
    let payload = &data[3..];

    let scalar_whole = run_whole(None, payload, init, cap_mode);
    let scalar_chunked = run_chunked(None, payload, chunk_size, init, cap_mode);
    assert_eq!(
        scalar_whole, scalar_chunked,
        "scalar whole vs chunked({chunk_size}) diverged"
    );

    // `block::decode_incremental` caps input to spare output capacity and delegates
    // calls below `BLOCK` bytes straight to scalar, so per-kernel passes would only
    // repeat scalar work when every step is smaller than `BLOCK`.
    if step_capacity(cap_mode, payload.len()) >= BLOCK {
        for (name, kernel) in decode_kernels() {
            let simd_whole = run_whole(Some(kernel), payload, init, cap_mode);
            assert_eq!(
                simd_whole, scalar_whole,
                "kernel {name} whole diverged from scalar"
            );
            if chunk_size >= BLOCK {
                let simd_chunked = run_chunked(Some(kernel), payload, chunk_size, init, cap_mode);
                assert_eq!(
                    simd_chunked, scalar_whole,
                    "kernel {name} chunked({chunk_size}) diverged from scalar"
                );
            }
        }
    }

    // Exercise public decode_incremental dispatcher on exact-size allocation.
    let exact_src: Box<[u8]> = payload.into();
    let mut pub_out = Vec::with_capacity(exact_src.len());
    let mut pub_state = init;
    let (pub_used, pub_end) =
        simd_yenc::decode_incremental(&exact_src, &mut pub_out, &mut pub_state);
    assert_eq!((pub_out, pub_used, pub_end, pub_state), scalar_whole);

    // Exercise scalar `decode(false, ...)` whole vs chunked and `decode(true, ...)` whole.
    let mut plain_whole = vec![0u8; exact_src.len()];
    let mut plain_state = init;
    let n_whole = decode(false, &exact_src, &mut plain_whole, &mut plain_state);
    plain_whole.truncate(n_whole);

    let mut plain_chunked = vec![0u8; exact_src.len()];
    let mut chunk_state = init;
    let mut written = 0usize;
    for chunk in exact_src.chunks(chunk_size) {
        let n = decode(
            false,
            chunk,
            &mut plain_chunked[written..],
            &mut chunk_state,
        );
        written += n;
    }
    plain_chunked.truncate(written);
    assert_eq!(plain_whole, plain_chunked);
    assert_eq!(plain_state, chunk_state);

    let mut raw_buf = vec![0u8; exact_src.len()];
    let mut raw_state = init;
    let _ = decode(true, &exact_src, &mut raw_buf, &mut raw_state);
});
