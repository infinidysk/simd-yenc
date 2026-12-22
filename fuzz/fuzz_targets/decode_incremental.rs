#![no_main]

mod common;

use common::{AlignedTailBuf, chunk_plan, head_offset};
use libfuzzer_sys::fuzz_target;
use simd_yenc::fuzz_hooks::{DecodeKernel, decode_incremental_with, decode_kernels, decode_with};
use simd_yenc::{DecodeEnd, DecoderState, decode};

const BLOCK: usize = 64;
const PREFIX: &[u8] = b"prefix!";
// Right-aligned before `src[0]` when `head > 0`, so an under-read into lead padding sees
// `\r\n=` and trips differential checks against scalar.
const DECODE_LEAD: &[u8] = b"\r\n=";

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

/// Runs `decode_incremental_with` on a pre-allocated exact-end aligned buffer.
fn run_whole(
    kernel: Option<DecodeKernel>,
    src: &[u8],
    init: DecoderState,
    cap_mode: u8,
) -> (Vec<u8>, usize, DecodeEnd, DecoderState) {
    let prefix = dst_prefix(cap_mode);
    let mut state = init;
    let mut out = Vec::new();
    let mut step_buf = Vec::new();
    let mut pos = 0usize;

    // Exercise 0 spare capacity at start without writing past capacity.
    let (used0, end0) = decode_incremental_with(kernel, src, &mut out, &mut state);
    assert_eq!(used0, 0);
    assert_eq!(end0, DecodeEnd::None);
    assert_eq!(state, init);

    loop {
        let rem = src.len() - pos;
        let cap = step_capacity(cap_mode, rem);
        let needed_cap = prepare_step_buf(&mut step_buf, prefix, cap);
        let tail = &src[pos..];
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
        if end != DecodeEnd::None || pos >= src.len() {
            return (out, pos, end, state);
        }
        assert!(used > 0, "kernel stalled with spare capacity");
    }
}

fn run_chunked(
    kernel: Option<DecodeKernel>,
    chunk_bufs: &[AlignedTailBuf],
    init: DecoderState,
    cap_mode: u8,
) -> (Vec<u8>, usize, DecodeEnd, DecoderState) {
    let prefix = dst_prefix(cap_mode);
    let mut state = init;
    let mut out = Vec::new();
    let mut step_buf = Vec::new();
    let mut pos = 0usize;

    for chunk_buf in chunk_bufs {
        let chunk = chunk_buf.as_slice();
        let mut off = 0usize;
        while off < chunk.len() {
            let rem = chunk.len() - off;
            let cap = step_capacity(cap_mode, rem);
            let needed_cap = prepare_step_buf(&mut step_buf, prefix, cap);
            let sub = &chunk[off..];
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
    if data.len() < 4 {
        let mut out = Vec::with_capacity(data.len());
        let mut state = DecoderState::default();
        let _ = simd_yenc::decode_incremental(data, &mut out, &mut state);
        return;
    }

    let head = head_offset(data[0]);
    let cap_mode = data[1];
    let init = initial_state(data[2]);
    let n_splits = usize::from(data[3] & 0x0f);
    let rest = &data[4..];
    let (split_spec, payload) = rest.split_at(n_splits.min(rest.len()));
    let chunks = chunk_plan(payload.len(), split_spec);

    // Allocate exact-end aligned read-only buffers once and reuse across scalar, SIMD kernels,
    // and public dispatchers so ASan checks bounds without redundant per-kernel copies.
    let exact_src = AlignedTailBuf::from_slice(head, payload, DECODE_LEAD);
    let src = exact_src.as_slice();
    let chunk_bufs: Vec<AlignedTailBuf> = if chunks.len() > 1 {
        let mut pos = 0usize;
        chunks
            .iter()
            .map(|&chunk_len| {
                let chunk_head = if head == 0 { 0 } else { (head + pos) & 0x3f };
                let buf = AlignedTailBuf::from_slice(
                    chunk_head,
                    &payload[pos..pos + chunk_len],
                    DECODE_LEAD,
                );
                pos += chunk_len;
                buf
            })
            .collect()
    } else {
        Vec::new()
    };

    let scalar_whole = run_whole(None, src, init, cap_mode);
    if !chunk_bufs.is_empty() {
        let scalar_chunked = run_chunked(None, &chunk_bufs, init, cap_mode);
        assert_eq!(
            scalar_whole, scalar_chunked,
            "scalar whole vs chunked({chunks:?}) diverged"
        );
    }

    // `block::decode_incremental` caps input to spare output capacity and delegates
    // calls below `BLOCK` bytes straight to scalar, so per-kernel passes would only
    // repeat scalar work when every step is smaller than `BLOCK`.
    let max_chunk = chunks.iter().copied().max().unwrap_or(0);
    if payload.len() >= BLOCK && step_capacity(cap_mode, payload.len()) >= BLOCK {
        for (name, kernel) in decode_kernels() {
            let simd_whole = run_whole(Some(kernel), src, init, cap_mode);
            assert_eq!(
                simd_whole, scalar_whole,
                "kernel {name} whole diverged from scalar (head={head})"
            );
            if !chunk_bufs.is_empty() && max_chunk >= BLOCK {
                let simd_chunked = run_chunked(Some(kernel), &chunk_bufs, init, cap_mode);
                assert_eq!(
                    simd_chunked, scalar_whole,
                    "kernel {name} chunked({chunks:?}) diverged from scalar (head={head})"
                );
            }
        }
    }

    // Exercise public decode_incremental dispatcher on the same exact-end aligned allocation.
    let mut pub_out = Vec::with_capacity(src.len());
    let mut pub_state = init;
    let (pub_used, pub_end) = simd_yenc::decode_incremental(src, &mut pub_out, &mut pub_state);
    assert_eq!((pub_out, pub_used, pub_end, pub_state), scalar_whole);

    // Exercise `decode(false, ...)` and `decode(true, ...)` across scalar, every SIMD
    // kernel, and the public dispatcher on exact-end aligned buffers.
    for raw in [false, true] {
        let mut scalar_buf = vec![0u8; src.len()];
        let mut scalar_state = init;
        let n_scalar = decode_with(None, raw, src, &mut scalar_buf, &mut scalar_state);
        scalar_buf.truncate(n_scalar);

        let mut pub_buf = vec![0u8; src.len()];
        let mut pub_decode_state = init;
        let n_pub = decode(raw, src, &mut pub_buf, &mut pub_decode_state);
        pub_buf.truncate(n_pub);
        assert_eq!(
            (&pub_buf, pub_decode_state),
            (&scalar_buf, scalar_state),
            "public decode(raw={raw}) diverged from scalar"
        );

        let mut scalar_chunked = Vec::new();
        let mut scalar_chunk_state = init;
        if !chunk_bufs.is_empty() {
            scalar_chunked.resize(src.len(), 0);
            let mut written = 0usize;
            for chunk_buf in &chunk_bufs {
                let chunk = chunk_buf.as_slice();
                let n = decode_with(
                    None,
                    raw,
                    chunk,
                    &mut scalar_chunked[written..written + chunk.len()],
                    &mut scalar_chunk_state,
                );
                written += n;
            }
            scalar_chunked.truncate(written);
            // `raw = true` is excluded from whole-vs-chunked equality because of the
            // documented `carried_cr_only` rapidyenc quirk (a 1- or 2-byte `\r`/`\r\n` chunk
            // after `ESC` returns 0).
            if !raw {
                assert_eq!(
                    (&scalar_chunked, scalar_chunk_state),
                    (&scalar_buf, scalar_state),
                    "scalar decode(raw=false) whole vs chunked diverged"
                );
            }
        }

        // For `raw = false`, cross-check against 1-byte calls (which bypass the 8-byte SWAR
        // loop) so the scalar SWAR implementation is independently verified during fuzzing.
        if !raw {
            let mut byte_buf = Vec::with_capacity(src.len());
            let mut byte_state = init;
            for &b in src {
                let mut one = [0u8; 1];
                let n = decode_with(None, false, &[b], &mut one, &mut byte_state);
                byte_buf.extend_from_slice(&one[..n]);
            }
            assert_eq!(
                (&scalar_buf, scalar_state),
                (&byte_buf, byte_state),
                "scalar SWAR decode(raw=false) diverged from byte-at-a-time oracle"
            );
        }

        if payload.len() >= BLOCK {
            for (name, kernel) in decode_kernels() {
                let mut simd_buf = vec![0u8; src.len()];
                let mut simd_state = init;
                let n_simd = decode_with(Some(kernel), raw, src, &mut simd_buf, &mut simd_state);
                simd_buf.truncate(n_simd);
                assert_eq!(
                    (&simd_buf, simd_state),
                    (&scalar_buf, scalar_state),
                    "kernel {name} decode(raw={raw}) whole diverged from scalar (head={head})"
                );

                if !chunk_bufs.is_empty() && max_chunk >= BLOCK {
                    let mut simd_chunked = vec![0u8; src.len()];
                    let mut simd_chunk_state = init;
                    let mut written = 0usize;
                    for chunk_buf in &chunk_bufs {
                        let chunk = chunk_buf.as_slice();
                        let n = decode_with(
                            Some(kernel),
                            raw,
                            chunk,
                            &mut simd_chunked[written..written + chunk.len()],
                            &mut simd_chunk_state,
                        );
                        written += n;
                    }
                    simd_chunked.truncate(written);
                    assert_eq!(
                        (&simd_chunked, simd_chunk_state),
                        (&scalar_chunked, scalar_chunk_state),
                        "kernel {name} decode(raw={raw}) chunked diverged from scalar (head={head})"
                    );
                }
            }
        }
    }
});
