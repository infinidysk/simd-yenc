//! Keeps the codec equal to rapidyenc.
//!
//! Two independent checks. Every decode call of every kernel is compared with the scalar
//! decoder on the same input. And the calls of the fixed sections are folded into digests:
//! the constants were recorded while rapidyenc was linked and every call was compared with
//! it, so they keep its results as the reference.

use crate::block::{self, Supported};
use crate::{DecodeEnd, DecoderState, encode, scalar};

/// `SplitMix64`: deterministic test data without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
    }

    fn byte(&mut self) -> u8 {
        self.next().to_le_bytes()[0]
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.byte()).collect()
    }
}

/// FNV-1a.
fn fold(digest: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *digest = (*digest ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
}

/// yEnc lines from an encoder that does not escape a leading `.`, as many posters do.
fn encode_keeping_dots(src: &[u8], width: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut column = 0;
    for (index, &byte) in src.iter().enumerate() {
        if column >= width {
            out.extend_from_slice(b"\r\n");
            column = 0;
        }
        let wire = byte.wrapping_add(42);
        let edge = column == 0 || column + 1 == width || index + 1 == src.len();
        if matches!(wire, 0 | b'\r' | b'\n' | b'=') || (matches!(wire, b' ' | b'\t') && edge) {
            out.extend_from_slice(&[b'=', wire.wrapping_add(64)]);
            column += 2;
        } else {
            out.push(wire);
            column += 1;
        }
    }
    out
}

/// The NNTP wire form: dot-stuffed lines, then `=yend` and the terminator.
fn wire_body(encoded: &[u8]) -> Vec<u8> {
    let mut wire = Vec::new();
    let mut line_start = true;
    for &byte in encoded {
        if line_start && byte == b'.' {
            wire.push(b'.');
        }
        wire.push(byte);
        line_start = byte == b'\n';
    }
    wire.extend_from_slice(b"\r\n=yend size=1 part=1 pcrc32=00000000\r\n.\r\n");
    wire
}

/// Malformed but decodable: every byte sent as `==`, 128 characters per line.
fn doubled_wire(lines: usize) -> Vec<u8> {
    wire_body(&vec![b"==".repeat(64); lines].join(&b"\r\n"[..]))
}

/// Sequences the kernels must hand to scalar code or decode with care.
const INSERTS: &[&[u8]] = &[
    b"\r\n.",
    b"\r\n..",
    b"\r\n.\r\n",
    b"\r\n=y",
    b"=y",
    b"==",
    b"===",
    b"=\r",
    b"=\n",
    b"=\r\n",
    b"=\r\n.",
    b"=\r\n=y",
    b"\r",
    b"\n",
    b"\r\r\n",
    b".",
    b"\n.",
    b"\r.",
    b"\r\n=",
    b"\r\n=\r\n",
    b"\r\n.=y",
    b"\r\n.=",
    b"\r\n.\r",
    b"\r\n.\rx",
    b"\r\n=\r",
    b"\ry",
    b"\r\ny",
    b"=",
    b"y",
];

/// The bytes the decoder treats specially, as node-yencode's decoder test picks them.
const CHARSET: &[u8] = b"=\r\n.ay";

/// Mostly special bytes, with random bytes between them.
fn special_wire(rng: &mut Rng, len: usize) -> Vec<u8> {
    const ALPHA: &[u8] = b"=\r\n.y\r\n=.";
    (0..len)
        .map(|_| {
            if rng.below(10) < 4 {
                rng.byte()
            } else {
                ALPHA[rng.below(ALPHA.len())]
            }
        })
        .collect()
}

/// A slice of valid wire data with hostile sequences spliced in or written over it.
fn spliced(rng: &mut Rng, wire: &[u8]) -> Vec<u8> {
    let len = 2_000 + rng.below(12_000);
    let start = rng.below(wire.len() - len);
    let mut out = wire[start..start + len].to_vec();
    for _ in 0..rng.below(40) {
        let at = rng.below(out.len() + 1);
        let insert = INSERTS[rng.below(INSERTS.len())];
        if rng.below(3) == 0 {
            let end = (at + insert.len()).min(out.len());
            out[at..end].copy_from_slice(&insert[..end - at]);
        } else {
            out.splice(at..at, insert.iter().copied());
        }
    }
    out
}

/// Special bytes thinned with filler, so whole blocks reach the kernels.
fn charset_wire(rng: &mut Rng, len: usize, one_in: usize) -> Vec<u8> {
    (0..len)
        .map(|_| {
            if rng.below(one_in) == 0 {
                CHARSET[rng.below(CHARSET.len())]
            } else {
                1
            }
        })
        .collect()
}

/// Ordinary bytes broken by long runs of one special byte or by a hostile sequence.
fn runs_wire(rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..rng.below(24) {
        let filler = [b'X', 1, b'y', 0xff][rng.below(4)];
        let ordinary = rng.below(200);
        out.resize(out.len() + ordinary, filler);
        if rng.below(2) == 0 {
            let run = 1 + rng.below(130);
            out.resize(out.len() + run, CHARSET[rng.below(CHARSET.len())]);
        } else {
            out.extend_from_slice(INSERTS[rng.below(INSERTS.len())]);
        }
    }
    out
}

/// The inputs of node-yencode's `test/testdec.js`, the decoder rapidyenc comes from.
fn upstream_cases() -> Vec<Vec<u8>> {
    // Its regression input for a past NEON decoder bug.
    const EXTRA_NULL: &str = "2e900a4fb6054c9126171cdc196dc41237bb1b76da9191aa5e85c1d2a2a5c638fe39054a210e8c799473cd510541fd118f3904b242a9938558c879238aae1d3bdab32e287cedb820b494f54ffae6dd0b13f73a4a9499df486a7845c612182bcef72a6e50a8e98351c35765d26c605115dc8c5c56a5e3f20ae6da8dcd78536e6d1601eb1fc3ddc774";
    let named: &[&[u8]] = &[
        &[],
        &[0, 1, 2, 10, 3, 61, 64],
        &[10],
        &[61],
        &[61, 13],
        &[61, 61],
        &[61, 61, 13],
        &[10, 61],
        &[13, 10, 46],
        &[46],
        &[13, 10, 46, 13, 10, 46],
        &[61, 13, 10, 46],
        b"\r\n.\r\n",
        b".\r\n",
        b"\r\n=y",
        b"=y",
        b"\r\n=y\r\n.\r\n",
        b"\r\n.\r\n=y",
        b"\r\n=abc",
        b"\r\n.=y",
        b"\r\n.=.",
        b"\r\n.\ra\n",
        b"\r\n..\r\n",
        b"\r\n.a=y",
        b"=\r\n.\r\n",
        b"=\r\n=y",
    ];
    let mut cases: Vec<Vec<u8>> = named.iter().map(|case| case.to_vec()).collect();
    cases.push(vec![0; 256]);
    cases.push(vec![b'='; 256]);
    cases.push(b"=@".repeat(128));
    cases.push(b"@=".repeat(128));
    cases.push(vec![10; 256]);
    cases.push(vec![223; 256]);
    cases.push(
        (0..EXTRA_NULL.len() / 2)
            .map(|i| u8::from_str_radix(&EXTRA_NULL[2 * i..2 * i + 2], 16).unwrap())
            .collect(),
    );
    cases
}

/// `front`, then `pre` filler bytes, the case, and `post` filler bytes.
fn padded(front: &[u8], pre: usize, case: &[u8], post: usize) -> Vec<u8> {
    let mut wire = front.to_vec();
    wire.resize(wire.len() + pre, 1);
    wire.extend_from_slice(case);
    wire.resize(wire.len() + post, 1);
    wire
}

/// One kernel under test (`None` is the scalar decoder) and the digest of its results.
struct Run {
    name: &'static str,
    kernel: Option<Supported>,
    digest: u64,
    /// Inputs decoded so far, to name the failing one.
    inputs: usize,
}

/// The first field in which one call differs from the scalar decoder's: consumed bytes, end
/// marker, output, carried state.
fn first_difference(
    (used, end, out, state): (usize, DecodeEnd, &[u8], DecoderState),
    (ref_used, ref_end, ref_out, ref_state): (usize, DecodeEnd, &[u8], DecoderState),
) -> Option<String> {
    if used != ref_used {
        return Some(format!("consumed {used} bytes, scalar {ref_used}"));
    }
    if end != ref_end {
        return Some(format!("end {end:?}, scalar {ref_end:?}"));
    }
    if out != ref_out {
        let at = out.iter().zip(ref_out).position(|(a, b)| a != b);
        let at = at.unwrap_or_else(|| out.len().min(ref_out.len()));
        return Some(format!(
            "output differs at byte {at} ({:?}, scalar {:?}); {} bytes, scalar {}",
            out.get(at),
            ref_out.get(at),
            out.len(),
            ref_out.len(),
        ));
    }
    (state != ref_state).then(|| format!("state {state:?}, scalar {ref_state:?}"))
}

impl Run {
    fn new(name: &'static str, kernel: Option<Supported>) -> Self {
        Self {
            name,
            kernel,
            digest: 0,
            inputs: 0,
        }
    }

    /// Decodes `wire` in calls of the (input length, spare capacity) pairs `schedule`
    /// returns, and compares every call with the scalar decoder.
    fn stream(&mut self, wire: &[u8], schedule: &mut dyn FnMut() -> (usize, usize)) {
        /// Bytes already in the output buffer, which the decoder must not touch.
        const PREFIX: [u8; 3] = [0xa5; 3];
        let name = self.name;
        let input_number = self.inputs;
        self.inputs += 1;
        let mut state = DecoderState::default();
        let mut reference_state = DecoderState::default();
        let mut pos = 0;
        let mut stalled = 0;
        while pos < wire.len() {
            let (width, spare) = schedule();
            // A schedule may return zeros; move on after a few calls without progress.
            let grow = usize::from(stalled > 2);
            let (width, spare) = (width.max(grow), spare.max(grow));
            let input = &wire[pos..(pos + width).min(wire.len())];
            let buffer = || {
                let mut buffer = Vec::with_capacity(PREFIX.len() + spare);
                buffer.extend_from_slice(&PREFIX);
                buffer
            };
            let (mut out, mut reference) = (buffer(), buffer());
            let capacity = out.capacity();
            assert_eq!(reference.capacity(), capacity);

            let (used, end) = block::decode_incremental(self.kernel, input, &mut out, &mut state);
            assert_eq!(out.capacity(), capacity, "{name} grew the output buffer");
            // Compare directly against the scalar decoder, bypassing `block::decode_incremental`.
            let expected =
                crate::scalar::decode_incremental(input, &mut reference, &mut reference_state);
            let difference = first_difference(
                (used, end, &out, state),
                (expected.0, expected.1, &reference, reference_state),
            );
            if let Some(difference) = difference {
                panic!(
                    "{name}, input {input_number} of this run, call at offset {pos} ({} \
                     bytes, {spare} spare): {difference}",
                    input.len(),
                );
            }

            fold(
                &mut self.digest,
                &u64::try_from(used).unwrap().to_le_bytes(),
            );
            fold(&mut self.digest, &[end as u8]);
            fold(
                &mut self.digest,
                &u64::try_from(out.len()).unwrap().to_le_bytes(),
            );
            fold(&mut self.digest, &out);
            fold(&mut self.digest, &state.0.to_le_bytes());
            stalled = if used == 0 { stalled + 1 } else { 0 };
            pos += used;
        }
    }

    /// The whole input in one call, and the rest after an end marker in more calls. An
    /// empty input makes no call; `empty_input_matches_rapidyenc` covers that case.
    fn whole(&mut self, wire: &[u8]) {
        self.stream(wire, &mut || (wire.len(), wire.len()));
    }

    /// Random call lengths and spare capacities below `limit`.
    fn chunks(&mut self, wire: &[u8], rng: &mut Rng, limit: usize) {
        self.stream(wire, &mut || (rng.below(limit), rng.below(limit)));
    }

    /// `first` bytes in the first call, then the rest.
    fn split(&mut self, wire: &[u8], first: usize, spare: usize) {
        let mut widths = [first].into_iter();
        self.stream(wire, &mut || (widths.next().unwrap_or(wire.len()), spare));
    }
}

/// The digest of every section for one kernel.
fn sections(name: &'static str, kernel: Option<Supported>) -> Vec<(&'static str, u64)> {
    /// Carried states in front of a case; node-yencode's test leaves these as a TODO.
    const STATES: &[&[u8]] = &[
        b"=", b"\r", b"\r\n", b"\r\n.", b"\r\n=", b"\r\n.\r", b"x", b"x=", b"x\r", b"x\r\n",
        b"x\r\n.",
    ];
    const ENDINGS: &[&[u8]] = &[
        b"", b"=", b"==", b"\r", b"\r\n", b"\r\n.", b"\r\n..", b"\r\n=", b"\r\n.\r", b"\r\n.=",
        b"=\r", b"=\r\n", b"=\r\n.", b"\n.", b".",
    ];
    const NEXTS: &[&[u8]] = &[b"", b"\n", b"\r\n", b"y", b".", b"=y", b"\r\n.\r\n"];

    let mut rng = Rng(0x1966);
    let mut done = Vec::new();
    let mut run = Run::new(name, kernel);
    let mut finish = |name, run: &mut Run| done.push((name, std::mem::take(&mut run.digest)));

    // Seed 1025, as the benchmark corpus uses.
    let corpus = Rng(1025).bytes(180_000);
    let article = wire_body(&crate::encode(&corpus, 128));
    let dotted = wire_body(&encode_keeping_dots(&corpus, 128));
    let all_dots = wire_body(&encode_keeping_dots(&vec![4; 40_000], 128));
    let third_dots: Vec<u8> = (0..60_000)
        .map(|_| if rng.below(10) < 3 { 4 } else { rng.byte() })
        .collect();
    let third_dots = wire_body(&encode_keeping_dots(&third_dots, 128));
    let doubled = doubled_wire(300);

    // Whole articles under every call shape, and every block alignment.
    for wire in [&article, &dotted, &all_dots, &third_dots, &doubled] {
        run.whole(wire);
        run.stream(wire, &mut || (128 * 1024, wire.len()));
        for limit in [3000, 3000, 3000, 200] {
            run.chunks(wire, &mut rng, limit);
        }
        for offset in 0..130 {
            run.whole(&wire[offset..offset + 10_000]);
        }
        for width in [65, 66, 127, 128, 129, 191, 192, 193, 256, 1024, 1460] {
            run.stream(wire, &mut || (width, 1 << 16));
        }
        run.stream(wire, &mut || (65 + rng.below(66), 65 + rng.below(66)));
        run.stream(wire, &mut || (1 << 17, 65 + rng.below(200)));
    }
    finish("articles", &mut run);

    // node-yencode pads each case with 0..48 bytes on both sides for 16-byte vectors. A
    // 64-byte block needs more.
    for case in &upstream_cases() {
        for pre in 0..145 {
            for post in 0..81 {
                run.whole(&padded(&[], pre, case, post));
            }
        }
        let wire = padded(&[], 70, case, 70);
        for first in 0..=wire.len() {
            run.split(&wire, first, 4096);
        }
        for state in STATES {
            for pre in 0..70 {
                for post in [0, 1, 2, 3, 62, 63, 64, 65, 66, 130] {
                    run.split(&padded(state, pre, case, post), state.len(), 4096);
                }
            }
        }
    }
    finish("upstream cases", &mut run);

    for _ in 0..800 {
        let base = if rng.below(2) == 0 { &article } else { &dotted };
        let wire = spliced(&mut rng, base);
        run.whole(&wire);
        run.chunks(&wire, &mut rng, 3000);
    }
    finish("spliced", &mut run);

    for _ in 0..1000 {
        let len = rng.below(3000);
        let wire = special_wire(&mut rng, len);
        run.whole(&wire);
        run.chunks(&wire, &mut rng, 700);
    }
    for one_in in [1, 2, 4, 8, 16, 32, 64] {
        for _ in 0..100 {
            let wire = charset_wire(&mut rng, 4096, one_in);
            run.whole(&wire);
            run.chunks(&wire, &mut rng, 700);
        }
    }
    for _ in 0..16 {
        let wire = rng.bytes(32 * 1024);
        run.whole(&wire);
        run.chunks(&wire, &mut rng, 6000);
        run.stream(&wire, &mut || (65 + rng.below(136), 65 + rng.below(136)));
    }
    finish("special bytes", &mut run);

    // Every split point of short hostile inputs around a stretch of valid data.
    for _ in 0..100 {
        let mut wire = special_wire(&mut rng, 24);
        wire.extend_from_slice(&article[1000..1200]);
        let tail = rng.below(24);
        wire.extend(special_wire(&mut rng, tail));
        for first in 0..=wire.len() {
            run.split(&wire, first, 4096);
        }
    }
    finish("split points", &mut run);

    // Every way a call can end, at every call length from one to three blocks, with the
    // spare capacity equal to the call or a little above it.
    for len in 64..=200 {
        for ending in ENDINGS {
            for next in NEXTS {
                let mut wire = article[1000..1000 + len - ending.len()].to_vec();
                wire.extend_from_slice(ending);
                wire.extend_from_slice(next);
                wire.extend_from_slice(&article[5000..5100]);
                for extra in [0, 1, 15, 16, 64] {
                    run.split(&wire, len, len + extra);
                }
            }
        }
    }
    finish("call endings", &mut run);

    // Random streams under random call shapes.
    for _ in 0..6000 {
        let wire = match rng.below(4) {
            0 => spliced(&mut rng, &dotted),
            1 => {
                let (len, one_in) = (rng.below(6000), 1 << rng.below(7));
                charset_wire(&mut rng, len, one_in)
            }
            2 => {
                let len = rng.below(5000);
                special_wire(&mut rng, len)
            }
            _ => runs_wire(&mut rng),
        };
        match rng.below(5) {
            0 => run.whole(&wire),
            1 => run.chunks(&wire, &mut rng, 3000),
            2 => run.stream(&wire, &mut || (65 + rng.below(136), 65 + rng.below(136))),
            3 => run.stream(&wire, &mut || (rng.below(140), 4096)),
            _ => run.stream(&wire, &mut || (1 << 15, rng.below(400))),
        }
    }
    finish("random streams", &mut run);
    done
}

/// Recorded with rapidyenc `d223ecc` linked. Its NEON, SSSE3 and AVX2 kernels gave the
/// same digests.
const GOLDEN: [(&str, u64); 7] = [
    ("articles", 0x8aaf_6efb_7cf2_d8e9),
    ("upstream cases", 0x8fa5_0203_3b48_f45f),
    ("spliced", 0xdc03_5c74_fc26_fa1d),
    ("special bytes", 0x8585_37bc_a33f_9a24),
    ("split points", 0x3bc4_c0eb_4fa7_f3d0),
    ("call endings", 0x1f45_285d_f26a_a141),
    ("random streams", 0x5376_5ca6_51a0_f926),
];
const ENCODE_GOLDEN: u64 = 0x2987_e8f3_537f_c4a5;
const DECODE_GOLDEN: u64 = 0x7fd1_a7bc_73f1_4dd5;
const CRC_GOLDEN: u32 = 0x9afb_632c;
const LONG_CALLS_GOLDEN: u64 = 0x1577_22d7_4089_6ba3;

#[test]
fn every_kernel_matches_rapidyenc() {
    let available = block::available();
    let names: Vec<_> = available.iter().map(|&(name, _)| name).collect();
    // Shown with `--nocapture`, so a CI log says which kernels its CPU tested.
    println!("yEnc kernels on this CPU, best first: {names:?}");
    let best = block::best();
    assert!(
        best == available.first().map(|&(_, kernel)| kernel),
        "best() disagreed with available().first()"
    );
    // The CPU model job sets this to the kernel that the emulated CPU must select.
    if let Ok(expected) = std::env::var("YENC_EXPECT_KERNEL") {
        let selected = best.and_then(|kernel| {
            available
                .iter()
                .find_map(|&(name, candidate)| (candidate == kernel).then_some(name))
        });
        assert_eq!(selected, Some(expected.as_str()), "selected kernel");
    }
    let kernels = available
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        assert_eq!(sections(name, kernel), GOLDEN, "kernel {name}");
    }
}

#[test]
fn encode_matches_rapidyenc() {
    // Half the bytes need an escape always, or at the edge of a line.
    const WIRE: &[u8] = b"\0\r\n=. \t";
    let available = encode::available();
    let names: Vec<_> = available.iter().map(|&(name, _)| name).collect();
    println!("yEnc encode kernels on this CPU, best first: {names:?}");
    let best = encode::best();
    assert!(
        best == available.first().map(|&(_, kernel)| kernel),
        "encode::best() disagreed with encode::available().first()"
    );
    // The CPU model job sets this to the encode kernel that the emulated CPU must select.
    if let Ok(expected) = std::env::var("YENC_EXPECT_ENCODE_KERNEL") {
        let selected = best.and_then(|kernel| {
            available
                .iter()
                .find_map(|&(name, candidate)| (candidate == kernel).then_some(name))
        });
        assert_eq!(selected, Some(expected.as_str()), "selected encode kernel");
    }
    let kernels = available
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        let mut rng = Rng(0x1966);
        let mut digest = 0;
        for width in [1, 2, 3, 4, 63, 64, 127, 128, 129, 255, 256, 1000, u16::MAX] {
            for len in [0, 1, 2, 3, 127, 128, 129, 300, 5000] {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        if rng.below(2) == 0 {
                            WIRE[rng.below(WIRE.len())].wrapping_sub(42)
                        } else {
                            rng.byte()
                        }
                    })
                    .collect();
                let mut out = Vec::new();
                encode::encode_into(kernel, &data, width, &mut out);
                let expected = scalar::encode(&data, width);
                assert_eq!(
                    out, expected,
                    "encode kernel {name} mismatch at width={width} len={len}"
                );
                fold(&mut digest, &out);
            }
        }
        assert_eq!(digest, ENCODE_GOLDEN, "encode kernel {name}");
    }
}

#[test]
fn every_encode_kernel_handles_edge_cases() {
    const CRITICAL: &[u8] = &[
        0u8.wrapping_sub(42),
        b'\r'.wrapping_sub(42),
        b'\n'.wrapping_sub(42),
        b'='.wrapping_sub(42),
        b'.'.wrapping_sub(42),
        b' '.wrapping_sub(42),
        b'\t'.wrapping_sub(42),
        0,
    ];
    let kernels = encode::available()
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        // Adversarial uniform inputs (no escapes, all escapes, all spaces, all dots) across
        // widths and capacities (including tight buffers that force geometric chunking and growth).
        for &byte in CRITICAL {
            for width in [12u16, 16, 32, 63, 64, 65, 128, 255] {
                for len in [0, 1, 63, 64, 65, 127, 128, 129, 257, 1025, 4097] {
                    let data = vec![byte; len];
                    let expected = scalar::encode(&data, width);
                    for cap in [0, len, len + len / 32 + 64, len * 2 + 256] {
                        let mut out = Vec::with_capacity(cap + 16);
                        out.extend_from_slice(b"PREFIX:");
                        encode::encode_into(kernel, &data, width, &mut out);
                        assert_eq!(
                            &out[..7],
                            b"PREFIX:",
                            "{name} clobbered prefix width={width} len={len}"
                        );
                        assert_eq!(
                            &out[7..],
                            expected.as_slice(),
                            "{name} mismatch byte={byte:#x} width={width} len={len} cap={cap}"
                        );
                    }
                }
            }
        }
        // Exhaustive short-to-medium lengths with mixed escape density (hits every tail,
        // rewind, 0/1-escape, and >=2-escape branch across line boundaries).
        let mut rng = Rng(0x2026_1207);
        for width in [12u16, 16, 31, 64, 128] {
            for len in 0..=320 {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        if rng.below(4) == 0 {
                            CRITICAL[rng.below(CRITICAL.len())]
                        } else {
                            rng.byte()
                        }
                    })
                    .collect();
                let mut out = Vec::new();
                encode::encode_into(kernel, &data, width, &mut out);
                let expected = scalar::encode(&data, width);
                assert_eq!(out, expected, "{name} mismatch width={width} len={len}");
            }
        }
    }
}

#[test]
fn encode_into_does_not_grow_exact_capacity_buffer() {
    let mut rng = Rng(0x2026_7500);
    let article = rng.bytes(750_000);
    let small = rng.bytes(500);
    let plain = vec![0u8; 4096];
    let trailing_space = {
        let mut v = rng.bytes(10_000);
        v.push(b' '.wrapping_sub(42));
        v
    };
    let cases: [(&str, &[u8], u16); 4] = [
        ("750k article", &article, 128),
        ("500 B", &small, 128),
        ("4k plain", &plain, 64),
        ("trailing space", &trailing_space, 128),
    ];
    let kernels = encode::available()
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        for (label, data, width) in cases {
            let expected = scalar::encode(data, width);
            let prefix = b"Header: x\r\n\r\n";
            let exact_cap = prefix.len() + expected.len();
            let mut out = Vec::with_capacity(exact_cap);
            out.extend_from_slice(prefix);
            let cap_before = out.capacity();
            encode::encode_into(kernel, data, width, &mut out);
            assert_eq!(
                &out[prefix.len()..],
                expected.as_slice(),
                "{name} ({label}) output mismatch"
            );
            assert_eq!(
                out.capacity(),
                cap_before,
                "{name} ({label}) reallocated a buffer that already fit ({cap_before} -> {})",
                out.capacity()
            );
        }
    }
}

/// Exercises the clean-line direct fast path and every bailout condition (middle escape,
/// line-start/line-end edge escape, and the overlapping final SIMD lanes of non-32-multiple
/// widths) after an escape-free prefix that aligns onto a line boundary.
#[test]
fn encode_kernels_handle_clean_to_dirty_transitions() {
    const SPECIAL: &[u8] = &[
        0u8.wrapping_sub(42),
        b'\r'.wrapping_sub(42),
        b'\n'.wrapping_sub(42),
        b'='.wrapping_sub(42),
        b' '.wrapping_sub(42),
        b'\t'.wrapping_sub(42),
        b'.'.wrapping_sub(42),
    ];
    // Widths include 128 (`encode_clean_128`), 256, and non-32/non-16-multiple widths whose
    // multiples align cleanly with 256 + 2048 = 2304 bytes (`36`, `48`, `72`, `144`), hitting
    // the overlapping final vector load in `encode_clean_any`.
    let widths = [36u16, 48, 72, 128, 144, 256];
    let mut cases: Vec<(u16, Vec<u8>)> = Vec::new();
    for width in widths {
        let w = usize::from(width);
        // Clean prefix long enough to enter the clean path at a line boundary (256 for
        // divisors of 256, 2304 for divisors of 2304).
        let prefix_len = if 256 % w == 0 { 256 } else { 2304 };
        let total = prefix_len + 3 * w + 17;
        // Place each special byte at key lanes of the first clean-path line:
        // col 0 (BAD_FIRST), col 1, middle, near-end (`w - 17`), and overlap-only tail
        // lanes (`w - 2`, `w - 1`, which is also BAD_LAST).
        let positions = [0, 1, w / 2, w - 17, w - 2, w - 1];
        for &byte in SPECIAL {
            for &pos in &positions {
                let mut data = vec![1u8; total];
                data[prefix_len + pos] = byte;
                cases.push((width, data));
            }
        }
        // Also test clean -> dirty -> clean -> dirty: `escapes` escapes realign the column
        // onto a line boundary after two 2048-byte chunks so the clean fast path re-enters,
        // streams clean lines, and then bails out on a subsequent dirty line.
        let escapes = w - (4096 % w);
        for &byte in &[SPECIAL[0], SPECIAL[3], SPECIAL[4], SPECIAL[6]] {
            for &pos in &[0, w / 2, w - 2, w - 1] {
                let mut mixed = vec![1u8; prefix_len + 4096 + 3 * w + 17];
                mixed[prefix_len..prefix_len + escapes].fill(SPECIAL[0]);
                mixed[prefix_len + 4096 + w + pos] = byte;
                cases.push((width, mixed));
            }
        }
    }

    for (width, data) in &cases {
        let expected = scalar::encode(data, *width);
        for (name, kernel) in encode::available() {
            let got = encode::encode_checked_bounds(kernel, data, *width);
            assert_eq!(
                got,
                expected,
                "{name} clean-to-dirty mismatch width={width} len={}",
                data.len()
            );
        }
    }
}

#[test]
fn every_encode_kernel_stays_within_max_encoded_len() {
    let mut rng = Rng(0x2026_0A5A);
    let random = rng.bytes(8192);
    let all_esc = vec![0u8.wrapping_sub(42); 4096];
    let no_esc = vec![0u8; 4096];
    for (name, kernel) in encode::available() {
        for width in [12u16, 16, 32, 64, 128, 255] {
            for data in [
                &random[..63],
                &random[..64],
                &random[..65],
                &random[..129],
                &random[..],
                &all_esc[..],
                &no_esc[..],
            ] {
                let got = encode::encode_checked_bounds(kernel, data, width);
                let expected = scalar::encode(data, width);
                assert_eq!(
                    got,
                    expected,
                    "{name} canary test mismatch width={width} len={}",
                    data.len()
                );
            }
        }
    }
}

/// An empty call changes nothing, whatever state it carries in: it consumes nothing, finds
/// no end, and leaves the output and the state as they were.
#[test]
fn empty_input_matches_rapidyenc() {
    const STATES: &[&[u8]] = &[
        b"", b"=", b"\r", b"\r\n", b"\r\n.", b"\r\n=", b"\r\n.\r", b"x", b"x\r",
    ];
    let kernels = block::available().into_iter();
    let kernels = kernels.map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        for prefix in STATES {
            for spare in [0, 1, 64] {
                let mut state = DecoderState::default();
                let mut out = Vec::with_capacity(prefix.len() + spare);
                block::decode_incremental(kernel, prefix, &mut out, &mut state);
                let (before, before_state) = (out.clone(), state);
                let got = block::decode_incremental(kernel, &[], &mut out, &mut state);
                assert_eq!(got, (0, DecodeEnd::None), "{name} after {prefix:?}");
                assert_eq!(out, before, "{name} after {prefix:?}: output changed");
                assert_eq!(
                    state, before_state,
                    "{name} after {prefix:?}: state changed"
                );
            }
        }
    }
}

/// rapidyenc's plain decode with AVX2 drops an escaped CR when a raw chunk starts one
/// byte before a 64-byte boundary (and an escaped CR of CRLF two bytes before it). The
/// Rust decoder keeps the byte at every address. Only a chunk that is just CR or CRLF
/// after a carried escape loses the byte, as with rapidyenc at every address.
#[test]
fn plain_decode_ignores_chunk_address() {
    let mut backing = vec![0u8; 512];
    let base = backing.as_ptr().align_offset(64);
    for (chunk, decoded) in [
        ([&b"\r"[..], &[b'x'; 159]].concat(), 160),
        ([&b"\r\n"[..], &[b'x'; 158]].concat(), 159),
    ] {
        let mut first = None;
        for offset in 0..64 {
            backing[base + offset..base + offset + chunk.len()].copy_from_slice(&chunk);
            let src = &backing[base + offset..base + offset + chunk.len()];
            let mut state = DecoderState::default();
            crate::decode(true, b"x=", &mut [0; 2], &mut state);
            let mut out = vec![0; chunk.len()];
            let written = crate::decode(true, src, &mut out, &mut state);
            assert_eq!(written, decoded, "{} bytes at offset {offset}", chunk.len());
            let result = (out, state);
            assert!(
                first.get_or_insert_with(|| result.clone()) == &result,
                "offset {offset}"
            );
        }
    }
}

/// Pure byte-by-byte reference for [`crate::decode`] (no SWAR, no SIMD).
fn reference_decode(raw: bool, src: &[u8], dst: &mut [u8], state: &mut DecoderState) -> usize {
    use crate::scalar::{CR, DATA, ESC, LINE, LINE_EQ};
    if src.is_empty() {
        return 0;
    }
    let carried_cr_only = raw && state.0 == ESC && (src == b"\r" || src == b"\r\n");
    let mut phase = match state.0 {
        ESC | LINE_EQ => ESC,
        LINE | CR if raw => state.0,
        _ => DATA,
    };
    let mut written = 0usize;
    for &byte in src {
        phase = match (phase, byte) {
            (ESC, _) => {
                dst[written] = byte.wrapping_sub(106);
                written += 1;
                if raw && byte == b'\r' { CR } else { DATA }
            }
            (CR, b'\n') if raw => LINE,
            (LINE, b'.') if raw => DATA,
            (_, b'=') => ESC,
            (_, b'\r') if raw => CR,
            (_, b'\r' | b'\n') => DATA,
            _ => {
                dst[written] = byte.wrapping_sub(42);
                written += 1;
                DATA
            }
        };
    }
    state.0 = phase;
    if carried_cr_only { 0 } else { written }
}

#[test]
fn plain_decode_matches_rapidyenc() {
    let kernels = block::available()
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        let mut rng = Rng(0x1966);
        let mut digest = 0;
        for raw in [false, true] {
            for _ in 0..4000 {
                let (len, one_in) = (rng.below(200), 1 + rng.below(8));
                let wire = if rng.below(2) == 0 {
                    special_wire(&mut rng, len)
                } else {
                    charset_wire(&mut rng, len, one_in)
                };
                let (first, second) = wire.split_at(rng.below(wire.len() + 1));
                let mut state = DecoderState::default();
                let mut ref_state = DecoderState::default();
                for chunk in [first, second] {
                    let mut out = vec![0; chunk.len()];
                    let mut ref_out = vec![0; chunk.len()];
                    let written = block::decode(kernel, raw, chunk, &mut out, &mut state);
                    let ref_written = reference_decode(raw, chunk, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..written], state),
                        (&ref_out[..ref_written], ref_state),
                        "{name} raw={raw} chunk len={}",
                        chunk.len()
                    );
                    fold(&mut digest, &out[..written]);
                    fold(&mut digest, &state.0.to_le_bytes());
                }
            }
        }
        assert_eq!(digest, DECODE_GOLDEN, "decode kernel {name}");
    }
}

#[test]
fn every_kernel_decode_matches_reference() {
    use crate::scalar::{CR, DATA, DOT, DOT_CR, ESC, LINE, LINE_EQ};
    const INIT_STATES: [i32; 7] = [LINE, ESC, CR, DATA, DOT, DOT_CR, LINE_EQ];

    let mut rng = Rng(0x2026_DEC0);
    let article = wire_body(&crate::encode(&Rng(1025).bytes(40_000), 128));
    let dotted = wire_body(&encode_keeping_dots(&Rng(1025).bytes(20_000), 128));
    let sparse_clean = vec![b'A'; 40_000];
    let all_eq = vec![b'='; 4096];
    let escaped_pairs = b"=@=\r=\n==".repeat(512);
    let mixed_density = [
        sparse_clean.as_slice(),
        &article[..24_000],
        &escaped_pairs,
        &sparse_clean[..24_000],
        &dotted[..8_000],
    ]
    .concat();

    let kernels = block::available()
        .into_iter()
        .map(|(name, kernel)| (name, Some(kernel)));

    for (name, kernel) in kernels.chain([("scalar", None)]) {
        for raw in [false, true] {
            // 1. Exhaustive lengths 0..=300 on dense, special, and all-`=` inputs with every
            //    initial DecoderState.
            for &init in &INIT_STATES {
                for len in 0..=300 {
                    for wire in [&article[..len], &all_eq[..len], &escaped_pairs[..len]] {
                        let mut out = vec![0xaa; len];
                        let mut ref_out = vec![0xaa; len];
                        let mut state = DecoderState(init);
                        let mut ref_state = DecoderState(init);
                        let n = block::decode(kernel, raw, wire, &mut out, &mut state);
                        let rn = reference_decode(raw, wire, &mut ref_out, &mut ref_state);
                        assert_eq!(
                            (&out[..n], state),
                            (&ref_out[..rn], ref_state),
                            "{name} raw={raw} init={init} len={len}"
                        );
                    }
                }
            }

            // 2. Every alignment offset 0..64 (covers every `take` in 1..=64 for AVX2/VBMI2),
            //    plus representative offsets for the long mixed-density stream (keeps Intel SDE
            //    runs fast while still crossing both adaptive window boundaries).
            for offset in 0..64 {
                for src in [
                    &article[offset..offset + 513],
                    &escaped_pairs[offset..offset + 513],
                ] {
                    let mut out = vec![0u8; src.len() + 32];
                    let canary = 0x5au8;
                    out[src.len()..].fill(canary);
                    let mut ref_out = vec![0u8; src.len()];
                    let mut state = DecoderState::default();
                    let mut ref_state = DecoderState::default();
                    let n = block::decode(kernel, raw, src, &mut out, &mut state);
                    let rn = reference_decode(raw, src, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..n], state),
                        (&ref_out[..rn], ref_state),
                        "{name} raw={raw} offset={offset} len={}",
                        src.len()
                    );
                    assert!(
                        out[src.len()..].iter().all(|&b| b == canary),
                        "{name} raw={raw} wrote past dst[..src.len()] at offset={offset}"
                    );
                }
            }
            for offset in [0, 1, 15, 16, 31, 32, 33, 63] {
                // Start 4 KiB before the sparse->dense transition so the slice exercises
                // both adaptive regimes across alignments.
                let start = 36_000 + offset;
                let src = &mixed_density[start..start + 20_000];
                let mut out = vec![0u8; src.len()];
                let mut ref_out = vec![0u8; src.len()];
                let mut state = DecoderState::default();
                let mut ref_state = DecoderState::default();
                let n = block::decode(kernel, raw, src, &mut out, &mut state);
                let rn = reference_decode(raw, src, &mut ref_out, &mut ref_state);
                assert_eq!(
                    (&out[..n], state),
                    (&ref_out[..rn], ref_state),
                    "{name} raw={raw} mixed offset={offset}"
                );
            }

            // 2a. Clean input with a longer `dst` ensures SIMD tail stores never touch
            //     `dst[src.len()..]` even when almost no bytes were removed before a
            //     short 8..=15 byte tail.
            for init in [LINE, ESC, DATA] {
                for len in 64..=200 {
                    let src = vec![b'A'; len];
                    let mut out = vec![0x5au8; len + 32];
                    let mut ref_out = vec![0u8; len];
                    let mut state = DecoderState(init);
                    let mut ref_state = DecoderState(init);
                    let n = block::decode(kernel, raw, &src, &mut out, &mut state);
                    let rn = reference_decode(raw, &src, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..n], state),
                        (&ref_out[..rn], ref_state),
                        "{name} raw={raw} clean canary init={init} len={len}"
                    );
                    assert!(
                        out[len..].iter().all(|&b| b == 0x5a),
                        "{name} raw={raw} wrote past dst[..src.len()] init={init} len={len}"
                    );
                }
            }

            // 2b. Tail window where `window[skip - 1] == b'='` (both `mask_eq == 0` and
            //     `mask_eq != 0` in the live tail) so skipped `=` never escapes byte `skip`.
            for tail_len in 8..=63 {
                for has_eq in [false, true] {
                    let mut wire = vec![b'='; 64];
                    wire.resize(64 + tail_len, b'A');
                    if has_eq {
                        wire[64 + tail_len / 2] = b'=';
                    }
                    let mut out = vec![0u8; wire.len()];
                    let mut ref_out = vec![0u8; wire.len()];
                    let mut state = DecoderState::default();
                    let mut ref_state = DecoderState::default();
                    let n = block::decode(kernel, raw, &wire, &mut out, &mut state);
                    let rn = reference_decode(raw, &wire, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..n], state),
                        (&ref_out[..rn], ref_state),
                        "{name} raw={raw} window[skip-1]=='=' tail_len={tail_len} has_eq={has_eq}"
                    );
                }
            }

            // 3. Long mixed sparse/dense stream crossing FIRST_WINDOW and WINDOW boundaries,
            //    both whole and chunked at awkward sizes.
            for chunk_size in [mixed_density.len(), 64, 65, 127, 128, 129, 4096, 20_000] {
                let mut state = DecoderState::default();
                let mut ref_state = DecoderState::default();
                let mut pos = 0;
                while pos < mixed_density.len() {
                    let chunk = &mixed_density[pos..(pos + chunk_size).min(mixed_density.len())];
                    let mut out = vec![0u8; chunk.len()];
                    let mut ref_out = vec![0u8; chunk.len()];
                    let n = block::decode(kernel, raw, chunk, &mut out, &mut state);
                    let rn = reference_decode(raw, chunk, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..n], state),
                        (&ref_out[..rn], ref_state),
                        "{name} raw={raw} chunk_size={chunk_size} pos={pos}"
                    );
                    pos += chunk.len();
                }
            }

            // 4. Random spliced hostile wire streams under random chunk splits.
            for _ in 0..200 {
                let wire = spliced(&mut rng, &dotted);
                let mut state = DecoderState::default();
                let mut ref_state = DecoderState::default();
                let mut pos = 0;
                while pos < wire.len() {
                    let step = 1 + rng.below(512);
                    let chunk = &wire[pos..(pos + step).min(wire.len())];
                    let mut out = vec![0u8; chunk.len()];
                    let mut ref_out = vec![0u8; chunk.len()];
                    let n = block::decode(kernel, raw, chunk, &mut out, &mut state);
                    let rn = reference_decode(raw, chunk, &mut ref_out, &mut ref_state);
                    assert_eq!(
                        (&out[..n], state),
                        (&ref_out[..rn], ref_state),
                        "{name} raw={raw} spliced pos={pos} step={step}"
                    );
                    pos += chunk.len();
                }
            }
        }

        // 5. Explicit check for the documented `carried_cr_only` quirk: when `raw == true`,
        //    `state == ESC`, and `src` is `b"\r"` or `b"\r\n"`, `dst[0]` receives the escaped
        //    CR byte while `decode` returns `0` and updates `state`.
        for (input, expect_state) in [(&b"\r"[..], CR), (&b"\r\n"[..], LINE)] {
            let mut out = [0x55u8; 4];
            let mut state = DecoderState(ESC);
            let n = block::decode(kernel, true, input, &mut out, &mut state);
            assert_eq!(n, 0, "{name} carried_cr_only raw=true len={}", input.len());
            assert_eq!(out[0], b'\r'.wrapping_sub(106), "{name} dst[0]");
            assert_eq!(state, DecoderState(expect_state), "{name} state");

            // With `raw == false`, the byte is reported normally and `state` becomes `DATA`.
            let mut out_plain = [0x55u8; 4];
            let mut state_plain = DecoderState(ESC);
            let n_plain = block::decode(kernel, false, input, &mut out_plain, &mut state_plain);
            assert_eq!(n_plain, 1, "{name} raw=false ESC+{input:?}");
            assert_eq!(out_plain[0], b'\r'.wrapping_sub(106));
            assert_eq!(state_plain, DecoderState(DATA));

            // With `LINE_EQ`, the quirk does not trigger even for `raw == true`.
            let mut out_le = [0x55u8; 4];
            let mut state_le = DecoderState(LINE_EQ);
            let n_le = block::decode(kernel, true, input, &mut out_le, &mut state_le);
            assert_eq!(n_le, 1, "{name} raw=true LINE_EQ+{input:?}");
            assert_eq!(out_le[0], b'\r'.wrapping_sub(106));
            assert_eq!(state_le, DecoderState(expect_state));
        }
    }
}

#[test]
fn crc32_matches_rapidyenc() {
    let mut rng = Rng(0x1966);
    let data = rng.bytes(200_000);
    let (mut crc, mut pos) = (0, 0);
    while pos < data.len() {
        let chunk = &data[pos..(pos + rng.below(9000)).min(data.len())];
        crc = crate::crc32(crc, chunk);
        pos += chunk.len();
    }
    assert_eq!(crc, CRC_GOLDEN);
}

/// Long calls on data that changes character. The AVX2 kernel starts each call at a cache
/// line of the input, switches between two loops by how many bytes it removes, and stops
/// in the middle of a block at a control line.
#[test]
fn long_calls_match_rapidyenc() {
    let mut rng = Rng(0x1966_0002);
    let article = crate::encode(&Rng(1025).bytes(40_000), 128);
    let lines_only = crate::encode(&vec![0; 40_000], 128);
    let all_dots = encode_keeping_dots(&vec![4; 40_000], 128);
    let all_escaped = crate::encode(&vec![214; 20_000], 128);
    let few_escapes: Vec<u8> = (0..40_000)
        .map(|_| if rng.below(100) == 0 { 214 } else { 0 })
        .collect();
    let few_escapes = crate::encode(&few_escapes, 128);
    let parts: [&[u8]; 8] = [
        &lines_only,
        &article,
        &all_dots,
        &lines_only,
        &all_escaped,
        &few_escapes,
        &article,
        &lines_only,
    ];
    let mixed = wire_body(&parts.join(&b"\r\n"[..]));

    let kernels = block::available().into_iter();
    let kernels = kernels.map(|(name, kernel)| (name, Some(kernel)));
    for (name, kernel) in kernels.chain([("scalar", None)]) {
        let mut run = Run::new(name, kernel);
        for offset in 0..64 {
            run.whole(&mixed[offset..]);
        }
        run.stream(&mixed, &mut || (128 * 1024, mixed.len()));
        // The same call schedule for every kernel, whichever kernels ran before.
        let mut schedule = Rng(0x1966_0003);
        for limit in [70_000, 20_000, 5000] {
            run.chunks(&mixed, &mut schedule, limit);
        }
        // An end marker at every position of a block, after a long run of plain blocks.
        for at in 0..130 {
            for marker in [&b"\r\n=yend\r\n"[..], b"\r\n.\r\n", b"\r\n.=y", b"=\r\n"] {
                let wire = [&mixed[..8000 + at], marker, &mixed[..300]].concat();
                run.whole(&wire);
            }
        }
        assert_eq!(run.digest, LONG_CALLS_GOLDEN, "kernel {name}");
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config {
        cases: 128,
        rng_seed: proptest::test_runner::RngSeed::Fixed(1966),
        ..proptest::test_runner::Config::default()
    })]
    #[test]
    fn generated_calls_match_reference(
        wire in proptest::collection::vec(proptest::prop_oneof![
            3 => proptest::arbitrary::any::<u8>(),
            1 => proptest::sample::select(CHARSET.to_vec()),
        ], 0..2049),
        schedule in proptest::collection::vec((0usize..257, 0usize..257), 1..17),
    ) {
        let kernels = block::available().into_iter().map(|(name, kernel)| (name, Some(kernel)));
        for (name, kernel) in kernels.chain([("scalar", None)]) {
            let mut calls = schedule.iter().copied().cycle();
            let mut run = Run::new(name, kernel);
            run.stream(&wire, &mut || calls.next().expect("a nonempty schedule repeats"));
        }
    }

    #[test]
    fn generated_encodes_match_reference(
        data in proptest::collection::vec(proptest::prop_oneof![
            3 => proptest::arbitrary::any::<u8>(),
            1 => proptest::sample::select(vec![
                0u8.wrapping_sub(42),
                b'\r'.wrapping_sub(42),
                b'\n'.wrapping_sub(42),
                b'='.wrapping_sub(42),
                b'.'.wrapping_sub(42),
                b' '.wrapping_sub(42),
                b'\t'.wrapping_sub(42),
            ]),
        ], 0..4097),
        width in 1u16..=300,
        extra_cap in 0usize..=1024,
    ) {
        let expected = scalar::encode(&data, width);
        let kernels = encode::available().into_iter().map(|(name, kernel)| (name, Some(kernel)));
        for (name, kernel) in kernels.chain([("scalar", None)]) {
            let mut out = Vec::with_capacity(extra_cap);
            encode::encode_into(kernel, &data, width, &mut out);
            assert_eq!(out, expected, "encode kernel {name} width={width} len={}", data.len());
        }
    }
}
