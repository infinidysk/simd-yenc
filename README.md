# simd-yenc

[![crates.io](https://img.shields.io/crates/v/simd-yenc.svg)](https://crates.io/crates/simd-yenc)
[![docs.rs](https://img.shields.io/docsrs/simd-yenc)](https://docs.rs/simd-yenc)
[![CI](https://github.com/infinidysk/simd-yenc/actions/workflows/ci.yml/badge.svg)](https://github.com/infinidysk/simd-yenc/actions/workflows/ci.yml)

Fast yEnc decoding, yEnc encoding and CRC-32 in Rust, with SIMD kernels for x86-64 (SSE2 to AVX-512 VBMI2) and arm64 (NEON).

simd-yenc is a Rust port of the algorithm of [rapidyenc](https://github.com/animetosho/rapidyenc), the decoder behind SABnzbd's sabctools. It gives the same output as rapidyenc. It has no C or C++ code and no build script.

## Usage

```toml
[dependencies]
simd-yenc = "0.2"
```

```rust
use simd_yenc::{DecoderState, crc32, decode_incremental};

/// Decodes one yEnc article payload (after the `=ybegin` and optional `=ypart` header
/// lines, still dot-stuffed and ending in `=yend` or `.\r\n`) and returns the data with
/// its CRC-32.
fn decode_article(payload: &[u8]) -> (Vec<u8>, u32) {
    let mut out = Vec::with_capacity(payload.len());
    let mut state = DecoderState::default();
    let (_consumed, _end) = decode_incremental(payload, &mut out, &mut state);
    let crc = crc32(0, &out);
    (out, crc)
}
```

`decode_incremental` also works on chunks as they arrive from the socket: keep the `DecoderState` between calls and reserve space in the output `Vec` first.

### Building for size

Cargo's default release profile already uses `opt-level = 3`. If you use `opt-level = "s"` or `"z"` to reduce binary size, encoding and decoding can slow down.

To keep simd-yenc at level 3, add this [package override](https://doc.rust-lang.org/cargo/reference/profiles.html#overrides) to the `Cargo.toml` at the root of your workspace.

```toml
[profile.release.package.simd-yenc]
opt-level = 3
```

The override can make the binary larger. Compare throughput and binary size with and without it.

## API

| Function | What it does |
|---|---|
| `decode_incremental` | Decodes a dot-stuffed NNTP article body with the fastest SIMD kernel for the CPU. Stops at a `=y` control line or the NNTP terminator. |
| `decode` | Decodes any chunk of yEnc data, with or without dot-stuffing, using the fastest SIMD kernel for the CPU (SWAR scalar code for inputs under 64 bytes and other targets). Does not stop at end markers. |
| `encode` | Encodes data as yEnc body lines with the fastest SIMD kernel for the CPU (`line_size >= 12` on arm64 and AVX2, `>= 16` on other x86-64 tiers; shorter lines and short inputs use scalar code). |
| `encode_into` | Appends yEnc body lines to an existing `Vec<u8>` with the fastest SIMD kernel for the CPU (scalar for shorter lines and short inputs), writing directly into spare capacity without growing a buffer that already fits. |
| `crc32` | Continues a standard CRC-32 (IEEE, as yEnc and PAR2 use it) with the fastest implementation for the CPU. |

## Kernels

simd-yenc picks the kernels at run time, on first use.

| CPU | Decode kernel | Encode kernel |
|---|---|---|
| x86-64 with AVX-512 VBMI2 (Ice Lake, Zen 4 and newer) | `vbmi2` | `vbmi2` |
| x86-64 with AVX2 | `avx2` | `avx2` |
| x86-64 with AVX | `avx` | `avx` |
| x86-64 with SSSE3 | `ssse3-popcnt`, `ssse3` without `popcnt`, or `ssse3-popcnt-ahead` on Tremont | `ssse3-popcnt`, or `ssse3` without `popcnt` |
| x86-64 without SSSE3, or with a slow byte shuffle (Bonnell, Saltwell, Silvermont, AMD Bobcat) | `sse2` | `sse2` |
| arm64 | `neon` | `neon` |
| other targets | scalar | scalar |

| CPU | CRC-32 |
|---|---|
| x86-64 with `VPCLMULQDQ` | `crc32fast` |
| x86-64 with `PCLMULQDQ` | rapidyenc's fold loop, or `crc32fast` on the CPUs where it measured faster (Skylake to Cascade Lake, Tremont) |
| arm64 with `PMULL` | `crc32fast` |
| arm64 with `crc` and without `PMULL` | one chain of `crc32x` instructions |
| other CPUs and targets | `crc32fast` |

## Benchmarks

Speed in MB/s (10<sup>6</sup> bytes per second) on one core. Each row runs rapidyenc and simd-yenc in the same process, one after the other, on the same generated data. rapidyenc is at commit [`d223ecc`](https://github.com/animetosho/rapidyenc/commit/d223ecc92aa20e95e86827f341a7019ba7b62ecb), built with its own CMake flags. Decode and encode speeds count the unencoded payload bytes. The first table for each CPU times `decode_incremental` and `crc32`.

### Apple M4 Pro (arm64, NEON)

| Workload | rapidyenc | simd-yenc | simd-yenc / rapidyenc |
|---|---:|---:|---:|
| Article decode, 128 KiB reads | 9,914 | 17,875 | **1.80×** |
| Article decode, 16 KiB reads | 9,684 | 17,244 | **1.78×** |
| Article decode, 4 KiB reads | 8,989 | 16,683 | **1.86×** |
| Article decode, 1460-byte reads | 7,267 | 14,208 | **1.96×** |
| Article decode, 1 KiB reads | 6,829 | 13,495 | **1.98×** |
| Decode then CRC-32, 128 KiB reads | 5,494 | 14,886 | **2.71×** |
| No escapes, line breaks only | 16,194 | 24,391 | **1.51×** |
| Every byte escaped | 6,168 | 9,799 | **1.59×** |
| Twice the escape rate | 10,915 | 16,500 | **1.51×** |
| 4 KiB articles, each one different | 8,811 | 14,803 | **1.68×** |
| Every line starts with a stuffed dot | 9,683 | 22,299 | **2.30×** |
| CRC-32, 128 KiB chunks | 11,970 | 101,446 | **8.48×** |
| CRC-32, 64 KiB chunks | 11,956 | 100,569 | **8.41×** |
| CRC-32, 1 KiB chunks | 11,828 | 44,623 | **3.77×** |
| CRC-32, 32-byte chunks | 9,056 | 9,870 | **1.09×** |

### Intel Core Ultra 7 258V (x86-64, Lion Cove P-core, AVX2)

| Workload | rapidyenc | simd-yenc | simd-yenc / rapidyenc |
|---|---:|---:|---:|
| Article decode, 128 KiB reads | 13,982 | 22,884 | **1.64×** |
| Article decode, 16 KiB reads | 13,444 | 22,050 | **1.64×** |
| Article decode, 4 KiB reads | 12,026 | 20,510 | **1.71×** |
| Article decode, 1460-byte reads | 8,864 | 15,919 | **1.80×** |
| Article decode, 1 KiB reads | 8,459 | 14,663 | **1.73×** |
| Decode then CRC-32, 128 KiB reads | 11,159 | 18,333 | **1.64×** |
| No escapes, line breaks only | 27,052 | 31,449 | **1.16×** |
| Every byte escaped | 10,711 | 11,999 | **1.12×** |
| Twice the escape rate | 16,638 | 22,229 | **1.34×** |
| 4 KiB articles, each one different | 10,418 | 18,092 | **1.74×** |
| Every line starts with a stuffed dot | 13,515 | 21,806 | **1.61×** |
| CRC-32, 128 KiB chunks | 54,577 | 91,593 | **1.68×** |
| CRC-32, 64 KiB chunks | 54,265 | 91,465 | **1.69×** |
| CRC-32, 1 KiB chunks | 31,794 | 47,849 | **1.50×** |
| CRC-32, 32-byte chunks | 2,228 | 4,821 | **2.16×** |

`decode`, which does not look for the end of the article. Dot-stuffed rows use `raw = true`:

| `decode` workload | rapidyenc | simd-yenc | simd-yenc / rapidyenc |
|---|---:|---:|---:|
| Dot-stuffed, whole article | 15,184 | 22,764 | **1.50×** |
| Dot-stuffed, 4 KiB chunks | 13,098 | 20,482 | **1.56×** |
| Dot-stuffed, 1 KiB chunks | 9,483 | 15,200 | **1.60×** |
| Dot-stuffed, 48-byte chunks | 1,519 | 1,535 | **1.01×** |
| Dot-stuffed, no escapes | 33,115 | 31,892 | **0.96×** |
| Dot-stuffed, every byte escaped | 11,759 | 12,097 | **1.03×** |
| Dot-stuffed, twice the escape rate | 18,447 | 22,394 | **1.21×** |
| Not dot-stuffed, whole article | 16,220 | 27,829 | **1.72×** |
| Not dot-stuffed, 4 KiB chunks | 13,578 | 25,771 | **1.90×** |
| Not dot-stuffed, 1 KiB chunks | 9,412 | 20,344 | **2.16×** |
| Not dot-stuffed, 48-byte chunks | 1,307 | 1,583 | **1.21×** |
| Not dot-stuffed, no escapes | 36,291 | 37,849 | **1.04×** |
| Not dot-stuffed, every byte escaped | 12,113 | 14,851 | **1.23×** |
| Not dot-stuffed, twice the escape rate | 19,670 | 26,902 | **1.37×** |

`encode_into`, with 128-byte lines unless the row says otherwise:

| `encode_into` workload | rapidyenc | simd-yenc | simd-yenc / rapidyenc |
|---|---:|---:|---:|
| Article, 128-byte lines | 8,830 | 13,089 | **1.48×** |
| Article, 256-byte lines | 11,248 | 15,290 | **1.36×** |
| 4 KiB articles, each one different | 7,793 | 12,414 | **1.59×** |
| No escapes | 14,930 | 43,117 | **2.89×** |
| Every byte escaped | 6,942 | 12,307 | **1.77×** |
| Twice the escape rate | 6,065 | 13,065 | **2.15×** |

On the same laptop with the Speculative Store Bypass Disable (SSBD) mitigation on, every `decode_incremental` row is between 1.02× and 1.74×, and every `decode` row is between 0.99× and 1.98×.

## Testing

- The tests compare every decode call of every kernel the CPU supports with the scalar decoder, on fixed cases and on generated inputs (proptest): the output, the consumed count and the carried state.
- Digests of the fixed cases were recorded while each call was also compared with rapidyenc, so the tests keep rapidyenc's results as the reference.
- CI runs the tests on x86-64 Linux, arm64 Linux, macOS, Windows and a target without SIMD, and on 14 Intel CPU models from Pentium 4 to Sapphire Rapids in [Intel SDE](https://www.intel.com/content/www/us/en/developer/articles/tool/software-development-emulator.html). Each model must pick its expected kernel.
- `unsafe` is limited to the SIMD intrinsics and the writes into the spare capacity of the output `Vec`. Every `unsafe` block states why it is sound.

## Minimum Rust version

Rust 1.94. Raising it is a minor version change while simd-yenc is below 1.0.

## Credits

The decoder and encoder algorithms and the x86 CRC-32 fold loop come from [rapidyenc](https://github.com/animetosho/rapidyenc) by animetosho, released into the public domain (CC0). simd-yenc started as the yEnc crate of [infinidysk](https://github.com/infinidysk/infinidysk).

## License

[MIT](LICENSE)
