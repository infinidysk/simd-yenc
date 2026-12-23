# Changelog

## [0.2.1](https://github.com/infinidysk/simd-yenc/compare/v0.2.0...v0.2.1) (2026-12-23)


### Performance Improvements

* **yenc:** accelerate decode() with SIMD kernels and SWAR fallback ([aa118df](https://github.com/infinidysk/simd-yenc/commit/aa118dfbca00e57677d4b2f04110055d2d455bbb))
* **yenc:** accelerate decode() with SIMD kernels and SWAR fallback ([0413bcc](https://github.com/infinidysk/simd-yenc/commit/0413bcc81412f30b8c90be5fa2c12d19b4b92ef7))
* **yenc:** replace AVX2 and NEON encoders with L1 expand-and-fold pipeline ([504ad13](https://github.com/infinidysk/simd-yenc/commit/504ad13e28fb500a6ac33e52069fb7c89e82b2c3))
* **yenc:** speed up AVX2 and NEON encoding by 1.3–4× and drop 2 MiB table ([a6dfcee](https://github.com/infinidysk/simd-yenc/commit/a6dfceebe189a8980ffb4769546b981b09854870))

## [0.2.0](https://github.com/infinidysk/simd-yenc/compare/v0.1.0...v0.2.0) (2026-12-07)


### Features

* add SIMD yEnc encoding and encode_into for x86-64 and arm64 ([e0e7f71](https://github.com/infinidysk/simd-yenc/commit/e0e7f71928cd042296af4eba202b6631e848ece9))
* **yenc:** add SIMD yEnc encoding for x86-64 and arm64 ([17b1e84](https://github.com/infinidysk/simd-yenc/commit/17b1e84a92205b31b9efef3a6eba3e4843deac4f))


### Bug Fixes

* **yenc:** avoid doubling close-fitting buffers in encode_into ([deec603](https://github.com/infinidysk/simd-yenc/commit/deec603dc136b5928af3cd27cc77b3e734d20052))


### Performance Improvements

* **yenc:** defer AVX2 dense encode table and skip SIMD reserve on short inputs ([ddcb0ad](https://github.com/infinidysk/simd-yenc/commit/ddcb0ad45895b2af088e450086c465a303587890))

## 0.1.0 (2026-12-07)


### Features

* fast yEnc decoding, encoding and CRC-32 with SIMD kernels ([21d4287](https://github.com/infinidysk/simd-yenc/commit/21d42871f8b23a40d26c4c9502b49ea271a768f3))
* yEnc decoding, encoding and CRC-32 with SIMD kernels ([77b5d3a](https://github.com/infinidysk/simd-yenc/commit/77b5d3adbf9a2871998aa013ad7474fc48982d74))


### Bug Fixes

* unescape a carried line-start '=' in decode ([9ad2528](https://github.com/infinidysk/simd-yenc/commit/9ad252886d9902f3deba965867de1c7debc900c0))
