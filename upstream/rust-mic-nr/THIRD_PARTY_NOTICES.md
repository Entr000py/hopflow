# Third-Party Notices

This repository’s **self-written** dual-mic pipeline (beamformer / postfilter /
voice enhance / FFT / engine) and the C ABI shim sources under `apm-c-shim/`
are licensed under MIT OR Apache-2.0 (see `LICENSE-MIT` and `LICENSE-APACHE`).

## WebRTC Audio Processing (optional, not vendored here)

When the Cargo feature `webrtc` is enabled (typically Android OEM builds),
`mic-nr-apm` links against a **prebuilt** `libwebrtc-audio-processing-*.so`
(and related runtime libraries such as `libc++_shared.so`) that live in the
**parent product tree**, not in this repository.

Those binaries and their headers are subject to the WebRTC / Chromium
third-party licenses (commonly BSD-style with additional notices). This repo
does **not** redistribute those `.so` files.

### Redistribution requirements

If you ship a binary that includes or dynamically links WebRTC Audio
Processing:

1. Retain the upstream WebRTC / Chromium `LICENSE` and `NOTICE` (or equivalent
   `THIRD_PARTY_NOTICES`) that accompany your prebuilt package.
2. Do not assume this repository’s MIT/Apache-2.0 grant covers the WebRTC
   shared libraries.
3. Host / CI builds use the default `stub` APM feature and do **not** require
   WebRTC binaries.

## Other dependencies

Rust crate dependencies are declared in `Cargo.toml` / `Cargo.lock` and carry
their own licenses (inspect with `cargo license` or similar when redistributing).
