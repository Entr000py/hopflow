# Third-Party Notices

`hopflow` is dual-licensed under MIT OR Apache-2.0 (see `LICENSE-MIT` and
`LICENSE-APACHE`).

This repository incorporates or adapts algorithms and reference sources from the
following upstream projects:

## `rust-mic-nr`

- Upstream repository: `https://github.com/Entr000py/rust-mic-nr`
- Staged commit: `093b8e208ada6196864216d731a7138bf44fd91e`
- License: MIT OR Apache-2.0 (see `upstream/rust-mic-nr/LICENSE`, `LICENSE-MIT`,
  `LICENSE-APACHE`, and `THIRD_PARTY_NOTICES.md`)
- Copyright: Copyright (c) 2026 rust-mic-nr contributors
- Usage: Pure-Rust 48 kHz speech enhancement, dual-mic beamformer/postfilter,
  real FFT, and soft-limiting DSP algorithms staged under `upstream/rust-mic-nr/`
  and adapted in `crates/hopflow-denoise/`. Default `hopflow` wheels do **not**
  link or redistribute WebRTC native shared libraries.

## `Qwen3-TTS-streaming`

- Upstream repository: `https://github.com/dffdeeq/Qwen3-TTS-streaming`
- Staged commit: `13ef823ffe76aec4ac7e35d3fec28ecfc8d7427a`
- License: Apache-2.0 (see `upstream/qwen3-tts-streaming/LICENSE`)
- Copyright: Copyright 2026 Alibaba Cloud / Qwen3-TTS-streaming contributors
- Usage: Read-only streaming TTS reference staged under
  `upstream/qwen3-tts-streaming/` for chunk crossfade and sliding-window
  stitching semantics.

## Rust and Python Dependencies

Direct and transitive Rust crate dependencies are declared in `Cargo.toml` /
`Cargo.lock`, and Python dependencies are declared in `pyproject.toml`. Each
dependency remains subject to its own open-source license.
