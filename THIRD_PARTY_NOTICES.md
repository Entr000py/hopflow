# Third-party notices

`hopflow` is dual-licensed under MIT OR Apache-2.0. See `LICENSE-MIT` and
`LICENSE-APACHE`.

This repository incorporates or adapts algorithms and design references from the
following upstream projects.

## `rust-mic-nr`

- Upstream repository: `https://github.com/Entr000py/rust-mic-nr`
- Reference commit: `093b8e208ada6196864216d731a7138bf44fd91e`
- License: MIT OR Apache-2.0 (see `upstream/rust-mic-nr/LICENSE`, `LICENSE-MIT`,
  `LICENSE-APACHE`, and this file)
- Copyright: Copyright (c) 2026 rust-mic-nr contributors
- Usage: Pure-Rust 48 kHz speech enhancement, dual-mic beamformer, coherence
  postfilter, and soft-limiting DSP algorithms adapted in
  `crates/hopflow-denoise/`. The crate replaces the scalar FFT with `realfft`
  while keeping per-sample MAE below `1e-5` against the read-only reference
  staged under `upstream/rust-mic-nr/`. Default `hopflow` wheels do not link or
  redistribute WebRTC native shared libraries.

## `Qwen3-TTS-streaming`

- Upstream repository: `https://github.com/dffdeeq/Qwen3-TTS-streaming`
- Reference commit: `13ef823ffe76aec4ac7e35d3fec28ecfc8d7427a`
- License: Apache-2.0
- Copyright: Copyright 2026 Alibaba Cloud and Qwen3-TTS-streaming contributors
- Usage: Reference design for streaming TTS chunk crossfade semantics and
  sliding-window token decoding (`emit_every_frames` and
  `decode_window_frames`) adapted in `crates/hopflow-core/`,
  `examples/qwen3_tts_stream.py`, and `benchmarks/bench_qwen3_e2e.ipynb`.

## Rust and Python dependencies

Direct and transitive Rust crate dependencies (including `rubato`, `realfft`,
`ringbuf`, `pyo3`, and `numpy`) are declared in `Cargo.toml` and `Cargo.lock`.
Python runtime dependencies are declared in `pyproject.toml`. Each dependency
remains subject to its own open-source license.
