# hopflow

Zero-GIL Rust + PyO3 real-time speech pre/post-processing engine for streaming ASR and TTS (WIP).

## Staged upstream reference (`upstream/qwen3-tts-streaming/`)

Files under `upstream/qwen3-tts-streaming/` are copied verbatim without modification from `https://github.com/dffdeeq/Qwen3-TTS-streaming` at commit `13ef823ffe76aec4ac7e35d3fec28ecfc8d7427a` (Apache-2.0, see `upstream/qwen3-tts-streaming/LICENSE`).

Included reusable parts:

- `qwen_tts/core/models/modeling_qwen3_tts.py` (chunk crossfade `_crossfade`, reference window prefix `_add_ref_code_context`, `generate_fast`, `enable_streaming_optimizations`, `stream_generate_pcm`)
- `qwen_tts/core/tokenizer_12hz/optimized_decoder.py` (`CUDAGraphDecoder`, `compile_decoder`, `OptimizedStreamingDecoder`)
- `qwen_tts/inference/qwen3_tts_model.py` (`enable_streaming_optimizations`, `stream_generate_voice_clone`)
- `qwen_tts/inference/qwen3_tts_tokenizer.py` (streaming tokenizer decode bridge)
- `examples/test_streaming.py`, `examples/test_streaming_optimized.py`, `examples/test_optimized_no_streaming.py`, `examples/profile_talker.py` (streaming timing and CUDA Graph benchmarks)
- `LICENSE`, `README.md`, `pyproject.toml` (upstream license, parameters, and dependency metadata)

Excluded non-reusable assets: `assets/Qwen3_TTS.pdf`, `bogd-sample.wav`, `finetuning/`, `qwen_tts/cli/demo.py`, `qwen_tts/core/tokenizer_25hz/`, and `.github/`.

## Staged upstream reference (`upstream/rust-mic-nr/`)

Files under `upstream/rust-mic-nr/` are copied verbatim without modification from `https://github.com/Entr000py/rust-mic-nr` at commit `093b8e208ada6196864216d731a7138bf44fd91e` (MIT OR Apache-2.0, see `upstream/rust-mic-nr/LICENSE`, `LICENSE-MIT`, `LICENSE-APACHE`, and `THIRD_PARTY_NOTICES.md`).

Included reusable parts:

- `crates/mic-nr-core/` (`src/voice_enhance.rs` 16-band Wiener filter + `spp_bin` + sqrt-Hann OLA, `src/beamformer.rs`, `src/postfilter.rs`, `src/fft.rs`, `src/audio_utils.rs` including `soft_limit`, `src/config.rs`, `src/engine.rs`, `src/lib.rs`, `tests/engine_pipeline.rs`, `examples/process_silence.rs`, `Cargo.toml`)
- `crates/mic-nr-apm/` (`src/lib.rs` host `StubApm` and `ApmProcessor` trait required by `mic-nr-core`, `Cargo.toml`)
- `crates/mic-nr-tools/` (`src/lib.rs`, `src/bin/mic_nr_mae.rs`, `src/bin/mic_nr_process_wav.rs`, `src/bin/mic_nr_smoke.rs`, `tests/cli_bins.rs`, `Cargo.toml` — WAV I/O and host MAE regression reference tools)
- `LICENSE`, `LICENSE-MIT`, `LICENSE-APACHE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `Cargo.toml`, `rust-toolchain.toml`, `rustfmt.toml` (upstream license, notices, and workspace metadata)

Excluded non-reusable assets: `crates/mic-nr-ffi/`, `crates/mic-nr-jni/`, `crates/mic-nr-apm/build.rs`, `crates/mic-nr-apm/src/ffi.rs`, `crates/mic-nr-apm/src/webrtc_backend.rs`, `apm-c-shim/`, `include/mic_nr/mic_nr.h`, `docs/`, `.github/`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `Cargo.lock`, and `.gitignore`.
