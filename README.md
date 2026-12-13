# speech-pipe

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
