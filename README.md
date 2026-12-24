# hopflow

[![CI](https://github.com/Entr000py/hopflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Entr000py/hopflow/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Entr000py/hopflow)](https://github.com/Entr000py/hopflow/releases)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

English | [简体中文](README.zh-CN.md)

Fast, zero-GIL streaming audio plumbing for Python ASR and TTS servers, written in Rust.

## Why

When you serve Whisper, Qwen3-ASR, or Qwen3-TTS behind FastAPI or `asyncio` WebSockets, the GPU is rarely what breaks first. `torchaudio` and `scipy` fight over the Python GIL across concurrent streams, silence windows make Whisper hallucinate `"Thank you"`, timestamps drift over long sessions, and raw streaming TTS chunks click at chunk boundaries.

`hopflow` puts that PCM plumbing in pure Rust (`py.allow_threads`), ships as a ~500 KB `cp310-abi3` wheel with zero native system dependencies, and leaves your PyTorch or vLLM code alone.

```text
Ingress: PCM (f32/i16/bytes) -> [48k denoise / dual-mic] -> resample -> delay-aligned VAD -> IngressSegment
Egress:  TTS chunks / sliding windows -> Hann or sqrt-Hann crossfade -> soft-limit + DC block -> 20ms PCM
```

## Install

Download a prebuilt wheel for Linux (`manylinux`), macOS ARM64, or Windows x64 from [GitHub Releases](https://github.com/Entr000py/hopflow/releases), or build from source (requires Rust 1.85+):

```bash
pip install "git+https://github.com/Entr000py/hopflow.git"
```

## Quickstart

### ASR ingress

`IngressPipeline` accepts 1D contiguous `float32` or `int16` NumPy arrays or little-endian `int16` `bytes`. Set `enhancer` to `"off"`, `"mono_wiener"`, or `"dual_mic"`. The pipeline resamples around the 48 kHz enhancer, trims algorithmic delay, and keeps 250 ms of pre-roll so leading consonants are not clipped.

```python
from hopflow import IngressPipeline

ingress = IngressPipeline(
    in_rate=48000,
    out_rate=16000,
    channels=1,
    enhancer="mono_wiener",
    pre_roll_ms=250,
    max_segment_sec=28.0,
)

for pcm_chunk in mic_stream():
    for seg in ingress.push(pcm_chunk):
        text = asr.transcribe(seg.pcm)
        print(f"[{seg.start_ms:.0f}..{seg.end_ms:.0f} ms] {text}")

for seg in ingress.flush():
    print(asr.transcribe(seg.pcm))
```

### TTS egress

`EgressPipeline` emits the first chunk immediately for low TTFA, crossfades chunk boundaries with `"hann"`, `"sqrt_hann"`, or `"linear"` windows without repeating overlap samples, soft-limits peaks, removes DC bias, and outputs fixed 20 ms frames.

```python
from hopflow import EgressPipeline, SlidingWindowStitcher

stitcher = SlidingWindowStitcher(
    emit_every_frames=4,
    decode_window_frames=80,
    samples_per_frame=1920,
)
egress = EgressPipeline(
    sample_rate=24000,
    crossfade_ms=10.0,
    window="hann",
    soft_limit=True,
    frame_ms=20.0,
)

for window_pcm in tts_decoder_windows():
    out = egress.push(stitcher.extract_step(window_pcm))
    if out.size > 0:
        await ws.send_bytes(out.tobytes())

tail = egress.flush()
if tail.size > 0:
    await ws.send_bytes(tail.tobytes())
```

Try the Qwen3-TTS streaming example locally on CPU without a GPU:

```bash
python examples/qwen3_tts_stream.py --mock --window hann --verify-gates
```

## Numbers

Highlights from Apple M1 (8 cores, 5 interleaved trials) and Colab NVIDIA L4. Full tables, stage breakdowns, and reproduction commands live in [docs/benchmarks.md](docs/benchmarks.md) and [benchmarks/bench_qwen3_e2e.ipynb](benchmarks/bench_qwen3_e2e.ipynb).

| Metric | Result |
| --- | --- |
| Ingress 10 ms frame P99 (`48k mono_wiener -> 16k + VAD`) | **0.0168 ms** (RTF 0.0017) |
| Egress 20 ms chunk P99 (`24k Hann + soft-limit`) | **0.0011 ms** |
| 32-stream `asyncio` vs `torchaudio + scipy` | **15.2x less CPU** saturated, **3.1x** paced (loop P99 < 1.2 ms; 0 late chunks at 64 streams vs 6,374 late for baseline) |
| 60 s silence and `-48 dBFS` noise (`Whisper-v3-Turbo` and `Qwen3-ASR-0.6B`) | **0.0% hallucination** (raw baseline hallucinated 4/4 windows on both models) |
| `Qwen3-TTS-12Hz-1.7B-Base` streaming (`emit_every_frames=4`) | **-89.2% boundary jump energy** (4-frame context), **+0.23 UTMOS** over upstream linear crossfade (4.336 vs 4.104) |
| 5-minute impulse timestamp drift (`48k/44.1k/24k -> 16k`) | **<= 0.034 ms** max error |

## Good to know

- Use `enhancer="off"` for clean audio, BGM, or singing. Spectral suppression helps noisy microphones, while passthrough leaves music and studio vocals untouched.
- `mono_wiener` and dual-mic postfiltering run at 48 kHz with a 480-sample hop (10 ms OLA delay). `IngressPipeline` handles pre/post resampling, trims startup delay from output waveforms, and exposes the exact offset via `total_delay_ms`.
- Each pipeline instance owns its buffers with zero global mutable state. Call `.reset()` on barge-in or session reuse without reallocating.

## Development

```bash
cargo test --workspace
maturin develop --release
pytest -v
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Pure-Rust 48 kHz enhancement and dual-mic modules are adapted from `rust-mic-nr`; streaming TTS crossfade and sliding-window semantics follow `Qwen3-TTS-streaming`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
