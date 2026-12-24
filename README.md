# hopflow

English | [简体中文](README.zh-CN.md)

Zero-GIL Rust and PyO3 streaming audio engine for Python ASR and TTS services.

`hopflow` moves streaming resampling, speech enhancement, adaptive VAD segmentation, sample-accurate timestamps, and overlap-add TTS stitching out of the Python GIL. Default `cp310-abi3` wheels require no external system libraries, no FFmpeg, and no neural inference runtime.

## Install

Install a prebuilt `cp310-abi3` wheel for Python 3.10 or newer from GitHub Releases, or build from source with Rust 1.85 or newer.

```bash
pip install "git+https://github.com/Entr000py/hopflow.git"
```

For local development with `maturin`, run the editable build inside a virtual environment.

```bash
pip install maturin pytest
maturin develop --release
pytest -q
```

## Quickstart

### Streaming ASR ingress

`IngressPipeline` accepts 1D contiguous `numpy.ndarray` (`float32` or `int16`) and little-endian `int16` `bytes`. All DSP work runs inside `py.allow_threads`.

```python
import numpy as np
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
		text = asr_model.transcribe(seg.pcm)
		print(seg.start_ms, seg.end_ms, seg.speech_prob, text)

for seg in ingress.flush():
	print(seg.start_ms, seg.end_ms, asr_model.transcribe(seg.pcm))
```

### Streaming TTS egress and sliding-window stitching

`EgressPipeline` emits the first chunk immediately for low time-to-first-audio, crossfades chunk boundaries with `hann`, `sqrt_hann`, or `linear` windows, applies `soft_limit` and a DC blocker, and shapes output into fixed-length frames.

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

for decoded_window in decoder_windows():
	step_pcm = stitcher.extract_step(decoded_window)
	out = egress.push(step_pcm)
	if out.size > 0:
		send_audio(out)

tail = egress.flush()
if tail.size > 0:
	send_audio(tail)
```

Run the included Qwen3-TTS streaming example locally on CPU without a GPU by passing `--mock`.

```bash
python examples/qwen3_tts_stream.py --mock --window hann --verify-gates
```

## Enhancer modes and algorithmic delay

Choose the enhancer mode according to your audio source.

| Mode | Input layout | Backend | When to use |
| --- | --- | --- | --- |
| `off` | Any supported rate, mono | Zero-overhead passthrough | Clean studio speech, background music, or singing ASR |
| `mono_wiener` | Auto-resampled to 48 kHz mono | 16-band Wiener enhancer with 300 to 3400 Hz `spp_bin` | Noisy single-mic speech and voice agents |
| `dual_mic` | 48 kHz stereo interleaved | GCC-PHAT delay-and-sum beamformer with optional postfilter | Desktop or edge dual-mic directional capture |

- Set `enhancer="off"` when transcribing clean speech with background music or singing so spectral suppression does not alter acoustic cues.
- `mono_wiener` and the dual-mic postfilter run at 48 kHz with a 480-sample (10 ms) overlap-add hop. `IngressPipeline` automatically inserts pre-resampling and post-resampling around 48 kHz, trims the combined algorithmic delay from output waveforms, and exposes the exact delay through `total_delay_samples` and `total_delay_ms`.
- Call `reset()` on `IngressPipeline`, `EgressPipeline`, or `SlidingWindowStitcher` between sessions or after barge-in to clear filter state without reallocating buffers.

## Benchmarks

### Local Rust DSP latency (Apple M1, 8 cores)

Regenerate with `cargo run --release -p hopflow-core --example measure_p99`. All numbers are 5-trial medians over 5,000 frames per trial with zero errors.

| Benchmark | Frame budget | Median P50 | Median P99 | P99 range | RTF (P99) |
| --- | --- | --- | --- | --- | --- |
| Ingress 48 kHz `mono_wiener` to 16 kHz plus VAD | 10 ms | 12.08 us | 0.0168 ms | 0.0155..0.1288 ms | 0.00168 |
| Egress 24 kHz Hann crossfade plus `soft_limit` | 20 ms | 1.04 us | 0.0011 ms | 0.0011..0.0023 ms | 0.00006 |

Stage share of the 12.08 us ingress P50 is 9.54 us (79.0%) in `VoiceEnhancer`, 2.29 us (19.0%) in `rubato` `StreamingResampler`, and 0.17 us (1.4%) in `VadSegmenter`.

### Local Python `asyncio` concurrency (Apple M1, 8 cores)

Regenerate with `python benchmarks/bench_asyncio_gil.py --mode both --concurrencies 16 32 64 --trials 5 --profile-stages --enforce-gates`. Baseline uses tuned `torchaudio.transforms.Resample` (`torch.set_num_threads(1)`, `torch.inference_mode()`) plus vectorized `scipy.fft` 16-band spectral Wiener denoising and Python VAD. Pure single-thread DSP CPU for 32 streams over 2.0 s of audio is 78.6 ms for `hopflow` and 457.8 ms for `torchaudio` plus `scipy` (5.82x speedup).

Saturated `asyncio` concurrency (3.0 s per stream, 8 worker threads, 5 interleaved trials):

| Streams | Backend | Wall median (ms) | Event-loop P99 (ms) | CPU median (ms) | Sys CPU (ms) | CPU reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 68.2 | 0.413 | 161.1 | 51.5 | 14.44x |
| 16 | `torchaudio_scipy` | 1159.8 | 1.624 | 2325.3 | 1461.0 | 1.00x |
| 32 | `hopflow` | 125.2 | 0.699 | 306.9 | 94.3 | 15.24x |
| 32 | `torchaudio_scipy` | 2333.9 | 1.608 | 4678.8 | 2944.5 | 1.00x |
| 64 | `hopflow` | 243.3 | 1.076 | 603.9 | 180.6 | 15.54x |
| 64 | `torchaudio_scipy` | 4646.4 | 1.696 | 9381.9 | 5915.2 | 1.00x |

Real-time 20 ms paced `asyncio` streaming (2.0 s per stream, 8 worker threads, 5 interleaved trials):

| Streams | Backend | Wall median (ms) | Event-loop P99 (ms) | CPU median (ms) | Late chunks | CPU reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 2001.1 | 0.769 | 572.9 | 0 | 2.92x |
| 16 | `torchaudio_scipy` | 2001.5 | 0.987 | 1671.2 | 0 | 1.00x |
| 32 | `hopflow` | 2003.6 | 1.177 | 909.2 | 0 | 3.08x |
| 32 | `torchaudio_scipy` | 2003.5 | 1.199 | 2801.4 | 0 | 1.00x |
| 64 | `hopflow` | 2006.5 | 1.235 | 1395.8 | 0 | 4.52x |
| 64 | `torchaudio_scipy` | 3187.7 | 1.641 | 6305.1 | 6374 | 1.00x |

On Apple M1, the 95% idle duty cycle in paced mode moves `hopflow` threads to Efficiency cores and inflates `ru_utime`. The saturated suite removes idle DVFS bias while both suites keep 32-stream event-loop P99 below 2.0 ms and CPU reduction above 3.0x.

### End-to-end ASR and TTS evaluation (Colab NVIDIA L4)

Regenerate by running `benchmarks/bench_qwen3_e2e.ipynb` on a Colab L4 GPU.

ASR silence hallucination (60 s digital silence and 60 s `-48 dBFS` stationary noise) and WER on 20 LibriSpeech utterances (448 words):

| Model | Condition | Raw | `hopflow(off)` | `hopflow(mono_wiener)` |
| --- | --- | --- | --- | --- |
| `Whisper-v3-Turbo` | 60 s silence and low noise | 4 of 4 windows hallucinated | 0.0% (0 segments) | 0.0% (0 segments) |
| `Whisper-v3-Turbo` | Clean 48 kHz WER | 4.46% | 4.24% | 4.24% |
| `Whisper-v3-Turbo` | Noisy 8 dB SNR WER | 6.92% | 7.37% | 8.04% |
| `Whisper-v3-Turbo` | BGM 6 dB SNR WER | 6.47% | 6.70% | 5.80% |
| `Qwen3-ASR-0.6B` | 60 s silence and low noise | 4 of 4 windows hallucinated | 0.0% (0 segments) | 0.0% (0 segments) |
| `Qwen3-ASR-0.6B` | Clean 48 kHz WER | 4.24% | 5.13% | 5.13% |
| `Qwen3-ASR-0.6B` | Noisy 8 dB SNR WER | 7.14% | 7.14% | 7.81% |
| `Qwen3-ASR-0.6B` | BGM 6 dB SNR WER | 6.25% | 6.25% | 6.25% |

Streaming TTS fidelity on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`emit_every_frames=4`, `torch.compile(mode="reduce-overhead")`, TTFA 180.5 ms, RTF 0.509):

| Metric | Reference | `hopflow(hann)` | `hopflow(sqrt_hann)` |
| --- | --- | --- | --- |
| Chunk-boundary jump energy drop (4-frame context) | Raw concatenation | 89.23% | 85.91% |
| UTMOS (80-frame context, `utmos22_strong`) | Upstream linear 4.104 (raw 4.475) | 4.336 (+0.232 vs upstream) | 4.334 (+0.230 vs upstream) |

### Deterministic core verification

Run `cargo test --workspace` to verify all 110 Rust tests, including:

- Five-minute impulse timestamp alignment across 48 kHz, 44.1 kHz, 24 kHz, and 16 kHz with max absolute error between 0.0208 ms and 0.0337 ms.
- `hopflow-denoise` per-sample MAE parity against `upstream/rust-mic-nr` between `1.90e-7` and `1.90e-6` across all four enhancement chains.
- Release `cp310-abi3` wheel size of 511.4 KB on macOS ARM64, well below the 5 MB budget.

## Repository layout

```text
hopflow/
	crates/
		hopflow-core/      # Framer, SampleClock, rubato resampler, VAD, egress stitching
		hopflow-denoise/   # Pure-Rust 48 kHz Wiener enhancer, beamformer, postfilter, realfft
		hopflow-py/        # Thin PyO3 + rust-numpy bindings
	python/hopflow/        # Python package entry point and .pyi type stubs
	tests/                 # Python smoke, pipeline, GIL release, and example tests
	examples/              # Qwen3-TTS streaming egress example (GPU and --mock CPU)
	benchmarks/            # asyncio concurrency benchmark and Colab L4 E2E notebook
	docs/PRD.md            # v0.1 product requirements and acceptance gates
	upstream/rust-mic-nr/  # Read-only reference oracle for MAE regression tests
```

## License

Dual-licensed under MIT OR Apache-2.0. See `LICENSE-MIT`, `LICENSE-APACHE`, and `THIRD_PARTY_NOTICES.md`.
