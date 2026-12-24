# Benchmarks

All measurements below come from release builds (`opt-level = 3`, `lto = "thin"`) with zero errors and verified output counts.

## 1. Local Rust DSP latency

Machine: Apple M1 (8 cores), `cargo run --release -p hopflow-core --example measure_p99`.
Method: 5 trials per case, 500 warmup frames, 5,000 measured frames per trial.

| Pipeline | Frame budget | Median P50 | Median P99 | P99 range | RTF (P99) |
| --- | --- | --- | --- | --- | --- |
| Ingress (`48 kHz mono_wiener -> 16 kHz + VAD`) | 10 ms | 12.08 us | 0.0168 ms | 0.0155..0.1288 ms | 0.00168 |
| Egress (`24 kHz Hann crossfade + soft_limit`) | 20 ms | 1.04 us | 0.0011 ms | 0.0011..0.0023 ms | 0.00006 |

Stage share of the 12.08 us ingress P50:
- `VoiceEnhancer` (`hopflow-denoise` with cached `realfft` plans): 9.54 us (79.0%)
- `StreamingResampler` (`rubato` `FftFixedIn`, 48 kHz to 16 kHz): 2.29 us (19.0%)
- `VadSegmenter` (adaptive SNR, `spp_bin` sustain, pre-roll `ringbuf`): 0.17 us (1.4%)

## 2. Python `asyncio` concurrency and GIL release

Machine: Apple M1 (8 cores, loadavg `2.11 2.19 2.66`), Python 3.12.0, `numpy 2.5.5`, `scipy 1.18.1`, `torch 2.16.0` (`threads=1`, `inference_mode`), `torchaudio 2.11.1`.
Command:

```bash
python benchmarks/bench_asyncio_gil.py --mode both --concurrencies 16 32 64 --trials 5 --profile-stages --enforce-gates
```

Baseline runs pre-allocated `torchaudio.transforms.Resample(48000, 16000)` per stream, vectorized `scipy.fft` 16-band Wiener enhancement, and Python pre-roll/hangover VAD. Pure single-thread DSP CPU for 32 streams x 2.0 s audio (no `asyncio`) is 78.6 ms for `hopflow` vs 457.8 ms for `torchaudio + scipy` (5.82x speedup).

### Saturated `asyncio` concurrency (3.0 s per stream, 8 workers, 5 interleaved trials)

| Streams | Backend | Wall median (ms) | Loop P99 (ms) | Loop P99 range (ms) | CPU median (ms) | Sys CPU (ms) | CPU reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 68.2 | 0.413 | 0.379..0.500 | 161.1 | 51.5 | 14.44x |
| 16 | `torchaudio_scipy` | 1159.8 | 1.624 | 1.410..1.807 | 2325.3 | 1461.0 | 1.00x |
| 32 | `hopflow` | 125.2 | 0.699 | 0.631..0.854 | 306.9 | 94.3 | 15.24x |
| 32 | `torchaudio_scipy` | 2333.9 | 1.608 | 1.603..1.757 | 4678.8 | 2944.5 | 1.00x |
| 64 | `hopflow` | 243.3 | 1.076 | 0.876..5.225 | 603.9 | 180.6 | 15.54x |
| 64 | `torchaudio_scipy` | 4646.4 | 1.696 | 1.523..2.008 | 9381.9 | 5915.2 | 1.00x |

### Real-time 20 ms paced `asyncio` streaming (2.0 s per stream, 8 workers, 5 interleaved trials)

| Streams | Backend | Wall median (ms) | Loop P99 (ms) | Loop P99 range (ms) | CPU median (ms) | Late chunks | CPU reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 2001.1 | 0.769 | 0.700..2.074 | 572.9 | 0 | 2.92x |
| 16 | `torchaudio_scipy` | 2001.5 | 0.987 | 0.865..3.471 | 1671.2 | 0 | 1.00x |
| 32 | `hopflow` | 2003.6 | 1.177 | 0.911..1.700 | 909.2 | 0 | 3.08x |
| 32 | `torchaudio_scipy` | 2003.5 | 1.199 | 1.018..1.265 | 2801.4 | 0 | 1.00x |
| 64 | `hopflow` | 2006.5 | 1.235 | 1.086..3.298 | 1395.8 | 0 | 4.52x |
| 64 | `torchaudio_scipy` | 3187.7 | 1.641 | 1.536..7.649 | 6305.1 | 6374 | 1.00x |

Notes on limiters:
- Under 8 worker threads, `torchaudio_scipy` spends ~63% of its CPU in kernel time fighting over the Python GIL (2944.5 ms sys vs 94.3 ms for `hopflow` at 32 streams) and falls 59% behind real time at 64 streams (6,374 of 6,400 chunks late).
- On Apple M1 in paced mode, `hopflow`'s ~95% idle duty cycle causes macOS to schedule worker threads onto Efficiency cores, inflating `ru_utime` relative to saturated P-core execution. Both modes pass the 32-stream gates (`loop P99 < 2.0 ms`, `CPU reduction >= 3.0x`).

## 3. End-to-end ASR and TTS evaluation (Colab NVIDIA L4)

Reproduce with `benchmarks/bench_qwen3_e2e.ipynb` on a Colab L4 GPU.

### ASR silence hallucination and WER

Dataset: 60 s digital silence, 60 s `-48 dBFS` stationary noise, and 20 LibriSpeech `validation.clean` utterances (448 words) resampled to 48 kHz with 8 dB colored noise and 6 dB synthetic BGM variants.

| Model | Condition | Raw | `hopflow(off)` | `hopflow(mono_wiener)` |
| --- | --- | --- | --- | --- |
| `Whisper-v3-Turbo` | 60 s silence + low noise | 4/4 windows hallucinated | 0.0% (0 segments) | 0.0% (0 segments) |
| `Whisper-v3-Turbo` | Clean 48 kHz WER | 4.46% | 4.24% | 4.24% |
| `Whisper-v3-Turbo` | Noisy 8 dB SNR WER | 6.92% | 7.37% | 8.04% |
| `Whisper-v3-Turbo` | BGM 6 dB SNR WER | 6.47% | 6.70% | 5.80% |
| `Qwen3-ASR-0.6B` | 60 s silence + low noise | 4/4 windows hallucinated | 0.0% (0 segments) | 0.0% (0 segments) |
| `Qwen3-ASR-0.6B` | Clean 48 kHz WER | 4.24% | 5.13% | 5.13% |
| `Qwen3-ASR-0.6B` | Noisy 8 dB SNR WER | 7.14% | 7.14% | 7.81% |
| `Qwen3-ASR-0.6B` | BGM 6 dB SNR WER | 6.25% | 6.25% | 6.25% |

### Streaming TTS boundary smoothness and UTMOS

Model: `Qwen/Qwen3-TTS-12Hz-1.7B-Base` with `torch.compile(mode="reduce-overhead")`, `emit_every_frames=4`, 4 English prompts (5.1 to 8.2 s each). Mean TTFA is 180.5 ms and mean RTF is 0.509 on L4.

| Metric | Reference | `hopflow(hann)` | `hopflow(sqrt_hann)` |
| --- | --- | --- | --- |
| Chunk-boundary jump energy drop (4-frame context) | Raw concatenation | 89.23% (76.6%..97.4%) | 85.91% (69.5%..96.4%) |
| UTMOS (`utmos22_strong`, 80-frame context) | Upstream linear 4.104 (raw 4.475) | 4.336 (+0.232 vs upstream) | 4.334 (+0.230 vs upstream) |

## 4. Deterministic core checks

Run `cargo test --workspace` (110 Rust tests) and `pytest -v` (21 Python tests):

- Five-minute impulse timestamp alignment across 48 kHz, 44.1 kHz, 24 kHz, and 16 kHz: max absolute error 0.0208 ms to 0.0337 ms (gate `<= 1.0 ms`).
- `hopflow-denoise` per-sample MAE vs `upstream/rust-mic-nr` across all 4 chains: `1.90e-7` to `1.90e-6` (gate `< 1e-5`).
- Release `cp310-abi3` wheel size on macOS ARM64: 511.4 KB (gate `< 5 MB`).
