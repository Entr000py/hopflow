# hopflow

[English](README.md) | 简体中文

面向 Python 实时语音推理栈的零 GIL Rust 与 PyO3 流式音频引擎。

`hopflow` 将流式重采样、纯 Rust 语音增强、自适应 VAD 切块、采样点级精确时间戳与无爆音流式 TTS 拼接移出 Python GIL。默认 `cp310-abi3` wheel 无需外部系统动态库、无需 FFmpeg、无需内置神经网络推理运行时。

## 安装

直接从 GitHub Releases 下载适用于 Python 3.10 及以上的预编译 `cp310-abi3` wheel，或在本机使用 Rust 1.85 及以上版本从源码构建安装。

```bash
pip install "git+https://github.com/Entr000py/hopflow.git"
```

本地开发使用 `maturin` 可在虚拟环境中构建可编辑安装并运行测试。

```bash
pip install maturin pytest
maturin develop --release
pytest -q
```

## 快速上手

### 流式 ASR 上行处理

`IngressPipeline` 接受一维连续 `numpy.ndarray`（`float32` 或 `int16`）以及 little-endian `int16` `bytes`。所有 DSP 运算均在 `py.allow_threads` 内执行以释放 GIL。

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

### 流式 TTS 下行拼接与滑窗裁剪

`EgressPipeline` 采用两阶段低首音延迟发射，支持 `hann`、`sqrt_hann` 与 `linear` 三种交叉淡入窗，串联 `soft_limit` 与去直流偏置，并通过无锁环形缓冲整形为固定帧长。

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

无需 GPU 即可在本地 CPU 运行内置的 Qwen3-TTS 流式示例。

```bash
python examples/qwen3_tts_stream.py --mock --window hann --verify-gates
```

## 增强模式与算法延迟说明

请根据音频源类型选择对应的增强模式。

| 模式名 | 输入要求 | 底层实现 | 适用场景 |
| --- | --- | --- | --- |
| `off` | 任意支持采样率单声道 | 零开销直通 | 干净人声、背景音乐（BGM）或歌唱转写 |
| `mono_wiener` | 自动重采样至 48 kHz 单声道 | 16 频段维纳滤波与 300 至 3400 Hz `spp_bin` | 嘈杂环境单麦语音与在线语音 Agent |
| `dual_mic` | 48 kHz 双声道交错输入 | GCC-PHAT 延迟求和波束成形与可选后置滤波 | 桌面或端侧双麦定向拾音 |

- 处理干净人声、含背景音乐（BGM）或歌唱音频时请设置 `enhancer="off"`，避免频谱抑制破坏声学特征。
- `mono_wiener` 与双麦后置滤波固定运行在 48 kHz（480 点即 10 ms 重叠相加帧移）。`IngressPipeline` 会自动在 48 kHz 前后编排重采样，从输出波形中精确扣除组合算法延迟，并通过 `total_delay_samples` 与 `total_delay_ms` 透出准确延迟值。
- 长连接会话切换或语音打断（barge-in）后调用 `reset()` 即可零分配清零 `IngressPipeline`、`EgressPipeline` 与 `SlidingWindowStitcher` 内部状态。

## 基准实测

### 本地 Rust DSP 单帧耗时（Apple M1，8 核）

使用 `cargo run --release -p hopflow-core --example measure_p99` 复现。所有结果均为 5 次试验中位数，每次试验测量 5,000 帧且零错误。

| 基准项 | 帧预算 | 中位 P50 | 中位 P99 | P99 范围 | RTF（P99） |
| --- | --- | --- | --- | --- | --- |
| 上行 48 kHz `mono_wiener` 降采样至 16 kHz 加 VAD | 10 ms | 12.08 us | 0.0168 ms | 0.0155..0.1288 ms | 0.00168 |
| 下行 24 kHz Hann 交叉淡入加 `soft_limit` | 20 ms | 1.04 us | 0.0011 ms | 0.0011..0.0023 ms | 0.00006 |

上行 12.08 us 中位 P50 的各阶段耗时占比：`VoiceEnhancer` 占 9.54 us（79.0%），`rubato` `StreamingResampler` 占 2.29 us（19.0%），`VadSegmenter` 占 0.17 us（1.4%）。

### 本地 Python `asyncio` 并发与 GIL 释放（Apple M1，8 核）

使用 `python benchmarks/bench_asyncio_gil.py --mode both --concurrencies 16 32 64 --trials 5 --profile-stages --enforce-gates` 复现。对照组使用已调优的 `torchaudio.transforms.Resample`（`torch.set_num_threads(1)` 与 `torch.inference_mode()`）、向量化 `scipy.fft` 16 频段维纳降噪与 Python VAD。32 路 2.0 秒音频的纯单线程 DSP CPU 耗时为 `hopflow` 78.6 ms 对比 `torchaudio` 加 `scipy` 457.8 ms（5.82 倍加速）。

饱和 `asyncio` 并发（每流 3.0 秒音频，8 工作线程，5 次交替试验）：

| 并发路数 | 后端 | 中位墙钟（ms） | 事件循环 P99（ms） | 中位 CPU（ms） | 中位 Sys CPU（ms） | CPU 降低倍数 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 68.2 | 0.413 | 161.1 | 51.5 | 14.44x |
| 16 | `torchaudio_scipy` | 1159.8 | 1.624 | 2325.3 | 1461.0 | 1.00x |
| 32 | `hopflow` | 125.2 | 0.699 | 306.9 | 94.3 | 15.24x |
| 32 | `torchaudio_scipy` | 2333.9 | 1.608 | 4678.8 | 2944.5 | 1.00x |
| 64 | `hopflow` | 243.3 | 1.076 | 603.9 | 180.6 | 15.54x |
| 64 | `torchaudio_scipy` | 4646.4 | 1.696 | 9381.9 | 5915.2 | 1.00x |

实时 20 ms 节拍 `asyncio` 流式到达（每流 2.0 秒音频，8 工作线程，5 次交替试验）：

| 并发路数 | 后端 | 中位墙钟（ms） | 事件循环 P99（ms） | 中位 CPU（ms） | 超时块数 | CPU 降低倍数 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `hopflow` | 2001.1 | 0.769 | 572.9 | 0 | 2.92x |
| 16 | `torchaudio_scipy` | 2001.5 | 0.987 | 1671.2 | 0 | 1.00x |
| 32 | `hopflow` | 2003.6 | 1.177 | 909.2 | 0 | 3.08x |
| 32 | `torchaudio_scipy` | 2003.5 | 1.199 | 2801.4 | 0 | 1.00x |
| 64 | `hopflow` | 2006.5 | 1.235 | 1395.8 | 0 | 4.52x |
| 64 | `torchaudio_scipy` | 3187.7 | 1.641 | 6305.1 | 6374 | 1.00x |

在 Apple M1 实时节拍模式下，95% 空闲占空比会触发系统将 `hopflow` 线程调度到能效核（E-core）并抬高 `ru_utime`。饱和并发套件消除了空闲降频偏差，两组套件下 32 路事件循环 P99 均低于 2.0 ms，CPU 降低倍数均超过 3.0 倍。

### 端到端 ASR 与 TTS 真模型实测（Colab NVIDIA L4）

在 Colab L4 GPU 运行 `benchmarks/bench_qwen3_e2e.ipynb` 可完整复现。

ASR 静音幻觉测试（60 秒数字静音与 60 秒 `-48 dBFS` 稳态低噪）及 20 句 LibriSpeech（448 词）WER 对比：

| 模型 | 测试条件 | Raw | `hopflow(off)` | `hopflow(mono_wiener)` |
| --- | --- | --- | --- | --- |
| `Whisper-v3-Turbo` | 60 秒静音与低噪 | 4 个窗全部幻觉 | 0.0%（0 段） | 0.0%（0 段） |
| `Whisper-v3-Turbo` | 干净 48 kHz WER | 4.46% | 4.24% | 4.24% |
| `Whisper-v3-Turbo` | 带噪 8 dB SNR WER | 6.92% | 7.37% | 8.04% |
| `Whisper-v3-Turbo` | BGM 6 dB SNR WER | 6.47% | 6.70% | 5.80% |
| `Qwen3-ASR-0.6B` | 60 秒静音与低噪 | 4 个窗全部幻觉 | 0.0%（0 段） | 0.0%（0 段） |
| `Qwen3-ASR-0.6B` | 干净 48 kHz WER | 4.24% | 5.13% | 5.13% |
| `Qwen3-ASR-0.6B` | 带噪 8 dB SNR WER | 7.14% | 7.14% | 7.81% |
| `Qwen3-ASR-0.6B` | BGM 6 dB SNR WER | 6.25% | 6.25% | 6.25% |

`Qwen/Qwen3-TTS-12Hz-1.7B-Base` 流式保真测试（`emit_every_frames=4`，`torch.compile(mode="reduce-overhead")`，首块延迟 180.5 ms，RTF 0.509）：

| 指标 | 对照基线 | `hopflow(hann)` | `hopflow(sqrt_hann)` |
| --- | --- | --- | --- |
| 块边界跳变能量降幅（4 帧上下文） | 原始直接拼接 | 89.23% | 85.91% |
| UTMOS（80 帧上下文，`utmos22_strong`） | 上游线性 4.104（原始 4.475） | 4.336（较上游高 +0.232） | 4.334（较上游高 +0.230） |

### 确定性核心校验

运行 `cargo test --workspace` 可验证全部 110 项 Rust 测试，涵盖：

- 5 分钟合成脉冲在 48 kHz、44.1 kHz、24 kHz 与 16 kHz 间的时间戳对齐测试，最大绝对误差为 0.0208 ms 至 0.0337 ms。
- `hopflow-denoise` 四条增强链路相对 `upstream/rust-mic-nr` 的逐样本 MAE 回归测试，误差为 `1.90e-7` 至 `1.90e-6`。
- macOS ARM64 平台 release 版 `cp310-abi3` wheel 实测体积为 511.4 KB，低于 5 MB 门禁。

## 仓库目录结构

```text
hopflow/
	crates/
		hopflow-core/      # FrameFramer、SampleClock、rubato 重采样、VAD 与下行拼接
		hopflow-denoise/   # 纯 Rust 48 kHz 维纳降噪、双麦波束成形、后置滤波与 realfft
		hopflow-py/        # 极薄 PyO3 + rust-numpy 绑定
	python/hopflow/        # Python 包入口与 .pyi 类型存根
	tests/                 # Python 冒烟、管线、GIL 释放与示例校验测试
	examples/              # Qwen3-TTS 流式下行示例（支持 GPU 与 CPU --mock）
	benchmarks/            # asyncio 并发压测脚本与 Colab L4 端到端 Notebook
	docs/PRD.md            # v0.1 产品需求文档与量化验收门禁
	upstream/rust-mic-nr/  # 供 MAE 回归测试引用的只读上游对照源码
```

## 开源许可

本项目采用 MIT OR Apache-2.0 双重许可，详见 `LICENSE-MIT`、`LICENSE-APACHE` 与 `THIRD_PARTY_NOTICES.md`。
