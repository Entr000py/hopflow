# hopflow

[![CI](https://github.com/Entr000py/hopflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Entr000py/hopflow/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Entr000py/hopflow)](https://github.com/Entr000py/hopflow/releases)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

[English](README.md) | 简体中文

给 Python 实时语音服务用的零 GIL 流式音频前后处理引擎，纯 Rust 实现。

## 解决什么问题

用 Python 给 Whisper、Qwen3-ASR 或 Qwen3-TTS 写在线服务时，GPU 往往还没打满，外围音频胶水先出问题。几十路 WebSocket 并发下 `torchaudio` 和 `scipy` 抢 GIL 拖慢事件循环，静音段送进 Whisper 反复吐 `"Thank you"`，长流切块时间戳越飘越远，流式 TTS 分块边界带咔哒爆音。

`hopflow` 把这些对延迟敏感的 PCM 处理全搬进 Rust（`py.allow_threads` 释放 GIL），打成约 500 KB 的 `cp310-abi3` wheel，零外部系统库依赖，直接嵌进现有 PyTorch 或 vLLM 推理服务里，不碰你的模型代码。

```text
上行 Ingress: PCM (f32/i16/bytes) -> [48k 降噪 / 双麦波束] -> 重采样 -> 延迟对齐 VAD -> IngressSegment
下行 Egress:  TTS 分块 / 滑窗输出 -> Hann 或 sqrt-Hann 交叉淡入 -> 软限幅 + 去直流 -> 固定 20ms PCM
```

## 安装

可以直接从 [GitHub Releases](https://github.com/Entr000py/hopflow/releases) 下载 Linux（`manylinux`）、macOS ARM64、Windows x64 预编译 wheel（支持 Python 3.10+），或本机有 Rust 1.85+ 时直接源码安装：

```bash
pip install "git+https://github.com/Entr000py/hopflow.git"
```

## 快速上手

### ASR 上行

`IngressPipeline` 接收一维连续 `float32` 或 `int16` NumPy 数组以及小端 `int16` `bytes`，`enhancer` 支持 `"off"`、`"mono_wiener"` 和 `"dual_mic"`。开启 48 kHz 增强器时会自动编排前后重采样并扣除算法延迟，默认带 250 ms 预卷避免吞掉句首辅音。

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

### TTS 下行

`EgressPipeline` 首块音频零等待直接发射以压低首音延迟，后续分块支持 `"hann"`、`"sqrt_hann"`、`"linear"` 重叠相加平滑过渡，串联软限幅与去直流偏置，并整形为固定 20 ms 帧方便匀速发往客户端。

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

没有 GPU 也可以在本机 CPU 直接跑通内置的 Qwen3-TTS 流式示例：

```bash
python examples/qwen3_tts_stream.py --mock --window hann --verify-gates
```

## 核心实测数据

以下为 Apple M1（8 核，5 次交替试验）与 Colab NVIDIA L4 实测摘要。完整 6 组明细表、瓶颈剖面与复现命令见 [docs/benchmarks.md](docs/benchmarks.md) 与 [benchmarks/bench_qwen3_e2e.ipynb](benchmarks/bench_qwen3_e2e.ipynb)。

| 测试项 | 实测结果 |
| --- | --- |
| 上行 10 ms 单帧 P99（`48k mono_wiener -> 16k + VAD`） | **0.0168 ms**（RTF 0.0017） |
| 下行 20 ms 单块 P99（`24k Hann + 软限幅`） | **0.0011 ms** |
| 32 路 `asyncio` 并发对比 `torchaudio + scipy` | 饱和并发 CPU 降 **15.2 倍**，实时节拍降 **3.1 倍**（事件循环 P99 < 1.2 ms；64 路 0 超时块，对照组 6,374 块超时） |
| 60 秒静音与 `-48 dBFS` 低噪（`Whisper-v3-Turbo` 与 `Qwen3-ASR-0.6B`） | 幻觉率 **0.0%**（原始输入在两款模型上 4/4 窗口全部产生幻觉） |
| `Qwen3-TTS-12Hz-1.7B-Base` 流式输出（`emit_every_frames=4`） | 块边界跳变能量降 **89.2%**（4 帧上下文），UTMOS 较上游线性淡入高 **+0.23**（4.336 vs 4.104） |
| 5 分钟脉冲时间戳漂移（`48k/44.1k/24k -> 16k`） | 最大绝对误差 **<= 0.034 ms** |

## 使用提示

- 干净语音、带 BGM 或歌唱场景请设 `enhancer="off"`，避免频谱降噪破坏伴奏或人声细节。
- `mono_wiener` 与双麦后置滤波工作在 48 kHz（480 点帧移，10 ms OLA 延迟）。管线会自动处理前后重采样并裁剪起播延迟，准确延迟可通过 `total_delay_ms` 读取。
- 每个管线实例独占缓冲，无全局可变状态。会话切换或 barge-in 打断后调用 `.reset()` 即可零分配复位。

## 本地开发

```bash
cargo test --workspace
maturin develop --release
pytest -v
```

## 开源许可

采用 [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) 双重许可。纯 Rust 48 kHz 降噪与双麦模块改编自 `rust-mic-nr`，流式 TTS 分块交叉淡入与滑窗语义参考 `Qwen3-TTS-streaming`，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
