# hopflow v0.1 产品需求文档（PRD）

| 字段 | 内容 |
| --- | --- |
| 产品名称 | `hopflow` |
| 文档版本 | v0.1 |
| 状态 | Draft |
| 仓库地址 | `https://github.com/Entr000py/hopflow` |
| 目标形态 | 纯 Rust 核心库加 PyO3 与 maturin Python 扩展包（Python 3.10 及以上） |
| 开源许可 | MIT OR Apache-2.0（兼容上游 `rust-mic-nr` 与 `Qwen3-TTS-streaming`） |

## 1. 产品概述与核心问题

`hopflow` 是面向 Python 实时语音推理栈的零 GIL 流式音频前后处理引擎。开发者通过 `pip install hopflow` 即可在 `Qwen3-ASR`、`Qwen3-TTS`、`faster-whisper`、`vLLM-Omni` 或 `SGLang-Omni` 服务中接入低延迟重采样、纯 Rust 降噪增强、静音抑制分块、精确采样点时钟与无爆音流式拼接。

当前 Python 实时语音服务在音频进出 GPU 前后普遍存在五类工程故障。

- Python 主线程执行重采样、滤波与分块拼接会抢占 GIL，高并发 WebSocket 场景下抬高协程事件循环 P99 延迟。
- `torchaudio` 在线重采样吞吐比离线或原生 DSP 慢约 10 倍，且跨块调用易在边界引入相位不连续。
- 静音段直接送入 Whisper 类模型会产生高频幻觉文本，固定 30 秒机械切块会截断词尾并引入时间戳累积漂移。
- 流式 TTS 分块输出存在边界咔哒声、首包前导静音拖慢首音延迟（TTFA）以及分段响度跳变。
- 现有 Rust 语音项目要么试图重写整个 ML 运行时（如 `voxr`），要么只覆盖离线数据清洗（如 `AeroSieve`）或单一模型封装（如 `hush`），缺少零侵入嵌入现有 PyTorch 推理栈的轻量前后处理引擎。

`hopflow` 整合了两项已验证的内部技术资产，避免从零重复造轮子。

1. 复用 `Entr000py/rust-mic-nr` 的纯 Rust 48 kHz DSP 核心（`mic-nr-core`），包括单通道 `VoiceEnhancer`（16 频段维纳滤波、先验 SNR、300 至 3400 Hz 逐频点语音存在概率 `spp_bin`、480 点 10 ms 帧移 sqrt-Hann OLA）、双麦 `beamformer` 与 `postfilter`、纯 Rust `real_fft` 以及 `soft_limit`。
2. 复用 `upstream/qwen3-tts-streaming/` 中已归档的流式 TTS 输出机制，将 `modeling_qwen3_tts.py` 中的线性分块交叉淡入 `_crossfade` 升级为可配置 Hann 或 sqrt-Hann 重叠相加，并抽象 `emit_every_frames` 与 `decode_window_frames` 的滑窗尾段拼接逻辑。

## 2. 目标用户与使用场景

### 2.1 核心用户画像

1. **实时语音 Agent 与推理服务工程师**。使用 Python 搭建 `Qwen3-ASR`、`Qwen3-TTS`、`faster-whisper`、`vLLM-Omni` 或 `SGLang-Omni` 在线服务，需要处理 16 至 64 路并发 WebSocket 音频流，希望把 CPU 密集型 DSP 移出 GIL 而不改变现有 GPU 推理框架。
2. **端侧与桌面双麦语音应用开发者**。设备端采集 48 kHz 单麦或双麦 PCM 流，需要在送入 16 kHz ASR 前完成低延迟波束成形、降噪、降采样与无漂移切块，或直接以 Rust crate 形态集成到原生程序。

### 2.2 非目标用户

- 离线 TB 级训练语料清洗与分片团队（更适合 `AeroSieve` 或离线 `ffmpeg` 批处理）。
- 寻求内置模型权重、一键启动 WebUI 或完整聊天应用的终端用户（更适合 `FunASR`、`WhisperLiveKit` 或 `speaches`）。

## 3. v0.1 范围边界与非目标

为保证单人在 4 周内交付高质量 v0.1，以下能力明确排除在 v0.1 之外。

- 不内置任何神经网络推理框架，不替代 PyTorch、vLLM、SGLang 或 ONNX Runtime。
- 不做容器解封装（MP3、MP4、OGG、M4A）与 FFmpeg 绑定，核心库只接受内存 PCM 数据。
- 不提供 HTTP 或 WebSocket 服务器、声卡采集驱动（`cpal`）或图形界面。
- 默认发布的 Python wheel 不强依赖 `onnxruntime` 或预编译 WebRTC `.so` 二进制库，避免跨平台 ABI 冲突与包体膨胀。

## 4. 功能需求

所有需求按优先级划分为 P0（v0.1 发布必须完成）与 P1（v0.2 规划）。

### 4.1 边界接入与零 GIL 执行（P0）

- Python 入口接受一维连续 `numpy.ndarray`（`float32` 或 `int16`）以及原始 `bytes`（little-endian `int16`）。
- 入口层一次性校验采样率、声道数（`1` 或 `2`）与数组连续性，非法参数直接抛出 `ValueError`，内部核心信任已校验类型。
- 内部统一使用 `f32` 采样点（范围 `-1.0` 至 `1.0`），全部 DSP 运算在 `py.allow_threads` 中执行以释放 GIL。
- 输出通过 `rust-numpy` 直接返回 `numpy.ndarray`，避免 Python 列表拷贝。

### 4.2 固定帧移汇聚与采样点级时钟账本（P0）

- 内置 `FrameFramer` 将上游任意长度分片（例如 20 ms WebSocket 包或变长 Codec 输出）汇聚为下游算子要求的固定帧长（例如 48 kHz 下 480 点即 10 ms，16 kHz 下 160 点即 10 ms）。
- 全局使用单调递增的 `u64` 采样点计数器替代浮点秒，消除长流浮点误差。
- 时钟账本必须显式扣除重采样滤波器群延迟（`rubato` `output_delay`）与 `VoiceEnhancer` 固有的一帧移（480 点）OLA 延迟，确保输出时间戳与原始音频对齐。

### 4.3 预分配流式重采样（P0）

- 基于 `rubato` 预分配缓冲实现热路径零堆分配的流式重采样，支持 48000、44100、24000 与 16000 Hz 之间任意常用组合。
- 管线初始化时根据所选增强器的原生采样率自动编排顺序。选择 48 kHz 增强器（`mono_wiener` 或 `dual_mic`）时先在 48 kHz 增强再降采样至 16 kHz，不要求用户手动排序。

### 4.4 可插拔语音增强与双麦接入（P0）

定义纯 Rust 增强契约，默认提供三种运行模式，无需任何外部 C++ 动态库。

| 模式名 | 输入要求 | 底层实现来源 | 适用场景 |
| --- | --- | --- | --- |
| `off` | 任意采样率单声道 | 零开销直通 | 干净语音、带背景音乐（BGM）或歌唱 ASR（避免破坏声学特征） |
| `mono_wiener` | 自动重采样至 48 kHz 单声道 | `mic-nr-core` `VoiceEnhancer`（16 频段维纳滤波加频谱倾斜） | 嘈杂环境单麦语音转写与语音 Agent 上行 |
| `dual_mic` | 48 kHz 双声道交错输入 | `mic-nr-core` `beamformer` 与可选 `postfilter`（主机端 APM 走直通 stub） | 端侧、桌面或硬件双麦定向拾音 |

`mono_wiener` 模式必须透出 `VoiceEnhancer` 在 300 至 3400 Hz 频段计算的逐帧平均语音存在概率（来自 `spp_bin`），作为上行默认 VAD 的零额外算力信号源。

### 4.5 零外部依赖 VAD 切块与预卷缓冲（P0）

- 使用固定容量 `ringbuf` 保留可配置预卷时长（默认 250 ms），语音触发时自动补齐句首辅音。
- 默认纯 Rust VAD 基于 `spp_bin` 或短时能量加挂起迟滞（hangover）判定语音起止，自动丢弃纯静音段以阻断 Whisper 与 Qwen3-ASR 静音幻觉。
- 强制实施最大分片时长上限（默认 28.0 秒，留出 Whisper 30 秒窗口安全余量），优先在局部低能量点切分，避免截断词尾。
- 每次产出 `IngressSegment`，包含 `pcm`、`start_sample`、`end_sample`、`start_ms`、`end_ms`、`speech_prob` 与 `is_final`。

### 4.6 流式 TTS 下行拼接与去伪影（P0）

- 内置无锁 SPSC 抖动缓冲（`ringbuf`），将 GPU 侧突发产出的变长 PCM 块整形成固定帧长（默认 20 ms 或 40 ms）供下游匀速发送。
- 提供可配置分块交叉淡入器，默认采用 sqrt-Hann 或 Hann 窗重叠相加，同时保留线性淡入淡出模式（对齐 `upstream/qwen3-tts-streaming/qwen_tts/core/models/modeling_qwen3_tts.py` 第 95 至 101 行的 `_crossfade` 以便对比验证）。
- 串联 `soft_limit`（复用 `mic-nr-core` `audio_utils.rs`）与一阶高通去直流偏置，防止交叉叠加触发削波或爆音。
- 实现两阶段低首音延迟发射。首块音频直接零等待输出前半段，从第一块尾部与第二块头部开始执行交叉淡入。收到 `is_eos = true` 时自动执行末尾短淡出并刷空残留缓冲。
- 提供通用滑窗尾段裁剪器 `SlidingWindowStitcher`，接收带历史上下文的解码音频窗口并按 `emit_every_frames` 与 `decode_window_frames` 语义裁取有效增量段。

### 4.7 多路并发隔离（P0）

- 每个 `IngressPipeline` 与 `EgressPipeline` 实例独占内部缓冲与滤波状态，零全局可变静态变量。
- 提供 `reset()` 方法复用已分配内存，供长连接会话切换或打断（barge-in）后零分配清零状态。

### 4.8 P1 延后需求（v0.2 规划）

- 可选 Cargo feature `silero-vad`（基于 `ort` 加载 Silero-VAD ONNX 模型），作为高噪环境下的神经网络 VAD 备选。
- 可选 Cargo feature `webrtc-apm`，对接 `rust-mic-nr` 的 Android 或 Linux 预编译 WebRTC APM 路径。
- 流式 EBU R128 响度归一化（LUFS）与 Opus 帧打包辅助模块。

## 5. 公共接口与架构规划

### 5.1 Python 接口契约

```python
import numpy as np
from hopflow import IngressPipeline, EgressPipeline

ingress = IngressPipeline(
	in_rate=48000,
	out_rate=16000,
	channels=1,
	enhancer="mono_wiener",
	pre_roll_ms=250,
	max_segment_sec=28.0,
)

for seg in ingress.push(pcm_chunk):
	text = asr_model.transcribe(seg.pcm)
	print(seg.start_ms, seg.end_ms, text)

egress = EgressPipeline(
	sample_rate=24000,
	crossfade_ms=10.0,
	window="hann",
	soft_limit=True,
)

for tts_chunk in tts_model.stream_generate_pcm(prompt):
	out = egress.push(tts_chunk)
	if len(out) > 0:
		await ws.send_bytes(out.tobytes())
tail = egress.flush()
```

### 5.2 Cargo 工作区结构

```text
hopflow/
	crates/
		hopflow-core/      # FrameFramer、时钟账本、rubato 重采样、VAD 切块、Egress 拼接与 Hann、soft_limit
		hopflow-denoise/   # 适配 mic-nr-core 纯 Rust 算法模块与 spp_bin 透出
		hopflow-py/        # 极薄 PyO3 + rust-numpy 绑定，maturin 构建三端 wheel
	upstream/
		qwen3-tts-streaming/ # 已归档上游参考源码（只读参考，不直接参与 Rust 构建）
	benchmarks/
		bench_asyncio_gil.py   # 16 至 64 路并发 Python 协程压测
		bench_qwen3_e2e.ipynb  # Colab L4 端到端 Qwen3-ASR 与 Qwen3-TTS 实测
	examples/
		qwen3_tts_stream.py    # 结合 CUDA Graph 与两阶段流式发射的端到端接入示例
	docs/
		PRD.md
```

## 6. 验收标准与量化指标

v0.1 发布前必须全部通过以下可复现测试，不接受主观定性验收。

| 验收维度 | 具体指标与阈值 | 验证方式与环境 |
| --- | --- | --- |
| 上行单帧处理耗时 | 48 kHz 单麦 `mono_wiener` 加降采样至 16 kHz 加 VAD，10 ms 帧 P99 耗时小于 1.0 ms（单核 RTF 小于 0.1） | 本地 CPU Rust Criterion 基准测试 |
| 下行单块处理耗时 | 24 kHz 20 ms 分块 Hann 交叉淡入加 `soft_limit`，P99 耗时小于 0.1 ms | 本地 CPU Rust Criterion 基准测试 |
| Python 并发与 GIL 释放 | 32 路并发 `asyncio` 音频流下，事件循环阻塞 P99 小于 2.0 ms，CPU 占用比 `torchaudio` 加 `scipy` 基线低至少 3 倍 | 本地 CPU `benchmarks/bench_asyncio_gil.py` |
| 时间戳对齐精度 | 5 分钟合成脉冲音频经重采样与一帧移 OLA 补偿后，`start_ms` 与 `end_ms` 最大绝对误差不超过 1.0 ms | 纯 Rust 确定性单元测试 |
| 降噪算法数值一致性 | `hopflow-denoise` 输出与 `rust-mic-nr` 主机端基线逐样本 MAE 小于 `1e-5`（复用 `mic_nr_mae` 思路） | 纯 Rust 回归测试 |
| ASR 端到端防退化 | 60 秒纯静音与低噪片段在 `Whisper-v3-Turbo` 与 `Qwen3-ASR-0.6B` 上静音幻觉率降至 0%，带噪语音 WER 不劣于未处理基线 | Colab L4（约 4 至 6 CU） |
| TTS 流式端到端保真 | 挂接 `Qwen3-TTS` 流式输出时，块边界一阶差分跳变能量相比直接拼接下降至少 50%，UTMOS 相比上游 `Qwen3-TTS-streaming` 降幅不超过 0.05 | Colab L4（约 4 至 6 CU） |
| 安装与包体 | GitHub Actions 自动产出 `manylinux`、`macos-arm64`、`win-amd64` wheel，默认包体小于 5 MB，零外部系统库依赖 | GitHub Actions CI 构建验证 |

## 7. 里程碑与 AIPro 资源排期

总周期 4 周，绝大部分编码、单测与 CI 消耗 Antigravity Pro 配额，Colab 算力集中在第 4 周端到端实测（总计约 8 至 15 CU，低于每月 200 CU 配额的 8%）。

1. **第 1 周（骨架与下行基础，0 CU）**。搭建 3 crate Cargo workspace 与 `maturin` 三端 wheel CI。实现核心数据类型、`FrameFramer`、`rubato` 预分配重采样、Egress 交叉淡入器（Hann 与线性双模式）及脉冲时间戳单元测试。
2. **第 2 周（接入 `rust-mic-nr` 与上行切块，0 CU）**。迁移 `mic-nr-core` 纯 Rust 模块至 `hopflow-denoise`。透出 `spp_bin` 驱动零依赖 VAD。实现预卷 `ringbuf`、`max_segment_sec` 切块及与 `rust-mic-nr` 的 MAE 一致性回归测试。
3. **第 3 周（PyO3 绑定与高并发压测，0 CU）**。实现 `hopflow-py` 零拷贝释放 GIL 接口。完善 Python 类型存根（`.pyi`）。运行 16 至 64 路 `asyncio` 并发对比测试并输出数据报表。
4. **第 4 周（Colab L4 端到端实测与 v0.1 发布，约 8 至 15 CU）**。完成 `examples/qwen3_tts_stream.py` 与 `benchmarks/bench_qwen3_e2e.ipynb`。在 Colab L4 上采集 `Qwen3-ASR`、`Whisper-v3-Turbo` 与 `Qwen3-TTS` 实测数据。补齐 README、开源许可声明与 `THIRD_PARTY_NOTICES.md`，打 `v0.1.0` tag。

## 8. 风险、权衡与缓解策略

- **降噪在干净人声或 BGM 场景反伤 ASR 准确率**。提供显式场景预设，并在文档中标明 BGM 与歌唱音频必须切至 `enhancer="off"`，同时在 Colab 基准中公开开启与关闭降噪的双组 WER 对比数据。
- **`mic-nr-core` 固定工作在 48 kHz（`HOP = 480`）**。在 `IngressPipeline` 内部按输入采样率自动编排重采样，并在 API 文档与输出元数据中显式暴露 10 ms OLA 算法延迟，不隐瞒延迟来源。
- **`rust-mic-nr` 当前为私有仓库且 `publish = false`**。只引入其 MIT 或 Apache-2.0 纯 Rust 算法核心文件至 `hopflow-denoise`（不携带 Android OEM 脚本与 WebRTC 预编译 `.so`），在 `THIRD_PARTY_NOTICES.md` 规范标注来源与版权。
- **跨平台 wheel 编译链路在后期容易阻塞发布**。在第 1 周先跑通 GitHub Actions `maturin` 三端编译与空包 `import hopflow` 冒烟测试，再叠加业务逻辑。
