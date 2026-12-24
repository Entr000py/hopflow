# hopflow 产品需求文档（PRD）

| 字段 | 内容 |
| --- | --- |
| 产品名称 | `hopflow` |
| 文档版本 | v0.2（v0.1.0 已发布，当前迭代为 v0.2，含 v0.3 神经 VAD 规划） |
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

### 4.8 延后需求

- 神经 VAD 升级不再采用捆绑 `ort` / ONNX Runtime 的重依赖方案，已改为纯 Rust 内置超轻量蒸馏模型路线，详见第 6 节 v0.3 规划。
- 可选 Cargo feature `webrtc-apm`（对接 `rust-mic-nr` 的 Android 或 Linux 预编译 WebRTC APM 路径）与 Opus 帧打包辅助模块仍保持延后，不纳入 v0.2 或 v0.3 核心范围。

## 5. v0.2 增量需求（Egress 首包前导静音裁剪与流式响度归一化）

v0.1.0 已交付核心 Ingress/Egress 管线、三端 `cp310-abi3` wheel CI/Release 与 Colab L4 实测验收。v0.2 聚焦流式 TTS 下行的两项实测痛点，在不引入新 Cargo 外部依赖、不破坏 v0.1 默认输出逐样本兼容的前提下，补齐首音延迟裁剪与跨句响度一致性控制。

### 5.1 解决的问题与目标边界

- **首包前导静音拖慢 TTFA**。部分自回归或流式 TTS 模型在首块音频开头会输出 50 至 150 ms 近静音填充，直接透传会白白拉高首音感知延迟。
- **跨句与跨音色响度跳变**。在线语音 Agent 连续合成多句话、切换参考音色或情绪时，各句平均响度常相差 6 至 15 LU，客户端播放忽大忽小。
- **非目标**。v0.2 不做离线两遍遍历（two-pass）响度分析，不引入前瞻缓冲增加稳态算法延迟，不修改 `IngressPipeline` 信号链，也不新增外部系统库或第三方 Rust DSP crate。

### 5.2 下行信号链顺序与状态机

`EgressPipeline::push_with_eos` 在 v0.2 中的完整处理顺序如下。

```text
输入 chunk
  -> [1] LeadingSilenceTrimmer（仅句首 Trimming 态生效，入声后零拷贝直通）
  -> [2] Crossfader（v0.1 既有 Hann / sqrt-Hann / Linear 重叠相加与 EOS 尾淡出）
  -> [3] DcBlocker（v0.1 既有一阶高通去直流）
  -> [4] LoudnessNormalizer（K-weighting 瞬时响度估计 + 静音门限冻结 + 平滑增益）
  -> [5] SoftLimiter（v0.1 既有二次软拐点限幅，兜底防削波）
  -> [6] SPSC JitterBuffer + frame_ms 固定帧切分
```

顺序依据如下。

1. `LeadingSilenceTrimmer` 位于交叉淡入之前，避免把句首静音送入抖动缓冲或与后续块混合。
2. `LoudnessNormalizer` 位于 `DcBlocker` 之后、`SoftLimiter` 之前。先去直流避免偏移拉高能量估计，再在限幅前做增益补偿，确保正增益提升小声语音时瞬态峰值由 `SoftLimiter` 兜底，不会削波溢出。
3. 生命周期与 `DcBlocker` 保持一致。调用 `reset()` 或经 `Flushed` 状态进入新一句 `Streaming` 时，`LeadingSilenceTrimmer` 重新回到 `Trimming` 态，`LoudnessNormalizer` 复位滤波状态与当前增益，保证单句行为确定且无跨会话污染。

### 5.3 首包前导静音裁剪（`LeadingSilenceTrimmer`）

- **默认关闭**。`trim_leading_silence = false`，确保未显式开启时输出与 v0.1 逐样本一致。
- **状态机**。包含 `Trimming` 与 `Active` 两态。进入 `Active` 后对本句剩余所有分块直接返回原切片引用，零额外延迟与零拷贝。
- **跨分块静音与防卡死上限**。前导静音可能横跨多个分块（例如 chunk 0 全静音 80 ms，chunk 1 前 40 ms 静音后起声）。维护 `trimmed_samples` 计数；当窗口 RMS 达到 `leading_silence_threshold_db`（默认 `-45.0` dBFS）或累计裁剪达到 `max_leading_trim_ms`（默认 `300.0` ms）时立即切入 `Active` 态，防止极低声耳语或全静音流无限阻塞。
- **句首辅音保护与无咔哒起音**。在 `Trimming` 态用预分配固定容量环形缓冲保留最近 `leading_trim_keep_ms`（默认 `10.0` ms）样本。触发入声时把保留缓冲拼在起声点之前输出；若本句实际发生过裁剪（`trimmed_samples > 0`），对起音前 `2.0` ms 施加半 Hann 淡入，消除截断台阶爆音。
- **全静音 EOS 处理**。若整句均未超过阈值便收到 `is_eos = true` 或调用 `flush()`，丢弃静音段（或仅清空状态）并正常完成冲刷，不残留缓冲样本。
- **可观测属性**。暴露 `leading_trimmed_samples` 与 `leading_trimmed_ms`，返回本句实际裁掉的前导静音长度，方便基准脚本与线上埋点直接统计 TTFA 节省量。

### 5.4 流式响度归一化（`LoudnessNormalizer`）

- **默认关闭**。`target_lufs = None`，仅当显式传入目标响度（例如 `-18.0` 或 `-16.0` LUFS）时启用。
- **纯 Rust K-weighting 滤波（ITU-R BS.1770-4）**。串联两级 Direct Form II Transposed 双二阶滤波器（高频搁架预加重 + RLB 低切），按 `SampleRate`（16 kHz、24 kHz、44.1 kHz、48 kHz）在初始化时计算精确双线性变换系数，热路径零堆分配。
- **因果瞬时响度跟踪与静音门限冻结**。使用时间常数 400 ms 的指数移动均方能量（对齐 BS.1770 瞬时窗）估计当前 `estimated_lufs`。当短时能量低于静音门限 `loudness_gate_lufs`（默认 `-50.0` LUFS）时冻结目标增益，避免句中停顿或句尾淡出把底噪泵大。
- **非对称平滑与增益上下限**。
	- 增益上下限由 `loudness_max_gain_db`（默认 `+12.0` dB）和 `loudness_min_gain_db`（默认 `-12.0` dB）约束，防止极弱噪声被过度放大或强瞬态被过度压低。
	- 衰减起控使用 `loudness_attack_ms`（默认 `20.0` ms，遇大声快速压低以保护听感与峰值余量），恢复释放使用 `loudness_release_ms`（默认 `200.0` ms，避免音节间出现呼吸泵音）。
	- 句首刚越过静音门限的初始窗口内采用较短初始化常数，使单句在约 150 至 300 ms 内稳定接近目标响度。
	- 逐样本平滑乘以当前增益，保证无阶梯拉链噪点（zipper noise），且不增加任何前瞻延迟。
- **可观测属性**。暴露 `current_gain_db`（未启用时为 `0.0`）与 `estimated_lufs`（未启用或尚未越过门限时为 `None`）。

### 5.5 边界校验与错误类型

在 `HopflowError` 与 `EgressPipeline::new`（以及 Python 侧 `ValueError`）增加显式配置校验，非法参数在构造期即失败。

- `leading_silence_threshold_db` 必须为有限值且位于 `[-90.0, 0.0]`。
- `max_leading_trim_ms` 必须为有限值且位于 `[0.0, 5000.0]`；`leading_trim_keep_ms` 必须为有限值且位于 `[0.0, 100.0]`。
- `target_lufs` 启用时必须为有限值且位于 `[-40.0, -5.0]`。
- `loudness_gate_lufs` 必须为有限值且小于 `target_lufs`（范围 `[-80.0, -10.0]`）。
- `loudness_max_gain_db` 必须位于 `[0.0, 24.0]`，`loudness_min_gain_db` 必须位于 `[-24.0, 0.0]`。
- `loudness_attack_ms` 与 `loudness_release_ms` 必须为有限正数且位于 `[1.0, 5000.0]`。

### 5.6 v0.2 Python 接口增量

在 `EgressPipeline` 保留全部 v0.1 位置参数不变，仅新增向后兼容的关键字参数与只读属性。

```python
egress = EgressPipeline(
	sample_rate=24000,
	crossfade_ms=10.0,
	window="hann",
	soft_limit=True,
	frame_ms=20.0,
	dc_block=True,
	trim_leading_silence=True,
	leading_silence_threshold_db=-45.0,
	max_leading_trim_ms=300.0,
	leading_trim_keep_ms=10.0,
	target_lufs=-18.0,
	loudness_gate_lufs=-50.0,
	loudness_max_gain_db=12.0,
	loudness_min_gain_db=-12.0,
	loudness_attack_ms=20.0,
	loudness_release_ms=200.0,
)

out = egress.push(tts_chunk)
print(egress.leading_trimmed_ms, egress.current_gain_db, egress.estimated_lufs)
```

### 5.7 v0.2 量化验收标准

| 验收维度 | 具体指标与阈值 | 验证方式与环境 |
| --- | --- | --- |
| 下行全链路单块耗时 | 24 kHz 20 ms 分块开启 Hann 交叉淡入、去直流、前导裁剪、LUFS 归一化与软限幅，P99 耗时小于 0.1 ms | 本地 CPU Rust `measure_p99` / Criterion |
| 前导静音裁剪精度与无爆音 | 120 ms 低噪静音接 440 Hz 语音输入时，裁剪后剩余前导静音不超过 `leading_trim_keep_ms + 5 ms`，起音首样本绝对值小于 0.01；全静音流在 `max_leading_trim_ms` 或 EOS 正常退出 | 纯 Rust 与 Python 确定性单元测试 |
| K-weighting 频响一致性 | 16 kHz、24 kHz、44.1 kHz、48 kHz 下 100 Hz、1 kHz、4 kHz 频响相对 BS.1770-4 理论值误差小于 0.3 dB | 纯 Rust 单元测试 |
| 响度收敛与静音冻结 | `-30 LUFS` 与 `-8 LUFS` 两段连续语音经 `-18 LUFS` 归一化后，稳态输出与目标误差均不超过 1.5 LU，两段输出差收敛至不超过 2.0 LU；500 ms 句中静音停顿底噪抬升小于 0.5 dB | 纯 Rust 与 Python 确定性单元测试 |
| 防削波与向后兼容 | 任意满幅瞬态峰值严格不超过 `soft_limit_threshold`；关闭新开关时输出与 v0.1 逐样本一致；`reset()` 后重复推流完全确定 | 纯 Rust 与 Python 回归测试 |
| TTS 端到端保真 | `Qwen3-TTS-12Hz-1.7B-Base` 流式输出开启 `trim_leading_silence=True` 与 `target_lufs=-18.0` 后，UTMOS 相对 v0.1 `hopflow(hann)` 降幅不超过 0.05，跨提示词输出响度方差下降 | Colab L4 `benchmarks/bench_qwen3_e2e.ipynb` |
| 包体与依赖约束 | 不新增外部 Cargo crate，`Cargo.lock` 零新增外部依赖，三端 `cp310-abi3` wheel 体积小于 5 MB | GitHub Actions CI 构建验证 |

### 5.8 v0.2 实施拆解

1. **步骤 1（纯 Rust 算子与单测）**。在 `crates/hopflow-core/src/dsp.rs`（或拆独立子模块 `loudness.rs`、`trimmer.rs`）实现 `LeadingSilenceTrimmer` 与 BS.1770-4 `LoudnessNormalizer`，补齐四采样率频响、跨块裁剪、静音门限冻结与峰值安全单测。
2. **步骤 2（接入 `EgressPipeline` 与 `measure_p99`）**。在 `crates/hopflow-core/src/egress.rs` 扩展 `EgressConfig`、校验逻辑、状态重置与只读观测接口，并在 `measure_p99` 中新增 v0.2 全链路 P99 基准项。
3. **步骤 3（PyO3 绑定、存根与测试）**。在 `crates/hopflow-py/src/lib.rs` 与 `python/hopflow/__init__.pyi` 暴露新关键字参数和只读属性，补全 Python 单元测试与边界 `ValueError` 测试。
4. **步骤 4（示例、Colab L4 实测与发版）**。在 `examples/qwen3_tts_stream.py` 与 `benchmarks/bench_qwen3_e2e.ipynb` 增加开关与响度/TTFA 指标采集，实测达标后更新 `docs/benchmarks.md` 与双语 README，打 `v0.2.0` tag 发布。

## 6. v0.3 规划（纯 Rust 内置超轻量神经 VAD）

### 6.1 问题定位与边界

- **解决什么问题**。v0.1 的规则 VAD 依赖自适应 SNR、能量门限与 `spp_bin` 共 6 个手调阈值，在键盘敲击、开关门、餐厅人声、背景音乐等非平稳噪声下容易误触发，或在低信噪比轻声尾音处提前切断。v0.3 的目标是提供一个零外部依赖、免调参的因果神经 VAD 选项。
- **不解决什么问题**。v0.1 Colab L4 实测表明，8 dB 强噪下 `mono_wiener` 相对原始音频多出的约 0.7% 至 1.1% WER 主要来自传统维纳滤波对语音谐波的压制，而非规则 VAD 切分错误。v0.3 神经 VAD 聚焦于提升语音端点检测鲁棒性与压低非人声误报，不试图替代神经降噪器。
- **核心约束**。继续坚持零 `onnxruntime`、零 C++ 推理框架、零系统动态库依赖，将权重与纯 Rust 推理代码直接内置进 `hopflow-core`，保持 `cp310-abi3` 预编译 wheel 体积小于 1 MB。

### 6.2 模型架构与纯 Rust 推理设计

- **可插拔打分抽象**。在 `crates/hopflow-core/src/vad.rs` 将逐帧语音打分器抽离为 `VadScorer` trait，保留现有 `VadSegmenter` 的预卷环形缓冲、hangover 迟滞、采样点时钟账本与 `max_segment_sec` 低能量回溯切分逻辑不变。
- **极简因果网络**。复用工作区已有 `realfft` 对 10 ms（160 点 @ 16 kHz）帧提取 24 维 log-mel 或 bark 频带能量特征，接入 2 层因果 GRU（隐藏维 32 至 48）与单节点 Sigmoid 输出，总参数量控制在 3 万至 6 万。
- **内置量化权重与零依赖前向**。权重以 `f16`（约 60 至 120 KB）或 `i8`（约 30 至 60 KB）静态字节表内置在 crate 内，前向计算用约 150 行 `#![forbid(unsafe_code)]` 纯 Rust 矩阵向量乘法实现，热路径零堆分配。
- **特征逐帧对齐**。Python 训练侧与 Rust 推理侧共用同一份窗函数、FFT 长度、滤波器组与对数归一化规格，并编写跨语言回归测试保证逐帧特征误差小于 `1e-5`。

### 6.3 Colab L4 知识蒸馏与数据方案

- **蒸馏训练（预计 5 至 15 CU）**。在 Colab L4 上以 MIT 许可的 `Silero-VAD v5` 作为 Teacher，对大规模混合语料离线生成 10 ms 帧级软标签，训练极简因果学生网络，兼顾精度与合规性。
- **训练与增强覆盖**。语音源覆盖中英文公开语料（例如 LibriSpeech 与 AISHELL），混入真实环境噪声（MUSAN、DNS 噪声）、纯 BGM 与歌唱负样本、键盘/拍手/咳嗽等瞬态负样本、房间冲激响应（RIR）混响，以及 `-40 dBFS` 至 `-3 dBFS` 宽动态范围增益扰动与 `-5 dB` 至 `+30 dB` 信噪比覆盖。
- **独立评测集**。严格隔离说话人、噪声源与音乐曲目构建离线评测集，禁止用训练分布内合成白噪结果作为上线依据。

### 6.4 预留 Python 接口形态

```python
ingress = IngressPipeline(
	in_rate=48000,
	out_rate=16000,
	channels=1,
	enhancer="off",
	vad="neural",
	vad_threshold=0.5,
)
```

默认保留 `vad="heuristic"`（或待实测全面胜出后再评估默认切换），保证 v0.1 / v0.2 既有调用方无破坏性变更。

### 6.5 v0.3 量化准入门槛

| 验收维度 | 具体指标与阈值 | 验证方式与环境 |
| --- | --- | --- |
| 10 ms 帧推理耗时 | 纯 Rust 单核 10 ms 帧前向 P99 小于 0.05 ms（叠加至完整 Ingress P99 仍小于 0.5 ms） | 本地 CPU Rust `measure_p99` / Criterion |
| Python 与 Rust 特征一致性 | 训练侧与 Rust 推理侧逐帧特征最大绝对误差小于 `1e-5`，前向概率最大绝对误差小于 `1e-4` | 跨语言确定性回归测试 |
| 非平稳噪声与音乐误报 | 在独立外置评测集（音乐、键盘、多人嘈杂、低信噪比语音）上 ROC-AUC 显著高于 v0.1 规则 VAD，纯音乐与瞬态噪声误报率显著下降，整体指标接近 `Silero-VAD v5` 基线 | Colab L4 离线评测脚本 |
| 端到端 ASR 静音防幻觉 | 60 秒纯静音、`-48 dBFS` 低噪及纯 BGM 片段在 `Whisper-v3-Turbo` 与 `Qwen3-ASR-0.6B` 上幻觉率保持 0.0%，带噪语音 WER 不劣于 v0.1 `hopflow(off)` | Colab L4 `benchmarks/bench_qwen3_e2e.ipynb` |
| 包体与依赖约束 | 内置权重后三端 `cp310-abi3` wheel 体积小于 1 MB，零 `onnxruntime` 及外部系统库依赖 | GitHub Actions CI 构建验证 |

## 7. 公共接口与架构规划（v0.1 基线）

### 7.1 Python 接口契约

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

### 7.2 Cargo 工作区结构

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

## 8. v0.1 验收标准与量化指标（已达成）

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

## 9. v0.1 里程碑与 AIPro 资源排期（已完成）

总周期 4 周，绝大部分编码、单测与 CI 消耗 Antigravity Pro 配额，Colab 算力集中在第 4 周端到端实测（总计约 8 至 15 CU，低于每月 200 CU 配额的 8%）。

1. **第 1 周（骨架与下行基础，0 CU）**。搭建 3 crate Cargo workspace 与 `maturin` 三端 wheel CI。实现核心数据类型、`FrameFramer`、`rubato` 预分配重采样、Egress 交叉淡入器（Hann 与线性双模式）及脉冲时间戳单元测试。
2. **第 2 周（接入 `rust-mic-nr` 与上行切块，0 CU）**。迁移 `mic-nr-core` 纯 Rust 模块至 `hopflow-denoise`。透出 `spp_bin` 驱动零依赖 VAD。实现预卷 `ringbuf`、`max_segment_sec` 切块及与 `rust-mic-nr` 的 MAE 一致性回归测试。
3. **第 3 周（PyO3 绑定与高并发压测，0 CU）**。实现 `hopflow-py` 零拷贝释放 GIL 接口。完善 Python 类型存根（`.pyi`）。运行 16 至 64 路 `asyncio` 并发对比测试并输出数据报表。
4. **第 4 周（Colab L4 端到端实测与 v0.1 发布，约 8 至 15 CU）**。完成 `examples/qwen3_tts_stream.py` 与 `benchmarks/bench_qwen3_e2e.ipynb`。在 Colab L4 上采集 `Qwen3-ASR`、`Whisper-v3-Turbo` 与 `Qwen3-TTS` 实测数据。补齐 README、开源许可声明与 `THIRD_PARTY_NOTICES.md`，打 `v0.1.0` tag。

## 10. 风险、权衡与缓解策略

- **降噪在干净人声或 BGM 场景反伤 ASR 准确率**。提供显式场景预设，并在文档中标明 BGM 与歌唱音频必须切至 `enhancer="off"`，同时在 Colab 基准中公开开启与关闭降噪的双组 WER 对比数据。
- **`mic-nr-core` 固定工作在 48 kHz（`HOP = 480`）**。在 `IngressPipeline` 内部按输入采样率自动编排重采样，并在 API 文档与输出元数据中显式暴露 10 ms OLA 算法延迟，不隐瞒延迟来源。
- **`rust-mic-nr` 当前为私有仓库且 `publish = false`**。只引入其 MIT 或 Apache-2.0 纯 Rust 算法核心文件至 `hopflow-denoise`（不携带 Android OEM 脚本与 WebRTC 预编译 `.so`），在 `THIRD_PARTY_NOTICES.md` 规范标注来源与版权。
- **跨平台 wheel 编译链路在后期容易阻塞发布**。在第 1 周先跑通 GitHub Actions `maturin` 三端编译与空包 `import hopflow` 冒烟测试，再叠加业务逻辑。
