from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np
import pytest

import hopflow
from hopflow import (
    EgressPipeline,
    IngressPipeline,
    IngressSegment,
    SlidingWindowStitcher,
)


def make_voiced_speech_48k(duration_sec: float, seed: int = 7) -> np.ndarray:
    sr = 48_000
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    carrier = (
        0.16 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.11 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1320.0 * t)
    )
    envelope = 0.65 + 0.35 * np.sin(2.0 * np.pi * 3.5 * t)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.002, size=n)
    return (carrier * envelope + noise).astype(np.float32)


def make_utterance_stream_48k(
    silence_before: float = 0.5,
    speech_dur: float = 1.2,
    silence_after: float = 0.6,
    seed: int = 11,
) -> np.ndarray:
    sr = 48_000
    rng = np.random.default_rng(seed)
    pre = rng.normal(0.0, 0.001, size=int(round(silence_before * sr))).astype(np.float32)
    speech = make_voiced_speech_48k(speech_dur, seed=seed + 1)
    post = rng.normal(0.0, 0.001, size=int(round(silence_after * sr))).astype(np.float32)
    return np.concatenate([pre, speech, post])


def test_public_exports() -> None:
    assert hopflow.IngressPipeline is IngressPipeline
    assert hopflow.IngressSegment is IngressSegment
    assert hopflow.EgressPipeline is EgressPipeline
    assert hopflow.SlidingWindowStitcher is SlidingWindowStitcher


@pytest.mark.parametrize("enhancer", ["off", "mono_wiener", "dual_mic"])
def test_ingress_pipeline_smoke_all_enhancer_modes(enhancer: str) -> None:
    channels = 2 if enhancer == "dual_mic" else 1
    pipeline = IngressPipeline(
        in_rate=48_000,
        out_rate=16_000,
        channels=channels,
        enhancer=enhancer,
        pre_roll_ms=250,
        max_segment_sec=28.0,
    )
    assert pipeline.in_rate == 48_000
    assert pipeline.out_rate == 16_000
    assert pipeline.channels == channels
    assert pipeline.total_delay_samples >= 0
    assert pipeline.total_delay_ms >= 0.0
    assert pipeline.is_in_speech is False

    mono = make_utterance_stream_48k()
    if channels == 2:
        stream = np.empty(mono.size * 2, dtype=np.float32)
        stream[0::2] = mono
        stream[1::2] = mono
    else:
        stream = mono

    hop = 960 * channels
    segments: list[IngressSegment] = []
    for start in range(0, stream.size, hop):
        segments.extend(pipeline.push(stream[start : start + hop]))
    segments.extend(pipeline.flush())

    assert len(segments) >= 1
    seg = segments[0]
    assert isinstance(seg, IngressSegment)
    assert isinstance(seg.pcm, np.ndarray)
    assert seg.pcm.dtype == np.float32
    assert seg.pcm.ndim == 1
    assert seg.pcm.size == seg.end_sample - seg.start_sample
    assert seg.end_ms > seg.start_ms
    assert 0.0 <= seg.speech_prob <= 1.0
    assert isinstance(seg.is_final, bool)
    assert "IngressSegment(" in repr(seg)


def test_ingress_input_format_parity_f32_i16_bytes() -> None:
    raw = make_utterance_stream_48k(seed=23)
    pcm_i16 = np.clip(np.round(raw * 32_768.0), -32_768, 32_767).astype(np.int16)
    pcm_f32 = pcm_i16.astype(np.float32) / np.float32(32_768.0)
    pcm_bytes = pcm_i16.astype("<i2").tobytes()

    def run_stream(chunks: list[np.ndarray | bytes]) -> list[IngressSegment]:
        pipe = IngressPipeline(
            in_rate=48_000,
            out_rate=16_000,
            channels=1,
            enhancer="mono_wiener",
        )
        out: list[IngressSegment] = []
        for chunk in chunks:
            out.extend(pipe.push(chunk))
        out.extend(pipe.flush())
        return out

    step = 960
    segs_f32 = run_stream([pcm_f32[i : i + step] for i in range(0, pcm_f32.size, step)])
    segs_i16 = run_stream([pcm_i16[i : i + step] for i in range(0, pcm_i16.size, step)])
    segs_bytes = run_stream(
        [pcm_bytes[i * 2 : (i + step) * 2] for i in range(0, pcm_i16.size, step)]
    )

    assert len(segs_f32) >= 1
    assert len(segs_f32) == len(segs_i16) == len(segs_bytes)
    for a, b, c in zip(segs_f32, segs_i16, segs_bytes, strict=True):
        np.testing.assert_array_equal(a.pcm, b.pcm)
        np.testing.assert_array_equal(a.pcm, c.pcm)
        assert a.start_sample == b.start_sample == c.start_sample
        assert a.end_sample == b.end_sample == c.end_sample
        assert a.start_ms == b.start_ms == c.start_ms
        assert a.end_ms == b.end_ms == c.end_ms
        assert a.speech_prob == b.speech_prob == c.speech_prob
        assert a.is_final == b.is_final == c.is_final


def test_ingress_60s_silence_and_low_noise_produces_zero_segments() -> None:
    sr = 48_000
    chunk_samples = 4_800
    total_chunks = 600

    pipe_silence = IngressPipeline(enhancer="mono_wiener")
    zero_chunk = np.zeros(chunk_samples, dtype=np.float32)
    for _ in range(total_chunks):
        assert pipe_silence.push(zero_chunk) == []
    assert pipe_silence.flush() == []

    rng = np.random.default_rng(42)
    rms_minus_48_dbfs = 10.0 ** (-48.0 / 20.0)
    pipe_noise = IngressPipeline(enhancer="mono_wiener")
    for _ in range(total_chunks):
        noise_chunk = rng.normal(0.0, rms_minus_48_dbfs, size=chunk_samples).astype(
            np.float32
        )
        assert pipe_noise.push(noise_chunk) == []
    assert pipe_noise.flush() == []
    assert pipe_noise.is_in_speech is False


def test_ingress_reset_determinism() -> None:
    stream = make_utterance_stream_48k(seed=99)
    pipe = IngressPipeline(enhancer="mono_wiener")

    first = pipe.push(stream) + pipe.flush()
    pipe.reset()
    assert pipe.is_in_speech is False
    second = pipe.push(stream) + pipe.flush()

    assert len(first) >= 1
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.pcm, b.pcm)
        assert a.start_sample == b.start_sample
        assert a.end_sample == b.end_sample
        assert a.is_final == b.is_final


def test_optional_kwargs_affect_pipeline_behavior() -> None:
    dual_plain = IngressPipeline(
        channels=2,
        enhancer="dual_mic",
        enable_beamforming=True,
        enable_postfilter=False,
        enable_voice_enhance=False,
    )
    dual_full = IngressPipeline(
        channels=2,
        enhancer="dual_mic",
        enable_beamforming=True,
        enable_postfilter=True,
        enable_voice_enhance=True,
        gain_floor=0.1,
    )
    assert dual_full.total_delay_samples > dual_plain.total_delay_samples
    assert dual_full.total_delay_ms > dual_plain.total_delay_ms

    long_speech = make_voiced_speech_48k(5.0, seed=77)
    splitter = IngressPipeline(
        enhancer="off",
        pre_roll_ms=0,
        max_segment_sec=2.0,
        split_search_sec=0.5,
        hangover_ms=100,
    )
    segs = splitter.push(long_speech)
    segs.extend(splitter.flush())
    assert len(segs) >= 2
    assert any(not seg.is_final for seg in segs[:-1])
    assert segs[-1].is_final is True
    for seg in segs:
        assert seg.end_ms - seg.start_ms <= 2_000.0 + 1e-6

    limited = EgressPipeline(
        sample_rate=24_000,
        window="sqrt_hann",
        soft_limit=True,
        soft_limit_threshold=0.80,
        dc_block=False,
        frame_ms=None,
        jitter_capacity_ms=500.0,
    )
    loud = np.full(960, 0.95, dtype=np.float32)
    out = np.concatenate([limited.push(loud), limited.push(loud), limited.flush()])
    assert float(np.max(np.abs(out))) <= 0.80 + 1e-6


@pytest.mark.parametrize("window", ["hann", "sqrt_hann", "linear"])
def test_egress_windows_and_input_format_parity(window: str) -> None:
    t = np.arange(1_920, dtype=np.float64) / 24_000.0
    wave = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    c1_i16 = np.clip(np.round(wave[:960] * 32_768.0), -32_768, 32_767).astype(np.int16)
    c2_i16 = np.clip(np.round(wave[960:] * 32_768.0), -32_768, 32_767).astype(np.int16)
    c1_f32 = c1_i16.astype(np.float32) / np.float32(32_768.0)
    c2_f32 = c2_i16.astype(np.float32) / np.float32(32_768.0)
    c1_bytes = c1_i16.astype("<i2").tobytes()
    c2_bytes = c2_i16.astype("<i2").tobytes()

    def run_egress(first: np.ndarray | bytes, second: np.ndarray | bytes) -> np.ndarray:
        pipe = EgressPipeline(
            sample_rate=24_000,
            crossfade_ms=10.0,
            window=window,
            soft_limit=True,
        )
        assert pipe.sample_rate == 24_000
        assert pipe.crossfade_samples == 240
        assert pipe.frame_samples == 480
        parts = [pipe.push(first), pipe.push(second), pipe.flush()]
        return np.concatenate(parts)

    out_f32 = run_egress(c1_f32, c2_f32)
    out_i16 = run_egress(c1_i16, c2_i16)
    out_bytes = run_egress(c1_bytes, c2_bytes)

    assert out_f32.dtype == np.float32
    assert out_f32.size > 0
    np.testing.assert_array_equal(out_f32, out_i16)
    np.testing.assert_array_equal(out_f32, out_bytes)


def test_egress_boundary_jump_reduction_ttfa_framing_eos_and_reset() -> None:
    sr = 24_000
    t = np.arange(960, dtype=np.float32) / sr
    c1 = (0.7 * np.cos(2.0 * np.pi * 250.0 * t)).astype(np.float32)
    c2 = (-0.7 * np.cos(2.0 * np.pi * 250.0 * t)).astype(np.float32)

    direct = np.concatenate([c1, c2])
    direct_jump = float(np.max(np.diff(direct[940:980]) ** 2))

    xfade = EgressPipeline(
        sample_rate=sr,
        crossfade_ms=10.0,
        window="hann",
        soft_limit=False,
        frame_ms=None,
        dc_block=False,
    )
    first_out = xfade.push(c1)
    assert first_out.size == 960 - xfade.crossfade_samples
    second_out = xfade.push(c2)
    tail_out = xfade.flush()
    assert abs(float(tail_out[-1])) < 1e-6
    assert xfade.flush().size == 0

    stitched = np.concatenate([first_out, second_out, tail_out])
    cf_region = stitched[960 - xfade.crossfade_samples - 10 : 960 + 10]
    stitched_jump = float(np.max(np.diff(cf_region) ** 2))
    assert stitched_jump <= direct_jump * 0.5

    framed = EgressPipeline(
        sample_rate=sr,
        crossfade_ms=10.0,
        window="hann",
        soft_limit=True,
        frame_ms=20.0,
    )
    assert framed.frame_samples == 480
    p1 = framed.push(np.full(1_111, 0.25, dtype=np.float32))
    assert p1.size % 480 == 0
    assert framed.buffered_samples < 480
    p2 = framed.push(np.full(877, 0.25, dtype=np.float32), is_eos=True)
    assert framed.buffered_samples == 0
    run1 = np.concatenate([p1, p2])

    framed.reset()
    assert framed.buffered_samples == 0
    r1 = framed.push(np.full(1_111, 0.25, dtype=np.float32))
    r2 = framed.push(np.full(877, 0.25, dtype=np.float32), is_eos=True)
    run2 = np.concatenate([r1, r2])
    np.testing.assert_array_equal(run1, run2)


def test_egress_v02_leading_silence_trim_and_loudness_normalization() -> None:
    sr = 24_000
    rng = np.random.default_rng(123)
    rms_minus_60_dbfs = 10.0 ** (-60.0 / 20.0)

    def make_speech_24k(duration_sec: float, scale: float) -> np.ndarray:
        n = int(round(duration_sec * sr))
        t = np.arange(n, dtype=np.float64) / sr
        wave = (
            0.55 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.30 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 1500.0 * t)
        )
        return (wave * scale).astype(np.float32)

    def rms_dbfs(samples: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        return 20.0 * float(np.log10(max(rms, 1e-12)))

    leading_120ms = rng.normal(0.0, rms_minus_60_dbfs, size=2_880).astype(np.float32)
    quiet_speech = make_speech_24k(1.5, scale=0.09)
    loud_speech = make_speech_24k(1.5, scale=0.90)
    quiet_utt = np.concatenate([leading_120ms, quiet_speech])
    loud_utt = np.concatenate([leading_120ms[:1_920], loud_speech])

    default_pipe = EgressPipeline(sample_rate=sr)
    explicit_disabled = EgressPipeline(
        sample_rate=sr,
        trim_leading_silence=False,
        target_lufs=None,
    )
    assert default_pipe.leading_trimmed_samples == 0
    assert default_pipe.leading_trimmed_ms == 0.0
    assert default_pipe.current_gain_db == 0.0
    assert default_pipe.estimated_lufs is None

    def drain(pipe: EgressPipeline, stream: np.ndarray, step: int = 960) -> np.ndarray:
        parts = [pipe.push(stream[i : i + step]) for i in range(0, stream.size, step)]
        parts.append(pipe.flush())
        return np.concatenate(parts)

    out_default = drain(default_pipe, quiet_utt)
    out_disabled = drain(explicit_disabled, quiet_utt)
    np.testing.assert_array_equal(out_default, out_disabled)
    assert default_pipe.leading_trimmed_samples == 0
    assert default_pipe.leading_trimmed_ms == 0.0
    assert default_pipe.current_gain_db == 0.0
    assert default_pipe.estimated_lufs is None

    v02 = EgressPipeline(
        sample_rate=sr,
        crossfade_ms=10.0,
        window="hann",
        soft_limit=True,
        soft_limit_threshold=0.95,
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

    silence_only = rng.normal(0.0, rms_minus_60_dbfs, size=2_400).astype(np.float32)
    silence_out = drain(v02, silence_only, step=480)
    assert silence_out.size == 0
    assert v02.leading_trimmed_samples == silence_only.size
    assert v02.leading_trimmed_ms == pytest.approx(100.0, abs=1e-6)
    assert v02.current_gain_db == 0.0
    assert v02.estimated_lufs is None

    out_quiet = drain(v02, quiet_utt, step=960)
    assert v02.leading_trimmed_samples > 0
    assert v02.leading_trimmed_ms >= 105.0
    assert abs(float(out_quiet[0])) < 0.01
    assert isinstance(v02.estimated_lufs, float)
    assert v02.current_gain_db > 5.0
    assert float(np.max(np.abs(out_quiet))) <= 0.95 + 1e-6

    out_loud = drain(v02, loud_utt, step=960)
    assert v02.leading_trimmed_ms == pytest.approx(70.0, abs=5.0)
    assert abs(float(out_loud[0])) < 0.01
    assert isinstance(v02.estimated_lufs, float)
    assert v02.current_gain_db < -5.0
    assert float(np.max(np.abs(out_loud))) <= 0.95 + 1e-6

    raw_spread_db = abs(rms_dbfs(loud_speech) - rms_dbfs(quiet_speech))
    steady_quiet = out_quiet[out_quiet.size // 2 :]
    steady_loud = out_loud[out_loud.size // 2 :]
    norm_spread_db = abs(rms_dbfs(steady_loud) - rms_dbfs(steady_quiet))
    assert raw_spread_db > 18.0
    assert norm_spread_db <= 2.0

    v02.reset()
    assert v02.leading_trimmed_samples == 0
    assert v02.leading_trimmed_ms == 0.0
    assert v02.current_gain_db == 0.0
    assert v02.estimated_lufs is None

    replay_quiet = drain(v02, quiet_utt, step=960)
    np.testing.assert_array_equal(out_quiet, replay_quiet)

    sample_i16 = np.clip(np.round(quiet_utt * 32_768.0), -32_768, 32_767).astype(np.int16)
    sample_f32 = sample_i16.astype(np.float32) / np.float32(32_768.0)
    sample_bytes = sample_i16.astype("<i2").tobytes()

    def run_v02_chunks(chunks: list[np.ndarray | bytes]) -> np.ndarray:
        pipe = EgressPipeline(
            sample_rate=sr,
            trim_leading_silence=True,
            target_lufs=-18.0,
        )
        parts = [pipe.push(chunk) for chunk in chunks]
        parts.append(pipe.flush())
        return np.concatenate(parts)

    step = 960
    parity_f32 = run_v02_chunks(
        [sample_f32[i : i + step] for i in range(0, sample_f32.size, step)]
    )
    parity_i16 = run_v02_chunks(
        [sample_i16[i : i + step] for i in range(0, sample_i16.size, step)]
    )
    parity_bytes = run_v02_chunks(
        [sample_bytes[i * 2 : (i + step) * 2] for i in range(0, sample_i16.size, step)]
    )
    assert parity_f32.size > 0
    np.testing.assert_array_equal(parity_f32, parity_i16)
    np.testing.assert_array_equal(parity_f32, parity_bytes)


def test_sliding_window_stitcher_regular_padded_eos_and_parity() -> None:
    samples_per_frame = 64
    total_frames = 19
    emit_every = 4
    decode_window = 10

    ref_i16 = np.arange(total_frames * samples_per_frame, dtype=np.int16) - np.int16(500)
    ref_f32 = ref_i16.astype(np.float32) / np.float32(32_768.0)

    stitcher = SlidingWindowStitcher(
        emit_every_frames=emit_every,
        decode_window_frames=decode_window,
        samples_per_frame=samples_per_frame,
    )
    assert stitcher.emit_every_frames == emit_every
    assert stitcher.decode_window_frames == decode_window
    assert stitcher.samples_per_frame == samples_per_frame
    assert stitcher.emitted_frames == 0

    parts: list[np.ndarray] = []
    step_end = emit_every
    while step_end <= total_frames:
        win_start = max(0, step_end - decode_window)
        valid_frames = step_end - win_start
        window_slice = ref_f32[win_start * samples_per_frame : step_end * samples_per_frame]
        if step_end == emit_every:
            padded = np.full(decode_window * samples_per_frame, 99.0, dtype=np.float32)
            padded[: window_slice.size] = window_slice
            parts.append(stitcher.extract_window(padded, valid_frames, emit_every))
        else:
            parts.append(stitcher.extract_step(window_slice))
        step_end += emit_every

    emitted = stitcher.emitted_frames
    remaining = total_frames - emitted
    assert remaining == 3
    context = min(emitted, decode_window - remaining)
    flush_window = ref_f32[(emitted - context) * samples_per_frame :]
    parts.append(stitcher.extract_window(flush_window, context + remaining, remaining))

    assert stitcher.emitted_frames == total_frames
    np.testing.assert_array_equal(np.concatenate(parts), ref_f32)

    stitcher.reset()
    assert stitcher.emitted_frames == 0

    first_i16 = ref_i16[: emit_every * samples_per_frame]
    first_bytes = first_i16.astype("<i2").tobytes()
    out_i16 = stitcher.extract_step(first_i16)
    stitcher.reset()
    out_bytes = stitcher.extract_step(first_bytes)
    np.testing.assert_array_equal(out_i16, ref_f32[: emit_every * samples_per_frame])
    np.testing.assert_array_equal(out_bytes, out_i16)


def test_boundary_value_errors() -> None:
    with pytest.raises(ValueError):
        IngressPipeline(in_rate=8_000)
    with pytest.raises(ValueError):
        IngressPipeline(out_rate=8_000)
    with pytest.raises(ValueError):
        IngressPipeline(channels=0)
    with pytest.raises(ValueError):
        IngressPipeline(channels=3)
    with pytest.raises(ValueError):
        IngressPipeline(channels=2, enhancer="off")
    with pytest.raises(ValueError):
        IngressPipeline(channels=2, enhancer="mono_wiener")
    with pytest.raises(ValueError):
        IngressPipeline(channels=1, enhancer="dual_mic")
    with pytest.raises(ValueError):
        IngressPipeline(enhancer="unknown")
    with pytest.raises(ValueError):
        IngressPipeline(unknown_kwarg=123)
    with pytest.raises(ValueError):
        IngressPipeline(gain_floor=0.0)
    with pytest.raises(ValueError):
        IngressPipeline(max_segment_sec=0.0)

    with pytest.raises(ValueError):
        EgressPipeline(sample_rate=8_000)
    with pytest.raises(ValueError):
        EgressPipeline(window="hamming")
    with pytest.raises(ValueError):
        EgressPipeline(crossfade_ms=-1.0)
    with pytest.raises(ValueError):
        EgressPipeline(frame_ms=0.0)
    with pytest.raises(ValueError):
        EgressPipeline(soft_limit_threshold=1.5)
    with pytest.raises(ValueError):
        EgressPipeline(frame_ms=20.0, jitter_capacity_ms=5.0)
    with pytest.raises(ValueError):
        EgressPipeline(unknown_kwarg=True)

    invalid_v02_egress_kwargs: list[dict[str, object]] = [
        {"leading_silence_threshold_db": -95.0},
        {"leading_silence_threshold_db": 1.0},
        {"leading_silence_threshold_db": float("nan")},
        {"leading_silence_threshold_db": float("inf")},
        {"max_leading_trim_ms": -1.0},
        {"max_leading_trim_ms": 5001.0},
        {"max_leading_trim_ms": float("nan")},
        {"leading_trim_keep_ms": -1.0},
        {"leading_trim_keep_ms": 101.0},
        {"leading_trim_keep_ms": float("inf")},
        {"target_lufs": -41.0},
        {"target_lufs": -4.0},
        {"target_lufs": float("nan")},
        {"target_lufs": float("-inf")},
        {"loudness_gate_lufs": -85.0},
        {"loudness_gate_lufs": -9.0},
        {"loudness_gate_lufs": float("nan")},
        {"target_lufs": -18.0, "loudness_gate_lufs": -18.0},
        {"target_lufs": -18.0, "loudness_gate_lufs": -15.0},
        {"loudness_max_gain_db": -0.5},
        {"loudness_max_gain_db": 25.0},
        {"loudness_max_gain_db": float("nan")},
        {"loudness_min_gain_db": -25.0},
        {"loudness_min_gain_db": 0.5},
        {"loudness_min_gain_db": float("inf")},
        {"loudness_attack_ms": 0.5},
        {"loudness_attack_ms": 5001.0},
        {"loudness_attack_ms": float("nan")},
        {"loudness_release_ms": 0.5},
        {"loudness_release_ms": 5001.0},
        {"loudness_release_ms": float("inf")},
    ]
    for bad_kwargs in invalid_v02_egress_kwargs:
        with pytest.raises(ValueError):
            EgressPipeline(**bad_kwargs)

    with pytest.raises(ValueError):
        SlidingWindowStitcher(0, 8, 240)
    with pytest.raises(ValueError):
        SlidingWindowStitcher(10, 8, 240)
    with pytest.raises(ValueError):
        SlidingWindowStitcher(4, 8, 0)

    ingress = IngressPipeline()
    egress = EgressPipeline()
    stitcher = SlidingWindowStitcher(4, 8, 120)

    arr_2d = np.zeros((2, 480), dtype=np.float32)
    arr_0d = np.array(0.0, dtype=np.float32)
    non_contig = np.zeros(960, dtype=np.float32)[::2]
    arr_f64 = np.zeros(480, dtype=np.float64)
    arr_i32 = np.zeros(480, dtype=np.int32)
    odd_bytes = b"\x00\x01\x02"

    for bad in (arr_2d, arr_0d, non_contig, arr_f64, arr_i32, odd_bytes, [0.0, 1.0], "pcm"):
        with pytest.raises(ValueError):
            ingress.push(bad)
        with pytest.raises(ValueError):
            egress.push(bad)
        with pytest.raises(ValueError):
            stitcher.extract_step(bad)

    stereo = IngressPipeline(channels=2, enhancer="dual_mic")
    with pytest.raises(ValueError):
        stereo.push(np.zeros(481, dtype=np.float32))

    with pytest.raises(ValueError):
        stitcher.extract_step(np.zeros(479, dtype=np.float32))
    with pytest.raises(ValueError):
        stitcher.extract_window(np.zeros(479, dtype=np.float32), 5, 2)
    with pytest.raises(ValueError):
        stitcher.extract_window(np.zeros(600, dtype=np.float32), 3, 4)


def test_multithreaded_concurrency_isolation_and_gil_release() -> None:
    audio_10s = np.concatenate(
        [
            make_utterance_stream_48k(
                silence_before=0.5, speech_dur=1.4, silence_after=0.6, seed=100 + i
            )
            for i in range(4)
        ]
    )
    assert audio_10s.size == 48_000 * 10

    def run_worker(worker_id: int) -> list[tuple[np.ndarray, int, int, float, float, float, bool]]:
        pipe = IngressPipeline(
            in_rate=48_000,
            out_rate=16_000,
            channels=1,
            enhancer="mono_wiener",
        )
        segments = pipe.push(audio_10s)
        segments.extend(pipe.flush())
        return [
            (
                seg.pcm,
                seg.start_sample,
                seg.end_sample,
                seg.start_ms,
                seg.end_ms,
                seg.speech_prob,
                seg.is_final,
            )
            for seg in segments
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_worker, range(8)))

    baseline = results[0]
    assert len(baseline) >= 4
    for worker_result in results[1:]:
        assert len(worker_result) == len(baseline)
        for ref_seg, cur_seg in zip(baseline, worker_result, strict=True):
            np.testing.assert_array_equal(ref_seg[0], cur_seg[0])
            assert ref_seg[1:] == cur_seg[1:]

    stop_heartbeat = threading.Event()
    started = threading.Event()
    heartbeat_times: list[float] = []

    def heartbeat() -> None:
        started.set()
        while not stop_heartbeat.is_set():
            heartbeat_times.append(time.perf_counter())
            time.sleep(0.0)

    audio_60s = np.tile(audio_10s, 6)
    thread = threading.Thread(target=heartbeat)
    thread.start()
    started.wait()
    pipe = IngressPipeline(enhancer="mono_wiener")
    t_start = time.perf_counter()
    pipe.push(audio_60s)
    t_end = time.perf_counter()
    stop_heartbeat.set()
    thread.join()

    inside_ticks = sum(1 for ts in heartbeat_times if t_start < ts < t_end)
    assert t_end > t_start
    assert inside_ticks >= 10
