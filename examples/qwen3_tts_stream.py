from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import time
from typing import Iterator, Literal
import wave

import numpy as np
from numpy.typing import NDArray

from hopflow import EgressPipeline, SlidingWindowStitcher

WindowName = Literal["hann", "sqrt_hann", "linear"]

SAMPLE_RATE_24K = 24_000
SAMPLES_PER_FRAME_12HZ = 1_920


@dataclass
class StreamMetrics:
    mode: str
    window: WindowName
    sample_rate: int
    chunk_count: int
    first_emit_ms: float
    total_wall_ms: float
    audio_sec: float
    rtf: float
    raw_jump_energy: float
    hopflow_jump_energy: float
    jump_reduction_pct: float
    leading_trimmed_ms: float
    current_gain_db: float
    estimated_lufs: float | None
    raw_audio: NDArray[np.float32]
    stitched_audio: NDArray[np.float32]


def write_wav_pcm16(path: Path, pcm: NDArray[np.float32], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm, -1.0, 1.0)
    pcm16 = np.round(clipped * 32_767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def raw_boundary_jump_energy(audio: NDArray[np.float32], boundary_indices: list[int]) -> float:
    if audio.size < 2 or not boundary_indices:
        return 0.0
    jumps = [
        float((audio[idx] - audio[idx - 1]) ** 2)
        for idx in boundary_indices
        if 1 <= idx < audio.size
    ]
    return float(np.mean(jumps)) if jumps else 0.0


def crossfade_region_jump_energy(
    audio: NDArray[np.float32], region_starts: list[int], crossfade_samples: int
) -> float:
    if audio.size < 2 or not region_starts:
        return 0.0
    span = max(crossfade_samples, 2)
    energies: list[float] = []
    for start in region_starts:
        lo = max(0, start)
        hi = min(audio.size, lo + span)
        if hi - lo < 2:
            continue
        diffs = np.diff(audio[lo:hi])
        energies.append(float(np.mean(diffs * diffs)))
    return float(np.mean(energies)) if energies else 0.0


def mock_decoded_windows(
    total_frames: int,
    emit_every_frames: int,
    decode_window_frames: int,
    samples_per_frame: int = SAMPLES_PER_FRAME_12HZ,
    sample_rate: int = SAMPLE_RATE_24K,
    seed: int = 7,
    leading_silence_ms: float = 0.0,
) -> Iterator[tuple[NDArray[np.float32], int, int]]:
    rng = np.random.default_rng(seed)
    leading_silence_samples = (
        int(round(leading_silence_ms * sample_rate / 1_000.0))
        if leading_silence_ms > 0.0
        else 0
    )
    noise_sigma = 10.0 ** (-60.0 / 20.0)
    emitted = 0
    chunk_idx = 0
    while emitted < total_frames:
        new_frames = min(emit_every_frames, total_frames - emitted)
        total_so_far = emitted + new_frames
        context_frames = min(emitted, decode_window_frames - new_frames)
        valid_frames = context_frames + new_frames

        n = valid_frames * samples_per_frame
        global_idx = np.arange(n, dtype=np.int64) + (total_so_far - valid_frames) * samples_per_frame
        t = global_idx.astype(np.float64) / sample_rate
        phase_shift = chunk_idx * 1.45
        dc_bias = 0.035 if chunk_idx % 2 == 0 else -0.030
        wave_win = (
            0.48 * np.sin(2.0 * np.pi * 230.0 * t + phase_shift)
            + 0.24 * np.sin(2.0 * np.pi * 460.0 * t + 0.7 * phase_shift)
            + 0.14 * np.cos(2.0 * np.pi * 920.0 * t + 0.4)
            + 0.06 * np.sin(2.0 * np.pi * 1_840.0 * t)
            + rng.normal(0.0, 0.008, size=n)
            + dc_bias
        )
        if leading_silence_samples > 0:
            silence_mask = global_idx < leading_silence_samples
            if np.any(silence_mask):
                wave_win = np.where(
                    silence_mask,
                    rng.normal(0.0, noise_sigma, size=n),
                    wave_win,
                )
        padded = np.zeros(decode_window_frames * samples_per_frame, dtype=np.float32)
        padded[:n] = np.clip(wave_win, -0.96, 0.96).astype(np.float32)
        yield padded, valid_frames, new_frames
        emitted = total_so_far
        chunk_idx += 1


def stream_with_hopflow_egress(
    raw_chunks: Iterator[tuple[NDArray[np.float32], int]],
    window: WindowName,
    crossfade_ms: float,
    frame_ms: float | None,
    soft_limit: bool,
    dc_block: bool,
    mode: str,
    trim_leading_silence: bool = False,
    leading_silence_threshold_db: float = -45.0,
    max_leading_trim_ms: float = 300.0,
    leading_trim_keep_ms: float = 10.0,
    target_lufs: float | None = None,
) -> StreamMetrics:
    egress: EgressPipeline | None = None
    sample_rate = SAMPLE_RATE_24K
    raw_parts: list[NDArray[np.float32]] = []
    stitched_parts: list[NDArray[np.float32]] = []
    raw_boundaries: list[int] = []
    stitched_boundaries: list[int] = []
    raw_cursor = 0
    stitched_cursor = 0
    first_emit_ms: float | None = None
    t_start = time.perf_counter()

    for chunk, sr in raw_chunks:
        chunk_f32 = np.ascontiguousarray(chunk, dtype=np.float32)
        if chunk_f32.size == 0:
            continue
        if egress is None:
            sample_rate = sr
            egress = EgressPipeline(
                sample_rate=sample_rate,
                crossfade_ms=crossfade_ms,
                window=window,
                soft_limit=soft_limit,
                frame_ms=frame_ms,
                dc_block=dc_block,
                trim_leading_silence=trim_leading_silence,
                leading_silence_threshold_db=leading_silence_threshold_db,
                max_leading_trim_ms=max_leading_trim_ms,
                leading_trim_keep_ms=leading_trim_keep_ms,
                target_lufs=target_lufs,
            )
        if raw_cursor > 0:
            raw_boundaries.append(raw_cursor)
            boundary_num = len(raw_boundaries)
            stitched_boundaries.append(max(0, raw_cursor - boundary_num * egress.crossfade_samples))
        raw_parts.append(chunk_f32)
        raw_cursor += int(chunk_f32.size)

        out = egress.push(chunk_f32)
        if out.size > 0:
            if first_emit_ms is None:
                first_emit_ms = (time.perf_counter() - t_start) * 1_000.0
            stitched_parts.append(out)
            stitched_cursor += int(out.size)

    if egress is not None:
        tail = egress.flush()
        if tail.size > 0:
            if first_emit_ms is None:
                first_emit_ms = (time.perf_counter() - t_start) * 1_000.0
            stitched_parts.append(tail)
            stitched_cursor += int(tail.size)

    total_wall_ms = (time.perf_counter() - t_start) * 1_000.0
    raw_audio = np.concatenate(raw_parts) if raw_parts else np.zeros(0, dtype=np.float32)
    stitched_audio = (
        np.concatenate(stitched_parts) if stitched_parts else np.zeros(0, dtype=np.float32)
    )
    audio_sec = stitched_audio.size / sample_rate if sample_rate > 0 else 0.0
    rtf = (total_wall_ms / 1_000.0) / audio_sec if audio_sec > 0.0 else 0.0

    cf_samples = egress.crossfade_samples if egress is not None else 0
    trimmed_samples = egress.leading_trimmed_samples if egress is not None else 0
    if trimmed_samples > 0:
        stitched_boundaries = [
            b - trimmed_samples for b in stitched_boundaries if b >= trimmed_samples
        ]
    raw_jump = raw_boundary_jump_energy(raw_audio, raw_boundaries)
    hopflow_jump = crossfade_region_jump_energy(stitched_audio, stitched_boundaries, cf_samples)
    reduction_pct = ((raw_jump - hopflow_jump) / raw_jump * 100.0) if raw_jump > 0.0 else 0.0

    return StreamMetrics(
        mode=mode,
        window=window,
        sample_rate=sample_rate,
        chunk_count=len(raw_parts),
        first_emit_ms=first_emit_ms if first_emit_ms is not None else total_wall_ms,
        total_wall_ms=total_wall_ms,
        audio_sec=audio_sec,
        rtf=rtf,
        raw_jump_energy=raw_jump,
        hopflow_jump_energy=hopflow_jump,
        jump_reduction_pct=reduction_pct,
        leading_trimmed_ms=egress.leading_trimmed_ms if egress is not None else 0.0,
        current_gain_db=egress.current_gain_db if egress is not None else 0.0,
        estimated_lufs=egress.estimated_lufs if egress is not None else None,
        raw_audio=raw_audio,
        stitched_audio=stitched_audio,
    )


def run_mock_stream(
    total_frames: int,
    emit_every_frames: int,
    decode_window_frames: int,
    window: WindowName,
    crossfade_ms: float,
    frame_ms: float | None,
    leading_silence_ms: float = 0.0,
    trim_leading_silence: bool = False,
    leading_silence_threshold_db: float = -45.0,
    max_leading_trim_ms: float = 300.0,
    leading_trim_keep_ms: float = 10.0,
    target_lufs: float | None = None,
) -> StreamMetrics:
    stitcher = SlidingWindowStitcher(
        emit_every_frames=emit_every_frames,
        decode_window_frames=decode_window_frames,
        samples_per_frame=SAMPLES_PER_FRAME_12HZ,
    )

    def stitched_chunk_iter() -> Iterator[tuple[NDArray[np.float32], int]]:
        for padded_window, valid_frames, new_frames in mock_decoded_windows(
            total_frames=total_frames,
            emit_every_frames=emit_every_frames,
            decode_window_frames=decode_window_frames,
            leading_silence_ms=leading_silence_ms,
        ):
            if valid_frames == decode_window_frames and new_frames == emit_every_frames:
                chunk = stitcher.extract_step(padded_window)
            else:
                chunk = stitcher.extract_window(padded_window, valid_frames, new_frames)
            yield chunk, SAMPLE_RATE_24K

    metrics = stream_with_hopflow_egress(
        raw_chunks=stitched_chunk_iter(),
        window=window,
        crossfade_ms=crossfade_ms,
        frame_ms=frame_ms,
        soft_limit=True,
        dc_block=True,
        mode="mock",
        trim_leading_silence=trim_leading_silence,
        leading_silence_threshold_db=leading_silence_threshold_db,
        max_leading_trim_ms=max_leading_trim_ms,
        leading_trim_keep_ms=leading_trim_keep_ms,
        target_lufs=target_lufs,
    )
    assert stitcher.emitted_frames == total_frames
    return metrics


def run_qwen3_gpu_stream(
    model_id: str,
    text: str,
    language: str,
    ref_audio: str,
    ref_text: str,
    emit_every_frames: int,
    decode_window_frames: int,
    window: WindowName,
    crossfade_ms: float,
    frame_ms: float | None,
    use_compile: bool,
    warmup_runs: int,
    trim_leading_silence: bool = False,
    leading_silence_threshold_db: float = -45.0,
    max_leading_trim_ms: float = 300.0,
    leading_trim_keep_ms: float = 10.0,
    target_lufs: float | None = None,
) -> StreamMetrics:
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.set_float32_matmul_precision("high")
    attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") is not None else "sdpa"
    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    voice_clone_prompt = model.create_voice_clone_prompt(
        ref_audio=ref_audio,
        ref_text=ref_text,
    )

    if use_compile and hasattr(model, "enable_streaming_optimizations"):
        model.enable_streaming_optimizations(
            decode_window_frames=decode_window_frames,
            use_compile=True,
            use_cuda_graphs=False,
            compile_mode="reduce-overhead",
            use_fast_codebook=True,
            compile_codebook_predictor=True,
            compile_talker=True,
        )
        for _ in range(warmup_runs):
            for _chunk, _sr in model.stream_generate_voice_clone(
                text="Warmup streaming pipeline.",
                language=language,
                voice_clone_prompt=voice_clone_prompt,
                emit_every_frames=emit_every_frames,
                decode_window_frames=decode_window_frames,
                overlap_samples=0,
            ):
                pass

    raw_stream = model.stream_generate_voice_clone(
        text=text,
        language=language,
        voice_clone_prompt=voice_clone_prompt,
        emit_every_frames=emit_every_frames,
        decode_window_frames=decode_window_frames,
        overlap_samples=0,
    )
    return stream_with_hopflow_egress(
        raw_chunks=raw_stream,
        window=window,
        crossfade_ms=crossfade_ms,
        frame_ms=frame_ms,
        soft_limit=True,
        dc_block=True,
        mode="qwen3_gpu",
        trim_leading_silence=trim_leading_silence,
        leading_silence_threshold_db=leading_silence_threshold_db,
        max_leading_trim_ms=max_leading_trim_ms,
        leading_trim_keep_ms=leading_trim_keep_ms,
        target_lufs=target_lufs,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end streaming Qwen3-TTS egress example using hopflow."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run CPU synthetic 12.5 Hz sliding-window decoder instead of loading Qwen3-TTS.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        help="Hugging Face model id for Qwen3-TTS GPU mode.",
    )
    parser.add_argument(
        "--text",
        default="Hello from hopflow! Streaming speech synthesis now flows smoothly from the very first frame.",
        help="Text prompt for GPU mode.",
    )
    parser.add_argument("--language", default="English", help="Target language for GPU mode.")
    parser.add_argument("--ref-audio", default="", help="Reference voice WAV path for GPU mode.")
    parser.add_argument("--ref-text", default="", help="Transcript of reference audio for GPU mode.")
    parser.add_argument("--emit-every-frames", type=int, default=4)
    parser.add_argument("--decode-window-frames", type=int, default=80)
    parser.add_argument("--mock-total-frames", type=int, default=27)
    parser.add_argument("--mock-leading-silence-ms", type=float, default=0.0)
    parser.add_argument(
        "--window",
        choices=["hann", "sqrt_hann", "linear"],
        default="hann",
    )
    parser.add_argument("--crossfade-ms", type=float, default=10.0)
    parser.add_argument("--frame-ms", type=float, default=20.0)
    parser.add_argument("--trim-leading-silence", action="store_true")
    parser.add_argument("--leading-silence-threshold-db", type=float, default=-45.0)
    parser.add_argument("--max-leading-trim-ms", type=float, default=300.0)
    parser.add_argument("--leading-trim-keep-ms", type=float, default=10.0)
    parser.add_argument("--target-lufs", type=float, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verify-gates", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mock:
        metrics = run_mock_stream(
            total_frames=args.mock_total_frames,
            emit_every_frames=args.emit_every_frames,
            decode_window_frames=args.decode_window_frames,
            window=args.window,
            crossfade_ms=args.crossfade_ms,
            frame_ms=args.frame_ms if args.frame_ms > 0.0 else None,
            leading_silence_ms=args.mock_leading_silence_ms,
            trim_leading_silence=args.trim_leading_silence,
            leading_silence_threshold_db=args.leading_silence_threshold_db,
            max_leading_trim_ms=args.max_leading_trim_ms,
            leading_trim_keep_ms=args.leading_trim_keep_ms,
            target_lufs=args.target_lufs,
        )
    else:
        if not args.ref_audio or not args.ref_text:
            raise SystemExit("--ref-audio and --ref-text are required unless --mock is set")
        metrics = run_qwen3_gpu_stream(
            model_id=args.model,
            text=args.text,
            language=args.language,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            emit_every_frames=args.emit_every_frames,
            decode_window_frames=args.decode_window_frames,
            window=args.window,
            crossfade_ms=args.crossfade_ms,
            frame_ms=args.frame_ms if args.frame_ms > 0.0 else None,
            use_compile=not args.no_compile,
            warmup_runs=args.warmup_runs,
            trim_leading_silence=args.trim_leading_silence,
            leading_silence_threshold_db=args.leading_silence_threshold_db,
            max_leading_trim_ms=args.max_leading_trim_ms,
            leading_trim_keep_ms=args.leading_trim_keep_ms,
            target_lufs=args.target_lufs,
        )

    if args.output_dir is not None:
        write_wav_pcm16(args.output_dir / "raw_concat.wav", metrics.raw_audio, metrics.sample_rate)
        write_wav_pcm16(
            args.output_dir / f"hopflow_{metrics.window}.wav",
            metrics.stitched_audio,
            metrics.sample_rate,
        )

    est_lufs_str = (
        f"{metrics.estimated_lufs:.2f} LUFS" if metrics.estimated_lufs is not None else "None"
    )
    print(f"mode                 : {metrics.mode}")
    print(f"window               : {metrics.window} ({args.crossfade_ms:.1f} ms)")
    print(f"chunks               : {metrics.chunk_count}")
    print(f"audio_duration       : {metrics.audio_sec:.3f} s @ {metrics.sample_rate} Hz")
    print(f"first_emit_ttfa      : {metrics.first_emit_ms:.3f} ms")
    print(f"total_wall_time      : {metrics.total_wall_ms:.3f} ms (RTF={metrics.rtf:.5f})")
    print(f"raw_jump_energy      : {metrics.raw_jump_energy:.6f}")
    print(f"hopflow_jump_energy  : {metrics.hopflow_jump_energy:.6f}")
    print(f"jump_reduction_pct   : {metrics.jump_reduction_pct:.2f}% [gate: >= 50.0%]")
    print(f"leading_trimmed_ms   : {metrics.leading_trimmed_ms:.2f} ms")
    print(f"current_gain_db      : {metrics.current_gain_db:+.2f} dB")
    print(f"estimated_lufs       : {est_lufs_str}")

    if args.verify_gates:
        if metrics.jump_reduction_pct < 50.0:
            return 1
        if (
            args.trim_leading_silence
            and args.mock_leading_silence_ms >= 50.0
            and metrics.leading_trimmed_ms < args.mock_leading_silence_ms - 25.0
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
