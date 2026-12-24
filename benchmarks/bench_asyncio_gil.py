from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import platform
import resource
import statistics
import sys
import time
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft
from scipy import signal as sp_signal

import hopflow
from hopflow import IngressPipeline

SAMPLE_RATE_IN = 48_000
SAMPLE_RATE_OUT = 16_000
CHUNK_MS = 20
CHUNK_SAMPLES_IN = SAMPLE_RATE_IN * CHUNK_MS // 1_000
HOP_48K = 480
WIN_48K = 960
FFT_SIZE = 1_024
FRAME_16K = 160
ARRIVAL_SUB_BATCHES = 4
PACED_PROBE_INTERVAL_SEC = 0.004
SATURATED_PROBE_INTERVAL_SEC = 0.002

GATE_CONCURRENCY = 32
GATE_LOOP_P99_MS = 2.0
GATE_CPU_SPEEDUP = 3.0


class StreamProcessor(Protocol):
    def push(self, chunk: NDArray[np.float32]) -> list[NDArray[np.float32]]: ...
    def flush(self) -> list[NDArray[np.float32]]: ...


def build_audio_chunks(duration_sec: float, seed: int = 17) -> list[NDArray[np.float32]]:
    num_chunks = int(round(duration_sec * 1_000.0 / CHUNK_MS))
    total_samples = num_chunks * CHUNK_SAMPLES_IN
    rng = np.random.default_rng(seed)
    t = np.arange(total_samples, dtype=np.float64) / SAMPLE_RATE_IN
    f0 = 180.0 + 18.0 * np.sin(2.0 * np.pi * 3.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / SAMPLE_RATE_IN
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
    voiced = 0.34 * env * (
        0.50 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase + 0.4)
        + 0.16 * np.sin(3.0 * phase + 1.1)
        + 0.10 * np.sin(5.0 * phase + 0.7)
        + 0.06 * np.sin(8.0 * phase + 2.0)
        + 0.04 * np.sin(12.0 * phase + 1.5)
    )
    cycle_pos = np.mod(t, 1.5)
    speech_mask = (cycle_pos >= 0.3) & (cycle_pos < 1.1)
    noise = rng.normal(0.0, 0.004, size=total_samples)
    signal = np.where(speech_mask, voiced + noise, noise)
    pcm = np.ascontiguousarray(np.clip(signal, -0.98, 0.98), dtype=np.float32)
    return [
        np.ascontiguousarray(pcm[i * CHUNK_SAMPLES_IN : (i + 1) * CHUNK_SAMPLES_IN])
        for i in range(num_chunks)
    ]


class HopflowStream:
    def __init__(self) -> None:
        self._pipe = IngressPipeline(
            in_rate=SAMPLE_RATE_IN,
            out_rate=SAMPLE_RATE_OUT,
            channels=1,
            enhancer="mono_wiener",
            pre_roll_ms=250,
            max_segment_sec=28.0,
        )

    def push(self, chunk: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        return [seg.pcm for seg in self._pipe.push(chunk)]

    def flush(self) -> list[NDArray[np.float32]]:
        return [seg.pcm for seg in self._pipe.flush()]


class ScipySpectralDenoiser:
    _BAND_EDGES_HZ = (
        0.0,
        150.0,
        300.0,
        450.0,
        650.0,
        900.0,
        1200.0,
        1600.0,
        2100.0,
        2700.0,
        3400.0,
        4400.0,
        5800.0,
        7800.0,
        10500.0,
        14500.0,
        24000.0,
    )

    def __init__(self) -> None:
        n = np.arange(WIN_48K, dtype=np.float64)
        hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * (n + 0.5) / WIN_48K))
        self._win = np.sqrt(hann).astype(np.float32)
        freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE_IN)
        edges = np.asarray(self._BAND_EDGES_HZ, dtype=np.float64)
        bin_indices = np.searchsorted(freqs, edges)
        self._band_starts = np.clip(bin_indices[:-1], 0, freqs.size - 1)
        self._band_ends = np.clip(bin_indices[1:], 1, freqs.size)
        self._band_counts = np.maximum(self._band_ends - self._band_starts, 1).astype(np.float32)
        self._band_map = np.clip(np.searchsorted(edges[1:], freqs, side="right"), 0, 15)
        self._speech_bins = (freqs >= 300.0) & (freqs <= 3400.0)
        self._in_buf = np.zeros(WIN_48K, dtype=np.float32)
        self._ola_buf = np.zeros(HOP_48K, dtype=np.float32)
        self._fft_in = np.zeros(FFT_SIZE, dtype=np.float32)
        self._noise_psd = np.full(16, 1e-4, dtype=np.float32)
        self._prev_gain = np.ones(16, dtype=np.float32)
        self._prev_mag2 = np.full(16, 1e-4, dtype=np.float32)

    def process_frame_480(self, frame: NDArray[np.float32]) -> tuple[NDArray[np.float32], float]:
        self._in_buf[:HOP_48K] = self._in_buf[HOP_48K:]
        self._in_buf[HOP_48K:] = frame
        self._fft_in[:WIN_48K] = self._in_buf * self._win
        self._fft_in[WIN_48K:] = 0.0

        spec = sp_fft.rfft(self._fft_in)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
        band_energy = np.add.reduceat(mag2, self._band_starts) / self._band_counts

        post_snr = band_energy / np.maximum(self._noise_psd, 1e-8)
        prior_snr = 0.92 * (self._prev_gain * self._prev_gain * self._prev_mag2) / np.maximum(
            self._noise_psd, 1e-8
        ) + 0.08 * np.maximum(post_snr - 1.0, 0.0)
        gain = np.clip(prior_snr / (1.0 + prior_snr), 0.12, 1.0).astype(np.float32)

        update_rate = np.where(post_snr < 2.2, 0.05, 0.004).astype(np.float32)
        self._noise_psd = (1.0 - update_rate) * self._noise_psd + update_rate * band_energy
        self._prev_gain = gain
        self._prev_mag2 = band_energy

        spec *= gain[self._band_map]
        synth = sp_fft.irfft(spec, n=FFT_SIZE)[:WIN_48K].astype(np.float32, copy=False) * self._win
        out = self._ola_buf + synth[:HOP_48K]
        self._ola_buf[:] = synth[HOP_48K:]

        speech_band_snr = float(np.mean(mag2[self._speech_bins])) / (
            float(np.mean(self._noise_psd[2:10])) + 1e-8
        )
        speech_prob = speech_band_snr / (1.0 + speech_band_snr)
        return out, speech_prob


class PythonVadSegmenter:
    def __init__(self, pre_roll_frames: int = 25, hangover_frames: int = 30) -> None:
        self._pre_roll: deque[NDArray[np.float32]] = deque(maxlen=pre_roll_frames)
        self._active: list[NDArray[np.float32]] = []
        self._in_speech = False
        self._hangover_left = 0
        self._hangover_frames = hangover_frames
        self._noise_rms = 0.004

    def push_frame(self, frame_16k: NDArray[np.float32], spp: float) -> list[NDArray[np.float32]]:
        rms = float(np.sqrt(np.mean(frame_16k * frame_16k)))
        snr_db = 20.0 * math.log10(max(rms, 1e-7) / max(self._noise_rms, 1e-7))
        voiced = (rms >= 0.008 and snr_db >= 6.0) or (rms >= 0.006 and spp >= 0.75)

        if not self._in_speech:
            if voiced:
                self._in_speech = True
                self._hangover_left = self._hangover_frames
                self._active.extend(self._pre_roll)
                self._pre_roll.clear()
                self._active.append(frame_16k.copy())
            else:
                self._noise_rms = 0.96 * self._noise_rms + 0.04 * rms
                self._pre_roll.append(frame_16k.copy())
            return []

        self._active.append(frame_16k.copy())
        if voiced or (rms >= 0.006 and snr_db >= 3.0):
            self._hangover_left = self._hangover_frames
            return []

        self._hangover_left -= 1
        if self._hangover_left <= 0:
            seg = np.concatenate(self._active)
            self._active.clear()
            self._in_speech = False
            return [seg]
        return []

    def flush(self) -> list[NDArray[np.float32]]:
        if not self._active:
            return []
        seg = np.concatenate(self._active)
        self._active.clear()
        self._in_speech = False
        return [seg]


class TorchaudioScipyStream:
    def __init__(self) -> None:
        import torch
        import torchaudio

        self._torch = torch
        self._denoiser = ScipySpectralDenoiser()
        self._vad = PythonVadSegmenter()
        self._resampler = torchaudio.transforms.Resample(
            orig_freq=SAMPLE_RATE_IN,
            new_freq=SAMPLE_RATE_OUT,
            dtype=torch.float32,
        )

    def push(self, chunk: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        segments: list[NDArray[np.float32]] = []
        n_frames = chunk.size // HOP_48K
        for idx in range(n_frames):
            frame_48k = chunk[idx * HOP_48K : (idx + 1) * HOP_48K]
            enhanced_48k, spp = self._denoiser.process_frame_480(frame_48k)
            with self._torch.inference_mode():
                down_16k = self._resampler(self._torch.from_numpy(enhanced_48k)).numpy()
            segments.extend(self._vad.push_frame(down_16k[:FRAME_16K], spp))
        return segments

    def flush(self) -> list[NDArray[np.float32]]:
        return self._vad.flush()


class ScipyStream:
    def __init__(self) -> None:
        self._denoiser = ScipySpectralDenoiser()
        self._vad = PythonVadSegmenter()

    def push(self, chunk: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        segments: list[NDArray[np.float32]] = []
        n_frames = chunk.size // HOP_48K
        for idx in range(n_frames):
            frame_48k = chunk[idx * HOP_48K : (idx + 1) * HOP_48K]
            enhanced_48k, spp = self._denoiser.process_frame_480(frame_48k)
            down_16k = sp_signal.resample_poly(enhanced_48k, up=1, down=3).astype(
                np.float32, copy=False
            )
            segments.extend(self._vad.push_frame(down_16k[:FRAME_16K], spp))
        return segments

    def flush(self) -> list[NDArray[np.float32]]:
        return self._vad.flush()


@dataclass
class TrialResult:
    mode: str
    backend: str
    concurrency: int
    trial_index: int
    wall_sec: float
    user_cpu_sec: float
    sys_cpu_sec: float
    cpu_sec: float
    loop_p50_ms: float
    loop_p95_ms: float
    loop_p99_ms: float
    loop_max_ms: float
    probe_samples: int
    chunks_processed: int
    late_chunks: int
    segments_emitted: int
    samples_emitted: int
    errors: int
    first_error: str | None
    checksum: float


@dataclass
class GroupSummary:
    concurrency: int
    backend: str
    wall_med_ms: float
    loop_p99_med: float
    loop_p99_min: float
    loop_p99_max: float
    cpu_med_ms: float
    cpu_min_ms: float
    cpu_max_ms: float
    sys_cpu_med_ms: float
    late_med: float
    cpu_speedup: float


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def read_process_cpu_times() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime), float(usage.ru_stime)


def make_stream(backend: str) -> StreamProcessor:
    if backend == "hopflow":
        return HopflowStream()
    if backend == "torchaudio_scipy":
        return TorchaudioScipyStream()
    return ScipyStream()


async def run_saturated_trial_async(
    backend: str,
    concurrency: int,
    trial_index: int,
    chunks: list[NDArray[np.float32]],
    max_workers: int,
) -> TrialResult:
    streams = [make_stream(backend) for _ in range(concurrency)]
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=max_workers)
    stop_probe = asyncio.Event()
    lags_ms: list[float] = []

    async def heartbeat_probe() -> None:
        next_tick = loop.time() + SATURATED_PROBE_INTERVAL_SEC
        while not stop_probe.is_set():
            wait = next_tick - loop.time()
            await asyncio.sleep(wait if wait > 0.0 else 0.0)
            now = loop.time()
            lags_ms.append(max(0.0, (now - next_tick) * 1_000.0))
            next_tick = now + SATURATED_PROBE_INTERVAL_SEC

    async def drive_stream(stream_id: int) -> tuple[int, int, int, int, str | None, float]:
        proc = streams[stream_id]
        processed = 0
        seg_count = 0
        sample_count = 0
        err_count = 0
        first_err: str | None = None
        checksum = 0.0

        for chunk in chunks:
            try:
                emitted = await loop.run_in_executor(pool, proc.push, chunk)
                processed += 1
                for pcm in emitted:
                    seg_count += 1
                    sample_count += int(pcm.size)
                    if pcm.size > 0:
                        checksum += float(abs(pcm[0]) + abs(pcm[-1]))
            except Exception as exc:
                err_count += 1
                if first_err is None:
                    first_err = f"{type(exc).__name__}: {exc}"

        try:
            tail = await loop.run_in_executor(pool, proc.flush)
            for pcm in tail:
                seg_count += 1
                sample_count += int(pcm.size)
                if pcm.size > 0:
                    checksum += float(abs(pcm[0]) + abs(pcm[-1]))
        except Exception as exc:
            err_count += 1
            if first_err is None:
                first_err = f"{type(exc).__name__}: {exc}"

        return processed, seg_count, sample_count, err_count, first_err, checksum

    probe_task = asyncio.create_task(heartbeat_probe())
    u0, s0 = read_process_cpu_times()
    wall_start = time.perf_counter()

    try:
        worker_stats = await asyncio.gather(*(drive_stream(i) for i in range(concurrency)))
    finally:
        stop_probe.set()
        await probe_task
        wall_sec = time.perf_counter() - wall_start
        u1, s1 = read_process_cpu_times()
        pool.shutdown(wait=True)

    user_cpu_sec = u1 - u0
    sys_cpu_sec = s1 - s0
    return TrialResult(
        mode="saturated",
        backend=backend,
        concurrency=concurrency,
        trial_index=trial_index,
        wall_sec=wall_sec,
        user_cpu_sec=user_cpu_sec,
        sys_cpu_sec=sys_cpu_sec,
        cpu_sec=user_cpu_sec + sys_cpu_sec,
        loop_p50_ms=percentile(lags_ms, 50.0),
        loop_p95_ms=percentile(lags_ms, 95.0),
        loop_p99_ms=percentile(lags_ms, 99.0),
        loop_max_ms=max(lags_ms),
        probe_samples=len(lags_ms),
        chunks_processed=sum(s[0] for s in worker_stats),
        late_chunks=0,
        segments_emitted=sum(s[1] for s in worker_stats),
        samples_emitted=sum(s[2] for s in worker_stats),
        errors=sum(s[3] for s in worker_stats),
        first_error=next((s[4] for s in worker_stats if s[4] is not None), None),
        checksum=sum(s[5] for s in worker_stats),
    )


async def run_paced_trial_async(
    backend: str,
    concurrency: int,
    trial_index: int,
    chunks: list[NDArray[np.float32]],
    max_workers: int,
) -> TrialResult:
    streams = [make_stream(backend) for _ in range(concurrency)]
    queues: list[asyncio.Queue[tuple[float, NDArray[np.float32]] | None]] = [
        asyncio.Queue() for _ in range(concurrency)
    ]

    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=max_workers)
    stop_probe = asyncio.Event()
    lags_ms: list[float] = []
    chunk_period = CHUNK_MS / 1_000.0
    sub_period = chunk_period / ARRIVAL_SUB_BATCHES

    async def heartbeat_probe() -> None:
        next_tick = loop.time() + PACED_PROBE_INTERVAL_SEC
        while not stop_probe.is_set():
            wait = next_tick - loop.time()
            await asyncio.sleep(wait if wait > 0.0 else 0.0)
            now = loop.time()
            lags_ms.append(max(0.0, (now - next_tick) * 1_000.0))
            next_tick = now + PACED_PROBE_INTERVAL_SEC

    async def producer() -> None:
        base = loop.time()
        tick = 0
        for chunk in chunks:
            for group in range(ARRIVAL_SUB_BATCHES):
                scheduled = base + tick * sub_period
                wait = scheduled - loop.time()
                if wait > 0.0:
                    await asyncio.sleep(wait)
                enqueue_time = loop.time()
                for sid in range(group, concurrency, ARRIVAL_SUB_BATCHES):
                    queues[sid].put_nowait((enqueue_time, chunk))
                tick += 1
        for q in queues:
            q.put_nowait(None)

    async def drive_stream(stream_id: int) -> tuple[int, int, int, int, int, str | None, float]:
        proc = streams[stream_id]
        q = queues[stream_id]
        processed = 0
        late = 0
        seg_count = 0
        sample_count = 0
        err_count = 0
        first_err: str | None = None
        checksum = 0.0

        while True:
            item = await q.get()
            if item is None:
                break
            enqueue_time, chunk = item
            try:
                emitted = await loop.run_in_executor(pool, proc.push, chunk)
                processed += 1
                if loop.time() - enqueue_time > chunk_period:
                    late += 1
                for pcm in emitted:
                    seg_count += 1
                    sample_count += int(pcm.size)
                    if pcm.size > 0:
                        checksum += float(abs(pcm[0]) + abs(pcm[-1]))
            except Exception as exc:
                err_count += 1
                if first_err is None:
                    first_err = f"{type(exc).__name__}: {exc}"

        try:
            tail = await loop.run_in_executor(pool, proc.flush)
            for pcm in tail:
                seg_count += 1
                sample_count += int(pcm.size)
                if pcm.size > 0:
                    checksum += float(abs(pcm[0]) + abs(pcm[-1]))
        except Exception as exc:
            err_count += 1
            if first_err is None:
                first_err = f"{type(exc).__name__}: {exc}"

        return processed, late, seg_count, sample_count, err_count, first_err, checksum

    probe_task = asyncio.create_task(heartbeat_probe())
    u0, s0 = read_process_cpu_times()
    wall_start = time.perf_counter()

    try:
        gathered = await asyncio.gather(
            producer(),
            *(drive_stream(i) for i in range(concurrency)),
        )
    finally:
        stop_probe.set()
        await probe_task
        wall_sec = time.perf_counter() - wall_start
        u1, s1 = read_process_cpu_times()
        pool.shutdown(wait=True)

    worker_stats = gathered[1:]
    user_cpu_sec = u1 - u0
    sys_cpu_sec = s1 - s0
    return TrialResult(
        mode="paced",
        backend=backend,
        concurrency=concurrency,
        trial_index=trial_index,
        wall_sec=wall_sec,
        user_cpu_sec=user_cpu_sec,
        sys_cpu_sec=sys_cpu_sec,
        cpu_sec=user_cpu_sec + sys_cpu_sec,
        loop_p50_ms=percentile(lags_ms, 50.0),
        loop_p95_ms=percentile(lags_ms, 95.0),
        loop_p99_ms=percentile(lags_ms, 99.0),
        loop_max_ms=max(lags_ms),
        probe_samples=len(lags_ms),
        chunks_processed=sum(s[0] for s in worker_stats),
        late_chunks=sum(s[1] for s in worker_stats),
        segments_emitted=sum(s[2] for s in worker_stats),
        samples_emitted=sum(s[3] for s in worker_stats),
        errors=sum(s[4] for s in worker_stats),
        first_error=next((s[5] for s in worker_stats if s[5] is not None), None),
        checksum=sum(s[6] for s in worker_stats),
    )


def run_saturated_single_thread_check(
    baseline: str, chunks: list[NDArray[np.float32]], streams_count: int = GATE_CONCURRENCY
) -> None:
    print(
        f"=== Pure Single-Thread DSP Check ({streams_count} streams x {len(chunks)} chunks, no asyncio) ==="
    )
    results_ms: dict[str, float] = {}
    for backend in ("hopflow", baseline):
        streams = [make_stream(backend) for _ in range(streams_count)]
        u0, s0 = read_process_cpu_times()
        t0 = time.perf_counter()
        segs = 0
        samples = 0
        for chunk in chunks:
            for stream in streams:
                for pcm in stream.push(chunk):
                    segs += 1
                    samples += int(pcm.size)
        for stream in streams:
            for pcm in stream.flush():
                segs += 1
                samples += int(pcm.size)
        wall_ms = (time.perf_counter() - t0) * 1_000.0
        u1, s1 = read_process_cpu_times()
        cpu_ms = ((u1 - u0) + (s1 - s0)) * 1_000.0
        results_ms[backend] = cpu_ms
        print(
            f"  {backend:16s}: wall={wall_ms:7.1f}ms | cpu={cpu_ms:7.1f}ms | "
            f"per-20ms-chunk={cpu_ms / (streams_count * len(chunks)):.4f}ms | segs={segs} samples={samples}"
        )
    ratio = results_ms[baseline] / results_ms["hopflow"]
    print(f"  pure DSP CPU speedup: {ratio:.2f}x ({baseline} / hopflow)")
    print()


def profile_single_stream_stages(
    baseline: str, chunks: list[NDArray[np.float32]]
) -> None:
    print("=== Stage Profile (separate non-reported run, 1 stream, 100 chunks) ===")
    sample_chunks = chunks[:100]

    hf_pipe = HopflowStream()
    t0 = time.perf_counter()
    hf_segs = 0
    for c in sample_chunks:
        hf_segs += len(hf_pipe.push(c))
    hf_segs += len(hf_pipe.flush())
    hf_ms = (time.perf_counter() - t0) * 1_000.0
    print(
        f"  hopflow total          : {hf_ms:.3f} ms ({hf_ms / len(sample_chunks):.4f} ms/20ms chunk, segs={hf_segs})"
    )

    denoiser = ScipySpectralDenoiser()
    vad = PythonVadSegmenter()
    if baseline == "torchaudio_scipy":
        import torch
        import torchaudio

        resampler = torchaudio.transforms.Resample(
            orig_freq=SAMPLE_RATE_IN,
            new_freq=SAMPLE_RATE_OUT,
            dtype=torch.float32,
        )

        def resample_frame(frame: NDArray[np.float32]) -> NDArray[np.float32]:
            with torch.inference_mode():
                return resampler(torch.from_numpy(frame)).numpy()
    else:

        def resample_frame(frame: NDArray[np.float32]) -> NDArray[np.float32]:
            return sp_signal.resample_poly(frame, up=1, down=3).astype(np.float32, copy=False)

    denoise_s = 0.0
    resample_s = 0.0
    vad_s = 0.0
    base_segs = 0
    for c in sample_chunks:
        for idx in range(c.size // HOP_48K):
            frame_48k = c[idx * HOP_48K : (idx + 1) * HOP_48K]
            t_d0 = time.perf_counter()
            enhanced_48k, spp = denoiser.process_frame_480(frame_48k)
            t_d1 = time.perf_counter()
            down_16k = resample_frame(enhanced_48k)
            t_r1 = time.perf_counter()
            base_segs += len(vad.push_frame(down_16k[:FRAME_16K], spp))
            t_v1 = time.perf_counter()
            denoise_s += t_d1 - t_d0
            resample_s += t_r1 - t_d1
            vad_s += t_v1 - t_r1
    base_segs += len(vad.flush())

    total_ms = (denoise_s + resample_s + vad_s) * 1_000.0
    d_ms = denoise_s * 1_000.0
    r_ms = resample_s * 1_000.0
    v_ms = vad_s * 1_000.0
    print(
        f"  {baseline:16s} total : {total_ms:.3f} ms ({total_ms / len(sample_chunks):.4f} ms/20ms chunk, segs={base_segs})"
    )
    print(f"    denoise_48k          : {d_ms:.3f} ms ({d_ms / total_ms * 100.0:.1f}%)")
    print(f"    resample_48k_16k     : {r_ms:.3f} ms ({r_ms / total_ms * 100.0:.1f}%)")
    print(f"    vad_16k              : {v_ms:.3f} ms ({v_ms / total_ms * 100.0:.1f}%)")
    print()


def configure_runtime(baseline: str) -> str:
    if baseline == "torchaudio_scipy":
        import torch
        import torchaudio

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        return (
            f"torch={torch.__version__} (threads={torch.get_num_threads()}), "
            f"torchaudio={torchaudio.__version__}"
        )
    return "scipy-only (torchaudio not requested)"


def print_environment(
    mode: str, baseline: str, workers: int, saturated_sec: float, paced_sec: float, trials: int
) -> None:
    import scipy

    torch_info = configure_runtime(baseline)
    load1, load5, load15 = os.getloadavg()
    print("=== Environment ===")
    print(f"  python       : {sys.version.split()[0]} ({platform.machine()}, {platform.platform()})")
    print(f"  cpu_count    : {os.cpu_count()} | loadavg={load1:.2f} {load5:.2f} {load15:.2f}")
    print(f"  hopflow      : {hopflow.__version__} ({hopflow.__file__})")
    print(f"  numpy/scipy  : numpy={np.__version__}, scipy={scipy.__version__}")
    print(f"  baseline     : {baseline} | {torch_info}")
    print(
        f"  harness      : mode={mode}, workers={workers}, chunk={CHUNK_MS}ms, "
        f"saturated_audio={saturated_sec:.1f}s, paced_audio={paced_sec:.1f}s, trials={trials} (interleaved)"
    )
    print()


def build_group_summary(
    concurrency: int, backend: str, results: list[TrialResult], speedup: float
) -> GroupSummary:
    p99s = [r.loop_p99_ms for r in results]
    cpus = [r.cpu_sec * 1_000.0 for r in results]
    syss = [r.sys_cpu_sec * 1_000.0 for r in results]
    walls = [r.wall_sec * 1_000.0 for r in results]
    lates = [float(r.late_chunks) for r in results]
    return GroupSummary(
        concurrency=concurrency,
        backend=backend,
        wall_med_ms=statistics.median(walls),
        loop_p99_med=statistics.median(p99s),
        loop_p99_min=min(p99s),
        loop_p99_max=max(p99s),
        cpu_med_ms=statistics.median(cpus),
        cpu_min_ms=min(cpus),
        cpu_max_ms=max(cpus),
        sys_cpu_med_ms=statistics.median(syss),
        late_med=statistics.median(lates),
        cpu_speedup=speedup,
    )


def run_suite(
    mode: str,
    concurrencies: list[int],
    trials: int,
    chunks: list[NDArray[np.float32]],
    baseline: str,
    workers: int,
) -> list[GroupSummary]:
    runner = run_saturated_trial_async if mode == "saturated" else run_paced_trial_async
    title = (
        "Saturated Asyncio Concurrency (DVFS-free GIL release & CPU)"
        if mode == "saturated"
        else "Real-Time Paced Asyncio Streaming (20 ms chunk arrival)"
    )
    print(f"================ {title} ================")
    summaries: list[GroupSummary] = []

    for conc in concurrencies:
        print(
            f"=== [{mode}] {conc} streams ({len(chunks)} chunks/stream, {trials} interleaved trials) ==="
        )
        hf_trials: list[TrialResult] = []
        base_trials: list[TrialResult] = []

        for t in range(1, trials + 1):
            order = ("hopflow", baseline) if t % 2 == 1 else (baseline, "hopflow")
            for backend in order:
                res = asyncio.run(runner(backend, conc, t, chunks, workers))
                assert res.errors == 0, (
                    f"{mode}/{backend} trial {t} had {res.errors} errors (first: {res.first_error})"
                )
                assert res.chunks_processed == conc * len(chunks), (
                    f"{mode}/{backend} trial {t} processed {res.chunks_processed} != {conc * len(chunks)}"
                )
                assert res.segments_emitted > 0 and res.samples_emitted > 0 and res.checksum > 0.0, (
                    f"{mode}/{backend} trial {t} emitted no real audio work"
                )
                if backend == "hopflow":
                    hf_trials.append(res)
                else:
                    base_trials.append(res)
                print(
                    f"  trial {t} [{backend:16s}] wall={res.wall_sec * 1_000.0:7.1f}ms | "
                    f"cpu={res.cpu_sec * 1_000.0:7.1f}ms (u={res.user_cpu_sec * 1_000.0:6.1f} s={res.sys_cpu_sec * 1_000.0:6.1f}) | "
                    f"loop P50={res.loop_p50_ms:.3f}ms P99={res.loop_p99_ms:.3f}ms max={res.loop_max_ms:.3f}ms (n={res.probe_samples}) | "
                    f"late={res.late_chunks} segs={res.segments_emitted} err={res.errors}"
                )

        hf_cpu_med = statistics.median(r.cpu_sec * 1_000.0 for r in hf_trials)
        base_cpu_med = statistics.median(r.cpu_sec * 1_000.0 for r in base_trials)
        speedup = base_cpu_med / hf_cpu_med if hf_cpu_med > 0.0 else float("inf")

        hf_sum = build_group_summary(conc, "hopflow", hf_trials, speedup)
        base_sum = build_group_summary(conc, baseline, base_trials, 1.0)
        summaries.extend((hf_sum, base_sum))

        print(
            f"  summary ({mode}, {conc} streams): "
            f"hopflow loop P99={hf_sum.loop_p99_med:.3f}ms (range {hf_sum.loop_p99_min:.3f}..{hf_sum.loop_p99_max:.3f}ms), "
            f"CPU={hf_sum.cpu_med_ms:.1f}ms (range {hf_sum.cpu_min_ms:.1f}..{hf_sum.cpu_max_ms:.1f}ms, sys={hf_sum.sys_cpu_med_ms:.1f}ms) | "
            f"{baseline} loop P99={base_sum.loop_p99_med:.3f}ms (range {base_sum.loop_p99_min:.3f}..{base_sum.loop_p99_max:.3f}ms), "
            f"CPU={base_sum.cpu_med_ms:.1f}ms (range {base_sum.cpu_min_ms:.1f}..{base_sum.cpu_max_ms:.1f}ms, sys={base_sum.sys_cpu_med_ms:.1f}ms) | "
            f"CPU speedup={speedup:.2f}x"
        )
        print()

    print(f"=== [{mode}] Summary Table ({trials}-trial medians) ===")
    print(
        f"{'Streams':>7s} | {'Backend':<16s} | {'Wall (ms)':>9s} | {'Loop P99 (ms)':>13s} | "
        f"{'Loop P99 Range':>17s} | {'CPU (ms)':>8s} | {'Sys (ms)':>8s} | {'CPU Range (ms)':>17s} | {'Speedup':>7s}"
    )
    print("-" * 124)
    for row in summaries:
        sp = f"{row.cpu_speedup:.2f}x" if row.backend == "hopflow" else "1.00x"
        print(
            f"{row.concurrency:7d} | {row.backend:<16s} | {row.wall_med_ms:9.1f} | "
            f"{row.loop_p99_med:13.3f} | {row.loop_p99_min:7.3f}..{row.loop_p99_max:<8.3f} | "
            f"{row.cpu_med_ms:8.1f} | {row.sys_cpu_med_ms:8.1f} | "
            f"{row.cpu_min_ms:7.1f}..{row.cpu_max_ms:<8.1f} | {sp:>7s}"
        )
    print()
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark concurrent asyncio audio streams for hopflow vs torchaudio/scipy."
    )
    parser.add_argument(
        "--mode",
        choices=["both", "saturated", "paced"],
        default="both",
        help="Run DVFS-free saturated asyncio stress, real-time 20ms paced streaming, or both.",
    )
    parser.add_argument(
        "--concurrencies",
        type=int,
        nargs="+",
        default=[16, 32, 64],
        help="Concurrent stream counts to benchmark.",
    )
    parser.add_argument("--trials", type=int, default=5, help="Interleaved trials per concurrency.")
    parser.add_argument(
        "--saturated-sec",
        type=float,
        default=3.0,
        help="Audio duration per stream in saturated concurrency mode.",
    )
    parser.add_argument(
        "--paced-sec",
        type=float,
        default=2.0,
        help="Real-time audio duration per stream in paced arrival mode.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="ThreadPoolExecutor worker count.",
    )
    parser.add_argument(
        "--baseline",
        choices=["torchaudio_scipy", "scipy"],
        default="torchaudio_scipy",
        help="Baseline backend to compare against hopflow.",
    )
    parser.add_argument(
        "--profile-stages",
        action="store_true",
        help="Run a separate non-reported stage breakdown and pure single-thread DSP check.",
    )
    parser.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit non-zero if PRD Section 6 gates at 32 streams fail.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print_environment(
        args.mode, args.baseline, args.workers, args.saturated_sec, args.paced_sec, args.trials
    )
    warmup_chunks = build_audio_chunks(0.6, seed=99)
    saturated_chunks = build_audio_chunks(args.saturated_sec)
    paced_chunks = build_audio_chunks(args.paced_sec)

    for backend in ("hopflow", args.baseline):
        warm = asyncio.run(run_saturated_trial_async(backend, 4, 0, warmup_chunks, args.workers))
        assert warm.errors == 0 and warm.segments_emitted > 0, (
            f"warmup failed for {backend}: {warm.first_error}"
        )

    if args.profile_stages:
        profile_single_stream_stages(args.baseline, paced_chunks)
        run_saturated_single_thread_check(args.baseline, paced_chunks)

    sat_summaries: list[GroupSummary] = []
    paced_summaries: list[GroupSummary] = []

    if args.mode in ("both", "saturated"):
        sat_summaries = run_suite(
            "saturated",
            args.concurrencies,
            args.trials,
            saturated_chunks,
            args.baseline,
            args.workers,
        )
    if args.mode in ("both", "paced"):
        paced_summaries = run_suite(
            "paced",
            args.concurrencies,
            args.trials,
            paced_chunks,
            args.baseline,
            args.workers,
        )

    sat_32 = next(
        (r for r in sat_summaries if r.concurrency == GATE_CONCURRENCY and r.backend == "hopflow"),
        None,
    )
    paced_32 = next(
        (r for r in paced_summaries if r.concurrency == GATE_CONCURRENCY and r.backend == "hopflow"),
        None,
    )

    if sat_32 is not None or paced_32 is not None:
        print("=== PRD Section 6 Gate Verification (32 streams) ===")
        checks: list[bool] = []
        if sat_32 is not None:
            loop_ok = sat_32.loop_p99_med < GATE_LOOP_P99_MS
            cpu_ok = sat_32.cpu_speedup >= GATE_CPU_SPEEDUP
            checks.extend((loop_ok, cpu_ok))
            print(
                f"  [saturated] event-loop P99 = {sat_32.loop_p99_med:.3f} ms "
                f"(range {sat_32.loop_p99_min:.3f}..{sat_32.loop_p99_max:.3f} ms) "
                f"[gate: < {GATE_LOOP_P99_MS:.1f} ms] -> {'PASS' if loop_ok else 'FAIL'}"
            )
            print(
                f"  [saturated] CPU speedup    = {sat_32.cpu_speedup:.2f}x "
                f"(hopflow {sat_32.cpu_med_ms:.1f} ms) "
                f"[gate: >= {GATE_CPU_SPEEDUP:.1f}x vs {args.baseline}] -> {'PASS' if cpu_ok else 'FAIL'}"
            )
        if paced_32 is not None:
            loop_ok = paced_32.loop_p99_med < GATE_LOOP_P99_MS
            checks.append(loop_ok)
            print(
                f"  [paced    ] event-loop P99 = {paced_32.loop_p99_med:.3f} ms "
                f"(range {paced_32.loop_p99_min:.3f}..{paced_32.loop_p99_max:.3f} ms) "
                f"[gate: < {GATE_LOOP_P99_MS:.1f} ms] -> {'PASS' if loop_ok else 'FAIL'}"
            )
            print(
                f"  [paced    ] CPU speedup    = {paced_32.cpu_speedup:.2f}x "
                f"(hopflow {paced_32.cpu_med_ms:.1f} ms, late={paced_32.late_med:.0f})"
            )
            if sat_32 is None:
                checks.append(paced_32.cpu_speedup >= GATE_CPU_SPEEDUP)

        all_passed = all(checks)
        print(
            "  ALL PRD SECTION 6 CONCURRENCY GATES PASSED."
            if all_passed
            else "  GATE CHECK FAILED."
        )
        if args.enforce_gates and not all_passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
