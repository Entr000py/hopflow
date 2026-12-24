from typing import Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str

PcmInput: TypeAlias = NDArray[np.float32] | NDArray[np.int16] | bytes
EnhancerMode: TypeAlias = Literal["off", "mono_wiener", "dual_mic"]
CrossfadeWindow: TypeAlias = Literal["hann", "sqrt_hann", "linear"]

class BuildInfo(TypedDict):
    version: str
    core_version: str
    denoise_version: str
    native_denoise_rate_hz: int
    native_denoise_hop_samples: int

def build_info() -> BuildInfo: ...

class IngressSegment:
    @property
    def pcm(self) -> NDArray[np.float32]: ...
    @property
    def start_sample(self) -> int: ...
    @property
    def end_sample(self) -> int: ...
    @property
    def start_ms(self) -> float: ...
    @property
    def end_ms(self) -> float: ...
    @property
    def speech_prob(self) -> float: ...
    @property
    def is_final(self) -> bool: ...
    def __repr__(self) -> str: ...

class IngressPipeline:
    def __init__(
        self,
        in_rate: int = 48000,
        out_rate: int = 16000,
        channels: int = 1,
        enhancer: EnhancerMode = "mono_wiener",
        pre_roll_ms: int = 250,
        max_segment_sec: float = 28.0,
        *,
        hangover_ms: int = 500,
        min_speech_ms: int = 30,
        split_search_sec: float = 2.0,
        min_speech_rms: float = 0.008,
        snr_onset_db: float = 6.0,
        snr_sustain_db: float = 3.0,
        spp_onset: float = 0.90,
        spp_sustain: float = 0.87,
        gain_floor: float = 0.95,
        enable_beamforming: bool = True,
        enable_postfilter: bool = False,
        enable_voice_enhance: bool = False,
    ) -> None: ...
    def push(self, pcm: PcmInput) -> list[IngressSegment]: ...
    def flush(self) -> list[IngressSegment]: ...
    def reset(self) -> None: ...
    @property
    def in_rate(self) -> int: ...
    @property
    def out_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def total_delay_samples(self) -> int: ...
    @property
    def total_delay_ms(self) -> float: ...
    @property
    def is_in_speech(self) -> bool: ...

class EgressPipeline:
    def __init__(
        self,
        sample_rate: int = 24000,
        crossfade_ms: float = 10.0,
        window: CrossfadeWindow = "hann",
        soft_limit: bool = True,
        frame_ms: float | None = 20.0,
        dc_block: bool = True,
        *,
        soft_limit_threshold: float = 0.95,
        jitter_capacity_ms: float = 1000.0,
        trim_leading_silence: bool = False,
        leading_silence_threshold_db: float = -45.0,
        max_leading_trim_ms: float = 300.0,
        leading_trim_keep_ms: float = 10.0,
        target_lufs: float | None = None,
        loudness_gate_lufs: float = -50.0,
        loudness_max_gain_db: float = 12.0,
        loudness_min_gain_db: float = -12.0,
        loudness_attack_ms: float = 20.0,
        loudness_release_ms: float = 200.0,
    ) -> None: ...
    def push(self, pcm: PcmInput, is_eos: bool = False) -> NDArray[np.float32]: ...
    def flush(self) -> NDArray[np.float32]: ...
    def reset(self) -> None: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def crossfade_samples(self) -> int: ...
    @property
    def frame_samples(self) -> int | None: ...
    @property
    def buffered_samples(self) -> int: ...
    @property
    def leading_trimmed_samples(self) -> int: ...
    @property
    def leading_trimmed_ms(self) -> float: ...
    @property
    def current_gain_db(self) -> float: ...
    @property
    def estimated_lufs(self) -> float | None: ...

class SlidingWindowStitcher:
    def __init__(
        self,
        emit_every_frames: int,
        decode_window_frames: int,
        samples_per_frame: int,
    ) -> None: ...
    def extract_step(self, decoded_window: PcmInput) -> NDArray[np.float32]: ...
    def extract_window(
        self,
        decoded_window: PcmInput,
        total_window_frames: int,
        new_frames: int,
    ) -> NDArray[np.float32]: ...
    def reset(self) -> None: ...
    @property
    def emitted_frames(self) -> int: ...
    @property
    def emit_every_frames(self) -> int: ...
    @property
    def decode_window_frames(self) -> int: ...
    @property
    def samples_per_frame(self) -> int: ...

__all__ = [
    "__version__",
    "build_info",
    "BuildInfo",
    "PcmInput",
    "EnhancerMode",
    "CrossfadeWindow",
    "IngressPipeline",
    "IngressSegment",
    "EgressPipeline",
    "SlidingWindowStitcher",
]
