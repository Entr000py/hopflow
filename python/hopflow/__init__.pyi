from typing import TypedDict

__version__: str

class BuildInfo(TypedDict):
    version: str
    core_version: str
    denoise_version: str
    native_denoise_rate_hz: int
    native_denoise_hop_samples: int

def build_info() -> BuildInfo: ...

__all__ = ["__version__", "build_info", "BuildInfo"]
