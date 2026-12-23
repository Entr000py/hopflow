import hopflow


def test_import_and_version() -> None:
    assert isinstance(hopflow.__version__, str)
    assert hopflow.__version__ == "0.1.0"


def test_build_info() -> None:
    info = hopflow.build_info()
    assert info["version"] == hopflow.__version__
    assert info["core_version"] == hopflow.__version__
    assert info["denoise_version"] == hopflow.__version__
    assert info["native_denoise_rate_hz"] == 48_000
    assert info["native_denoise_hop_samples"] == 480
