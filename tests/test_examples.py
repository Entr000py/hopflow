import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SCRIPT = REPO_ROOT / "examples" / "qwen3_tts_stream.py"
E2E_NOTEBOOK = REPO_ROOT / "benchmarks" / "bench_qwen3_e2e.ipynb"


@pytest.mark.parametrize("window", ["hann", "sqrt_hann", "linear"])
def test_qwen3_tts_stream_example_mock_mode(tmp_path: Path, window: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_SCRIPT),
            "--mock",
            "--window",
            window,
            "--verify-gates",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert f"window               : {window}" in proc.stdout
    assert "jump_reduction_pct   :" in proc.stdout

    raw_wav = tmp_path / "raw_concat.wav"
    out_wav = tmp_path / f"hopflow_{window}.wav"
    assert raw_wav.is_file()
    assert out_wav.is_file()

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24_000
        assert wf.getnframes() > 24_000


def test_qwen3_tts_stream_example_v02_trim_and_lufs_mock_mode(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_SCRIPT),
            "--mock",
            "--window",
            "hann",
            "--mock-leading-silence-ms",
            "120",
            "--trim-leading-silence",
            "--target-lufs",
            "-18.0",
            "--verify-gates",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "leading_trimmed_ms" in proc.stdout
    assert "current_gain_db" in proc.stdout
    assert "estimated_lufs" in proc.stdout

    raw_wav = tmp_path / "raw_concat.wav"
    out_wav = tmp_path / "hopflow_hann.wav"
    assert raw_wav.is_file()
    assert out_wav.is_file()

    with wave.open(str(raw_wav), "rb") as wf_raw, wave.open(str(out_wav), "rb") as wf_out:
        assert wf_out.getnchannels() == 1
        assert wf_out.getsampwidth() == 2
        assert wf_out.getframerate() == 24_000
        assert wf_out.getnframes() > 24_000
        assert wf_out.getnframes() < wf_raw.getnframes()


def test_bench_qwen3_e2e_notebook_structure_syntax_and_cpu_preflight() -> None:
    nb = json.loads(E2E_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"

    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 6

    sources = ["".join(cell["source"]) for cell in code_cells]
    for idx, src in enumerate(sources):
        compile(src, f"bench_qwen3_e2e.ipynb#cell_{idx}", "exec")

    ns: dict[str, object] = {}
    exec(compile(sources[1], "bench_qwen3_e2e.ipynb#helpers", "exec"), ns)
    exec(compile(sources[2], "bench_qwen3_e2e.ipynb#preflight", "exec"), ns)

    assert ns["syn_drop_pct"] >= 50.0
    assert len(ns["sil_segs"]) == 0
    assert len(ns["low_segs"]) == 0
    assert ns["v02_trimmed_ms"] >= 100.0
    assert ns["v02_spread_db"] <= 2.5
    assert ns["v02_max_abs"] <= 0.95 + 1e-5
