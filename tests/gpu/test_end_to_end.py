"""GPU end-to-end test: gen, tune, and bench --baseline on Qwen/Qwen3-30B-A3B."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jetwing.cli import main


@pytest.mark.gpu
def test_end_to_end_qwen3_30b_a3b(tmp_path: Path) -> None:
    """Run gen, tune, and bench --baseline on Qwen/Qwen3-30B-A3B on a real GPU."""
    engine = os.environ.get("JETWING_GPU_TEST_ENGINE", "vllm")
    wing_dir = tmp_path / f"qwen3-30b-a3b-{engine}"

    gen_rc = main(
        [
            "gen",
            "Qwen/Qwen3-30B-A3B",
            "--engine",
            engine,
            "--gpu",
            "auto",
            "--workload",
            "chat",
            "--out",
            str(wing_dir),
        ]
    )
    assert gen_rc == 0
    assert (wing_dir / "wing.toml").is_file()
    assert (wing_dir / "launch.sh").is_file()

    tune_rc = main(
        [
            "tune",
            str(wing_dir),
            "--batch-sizes",
            "1,8,32,64",
        ]
    )
    assert tune_rc == 0

    bench_rc = main(
        [
            "bench",
            str(wing_dir),
            "--baseline",
            "--concurrency",
            "1,8,32",
            "--num-prompts",
            "16",
            "--input-len",
            "256",
            "--output-len",
            "64",
        ]
    )
    assert bench_rc == 0

    report_path = wing_dir / "REPORT.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Output throughput (tok/s)" in report_text
    assert "| Concurrency | Baseline | Wing | Change (%) |" in report_text
