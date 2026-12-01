"""Unit tests for Markdown benchmark report rendering."""

from __future__ import annotations

from pathlib import Path

from jetwing.bench import BenchRunResult
from jetwing.engines import BenchMetrics
from jetwing.probe import InstalledVersions
from jetwing.report import render_report, write_report


def _sample_versions() -> InstalledVersions:
    return InstalledVersions(
        vllm="0.34.0",
        sglang=None,
        torch="2.6.0",
        triton="3.2.0",
    )


def _sample_result(*, with_baseline: bool = True) -> BenchRunResult:
    wing_metrics = [
        BenchMetrics(
            concurrency=1,
            output_throughput=120.0,
            request_throughput=1.50,
            ttft_p50_ms=42.0,
            ttft_p99_ms=65.0,
            itl_p50_ms=8.0,
            itl_p99_ms=12.0,
        ),
        BenchMetrics(
            concurrency=32,
            output_throughput=2200.0,
            request_throughput=8.50,
            ttft_p50_ms=110.0,
            ttft_p99_ms=190.0,
            itl_p50_ms=14.0,
            itl_p99_ms=26.0,
        ),
    ]
    baseline_metrics = (
        [
            BenchMetrics(
                concurrency=1,
                output_throughput=100.0,
                request_throughput=1.25,
                ttft_p50_ms=40.0,
                ttft_p99_ms=60.0,
                itl_p50_ms=10.0,
                itl_p99_ms=15.0,
            ),
            BenchMetrics(
                concurrency=32,
                output_throughput=2000.0,
                request_throughput=8.00,
                ttft_p50_ms=100.0,
                ttft_p99_ms=200.0,
                itl_p50_ms=16.0,
                itl_p99_ms=25.0,
            ),
        ]
        if with_baseline
        else None
    )
    return BenchRunResult(
        engine="vllm",
        model="Qwen/Qwen3-30B-A3B",
        gpu_name="NVIDIA H100 80GB HBM3",
        tp_size=1,
        versions=_sample_versions(),
        wing_command="sh wing/launch.sh",
        baseline_command="vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 1"
        if with_baseline
        else None,
        wing_metrics=wing_metrics,
        baseline_metrics=baseline_metrics,
        baseline_missing_moe_warning=with_baseline,
        wing_missing_moe_warning=False,
        timestamp_utc="2026-12-01T12:00:00Z",
        hostname="gpu-node-01",
    )


def test_render_report_with_baseline_reports_gains_and_regressions() -> None:
    report = render_report(_sample_result(with_baseline=True))

    # Metadata and versions
    assert "`vllm`" in report
    assert "`Qwen/Qwen3-30B-A3B`" in report
    assert "`NVIDIA H100 80GB HBM3`" in report
    assert "`2026-12-01T12:00:00Z`" in report
    assert "`gpu-node-01`" in report
    assert "`0.34.0`" in report
    assert "`not installed`" in report

    # Commands and MoE warning observations
    assert "`sh wing/launch.sh`" in report
    assert "`vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 1`" in report
    assert "Wing server log:** not observed" in report
    assert "Baseline server log:** observed (default MoE config fallback detected)" in report

    # Six metric tables with Baseline | Wing | Change (%)
    assert report.count("| Concurrency | Baseline | Wing | Change (%) |") == 6
    assert "### Output throughput (tok/s) (higher is better)" in report
    assert "### Request throughput (req/s) (higher is better)" in report
    assert "### TTFT p50 (ms) (lower is better)" in report
    assert "### TTFT p99 (ms) (lower is better)" in report
    assert "### ITL p50 (ms) (lower is better)" in report
    assert "### ITL p99 (ms) (lower is better)" in report

    # Gain on output throughput (+20.00% at c=1, +10.00% at c=32)
    assert "| 1 | 100.00 | 120.00 | +20.00% |" in report
    assert "| 32 | 2000.00 | 2200.00 | +10.00% |" in report
    # Latency regression on TTFT p50 (+5.00% at c=1, +10.00% at c=32) reported plainly
    assert "| 1 | 40.00 | 42.00 | +5.00% |" in report
    assert "| 32 | 100.00 | 110.00 | +10.00% |" in report
    # Latency gain on ITL p50 (-20.00% at c=1) and regression on ITL p99 (+4.00% at c=32)
    assert "| 1 | 10.00 | 8.00 | -20.00% |" in report
    assert "| 32 | 25.00 | 26.00 | +4.00% |" in report


def test_render_report_without_baseline() -> None:
    report = render_report(_sample_result(with_baseline=False))

    assert "| Concurrency | Wing |" in report
    assert report.count("| Concurrency | Wing |") == 6
    assert "Change (%)" not in report
    assert "Baseline server log" not in report
    assert "| 1 | 120.00 |" in report
    assert "| 32 | 2200.00 |" in report


def test_render_report_handles_zero_baseline_and_partial_concurrencies() -> None:
    result = BenchRunResult(
        engine="sglang",
        model="deepseek-ai/DeepSeek-V3",
        gpu_name="NVIDIA H200",
        tp_size=8,
        versions=InstalledVersions(vllm=None, sglang="1.0.0", torch="2.6.0", triton="3.2.0"),
        wing_command="sh wing/launch.sh",
        baseline_command="python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V3",
        wing_metrics=[
            BenchMetrics(
                concurrency=1,
                output_throughput=50.0,
                request_throughput=1.0,
                ttft_p50_ms=10.0,
                ttft_p99_ms=20.0,
                itl_p50_ms=5.0,
                itl_p99_ms=9.0,
            ),
            BenchMetrics(
                concurrency=8,
                output_throughput=400.0,
                request_throughput=4.0,
                ttft_p50_ms=20.0,
                ttft_p99_ms=30.0,
                itl_p50_ms=6.0,
                itl_p99_ms=11.0,
            ),
        ],
        baseline_metrics=[
            BenchMetrics(
                concurrency=1,
                output_throughput=0.0,
                request_throughput=1.0,
                ttft_p50_ms=10.0,
                ttft_p99_ms=20.0,
                itl_p50_ms=5.0,
                itl_p99_ms=9.0,
            ),
            BenchMetrics(
                concurrency=16,
                output_throughput=500.0,
                request_throughput=5.0,
                ttft_p50_ms=25.0,
                ttft_p99_ms=40.0,
                itl_p50_ms=7.0,
                itl_p99_ms=12.0,
            ),
        ],
        baseline_missing_moe_warning=False,
        wing_missing_moe_warning=True,
        timestamp_utc="2026-12-01T12:30:00Z",
        hostname="h200-box",
    )
    report = render_report(result)

    assert "Wing server log:** observed (default MoE config fallback detected)" in report
    assert "| 1 | 0.00 | 50.00 | n/a |" in report
    assert "| 8 | n/a | 400.00 | n/a |" in report
    assert "| 16 | 500.00 | n/a | n/a |" in report


def test_write_report_writes_lf_report_md(tmp_path: Path) -> None:
    result = _sample_result(with_baseline=True)
    path = write_report(tmp_path, result)

    assert path == tmp_path / "REPORT.md"
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8") == render_report(result)
