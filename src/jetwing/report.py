"""Markdown benchmark report generation for jetwing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jetwing.bench import BenchRunResult
    from jetwing.engines.base import BenchMetrics

_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Output throughput (tok/s)", "output_throughput", "higher is better"),
    ("Request throughput (req/s)", "request_throughput", "higher is better"),
    ("TTFT p50 (ms)", "ttft_p50_ms", "lower is better"),
    ("TTFT p99 (ms)", "ttft_p99_ms", "lower is better"),
    ("ITL p50 (ms)", "itl_p50_ms", "lower is better"),
    ("ITL p99 (ms)", "itl_p99_ms", "lower is better"),
)


def _format_version(version: str | None) -> str:
    return version if version is not None else "not installed"


def _format_change_pct(baseline: float, wing: float) -> str:
    if baseline == 0.0:
        return "n/a"
    delta_pct = ((wing - baseline) / baseline) * 100.0
    return f"{delta_pct:+.2f}%"


def _metric_value(metrics: BenchMetrics, attr: str) -> float:
    return float(getattr(metrics, attr))


def _render_metric_table(
    wing_metrics: list[BenchMetrics],
    baseline_metrics: list[BenchMetrics] | None,
    attr: str,
) -> list[str]:
    wing_by_c = {item.concurrency: item for item in wing_metrics}
    if baseline_metrics is None:
        lines = [
            "| Concurrency | Wing |",
            "| ---: | ---: |",
        ]
        for concurrency in sorted(wing_by_c):
            wing_val = _metric_value(wing_by_c[concurrency], attr)
            lines.append(f"| {concurrency} | {wing_val:.2f} |")
        return lines

    baseline_by_c = {item.concurrency: item for item in baseline_metrics}
    concurrencies = sorted(set(wing_by_c) | set(baseline_by_c))
    lines = [
        "| Concurrency | Baseline | Wing | Change (%) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for concurrency in concurrencies:
        base_item = baseline_by_c.get(concurrency)
        wing_item = wing_by_c.get(concurrency)
        if base_item is not None and wing_item is not None:
            base_val = _metric_value(base_item, attr)
            wing_val = _metric_value(wing_item, attr)
            change_str = _format_change_pct(base_val, wing_val)
            lines.append(f"| {concurrency} | {base_val:.2f} | {wing_val:.2f} | {change_str} |")
        elif base_item is not None:
            base_val = _metric_value(base_item, attr)
            lines.append(f"| {concurrency} | {base_val:.2f} | n/a | n/a |")
        elif wing_item is not None:
            wing_val = _metric_value(wing_item, attr)
            lines.append(f"| {concurrency} | n/a | {wing_val:.2f} | n/a |")
    return lines


def render_report(result: BenchRunResult) -> str:
    """Render a benchmark run into a deterministic Markdown report."""
    lines: list[str] = [
        "# Jetwing Benchmark Report",
        "",
        "## Run Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Engine | `{result.engine}` |",
        f"| Model | `{result.model}` |",
        f"| GPU | `{result.gpu_name}` |",
        f"| Tensor parallel size | `{result.tp_size}` |",
        f"| Timestamp (UTC) | `{result.timestamp_utc}` |",
        f"| Hostname | `{result.hostname}` |",
        "",
        "## Installed Versions",
        "",
        "| Package | Version |",
        "| --- | --- |",
        f"| vllm | `{_format_version(result.versions.vllm)}` |",
        f"| sglang | `{_format_version(result.versions.sglang)}` |",
        f"| torch | `{_format_version(result.versions.torch)}` |",
        f"| triton | `{_format_version(result.versions.triton)}` |",
        "",
        "## Commands",
        "",
        f"- **Wing:** `{result.wing_command}`",
    ]
    if result.baseline_command is not None:
        lines.append(f"- **Baseline:** `{result.baseline_command}`")

    wing_warning_text = (
        "observed (default MoE config fallback detected)"
        if result.wing_missing_moe_warning
        else "not observed"
    )
    lines.extend(
        [
            "",
            "## MoE Config Warning Check",
            "",
            f"- **Wing server log:** {wing_warning_text}",
        ]
    )
    if result.baseline_metrics is not None or result.baseline_command is not None:
        base_warning_text = (
            "observed (default MoE config fallback detected)"
            if result.baseline_missing_moe_warning
            else "not observed"
        )
        lines.append(f"- **Baseline server log:** {base_warning_text}")

    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "Signed percentages show `(wing - baseline) / baseline * 100`. "
            "For throughput, positive values are gains and negative values are regressions. "
            "For latency (TTFT, ITL), negative values are gains and positive values are "
            "regressions.",
        ]
    )

    for heading, attr, direction in _METRIC_SPECS:
        lines.extend(
            [
                "",
                f"### {heading} ({direction})",
                "",
            ]
        )
        lines.extend(_render_metric_table(result.wing_metrics, result.baseline_metrics, attr))

    lines.append("")
    return "\n".join(lines)


def write_report(wing_dir: Path, result: BenchRunResult) -> Path:
    """Write ``REPORT.md`` inside ``wing_dir`` using LF line endings."""
    report_path = wing_dir / "REPORT.md"
    content = render_report(result)
    with report_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return report_path
