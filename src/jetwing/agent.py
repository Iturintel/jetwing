"""Budgeted Claude agent loop for searching engine flag variants."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

from jetwing.bench import BenchRunResult, run_bench
from jetwing.engines import BenchMetrics, Engine, get_engine
from jetwing.errors import EnvError, UserError
from jetwing.model import load_model_shape
from jetwing.probe import detect_gpu
from jetwing.rules import Workload
from jetwing.tune import tune_wing
from jetwing.wing import generate_wing

DEFAULT_AGENT_MODEL = "claude-opus-5-5"

# Published per-million-token USD rates (5-minute cache write = 1.25x input rate).
MODEL_PRICING_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {
        "input": 4.0,
        "output": 20.0,
        "cache_read": 0.20,
        "cache_write": 5.0,
    },
    "claude-sonnet-4-5": {
        "input": 3.0,
        "output": 15.0,
        "cache_read": 0.30,
        "cache_write": 3.75,
    },
    "claude-opus-4-5": {
        "input": 5.0,
        "output": 25.0,
        "cache_read": 0.50,
        "cache_write": 6.25,
    },
}

_WORKLOAD_MAIN_CONCURRENCY: dict[Workload, int] = {
    "chat": 32,
    "long": 8,
    "batch": 64,
}


@dataclass
class AgentSummary:
    """Structured final explanation returned by ``client.messages.parse``."""

    best_wing: str
    why: str
    delta_pct: dict[str, float]


@dataclass(frozen=True)
class AgentResult:
    """Outcome of an agent search run, including spend and measured candidates."""

    best_wing: str
    best_wing_dir: Path
    summary: AgentSummary
    spent_usd: float
    runs_completed: int
    stop_reason: str
    candidates: dict[str, list[BenchMetrics]]
    refusal_message: str | None = None


def _usage_int(usage: Any, field: str) -> int:
    if usage is None:
        return 0
    raw = usage.get(field, 0) if isinstance(usage, Mapping) else getattr(usage, field, 0)
    if raw is None:
        return 0
    return int(raw)


def estimate_cost_usd(usage: Any, model: str = DEFAULT_AGENT_MODEL) -> float:
    """Compute USD cost for a single API response usage object."""
    pricing = MODEL_PRICING_USD_PER_MTOK.get(model, MODEL_PRICING_USD_PER_MTOK[DEFAULT_AGENT_MODEL])
    input_tokens = _usage_int(usage, "input_tokens")
    output_tokens = _usage_int(usage, "output_tokens")
    cache_read = _usage_int(usage, "cache_read_input_tokens")
    cache_write = _usage_int(usage, "cache_creation_input_tokens")
    total_micro_dollars = (
        input_tokens * pricing["input"]
        + output_tokens * pricing["output"]
        + cache_read * pricing["cache_read"]
        + cache_write * pricing["cache_write"]
    )
    return total_micro_dollars / 1_000_000.0


def validate_variant_overrides(engine: Engine, overrides: Mapping[str, str]) -> dict[str, str]:
    """Validate that every override key is in the engine's verified flag or env allowlist."""
    allowed = set(engine.flag_allowlist) | set(engine.env_allowlist)
    validated: dict[str, str] = {}
    for key in sorted(overrides):
        if key not in allowed:
            raise UserError(
                message=f"Override key `{key}` is not in the `{engine.name}` allowlist.",
                expected=f"One of the verified `{engine.name}` flags or environment variables",
                found=repr(key),
                next_command="Use only flags/env vars supported by the target engine.",
            )
        value = overrides[key]
        if not isinstance(value, str):
            raise UserError(
                message=f"Override value for `{key}` must be a string.",
                expected="str",
                found=type(value).__name__,
                next_command="Pass string values in overrides.",
            )
        validated[key] = value
    return validated


def _has_regression_over_2pct(
    candidate: Mapping[int, BenchMetrics],
    baseline: Mapping[int, BenchMetrics],
) -> bool:
    for concurrency, base in baseline.items():
        cand = candidate.get(concurrency)
        if cand is None:
            return True
        if base.output_throughput > 0.0 and cand.output_throughput < 0.98 * base.output_throughput:
            return True
        if (
            base.request_throughput > 0.0
            and cand.request_throughput < 0.98 * base.request_throughput
        ):
            return True
        if base.ttft_p50_ms > 0.0 and cand.ttft_p50_ms > 1.02 * base.ttft_p50_ms:
            return True
        if base.ttft_p99_ms > 0.0 and cand.ttft_p99_ms > 1.02 * base.ttft_p99_ms:
            return True
        if base.itl_p50_ms > 0.0 and cand.itl_p50_ms > 1.02 * base.itl_p50_ms:
            return True
        if base.itl_p99_ms > 0.0 and cand.itl_p99_ms > 1.02 * base.itl_p99_ms:
            return True
    return False


def select_best_wing(
    candidates: dict[str, list[BenchMetrics]],
    main_concurrency: int,
    baseline_name: str = "baseline",
) -> str:
    """Deterministically select the best wing from measured benchmark metrics.

    Picks the candidate with the highest ``output_throughput`` at ``main_concurrency``
    among candidates where no metric at any concurrency regresses by more than 2%
    relative to ``baseline_name``.
    """
    if baseline_name not in candidates:
        raise UserError(
            message=f"Baseline `{baseline_name}` is missing from measured candidates.",
            expected=f"`{baseline_name}` key in candidates",
            found=f"Available keys: {sorted(candidates)}",
            next_command="Measure the baseline wing before selecting a winner.",
        )

    base_by_c = {item.concurrency: item for item in candidates[baseline_name]}
    if main_concurrency not in base_by_c:
        raise UserError(
            message=f"Main concurrency {main_concurrency} was not measured for `{baseline_name}`.",
            expected=f"Concurrency {main_concurrency} in baseline metrics",
            found=f"Measured concurrencies: {sorted(base_by_c)}",
            next_command="Include the workload's main concurrency in the benchmark sweep.",
        )

    best_name = baseline_name
    best_throughput = base_by_c[main_concurrency].output_throughput

    for name in sorted(candidates):
        if name == baseline_name:
            continue
        cand_by_c = {item.concurrency: item for item in candidates[name]}
        if main_concurrency not in cand_by_c:
            continue
        if _has_regression_over_2pct(cand_by_c, base_by_c):
            continue
        cand_throughput = cand_by_c[main_concurrency].output_throughput
        if cand_throughput > best_throughput:
            best_throughput = cand_throughput
            best_name = name

    return best_name


def _compute_delta_pct(
    winner_metrics: list[BenchMetrics],
    baseline_metrics: list[BenchMetrics],
    main_concurrency: int,
) -> dict[str, float]:
    base_by_c = {item.concurrency: item for item in baseline_metrics}
    win_by_c = {item.concurrency: item for item in winner_metrics}
    base = base_by_c.get(main_concurrency)
    win = win_by_c.get(main_concurrency)
    if base is None or win is None:
        return {}

    def pct(base_val: float, win_val: float) -> float:
        if base_val == 0.0:
            return 0.0
        return round(((win_val - base_val) / base_val) * 100.0, 2)

    return {
        "output_throughput": pct(base.output_throughput, win.output_throughput),
        "request_throughput": pct(base.request_throughput, win.request_throughput),
        "ttft_p50_ms": pct(base.ttft_p50_ms, win.ttft_p50_ms),
        "ttft_p99_ms": pct(base.ttft_p99_ms, win.ttft_p99_ms),
        "itl_p50_ms": pct(base.itl_p50_ms, win.itl_p50_ms),
        "itl_p99_ms": pct(base.itl_p99_ms, win.itl_p99_ms),
    }


def _import_anthropic() -> tuple[Any, Any]:
    try:
        from anthropic import Anthropic, beta_tool
    except ImportError as exc:
        raise EnvError(
            message="The optional `anthropic` package is required for `jetwing agent`.",
            expected="`anthropic` installed via the `agent` extra",
            found="`anthropic` is not installed",
            next_command='Install it with: pip install "jetwing[agent]"',
        ) from exc
    return Anthropic, beta_tool


def _try_import_beta_tool() -> Any | None:
    try:
        from anthropic import beta_tool
    except ImportError:
        return None
    return beta_tool


def _extract_message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if not content:
        return ""
    parts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts)


def _metrics_payload(wing_name: str, metrics: list[BenchMetrics]) -> dict[str, Any]:
    return {
        "wing": wing_name,
        "metrics": [asdict(item) for item in sorted(metrics, key=lambda m: m.concurrency)],
    }


def _build_system_prompt(
    *,
    engine: Engine,
    model_id: str,
    gpu_name: str,
    workload: Workload,
    main_concurrency: int,
    max_runs: int,
) -> str:
    allowed_flags = ", ".join(sorted(engine.flag_allowlist))
    allowed_env = ", ".join(sorted(engine.env_allowlist))
    return (
        "You are an inference configuration search assistant for jetwing.\n"
        f"Target engine: {engine.name}\n"
        f"Model: {model_id}\n"
        f"GPU: {gpu_name}\n"
        f"Workload: {workload} (primary concurrency: {main_concurrency})\n"
        f"Maximum benchmark runs: {max_runs}\n"
        f"Allowed flags: {allowed_flags}\n"
        f"Allowed env vars: {allowed_env}\n"
        "Use generate_variant, tune, benchmark, and read_report to test safe allowlisted "
        "flag/env variants. Maximize output_throughput at the primary concurrency without "
        "regressing any metric by more than 2% at any concurrency relative to baseline. "
        "Stop once you find a strong candidate or approach the run limit."
    )


def _run_bench_metrics(
    bench_fn: Callable[[Path], BenchRunResult | list[BenchMetrics]],
    wing_dir: Path,
) -> list[BenchMetrics]:
    raw = bench_fn(wing_dir)
    if isinstance(raw, BenchRunResult):
        return raw.wing_metrics
    return list(raw)


def _print_exit_summary(result: AgentResult, stream: TextIO) -> None:
    lines = [
        f"jetwing agent finished (stop_reason={result.stop_reason})",
        f"  spent_usd: ${result.spent_usd:.4f}",
        f"  runs_completed: {result.runs_completed}",
        f"  best_wing: {result.best_wing} ({result.best_wing_dir})",
    ]
    if result.summary.delta_pct:
        deltas = ", ".join(f"{k}={v:+.2f}%" for k, v in sorted(result.summary.delta_pct.items()))
        lines.append(f"  delta_pct: {deltas}")
    if result.refusal_message:
        lines.append(f"  refusal: {result.refusal_message}")
    stream.write("\n".join(lines) + "\n")


def run_agent(
    model: str,
    *,
    engine_name: str,
    gpu: str = "auto",
    tp_size: int | None = None,
    workload: Workload = "chat",
    out_dir: Path,
    max_usd: float = 5.0,
    max_runs: int = 12,
    api_model: str = DEFAULT_AGENT_MODEL,
    concurrencies: Sequence[int] = (1, 8, 32, 64),
    revision: str | None = None,
    client: Any | None = None,
    bench_fn: Callable[[Path], BenchRunResult | list[BenchMetrics]] | None = None,
    tune_fn: Callable[[Path], list[Path]] | None = None,
    output_stream: TextIO | None = None,
) -> AgentResult:
    """Run a budgeted Claude-guided configuration search and return the best measured wing."""
    if max_usd <= 0.0:
        raise UserError(
            message="Agent budget --max-usd must be positive.",
            expected="max_usd > 0",
            found=str(max_usd),
            next_command="Pass a positive USD cap, e.g. --max-usd 5",
        )
    if max_runs < 1:
        raise UserError(
            message="Agent --max-runs must be at least 1.",
            expected="max_runs >= 1",
            found=str(max_runs),
            next_command="Pass a positive integer, e.g. --max-runs 12",
        )

    engine = get_engine(engine_name)
    gpu_info = detect_gpu(gpu)
    shape = load_model_shape(model, revision=revision)

    beta_tool_decorator: Any | None
    if client is None:
        anthropic_cls, beta_tool_decorator = _import_anthropic()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise EnvError(
                message="ANTHROPIC_API_KEY is not set in the environment.",
                expected="ANTHROPIC_API_KEY environment variable",
                found="ANTHROPIC_API_KEY is missing or empty",
                next_command="Export ANTHROPIC_API_KEY and re-run `jetwing agent`.",
            )
        api_client: Any = anthropic_cls()
    else:
        api_client = client
        beta_tool_decorator = _try_import_beta_tool()

    out_dir.mkdir(parents=True, exist_ok=True)
    main_concurrency = _WORKLOAD_MAIN_CONCURRENCY.get(workload, 32)
    sweep_concurrencies = tuple(concurrencies)
    if main_concurrency not in sweep_concurrencies:
        main_concurrency = sweep_concurrencies[-1]

    def _default_bench(path: Path) -> BenchRunResult:
        return run_bench(path, baseline=False, concurrencies=sweep_concurrencies)

    effective_bench: Callable[[Path], BenchRunResult | list[BenchMetrics]] = (
        bench_fn if bench_fn is not None else _default_bench
    )

    effective_tune: Callable[[Path], list[Path]] = tune_fn if tune_fn is not None else tune_wing

    wing_dirs: dict[str, Path] = {}
    candidates: dict[str, list[BenchMetrics]] = {}
    runs_completed = 0
    variant_counter = 0

    baseline_dir = out_dir / "baseline"
    generate_wing(
        model,
        engine_name=engine.name,
        gpu=gpu,
        tp_size=tp_size,
        workload=workload,
        out_dir=baseline_dir,
        revision=revision,
    )
    wing_dirs["baseline"] = baseline_dir

    baseline_metrics = _run_bench_metrics(effective_bench, baseline_dir)
    candidates["baseline"] = baseline_metrics
    runs_completed += 1

    def _require_known_wing(wing: str) -> Path:
        if wing not in wing_dirs:
            raise UserError(
                message=f"Unknown wing name `{wing}`.",
                expected=f"One of: {sorted(wing_dirs)}",
                found=repr(wing),
                next_command="Pass a wing name returned by generate_variant or 'baseline'.",
            )
        return wing_dirs[wing]

    def generate_variant(overrides: dict[str, str]) -> str:
        """Generate a new wing variant with validated engine flag or env overrides.

        Args:
            overrides: Mapping of allowed engine flags or env var names to string values.
        """
        nonlocal variant_counter
        validated = validate_variant_overrides(engine, overrides)
        variant_counter += 1
        name = f"variant-{variant_counter:02d}"
        variant_dir = out_dir / name
        generate_wing(
            model,
            engine_name=engine.name,
            gpu=gpu,
            tp_size=tp_size,
            workload=workload,
            out_dir=variant_dir,
            revision=revision,
            overrides=validated,
        )
        wing_dirs[name] = variant_dir
        return json.dumps({"wing": name, "overrides": validated}, sort_keys=True)

    def tune(wing: str) -> str:
        """Run MoE kernel tuning for a generated wing.

        Args:
            wing: Name of a generated wing (for example 'baseline' or 'variant-01').
        """
        target_dir = _require_known_wing(wing)
        tuned_paths = effective_tune(target_dir)
        return json.dumps(
            {"wing": wing, "tuned_files": [p.name for p in tuned_paths]},
            sort_keys=True,
        )

    def benchmark(wing: str) -> str:
        """Benchmark a generated wing and return parsed throughput and latency metrics.

        Args:
            wing: Name of a generated wing (for example 'variant-01').
        """
        nonlocal runs_completed
        if runs_completed >= max_runs:
            return json.dumps(
                {
                    "status": "max_runs_reached",
                    "runs_completed": runs_completed,
                    "max_runs": max_runs,
                },
                sort_keys=True,
            )
        target_dir = _require_known_wing(wing)
        measured = _run_bench_metrics(effective_bench, target_dir)
        candidates[wing] = measured
        runs_completed += 1
        return json.dumps(_metrics_payload(wing, measured), sort_keys=True)

    def read_report(wing: str) -> str:
        """Return a concise JSON metrics summary for a benchmarked wing compared to baseline.

        Args:
            wing: Name of a benchmarked wing.
        """
        _require_known_wing(wing)
        measured = candidates.get(wing)
        if measured is None:
            return json.dumps({"wing": wing, "status": "not_benchmarked"}, sort_keys=True)
        deltas = _compute_delta_pct(measured, candidates["baseline"], main_concurrency)
        return json.dumps(
            {
                "wing": wing,
                "main_concurrency": main_concurrency,
                "delta_pct_vs_baseline": deltas,
                "metrics": [asdict(item) for item in sorted(measured, key=lambda m: m.concurrency)],
            },
            sort_keys=True,
        )

    tools: list[Any]
    if beta_tool_decorator is not None:
        tools = [
            beta_tool_decorator(strict=True)(generate_variant),
            beta_tool_decorator(strict=True)(tune),
            beta_tool_decorator(strict=True)(benchmark),
            beta_tool_decorator(strict=True, cache_control={"type": "ephemeral"})(read_report),
        ]
    else:
        tools = [generate_variant, tune, benchmark, read_report]

    system_blocks = [
        {
            "type": "text",
            "text": _build_system_prompt(
                engine=engine,
                model_id=shape.model_id,
                gpu_name=gpu_info.name,
                workload=workload,
                main_concurrency=main_concurrency,
                max_runs=max_runs,
            ),
            "cache_control": {"type": "ephemeral"},
        }
    ]

    initial_user_msg = json.dumps(
        {
            "baseline_wing": "baseline",
            "model_kind": shape.kind,
            "main_concurrency": main_concurrency,
            "baseline_metrics": [
                asdict(m) for m in sorted(baseline_metrics, key=lambda m: m.concurrency)
            ],
            "remaining_runs": max(0, max_runs - runs_completed),
        },
        sort_keys=True,
    )

    spent_usd = 0.0
    stop_reason = "completed"
    refusal_message: str | None = None

    if runs_completed >= max_runs:
        stop_reason = "max_runs"
    else:
        runner = api_client.beta.messages.tool_runner(
            model=api_model,
            max_tokens=2048,
            system=system_blocks,
            messages=[{"role": "user", "content": initial_user_msg}],
            tools=tools,
            tool_choice={"type": "auto"},
            output_config={"effort": "high"},
            max_iterations=max(1, max_runs * 3),
        )
        for message in runner:
            turn_cost = estimate_cost_usd(getattr(message, "usage", None), api_model)
            spent_usd += turn_cost

            msg_stop = getattr(message, "stop_reason", None)
            if msg_stop == "refusal":
                stop_reason = "refusal"
                refusal_message = _extract_message_text(message) or "Model refused the request."
                break
            if runs_completed >= max_runs:
                stop_reason = "max_runs"
                break
            if spent_usd >= max_usd or (turn_cost > 0.0 and spent_usd + turn_cost > max_usd):
                stop_reason = "budget_cap"
                break

    best_wing = select_best_wing(
        candidates, main_concurrency=main_concurrency, baseline_name="baseline"
    )
    computed_deltas = _compute_delta_pct(
        candidates[best_wing],
        candidates["baseline"],
        main_concurrency,
    )

    fallback_why = (
        f"Selected `{best_wing}` deterministically by highest output_throughput at concurrency "
        f"{main_concurrency} with no metric regressing more than 2% vs baseline."
    )
    summary = AgentSummary(best_wing=best_wing, why=fallback_why, delta_pct=computed_deltas)

    if stop_reason != "refusal" and spent_usd < max_usd:
        parse_prompt = json.dumps(
            {
                "selected_best_wing": best_wing,
                "main_concurrency": main_concurrency,
                "measured_delta_pct": computed_deltas,
                "candidates": {
                    name: [asdict(m) for m in sorted(m_list, key=lambda x: x.concurrency)]
                    for name, m_list in sorted(candidates.items())
                },
            },
            sort_keys=True,
        )
        parsed_resp = api_client.messages.parse(
            model=api_model,
            max_tokens=1024,
            output_config={"effort": "high"},
            output_format=AgentSummary,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Summarize why the deterministically selected wing won based strictly on "
                        f"these measured metrics:\n{parse_prompt}"
                    ),
                }
            ],
        )
        spent_usd += estimate_cost_usd(getattr(parsed_resp, "usage", None), api_model)
        parsed_output = getattr(parsed_resp, "parsed_output", None)
        if isinstance(parsed_output, AgentSummary) and parsed_output.why.strip():
            summary = AgentSummary(
                best_wing=best_wing,
                why=parsed_output.why.strip(),
                delta_pct=computed_deltas,
            )

    result = AgentResult(
        best_wing=best_wing,
        best_wing_dir=wing_dirs[best_wing],
        summary=summary,
        spent_usd=spent_usd,
        runs_completed=runs_completed,
        stop_reason=stop_reason,
        candidates=candidates,
        refusal_message=refusal_message,
    )
    _print_exit_summary(result, output_stream if output_stream is not None else sys.stdout)
    return result
