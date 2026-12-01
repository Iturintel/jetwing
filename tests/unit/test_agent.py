"""Unit tests for the budgeted Claude agent search loop (fully offline)."""

from __future__ import annotations

import builtins
import io
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jetwing.agent import (
    DEFAULT_AGENT_MODEL,
    MODEL_PRICING_USD_PER_MTOK,
    AgentSummary,
    estimate_cost_usd,
    run_agent,
    select_best_wing,
    validate_variant_overrides,
)
from jetwing.engines import BenchMetrics, get_engine
from jetwing.errors import EnvError, UserError

QWEN_CONFIG = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "qwen3_30b_a3b.json"


def _metrics(
    concurrency: int,
    *,
    out_tps: float,
    req_rps: float = 4.0,
    ttft_p50: float = 50.0,
    ttft_p99: float = 90.0,
    itl_p50: float = 10.0,
    itl_p99: float = 18.0,
) -> BenchMetrics:
    return BenchMetrics(
        concurrency=concurrency,
        output_throughput=out_tps,
        request_throughput=req_rps,
        ttft_p50_ms=ttft_p50,
        ttft_p99_ms=ttft_p99,
        itl_p50_ms=itl_p50,
        itl_p99_ms=itl_p99,
    )


def _baseline_sweep() -> list[BenchMetrics]:
    return [
        _metrics(
            1, out_tps=100.0, req_rps=1.0, ttft_p50=40.0, ttft_p99=60.0, itl_p50=8.0, itl_p99=12.0
        ),
        _metrics(
            32,
            out_tps=2000.0,
            req_rps=8.0,
            ttft_p50=100.0,
            ttft_p99=180.0,
            itl_p50=14.0,
            itl_p99=24.0,
        ),
    ]


@dataclass
class _FakeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


def _invoke_tool(tool: Any, kwargs: dict[str, Any]) -> str:
    if hasattr(tool, "call"):
        return str(tool.call(kwargs))
    return str(tool(**kwargs))


def _tool_name(tool: Any) -> str:
    if hasattr(tool, "name"):
        return str(tool.name)
    return str(tool.__name__)


class _FakeClient:
    """Fake Anthropic client replaying scripted turns and executing registered tools."""

    def __init__(
        self,
        *,
        scripted_turns: list[Callable[[dict[str, Any]], Any]],
        parsed_summary: AgentSummary | None = None,
        parse_usage: _FakeUsage | None = None,
    ) -> None:
        self._scripted_turns = scripted_turns
        self._parsed_summary = parsed_summary
        self._parse_usage = parse_usage or _FakeUsage(input_tokens=500, output_tokens=100)
        self.tool_runner_kwargs: dict[str, Any] | None = None
        self.parse_calls: list[dict[str, Any]] = []
        self.tool_results: list[tuple[str, str]] = []

        outer = self

        class _BetaMessages:
            def tool_runner(self, **kwargs: Any) -> Any:
                outer.tool_runner_kwargs = kwargs
                tools_by_name = {_tool_name(tool): tool for tool in kwargs["tools"]}

                def _gen() -> Any:
                    for step in outer._scripted_turns:
                        yield step(tools_by_name)

                return _gen()

        class _Messages:
            def parse(self, **kwargs: Any) -> Any:
                outer.parse_calls.append(kwargs)
                return SimpleNamespace(
                    parsed_output=outer._parsed_summary,
                    usage=outer._parse_usage,
                )

        self.beta = SimpleNamespace(messages=_BetaMessages())
        self.messages = _Messages()


def test_estimate_cost_usd_matches_pricing_table() -> None:
    pricing = MODEL_PRICING_USD_PER_MTOK[DEFAULT_AGENT_MODEL]
    assert pricing["input"] == 4.0
    assert pricing["output"] == 20.0
    assert pricing["cache_read"] == 0.20
    assert pricing["cache_write"] == 5.0

    usage = _FakeUsage(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_input_tokens=2_000_000,
        cache_creation_input_tokens=100_000,
    )
    cost = estimate_cost_usd(usage, DEFAULT_AGENT_MODEL)
    # 4.0 + 10.0 + 0.40 + 0.50 = 14.90
    assert cost == pytest.approx(14.90)

    dict_cost = estimate_cost_usd(
        {"input_tokens": 250_000, "output_tokens": 50_000}, DEFAULT_AGENT_MODEL
    )
    assert dict_cost == pytest.approx(2.0)
    assert estimate_cost_usd(None, DEFAULT_AGENT_MODEL) == 0.0


def test_select_best_wing_picks_fastest_without_regression() -> None:
    base = _baseline_sweep()
    good_fast = [
        _metrics(
            1, out_tps=105.0, req_rps=1.05, ttft_p50=40.5, ttft_p99=60.5, itl_p50=8.1, itl_p99=12.1
        ),
        _metrics(
            32,
            out_tps=2400.0,
            req_rps=9.5,
            ttft_p50=99.0,
            ttft_p99=175.0,
            itl_p50=13.5,
            itl_p99=23.5,
        ),
    ]
    faster_but_ttft_p99_regressed = [
        _metrics(
            1, out_tps=110.0, req_rps=1.1, ttft_p50=40.0, ttft_p99=65.0, itl_p50=8.0, itl_p99=12.0
        ),
        _metrics(
            32,
            out_tps=2900.0,
            req_rps=11.0,
            ttft_p50=95.0,
            ttft_p99=170.0,
            itl_p50=13.0,
            itl_p99=22.0,
        ),
    ]
    faster_but_itl_regressed = [
        _metrics(
            1, out_tps=110.0, req_rps=1.1, ttft_p50=40.0, ttft_p99=60.0, itl_p50=8.0, itl_p99=12.0
        ),
        _metrics(
            32,
            out_tps=3100.0,
            req_rps=11.5,
            ttft_p50=95.0,
            ttft_p99=170.0,
            itl_p50=14.5,
            itl_p99=24.0,
        ),
    ]
    faster_but_c1_throughput_regressed = [
        _metrics(
            1, out_tps=95.0, req_rps=1.0, ttft_p50=40.0, ttft_p99=60.0, itl_p50=8.0, itl_p99=12.0
        ),
        _metrics(
            32,
            out_tps=2800.0,
            req_rps=10.0,
            ttft_p50=95.0,
            ttft_p99=170.0,
            itl_p50=13.0,
            itl_p99=22.0,
        ),
    ]

    winner = select_best_wing(
        {
            "baseline": base,
            "variant-01": good_fast,
            "variant-02": faster_but_ttft_p99_regressed,
            "variant-03": faster_but_itl_regressed,
            "variant-04": faster_but_c1_throughput_regressed,
        },
        main_concurrency=32,
    )
    assert winner == "variant-01"


def test_select_best_wing_errors_when_baseline_or_concurrency_missing() -> None:
    with pytest.raises(UserError, match="missing"):
        select_best_wing({"variant-01": _baseline_sweep()}, main_concurrency=32)

    with pytest.raises(UserError, match="Main concurrency"):
        select_best_wing({"baseline": _baseline_sweep()}, main_concurrency=64)


def test_validate_variant_overrides_enforces_engine_allowlist() -> None:
    engine = get_engine("vllm")
    ok = validate_variant_overrides(
        engine,
        {"--max-num-seqs": "128", "VLLM_USE_DEEP_GEMM": "1"},
    )
    assert ok == {"--max-num-seqs": "128", "VLLM_USE_DEEP_GEMM": "1"}

    with pytest.raises(UserError, match="allowlist"):
        validate_variant_overrides(engine, {"--shell-exec": "rm -rf /"})

    with pytest.raises(UserError, match="allowlist"):
        validate_variant_overrides(engine, {"LD_PRELOAD": "/tmp/evil.so"})


def test_run_agent_executes_tools_and_enforces_sdk_options(tmp_path: Path) -> None:
    bench_map: dict[str, list[BenchMetrics]] = {
        "baseline": _baseline_sweep(),
        "variant-01": [
            _metrics(
                1,
                out_tps=104.0,
                req_rps=1.04,
                ttft_p50=39.0,
                ttft_p99=59.0,
                itl_p50=7.9,
                itl_p99=11.9,
            ),
            _metrics(
                32,
                out_tps=2400.0,
                req_rps=9.2,
                ttft_p50=96.0,
                ttft_p99=172.0,
                itl_p50=13.5,
                itl_p99=23.5,
            ),
        ],
    }
    tuned_wings: list[str] = []

    def fake_bench(wing_dir: Path) -> list[BenchMetrics]:
        return bench_map[wing_dir.name]

    def fake_tune(wing_dir: Path) -> list[Path]:
        tuned_wings.append(wing_dir.name)
        cfg = wing_dir / "moe_configs" / "tuned.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("{}", encoding="utf-8")
        return [cfg]

    def turn_1(tools: dict[str, Any]) -> Any:
        gen_out = json.loads(
            _invoke_tool(tools["generate_variant"], {"overrides": {"--max-num-seqs": "128"}})
        )
        assert gen_out["wing"] == "variant-01"
        tune_out = json.loads(_invoke_tool(tools["tune"], {"wing": "variant-01"}))
        assert tune_out["tuned_files"] == ["tuned.json"]
        bench_out = json.loads(_invoke_tool(tools["benchmark"], {"wing": "variant-01"}))
        assert bench_out["wing"] == "variant-01"
        report_out = json.loads(_invoke_tool(tools["read_report"], {"wing": "variant-01"}))
        assert report_out["delta_pct_vs_baseline"]["output_throughput"] == 20.0
        # Disallowed override must raise UserError inside tool
        with pytest.raises(UserError):
            _invoke_tool(tools["generate_variant"], {"overrides": {"--evil-flag": "1"}})
        # Path traversal / unknown wing must raise UserError
        with pytest.raises(UserError):
            _invoke_tool(tools["read_report"], {"wing": "../../etc/passwd"})
        return SimpleNamespace(
            stop_reason="end_turn",
            usage=_FakeUsage(
                input_tokens=10_000,
                output_tokens=1_000,
                cache_read_input_tokens=5_000,
                cache_creation_input_tokens=2_000,
            ),
            content=[],
        )

    fake_client = _FakeClient(
        scripted_turns=[turn_1],
        # Intentionally return a wrong best_wing to verify Python locks measured winner!
        parsed_summary=AgentSummary(
            best_wing="hallucinated-wing",
            why=(
                "Higher --max-num-seqs improved concurrency-32 throughput by 20% "
                "with lower latency."
            ),
            delta_pct={"output_throughput": 999.0},
        ),
    )

    stream = io.StringIO()
    result = run_agent(
        str(QWEN_CONFIG),
        engine_name="vllm",
        gpu="h100",
        tp_size=1,
        workload="chat",
        out_dir=tmp_path / "search",
        max_usd=5.0,
        max_runs=12,
        concurrencies=(1, 32),
        client=fake_client,
        bench_fn=fake_bench,
        tune_fn=fake_tune,
        output_stream=stream,
    )

    assert fake_client.tool_runner_kwargs is not None
    assert "thinking" not in fake_client.tool_runner_kwargs
    assert fake_client.tool_runner_kwargs["tool_choice"] == {"type": "auto"}
    assert fake_client.tool_runner_kwargs["output_config"] == {"effort": "high"}
    assert fake_client.tool_runner_kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    tools_passed = fake_client.tool_runner_kwargs["tools"]
    assert [_tool_name(t) for t in tools_passed] == [
        "generate_variant",
        "tune",
        "benchmark",
        "read_report",
    ]
    if hasattr(tools_passed[-1], "to_dict"):
        assert tools_passed[-1].to_dict().get("cache_control") == {"type": "ephemeral"}
        assert all(t.to_dict().get("strict") is True for t in tools_passed)

    assert len(fake_client.parse_calls) == 1
    assert fake_client.parse_calls[0]["output_format"] is AgentSummary
    assert fake_client.parse_calls[0]["output_config"] == {"effort": "high"}

    assert tuned_wings == ["variant-01"]
    assert result.best_wing == "variant-01"
    assert result.summary.best_wing == "variant-01"
    assert result.summary.delta_pct["output_throughput"] == 20.0
    assert "Higher --max-num-seqs" in result.summary.why
    assert result.runs_completed == 2
    assert result.stop_reason == "completed"
    assert result.spent_usd > 0.0
    assert "spent_usd:" in stream.getvalue()
    assert "best_wing: variant-01" in stream.getvalue()


def test_run_agent_stops_before_exceeding_budget_cap(tmp_path: Path) -> None:
    turns_executed = 0

    def expensive_turn(_tools: dict[str, Any]) -> Any:
        nonlocal turns_executed
        turns_executed += 1
        # 10,000 input ($0.04) + 1,000 output ($0.02) = $0.06 per turn
        return SimpleNamespace(
            stop_reason="tool_use",
            usage=_FakeUsage(input_tokens=10_000, output_tokens=1_000),
            content=[],
        )

    fake_client = _FakeClient(scripted_turns=[expensive_turn, expensive_turn, expensive_turn])
    stream = io.StringIO()
    result = run_agent(
        str(QWEN_CONFIG),
        engine_name="vllm",
        gpu="h100",
        out_dir=tmp_path / "budget",
        max_usd=0.10,
        max_runs=10,
        concurrencies=(1, 32),
        client=fake_client,
        bench_fn=lambda _p: _baseline_sweep(),
        output_stream=stream,
    )

    assert turns_executed == 1
    assert result.stop_reason == "budget_cap"
    assert result.spent_usd <= 0.10


def test_run_agent_stops_at_max_runs(tmp_path: Path) -> None:
    bench_calls = 0

    def fake_bench(_path: Path) -> list[BenchMetrics]:
        nonlocal bench_calls
        bench_calls += 1
        return _baseline_sweep()

    turns_executed = 0

    def turn_bench(tools: dict[str, Any]) -> Any:
        nonlocal turns_executed
        turns_executed += 1
        gen_out = json.loads(
            _invoke_tool(tools["generate_variant"], {"overrides": {"--max-num-seqs": "64"}})
        )
        _invoke_tool(tools["benchmark"], {"wing": gen_out["wing"]})
        # Extra benchmark call at max_runs must return max_runs_reached without running bench_fn
        capped = json.loads(_invoke_tool(tools["benchmark"], {"wing": gen_out["wing"]}))
        assert capped["status"] == "max_runs_reached"
        return SimpleNamespace(
            stop_reason="tool_use",
            usage=_FakeUsage(input_tokens=1_000, output_tokens=100),
            content=[],
        )

    fake_client = _FakeClient(scripted_turns=[turn_bench, turn_bench])
    result = run_agent(
        str(QWEN_CONFIG),
        engine_name="vllm",
        gpu="h100",
        out_dir=tmp_path / "maxruns",
        max_usd=5.0,
        max_runs=2,  # baseline (1) + variant-01 (2)
        concurrencies=(1, 32),
        client=fake_client,
        bench_fn=fake_bench,
        output_stream=io.StringIO(),
    )

    assert turns_executed == 1
    assert bench_calls == 2
    assert result.runs_completed == 2
    assert result.stop_reason == "max_runs"


def test_run_agent_stops_immediately_on_refusal(tmp_path: Path) -> None:
    turns_executed = 0

    def refusal_turn(_tools: dict[str, Any]) -> Any:
        nonlocal turns_executed
        turns_executed += 1
        return SimpleNamespace(
            stop_reason="refusal",
            usage=_FakeUsage(input_tokens=500, output_tokens=50),
            content=[SimpleNamespace(text="Cannot fulfill this request.")],
        )

    fake_client = _FakeClient(scripted_turns=[refusal_turn, refusal_turn])
    stream = io.StringIO()
    result = run_agent(
        str(QWEN_CONFIG),
        engine_name="vllm",
        gpu="h100",
        out_dir=tmp_path / "refusal",
        max_usd=5.0,
        max_runs=5,
        concurrencies=(1, 32),
        client=fake_client,
        bench_fn=lambda _p: _baseline_sweep(),
        output_stream=stream,
    )

    assert turns_executed == 1
    assert result.stop_reason == "refusal"
    assert result.refusal_message == "Cannot fulfill this request."
    assert len(fake_client.parse_calls) == 0
    assert "refusal: Cannot fulfill this request." in stream.getvalue()


def test_run_agent_requires_anthropic_extra_and_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(UserError, match="max-usd"):
        run_agent(
            str(QWEN_CONFIG),
            engine_name="vllm",
            gpu="h100",
            out_dir=tmp_path / "bad1",
            max_usd=0.0,
        )

    with pytest.raises(UserError, match="max-runs"):
        run_agent(
            str(QWEN_CONFIG),
            engine_name="vllm",
            gpu="h100",
            out_dir=tmp_path / "bad2",
            max_runs=0,
        )

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Simulate anthropic installed but API key absent
    if "anthropic" in sys.modules or _can_import("anthropic"):
        with pytest.raises(EnvError, match="ANTHROPIC_API_KEY"):
            run_agent(
                str(QWEN_CONFIG),
                engine_name="vllm",
                gpu="h100",
                out_dir=tmp_path / "nokey",
            )

    # Simulate anthropic package missing
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "anthropic":
            raise ImportError("No module named 'anthropic'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(EnvError, match=r'pip install "jetwing\[agent\]"'):
        run_agent(
            str(QWEN_CONFIG),
            engine_name="vllm",
            gpu="h100",
            out_dir=tmp_path / "noanthropic",
        )


def _can_import(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True
