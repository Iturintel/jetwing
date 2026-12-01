# Agent Mode Guide

Agent mode uses Claude (`claude-opus-5-5` by default) to explore allowlisted flag and environment overrides, tune and benchmark candidate wings on your GPU, and summarize measured trade-offs under a strict USD budget.

## Installation and Credentials

The `anthropic` SDK is an optional extra so core `jetwing` stays minimal:

```sh
pip install "jetwing[agent]"
export ANTHROPIC_API_KEY="sk-ant-..."
```

If `anthropic` is not installed, `jetwing gen`, `tune`, `bench`, and `doctor` continue working unchanged, and `jetwing agent` exits with code `2` instructing you to install `jetwing[agent]`.

## Running an Experiment

```sh
jetwing agent Qwen/Qwen3-30B-A3B \
  --engine vllm \
  --gpu h100 \
  --workload chat \
  --out ./experiments \
  --max-usd 5 \
  --max-runs 12 \
  --model claude-opus-5-5
```

## Budget and Safety Controls

1. **USD spend cap (`--max-usd`)**: After every API turn, `jetwing` calculates cumulative USD cost from `message.usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`) using `MODEL_PRICING_USD_PER_MTOK`. Prompt caching (`cache_control: {"type": "ephemeral"}`) is enabled on the system prompt and tool definitions. Execution stops before starting another turn that could exceed `--max-usd`.
2. **Run cap (`--max-runs`)**: Stops once the number of completed benchmark/tune runs reaches `--max-runs`.
3. **Refusal handling**: If the model returns `stop_reason == "refusal"`, `jetwing` stops immediately and reports it.
4. **Narrow tool surface**: Claude can invoke only four strict-schema tools:
   - `generate_variant(overrides)` — creates a candidate wing; every flag/env key is checked against the engine's verified allowlist before generation.
   - `tune(wing)` — runs `jetwing tune` on a generated candidate wing.
   - `benchmark(wing)` — runs `jetwing bench` and returns parsed JSON metrics (never raw terminal logs).
   - `read_report(wing)` — returns a concise structured summary of recorded metrics.
   The model has **no** shell, arbitrary file-write, or network tools.
5. **Privacy**: `jetwing` never sends model weights, user traffic prompts, or arbitrary local files to the Anthropic API. Only the model's `config.json` summary, GPU/engine metadata, allowlisted flag names, and numeric benchmark metrics are sent.

## Deterministic Winner Selection

The LLM proposes candidate variants and explains the final outcome (`AgentSummary`), but **Python selects the winning wing** via `select_best_wing`:

- Every candidate wing is compared against the baseline across all benchmarked concurrencies.
- Any candidate with a regression greater than **2%** on any metric at any concurrency is disqualified:
  - Throughput (`output_throughput`, `request_throughput`): `< 0.98 * baseline` disqualifies.
  - Latency (`median_ttft_ms`, `p99_ttft_ms`, `median_itl_ms`, `p99_itl_ms`): `> 1.02 * baseline` disqualifies.
- Among qualifying candidates, Python selects the wing with the highest `output_throughput` at the primary concurrency.

See [ADR 0004: Agent Picks Only Measured Wings](../adr/0004-agent-picks-only-measured-wings.md) for the full design rationale.

On exit, `jetwing agent` always prints the winning wing path, measured deltas, completed run count, and total USD spent.
