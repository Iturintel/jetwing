# ADR 0004: Agent Picks Only Measured Wings

## Context

`jetwing agent` uses Claude (`claude-opus-5-5` by default) to explore allowlisted flag and environment overrides, tune candidate wings, and benchmark them on hardware.

Language models are effective at proposing plausible configuration hypotheses and synthesizing readable trade-off explanations, but delegating the final winner selection—or granting unconstrained shell access—introduces unacceptable failure modes:

1. **Unverified winners**: A model might pick a variant it hypothesized rather than one that actually ran and beat baseline, or gloss over a tail-latency regression (`p99_ttft_ms` or `p99_itl_ms`) in favor of a throughput gain.
2. **Unsafe flag invention**: Without allowlist enforcement, an agent can hallucinate CLI flags or inject shell commands.
3. **Runaway API cost**: Unbounded tool loops can silently burn API budget on slow GPU benchmarks.

## Decision

Constrain agent mode with four hard boundaries implemented in `src/jetwing/agent.py`:

- **Deterministic Python winner selection**: `select_best_wing`—pure Python operating exclusively on parsed benchmark JSON—selects the winning wing. A candidate qualifies only if **no** measured metric at **any** concurrency regresses by more than 2% versus baseline (`< 0.98 * baseline` for throughput metrics; `> 1.02 * baseline` for latency metrics). Among qualifying candidates, Python picks the wing with the highest `output_throughput` at the primary concurrency.
- **Narrow strict-schema tool surface**: Expose only four `@beta_tool(strict=True)` functions: `generate_variant`, `tune`, `benchmark`, and `read_report`. Reject any override key outside the engine's verified allowlist. Never expose shell execution, arbitrary file writes, or general network access.
- **Hard budget and refusal stops**: Track cumulative USD spend from `message.usage` after every turn and stop before another call could exceed `--max-usd` or `--max-runs`. Stop immediately on `stop_reason == "refusal"`.
- **Structured explanation only**: Use `client.messages.parse(..., output_format=AgentSummary)` to explain the Python-selected winner and its measured deltas, never to override the selection.

## Consequences

- **Trustworthy outcomes**: Every winning wing returned by `jetwing agent` has been generated via allowlisted flags, measured on the target GPU, and checked against a strict 2% non-regression gate across all concurrencies.
- **Offline testability**: Dependency-injected client and runner hooks allow `tests/unit/test_agent.py` to test spend caps, run caps, refusal handling, allowlist rejection, and winner selection deterministically with zero network calls.
- **Explicit trade-off policy**: Workloads that intentionally trade >2% tail latency for higher batch throughput must be evaluated manually via `REPORT.md` or adjusted in a future ADR updating the selection threshold.
