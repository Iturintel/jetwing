# ADR 0001: Rules as Data

## Context

Serving engines such as vLLM and SGLang expose dozens of CLI flags and environment variables whose optimal values depend on model architecture (`dense` vs `moe`, `mha`/`gqa`/`mla`), GPU family (`ampere`, `ada`, `hopper`, `blackwell`), engine version, and workload shape (`chat`, `long`, `batch`).

Encoding tuning heuristics in imperative Python `if`/`elif` trees creates three recurring problems:

1. **Opaque provenance**: Operators cannot tell why a flag was emitted or whether it is backed by upstream documentation, a benchmark, or an unmeasured heuristic.
2. **High review friction**: Contributing a single flag change requires reading and modifying control flow, increasing the risk of unintended side effects on unrelated GPUs or workloads.
3. **Weak validation**: Typos in flag names or removed engine flags slip into scripts unless validated against a verified allowlist.

## Decision

Store all engine tuning policy as declarative TOML data files—`src/jetwing/rules/vllm.toml` and `src/jetwing/rules/sglang.toml`—validated against `src/jetwing/rules/schema.json`:

- Every rule declares `id`, `when`, `set` (`flags` and/or `env`), `reason` (an upstream URL, `docs/evidence/<rule-id>.md`, or the literal `UNMEASURED`), and `since` (semver).
- The Python evaluator (`src/jetwing/rules.py`) applies rules in top-to-bottom order with first-match-wins semantics per flag or env key, recording both every match and every winning decision.
- Every key in `set.flags` and `set.env` (and any user/agent override) is validated against the engine adapter's source-verified allowlist before any wing file is written.
- `jetwing.rules` uses `tomllib` (stdlib on Python 3.11+) / `tomli` (Python 3.10) with pure-Python schema validation at runtime, avoiding a `jsonschema` runtime dependency while still validating against `schema.json` with `jsonschema` in CI and tests.

## Consequences

- **Auditable output**: Every flag in `launch.sh` and `env.sh` carries `# rule: <rule-id>`, every winning decision is recorded in `wing.toml`, and `jetwing doctor <wing>` prints the full provenance chain.
- **Safer community contributions**: Contributors can propose, review, and diff tuning rules in TOML without touching Python execution logic.
- **Bounded expressiveness**: Rules cannot run arbitrary Python expressions during evaluation. Complex derived calculations (such as `N = (2 * moe_intermediate_size // tp_size) // 2` or MoE config filenames) stay in the engine adapters where they are unit-tested against upstream fixtures.
