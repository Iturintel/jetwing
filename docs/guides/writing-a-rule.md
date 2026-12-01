# Writing a Rule

Rules live in two TOML files validated against `src/jetwing/rules/schema.json`:

- `src/jetwing/rules/vllm.toml`
- `src/jetwing/rules/sglang.toml`

## Anatomy of a Rule

Each rule is a `[[rule]]` table with five required fields:

```toml
[[rule]]
id = "vllm-chat-prefix-and-chunked"
since = "0.1.0"
reason = "Enable prefix caching and chunked prefill to reuse shared chat prompts and reduce decode stalls (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED)."

[rule.when]
workload = "chat"

[rule.set.flags]
"--enable-chunked-prefill" = true
"--enable-prefix-caching" = true
```

### Field Reference

| Field | Required | Description |
| --- | --- | --- |
| `id` | Yes | Unique kebab-case rule identifier matching `^[a-z0-9]+(-[a-z0-9]+)*$` (also emitted in `launch.sh` comments and `wing.toml`) |
| `when` | Yes | Table of match predicates (`model_kind`, `attention_kind`, `quantization`, `gpu_family`, `gpu_count_min`, `gpu_count_max`, `gpu_memory_gib_min`, `engine_version`, `workload`) |
| `set` | Yes | Contains `flags` (`string`, `integer`, `number`, or `boolean` values) and/or `env` (`string` values) sub-tables |
| `reason` | Yes | Upstream URL (`https://...`), repository evidence file (`docs/evidence/<rule-id>.md`), or the literal `UNMEASURED` |
| `since` | Yes | Semver string (`X.Y.Z`) of the `jetwing` version introducing the rule (e.g., `"0.1.0"`) |

## Rules and Allowlists

Every key in `set.flags` must exist in the engine adapter's `flag_allowlist`, and every key in `set.env` must exist in `env_allowlist`:

- vLLM allowlists: `src/jetwing/engines/vllm.py`
- SGLang allowlists: `src/jetwing/engines/sglang.py`

If your rule needs a flag or environment variable that is not yet in the allowlist:

1. Verify the exact flag or env var name in the upstream engine source at the supported release tag.
2. Add it to the engine adapter's allowlist with a comment naming the upstream file path and tag.
3. Add a unit test verifying the rule evaluates cleanly.

## Precedence

Rules are evaluated in file order from top to bottom. For any given flag or environment variable key, the **first matching rule wins**. Put more specific rules (such as a specific GPU family or quantization method) above broader fallback rules.

## Adding Evidence

Prefer a direct upstream link or a benchmark report when possible:

- **Upstream link**: Point to the upstream docs page, PR, or source file that explains the behavior.
- **Local benchmark evidence**: Add `docs/evidence/<rule-id>.md` with the hardware, installed engine version, exact commands, and measured baseline-vs-wing numbers.
- **Unmeasured default**: Use `reason = "UNMEASURED"` when a rule encodes a conservative operational default that has not yet been benchmarked on target hardware.

## Testing Your Rule

1. Validate schema compliance, allowlist membership, and golden wings:
   ```sh
   uv run pytest tests/unit/test_rules.py tests/unit/test_wing.py
   ```
2. Inspect how your rule behaves on a real model config:
   ```sh
   uv run jetwing gen tests/fixtures/configs/qwen3_30b_a3b.json --engine vllm --gpu h100 --out /tmp/test-wing
   uv run jetwing doctor /tmp/test-wing
   ```
3. If your rule intentionally changes one of the golden fixtures under `tests/fixtures/golden/`, regenerate the golden wing and inspect `git diff` line by line.
4. Run `make check` and open a pull request with DCO sign-off (`git commit -s`).
