# Rules

`jetwing` separates **engine mechanics** (Python adapters in `src/jetwing/engines/`) from **tuning policy** (plain TOML files in `src/jetwing/rules/`).

- vLLM rules: `src/jetwing/rules/vllm.toml`
- SGLang rules: `src/jetwing/rules/sglang.toml`
- Schema: `src/jetwing/rules/schema.json`

## Evaluation Semantics

When `evaluate_rules` runs:

1. **Schema validation**: Every rule entry must declare `id`, `when`, `set`, `reason`, and `since`.
2. **Allowlist check**: Every flag under `set.flags` and every variable under `set.env` must exist in the engine adapter's verified allowlist (`flag_allowlist` / `env_allowlist`). Unknown flags fail fast before a wing is ever generated.
3. **Predicate matching**: A rule matches when every key present in its `when` table matches the current context:
   - `model_kind`: `"dense"` or `"moe"`
   - `attention_kind`: `"mha"`, `"gqa"`, or `"mla"`
   - `quantization`: quantization method string or list (e.g., `"fp8"`)
   - `gpu_family`: `"ampere"`, `"ada"`, `"hopper"`, or `"blackwell"` (string or list)
   - `gpu_count_min` / `gpu_count_max`: integer GPU count bounds
   - `gpu_memory_gib_min`: minimum per-GPU memory in GiB
   - `engine_version`: PEP 440 specifier (e.g., `">=0.10.0,<1.0.0"`)
   - `workload`: `"chat"`, `"long"`, or `"batch"` (string or list)
4. **First-match wins**: Rules are evaluated top-to-bottom in file order. For each flag or env var key, the **first matching rule** that sets that key wins. Subsequent matching rules that also set the same key are still recorded in `EvalResult.matches`, so `jetwing doctor <wing>` can show what matched and what won.
5. **Explicit overrides**: CLI or agent overrides (`overrides`) are validated against the exact same engine allowlist and take precedence over rule decisions with `rule_id = "override"`.

## Evidence Requirement

Every rule's `reason` field must be one of:

- An upstream documentation, PR, or source URL (`https://...`),
- A repository evidence document path (`docs/evidence/<rule-id>.md`), or
- The literal string `UNMEASURED` (making unbenchmarked defaults explicit rather than hiding them).

See [ADR 0001: Rules as Data](../adr/0001-rules-as-data.md) and [Writing a Rule](../guides/writing-a-rule.md).

## Worked Example

Running `jetwing doctor ./qwen3-h100` on an untuned wing generated from `tests/fixtures/configs/qwen3_30b_a3b.json` prints the detected environment, every winning decision with its rule ID and provenance, and flags the missing MoE config before launch:

```text
jetwing 0.1.0
GPU: unavailable (nvidia-smi executable missing)
Installed versions:
  vllm:   not installed
  sglang: not installed
  torch:  not installed
  triton: not installed

Wing: ./qwen3-h100
  engine:   vllm
  model:    qwen3_30b_a3b (moe)
  gpu:      NVIDIA H100 80GB HBM3 (tp=1)
  workload: chat

Rule decisions:
  [vllm-hopper-blackwell-headroom] --async-scheduling=True -- Use 0.92 GPU memory utilization and async scheduling on Hopper and Blackwell GPUs (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).
  [vllm-chat-prefix-and-chunked] --enable-chunked-prefill=True -- Enable prefix caching and chunked prefill to reuse shared chat prompts and reduce decode stalls (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).
  [vllm-chat-prefix-and-chunked] --enable-prefix-caching=True -- Enable prefix caching and chunked prefill to reuse shared chat prompts and reduce decode stalls (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).
  [vllm-hopper-blackwell-headroom] --gpu-memory-utilization=0.92 -- Use 0.92 GPU memory utilization and async scheduling on Hopper and Blackwell GPUs (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).
  [vllm-chat-large-vram-budget] --max-num-batched-tokens=8192 -- Set 8192 batched tokens and 256 concurrent sequences for chat workloads on GPUs with at least 70 GiB VRAM (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).
  [vllm-chat-large-vram-budget] --max-num-seqs=256 -- Set 8192 batched tokens and 256 concurrent sequences for chat workloads on GPUs with at least 70 GiB VRAM (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED).

Wing file checks: FAILED
  - Missing expected vLLM MoE config 'E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json' under moe_configs/
error: Wing verification failed with 1 issue(s).
  Expected: All wing files and expected MoE configs present in ./qwen3-h100
  Found: Missing expected vLLM MoE config 'E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json' under moe_configs/
  Next: Run `jetwing tune ./qwen3-h100` or regenerate with `jetwing gen`.
```

Every emitted decision carries both the rule ID that selected it and the reason backing that choice. Once `jetwing tune ./qwen3-h100` writes `E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json` under `moe_configs/`, `jetwing doctor ./qwen3-h100` exits with code `0`.
