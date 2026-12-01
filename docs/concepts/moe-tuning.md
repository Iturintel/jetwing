# MoE Tuning

Mixture-of-Experts (MoE) models dispatch fused Triton kernels whose block sizes (`BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `GROUP_SIZE_M`, `num_warps`, `num_stages`) depend on the exact expert count `E`, per-TP kernel width `N`, GPU device name, dtype, and weight block shape. When an engine cannot find a matching JSON config file, it falls back to generic defaults and logs a warning:

- **vLLM** (`v0.34.0`, `vllm/model_executor/layers/fused_moe/fused_moe.py:1254`): `"Using default MoE config. Performance might be sub-optimal!"`
- **SGLang** (`v1.0.0`, `sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:172`): `"Using default MoE kernel config. Performance might be sub-optimal!"`

## Kernel Shape Formula (`E` and `N`)

Both vLLM (`benchmarks/kernels/benchmark_moe.py:220,1027` at `v0.34.0`) and SGLang (`tuning_fused_moe_triton.py:283` at `v1.0.0`) compute the fused MoE kernel width `N` from the model's `moe_intermediate_size` and tensor-parallel size `tp_size`:

```python
N = (2 * moe_intermediate_size // tp_size) // 2
```

If `2 * moe_intermediate_size` is not evenly divisible by `tp_size`, or if the model is dense, `jetwing` raises a `UserError` (exit code `1`).

## Filename Differences Between vLLM and SGLang

Small naming differences between vLLM and SGLang cause silent misses if hand-written. `jetwing` encodes each engine's exact upstream logic:

| Property | vLLM (`v0.34.0`) | SGLang (`v1.0.0`) |
| --- | --- | --- |
| Config dir env var | `VLLM_TUNED_CONFIG_FOLDER` | `SGLANG_MOE_CONFIG_DIR` |
| Subdirectory layout | Flat inside `$VLLM_TUNED_CONFIG_FOLDER/` | `configs/triton_<X_Y_Z>/` inside `$SGLANG_MOE_CONFIG_DIR/` |
| Device name normalization | `re.sub(r"[\s/]+", "_", name)`; any token `"H200"` normalizes to `"NVIDIA_H200"` | `name.replace(" ", "_")` (no H200 special-case) |
| `block_shape` formatting | No space: `block_shape=[128,128]` | Keeps Python list space: `block_shape=[128, 128]` |
| Extra selectors | `,dtype=...`, `,block_shape=...` | `,dtype=...`, `,block_shape=...`, `,per_channel_quant=True` |
| Bundled config overlay | Engine falls back to bundled configs if absent | `SGLANG_MOE_CONFIG_DIR` replaces the entire tree, so `jetwing tune` copies bundled `configs/triton_*/` first |

## Deterministic / Batch-Invariant Mode Refusal

Both engines ignore tuned MoE config files when running in deterministic / batch-invariant mode:

- vLLM checks `VLLM_BATCH_INVARIANT` (`vllm/model_executor/layers/fused_moe/fused_moe.py:1211` at `v0.34.0`).
- SGLang checks `--enable-deterministic-inference` and `SGLANG_ENABLE_DETERMINISTIC_INFERENCE` (`fused_moe_triton_config.py:72` at `v1.0.0`).

`jetwing tune` refuses to run when deterministic mode is active (exit code `1`) rather than wasting GPU time producing a config the engine will ignore.

## Worked Example

Compare `deepseek-ai/DeepSeek-V3` (`n_routed_experts = 256`, `moe_intermediate_size = 2048`, `quant_method = "fp8"`, `weight_block_size = [128, 128]`) at `tp_size = 8` on `NVIDIA H200`:

1. Kernel width: `N = (2 * 2048 // 8) // 2 = 256`.
2. **vLLM** expected path under `wing/moe_configs/`:
   ```text
   E=256,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128].json
   ```
3. **SGLang** (with Triton `3.3.0`) expected path under `wing/moe_configs/`:
   ```text
   configs/triton_3_3_0/E=256,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json
   ```

When `jetwing tune ./wing` runs:

- If the installed engine wheel does not ship the tuner script, `jetwing` downloads the exact script at the installed engine's release tag (`v0.34.0` or `v1.0.0`) into `./wing/.cache/`, computes its SHA-256 digest, and records both the URL and SHA-256 in `wing.toml`.
- For SGLang, `jetwing tune` copies the installed package's bundled `configs/triton_*/` directory into `./wing/moe_configs/configs/` before placing the tuned JSON on top, so sibling kernels remain available.
- On launch, `jetwing_moe_guard` verifies the exact expected path exists before the server begins serving traffic.
