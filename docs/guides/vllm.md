# vLLM Guide

`jetwing` supports vLLM `>=0.10.0,<1.0.0`, with all upstream facts verified directly against vLLM `v0.34.0`.

## Quick Workflow

```sh
jetwing gen Qwen/Qwen3-30B-A3B --engine vllm --gpu h100 --workload chat --out ./qwen3-vllm
jetwing doctor ./qwen3-vllm
jetwing tune ./qwen3-vllm
jetwing bench ./qwen3-vllm --baseline --concurrency 1,8,32,64
./qwen3-vllm/launch.sh
```

## Upstream Facts Used by `jetwing`

Every vLLM integration constant lives in `src/jetwing/engines/vllm.py` with the upstream file path and tag:

- **MoE config directory**: `VLLM_TUNED_CONFIG_FOLDER` (`vllm/model_executor/layers/fused_moe/fused_moe.py:1224`, `v0.34.0`).
- **Device name normalization**: whitespace and slashes become `_`, and any device name with token `H200` normalizes to `NVIDIA_H200` (`vllm/utils/platform_utils.py:73-78` and `fused_moe.py:1181-1184`, `v0.34.0`).
- **MoE config filename**: `E={E},N={N},device_name={device_name}{dtype_selector}{block_shape_selector}.json`, with no spaces inside `block_shape=[128,128]` (`fused_moe.py:1178-1189`, `v0.34.0`).
- **Missing config warning**: `"Using default MoE config. Performance might be sub-optimal!"` (`fused_moe.py:1254`, `v0.34.0`).
- **Batch-invariant mode check**: `VLLM_BATCH_INVARIANT` (`fused_moe.py:1211`, `v0.34.0`).
- **Plugin entry-point group & allowlist**: `vllm.general_plugins` and `VLLM_PLUGINS` (`vllm/plugins/__init__.py:18,40`, `v0.34.0`).
- **Health endpoint**: `GET /health`.

## Tuning vLLM MoE Kernels

When you run `jetwing tune ./qwen3-vllm`:

1. `jetwing` verifies the model is MoE, that `vllm` is installed, and that `VLLM_BATCH_INVARIANT` is not enabled.
2. It locates `benchmark_moe.py` in your installed vLLM package, or downloads `https://raw.githubusercontent.com/vllm-project/vllm/v<installed-version>/benchmarks/kernels/benchmark_moe.py` into `./qwen3-vllm/.cache/`.
3. It hashes the script with SHA-256 and records both the URL and SHA-256 digest in `wing.toml`.
4. It invokes `benchmark_moe.py` with `--model`, `--tp-size`, `--dtype`, `--save-dir`, `--batch-size`, and `--tune` (plus `--trust-remote-code` if passed), writing the tuned JSON into `./qwen3-vllm/moe_configs/`.

Customize batch sizes when your traffic distribution skews large or small:

```sh
jetwing tune ./qwen3-vllm --batch-sizes 1,2,4,8,16,32,64,128,256
```

## Startup Guard Plugin (`VLLM_PLUGINS`)

`launch.sh` installs `./qwen3-vllm/plugin` (only if `jetwing_moe_guard` is not already installed) and exports `VLLM_PLUGINS` while preserving any plugin names you already set in the shell environment. When `vllm serve` starts, `vllm.general_plugins` invokes `jetwing_moe_guard:register`, which confirms every expected file in `VLLM_TUNED_CONFIG_FOLDER` exists before accepting requests.

## Benchmarking with `vllm bench serve`

`jetwing bench ./qwen3-vllm --baseline` starts an unconfigured `vllm serve` baseline, runs `vllm bench serve` across each concurrency in `--concurrency`, stops the baseline server, starts `./qwen3-vllm/launch.sh`, repeats the benchmark, and writes `./qwen3-vllm/REPORT.md`.

To re-run only the wing benchmark manually against an already-running server:

```sh
CONCURRENCY=32 NUM_PROMPTS=128 ./qwen3-vllm/bench.sh
```

## Persistent Caches

`env.sh` roots compiler caches under `${JETWING_CACHE_ROOT:-${HOME}/.cache/jetwing}`:

- `TRITON_CACHE_DIR`
- `TORCHINDUCTOR_CACHE_DIR`
- `FLASHINFER_WORKSPACE_BASE`
- `CUDA_CACHE_PATH`

Keeping these directories on fast persistent storage avoids recompiling Triton and FlashInfer kernels across container restarts.
