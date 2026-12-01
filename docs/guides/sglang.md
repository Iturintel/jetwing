# SGLang Guide

`jetwing` supports SGLang `>=1.0.0,<2.0.0`, with all upstream facts verified directly against SGLang `v1.0.0`.

## Quick Workflow

```sh
jetwing gen deepseek-ai/DeepSeek-V3 --engine sglang --gpu h200 --tp 8 --workload chat --out ./dsv3-sglang
jetwing doctor ./dsv3-sglang
jetwing tune ./dsv3-sglang
jetwing bench ./dsv3-sglang --baseline --concurrency 1,8,32,64
./dsv3-sglang/launch.sh
```

## Upstream Facts Used by `jetwing`

Every SGLang integration constant lives in `src/jetwing/engines/sglang.py` with the upstream file path and tag:

- **MoE config directory**: `SGLANG_MOE_CONFIG_DIR` (`sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:91-93`, `v1.0.0`).
- **Triton-versioned subdirectory**: `configs/triton_<X_Y_Z>/<filename>` under `SGLANG_MOE_CONFIG_DIR` (`fused_moe_triton_config.py:95-102`, `v1.0.0`).
- **Device name normalization**: `device_name.replace(" ", "_")` — unlike vLLM, SGLang does not apply an H200 special-case (`fused_moe_triton_config.py:44`, `v1.0.0`).
- **MoE config filename**: `E={E},N={N},device_name={device_name}{dtype_selector}{block_shape_selector}{per_channel_quant_selector}.json`, preserving the Python list space in `block_shape=[128, 128]` (`fused_moe_triton_config.py:36-52`, `v1.0.0`).
- **Deterministic mode check**: `--enable-deterministic-inference` flag or `SGLANG_ENABLE_DETERMINISTIC_INFERENCE` env var (`fused_moe_triton_config.py:72`, `v1.0.0`).
- **Plugin entry-point group & allowlist**: `sglang.srt.plugins` and `SGLANG_PLUGINS`.

## Why `jetwing tune` Copies SGLang's Bundled Config Tree

In SGLang, setting `SGLANG_MOE_CONFIG_DIR` replaces the entire bundled config directory instead of overlaying a single file. If you point `SGLANG_MOE_CONFIG_DIR` at a folder containing only one newly tuned JSON file, every other bundled kernel config disappears.

To prevent regressions on sibling shapes, `jetwing tune` on SGLang:

1. Verifies the model is MoE, that `sglang` is installed, and that deterministic inference mode is disabled.
2. Copies the installed SGLang package's bundled `configs/triton_*/` directory into `./wing/moe_configs/configs/`.
3. Fetches `tuning_fused_moe_triton.py` at exact tag `v<installed-version>` into `./wing/.cache/` (recording the URL and SHA-256 in `wing.toml`) when not bundled in the wheel.
4. Runs the tuner and places the tuned JSON on top under `./wing/moe_configs/configs/triton_<X_Y_Z>/` matching the installed `triton` version.

## Startup Guard Plugin (`SGLANG_PLUGINS`)

`launch.sh` installs `./wing/plugin` if absent and appends `jetwing_moe_guard` to `SGLANG_PLUGINS` without clobbering existing entries. On server startup, `sglang.srt.plugins` calls `jetwing_moe_guard:register`, which confirms the expected Triton-versioned MoE config file exists under `SGLANG_MOE_CONFIG_DIR`.

## Persistent Caches

In addition to `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, and `CUDA_CACHE_PATH`, SGLang wings export:

- `SGLANG_CACHE_DIR`
- `SGLANG_DG_CACHE_DIR`

All cache directories default under `${JETWING_CACHE_ROOT:-${HOME}/.cache/jetwing}`.
