# Wings

A **wing** is a self-contained directory that turns a model, GPU, engine, and workload choice into reproducible POSIX shell scripts, a machine-readable manifest, MoE kernel config storage, and a startup guard plugin.

## Directory Layout

Every wing has the same structure:

```text
wing/
├── launch.sh       # POSIX sh server launch script (executable)
├── env.sh          # POSIX sh cache & rule-selected env exports
├── bench.sh        # POSIX sh reproducible benchmark runner (executable)
├── wing.toml       # Schema-versioned manifest (schema_version = 1)
├── moe_configs/    # Tuned MoE kernel JSON directory
└── plugin/         # Installable jetwing_moe_guard startup check package
    ├── pyproject.toml
    └── jetwing_moe_guard/
        └── __init__.py
```

After running `jetwing bench`, a seventh file appears:

```text
wing/REPORT.md      # Run metadata, commands, and baseline vs. wing tables
```

## Determinism Contract

Everything created by `jetwing gen` is deterministic:

- Identical inputs (`model`, `engine`, `gpu`, `tp`, `workload`, `overrides`) produce byte-identical files across runs and machines.
- Keys in `wing.toml` and JSON manifests are sorted; line endings are always LF (`\n`).
- Zero timestamps, hostnames, usernames, or absolute paths appear inside `launch.sh`, `env.sh`, `bench.sh`, `wing.toml`, or `plugin/`.
- `launch.sh` and `bench.sh` resolve their own directory at runtime (`WING_DIR`), so a wing can be checked into Git and deployed anywhere.
- Run-specific metadata (timestamp, hostname, installed package versions) lives exclusively in `REPORT.md`.

See [ADR 0003: Deterministic Wings](../adr/0003-deterministic-wings.md) for the rationale.

## Startup MoE Guard Plugin

When a wing targets an MoE model, `launch.sh` installs `./plugin` into the active Python environment (only if `jetwing_moe_guard` is not already installed) and registers it on the engine's plugin allowlist (`VLLM_PLUGINS` or `SGLANG_PLUGINS`), preserving any plugins you already enabled.

On server startup, `jetwing_moe_guard:register`:

1. Runs once per process (guarded by an idempotent module-level flag).
2. Performs zero network requests and zero GPU allocations.
3. Checks that every expected MoE config file listed in the wing's manifest exists inside the configured MoE config directory (`VLLM_TUNED_CONFIG_FOLDER` or `SGLANG_MOE_CONFIG_DIR`).
4. Raises `RuntimeError` naming the exact missing filename and searched directory if any file is absent, preventing silent fallback to untuned Triton defaults.

## Worked Example

Generating a vLLM wing for `Qwen/Qwen3-30B-A3B` (`Qwen3MoeForCausalLM`, 128 experts, `moe_intermediate_size = 768`, 48 layers, GQA `32/4`, `bfloat16`) on a single H100 (`NVIDIA H100 80GB HBM3`, Hopper SM 9.0):

```sh
jetwing gen tests/fixtures/configs/qwen3_30b_a3b.json --engine vllm --gpu h100 --workload chat --out ./qwen3-h100
```

Actual `wing.toml` produced (excerpt showing inputs, model, GPU, MoE metadata, and first decision):

```toml
schema_version = 1

[inputs]
engine = "vllm"
gpu_input = "h100"
model = "qwen3_30b_a3b"
tp_size = 1
workload = "chat"

[model]
architecture = "Qwen3MoeForCausalLM"
attention_kind = "gqa"
dtype = "bfloat16"
experts_per_tok = 8
hidden_size = 2048
kind = "moe"
max_position_embeddings = 40960
model_type = "qwen3_moe"
moe_intermediate_size = 768
num_attention_heads = 32
num_experts = 128
num_hidden_layers = 48
num_key_value_heads = 4

[gpu]
compute_cap = "9.0"
count = 1
family = "hopper"
memory_mib = 81559
name = "NVIDIA H100 80GB HBM3"
normalized_name = "NVIDIA_H100_80GB_HBM3"

[moe]
config_dir_env = "VLLM_TUNED_CONFIG_FOLDER"
expected_files = ["E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json"]
kernel_n = 768
```

And the generated `launch.sh` annotates every flag with its rule ID:

```sh
set -- \
  vllm serve qwen3_30b_a3b \
  --tensor-parallel-size 1 \
  --host "${HOST}" \
  --port "${PORT}"
set -- "$@" --async-scheduling # rule: vllm-hopper-blackwell-headroom
set -- "$@" --enable-chunked-prefill # rule: vllm-chat-prefix-and-chunked
set -- "$@" --enable-prefix-caching # rule: vllm-chat-prefix-and-chunked
set -- "$@" --gpu-memory-utilization 0.92 # rule: vllm-hopper-blackwell-headroom
set -- "$@" --max-num-batched-tokens 8192 # rule: vllm-chat-large-vram-budget
set -- "$@" --max-num-seqs 256 # rule: vllm-chat-large-vram-budget
exec "$@"
```

See [wing.toml Reference](../reference/wing-toml.md) for the complete schema.
