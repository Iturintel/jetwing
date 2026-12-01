# `wing.toml` Reference

Every wing includes a `wing.toml` manifest at its root. `wing.toml` is deterministic, uses sorted keys and LF line endings, and never stores timestamps, hostnames, or absolute filesystem paths.

## Top-Level Fields

| Key | Type | Description |
| --- | --- | --- |
| `schema_version` | integer | Manifest schema version (currently `1`) |

## `[inputs]`

Records the exact parameters used to generate the wing:

| Key | Type | Description |
| --- | --- | --- |
| `engine` | string | Engine name (`"vllm"` or `"sglang"`) |
| `gpu_input` | string | Requested GPU selector or normalized GPU key |
| `model` | string | Model ID or normalized local config identifier |
| `tp_size` | integer | Tensor-parallel degree |
| `workload` | string | Workload profile (`"chat"`, `"long"`, or `"batch"`) |
| `revision` | string (optional) | Hugging Face revision if pinned |

## `[model]`

Normalized `ModelShape` parsed from the model's Hugging Face `config.json`:

| Key | Type | Description |
| --- | --- | --- |
| `architecture` | string | Model class name (e.g., `"Qwen3MoeForCausalLM"`, `"DeepseekV3ForCausalLM"`) |
| `model_type` | string | Hugging Face `model_type` field |
| `kind` | string | `"dense"` or `"moe"` |
| `attention_kind` | string | `"mha"`, `"gqa"`, or `"mla"` |
| `hidden_size` | integer | Hidden dimension |
| `num_hidden_layers` | integer | Transformer layer count |
| `num_attention_heads` | integer | Query attention head count |
| `num_key_value_heads` | integer | Key/value head count |
| `dtype` | string | Model weight dtype (default `"bfloat16"` when omitted in config) |
| `num_experts` | integer (optional) | Routed expert count (MoE models only) |
| `moe_intermediate_size` | integer (optional) | Per-expert intermediate width (MoE models only) |
| `experts_per_tok` | integer (optional) | Active experts per token (MoE models only) |
| `quantization_method` | string (optional) | Quantization method (e.g., `"fp8"`, `"mxfp4"`) |
| `weight_block_size` | array of 2 ints (optional) | Block quantization shape (e.g., `[128, 128]`) |
| `max_position_embeddings` | integer (optional) | Maximum context length from `config.json` |

## `[gpu]`

Target GPU hardware profile (`GpuInfo`):

| Key | Type | Description |
| --- | --- | --- |
| `compute_cap` | string | CUDA compute capability (e.g., `"9.0"`) |
| `count` | integer | GPU count |
| `family` | string | Architecture family (`"ampere"`, `"ada"`, `"hopper"`, `"blackwell"`) |
| `memory_mib` | integer | Per-GPU VRAM in MiB |
| `name` | string | Full GPU device name (e.g., `"NVIDIA H100 80GB HBM3"`) |
| `normalized_name` | string | Engine-normalized GPU device name used in MoE filenames |

## `[moe]`

Present for MoE models; describes expected kernel configs and tuner provenance:

| Key | Type | Description |
| --- | --- | --- |
| `config_dir_env` | string | Engine MoE directory env var (`"VLLM_TUNED_CONFIG_FOLDER"` or `"SGLANG_MOE_CONFIG_DIR"`) |
| `kernel_n` | integer | Computed fused MoE kernel width `(2 * moe_intermediate_size // tp_size) // 2` |
| `expected_files` | array of strings | Relative paths under `moe_configs/` checked by `jetwing_moe_guard` |
| `tuner_url` | string (optional) | Exact upstream raw URL fetched by `jetwing tune` when the tuner was not bundled |
| `tuner_sha256` | string (optional) | SHA-256 hex digest of the fetched tuner script |

## `[[decision]]`

Ordered array of every winning flag and environment variable emitted into `launch.sh` and `env.sh`:

| Key | Type | Description |
| --- | --- | --- |
| `key` | string | CLI flag name (e.g., `"--enable-prefix-caching"`) or env var name |
| `kind` | string | `"flag"` or `"env"` |
| `reason` | string | Upstream URL, `docs/evidence/<rule-id>.md`, or `"UNMEASURED"` |
| `rule_id` | string | Winning rule ID from `vllm.toml` / `sglang.toml` or `"override"` |
| `value` | string, integer, number, or boolean | Emitted value |

## Example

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

[[decision]]
key = "--enable-prefix-caching"
kind = "flag"
reason = "Enable prefix caching and chunked prefill to reuse shared chat prompts and reduce decode stalls (https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py; UNMEASURED)."
rule_id = "vllm-chat-prefix-and-chunked"
value = true
```
