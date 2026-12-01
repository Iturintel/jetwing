"""Hugging Face model config loading and structural shape extraction."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from jetwing.errors import EnvError, UserError

AttentionKind = Literal["mha", "gqa", "mla"]
ModelKind = Literal["dense", "moe"]

_DENSE_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "Qwen3ForCausalLM",
    }
)

_MOE_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen3MoeForCausalLM",
        "MixtralForCausalLM",
        "DeepseekV3ForCausalLM",
        "GptOssForCausalLM",
    }
)

SUPPORTED_ARCHITECTURES: frozenset[str] = _DENSE_ARCHITECTURES | _MOE_ARCHITECTURES

_RULE_GUIDE = "docs/guides/writing-a-rule.md"


@dataclass(frozen=True)
class ModelShape:
    """Normalized structural parameters extracted from a Hugging Face ``config.json``."""

    model_id: str
    architecture: str
    model_type: str
    kind: ModelKind
    num_experts: int | None
    moe_intermediate_size: int | None
    experts_per_tok: int | None
    hidden_size: int
    num_hidden_layers: int
    attention_kind: AttentionKind
    num_attention_heads: int
    num_key_value_heads: int
    dtype: str
    quantization_method: str | None
    weight_block_size: tuple[int, int] | None
    max_position_embeddings: int | None = None


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require_int(config: dict[str, Any], key: str, missing: list[str]) -> int | None:
    value = config.get(key)
    if _is_positive_int(value):
        return int(value)
    missing.append(key)
    return None


def _extract_moe_fields(
    config: dict[str, Any],
    architecture: str,
    missing: list[str],
) -> tuple[int | None, int | None, int | None]:
    if architecture == "Qwen3MoeForCausalLM":
        num_experts = _require_int(config, "num_experts", missing)
        moe_inter = _require_int(config, "moe_intermediate_size", missing)
        experts_per_tok = _require_int(config, "num_experts_per_tok", missing)
        return num_experts, moe_inter, experts_per_tok

    if architecture == "MixtralForCausalLM":
        num_experts = _require_int(config, "num_local_experts", missing)
        moe_inter = _require_int(config, "intermediate_size", missing)
        experts_per_tok = _require_int(config, "num_experts_per_tok", missing)
        return num_experts, moe_inter, experts_per_tok

    if architecture == "DeepseekV3ForCausalLM":
        num_experts = _require_int(config, "n_routed_experts", missing)
        moe_inter = _require_int(config, "moe_intermediate_size", missing)
        experts_per_tok = _require_int(config, "num_experts_per_tok", missing)
        return num_experts, moe_inter, experts_per_tok

    # GptOssForCausalLM
    num_experts = _require_int(config, "num_local_experts", missing)
    moe_inter = _require_int(config, "intermediate_size", missing)
    raw_ept = config.get("num_experts_per_tok")
    raw_ept_alt = config.get("experts_per_token")
    if _is_positive_int(raw_ept):
        experts_per_tok = int(raw_ept)
    elif _is_positive_int(raw_ept_alt):
        experts_per_tok = int(raw_ept_alt)
    else:
        missing.append("num_experts_per_tok")
        experts_per_tok = None
    return num_experts, moe_inter, experts_per_tok


def _extract_quantization(
    config: dict[str, Any],
) -> tuple[str | None, tuple[int, int] | None]:
    raw_qcfg = config.get("quantization_config")
    if not isinstance(raw_qcfg, dict):
        return None, None

    raw_method = raw_qcfg.get("quant_method")
    quant_method = raw_method if isinstance(raw_method, str) and raw_method else None

    raw_block = raw_qcfg.get("weight_block_size")
    weight_block_size: tuple[int, int] | None = None
    if (
        isinstance(raw_block, (list, tuple))
        and len(raw_block) == 2
        and _is_positive_int(raw_block[0])
        and _is_positive_int(raw_block[1])
    ):
        weight_block_size = (int(raw_block[0]), int(raw_block[1]))

    return quant_method, weight_block_size


def parse_model_config(config: dict[str, Any], model_id: str) -> ModelShape:
    """Parse a Hugging Face ``config.json`` mapping into a validated ``ModelShape``."""
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not isinstance(architectures[0], str)
        or not architectures[0]
    ):
        raise UserError(
            f"Model config for '{model_id}' is missing a valid 'architectures' list.",
            expected="Non-empty list of architecture class names in config.json['architectures']",
            found=repr(architectures),
            next_command=(
                f"Verify config.json or see {_RULE_GUIDE} to add support for a new architecture."
            ),
        )

    architecture = architectures[0]
    if architecture not in SUPPORTED_ARCHITECTURES:
        supported = ", ".join(sorted(SUPPORTED_ARCHITECTURES))
        raise UserError(
            f"Unsupported model architecture '{architecture}' for '{model_id}'.",
            expected=f"One of: {supported}",
            found=architecture,
            next_command=(
                f"See {_RULE_GUIDE} for instructions on adding support for a new architecture."
            ),
        )

    missing: list[str] = []
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        missing.append("model_type")

    hidden_size = _require_int(config, "hidden_size", missing)
    num_hidden_layers = _require_int(config, "num_hidden_layers", missing)
    num_attention_heads = _require_int(config, "num_attention_heads", missing)

    raw_kv_heads = config.get("num_key_value_heads")
    if raw_kv_heads is None:
        num_key_value_heads = num_attention_heads
    elif _is_positive_int(raw_kv_heads):
        num_key_value_heads = int(raw_kv_heads)
    else:
        missing.append("num_key_value_heads")
        num_key_value_heads = None

    kind: ModelKind = "moe" if architecture in _MOE_ARCHITECTURES else "dense"
    num_experts: int | None = None
    moe_intermediate_size: int | None = None
    experts_per_tok: int | None = None
    if kind == "moe":
        num_experts, moe_intermediate_size, experts_per_tok = _extract_moe_fields(
            config,
            architecture,
            missing,
        )

    if missing:
        raise UserError(
            f"Model config for '{model_id}' ({architecture}) is missing required keys.",
            expected=f"Positive integers / strings for keys: {', '.join(missing)}",
            found=f"missing or invalid: {', '.join(missing)}",
            next_command=f"Inspect config.json or see {_RULE_GUIDE}.",
        )

    assert isinstance(model_type, str)
    assert hidden_size is not None
    assert num_hidden_layers is not None
    assert num_attention_heads is not None
    assert num_key_value_heads is not None

    kv_lora_rank = config.get("kv_lora_rank")
    if _is_positive_int(kv_lora_rank):
        attention_kind: AttentionKind = "mla"
    elif num_key_value_heads < num_attention_heads:
        attention_kind = "gqa"
    else:
        attention_kind = "mha"

    raw_dtype = config.get("torch_dtype") or config.get("dtype") or "bfloat16"
    if not isinstance(raw_dtype, str) or not raw_dtype:
        raise UserError(
            f"Model config for '{model_id}' has an invalid dtype field.",
            expected="String dtype such as 'bfloat16' or 'float16'",
            found=repr(raw_dtype),
            next_command=f"Fix torch_dtype in config.json or see {_RULE_GUIDE}.",
        )

    quantization_method, weight_block_size = _extract_quantization(config)

    raw_max_pos = config.get("max_position_embeddings")
    max_position_embeddings = int(raw_max_pos) if _is_positive_int(raw_max_pos) else None

    return ModelShape(
        model_id=model_id,
        architecture=architecture,
        model_type=model_type,
        kind=kind,
        num_experts=num_experts,
        moe_intermediate_size=moe_intermediate_size,
        experts_per_tok=experts_per_tok,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        attention_kind=attention_kind,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        dtype=raw_dtype,
        quantization_method=quantization_method,
        weight_block_size=weight_block_size,
        max_position_embeddings=max_position_embeddings,
    )


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise UserError(
            f"Could not read model config file '{path}'.",
            expected="Readable UTF-8 JSON file",
            found=str(exc),
            next_command="Check the file path and permissions, then retry.",
        ) from exc
    except json.JSONDecodeError as exc:
        raise UserError(
            f"Model config file '{path}' is not valid JSON.",
            expected="Valid JSON object in config.json",
            found=str(exc),
            next_command="Verify the contents of config.json and retry.",
        ) from exc

    if not isinstance(raw, dict):
        raise UserError(
            f"Model config file '{path}' must contain a JSON object.",
            expected="JSON object at top level",
            found=type(raw).__name__,
            next_command="Verify config.json and retry.",
        )
    return raw


def load_model_shape(
    model: str,
    *,
    revision: str | None = None,
    model_id: str | None = None,
) -> ModelShape:
    """Load a model's ``config.json`` from a local file/directory or Hugging Face Hub."""
    local_path = Path(model)
    if local_path.is_file():
        config = _read_json_file(local_path)
        name_or_path = config.get("_name_or_path")
        default_id = (
            name_or_path
            if isinstance(name_or_path, str) and name_or_path
            else (
                local_path.parent.name
                if local_path.name == "config.json" and local_path.parent.name
                else local_path.stem
            )
        )
        return parse_model_config(config, model_id or default_id)

    if local_path.is_dir():
        config_path = local_path / "config.json"
        if not config_path.is_file():
            raise UserError(
                f"Local model directory '{local_path}' does not contain config.json.",
                expected=f"A config.json file inside '{local_path}'",
                found="config.json missing",
                next_command="Pass a Hugging Face model ID or a directory containing config.json.",
            )
        config = _read_json_file(config_path)
        return parse_model_config(config, model_id or model)

    token = os.environ.get("HF_TOKEN") or None
    try:
        downloaded = hf_hub_download(
            repo_id=model,
            filename="config.json",
            revision=revision,
            token=token,
        )
    except GatedRepoError as exc:
        raise EnvError(
            f"Hugging Face repository '{model}' is gated and requires authentication.",
            expected="HF_TOKEN with access to this repository",
            found="GatedRepoError (HTTP 401/403)",
            next_command=(
                "Export HF_TOKEN=<your-token> after accepting the model license on Hugging Face."
            ),
        ) from exc
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as exc:
        raise UserError(
            f"Could not find config.json for '{model}'"
            + (f" at revision '{revision}'" if revision else "")
            + ".",
            expected="Valid Hugging Face repo ID (and revision) containing config.json",
            found=str(exc),
            next_command=(
                "Check the repository ID and --revision flag, or pass a local config.json path."
            ),
        ) from exc
    except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as exc:
        raise EnvError(
            f"Failed to download config.json for '{model}' from Hugging Face Hub.",
            expected="Reachable Hugging Face Hub or cached local config.json",
            found=str(exc),
            next_command=(
                "Check network connectivity and HF_TOKEN, or pass a local config.json path."
            ),
        ) from exc

    config = _read_json_file(Path(downloaded))
    return parse_model_config(config, model_id or model)


def moe_kernel_n(shape: ModelShape, tp_size: int) -> int:
    """Return the fused MoE kernel ``N`` dimension for a given tensor-parallel size.

    Verified against upstream sources:
    - vLLM v0.34.0 ``benchmarks/kernels/benchmark_moe.py:220,1027``:
      ``shard_intermediate_size = 2 * intermediate_size // tp_size`` and
      ``N = shard_intermediate_size // 2``.
    - SGLang v1.0.0 ``tuning_fused_moe_triton.py:283``:
      ``N = shard_intermediate_size // 2`` where ``shard_intermediate_size`` is
      ``2 * moe_intermediate_size // tp_size``.
    """
    if shape.kind != "moe" or shape.moe_intermediate_size is None:
        raise UserError(
            f"Model '{shape.model_id}' is a dense model and has no MoE kernel N dimension.",
            expected="A Mixture-of-Experts model with moe_intermediate_size",
            found=f"kind={shape.kind}, architecture={shape.architecture}",
            next_command="MoE kernel configuration only applies to MoE models.",
        )

    if tp_size < 1:
        raise UserError(
            "Tensor-parallel size must be a positive integer.",
            expected="tp_size >= 1",
            found=str(tp_size),
            next_command="Pass a positive integer for --tp.",
        )

    if shape.moe_intermediate_size % tp_size != 0:
        raise UserError(
            f"moe_intermediate_size ({shape.moe_intermediate_size}) is not divisible "
            f"by tp_size ({tp_size}).",
            expected=f"tp_size that divides {shape.moe_intermediate_size} evenly",
            found=f"tp_size={tp_size}",
            next_command=(
                "Choose a --tp value that evenly divides the model's moe_intermediate_size."
            ),
        )

    shard_intermediate_size = (2 * shape.moe_intermediate_size) // tp_size
    return shard_intermediate_size // 2


__all__ = [
    "SUPPORTED_ARCHITECTURES",
    "AttentionKind",
    "ModelKind",
    "ModelShape",
    "load_model_shape",
    "moe_kernel_n",
    "parse_model_config",
]
