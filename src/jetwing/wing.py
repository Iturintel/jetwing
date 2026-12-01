"""Deterministic wing generation, loading, verification, and metadata updates."""

from __future__ import annotations

import importlib.resources
import json
import os
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Literal, cast

from jetwing.engines import Engine, FlagValue, get_engine
from jetwing.errors import UserError
from jetwing.model import ModelShape, load_model_shape, moe_kernel_n
from jetwing.probe import GpuInfo, detect_gpu
from jetwing.rules import (
    VALID_WORKLOADS,
    Decision,
    EvalResult,
    Workload,
    evaluate_rules,
    load_rules,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

WING_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class WingSpec:
    """Resolved inputs and rule evaluation used to render a wing directory."""

    engine: Engine
    shape: ModelShape
    model_id: str
    revision: str | None
    gpu_input: str
    gpu: GpuInfo
    tp_size: int
    workload: Workload
    eval_result: EvalResult
    moe_config_dtype: str | None
    moe_kernel_n: int | None
    expected_moe_files: tuple[str, ...]
    tuner_url: str | None = None
    tuner_sha256: str | None = None


@dataclass(frozen=True)
class LoadedWing:
    """Structured wing state parsed from a generated ``wing.toml``."""

    schema_version: int
    wing_dir: Path
    engine: str
    model_id: str
    revision: str | None
    workload: Workload
    tp_size: int
    gpu_input: str
    model_kind: str
    architecture: str
    model_type: str
    attention_kind: str
    dtype: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    quantization_method: str | None
    num_experts: int | None
    moe_intermediate_size: int | None
    experts_per_tok: int | None
    weight_block_size: tuple[int, int] | None
    max_position_embeddings: int | None
    gpu_name: str
    gpu_normalized_name: str
    gpu_family: str
    gpu_count: int
    gpu_memory_mib: int
    gpu_compute_cap: str
    moe_config_dir_env: str
    moe_config_dtype: str | None
    moe_kernel_n: int | None
    expected_moe_files: tuple[str, ...]
    flags: dict[str, FlagValue]
    env: dict[str, str]
    decisions: list[Decision]
    tuner_url: str | None = None
    tuner_sha256: str | None = None


def _read_template(*parts: str) -> Template:
    resource = importlib.resources.files("jetwing").joinpath("templates")
    for part in parts:
        resource = resource.joinpath(part)
    return Template(resource.read_text(encoding="utf-8"))


def _write_lf(path: Path, text: str, *, executable: bool = False) -> None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized:
        normalized = normalized.rstrip("\n") + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(normalized.encode("utf-8"))
    if executable:
        os.chmod(path, 0o755)
    else:
        os.chmod(path, 0o644)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_toml_value(item) for item in value)
        return f"[{inner}]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _emit_table(lines: list[str], header: str, data: Mapping[str, Any]) -> None:
    lines.append(f"[{header}]")
    for key in sorted(data):
        value = data[key]
        if value is None:
            continue
        lines.append(f"{key} = {_toml_value(value)}")
    lines.append("")


def _render_wing_toml_from_sections(
    *,
    inputs_section: Mapping[str, Any],
    model_section: Mapping[str, Any],
    gpu_section: Mapping[str, Any],
    moe_section: Mapping[str, Any],
    decisions: list[Decision],
) -> str:
    lines: list[str] = [
        f"schema_version = {WING_SCHEMA_VERSION}",
        "",
    ]
    _emit_table(lines, "inputs", inputs_section)
    _emit_table(lines, "model", model_section)
    _emit_table(lines, "gpu", gpu_section)
    _emit_table(lines, "moe", moe_section)

    for decision in decisions:
        lines.append("[[decision]]")
        lines.append(f"key = {_toml_value(decision.key)}")
        lines.append(f"kind = {_toml_value(decision.kind)}")
        lines.append(f"reason = {_toml_value(decision.reason)}")
        lines.append(f"rule_id = {_toml_value(decision.rule_id)}")
        lines.append(f"value = {_toml_value(decision.value)}")
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _render_env_sh(spec: WingSpec) -> str:
    extra_lines: list[str] = []
    if spec.engine.name == "sglang":
        extra_lines.append(
            'export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-${JETWING_CACHE_ROOT}/sglang}"'
        )
        extra_lines.append(
            'export SGLANG_DG_CACHE_DIR="'
            '${SGLANG_DG_CACHE_DIR:-${JETWING_CACHE_ROOT}/sglang/deep_gemm}"'
        )

    if spec.eval_result.env:
        if extra_lines:
            extra_lines.append("")
        for key in sorted(spec.eval_result.env):
            value = spec.eval_result.env[key]
            rule_id = spec.eval_result.rule_id_for_env(key)
            extra_lines.append(f"export {key}={shlex.quote(value)} # rule: {rule_id}")

    extra_exports = ("\n".join(extra_lines) + "\n") if extra_lines else ""
    template = _read_template("env.sh.tmpl")
    return template.substitute(
        engine_name=spec.engine.name,
        extra_exports=extra_exports,
    )


def _render_launch_sh(spec: WingSpec) -> str:
    quoted_model = shlex.quote(spec.model_id)
    quoted_tp = shlex.quote(str(spec.tp_size))

    if spec.engine.name == "vllm":
        base_command_block = (
            "set -- \\\n"
            f"  vllm serve {quoted_model} \\\n"
            f"  --tensor-parallel-size {quoted_tp} \\\n"
            '  --host "${HOST}" \\\n'
            '  --port "${PORT}"'
        )
        reserved = {"--tensor-parallel-size", "--host", "--port"}
    else:
        base_command_block = (
            "set -- \\\n"
            "  python -m sglang.launch_server \\\n"
            f"  --model-path {quoted_model} \\\n"
            f"  --tp-size {quoted_tp} \\\n"
            '  --host "${HOST}" \\\n'
            '  --port "${PORT}"'
        )
        reserved = {"--model-path", "--tp-size", "--host", "--port"}

    flag_entries: list[str] = []
    for key in sorted(spec.eval_result.flags):
        if key in reserved:
            continue
        val = spec.eval_result.flags[key]
        rule_id = spec.eval_result.rule_id_for_flag(key)
        if isinstance(val, bool):
            if val:
                flag_entries.append(f'set -- "$@" {key} # rule: {rule_id}')
        else:
            flag_entries.append(f'set -- "$@" {key} {shlex.quote(str(val))} # rule: {rule_id}')

    flag_lines = ("\n".join(flag_entries) + "\n") if flag_entries else ""
    template = _read_template("launch.sh.tmpl")
    return template.substitute(
        model_id=spec.model_id,
        engine_name=spec.engine.name,
        plugin_allowlist_env=spec.engine.plugin_allowlist_env,
        moe_config_dir_env=spec.engine.moe_config_dir_env,
        base_command_block=base_command_block,
        flag_lines=flag_lines,
    )


def _render_bench_sh(spec: WingSpec) -> str:
    quoted_model = shlex.quote(spec.model_id)
    if spec.engine.name == "vllm":
        bench_command_block = (
            "exec vllm bench serve \\\n"
            f"  --model {quoted_model} \\\n"
            '  --host "${HOST}" \\\n'
            '  --port "${PORT}" \\\n'
            "  --dataset-name random \\\n"
            '  --random-input-len "${INPUT_LEN}" \\\n'
            '  --random-output-len "${OUTPUT_LEN}" \\\n'
            '  --num-prompts "${NUM_PROMPTS}" \\\n'
            '  --max-concurrency "${CONCURRENCY}" \\\n'
            "  --save-result \\\n"
            '  --result-dir "${RESULT_DIR}" \\\n'
            '  --result-filename "bench_c${CONCURRENCY}.json"'
        )
    else:
        bench_command_block = (
            "exec python -m sglang.benchmark.serving \\\n"
            "  --backend sglang \\\n"
            '  --host "${HOST}" \\\n'
            '  --port "${PORT}" \\\n'
            f"  --model {quoted_model} \\\n"
            "  --dataset-name random \\\n"
            '  --random-input-len "${INPUT_LEN}" \\\n'
            '  --random-output-len "${OUTPUT_LEN}" \\\n'
            '  --num-prompts "${NUM_PROMPTS}" \\\n'
            '  --max-concurrency "${CONCURRENCY}" \\\n'
            '  --output-file "${RESULT_DIR}/bench_c${CONCURRENCY}.jsonl"'
        )
    template = _read_template("bench.sh.tmpl")
    return template.substitute(
        model_id=spec.model_id,
        engine_name=spec.engine.name,
        bench_command_block=bench_command_block,
    )


def _sanitize_model_id(raw_id: str) -> str:
    candidate = raw_id.strip()
    if Path(candidate).is_absolute():
        return Path(candidate).name or "model"
    return candidate


def generate_wing(
    model: str,
    *,
    engine_name: str,
    gpu: str = "auto",
    tp_size: int | None = None,
    workload: Workload = "chat",
    out_dir: Path,
    revision: str | None = None,
    overrides: Mapping[str, FlagValue] | None = None,
    engine_version: str | None = None,
) -> Path:
    """Generate a deterministic, self-contained launch wing directory."""
    if workload not in VALID_WORKLOADS:
        raise UserError(
            message=f"Unsupported workload: {workload!r}",
            expected=f"One of: {', '.join(sorted(VALID_WORKLOADS))}",
            found=str(workload),
            next_command="Pass --workload with chat, long, or batch.",
        )

    engine = get_engine(engine_name)
    gpu_info = detect_gpu(gpu, count_override=tp_size)
    resolved_tp = tp_size if tp_size is not None else gpu_info.count
    if resolved_tp < 1:
        raise UserError(
            message=f"Tensor-parallel size must be >= 1, got {resolved_tp}",
            expected="tp_size >= 1",
            found=str(resolved_tp),
            next_command="Pass a positive integer for --tp.",
        )

    shape = load_model_shape(model, revision=revision)
    clean_model_id = _sanitize_model_id(shape.model_id)

    rules = load_rules(engine)
    eval_result = evaluate_rules(
        rules,
        shape=shape,
        gpu=gpu_info,
        engine_version=engine_version,
        workload=workload,
        overrides=overrides,
        engine=engine,
    )

    moe_dtype: str | None = None
    kernel_n: int | None = None
    expected_moe_files: tuple[str, ...] = ()
    if shape.kind == "moe":
        assert shape.num_experts is not None
        moe_dtype = engine.moe_config_dtype(shape)
        kernel_n = moe_kernel_n(shape, resolved_tp)
        filename = engine.moe_config_filename(
            num_experts=shape.num_experts,
            kernel_n=kernel_n,
            device_name=gpu_info.name,
            dtype=moe_dtype,
            block_shape=shape.weight_block_size,
        )
        expected_moe_files = (filename,)

    spec = WingSpec(
        engine=engine,
        shape=shape,
        model_id=clean_model_id,
        revision=revision,
        gpu_input=gpu.strip().lower(),
        gpu=gpu_info,
        tp_size=resolved_tp,
        workload=workload,
        eval_result=eval_result,
        moe_config_dtype=moe_dtype,
        moe_kernel_n=kernel_n,
        expected_moe_files=expected_moe_files,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    moe_dir = out_path / "moe_configs"
    moe_dir.mkdir(parents=True, exist_ok=True)
    _write_lf(moe_dir / ".gitkeep", "")

    inputs_section: dict[str, Any] = {
        "engine": spec.engine.name,
        "gpu_input": spec.gpu_input,
        "model": spec.model_id,
        "revision": spec.revision,
        "tp_size": spec.tp_size,
        "workload": spec.workload,
    }
    model_section: dict[str, Any] = {
        "architecture": shape.architecture,
        "attention_kind": shape.attention_kind,
        "dtype": shape.dtype,
        "experts_per_tok": shape.experts_per_tok,
        "hidden_size": shape.hidden_size,
        "kind": shape.kind,
        "max_position_embeddings": shape.max_position_embeddings,
        "model_type": shape.model_type,
        "moe_intermediate_size": shape.moe_intermediate_size,
        "num_attention_heads": shape.num_attention_heads,
        "num_experts": shape.num_experts,
        "num_hidden_layers": shape.num_hidden_layers,
        "num_key_value_heads": shape.num_key_value_heads,
        "quantization_method": shape.quantization_method,
        "weight_block_size": list(shape.weight_block_size) if shape.weight_block_size else None,
    }
    gpu_section: dict[str, Any] = {
        "compute_cap": gpu_info.compute_cap,
        "count": gpu_info.count,
        "family": gpu_info.family,
        "memory_mib": gpu_info.memory_mib,
        "name": gpu_info.name,
        "normalized_name": engine.normalize_device_name(gpu_info.name),
    }
    moe_section: dict[str, Any] = {
        "config_dir_env": engine.moe_config_dir_env,
        "config_dtype": moe_dtype,
        "expected_files": list(expected_moe_files),
        "kernel_n": kernel_n,
        "tuner_sha256": spec.tuner_sha256,
        "tuner_url": spec.tuner_url,
    }

    wing_toml_text = _render_wing_toml_from_sections(
        inputs_section=inputs_section,
        model_section=model_section,
        gpu_section=gpu_section,
        moe_section=moe_section,
        decisions=eval_result.decisions,
    )
    _write_lf(out_path / "wing.toml", wing_toml_text, executable=False)
    _write_lf(out_path / "env.sh", _render_env_sh(spec), executable=False)
    _write_lf(out_path / "launch.sh", _render_launch_sh(spec), executable=True)
    _write_lf(out_path / "bench.sh", _render_bench_sh(spec), executable=True)

    plugin_dir = out_path / "plugin"
    plugin_pkg_dir = plugin_dir / "jetwing_moe_guard"
    plugin_pkg_dir.mkdir(parents=True, exist_ok=True)

    pyproject_tmpl = _read_template("plugin", "pyproject.toml.tmpl")
    _write_lf(
        plugin_dir / "pyproject.toml",
        pyproject_tmpl.substitute(entry_point_group=engine.plugin_entry_point_group),
        executable=False,
    )

    plugin_init_tmpl = _read_template("plugin", "jetwing_moe_guard", "__init__.py.tmpl")
    _write_lf(
        plugin_pkg_dir / "__init__.py",
        plugin_init_tmpl.substitute(
            engine_name=engine.name,
            moe_config_dir_env=engine.moe_config_dir_env,
        ),
        executable=False,
    )

    manifest_payload: dict[str, Any] = {
        "engine": engine.name,
        "expected_files": list(expected_moe_files),
        "model": clean_model_id,
        "moe_config_dir_env": engine.moe_config_dir_env,
        "schema_version": WING_SCHEMA_VERSION,
        "tp_size": resolved_tp,
    }
    _write_lf(
        plugin_pkg_dir / "manifest.json",
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        executable=False,
    )

    return out_path


def load_wing(wing_dir: Path) -> LoadedWing:
    """Load and validate a generated wing directory from ``wing.toml``."""
    wing_path = Path(wing_dir)
    toml_path = wing_path / "wing.toml"
    if not toml_path.is_file():
        raise UserError(
            message=f"Wing manifest not found: {toml_path}",
            expected=f"A wing.toml file inside {wing_path}",
            found="wing.toml is missing",
            next_command=(
                f"Generate a wing first with `jetwing gen <model> --engine <engine> "
                f"--out {wing_path}`."
            ),
        )

    try:
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise UserError(
            message=f"Failed to parse {toml_path}: {exc}",
            expected="Valid TOML manifest written by jetwing gen",
            found=str(exc),
            next_command=f"Regenerate the wing with `jetwing gen --out {wing_path}`.",
        ) from exc

    schema_version = raw.get("schema_version")
    if schema_version != WING_SCHEMA_VERSION:
        raise UserError(
            message=f"Unsupported wing.toml schema_version: {schema_version!r}",
            expected=f"schema_version = {WING_SCHEMA_VERSION}",
            found=repr(schema_version),
            next_command=f"Regenerate the wing with `jetwing gen --out {wing_path}`.",
        )

    try:
        inputs = raw["inputs"]
        model = raw["model"]
        gpu = raw["gpu"]
        moe = raw["moe"]
        raw_decisions = raw.get("decision", [])

        workload_raw = str(inputs["workload"])
        if workload_raw not in VALID_WORKLOADS:
            raise KeyError(f"invalid workload {workload_raw!r}")
        workload = cast(Workload, workload_raw)

        flags: dict[str, FlagValue] = {}
        env: dict[str, str] = {}
        decisions: list[Decision] = []
        for entry in raw_decisions:
            kind_raw = str(entry["kind"])
            if kind_raw not in {"flag", "env"}:
                raise KeyError(f"invalid decision kind {kind_raw!r}")
            kind = cast(Literal["flag", "env"], kind_raw)
            key = str(entry["key"])
            value = entry["value"]
            decision = Decision(
                kind=kind,
                key=key,
                value=value,
                rule_id=str(entry["rule_id"]),
                reason=str(entry["reason"]),
            )
            decisions.append(decision)
            if kind == "flag":
                flags[key] = value
            else:
                env[key] = str(value)

        raw_block = model.get("weight_block_size")
        weight_block_size: tuple[int, int] | None = None
        if isinstance(raw_block, list) and len(raw_block) == 2:
            weight_block_size = (int(raw_block[0]), int(raw_block[1]))

        return LoadedWing(
            schema_version=WING_SCHEMA_VERSION,
            wing_dir=wing_path,
            engine=str(inputs["engine"]),
            model_id=str(inputs["model"]),
            revision=str(inputs["revision"]) if "revision" in inputs else None,
            workload=workload,
            tp_size=int(inputs["tp_size"]),
            gpu_input=str(inputs["gpu_input"]),
            model_kind=str(model["kind"]),
            architecture=str(model["architecture"]),
            model_type=str(model["model_type"]),
            attention_kind=str(model["attention_kind"]),
            dtype=str(model["dtype"]),
            hidden_size=int(model["hidden_size"]),
            num_hidden_layers=int(model["num_hidden_layers"]),
            num_attention_heads=int(model["num_attention_heads"]),
            num_key_value_heads=int(model["num_key_value_heads"]),
            quantization_method=(
                str(model["quantization_method"]) if "quantization_method" in model else None
            ),
            num_experts=int(model["num_experts"]) if "num_experts" in model else None,
            moe_intermediate_size=(
                int(model["moe_intermediate_size"]) if "moe_intermediate_size" in model else None
            ),
            experts_per_tok=(int(model["experts_per_tok"]) if "experts_per_tok" in model else None),
            weight_block_size=weight_block_size,
            max_position_embeddings=(
                int(model["max_position_embeddings"])
                if "max_position_embeddings" in model
                else None
            ),
            gpu_name=str(gpu["name"]),
            gpu_normalized_name=str(gpu["normalized_name"]),
            gpu_family=str(gpu["family"]),
            gpu_count=int(gpu["count"]),
            gpu_memory_mib=int(gpu["memory_mib"]),
            gpu_compute_cap=str(gpu["compute_cap"]),
            moe_config_dir_env=str(moe["config_dir_env"]),
            moe_config_dtype=(str(moe["config_dtype"]) if "config_dtype" in moe else None),
            moe_kernel_n=int(moe["kernel_n"]) if "kernel_n" in moe else None,
            expected_moe_files=tuple(str(item) for item in moe.get("expected_files", [])),
            flags=dict(sorted(flags.items())),
            env=dict(sorted(env.items())),
            decisions=decisions,
            tuner_url=str(moe["tuner_url"]) if "tuner_url" in moe else None,
            tuner_sha256=str(moe["tuner_sha256"]) if "tuner_sha256" in moe else None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise UserError(
            message=f"Incomplete or malformed wing.toml at {toml_path}: {exc}",
            expected="Valid [inputs], [model], [gpu], [moe], and [[decision]] sections",
            found=str(exc),
            next_command=f"Regenerate the wing with `jetwing gen --out {wing_path}`.",
        ) from exc


def _has_sglang_moe_file(moe_root: Path, filename: str) -> bool:
    configs_root = moe_root / "configs"
    if not configs_root.is_dir():
        return False
    if (configs_root / filename).is_file():
        return True
    for child in sorted(configs_root.iterdir()):
        if child.is_dir() and child.name.startswith("triton_") and (child / filename).is_file():
            return True
    return False


def verify_wing_files(wing_dir: Path) -> list[str]:
    """Check required wing scripts, plugin package, and expected MoE config files."""
    wing_path = Path(wing_dir)
    issues: list[str] = []

    try:
        wing = load_wing(wing_path)
    except UserError as exc:
        return [exc.message]

    required_files = (
        ("launch.sh", True),
        ("env.sh", False),
        ("bench.sh", True),
        ("plugin/pyproject.toml", False),
        ("plugin/jetwing_moe_guard/__init__.py", False),
        ("plugin/jetwing_moe_guard/manifest.json", False),
    )
    for rel, must_be_exec in required_files:
        path = wing_path / rel
        if not path.is_file():
            issues.append(f"Missing required wing file: {rel}")
        elif must_be_exec and not os.access(path, os.X_OK):
            issues.append(f"Wing script is not executable: {rel}")

    moe_dir = wing_path / "moe_configs"
    if not moe_dir.is_dir():
        issues.append("Missing directory: moe_configs")
    else:
        for filename in wing.expected_moe_files:
            if wing.engine == "sglang":
                if not _has_sglang_moe_file(moe_dir, filename):
                    issues.append(
                        f"Missing expected SGLang MoE config '{filename}' "
                        "under moe_configs/configs/triton_*/"
                    )
            else:
                if not (moe_dir / filename).is_file():
                    issues.append(
                        f"Missing expected vLLM MoE config '{filename}' under moe_configs/"
                    )

    return issues


def update_wing_tuner_metadata(wing_dir: Path, url: str, sha256: str) -> None:
    """Record the fetched upstream tuner script URL and SHA-256 in ``wing.toml``."""
    wing = load_wing(wing_dir)
    inputs_section: dict[str, Any] = {
        "engine": wing.engine,
        "gpu_input": wing.gpu_input,
        "model": wing.model_id,
        "revision": wing.revision,
        "tp_size": wing.tp_size,
        "workload": wing.workload,
    }
    model_section: dict[str, Any] = {
        "architecture": wing.architecture,
        "attention_kind": wing.attention_kind,
        "dtype": wing.dtype,
        "experts_per_tok": wing.experts_per_tok,
        "hidden_size": wing.hidden_size,
        "kind": wing.model_kind,
        "max_position_embeddings": wing.max_position_embeddings,
        "model_type": wing.model_type,
        "moe_intermediate_size": wing.moe_intermediate_size,
        "num_attention_heads": wing.num_attention_heads,
        "num_experts": wing.num_experts,
        "num_hidden_layers": wing.num_hidden_layers,
        "num_key_value_heads": wing.num_key_value_heads,
        "quantization_method": wing.quantization_method,
        "weight_block_size": list(wing.weight_block_size) if wing.weight_block_size else None,
    }
    gpu_section: dict[str, Any] = {
        "compute_cap": wing.gpu_compute_cap,
        "count": wing.gpu_count,
        "family": wing.gpu_family,
        "memory_mib": wing.gpu_memory_mib,
        "name": wing.gpu_name,
        "normalized_name": wing.gpu_normalized_name,
    }
    moe_section: dict[str, Any] = {
        "config_dir_env": wing.moe_config_dir_env,
        "config_dtype": wing.moe_config_dtype,
        "expected_files": list(wing.expected_moe_files),
        "kernel_n": wing.moe_kernel_n,
        "tuner_sha256": sha256,
        "tuner_url": url,
    }

    text = _render_wing_toml_from_sections(
        inputs_section=inputs_section,
        model_section=model_section,
        gpu_section=gpu_section,
        moe_section=moe_section,
        decisions=wing.decisions,
    )
    _write_lf(Path(wing_dir) / "wing.toml", text, executable=False)
