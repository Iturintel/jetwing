"""vLLM engine adapter verified against upstream vllm v0.34.0."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from packaging.specifiers import SpecifierSet

from jetwing.engines.base import (
    BenchMetrics,
    FlagValue,
    check_specifier_version,
    format_flag_args,
)
from jetwing.errors import ExecutionError

if TYPE_CHECKING:
    from jetwing.model import ModelShape

_REQUIRED_BENCH_KEYS: tuple[str, ...] = (
    # Verified in vllm v0.34.0: vllm/benchmarks/serve.py:1319-1433
    "output_throughput",
    "request_throughput",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_itl_ms",
    "p99_itl_ms",
)


class VllmEngine:
    """Upstream-verified vLLM engine definition (verified at vllm v0.34.0)."""

    name: str = "vllm"

    # Tested against vllm-project/vllm tag v0.34.0; covers v0.10.x through v0.x releases.
    supported_versions: SpecifierSet = SpecifierSet(">=0.10.0,<1.0.0")

    # Verified in vllm v0.34.0: vllm/engine/arg_utils.py,
    # vllm/entrypoints/openai/cli_args.py, vllm/config/*.py
    flag_allowlist: frozenset[str] = frozenset(
        {
            "--tensor-parallel-size",
            "--data-parallel-size",
            "--enable-expert-parallel",
            "--gpu-memory-utilization",
            "--max-model-len",
            "--max-num-batched-tokens",
            "--max-num-seqs",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--kv-cache-dtype",
            "--dtype",
            "--quantization",
            "--trust-remote-code",
            "--compilation-config",
            "--async-scheduling",
            "--enforce-eager",
            "--block-size",
            "--attention-backend",
            "--all2all-backend",
            "--host",
            "--port",
        }
    )

    # Verified in vllm v0.34.0: vllm/envs.py:35-292,681-1680
    env_allowlist: frozenset[str] = frozenset(
        {
            "VLLM_TUNED_CONFIG_FOLDER",
            "VLLM_PLUGINS",
            "VLLM_BATCH_INVARIANT",
            "VLLM_USE_DEEP_GEMM",
            "VLLM_MOE_USE_DEEP_GEMM",
            "VLLM_USE_FLASHINFER_SAMPLER",
            "VLLM_ENABLE_V1_MULTIPROCESSING",
            "VLLM_CACHE_ROOT",
            "VLLM_MARLIN_USE_ATOMIC_ADD",
            "VLLM_LOGGING_LEVEL",
        }
    )

    # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1224
    # and vllm/envs.py:292
    moe_config_dir_env: str = "VLLM_TUNED_CONFIG_FOLDER"

    # Verified in vllm v0.34.0: vllm/plugins/__init__.py:18
    plugin_entry_point_group: str = "vllm.general_plugins"

    # Verified in vllm v0.34.0: vllm/plugins/__init__.py:40 and vllm/envs.py:119,1232-1235
    plugin_allowlist_env: str = "VLLM_PLUGINS"

    # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1254
    missing_config_warning: str = "Using default MoE config. Performance might be sub-optimal!"

    # Verified in vllm v0.34.0: vllm/entrypoints/openai/api_server.py (/health route)
    health_endpoint: str = "/health"

    # Verified in vllm v0.34.0: benchmarks/kernels/benchmark_moe.py:1190-1214
    tuner_repo: str = "vllm-project/vllm"
    tuner_repo_path: str = "benchmarks/kernels/benchmark_moe.py"

    def normalize_device_name(self, device_name: str) -> str:
        """Normalize a GPU device name identically to vLLM fused_moe lookup."""
        # Verified in vllm v0.34.0: vllm/utils/platform_utils.py:73-78
        normalized = re.sub(r"[\s/]+", "_", device_name)
        # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1181-1184
        if "H200" in normalized.split("_"):
            normalized = "NVIDIA_H200"
        return normalized

    def moe_config_dtype(self, shape: ModelShape) -> str | None:
        """Map a ModelShape to vLLM's fused_moe dtype selector string."""
        # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/config.py:50-79
        quant = (shape.quantization_method or "").lower()
        if quant in {"fp8", "fp8_w8a8"}:
            return "fp8_w8a8"
        if quant == "fp8_w8a16":
            return "fp8_w8a16"
        if quant in {"int8", "int8_w8a16"}:
            return "int8_w8a16"
        if quant in {"int4_w4a16", "awq", "gptq"}:
            return "int4_w4a16"
        if quant in {"mxfp4", "ocp_mx"}:
            # vllm v0.34.0 config.py:70-74 returns None for ocp_mx_scheme
            return None
        if shape.dtype.lower() in {"float32", "float"}:
            return "float32"
        return None

    def moe_config_filename(
        self,
        *,
        num_experts: int,
        kernel_n: int,
        device_name: str,
        dtype: str | None = None,
        block_shape: tuple[int, int] | None = None,
        per_channel_quant: bool = False,
    ) -> str:
        """Build the vLLM fused_moe config JSON filename."""
        # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1178-1189
        _ = per_channel_quant
        norm_device = self.normalize_device_name(device_name)
        dtype_selector = "" if not dtype else f",dtype={dtype}"
        if block_shape and all(block_shape):
            # vLLM strips spaces in block_shape selector: .replace(" ", "")
            block_shape_selector = f",block_shape=[{block_shape[0]},{block_shape[1]}]"
        else:
            block_shape_selector = ""
        return (
            f"E={num_experts},N={kernel_n},device_name={norm_device}"
            f"{dtype_selector}{block_shape_selector}.json"
        )

    def moe_config_relpath(
        self,
        filename: str,
        *,
        triton_version: str | None = None,
    ) -> str:
        """Return the relative path under VLLM_TUNED_CONFIG_FOLDER."""
        # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1224-1229
        _ = triton_version
        return filename

    def launch_command(
        self,
        model: str,
        *,
        tp_size: int,
        flags: Mapping[str, FlagValue],
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> list[str]:
        """Build the tuned `vllm serve` argv."""
        # Verified in vllm v0.34.0: vllm/entrypoints/cli/serve.py
        cmd = [
            "vllm",
            "serve",
            model,
            "--tensor-parallel-size",
            str(tp_size),
            "--host",
            host,
            "--port",
            str(port),
        ]
        reserved = {"--tensor-parallel-size", "--host", "--port"}
        for key in sorted(flags):
            if key in reserved:
                continue
            cmd.extend(format_flag_args(key, flags[key]))
        return cmd

    def baseline_launch_command(
        self,
        model: str,
        *,
        tp_size: int,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> list[str]:
        """Build the untuned baseline `vllm serve` argv."""
        # Verified in vllm v0.34.0: vllm/entrypoints/cli/serve.py
        return [
            "vllm",
            "serve",
            model,
            "--tensor-parallel-size",
            str(tp_size),
            "--host",
            host,
            "--port",
            str(port),
        ]

    def tuner_command(
        self,
        script_path: Path,
        *,
        model: str,
        tp_size: int,
        dtype: str | None = None,
        save_dir: Path | None = None,
        batch_sizes: Sequence[int] | None = None,
        trust_remote_code: bool = False,
        per_channel_quant: bool = False,
    ) -> list[str]:
        """Build the argv for vLLM's `benchmarks/kernels/benchmark_moe.py`."""
        # Verified in vllm v0.34.0: benchmarks/kernels/benchmark_moe.py:1190-1214
        _ = per_channel_quant
        cmd = [
            sys.executable,
            str(script_path),
            "--model",
            model,
            "--tp-size",
            str(tp_size),
            "--dtype",
            dtype if dtype is not None else "auto",
            "--tune",
        ]
        if save_dir is not None:
            cmd.extend(["--save-dir", str(save_dir)])
        if batch_sizes:
            cmd.append("--batch-size")
            cmd.extend(str(size) for size in batch_sizes)
        if trust_remote_code:
            cmd.append("--trust-remote-code")
        return cmd

    def bench_command(
        self,
        *,
        model: str,
        host: str,
        port: int,
        concurrency: int,
        num_prompts: int,
        input_len: int,
        output_len: int,
        result_path: Path,
    ) -> list[str]:
        """Build the argv for `vllm bench serve`."""
        # Verified in vllm v0.34.0: vllm/benchmarks/serve.py:1661-1830
        return [
            "vllm",
            "bench",
            "serve",
            "--model",
            model,
            "--host",
            host,
            "--port",
            str(port),
            "--dataset-name",
            "random",
            "--random-input-len",
            str(input_len),
            "--random-output-len",
            str(output_len),
            "--num-prompts",
            str(num_prompts),
            "--max-concurrency",
            str(concurrency),
            "--save-result",
            "--result-dir",
            str(result_path.parent),
            "--result-filename",
            result_path.name,
        ]

    def parse_bench_result(
        self,
        path: Path,
        *,
        concurrency: int | None = None,
    ) -> BenchMetrics:
        """Parse a `vllm bench serve` JSON result file into BenchMetrics."""
        # Verified in vllm v0.34.0: vllm/benchmarks/serve.py:1319-1433
        try:
            raw_text = path.read_text(encoding="utf-8")
            data: Any = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise ExecutionError(
                message=f"Failed to parse vLLM benchmark result file: {path}",
                expected="Valid JSON output from `vllm bench serve --save-result`",
                found=str(exc),
                next_command="Re-run `jetwing bench <wing>` and inspect server logs.",
            ) from exc

        if not isinstance(data, dict):
            raise ExecutionError(
                message=f"Unexpected vLLM benchmark result format in {path}",
                expected="JSON object with benchmark metrics",
                found=type(data).__name__,
                next_command="Re-run `jetwing bench <wing>` with a supported vLLM version.",
            )

        missing = [key for key in _REQUIRED_BENCH_KEYS if key not in data]
        if missing:
            raise ExecutionError(
                message=f"Missing required keys in vLLM benchmark result: {path}",
                expected=", ".join(_REQUIRED_BENCH_KEYS),
                found=f"missing {', '.join(missing)}",
                next_command="Check installed vLLM version with `jetwing doctor`.",
            )

        resolved_concurrency = concurrency
        if resolved_concurrency is None:
            raw_c = data.get("max_concurrency", data.get("max_concurrent_requests", 1))
            resolved_concurrency = int(raw_c) if raw_c is not None else 1

        return BenchMetrics(
            concurrency=resolved_concurrency,
            output_throughput=float(data["output_throughput"]),
            request_throughput=float(data["request_throughput"]),
            ttft_p50_ms=float(data["median_ttft_ms"]),
            ttft_p99_ms=float(data["p99_ttft_ms"]),
            itl_p50_ms=float(data["median_itl_ms"]),
            itl_p99_ms=float(data["p99_itl_ms"]),
        )

    def is_deterministic_mode(
        self,
        flags: Mapping[str, FlagValue],
        env: Mapping[str, str],
    ) -> bool:
        """Return True when VLLM_BATCH_INVARIANT disables tuned MoE configs."""
        # Verified in vllm v0.34.0: vllm/model_executor/layers/fused_moe/fused_moe.py:1211
        # and vllm/envs.py:681
        _ = flags
        raw = env.get("VLLM_BATCH_INVARIANT", "0").strip().lower()
        return raw in {"1", "true", "yes"}

    def check_version_supported(self, version: str | None) -> tuple[bool, str | None]:
        """Check whether an installed vLLM version is inside supported_versions."""
        return check_specifier_version(self.name, self.supported_versions, version)
