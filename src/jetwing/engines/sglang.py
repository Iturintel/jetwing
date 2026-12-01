"""SGLang engine adapter verified against upstream sglang v1.0.0."""

from __future__ import annotations

import json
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
    # Verified in sglang v1.0.0: sglang/benchmark/serving.py:1885-1912
    "output_throughput",
    "request_throughput",
    "median_ttft_ms",
    "p99_ttft_ms",
    "median_itl_ms",
    "p99_itl_ms",
)


class SglangEngine:
    """Upstream-verified SGLang engine definition (verified at sglang v1.0.0)."""

    name: str = "sglang"

    # Tested against sgl-project/sglang tag v1.0.0.
    supported_versions: SpecifierSet = SpecifierSet(">=1.0.0,<2.0.0")

    # Verified in sglang v1.0.0: sglang/srt/arg_groups/fields/*.py
    flag_allowlist: frozenset[str] = frozenset(
        {
            "--model-path",
            "--tp-size",
            "--dp-size",
            "--ep-size",
            "--mem-fraction-static",
            "--context-length",
            "--chunked-prefill-size",
            "--max-running-requests",
            "--max-prefill-tokens",
            "--kv-cache-dtype",
            "--dtype",
            "--quantization",
            "--trust-remote-code",
            "--attention-backend",
            "--moe-runner-backend",
            "--disable-radix-cache",
            "--enable-torch-compile",
            "--enable-dp-attention",
            "--enable-deterministic-inference",
            "--schedule-conservativeness",
            "--schedule-policy",
            "--enable-mixed-chunk",
            "--watchdog-timeout",
            "--host",
            "--port",
        }
    )

    # Verified in sglang v1.0.0: sglang/srt/environ.py:342-2598 and
    # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:91-93
    env_allowlist: frozenset[str] = frozenset(
        {
            "SGLANG_MOE_CONFIG_DIR",
            "SGLANG_PLUGINS",
            "SGLANG_CACHE_DIR",
            "SGLANG_DG_CACHE_DIR",
            "SGLANG_ENABLE_JIT_DEEPGEMM",
            "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
            "SGLANG_FLASHINFER_WORKSPACE_SIZE",
            "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN",
            "SGLANG_MOE_PADDING",
        }
    )

    # Verified in sglang v1.0.0:
    # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:91-93
    moe_config_dir_env: str = "SGLANG_MOE_CONFIG_DIR"

    # Verified in sglang v1.0.0: sglang/srt/plugins/__init__.py:29
    plugin_entry_point_group: str = "sglang.srt.plugins"

    # Verified in sglang v1.0.0: sglang/srt/plugins/__init__.py:53 and
    # sglang/srt/environ.py:2598
    plugin_allowlist_env: str = "SGLANG_PLUGINS"

    # Verified in sglang v1.0.0:
    # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:172
    missing_config_warning: str = (
        "Using default MoE kernel config. Performance might be sub-optimal!"
    )

    # Verified in sglang v1.0.0: sglang/srt/entrypoints/http_server.py (/health route)
    health_endpoint: str = "/health"

    # Verified in sglang v1.0.0:
    # benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py:517-548
    tuner_repo: str = "sgl-project/sglang"
    tuner_repo_path: str = "benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py"

    def normalize_device_name(self, device_name: str) -> str:
        """Normalize a GPU device name identically to SGLang fused_moe lookup."""
        # Verified in sglang v1.0.0:
        # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:44
        # Note: SGLang does NOT special-case H200 device names.
        return device_name.replace(" ", "_")

    def moe_config_dtype(self, shape: ModelShape) -> str | None:
        """Map a ModelShape to SGLang's fused_moe dtype selector string."""
        # Verified in sglang v1.0.0:
        # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:349-368
        quant = (shape.quantization_method or "").lower()
        if quant in {"fp8", "fp8_w8a8"}:
            return "fp8_w8a8"
        if quant == "int8_w8a8":
            return "int8_w8a8"
        if quant in {"int8", "int8_w8a16"}:
            return "int8_w8a16"
        if quant in {"int4_w4a16", "awq", "gptq"}:
            return "int4_w4a16"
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
        """Build the SGLang fused_moe_triton config JSON filename."""
        # Verified in sglang v1.0.0:
        # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:36-52
        norm_device = self.normalize_device_name(device_name)
        dtype_selector = "" if not dtype else f",dtype={dtype}"
        if block_shape and all(block_shape):
            # SGLang keeps Python list formatting with a space: block_shape=[128, 128]
            block_shape_selector = f",block_shape=[{block_shape[0]}, {block_shape[1]}]"
        else:
            block_shape_selector = ""
        per_channel_selector = ",per_channel_quant=True" if per_channel_quant else ""
        return (
            f"E={num_experts},N={kernel_n},device_name={norm_device}"
            f"{dtype_selector}{block_shape_selector}{per_channel_selector}.json"
        )

    def moe_config_relpath(
        self,
        filename: str,
        *,
        triton_version: str | None = None,
    ) -> str:
        """Return the relative path under SGLANG_MOE_CONFIG_DIR."""
        # Verified in sglang v1.0.0:
        # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:95-102
        if triton_version:
            version_dir = f"triton_{triton_version.replace('.', '_')}"
            return f"configs/{version_dir}/{filename}"
        return f"configs/{filename}"

    def launch_command(
        self,
        model: str,
        *,
        tp_size: int,
        flags: Mapping[str, FlagValue],
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> list[str]:
        """Build the tuned `python -m sglang.launch_server` argv."""
        # Verified in sglang v1.0.0: sglang/launch_server.py
        cmd = [
            "python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--tp-size",
            str(tp_size),
            "--host",
            host,
            "--port",
            str(port),
        ]
        reserved = {"--model-path", "--tp-size", "--host", "--port"}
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
        """Build the untuned baseline `python -m sglang.launch_server` argv."""
        # Verified in sglang v1.0.0: sglang/launch_server.py
        return [
            "python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--tp-size",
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
        """Build the argv for SGLang's `tuning_fused_moe_triton.py`."""
        # Verified in sglang v1.0.0:
        # benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py:517-548
        # Note: tuning_fused_moe_triton.py writes to cwd; callers set cwd=save_dir.
        _ = (save_dir, trust_remote_code)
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
        if batch_sizes:
            cmd.append("--batch-sizes")
            cmd.extend(str(size) for size in batch_sizes)
        if per_channel_quant:
            cmd.append("--per-channel-quant")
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
        """Build the argv for `python -m sglang.benchmark.serving`."""
        # Verified in sglang v1.0.0: sglang/benchmark/serving.py:12,2333-2495
        # Note: SGLang 1.0.0 moved `sglang.bench_serving` to `sglang.benchmark.serving`.
        return [
            "python",
            "-m",
            "sglang.benchmark.serving",
            "--backend",
            "sglang",
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            model,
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
            "--output-file",
            str(result_path),
        ]

    def parse_bench_result(
        self,
        path: Path,
        *,
        concurrency: int | None = None,
    ) -> BenchMetrics:
        """Parse a `sglang.benchmark.serving` JSONL output file into BenchMetrics."""
        # Verified in sglang v1.0.0: sglang/benchmark/serving.py:1885-1916
        try:
            lines = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except OSError as exc:
            raise ExecutionError(
                message=f"Failed to read SGLang benchmark result file: {path}",
                expected="Non-empty JSONL file written by `python -m sglang.benchmark.serving`",
                found=str(exc),
                next_command="Re-run `jetwing bench <wing>` and inspect server logs.",
            ) from exc

        if not lines:
            raise ExecutionError(
                message=f"Empty SGLang benchmark result file: {path}",
                expected="At least one JSON object line",
                found="0 non-empty lines",
                next_command="Re-run `jetwing bench <wing>` and inspect server logs.",
            )

        records: list[dict[str, Any]] = []
        for idx, line in enumerate(lines, start=1):
            try:
                parsed: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExecutionError(
                    message=f"Invalid JSON on line {idx} of {path}",
                    expected="Valid JSONL output from `sglang.benchmark.serving`",
                    found=str(exc),
                    next_command="Re-run `jetwing bench <wing>` and inspect server logs.",
                ) from exc
            if not isinstance(parsed, dict):
                raise ExecutionError(
                    message=f"Unexpected JSON value on line {idx} of {path}",
                    expected="JSON object per line",
                    found=type(parsed).__name__,
                    next_command="Re-run `jetwing bench <wing>` with a supported SGLang version.",
                )
            records.append(parsed)

        selected = records[-1]
        if concurrency is not None:
            for record in reversed(records):
                rec_c = record.get(
                    "max_concurrency",
                    record.get("max_concurrent_requests", record.get("concurrency")),
                )
                if rec_c is not None and int(rec_c) == concurrency:
                    selected = record
                    break

        missing = [key for key in _REQUIRED_BENCH_KEYS if key not in selected]
        if missing:
            raise ExecutionError(
                message=f"Missing required keys in SGLang benchmark result: {path}",
                expected=", ".join(_REQUIRED_BENCH_KEYS),
                found=f"missing {', '.join(missing)}",
                next_command="Check installed SGLang version with `jetwing doctor`.",
            )

        resolved_concurrency = concurrency
        if resolved_concurrency is None:
            raw_c = selected.get(
                "max_concurrency",
                selected.get("max_concurrent_requests", selected.get("concurrency", 1)),
            )
            resolved_concurrency = round(float(raw_c)) if raw_c is not None else 1

        return BenchMetrics(
            concurrency=resolved_concurrency,
            output_throughput=float(selected["output_throughput"]),
            request_throughput=float(selected["request_throughput"]),
            ttft_p50_ms=float(selected["median_ttft_ms"]),
            ttft_p99_ms=float(selected["p99_ttft_ms"]),
            itl_p50_ms=float(selected["median_itl_ms"]),
            itl_p99_ms=float(selected["p99_itl_ms"]),
        )

    def is_deterministic_mode(
        self,
        flags: Mapping[str, FlagValue],
        env: Mapping[str, str],
    ) -> bool:
        """Return True when deterministic inference forces default MoE configs."""
        # Verified in sglang v1.0.0:
        # sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py:72,
        # sglang/srt/arg_groups/fields/exec_.py, sglang/srt/environ.py:1731
        flag_val = flags.get("--enable-deterministic-inference")
        if isinstance(flag_val, bool):
            if flag_val:
                return True
        elif isinstance(flag_val, str) and flag_val.strip().lower() in {"1", "true", "yes"}:
            return True
        raw_env = env.get("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "0").strip().lower()
        return raw_env in {"1", "true", "yes"}

    def check_version_supported(self, version: str | None) -> tuple[bool, str | None]:
        """Check whether an installed SGLang version is inside supported_versions."""
        return check_specifier_version(self.name, self.supported_versions, version)
