"""Engine protocol and shared helpers for vLLM and SGLang."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

if TYPE_CHECKING:
    from jetwing.model import ModelShape

FlagValue = str | int | float | bool


@dataclass(frozen=True)
class BenchMetrics:
    """Normalized serving benchmark metrics for a single concurrency level."""

    concurrency: int
    output_throughput: float
    request_throughput: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p99_ms: float


def format_flag_args(flag: str, value: FlagValue) -> list[str]:
    """Convert a single CLI flag name and value into argv tokens."""
    if isinstance(value, bool):
        return [flag] if value else []
    return [flag, str(value)]


def check_specifier_version(
    engine_name: str,
    supported_versions: SpecifierSet,
    version: str | None,
) -> tuple[bool, str | None]:
    """Return whether an installed engine version falls within the tested range."""
    if version is None:
        return False, f"{engine_name} is not installed"
    try:
        parsed = Version(version)
    except InvalidVersion:
        return (
            False,
            f"{engine_name} version {version!r} could not be parsed against {supported_versions}",
        )
    if parsed in supported_versions:
        return True, None
    return (
        False,
        f"{engine_name} {version} is outside tested range {supported_versions}",
    )


@runtime_checkable
class Engine(Protocol):
    """Contract encapsulating all upstream-verified facts for an inference engine."""

    name: str
    supported_versions: SpecifierSet
    flag_allowlist: frozenset[str]
    env_allowlist: frozenset[str]
    moe_config_dir_env: str
    plugin_entry_point_group: str
    plugin_allowlist_env: str
    missing_config_warning: str
    health_endpoint: str
    tuner_repo: str
    tuner_repo_path: str

    def normalize_device_name(self, device_name: str) -> str:
        """Normalize a CUDA device name into the engine's MoE config filename token."""
        ...

    def moe_config_dtype(self, shape: ModelShape) -> str | None:
        """Map a model shape to the engine's MoE config dtype selector string."""
        ...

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
        """Build the exact MoE kernel config filename expected by the engine."""
        ...

    def moe_config_relpath(
        self,
        filename: str,
        *,
        triton_version: str | None = None,
    ) -> str:
        """Return the relative path under the engine's MoE config directory env var."""
        ...

    def launch_command(
        self,
        model: str,
        *,
        tp_size: int,
        flags: Mapping[str, FlagValue],
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> list[str]:
        """Build the tuned server launch argv for this engine."""
        ...

    def baseline_launch_command(
        self,
        model: str,
        *,
        tp_size: int,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> list[str]:
        """Build the untuned baseline server launch argv for this engine."""
        ...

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
        """Build the MoE kernel tuner subprocess argv for this engine."""
        ...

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
        """Build the serving benchmark subprocess argv for this engine."""
        ...

    def parse_bench_result(
        self,
        path: Path,
        *,
        concurrency: int | None = None,
    ) -> BenchMetrics:
        """Parse a benchmark output artifact written by the engine into BenchMetrics."""
        ...

    def is_deterministic_mode(
        self,
        flags: Mapping[str, FlagValue],
        env: Mapping[str, str],
    ) -> bool:
        """Return True when engine configuration forces default MoE configs."""
        ...

    def check_version_supported(self, version: str | None) -> tuple[bool, str | None]:
        """Check whether an installed engine version is inside supported_versions."""
        ...
