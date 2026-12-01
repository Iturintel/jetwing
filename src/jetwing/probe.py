"""GPU hardware detection and installed engine/runtime version probing."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from jetwing.errors import EnvError, UserError

GpuFamily = Literal["ampere", "ada", "hopper", "blackwell"]


@dataclass(frozen=True)
class GpuInfo:
    """Detected or named NVIDIA GPU target."""

    name: str
    count: int
    memory_mib: int
    compute_cap: str
    family: GpuFamily

    @property
    def memory_gib(self) -> float:
        """Return total per-GPU memory in GiB."""
        return self.memory_mib / 1024.0


@dataclass(frozen=True)
class InstalledVersions:
    """Installed Python package versions relevant to jetwing."""

    vllm: str | None
    sglang: str | None
    torch: str | None
    triton: str | None


KNOWN_GPUS: dict[str, GpuInfo] = {
    "a100": GpuInfo(
        name="NVIDIA A100-SXM4-80GB",
        count=1,
        memory_mib=81920,
        compute_cap="8.0",
        family="ampere",
    ),
    "a100-80gb": GpuInfo(
        name="NVIDIA A100-SXM4-80GB",
        count=1,
        memory_mib=81920,
        compute_cap="8.0",
        family="ampere",
    ),
    "a100-40gb": GpuInfo(
        name="NVIDIA A100-SXM4-40GB",
        count=1,
        memory_mib=40960,
        compute_cap="8.0",
        family="ampere",
    ),
    "l4": GpuInfo(
        name="NVIDIA L4",
        count=1,
        memory_mib=23034,
        compute_cap="8.9",
        family="ada",
    ),
    "l40s": GpuInfo(
        name="NVIDIA L40S",
        count=1,
        memory_mib=46068,
        compute_cap="8.9",
        family="ada",
    ),
    "h100": GpuInfo(
        name="NVIDIA H100 80GB HBM3",
        count=1,
        memory_mib=81559,
        compute_cap="9.0",
        family="hopper",
    ),
    "h200": GpuInfo(
        name="NVIDIA H200",
        count=1,
        memory_mib=143771,
        compute_cap="9.0",
        family="hopper",
    ),
    "b200": GpuInfo(
        name="NVIDIA B200",
        count=1,
        memory_mib=183359,
        compute_cap="10.0",
        family="blackwell",
    ),
    "b300": GpuInfo(
        name="NVIDIA B300",
        count=1,
        memory_mib=275000,
        compute_cap="10.3",
        family="blackwell",
    ),
}


def compute_cap_to_family(compute_cap: str) -> GpuFamily:
    """Map an NVIDIA CUDA compute capability string (such as ``9.0``) to a GPU family."""
    raw = compute_cap.strip()
    parts = raw.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise UserError(
            "Invalid CUDA compute capability.",
            expected="A '<major>.<minor>' capability such as '8.0', '8.9', '9.0', or '10.0'",
            found=repr(compute_cap),
            next_command=(
                "Check 'nvidia-smi --query-gpu=compute_cap --format=csv,noheader' "
                "or pass --gpu <name>."
            ),
        )

    major = int(parts[0])
    minor = int(parts[1])
    if major == 8:
        return "ada" if minor == 9 else "ampere"
    if major == 9:
        return "hopper"
    if major >= 10:
        return "blackwell"

    raise UserError(
        "Unsupported GPU compute capability.",
        expected="Ampere (8.x), Ada (8.9), Hopper (9.x), or Blackwell (10.x+)",
        found=raw,
        next_command="Use a supported GPU or pass --gpu with one of: "
        + ", ".join(sorted(KNOWN_GPUS)),
    )


def _parse_nvidia_smi_output(stdout: str, count_override: int | None) -> GpuInfo:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise EnvError(
            "nvidia-smi returned no GPU entries.",
            expected="At least one CSV row of 'name, memory.total, compute_cap'",
            found="empty output",
            next_command="Pass --gpu <name> (for example, --gpu h100) to target a GPU explicitly.",
        )

    fields = [part.strip() for part in lines[0].split(",")]
    if len(fields) != 3:
        raise EnvError(
            "Could not parse nvidia-smi output.",
            expected="Three comma-separated fields: name, memory.total, compute_cap",
            found=lines[0],
            next_command=(
                "Run 'nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader' "
                "or pass --gpu <name>."
            ),
        )

    name, memory_raw, compute_cap = fields
    memory_token = memory_raw.split()[0] if memory_raw.split() else ""
    try:
        memory_mib = int(float(memory_token))
    except ValueError as exc:
        raise EnvError(
            "Could not parse GPU memory from nvidia-smi output.",
            expected="An integer MiB value such as '81559 MiB'",
            found=memory_raw,
            next_command="Pass --gpu <name> to bypass local nvidia-smi probing.",
        ) from exc

    family = compute_cap_to_family(compute_cap)
    gpu_count = count_override if count_override is not None else len(lines)
    return GpuInfo(
        name=name,
        count=gpu_count,
        memory_mib=memory_mib,
        compute_cap=compute_cap,
        family=family,
    )


def detect_gpu(gpu: str = "auto", count_override: int | None = None) -> GpuInfo:
    """Resolve GPU metadata from local ``nvidia-smi`` or the built-in ``KNOWN_GPUS`` table."""
    if count_override is not None and count_override < 1:
        raise UserError(
            "GPU count override must be a positive integer.",
            expected="count_override >= 1",
            found=str(count_override),
            next_command="Pass a positive integer for --tp.",
        )

    key = gpu.strip().lower()
    if key != "auto":
        known = KNOWN_GPUS.get(key)
        if known is None:
            known_names = ", ".join(sorted(KNOWN_GPUS))
            raise UserError(
                f"Unknown GPU preset '{gpu}'.",
                expected=f"One of: auto, {known_names}",
                found=gpu,
                next_command=f"Re-run with --gpu set to one of: {known_names}",
            )
        return replace(known, count=count_override if count_override is not None else known.count)

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap",
        "--format=csv,noheader",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise EnvError(
            "nvidia-smi not found on PATH.",
            expected="NVIDIA drivers and nvidia-smi available when --gpu auto is used",
            found="nvidia-smi executable missing",
            next_command=(
                "Pass --gpu <name> (for example, --gpu h100) to generate a wing "
                "without a local GPU."
            ),
        ) from exc

    if completed.returncode != 0:
        stderr = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise EnvError(
            "nvidia-smi failed while probing local GPUs.",
            expected="nvidia-smi exit code 0",
            found=stderr,
            next_command="Verify NVIDIA drivers or pass --gpu <name> (for example, --gpu h100).",
        )

    return _parse_nvidia_smi_output(completed.stdout, count_override)


def _installed_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def detect_versions() -> InstalledVersions:
    """Return installed versions for vllm, sglang, torch, and triton (or None when absent)."""
    return InstalledVersions(
        vllm=_installed_version("vllm"),
        sglang=_installed_version("sglang"),
        torch=_installed_version("torch"),
        triton=_installed_version("triton"),
    )


__all__ = [
    "KNOWN_GPUS",
    "GpuFamily",
    "GpuInfo",
    "InstalledVersions",
    "compute_cap_to_family",
    "detect_gpu",
    "detect_versions",
]
