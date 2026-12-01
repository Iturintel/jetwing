"""MoE Triton kernel tuning driver for vLLM and SGLang wings."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from jetwing.engines import Engine, get_engine
from jetwing.errors import EnvError, ExecutionError, UserError
from jetwing.probe import InstalledVersions, detect_versions
from jetwing.wing import load_wing, update_wing_tuner_metadata

_DEFAULT_BATCH_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "jetwing"})
    try:
        with urllib.request.urlopen(request, timeout=30.0) as response:
            raw: bytes = response.read()
            return raw
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ExecutionError(
            message=f"Failed to fetch upstream tuner script from {url}.",
            expected="HTTP 200 response with tuner Python source",
            found=str(exc),
            next_command=(
                "Check network connectivity and that the installed engine tag exists upstream."
            ),
        ) from exc


def _engine_version(versions: InstalledVersions, engine_name: str) -> str | None:
    if engine_name == "vllm":
        return versions.vllm
    if engine_name == "sglang":
        return versions.sglang
    return None


def _normalize_tag_version(version: str) -> str:
    """Strip PEP 440 local version suffix (e.g. +cu124) when forming upstream git tags."""
    base = version.split("+", 1)[0]
    return base[1:] if base.startswith("v") else base


def _find_package_root(package_name: str) -> Path | None:
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        return None
    if spec.submodule_search_locations:
        for location in spec.submodule_search_locations:
            return Path(location)
    if spec.origin is not None:
        return Path(spec.origin).parent
    return None


def _find_installed_vllm_tuner() -> Path | None:
    pkg_root = _find_package_root("vllm")
    if pkg_root is None:
        return None
    candidates = (
        pkg_root / "benchmarks" / "kernels" / "benchmark_moe.py",
        pkg_root.parent / "benchmarks" / "kernels" / "benchmark_moe.py",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _copy_sglang_bundled_configs(wing_dir: Path) -> Path:
    """Copy installed SGLang's bundled Triton MoE config tree into wing_dir/moe_configs/configs/."""
    dest_configs = wing_dir / "moe_configs" / "configs"
    dest_configs.mkdir(parents=True, exist_ok=True)
    pkg_root = _find_package_root("sglang")
    if pkg_root is None:
        return dest_configs

    bundled_root = pkg_root / "srt" / "layers" / "moe" / "moe_runner" / "triton_utils" / "configs"
    if not bundled_root.is_dir():
        return dest_configs

    for child in sorted(bundled_root.iterdir()):
        if child.is_dir() and child.name.startswith("triton_"):
            shutil.copytree(child, dest_configs / child.name, dirs_exist_ok=True)
    return dest_configs


def _resolve_tuner_script(
    engine: Engine,
    version: str,
    wing_dir: Path,
) -> tuple[Path, str | None, str | None]:
    """Locate an installed tuner script or fetch it at the exact upstream release tag."""
    if engine.name == "vllm":
        local_script = _find_installed_vllm_tuner()
        if local_script is not None:
            return local_script, None, None

    tag_version = _normalize_tag_version(version)
    url = f"https://raw.githubusercontent.com/{engine.tuner_repo}/v{tag_version}/{engine.tuner_repo_path}"
    cache_dir = wing_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    script_name = Path(engine.tuner_repo_path).name
    script_path = cache_dir / script_name

    data = _download_bytes(url)
    digest = _sha256_bytes(data)
    script_path.write_bytes(data)

    # SGLang's tuning_fused_moe_triton.py imports sibling common_utils.py from its directory.
    if engine.name == "sglang" and b"from common_utils import" in data:
        sibling_rel = str(Path(engine.tuner_repo_path).parent / "common_utils.py")
        sibling_url = (
            f"https://raw.githubusercontent.com/{engine.tuner_repo}/v{tag_version}/{sibling_rel}"
        )
        sibling_path = cache_dir / "common_utils.py"
        if not sibling_path.exists():
            sibling_path.write_bytes(_download_bytes(sibling_url))

    return script_path, url, digest


def tune_wing(
    wing_dir: Path,
    *,
    batch_sizes: list[int] | None = None,
    trust_remote_code: bool = False,
) -> list[Path]:
    """Run the installed engine's MoE kernel tuner and place tuned JSON configs into the wing."""
    wing = load_wing(wing_dir)
    if wing.model_kind != "moe":
        raise UserError(
            message=f"Model `{wing.model_id}` is a dense model and has no MoE kernels to tune.",
            expected="An MoE model wing (model.kind == 'moe')",
            found=f"model.kind == '{wing.model_kind}'",
            next_command=f"Skip `jetwing tune` and run `jetwing bench {wing_dir}` directly.",
        )

    engine = get_engine(wing.engine)
    effective_env = dict(os.environ) | dict(wing.env)
    if engine.is_deterministic_mode(wing.flags, effective_env):
        raise UserError(
            message=(
                f"Refusing to tune `{wing_dir}`: deterministic / batch-invariant mode is active, "
                f"and `{engine.name}` ignores tuned MoE kernel configs in that mode."
            ),
            expected="Deterministic / batch-invariant mode disabled when tuning MoE kernels",
            found="Deterministic mode flag or environment variable is enabled",
            next_command=(
                "Disable batch-invariant / deterministic mode, regenerate the wing, "
                "then re-run `jetwing tune`."
            ),
        )

    versions = detect_versions()
    installed_version = _engine_version(versions, engine.name)
    if installed_version is None:
        raise EnvError(
            message=f"Target engine `{engine.name}` is not installed in this Python environment.",
            expected=f"`{engine.name}` installed in the active environment",
            found=f"`{engine.name}` not found via importlib.metadata",
            next_command=f"Install `{engine.name}`, then run `jetwing tune {wing_dir}`.",
        )

    sizes = list(batch_sizes) if batch_sizes is not None else list(_DEFAULT_BATCH_SIZES)
    if not sizes or any(size < 1 for size in sizes):
        raise UserError(
            message="Batch sizes must be positive integers.",
            expected="One or more positive integers for --batch-sizes",
            found=repr(sizes),
            next_command="Pass positive integers, e.g. --batch-sizes 1,8,32,64",
        )

    script_path, fetched_url, fetched_sha256 = _resolve_tuner_script(
        engine, installed_version, wing_dir
    )
    if fetched_url is not None and fetched_sha256 is not None:
        update_wing_tuner_metadata(wing_dir, fetched_url, fetched_sha256)

    moe_configs_root = wing_dir / "moe_configs"
    moe_configs_root.mkdir(parents=True, exist_ok=True)

    run_cwd: Path
    save_dir: Path
    run_env = dict(os.environ)

    if engine.name == "sglang":
        if versions.triton is None:
            raise EnvError(
                message=(
                    "Triton is not installed; SGLang MoE tuning requires a Triton version "
                    "directory."
                ),
                expected="`triton` installed in the active environment",
                found="`triton` not found via importlib.metadata",
                next_command=(
                    "Install SGLang with Triton in the active environment, "
                    "then re-run `jetwing tune`."
                ),
            )
        configs_root = _copy_sglang_bundled_configs(wing_dir)
        triton_dir = configs_root / f"triton_{versions.triton.replace('.', '_')}"
        triton_dir.mkdir(parents=True, exist_ok=True)
        run_cwd = triton_dir
        save_dir = triton_dir
        existing_pythonpath = run_env.get("PYTHONPATH", "")
        cache_str = str(script_path.parent)
        run_env["PYTHONPATH"] = (
            f"{cache_str}:{existing_pythonpath}" if existing_pythonpath else cache_str
        )
    else:
        run_cwd = wing_dir
        save_dir = moe_configs_root

    before_files = set(save_dir.glob("*.json"))
    tuner_cmd = engine.tuner_command(
        script_path=script_path,
        model=wing.model_id,
        tp_size=wing.tp_size,
        dtype=wing.moe_config_dtype,
        save_dir=save_dir,
        batch_sizes=sizes,
        trust_remote_code=trust_remote_code,
    )

    try:
        proc = subprocess.run(
            tuner_cmd,
            cwd=str(run_cwd),
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ExecutionError(
            message=f"Failed to execute `{engine.name}` tuner command.",
            expected=f"Exit code 0 from: {shlex.join(tuner_cmd)}",
            found=str(exc),
            next_command="Verify Python and engine dependencies are available on PATH.",
        ) from exc

    if proc.returncode != 0:
        raise ExecutionError(
            message=f"MoE kernel tuner exited with status {proc.returncode}.",
            expected=f"Exit code 0 from: {shlex.join(tuner_cmd)}",
            found=proc.stderr.strip() or proc.stdout.strip() or "(no output)",
            next_command="Review GPU memory and tuner output above, then retry `jetwing tune`.",
        )

    expected_paths: list[Path] = []
    for filename in wing.expected_moe_files:
        candidate = save_dir / Path(filename).name
        if candidate.is_file():
            expected_paths.append(candidate)

    if expected_paths:
        return sorted(expected_paths)

    after_files = set(save_dir.glob("*.json"))
    new_files = sorted(after_files - before_files)
    if new_files:
        return new_files

    raise ExecutionError(
        message="MoE kernel tuner completed without writing an expected JSON config file.",
        expected=f"Tuned JSON config inside {save_dir}",
        found="No new JSON config files written",
        next_command="Inspect the tuner script output and verify model/GPU compatibility.",
    )
