"""Benchmark runner for jetwing wings and clean baselines."""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from jetwing.engines import BenchMetrics, Engine, get_engine
from jetwing.errors import EnvError, ExecutionError, UserError
from jetwing.probe import InstalledVersions, detect_versions
from jetwing.report import write_report
from jetwing.wing import load_wing


@dataclass(frozen=True)
class BenchRunResult:
    """Complete result of benchmarking a wing (and optional baseline)."""

    engine: str
    model: str
    gpu_name: str
    tp_size: int
    versions: InstalledVersions
    wing_command: str
    baseline_command: str | None
    wing_metrics: list[BenchMetrics]
    baseline_metrics: list[BenchMetrics] | None
    baseline_missing_moe_warning: bool
    wing_missing_moe_warning: bool
    timestamp_utc: str
    hostname: str


def _poll_health(
    url: str,
    *,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float,
    poll_interval_s: float = 1.0,
) -> None:
    """Wait until the inference server returns HTTP 200 on its health endpoint."""
    deadline = time.monotonic() + timeout_s
    while True:
        exit_code = proc.poll()
        if exit_code is not None:
            tail = _read_log_tail(log_path)
            raise ExecutionError(
                message=f"Inference server exited before becoming healthy (exit code {exit_code}).",
                expected=f"HTTP 200 from {url}",
                found=f"Process exited with code {exit_code}. Log tail:\n{tail}",
                next_command="Inspect the server flags and GPU memory, then retry jetwing bench.",
            )
        with (
            contextlib.suppress(urllib.error.URLError, TimeoutError, OSError),
            urllib.request.urlopen(url, timeout=5.0) as response,
        ):
            if response.status == 200:
                return

        if time.monotonic() >= deadline:
            tail = _read_log_tail(log_path)
            raise ExecutionError(
                message=f"Inference server did not become healthy within {timeout_s:.0f}s.",
                expected=f"HTTP 200 from {url} within {timeout_s:.0f}s",
                found=f"Timed out waiting for server startup. Log tail:\n{tail}",
                next_command="Verify GPU availability and model download, or increase timeout.",
            )
        time.sleep(poll_interval_s)


def _read_log_tail(log_path: Path, max_lines: int = 20) -> str:
    if not log_path.exists():
        return "(no server log output)"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return "(empty server log)"
    return "\n".join(lines[-max_lines:])


def _stop_process(proc: subprocess.Popen[str], *, terminate_timeout_s: float = 15.0) -> None:
    """Stop a spawned server process cleanly with SIGTERM then SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()

    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=terminate_timeout_s)
        return

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10.0)


def _wait_for_gpu_memory_free(
    *,
    timeout_s: float = 30.0,
    max_used_mib: int = 1024,
    poll_interval_s: float = 1.0,
) -> None:
    """Wait until nvidia-smi reports low GPU memory usage after stopping a server."""
    if shutil.which("nvidia-smi") is None:
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return
        usages: list[int] = []
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                usages.append(int(float(stripped)))
            except ValueError:
                return
        if not usages or all(used <= max_used_mib for used in usages):
            return
        time.sleep(poll_interval_s)


def _clean_baseline_env(engine: Engine) -> dict[str, str]:
    """Return a clean environment stripped of wing-specific engine variables."""
    env = dict(os.environ)
    keys_to_drop = set(engine.env_allowlist) | {
        engine.moe_config_dir_env,
        engine.plugin_allowlist_env,
    }
    for key in keys_to_drop:
        env.pop(key, None)
    return env


def _engine_version_for(versions: InstalledVersions, engine_name: str) -> str | None:
    if engine_name == "vllm":
        return versions.vllm
    if engine_name == "sglang":
        return versions.sglang
    return None


def _run_suite(
    *,
    engine: Engine,
    server_cmd: list[str],
    server_env: dict[str, str],
    model_id: str,
    concurrencies: Sequence[int],
    num_prompts: int,
    input_len: int,
    output_len: int,
    host: str,
    port: int,
    startup_timeout_s: float,
    label: str,
) -> tuple[list[BenchMetrics], bool]:
    """Start server, run benchmark sweeps across concurrencies, and stop server."""
    health_url = f"http://{host}:{port}{engine.health_endpoint}"
    metrics: list[BenchMetrics] = []

    with tempfile.TemporaryDirectory(prefix=f"jetwing-bench-{label}-") as tmp:
        tmp_dir = Path(tmp)
        log_path = tmp_dir / "server.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            try:
                proc = subprocess.Popen(
                    server_cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=server_env,
                    start_new_session=True,
                )
            except OSError as exc:
                raise ExecutionError(
                    message=f"Failed to start {label} server process.",
                    expected=f"Executable command: {shlex.join(server_cmd)}",
                    found=str(exc),
                    next_command=f"Verify `{engine.name}` is installed and on PATH.",
                ) from exc

            try:
                _poll_health(
                    health_url,
                    proc=proc,
                    log_path=log_path,
                    timeout_s=startup_timeout_s,
                )
                for concurrency in concurrencies:
                    result_path = tmp_dir / f"bench_c{concurrency}.json"
                    bench_cmd = engine.bench_command(
                        model=model_id,
                        host=host,
                        port=port,
                        concurrency=concurrency,
                        num_prompts=num_prompts,
                        input_len=input_len,
                        output_len=output_len,
                        result_path=result_path,
                    )
                    bench_proc = subprocess.run(
                        bench_cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if bench_proc.returncode != 0:
                        raise ExecutionError(
                            message=(
                                f"Benchmark command failed at concurrency {concurrency} "
                                f"for {label} run (exit code {bench_proc.returncode})."
                            ),
                            expected=f"Exit code 0 from: {shlex.join(bench_cmd)}",
                            found=bench_proc.stderr.strip()
                            or bench_proc.stdout.strip()
                            or "(no output)",
                            next_command=(
                                "Check the server log and benchmark tool installation, then retry."
                            ),
                        )
                    parsed = engine.parse_bench_result(result_path, concurrency=concurrency)
                    metrics.append(parsed)
            finally:
                _stop_process(proc)
                _wait_for_gpu_memory_free()

        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        missing_warning = engine.missing_config_warning in log_text

    return metrics, missing_warning


def run_bench(
    wing_dir: Path,
    *,
    baseline: bool = False,
    concurrencies: Sequence[int] = (1, 8, 32, 64),
    num_prompts: int = 100,
    input_len: int = 512,
    output_len: int = 256,
    host: str = "127.0.0.1",
    port: int = 8000,
    startup_timeout_s: float = 300.0,
) -> BenchRunResult:
    """Benchmark a generated wing (and optionally a clean engine baseline) and write REPORT.md."""
    if not concurrencies or any(c < 1 for c in concurrencies):
        raise UserError(
            message="Invalid concurrency list.",
            expected="One or more positive integers for --concurrency",
            found=repr(list(concurrencies)),
            next_command="Pass positive integers, e.g. --concurrency 1,8,32,64",
        )
    if num_prompts < 1 or input_len < 1 or output_len < 1:
        raise UserError(
            message="Benchmark prompt and length parameters must be positive.",
            expected="num_prompts >= 1, input_len >= 1, output_len >= 1",
            found=f"num_prompts={num_prompts}, input_len={input_len}, output_len={output_len}",
            next_command="Pass positive values for --num-prompts, --input-len, and --output-len.",
        )
    if port < 1 or port > 65535:
        raise UserError(
            message="Port number out of range.",
            expected="1 <= port <= 65535",
            found=str(port),
            next_command="Pass a valid TCP port via --port.",
        )

    wing = load_wing(wing_dir)
    launch_script = wing_dir / "launch.sh"
    if not launch_script.is_file():
        raise UserError(
            message=f"Wing launch script not found: {launch_script}",
            expected=f"Executable launch.sh inside {wing_dir}",
            found="launch.sh is missing",
            next_command=f"Regenerate the wing with `jetwing gen` into {wing_dir}.",
        )

    engine = get_engine(wing.engine)
    versions = detect_versions()
    installed_engine_version = _engine_version_for(versions, engine.name)
    if installed_engine_version is None:
        raise EnvError(
            message=f"Target engine `{engine.name}` is not installed in this Python environment.",
            expected=f"`{engine.name}` package installed",
            found=f"`{engine.name}` not found via importlib.metadata",
            next_command=(
                f"Install `{engine.name}` in the active environment, then re-run `jetwing bench`."
            ),
        )

    wing_cmd = ["sh", str(launch_script)]
    wing_env = dict(os.environ)
    wing_env["HOST"] = host
    wing_env["PORT"] = str(port)
    wing_metrics, wing_missing_warning = _run_suite(
        engine=engine,
        server_cmd=wing_cmd,
        server_env=wing_env,
        model_id=wing.model_id,
        concurrencies=concurrencies,
        num_prompts=num_prompts,
        input_len=input_len,
        output_len=output_len,
        host=host,
        port=port,
        startup_timeout_s=startup_timeout_s,
        label="wing",
    )

    baseline_cmd_str: str | None = None
    baseline_metrics: list[BenchMetrics] | None = None
    baseline_missing_warning = False
    if baseline:
        baseline_cmd = engine.baseline_launch_command(
            model=wing.model_id,
            tp_size=wing.tp_size,
            host=host,
            port=port,
        )
        baseline_cmd_str = shlex.join(baseline_cmd)
        baseline_metrics, baseline_missing_warning = _run_suite(
            engine=engine,
            server_cmd=baseline_cmd,
            server_env=_clean_baseline_env(engine),
            model_id=wing.model_id,
            concurrencies=concurrencies,
            num_prompts=num_prompts,
            input_len=input_len,
            output_len=output_len,
            host=host,
            port=port,
            startup_timeout_s=startup_timeout_s,
            label="baseline",
        )

    result = BenchRunResult(
        engine=engine.name,
        model=wing.model_id,
        gpu_name=wing.gpu_name,
        tp_size=wing.tp_size,
        versions=versions,
        wing_command=shlex.join(wing_cmd),
        baseline_command=baseline_cmd_str,
        wing_metrics=wing_metrics,
        baseline_metrics=baseline_metrics,
        baseline_missing_moe_warning=baseline_missing_warning,
        wing_missing_moe_warning=wing_missing_warning,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        hostname=socket.gethostname(),
    )
    write_report(wing_dir, result)
    return result
