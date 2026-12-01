"""Unit tests for benchmark output parsing, bench runner, and MoE kernel tuner."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from jetwing import bench as bench_mod
from jetwing import tune as tune_mod
from jetwing.engines import BenchMetrics, SglangEngine, VllmEngine
from jetwing.errors import EnvError, ExecutionError, UserError
from jetwing.probe import InstalledVersions
from jetwing.wing import generate_wing, load_wing

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
UPSTREAM_DIR = FIXTURES_DIR / "upstream"
CONFIGS_DIR = FIXTURES_DIR / "configs"


def test_parse_vllm_upstream_fixture() -> None:
    engine = VllmEngine()
    fixture = UPSTREAM_DIR / "vllm_bench_serve_result.json"

    metrics = engine.parse_bench_result(fixture)
    assert metrics == BenchMetrics(
        concurrency=16,
        output_throughput=889.468,
        request_throughput=3.4745,
        ttft_p50_ms=58.1,
        ttft_p99_ms=94.7,
        itl_p50_ms=16.1,
        itl_p99_ms=24.3,
    )

    override = engine.parse_bench_result(fixture, concurrency=32)
    assert override.concurrency == 32


def test_parse_sglang_upstream_fixture() -> None:
    engine = SglangEngine()
    fixture = UPSTREAM_DIR / "sglang_bench_serving_result.jsonl"

    c8 = engine.parse_bench_result(fixture, concurrency=8)
    assert c8.concurrency == 8
    assert c8.output_throughput == pytest.approx(1149.7544)
    assert c8.request_throughput == pytest.approx(4.4912)
    assert c8.ttft_p50_ms == pytest.approx(41.8)
    assert c8.ttft_p99_ms == pytest.approx(67.3)
    assert c8.itl_p50_ms == pytest.approx(6.41)
    assert c8.itl_p99_ms == pytest.approx(9.65)

    c32 = engine.parse_bench_result(fixture, concurrency=32)
    assert c32.concurrency == 32
    assert c32.output_throughput == pytest.approx(2089.7959)
    assert c32.request_throughput == pytest.approx(8.1633)
    assert c32.ttft_p50_ms == pytest.approx(92.4)
    assert c32.ttft_p99_ms == pytest.approx(154.8)
    assert c32.itl_p50_ms == pytest.approx(13.2)
    assert c32.itl_p99_ms == pytest.approx(21.6)


def test_tune_refuses_dense_model(tmp_path: Path) -> None:
    wing_dir = tmp_path / "llama-dense"
    generate_wing(
        str(CONFIGS_DIR / "llama3_1_8b.json"),
        engine_name="vllm",
        gpu="a100",
        out_dir=wing_dir,
    )
    with pytest.raises(UserError, match="dense model"):
        tune_mod.tune_wing(wing_dir)


def test_tune_refuses_deterministic_mode_vllm_and_sglang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vllm_wing = tmp_path / "vllm-det"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=vllm_wing,
    )
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with pytest.raises(UserError, match="deterministic / batch-invariant"):
        tune_mod.tune_wing(vllm_wing)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)

    sglang_wing = tmp_path / "sglang-det"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="sglang",
        gpu="h100",
        out_dir=sglang_wing,
        overrides={"--enable-deterministic-inference": "true"},
    )
    with pytest.raises(UserError, match="deterministic / batch-invariant"):
        tune_mod.tune_wing(sglang_wing)


def test_tune_requires_installed_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wing_dir = tmp_path / "vllm-missing"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )
    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang=None, torch=None, triton=None),
    )
    with pytest.raises(EnvError, match="not installed"):
        tune_mod.tune_wing(wing_dir)


def test_tune_vllm_fetches_caches_records_sha256_and_places_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wing_dir = tmp_path / "vllm-qwen"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )
    loaded = load_wing(wing_dir)
    expected_name = Path(loaded.expected_moe_files[0]).name

    script_bytes = b"# vllm benchmark_moe.py test fixture\nprint('ok')\n"
    expected_sha = hashlib.sha256(script_bytes).hexdigest()
    fetched_urls: list[str] = []

    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )
    monkeypatch.setattr(tune_mod, "_find_installed_vllm_tuner", lambda: None)

    def fake_download(url: str) -> bytes:
        fetched_urls.append(url)
        return script_bytes

    monkeypatch.setattr(tune_mod, "_download_bytes", fake_download)

    seen_cmd: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        save_dir_idx = cmd.index("--save-dir") + 1
        out_file = Path(cmd[save_dir_idx]) / expected_name
        out_file.write_text('{"1": {"BLOCK_SIZE_M": 16}}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="tuned", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    paths = tune_mod.tune_wing(wing_dir, batch_sizes=[1, 8, 32], trust_remote_code=True)

    assert fetched_urls == [
        "https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/benchmarks/kernels/benchmark_moe.py"
    ]
    cached = wing_dir / ".cache" / "benchmark_moe.py"
    assert cached.read_bytes() == script_bytes
    assert paths == [wing_dir / "moe_configs" / expected_name]
    assert "--trust-remote-code" in seen_cmd
    assert "--batch-size" in seen_cmd

    wing_toml_text = (wing_dir / "wing.toml").read_text(encoding="utf-8")
    assert fetched_urls[0] in wing_toml_text
    assert expected_sha in wing_toml_text


def test_tune_sglang_copies_bundled_tree_and_overlays_tuned_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wing_dir = tmp_path / "sglang-qwen"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="sglang",
        gpu="h100",
        out_dir=wing_dir,
    )
    loaded = load_wing(wing_dir)
    expected_name = Path(loaded.expected_moe_files[0]).name

    # Build a fake installed sglang package with bundled Triton MoE configs
    fake_sglang_root = tmp_path / "fake_site" / "sglang"
    bundled_dir = (
        fake_sglang_root
        / "srt"
        / "layers"
        / "moe"
        / "moe_runner"
        / "triton_utils"
        / "configs"
        / "triton_3_2_0"
    )
    bundled_dir.mkdir(parents=True)
    (bundled_dir / "E=8,N=14336,device_name=NVIDIA_H100_80GB_HBM3.json").write_text(
        '{"1": {"BLOCK_SIZE_M": 32}}',
        encoding="utf-8",
    )

    fake_spec = importlib.machinery.ModuleSpec(name="sglang", loader=None, is_package=True)
    fake_spec.submodule_search_locations = [str(fake_sglang_root)]
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: fake_spec if name == "sglang" else None
    )

    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang="1.0.0", torch="2.6.0", triton="3.2.0"),
    )

    tuner_bytes = b"from common_utils import save_configs\n# sglang tuner\n"
    common_bytes = b"def save_configs(*a, **k): pass\n"
    expected_sha = hashlib.sha256(tuner_bytes).hexdigest()
    fetched: list[str] = []

    def fake_download(url: str) -> bytes:
        fetched.append(url)
        if url.endswith("common_utils.py"):
            return common_bytes
        return tuner_bytes

    monkeypatch.setattr(tune_mod, "_download_bytes", fake_download)

    seen_cwd: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cwd = Path(kwargs["cwd"])
        seen_cwd.append(str(cwd))
        (cwd / expected_name).write_text('{"1": {"BLOCK_SIZE_M": 64}}', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    paths = tune_mod.tune_wing(wing_dir, batch_sizes=[1, 8])

    expected_triton_dir = wing_dir / "moe_configs" / "configs" / "triton_3_2_0"
    assert seen_cwd == [str(expected_triton_dir)]
    assert paths == [expected_triton_dir / expected_name]
    # Bundled sibling config must have been preserved when overlaying tuned config!
    assert (expected_triton_dir / "E=8,N=14336,device_name=NVIDIA_H100_80GB_HBM3.json").is_file()
    assert (wing_dir / ".cache" / "common_utils.py").read_bytes() == common_bytes
    assert fetched[0].endswith(
        "/v1.0.0/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py"
    )
    assert expected_sha in (wing_dir / "wing.toml").read_text(encoding="utf-8")


def test_tune_subprocess_failure_raises_execution_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wing_dir = tmp_path / "vllm-fail"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )
    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )
    monkeypatch.setattr(tune_mod, "_find_installed_vllm_tuner", lambda: None)
    monkeypatch.setattr(tune_mod, "_download_bytes", lambda _url: b"# tuner\n")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="CUDA OOM"),
    )

    with pytest.raises(ExecutionError, match="exited with status 1"):
        tune_mod.tune_wing(wing_dir, batch_sizes=[1])


class _FakeHttpResponse:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeServerProc:
    def __init__(self, *, exit_immediately: int | None = None) -> None:
        self.pid = 999999
        self._code = exit_immediately

    def poll(self) -> int | None:
        return self._code

    def terminate(self) -> None:
        self._code = 0

    def kill(self) -> None:
        self._code = -9

    def wait(self, timeout: float | None = None) -> int:
        _ = timeout
        if self._code is None:
            self._code = 0
        return self._code


def test_run_bench_with_baseline_writes_report_and_detects_moe_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wing_dir = tmp_path / "bench-wing"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", "/stale/path")
    monkeypatch.setattr(
        bench_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )
    monkeypatch.setattr(bench_mod, "_wait_for_gpu_memory_free", lambda **_kw: None)
    monkeypatch.setattr(urllib.request, "urlopen", lambda _url, timeout=5.0: _FakeHttpResponse(200))

    launched_envs: list[dict[str, str]] = []
    call_idx = 0

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeServerProc:
        nonlocal call_idx
        call_idx += 1
        launched_envs.append(dict(kwargs["env"]))
        log_file: io.TextIOWrapper = kwargs["stdout"]
        if call_idx == 2:
            # Baseline server logs the missing MoE config warning
            log_file.write("Using default MoE config. Performance might be sub-optimal!\n")
            log_file.flush()
        else:
            log_file.write("Server ready.\n")
            log_file.flush()
        return _FakeServerProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    fixture_payload = json.loads(
        (UPSTREAM_DIR / "vllm_bench_serve_result.json").read_text(encoding="utf-8")
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        result_dir = Path(cmd[cmd.index("--result-dir") + 1])
        result_name = cmd[cmd.index("--result-filename") + 1]
        conc = int(cmd[cmd.index("--max-concurrency") + 1])
        data = dict(fixture_payload)
        data["max_concurrency"] = conc
        # Wing (call_idx==1) faster than baseline (call_idx==2)
        data["output_throughput"] = 1000.0 if call_idx == 1 else 800.0
        (result_dir / result_name).write_text(json.dumps(data), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = bench_mod.run_bench(
        wing_dir,
        baseline=True,
        concurrencies=(1, 8),
        num_prompts=16,
        input_len=128,
        output_len=64,
        startup_timeout_s=5.0,
    )

    assert len(launched_envs) == 2
    assert "VLLM_TUNED_CONFIG_FOLDER" not in launched_envs[1]
    assert result.wing_missing_moe_warning is False
    assert result.baseline_missing_moe_warning is True
    assert len(result.wing_metrics) == 2
    assert result.baseline_metrics is not None
    assert len(result.baseline_metrics) == 2
    assert (wing_dir / "REPORT.md").is_file()
    report_text = (wing_dir / "REPORT.md").read_text(encoding="utf-8")
    assert "+25.00%" in report_text


def test_run_bench_validation_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wing_dir = tmp_path / "bench-err"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )

    with pytest.raises(UserError, match="concurrency"):
        bench_mod.run_bench(wing_dir, concurrencies=())

    with pytest.raises(UserError, match="positive"):
        bench_mod.run_bench(wing_dir, num_prompts=0)

    with pytest.raises(UserError, match="Port"):
        bench_mod.run_bench(wing_dir, port=70000)

    monkeypatch.setattr(
        bench_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang=None, torch=None, triton=None),
    )
    with pytest.raises(EnvError, match="not installed"):
        bench_mod.run_bench(wing_dir)

    monkeypatch.setattr(
        bench_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )
    monkeypatch.setattr(bench_mod, "_wait_for_gpu_memory_free", lambda **_kw: None)
    monkeypatch.setattr(
        subprocess, "Popen", lambda cmd, **kwargs: _FakeServerProc(exit_immediately=2)
    )
    with pytest.raises(ExecutionError, match="exited before becoming healthy"):
        bench_mod.run_bench(wing_dir, concurrencies=(1,), startup_timeout_s=2.0)


def test_tune_extra_branches_local_vllm_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _download_bytes failure raises ExecutionError
    def fail_urlopen(_req: Any, timeout: float = 30.0) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    with pytest.raises(ExecutionError, match="Failed to fetch upstream tuner"):
        tune_mod._download_bytes("https://example.invalid/tuner.py")

    # Local installed vLLM tuner discovery via find_spec
    fake_vllm = tmp_path / "site" / "vllm"
    local_tuner = fake_vllm / "benchmarks" / "kernels" / "benchmark_moe.py"
    local_tuner.parent.mkdir(parents=True)
    local_tuner.write_text("# local vllm tuner\n", encoding="utf-8")
    vllm_spec = importlib.machinery.ModuleSpec(name="vllm", loader=None, is_package=True)
    vllm_spec.submodule_search_locations = [str(fake_vllm)]
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: vllm_spec if name == "vllm" else None
    )
    assert tune_mod._find_installed_vllm_tuner() == local_tuner

    # Run tune_wing using local vLLM tuner; also cover tuner exiting 0 with no JSON
    wing_dir = tmp_path / "vllm-local"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        out_dir=wing_dir,
    )
    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )

    with pytest.raises(UserError, match="positive integers"):
        tune_mod.tune_wing(wing_dir, batch_sizes=[])

    # OSError from subprocess.run raises ExecutionError
    def raise_oserror(cmd: list[str], **kwargs: Any) -> Any:
        raise OSError("exec failed")

    monkeypatch.setattr(subprocess, "run", raise_oserror)
    with pytest.raises(ExecutionError, match="Failed to execute"):
        tune_mod.tune_wing(wing_dir, batch_sizes=[1])

    # Subprocess exits 0 without writing any JSON file -> ExecutionError
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    with pytest.raises(ExecutionError, match="without writing an expected JSON"):
        tune_mod.tune_wing(wing_dir, batch_sizes=[1])

    # SGLang missing triton -> EnvError
    sglang_wing = tmp_path / "sglang-notriton"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="sglang",
        gpu="h100",
        out_dir=sglang_wing,
    )
    monkeypatch.setattr(
        tune_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang="1.0.0", torch="2.6.0", triton=None),
    )
    monkeypatch.setattr(tune_mod, "_download_bytes", lambda _url: b"# sglang\n")
    with pytest.raises(EnvError, match="Triton is not installed"):
        tune_mod.tune_wing(sglang_wing, batch_sizes=[1])


def test_bench_extra_helpers_timeout_sigkill_gpu_wait_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _read_log_tail on missing and empty log
    missing = tmp_path / "missing.log"
    assert "no server log" in bench_mod._read_log_tail(missing)
    empty = tmp_path / "empty.log"
    empty.write_text("", encoding="utf-8")
    assert "empty server log" in bench_mod._read_log_tail(empty)

    # _poll_health timeout after URLError
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _url, timeout=5.0: (_ for _ in ()).throw(urllib.error.URLError("refused")),
    )
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with pytest.raises(ExecutionError, match="did not become healthy"):
        bench_mod._poll_health(
            "http://127.0.0.1:8000/health",
            proc=_FakeServerProc(),  # type: ignore[arg-type]
            log_path=empty,
            timeout_s=0.0,
            poll_interval_s=0.0,
        )

    # _stop_process SIGTERM timeout -> SIGKILL fallback
    class _StubbornProc:
        pid = 999998

        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self.wait_calls = 0

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise subprocess.TimeoutExpired(cmd="srv", timeout=timeout or 1.0)
            return -9

    stubborn = _StubbornProc()
    monkeypatch.setattr(
        os, "killpg", lambda _pid, _sig: (_ for _ in ()).throw(ProcessLookupError())
    )
    bench_mod._stop_process(stubborn, terminate_timeout_s=0.01)  # type: ignore[arg-type]
    assert stubborn.terminated is True
    assert stubborn.killed is True

    # _wait_for_gpu_memory_free with nvidia-smi present -> polls until <= 1024 MiB
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    mem_readings = iter(["24000\n", "256\n"])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=next(mem_readings), stderr=""
        ),
    )
    bench_mod._wait_for_gpu_memory_free(timeout_s=5.0, poll_interval_s=0.0)

    # Missing launch.sh -> UserError
    wing_dir = tmp_path / "bench-no-launch"
    generate_wing(
        str(CONFIGS_DIR / "qwen3_30b_a3b.json"),
        engine_name="sglang",
        gpu="h100",
        out_dir=wing_dir,
    )
    (wing_dir / "launch.sh").unlink()
    with pytest.raises(UserError, match="launch script not found"):
        bench_mod.run_bench(wing_dir, concurrencies=(1,))

    # Restore launch.sh and test Popen OSError + benchmark non-zero exit
    (wing_dir / "launch.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        bench_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang="1.0.0", torch="2.6.0", triton="3.2.0"),
    )
    monkeypatch.setattr(bench_mod, "_wait_for_gpu_memory_free", lambda **_kw: None)
    monkeypatch.setattr(
        subprocess, "Popen", lambda cmd, **kwargs: (_ for _ in ()).throw(OSError("no sh"))
    )
    with pytest.raises(ExecutionError, match="Failed to start wing server"):
        bench_mod.run_bench(wing_dir, concurrencies=(1,))

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kwargs: _FakeServerProc())
    monkeypatch.setattr(urllib.request, "urlopen", lambda _url, timeout=5.0: _FakeHttpResponse(200))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bench boom"),
    )
    with pytest.raises(ExecutionError, match="Benchmark command failed"):
        bench_mod.run_bench(wing_dir, concurrencies=(1,))
