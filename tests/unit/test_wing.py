"""Unit tests for deterministic wing generation, golden fixtures, and verification."""

from __future__ import annotations

import os
import re
import socket
import subprocess
from pathlib import Path
from typing import Literal

import pytest

from jetwing.errors import UserError
from jetwing.wing import (
    generate_wing,
    load_wing,
    update_wing_tuner_metadata,
    verify_wing_files,
)

GOLDEN_CASES: list[tuple[str, str, str, int, Literal["chat", "long", "batch"], str]] = [
    ("qwen3_30b_a3b.json", "vllm", "h100", 1, "chat", "qwen3_30b_a3b_h100_vllm"),
    ("deepseek_v3.json", "sglang", "h200", 8, "chat", "deepseek_v3_h200_sglang"),
    ("llama3_1_8b.json", "vllm", "a100", 1, "chat", "llama3_1_8b_a100_vllm"),
]

_TIMESTAMP_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}T\d{2}:\d{2}")
_ABS_PATH_RE = re.compile(r"(?:/Users/|/home/|/tmp/|/var/folders/|C:\\\\)")


def _collect_tree_bytes(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            files[rel] = path.read_bytes()
    return files


@pytest.mark.parametrize(
    ("config_file", "engine", "gpu", "tp_size", "workload", "golden_name"),
    GOLDEN_CASES,
)
def test_wing_generation_is_deterministic_and_matches_golden(
    configs_dir: Path,
    golden_dir: Path,
    tmp_path: Path,
    config_file: str,
    engine: str,
    gpu: str,
    tp_size: int,
    workload: Literal["chat", "long", "batch"],
    golden_name: str,
) -> None:
    model_path = str(configs_dir / config_file)
    run_a = tmp_path / "run_a" / golden_name
    run_b = tmp_path / "run_b" / golden_name

    generate_wing(
        model_path,
        engine_name=engine,
        gpu=gpu,
        tp_size=tp_size,
        workload=workload,
        out_dir=run_a,
    )
    generate_wing(
        model_path,
        engine_name=engine,
        gpu=gpu,
        tp_size=tp_size,
        workload=workload,
        out_dir=run_b,
    )

    tree_a = _collect_tree_bytes(run_a)
    tree_b = _collect_tree_bytes(run_b)
    assert tree_a == tree_b

    tree_golden = _collect_tree_bytes(golden_dir / golden_name)
    assert tree_a == tree_golden


@pytest.mark.parametrize(
    ("config_file", "engine", "gpu", "tp_size", "workload", "golden_name"),
    GOLDEN_CASES,
)
def test_wing_has_no_abs_paths_timestamps_hostnames_and_valid_posix_sh(
    configs_dir: Path,
    tmp_path: Path,
    config_file: str,
    engine: str,
    gpu: str,
    tp_size: int,
    workload: Literal["chat", "long", "batch"],
    golden_name: str,
) -> None:
    out_dir = tmp_path / golden_name
    generate_wing(
        str(configs_dir / config_file),
        engine_name=engine,
        gpu=gpu,
        tp_size=tp_size,
        workload=workload,
        out_dir=out_dir,
    )

    hostname = socket.gethostname()
    for rel, raw in _collect_tree_bytes(out_dir).items():
        assert b"\r\n" not in raw, f"CRLF found in {rel}"
        text = raw.decode("utf-8")
        assert str(tmp_path) not in text, f"temp path leaked in {rel}"
        assert _ABS_PATH_RE.search(text) is None, f"absolute path leaked in {rel}"
        assert _TIMESTAMP_RE.search(text) is None, f"timestamp leaked in {rel}"
        if len(hostname) >= 4:
            assert hostname not in text, f"hostname leaked in {rel}"

    for script_name in ("launch.sh", "env.sh", "bench.sh"):
        script_path = out_dir / script_name
        proc = subprocess.run(
            ["sh", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"sh -n failed for {script_name}: {proc.stderr}"

    assert os.access(out_dir / "launch.sh", os.X_OK)
    assert os.access(out_dir / "bench.sh", os.X_OK)


def test_load_verify_and_update_tuner_metadata(configs_dir: Path, tmp_path: Path) -> None:
    # Dense wing verifies cleanly immediately after generation
    dense_dir = tmp_path / "dense"
    generate_wing(
        str(configs_dir / "llama3_1_8b.json"),
        engine_name="vllm",
        gpu="a100",
        tp_size=1,
        workload="chat",
        out_dir=dense_dir,
    )
    loaded_dense = load_wing(dense_dir)
    assert loaded_dense.model_kind == "dense"
    assert loaded_dense.expected_moe_files == ()
    assert verify_wing_files(dense_dir) == []

    # vLLM MoE wing reports missing MoE file until present
    vllm_moe = tmp_path / "vllm_moe"
    generate_wing(
        str(configs_dir / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        tp_size=1,
        workload="chat",
        out_dir=vllm_moe,
    )
    loaded_vllm = load_wing(vllm_moe)
    assert loaded_vllm.expected_moe_files == ("E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json",)
    issues_before = verify_wing_files(vllm_moe)
    assert any("E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json" in i for i in issues_before)

    moe_file = vllm_moe / "moe_configs" / loaded_vllm.expected_moe_files[0]
    moe_file.write_text("{}", encoding="utf-8")
    assert verify_wing_files(vllm_moe) == []

    update_wing_tuner_metadata(
        vllm_moe,
        url="https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/benchmarks/kernels/benchmark_moe.py",
        sha256="a" * 64,
    )
    reloaded = load_wing(vllm_moe)
    assert reloaded.tuner_url == (
        "https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/benchmarks/kernels/benchmark_moe.py"
    )
    assert reloaded.tuner_sha256 == "a" * 64

    # SGLang MoE wing checks configs/triton_*/<file>
    sglang_moe = tmp_path / "sglang_moe"
    generate_wing(
        str(configs_dir / "deepseek_v3.json"),
        engine_name="sglang",
        gpu="h200",
        tp_size=8,
        workload="chat",
        out_dir=sglang_moe,
    )
    loaded_sg = load_wing(sglang_moe)
    assert len(verify_wing_files(sglang_moe)) == 1
    triton_dir = sglang_moe / "moe_configs" / "configs" / "triton_3_1_0"
    triton_dir.mkdir(parents=True, exist_ok=True)
    (triton_dir / loaded_sg.expected_moe_files[0]).write_text("{}", encoding="utf-8")
    assert verify_wing_files(sglang_moe) == []

    with pytest.raises(UserError, match="Wing manifest not found"):
        load_wing(tmp_path / "does_not_exist")
