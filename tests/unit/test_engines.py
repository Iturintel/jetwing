"""Unit tests for vLLM and SGLang engine adapters against upstream config fixtures."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from jetwing.engines import BenchMetrics, Engine, get_engine, list_engines
from jetwing.errors import ExecutionError, UserError
from jetwing.model import load_model_shape, moe_kernel_n
from jetwing.probe import KNOWN_GPUS


def _read_upstream_lines(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def test_registry_list_and_lookup() -> None:
    assert list_engines() == ("sglang", "vllm")
    assert isinstance(get_engine("vllm"), Engine)
    assert isinstance(get_engine("sglang"), Engine)
    assert get_engine("VLLM").name == "vllm"

    with pytest.raises(UserError, match="Unknown engine"):
        get_engine("tensorrt")


def test_device_name_normalization() -> None:
    vllm = get_engine("vllm")
    sglang = get_engine("sglang")

    # vLLM replaces whitespace/slashes and collapses any H200 variant to NVIDIA_H200.
    assert vllm.normalize_device_name("NVIDIA H100 80GB HBM3") == "NVIDIA_H100_80GB_HBM3"
    assert vllm.normalize_device_name("NVIDIA H200 SXM 141GB") == "NVIDIA_H200"
    assert vllm.normalize_device_name("AMD/MI300X  GPU") == "AMD_MI300X_GPU"

    # SGLang replaces spaces only and does NOT special-case H200.
    assert sglang.normalize_device_name("NVIDIA H100 80GB HBM3") == "NVIDIA_H100_80GB_HBM3"
    assert sglang.normalize_device_name("NVIDIA H200 SXM 141GB") == "NVIDIA_H200_SXM_141GB"
    assert sglang.normalize_device_name("NVIDIA H200") == "NVIDIA_H200"


@pytest.mark.parametrize(
    ("config_file", "gpu_key", "tp_size", "expected_filename"),
    [
        (
            "qwen3_30b_a3b.json",
            "h100",
            2,
            "E=128,N=384,device_name=NVIDIA_H100_80GB_HBM3.json",
        ),
        (
            "qwen3_30b_a3b.json",
            "h200",
            1,
            "E=128,N=768,device_name=NVIDIA_H200.json",
        ),
        (
            "mixtral_8x7b.json",
            "a100",
            4,
            "E=8,N=3584,device_name=NVIDIA_A100-SXM4-80GB.json",
        ),
        (
            "deepseek_v3.json",
            "h200",
            8,
            "E=256,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128].json",
        ),
    ],
)
def test_vllm_moe_config_names_exist_upstream(
    configs_dir: Path,
    upstream_dir: Path,
    config_file: str,
    gpu_key: str,
    tp_size: int,
    expected_filename: str,
) -> None:
    vllm = get_engine("vllm")
    upstream_configs = _read_upstream_lines(upstream_dir / "vllm_v0.34.0_configs.txt")

    shape = load_model_shape(str(configs_dir / config_file))
    gpu = KNOWN_GPUS[gpu_key]
    assert shape.num_experts is not None

    dtype = vllm.moe_config_dtype(shape)
    kernel_n = moe_kernel_n(shape, tp_size)
    filename = vllm.moe_config_filename(
        num_experts=shape.num_experts,
        kernel_n=kernel_n,
        device_name=gpu.name,
        dtype=dtype,
        block_shape=shape.weight_block_size,
    )
    relpath = vllm.moe_config_relpath(filename)

    assert filename == expected_filename
    assert relpath == expected_filename
    assert filename in upstream_configs


@pytest.mark.parametrize(
    ("config_file", "gpu_key", "tp_size", "triton_version", "expected_entry"),
    [
        (
            "qwen3_30b_a3b.json",
            "h100",
            1,
            "3.2.0",
            "triton_3_2_0/E=128,N=768,device_name=NVIDIA_H100_80GB_HBM3.json",
        ),
        (
            "qwen3_30b_a3b.json",
            "h200",
            2,
            "3.2.0",
            "triton_3_2_0/E=128,N=384,device_name=NVIDIA_H200.json",
        ),
        (
            "mixtral_8x7b.json",
            "a100",
            4,
            "3.1.0",
            "triton_3_1_0/E=8,N=3584,device_name=NVIDIA_A100-SXM4-80GB.json",
        ),
        (
            "deepseek_v3.json",
            "h200",
            8,
            "3.1.0",
            "triton_3_1_0/"
            "E=256,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json",
        ),
    ],
)
def test_sglang_moe_config_paths_exist_upstream(
    configs_dir: Path,
    upstream_dir: Path,
    config_file: str,
    gpu_key: str,
    tp_size: int,
    triton_version: str,
    expected_entry: str,
) -> None:
    sglang = get_engine("sglang")
    upstream_configs = _read_upstream_lines(upstream_dir / "sglang_v1.0.0_configs.txt")

    shape = load_model_shape(str(configs_dir / config_file))
    gpu = KNOWN_GPUS[gpu_key]
    assert shape.num_experts is not None

    dtype = sglang.moe_config_dtype(shape)
    kernel_n = moe_kernel_n(shape, tp_size)
    filename = sglang.moe_config_filename(
        num_experts=shape.num_experts,
        kernel_n=kernel_n,
        device_name=gpu.name,
        dtype=dtype,
        block_shape=shape.weight_block_size,
    )
    relpath = sglang.moe_config_relpath(filename, triton_version=triton_version)

    assert relpath == f"configs/{expected_entry}"
    assert expected_entry in upstream_configs


def test_moe_config_dtype_variants(configs_dir: Path) -> None:
    vllm = get_engine("vllm")
    sglang = get_engine("sglang")

    gpt_oss = load_model_shape(str(configs_dir / "gpt_oss_20b.json"))
    assert vllm.moe_config_dtype(gpt_oss) is None
    assert sglang.moe_config_dtype(gpt_oss) is None

    assert vllm.moe_config_dtype(replace(gpt_oss, quantization_method="fp8_w8a16")) == "fp8_w8a16"
    assert vllm.moe_config_dtype(replace(gpt_oss, quantization_method="int8")) == "int8_w8a16"
    assert vllm.moe_config_dtype(replace(gpt_oss, quantization_method="awq")) == "int4_w4a16"
    assert (
        vllm.moe_config_dtype(replace(gpt_oss, quantization_method=None, dtype="float32"))
        == "float32"
    )

    assert sglang.moe_config_dtype(replace(gpt_oss, quantization_method="int8_w8a8")) == "int8_w8a8"
    assert sglang.moe_config_dtype(replace(gpt_oss, quantization_method="int8")) == "int8_w8a16"
    assert sglang.moe_config_dtype(replace(gpt_oss, quantization_method="gptq")) == "int4_w4a16"
    assert (
        sglang.moe_config_dtype(replace(gpt_oss, quantization_method=None, dtype="float32"))
        == "float32"
    )

    # SGLang per_channel_quant selector and no-triton fallback relpath
    per_ch = sglang.moe_config_filename(
        num_experts=8,
        kernel_n=3584,
        device_name="NVIDIA H100 80GB HBM3",
        dtype="fp8_w8a8",
        per_channel_quant=True,
    )
    assert per_ch.endswith(",per_channel_quant=True.json")
    assert sglang.moe_config_relpath(per_ch) == f"configs/{per_ch}"


def test_commands_and_deterministic_checks(tmp_path: Path) -> None:
    vllm = get_engine("vllm")
    sglang = get_engine("sglang")

    assert vllm.launch_command(
        "Qwen/Qwen3-30B-A3B",
        tp_size=2,
        flags={"--enable-prefix-caching": True, "--gpu-memory-utilization": 0.92},
    ) == [
        "vllm",
        "serve",
        "Qwen/Qwen3-30B-A3B",
        "--tensor-parallel-size",
        "2",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.92",
    ]
    assert vllm.baseline_launch_command("m", tp_size=1) == [
        "vllm",
        "serve",
        "m",
        "--tensor-parallel-size",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]

    tuner_vllm = vllm.tuner_command(
        tmp_path / "benchmark_moe.py",
        model="m",
        tp_size=2,
        dtype="fp8_w8a8",
        save_dir=tmp_path,
        batch_sizes=[1, 8, 32],
        trust_remote_code=True,
    )
    assert "--tune" in tuner_vllm
    assert "--save-dir" in tuner_vllm
    assert "--batch-size" in tuner_vllm
    assert "--trust-remote-code" in tuner_vllm

    bench_vllm = vllm.bench_command(
        model="m",
        host="127.0.0.1",
        port=8000,
        concurrency=16,
        num_prompts=64,
        input_len=512,
        output_len=128,
        result_path=tmp_path / "res.json",
    )
    assert bench_vllm[:3] == ["vllm", "bench", "serve"]
    assert "--result-filename" in bench_vllm

    assert sglang.launch_command(
        "deepseek-ai/DeepSeek-V3",
        tp_size=8,
        flags={"--enable-dp-attention": True, "--schedule-policy": "lpm"},
    )[:5] == ["python", "-m", "sglang.launch_server", "--model-path", "deepseek-ai/DeepSeek-V3"]
    assert sglang.baseline_launch_command("m", tp_size=4)[5:7] == ["--tp-size", "4"]

    tuner_sglang = sglang.tuner_command(
        tmp_path / "tuning_fused_moe_triton.py",
        model="m",
        tp_size=8,
        dtype="fp8_w8a8",
        batch_sizes=[1, 16],
        per_channel_quant=True,
    )
    assert "--batch-sizes" in tuner_sglang
    assert "--per-channel-quant" in tuner_sglang

    bench_sglang = sglang.bench_command(
        model="m",
        host="127.0.0.1",
        port=8000,
        concurrency=8,
        num_prompts=64,
        input_len=1024,
        output_len=256,
        result_path=tmp_path / "out.jsonl",
    )
    assert bench_sglang[:3] == ["python", "-m", "sglang.benchmark.serving"]

    assert vllm.is_deterministic_mode({}, {"VLLM_BATCH_INVARIANT": "1"}) is True
    assert vllm.is_deterministic_mode({}, {"VLLM_BATCH_INVARIANT": "0"}) is False
    assert sglang.is_deterministic_mode({"--enable-deterministic-inference": True}, {}) is True
    assert (
        sglang.is_deterministic_mode({}, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "true"}) is True
    )
    assert sglang.is_deterministic_mode({}, {}) is False


def test_version_checks_and_bench_parsing(upstream_dir: Path, tmp_path: Path) -> None:
    vllm = get_engine("vllm")
    sglang = get_engine("sglang")

    assert vllm.check_version_supported("0.34.0") == (True, None)
    assert vllm.check_version_supported("0.5.0")[0] is False
    assert vllm.check_version_supported(None)[0] is False
    assert vllm.check_version_supported("not-a-version")[0] is False

    assert sglang.check_version_supported("1.0.0") == (True, None)
    assert sglang.check_version_supported("0.5.9")[0] is False

    vllm_metrics = vllm.parse_bench_result(upstream_dir / "vllm_bench_serve_result.json")
    assert vllm_metrics == BenchMetrics(
        concurrency=16,
        output_throughput=889.468,
        request_throughput=3.4745,
        ttft_p50_ms=58.1,
        ttft_p99_ms=94.7,
        itl_p50_ms=16.1,
        itl_p99_ms=24.3,
    )

    sglang_c8 = sglang.parse_bench_result(
        upstream_dir / "sglang_bench_serving_result.jsonl", concurrency=8
    )
    assert sglang_c8.concurrency == 8
    assert sglang_c8.output_throughput == pytest.approx(1149.7544)

    sglang_default = sglang.parse_bench_result(upstream_dir / "sglang_bench_serving_result.jsonl")
    assert sglang_default.concurrency == 32
    assert sglang_default.output_throughput == pytest.approx(2089.7959)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(ExecutionError):
        vllm.parse_bench_result(bad_json)
    with pytest.raises(ExecutionError):
        sglang.parse_bench_result(bad_json)

    missing_keys = tmp_path / "missing.json"
    missing_keys.write_text('{"output_throughput": 1.0}\n', encoding="utf-8")
    with pytest.raises(ExecutionError, match="Missing required keys"):
        vllm.parse_bench_result(missing_keys)
    with pytest.raises(ExecutionError, match="Missing required keys"):
        sglang.parse_bench_result(missing_keys)

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n", encoding="utf-8")
    with pytest.raises(ExecutionError, match="Empty"):
        sglang.parse_bench_result(empty_jsonl)
