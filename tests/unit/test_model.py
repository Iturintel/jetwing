"""Unit tests for model config parsing, MoE kernel N calculation, and GPU/version probing."""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any

import pytest

from jetwing.errors import EnvError, ExecutionError, JetwingError, UserError
from jetwing.model import ModelShape, load_model_shape, moe_kernel_n, parse_model_config
from jetwing.probe import (
    KNOWN_GPUS,
    GpuInfo,
    InstalledVersions,
    compute_cap_to_family,
    detect_gpu,
    detect_versions,
)

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "configs"


def load_fixture_config(filename: str) -> dict[str, Any]:
    data = json.loads((CONFIGS_DIR / filename).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize(
    ("filename", "model_id", "expected"),
    [
        (
            "llama3_1_8b.json",
            "meta-llama/Llama-3.1-8B-Instruct",
            ModelShape(
                model_id="meta-llama/Llama-3.1-8B-Instruct",
                architecture="LlamaForCausalLM",
                model_type="llama",
                kind="dense",
                num_experts=None,
                moe_intermediate_size=None,
                experts_per_tok=None,
                hidden_size=4096,
                num_hidden_layers=32,
                attention_kind="gqa",
                num_attention_heads=32,
                num_key_value_heads=8,
                dtype="bfloat16",
                quantization_method=None,
                weight_block_size=None,
                max_position_embeddings=131072,
            ),
        ),
        (
            "qwen2_5_7b.json",
            "Qwen/Qwen2.5-7B-Instruct",
            ModelShape(
                model_id="Qwen/Qwen2.5-7B-Instruct",
                architecture="Qwen2ForCausalLM",
                model_type="qwen2",
                kind="dense",
                num_experts=None,
                moe_intermediate_size=None,
                experts_per_tok=None,
                hidden_size=3584,
                num_hidden_layers=28,
                attention_kind="gqa",
                num_attention_heads=28,
                num_key_value_heads=4,
                dtype="bfloat16",
                quantization_method=None,
                weight_block_size=None,
                max_position_embeddings=32768,
            ),
        ),
        (
            "qwen3_30b_a3b.json",
            "Qwen/Qwen3-30B-A3B",
            ModelShape(
                model_id="Qwen/Qwen3-30B-A3B",
                architecture="Qwen3MoeForCausalLM",
                model_type="qwen3_moe",
                kind="moe",
                num_experts=128,
                moe_intermediate_size=768,
                experts_per_tok=8,
                hidden_size=2048,
                num_hidden_layers=48,
                attention_kind="gqa",
                num_attention_heads=32,
                num_key_value_heads=4,
                dtype="bfloat16",
                quantization_method=None,
                weight_block_size=None,
                max_position_embeddings=40960,
            ),
        ),
        (
            "mixtral_8x7b.json",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
            ModelShape(
                model_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
                architecture="MixtralForCausalLM",
                model_type="mixtral",
                kind="moe",
                num_experts=8,
                moe_intermediate_size=14336,
                experts_per_tok=2,
                hidden_size=4096,
                num_hidden_layers=32,
                attention_kind="gqa",
                num_attention_heads=32,
                num_key_value_heads=8,
                dtype="bfloat16",
                quantization_method=None,
                weight_block_size=None,
                max_position_embeddings=32768,
            ),
        ),
        (
            "deepseek_v3.json",
            "deepseek-ai/DeepSeek-V3",
            ModelShape(
                model_id="deepseek-ai/DeepSeek-V3",
                architecture="DeepseekV3ForCausalLM",
                model_type="deepseek_v3",
                kind="moe",
                num_experts=256,
                moe_intermediate_size=2048,
                experts_per_tok=8,
                hidden_size=7168,
                num_hidden_layers=61,
                attention_kind="mla",
                num_attention_heads=128,
                num_key_value_heads=128,
                dtype="bfloat16",
                quantization_method="fp8",
                weight_block_size=(128, 128),
                max_position_embeddings=163840,
            ),
        ),
        (
            "gpt_oss_20b.json",
            "openai/gpt-oss-20b",
            ModelShape(
                model_id="openai/gpt-oss-20b",
                architecture="GptOssForCausalLM",
                model_type="gpt_oss",
                kind="moe",
                num_experts=32,
                moe_intermediate_size=2880,
                experts_per_tok=4,
                hidden_size=2880,
                num_hidden_layers=24,
                attention_kind="gqa",
                num_attention_heads=64,
                num_key_value_heads=8,
                dtype="bfloat16",
                quantization_method="mxfp4",
                weight_block_size=None,
                max_position_embeddings=131072,
            ),
        ),
    ],
)
def test_parse_all_six_fixture_configs(
    filename: str,
    model_id: str,
    expected: ModelShape,
) -> None:
    config = load_fixture_config(filename)
    shape = parse_model_config(config, model_id)
    assert shape == expected


def test_parse_qwen3_dense_and_mha() -> None:
    config: dict[str, Any] = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 4096,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "torch_dtype": "float16",
    }
    shape = parse_model_config(config, "Qwen/Qwen3-8B")
    assert shape.kind == "dense"
    assert shape.attention_kind == "mha"
    assert shape.num_key_value_heads == 32
    assert shape.dtype == "float16"
    assert shape.max_position_embeddings is None


def test_parse_gpt_oss_experts_per_token_fallback() -> None:
    config = load_fixture_config("gpt_oss_20b.json")
    del config["num_experts_per_tok"]
    shape = parse_model_config(config, "openai/gpt-oss-20b")
    assert shape.experts_per_tok == 4


def test_parse_unknown_architecture_raises_user_error() -> None:
    with pytest.raises(UserError) as exc_info:
        parse_model_config({"architectures": ["UnknownForCausalLM"]}, "acme/unknown")
    err = exc_info.value
    assert err.exit_code == 1
    assert "UnknownForCausalLM" in str(err)
    assert "docs/guides/writing-a-rule.md" in str(err)


def test_parse_missing_architectures_and_missing_keys() -> None:
    with pytest.raises(UserError) as exc_info:
        parse_model_config({}, "acme/empty")
    assert "architectures" in str(exc_info.value)

    with pytest.raises(UserError) as exc_info:
        parse_model_config({"architectures": ["Qwen3MoeForCausalLM"]}, "acme/broken")
    text = str(exc_info.value)
    for key in ("model_type", "hidden_size", "num_experts", "moe_intermediate_size"):
        assert key in text
    assert "docs/guides/writing-a-rule.md" in text


def test_load_model_shape_local_file_and_dir(tmp_path: Path) -> None:
    shape_from_file = load_model_shape(str(CONFIGS_DIR / "qwen3_30b_a3b.json"))
    assert shape_from_file.model_id == "qwen3_30b_a3b"
    assert shape_from_file.num_experts == 128

    model_dir = tmp_path / "local-mixtral"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        (CONFIGS_DIR / "mixtral_8x7b.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    shape_from_dir = load_model_shape(
        str(model_dir), model_id="mistralai/Mixtral-8x7B-Instruct-v0.1"
    )
    assert shape_from_dir.model_id == "mistralai/Mixtral-8x7B-Instruct-v0.1"
    assert shape_from_dir.num_experts == 8

    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    with pytest.raises(UserError):
        load_model_shape(str(empty_dir))


def test_load_model_shape_hf_download_uses_token_and_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_download(
        *,
        repo_id: str,
        filename: str,
        revision: str | None,
        token: str | None,
    ) -> str:
        captured["repo_id"] = repo_id
        captured["filename"] = filename
        captured["revision"] = revision
        captured["token"] = token
        return str(CONFIGS_DIR / "deepseek_v3.json")

    monkeypatch.setenv("HF_TOKEN", "hf_test_secret")
    monkeypatch.setattr("jetwing.model.hf_hub_download", fake_download)

    shape = load_model_shape("deepseek-ai/DeepSeek-V3", revision="main")
    assert captured == {
        "repo_id": "deepseek-ai/DeepSeek-V3",
        "filename": "config.json",
        "revision": "main",
        "token": "hf_test_secret",
    }
    assert shape.model_id == "deepseek-ai/DeepSeek-V3"
    assert shape.attention_kind == "mla"


def test_load_model_shape_invalid_json(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(UserError):
        load_model_shape(str(bad_file))

    list_file = tmp_path / "list.json"
    list_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(UserError):
        load_model_shape(str(list_file))


def test_moe_kernel_n_values_and_errors() -> None:
    qwen = parse_model_config(load_fixture_config("qwen3_30b_a3b.json"), "Qwen/Qwen3-30B-A3B")
    assert moe_kernel_n(qwen, 1) == 768
    assert moe_kernel_n(qwen, 2) == 384
    assert moe_kernel_n(qwen, 4) == 192

    deepseek = parse_model_config(
        load_fixture_config("deepseek_v3.json"), "deepseek-ai/DeepSeek-V3"
    )
    assert moe_kernel_n(deepseek, 8) == 256

    mixtral = parse_model_config(load_fixture_config("mixtral_8x7b.json"), "mixtral")
    assert moe_kernel_n(mixtral, 2) == 7168

    gpt_oss = parse_model_config(load_fixture_config("gpt_oss_20b.json"), "openai/gpt-oss-20b")
    assert moe_kernel_n(gpt_oss, 2) == 1440

    dense = parse_model_config(load_fixture_config("llama3_1_8b.json"), "llama")
    with pytest.raises(UserError):
        moe_kernel_n(dense, 1)

    with pytest.raises(UserError):
        moe_kernel_n(qwen, 0)

    with pytest.raises(UserError):
        moe_kernel_n(qwen, 5)


@pytest.mark.parametrize(
    ("compute_cap", "expected"),
    [
        ("8.0", "ampere"),
        ("8.6", "ampere"),
        ("8.9", "ada"),
        ("9.0", "hopper"),
        ("10.0", "blackwell"),
        ("10.3", "blackwell"),
        ("12.0", "blackwell"),
    ],
)
def test_compute_cap_to_family(compute_cap: str, expected: str) -> None:
    assert compute_cap_to_family(compute_cap) == expected


@pytest.mark.parametrize("bad_cap", ["7.5", "bad", "9", "9.0.1"])
def test_compute_cap_to_family_invalid(bad_cap: str) -> None:
    with pytest.raises(UserError):
        compute_cap_to_family(bad_cap)


def test_detect_gpu_known_presets() -> None:
    for key in ("a100", "a100-80gb", "a100-40gb", "l4", "l40s", "h100", "h200", "b200", "b300"):
        assert key in KNOWN_GPUS

    h100 = detect_gpu("H100", count_override=4)
    assert h100 == GpuInfo(
        name="NVIDIA H100 80GB HBM3",
        count=4,
        memory_mib=81559,
        compute_cap="9.0",
        family="hopper",
    )
    assert pytest.approx(h100.memory_gib, rel=1e-4) == 81559 / 1024.0

    with pytest.raises(UserError) as exc_info:
        detect_gpu("rtx-unknown")
    assert "h100" in str(exc_info.value)

    with pytest.raises(UserError):
        detect_gpu("h100", count_override=0)


def test_detect_gpu_auto_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(
        cmd: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "nvidia-smi"
        assert capture_output and text and not check
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=("NVIDIA H200, 143771 MiB, 9.0\nNVIDIA H200, 143771 MiB, 9.0\n"),
            stderr="",
        )

    monkeypatch.setattr("jetwing.probe.subprocess.run", fake_run)
    gpu = detect_gpu("auto")
    assert gpu == GpuInfo(
        name="NVIDIA H200",
        count=2,
        memory_mib=143771,
        compute_cap="9.0",
        family="hopper",
    )

    gpu_override = detect_gpu("auto", count_override=8)
    assert gpu_override.count == 8


def test_detect_gpu_auto_missing_or_failed_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_missing(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("jetwing.probe.subprocess.run", raise_missing)
    with pytest.raises(EnvError) as exc_info:
        detect_gpu("auto")
    assert exc_info.value.exit_code == 2

    def return_error(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="driver error")

    monkeypatch.setattr("jetwing.probe.subprocess.run", return_error)
    with pytest.raises(EnvError):
        detect_gpu("auto")


def test_detect_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = {"vllm": "0.34.0", "torch": "2.6.0", "triton": "3.2.0"}

    def fake_version(pkg: str) -> str:
        if pkg not in installed:
            raise PackageNotFoundError(pkg)
        return installed[pkg]

    monkeypatch.setattr("jetwing.probe.version", fake_version)
    versions = detect_versions()
    assert versions == InstalledVersions(
        vllm="0.34.0",
        sglang=None,
        torch="2.6.0",
        triton="3.2.0",
    )


def test_error_hierarchy_and_formatting() -> None:
    err = ExecutionError(
        "Tuner crashed.",
        expected="exit code 0",
        found="exit code 1",
        next_command="Inspect logs.",
    )
    assert isinstance(err, JetwingError)
    assert err.exit_code == 3
    rendered = str(err)
    assert "Tuner crashed." in rendered
    assert "Expected: exit code 0" in rendered
    assert "Found: exit code 1" in rendered
    assert "Next: Inspect logs." in rendered
