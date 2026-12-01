"""Unit tests for the generated jetwing_moe_guard startup-check plugin."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from jetwing.wing import generate_wing, load_wing

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _load_plugin_module(wing_dir: Path, unique_name: str) -> ModuleType:
    init_path = wing_dir / "plugin" / "jetwing_moe_guard" / "__init__.py"
    spec = importlib.util.spec_from_file_location(unique_name, init_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


def test_vllm_plugin_manifest_entry_point_missing_present_and_idempotent(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wing_dir = tmp_path / "vllm_moe"
    generate_wing(
        str(configs_dir / "qwen3_30b_a3b.json"),
        engine_name="vllm",
        gpu="h100",
        tp_size=1,
        workload="chat",
        out_dir=wing_dir,
    )
    loaded = load_wing(wing_dir)
    expected_file = loaded.expected_moe_files[0]

    pyproject = tomllib.loads((wing_dir / "plugin" / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["entry-points"]["vllm.general_plugins"] == {
        "jetwing_moe_guard": "jetwing_moe_guard:register"
    }

    plugin = _load_plugin_module(wing_dir, "jetwing_moe_guard_test_vllm")

    # Missing env var raises RuntimeError naming both env var and expected file
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    with pytest.raises(RuntimeError) as exc_unset:
        plugin.register()
    assert "VLLM_TUNED_CONFIG_FOLDER" in str(exc_unset.value)
    assert expected_file in str(exc_unset.value)

    # Set env var pointing to empty moe_configs dir -> raises naming file AND directory
    moe_dir = wing_dir / "moe_configs"
    monkeypatch.setenv("VLLM_TUNED_CONFIG_FOLDER", str(moe_dir))
    with pytest.raises(RuntimeError) as exc_missing:
        plugin.register()
    assert expected_file in str(exc_missing.value)
    assert str(moe_dir) in str(exc_missing.value)

    # Create expected file -> register() passes
    config_file = moe_dir / expected_file
    config_file.write_text('{"1": {"BLOCK_SIZE_M": 16}}\n', encoding="utf-8")
    plugin.register()

    # Delete file and call register() again -> idempotent no-op because _CHECKED is True
    config_file.unlink()
    plugin.register()


def test_sglang_plugin_missing_present_and_idempotent(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wing_dir = tmp_path / "sglang_moe"
    generate_wing(
        str(configs_dir / "deepseek_v3.json"),
        engine_name="sglang",
        gpu="h200",
        tp_size=8,
        workload="chat",
        out_dir=wing_dir,
    )
    loaded = load_wing(wing_dir)
    expected_file = loaded.expected_moe_files[0]

    pyproject = tomllib.loads((wing_dir / "plugin" / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["entry-points"]["sglang.srt.plugins"] == {
        "jetwing_moe_guard": "jetwing_moe_guard:register"
    }

    plugin = _load_plugin_module(wing_dir, "jetwing_moe_guard_test_sglang")
    moe_dir = wing_dir / "moe_configs"
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(moe_dir))

    with pytest.raises(RuntimeError) as exc_missing:
        plugin.register()
    assert expected_file in str(exc_missing.value)
    assert str(moe_dir / "configs") in str(exc_missing.value)

    triton_dir = moe_dir / "configs" / "triton_3_1_0"
    triton_dir.mkdir(parents=True, exist_ok=True)
    config_file = triton_dir / expected_file
    config_file.write_text('{"1": {"BLOCK_SIZE_M": 16}}\n', encoding="utf-8")
    plugin.register()

    # Second call is an idempotent no-op
    config_file.unlink()
    plugin.register()


def test_dense_wing_plugin_is_noop(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wing_dir = tmp_path / "dense"
    generate_wing(
        str(configs_dir / "llama3_1_8b.json"),
        engine_name="vllm",
        gpu="a100",
        tp_size=1,
        workload="chat",
        out_dir=wing_dir,
    )
    plugin = _load_plugin_module(wing_dir, "jetwing_moe_guard_test_dense")
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    plugin.register()
    plugin.register()
