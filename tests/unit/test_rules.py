"""Unit tests for rule TOML schemas, allowlist enforcement, and rule evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

from jetwing.engines import get_engine
from jetwing.errors import UserError
from jetwing.model import load_model_shape
from jetwing.probe import KNOWN_GPUS
from jetwing.rules import (
    Rule,
    evaluate_rules,
    load_rules,
    validate_rules_document,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

RULES_DIR = Path(__file__).resolve().parents[2] / "src" / "jetwing" / "rules"


@pytest.mark.parametrize("engine_name", ["vllm", "sglang"])
def test_builtin_rules_match_json_schema_and_allowlists(engine_name: str) -> None:
    schema = json.loads((RULES_DIR / "schema.json").read_text(encoding="utf-8"))
    raw_doc = tomllib.loads((RULES_DIR / f"{engine_name}.toml").read_text(encoding="utf-8"))

    jsonschema.validate(instance=raw_doc, schema=schema)

    engine = get_engine(engine_name)
    rules = load_rules(engine)
    assert len(rules) >= 5
    for rule in rules:
        assert set(rule.flags).issubset(engine.flag_allowlist)
        assert set(rule.env).issubset(engine.env_allowlist)


def test_validate_rejects_unallowlisted_flag_and_env() -> None:
    vllm = get_engine("vllm")

    bad_flag_doc = {
        "rule": [
            {
                "id": "bad-flag-rule",
                "when": {"workload": "chat"},
                "set": {"flags": {"--not-a-real-vllm-flag": True}},
                "reason": "UNMEASURED",
                "since": "0.1.0",
            }
        ]
    }
    with pytest.raises(UserError, match="flag_allowlist"):
        validate_rules_document(bad_flag_doc, vllm)

    bad_env_doc = {
        "rule": [
            {
                "id": "bad-env-rule",
                "when": {"workload": "chat"},
                "set": {"env": {"VLLM_FAKE_ENV": "1"}},
                "reason": "UNMEASURED",
                "since": "0.1.0",
            }
        ]
    }
    with pytest.raises(UserError, match="env_allowlist"):
        validate_rules_document(bad_env_doc, vllm)


def test_validate_rejects_schema_violations() -> None:
    vllm = get_engine("vllm")

    # Missing evidence / URL / UNMEASURED in reason
    with pytest.raises(UserError, match="reason"):
        validate_rules_document(
            {
                "rule": [
                    {
                        "id": "no-citation",
                        "when": {},
                        "set": {"flags": {"--enable-prefix-caching": True}},
                        "reason": "Just feels faster.",
                        "since": "0.1.0",
                    }
                ]
            },
            vllm,
        )

    # Duplicate rule IDs
    with pytest.raises(UserError, match="Duplicate rule id"):
        validate_rules_document(
            {
                "rule": [
                    {
                        "id": "dup-id",
                        "when": {},
                        "set": {"flags": {"--enable-prefix-caching": True}},
                        "reason": "UNMEASURED",
                        "since": "0.1.0",
                    },
                    {
                        "id": "dup-id",
                        "when": {},
                        "set": {"flags": {"--enable-chunked-prefill": True}},
                        "reason": "UNMEASURED",
                        "since": "0.1.0",
                    },
                ]
            },
            vllm,
        )

    # Unknown predicate key
    with pytest.raises(UserError, match="unknown 'when'"):
        validate_rules_document(
            {
                "rule": [
                    {
                        "id": "bad-when",
                        "when": {"unknown_pred": "x"},
                        "set": {"flags": {"--enable-prefix-caching": True}},
                        "reason": "UNMEASURED",
                        "since": "0.1.0",
                    }
                ]
            },
            vllm,
        )

    # Invalid kebab-case id and bad semver since
    with pytest.raises(UserError, match="kebab-case"):
        validate_rules_document(
            {
                "rule": [
                    {
                        "id": "Not_Kebab",
                        "when": {},
                        "set": {"flags": {"--enable-prefix-caching": True}},
                        "reason": "UNMEASURED",
                        "since": "0.1.0",
                    }
                ]
            },
            vllm,
        )

    with pytest.raises(UserError, match="semver"):
        validate_rules_document(
            {
                "rule": [
                    {
                        "id": "bad-since",
                        "when": {},
                        "set": {"flags": {"--enable-prefix-caching": True}},
                        "reason": "UNMEASURED",
                        "since": "v1",
                    }
                ]
            },
            vllm,
        )


def test_first_match_precedence_and_matches_recording(configs_dir: Path) -> None:
    shape = load_model_shape(str(configs_dir / "qwen3_30b_a3b.json"))
    gpu = KNOWN_GPUS["h100"]

    rules = [
        Rule(
            id="first-rule",
            when={"workload": ("chat",)},
            flags={"--gpu-memory-utilization": 0.93, "--max-num-seqs": 128},
            env={"VLLM_LOGGING_LEVEL": "WARNING"},
            reason="UNMEASURED",
            since="0.1.0",
            engine_name="vllm",
        ),
        Rule(
            id="second-rule",
            when={"gpu_family": ("hopper",)},
            flags={"--gpu-memory-utilization": 0.85, "--async-scheduling": True},
            env={"VLLM_LOGGING_LEVEL": "INFO", "VLLM_USE_DEEP_GEMM": "1"},
            reason="UNMEASURED",
            since="0.1.0",
            engine_name="vllm",
        ),
    ]

    result = evaluate_rules(
        rules,
        shape=shape,
        gpu=gpu,
        engine_version="0.34.0",
        workload="chat",
    )

    assert result.flags["--gpu-memory-utilization"] == 0.93
    assert result.flags["--max-num-seqs"] == 128
    assert result.flags["--async-scheduling"] is True
    assert result.env["VLLM_LOGGING_LEVEL"] == "WARNING"
    assert result.env["VLLM_USE_DEEP_GEMM"] == "1"

    assert len(result.matches) == 2
    assert result.matches[0].rule_id == "first-rule"
    assert result.matches[0].overridden_flags == ()
    assert result.matches[1].rule_id == "second-rule"
    assert result.matches[1].applied_flags == ("--async-scheduling",)
    assert result.matches[1].overridden_flags == ("--gpu-memory-utilization",)
    assert result.matches[1].applied_env == ("VLLM_USE_DEEP_GEMM",)
    assert result.matches[1].overridden_env == ("VLLM_LOGGING_LEVEL",)

    assert result.rule_id_for_flag("--gpu-memory-utilization") == "first-rule"
    assert result.rule_id_for_flag("--async-scheduling") == "second-rule"
    assert result.rule_id_for_env("VLLM_USE_DEEP_GEMM") == "second-rule"


def test_overrides_win_and_enforce_allowlist(configs_dir: Path) -> None:
    shape = load_model_shape(str(configs_dir / "qwen3_30b_a3b.json"))
    gpu = KNOWN_GPUS["h100"]
    rules = load_rules("vllm")

    result = evaluate_rules(
        rules,
        shape=shape,
        gpu=gpu,
        engine_version="0.34.0",
        workload="chat",
        overrides={"--gpu-memory-utilization": 0.80, "VLLM_LOGGING_LEVEL": "DEBUG"},
    )
    assert result.flags["--gpu-memory-utilization"] == 0.80
    assert result.rule_id_for_flag("--gpu-memory-utilization") == "override"
    assert result.env["VLLM_LOGGING_LEVEL"] == "DEBUG"
    assert result.rule_id_for_env("VLLM_LOGGING_LEVEL") == "override"

    with pytest.raises(UserError, match="flag allowlist"):
        evaluate_rules(
            rules,
            shape=shape,
            gpu=gpu,
            engine_version="0.34.0",
            workload="chat",
            overrides={"--bogus-flag": "1"},
        )

    with pytest.raises(UserError, match="env allowlist"):
        evaluate_rules(
            rules,
            shape=shape,
            gpu=gpu,
            engine_version="0.34.0",
            workload="chat",
            overrides={"BOGUS_ENV": "1"},
        )


def test_engine_version_predicate_gating(configs_dir: Path) -> None:
    shape = load_model_shape(str(configs_dir / "llama3_1_8b.json"))
    gpu = KNOWN_GPUS["a100"]
    rules = load_rules("vllm")

    res_matching = evaluate_rules(
        rules, shape=shape, gpu=gpu, engine_version="0.34.0", workload="chat"
    )
    assert res_matching.env.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "1"

    res_old = evaluate_rules(rules, shape=shape, gpu=gpu, engine_version="0.8.0", workload="chat")
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in res_old.env

    res_unknown = evaluate_rules(rules, shape=shape, gpu=gpu, engine_version=None, workload="chat")
    assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in res_unknown.env
