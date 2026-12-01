"""Data-driven rule loader, validator, and evaluator for jetwing."""

from __future__ import annotations

import importlib.resources
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from jetwing.engines import Engine, FlagValue, get_engine
from jetwing.errors import UserError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

if TYPE_CHECKING:
    from jetwing.model import ModelShape
    from jetwing.probe import GpuInfo

Workload = Literal["chat", "long", "batch"]

VALID_WORKLOADS: frozenset[str] = frozenset({"chat", "long", "batch"})
VALID_MODEL_KINDS: frozenset[str] = frozenset({"dense", "moe"})
VALID_ATTENTION_KINDS: frozenset[str] = frozenset({"mha", "gqa", "mla"})
VALID_GPU_FAMILIES: frozenset[str] = frozenset({"ampere", "ada", "hopper", "blackwell"})
ALLOWED_WHEN_KEYS: frozenset[str] = frozenset(
    {
        "model_kind",
        "attention_kind",
        "quantization",
        "gpu_family",
        "gpu_count_min",
        "gpu_count_max",
        "gpu_memory_gib_min",
        "engine_version",
        "workload",
    }
)

_ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_FLAG_RE = re.compile(r"^--[a-z0-9][a-z0-9-]*$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_URL_RE = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class Rule:
    """A single validated engine rule loaded from TOML."""

    id: str
    when: Mapping[str, Any]
    flags: Mapping[str, FlagValue]
    env: Mapping[str, str]
    reason: str
    since: str
    engine_name: str = ""


@dataclass(frozen=True)
class Decision:
    """A winning flag or environment variable decision with provenance."""

    kind: Literal["flag", "env"]
    key: str
    value: FlagValue
    rule_id: str
    reason: str


@dataclass(frozen=True)
class RuleMatch:
    """Record of a rule whose predicates matched the input context."""

    rule_id: str
    reason: str
    applied_flags: tuple[str, ...]
    applied_env: tuple[str, ...]
    overridden_flags: tuple[str, ...]
    overridden_env: tuple[str, ...]


@dataclass(frozen=True)
class EvalResult:
    """Result of evaluating ordered rules and optional overrides."""

    flags: dict[str, FlagValue]
    env: dict[str, str]
    decisions: list[Decision]
    matches: list[RuleMatch]

    def rule_id_for_flag(self, key: str) -> str:
        """Return the winning rule ID that set a flag."""
        for decision in self.decisions:
            if decision.kind == "flag" and decision.key == key:
                return decision.rule_id
        return "unknown"

    def rule_id_for_env(self, key: str) -> str:
        """Return the winning rule ID that set an environment variable."""
        for decision in self.decisions:
            if decision.kind == "env" and decision.key == key:
                return decision.rule_id
        return "unknown"


def _schema_error(detail: str, *, found: str = "") -> UserError:
    return UserError(
        message=f"Invalid rule definition: {detail}",
        expected="Rule TOML conforming to src/jetwing/rules/schema.json and engine allowlists",
        found=found or detail,
        next_command="Fix the rule file; see docs/guides/writing-a-rule.md.",
    )


def _as_str_tuple(
    value: Any,
    *,
    field: str,
    allowed: frozenset[str] | None = None,
) -> tuple[str, ...]:
    items: list[str]
    if isinstance(value, str):
        if not value:
            raise _schema_error(f"when.{field} must be non-empty", found=repr(value))
        items = [value]
    elif isinstance(value, list) and value and all(isinstance(v, str) and v for v in value):
        items = list(value)
    else:
        raise _schema_error(
            f"when.{field} must be a non-empty string or non-empty list of strings",
            found=repr(value),
        )
    if allowed is not None:
        invalid = [item for item in items if item not in allowed]
        if invalid:
            raise _schema_error(
                f"when.{field} contains unsupported values: {', '.join(invalid)}",
                found=", ".join(invalid),
            )
    return tuple(items)


def _validate_reason(rule_id: str, reason: Any) -> str:
    if not isinstance(reason, str) or not reason.strip():
        raise _schema_error(f"rule {rule_id!r} reason must be a non-empty string")
    evidence_path = f"docs/evidence/{rule_id}.md"
    if "UNMEASURED" not in reason and evidence_path not in reason and not _URL_RE.search(reason):
        raise _schema_error(
            f"rule {rule_id!r} reason must cite an upstream URL, {evidence_path}, or UNMEASURED",
            found=reason,
        )
    return reason


def _validate_when(rule_id: str, raw_when: Any) -> dict[str, Any]:
    if not isinstance(raw_when, dict):
        raise _schema_error(f"rule {rule_id!r} 'when' must be a table")
    unknown_keys = sorted(set(raw_when) - ALLOWED_WHEN_KEYS)
    if unknown_keys:
        raise _schema_error(
            f"rule {rule_id!r} has unknown 'when' predicates: {', '.join(unknown_keys)}",
            found=", ".join(unknown_keys),
        )

    normalized: dict[str, Any] = {}
    if "model_kind" in raw_when:
        val = raw_when["model_kind"]
        if not isinstance(val, str) or val not in VALID_MODEL_KINDS:
            raise _schema_error(f"rule {rule_id!r} invalid model_kind: {val!r}")
        normalized["model_kind"] = val

    if "attention_kind" in raw_when:
        val = raw_when["attention_kind"]
        if not isinstance(val, str) or val not in VALID_ATTENTION_KINDS:
            raise _schema_error(f"rule {rule_id!r} invalid attention_kind: {val!r}")
        normalized["attention_kind"] = val

    if "quantization" in raw_when:
        normalized["quantization"] = _as_str_tuple(raw_when["quantization"], field="quantization")

    if "gpu_family" in raw_when:
        normalized["gpu_family"] = _as_str_tuple(
            raw_when["gpu_family"], field="gpu_family", allowed=VALID_GPU_FAMILIES
        )

    for bound_key in ("gpu_count_min", "gpu_count_max"):
        if bound_key in raw_when:
            val = raw_when[bound_key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise _schema_error(f"rule {rule_id!r} {bound_key} must be an integer >= 1")
            normalized[bound_key] = val

    if "gpu_memory_gib_min" in raw_when:
        val = raw_when["gpu_memory_gib_min"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 1:
            raise _schema_error(f"rule {rule_id!r} gpu_memory_gib_min must be a number >= 1")
        normalized["gpu_memory_gib_min"] = float(val)

    if "engine_version" in raw_when:
        val = raw_when["engine_version"]
        if not isinstance(val, str) or not val.strip():
            raise _schema_error(f"rule {rule_id!r} engine_version must be a non-empty string")
        try:
            SpecifierSet(val)
        except InvalidSpecifier as exc:
            raise _schema_error(
                f"rule {rule_id!r} engine_version is not a valid PEP 440 specifier: {val!r}",
                found=str(exc),
            ) from exc
        normalized["engine_version"] = val

    if "workload" in raw_when:
        normalized["workload"] = _as_str_tuple(
            raw_when["workload"], field="workload", allowed=VALID_WORKLOADS
        )

    return normalized


def _validate_set(
    rule_id: str,
    raw_set: Any,
    engine: Engine,
) -> tuple[dict[str, FlagValue], dict[str, str]]:
    if not isinstance(raw_set, dict) or not raw_set:
        raise _schema_error(f"rule {rule_id!r} 'set' must be a non-empty table")
    unknown_sections = sorted(set(raw_set) - {"flags", "env"})
    if unknown_sections:
        raise _schema_error(
            f"rule {rule_id!r} 'set' has unknown keys: {', '.join(unknown_sections)}",
            found=", ".join(unknown_sections),
        )

    flags: dict[str, FlagValue] = {}
    if "flags" in raw_set:
        raw_flags = raw_set["flags"]
        if not isinstance(raw_flags, dict) or not raw_flags:
            raise _schema_error(f"rule {rule_id!r} set.flags must be a non-empty table")
        for key, value in raw_flags.items():
            if not isinstance(key, str) or not _FLAG_RE.match(key):
                raise _schema_error(f"rule {rule_id!r} invalid flag name: {key!r}")
            if key not in engine.flag_allowlist:
                raise _schema_error(
                    f"rule {rule_id!r} sets flag {key!r} not in {engine.name} flag_allowlist",
                    found=key,
                )
            if not isinstance(value, (str, int, float, bool)):
                raise _schema_error(
                    f"rule {rule_id!r} flag {key!r} has unsupported type {type(value).__name__}"
                )
            flags[key] = value

    env: dict[str, str] = {}
    if "env" in raw_set:
        raw_env = raw_set["env"]
        if not isinstance(raw_env, dict) or not raw_env:
            raise _schema_error(f"rule {rule_id!r} set.env must be a non-empty table")
        for key, value in raw_env.items():
            if not isinstance(key, str) or not _ENV_RE.match(key):
                raise _schema_error(f"rule {rule_id!r} invalid env name: {key!r}")
            if key not in engine.env_allowlist:
                raise _schema_error(
                    f"rule {rule_id!r} sets env {key!r} not in {engine.name} env_allowlist",
                    found=key,
                )
            if not isinstance(value, str):
                raise _schema_error(
                    f"rule {rule_id!r} env {key!r} must be a string, got {type(value).__name__}"
                )
            env[key] = value

    if not flags and not env:
        raise _schema_error(f"rule {rule_id!r} must set at least one flag or env var")

    return dict(sorted(flags.items())), dict(sorted(env.items()))


def validate_rules_document(doc: Mapping[str, Any], engine: Engine) -> list[Rule]:
    """Validate a parsed TOML rule document against schema and engine allowlists."""
    unknown_top = sorted(set(doc) - {"rule"})
    if unknown_top:
        raise _schema_error(
            f"Unknown top-level keys in rules file: {', '.join(unknown_top)}",
            found=", ".join(unknown_top),
        )
    raw_rules = doc.get("rule")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise _schema_error("Rules file must define at least one [[rule]] entry")

    seen_ids: set[str] = set()
    rules: list[Rule] = []
    required_keys = {"id", "when", "set", "reason", "since"}

    for idx, entry in enumerate(raw_rules):
        if not isinstance(entry, dict):
            raise _schema_error(f"Rule entry #{idx} must be a table")
        missing = sorted(required_keys - set(entry))
        if missing:
            raise _schema_error(
                f"Rule entry #{idx} missing required keys: {', '.join(missing)}",
                found=", ".join(missing),
            )
        extra = sorted(set(entry) - required_keys)
        if extra:
            raise _schema_error(
                f"Rule entry #{idx} has unknown keys: {', '.join(extra)}",
                found=", ".join(extra),
            )

        rule_id = entry["id"]
        if not isinstance(rule_id, str) or not _ID_RE.match(rule_id):
            raise _schema_error(f"Rule id must be kebab-case: {rule_id!r}")
        if rule_id in seen_ids:
            raise _schema_error(f"Duplicate rule id: {rule_id!r}", found=rule_id)
        seen_ids.add(rule_id)

        since = entry["since"]
        if not isinstance(since, str) or not _SEMVER_RE.match(since):
            raise _schema_error(f"Rule {rule_id!r} since must be semver (X.Y.Z): {since!r}")

        reason = _validate_reason(rule_id, entry["reason"])
        when = _validate_when(rule_id, entry["when"])
        flags, env = _validate_set(rule_id, entry["set"], engine)

        rules.append(
            Rule(
                id=rule_id,
                when=when,
                flags=flags,
                env=env,
                reason=reason,
                since=since,
                engine_name=engine.name,
            )
        )
    return rules


def load_rules(engine: Engine | str, *, rules_path: Path | None = None) -> list[Rule]:
    """Load and validate built-in (or custom) TOML rules for an engine."""
    resolved_engine = get_engine(engine) if isinstance(engine, str) else engine
    try:
        if rules_path is not None:
            raw_bytes = rules_path.read_bytes()
        else:
            resource = (
                importlib.resources.files("jetwing")
                .joinpath("rules")
                .joinpath(f"{resolved_engine.name}.toml")
            )
            raw_bytes = resource.read_bytes()
    except OSError as exc:
        raise UserError(
            message=f"Could not read rules file for engine {resolved_engine.name!r}",
            expected=f"Readable rules TOML for {resolved_engine.name}",
            found=str(exc),
            next_command="Reinstall jetwing or pass a valid rules path.",
        ) from exc

    try:
        doc = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise _schema_error(f"Failed to parse rules TOML: {exc}", found=str(exc)) from exc

    return validate_rules_document(doc, resolved_engine)


def _rule_matches(
    rule: Rule,
    *,
    shape: ModelShape,
    gpu: GpuInfo,
    engine_version: str | None,
    workload: Workload,
) -> bool:
    when = rule.when
    if "model_kind" in when and shape.kind != when["model_kind"]:
        return False
    if "attention_kind" in when and shape.attention_kind != when["attention_kind"]:
        return False
    if "quantization" in when:
        model_quant = (shape.quantization_method or "none").lower()
        allowed_quants = {q.lower() for q in when["quantization"]}
        if model_quant not in allowed_quants:
            return False
    if "gpu_family" in when and gpu.family not in when["gpu_family"]:
        return False
    if "gpu_count_min" in when and gpu.count < when["gpu_count_min"]:
        return False
    if "gpu_count_max" in when and gpu.count > when["gpu_count_max"]:
        return False
    if "gpu_memory_gib_min" in when and gpu.memory_gib < when["gpu_memory_gib_min"]:
        return False
    if "workload" in when and workload not in when["workload"]:
        return False
    if "engine_version" in when:
        if engine_version is None:
            return False
        try:
            parsed_ver = Version(engine_version)
        except InvalidVersion:
            return False
        if parsed_ver not in SpecifierSet(when["engine_version"]):
            return False
    return True


def _validate_overrides(
    overrides: Mapping[str, FlagValue],
    engine: Engine | None,
) -> tuple[dict[str, FlagValue], dict[str, str]]:
    override_flags: dict[str, FlagValue] = {}
    override_env: dict[str, str] = {}

    for key in sorted(overrides):
        value = overrides[key]
        if key.startswith("--"):
            if not _FLAG_RE.match(key):
                raise UserError(
                    message=f"Invalid override flag name: {key!r}",
                    expected="CLI flag starting with '--'",
                    found=key,
                    next_command="Check flag spelling against the engine allowlist.",
                )
            if engine is not None and key not in engine.flag_allowlist:
                raise UserError(
                    message=f"Override flag {key!r} is not in {engine.name} flag allowlist",
                    expected=f"One of: {', '.join(sorted(engine.flag_allowlist))}",
                    found=key,
                    next_command=f"Use only verified {engine.name} flags.",
                )
            override_flags[key] = value
        else:
            if not _ENV_RE.match(key):
                raise UserError(
                    message=f"Invalid override key: {key!r}",
                    expected="CLI flag ('--...') or uppercase environment variable name",
                    found=key,
                    next_command="Pass valid flag or environment variable names.",
                )
            if engine is not None and key not in engine.env_allowlist:
                raise UserError(
                    message=f"Override env {key!r} is not in {engine.name} env allowlist",
                    expected=f"One of: {', '.join(sorted(engine.env_allowlist))}",
                    found=key,
                    next_command=f"Use only verified {engine.name} environment variables.",
                )
            override_env[key] = str(value)

    return override_flags, override_env


def evaluate_rules(
    rules: Sequence[Rule],
    *,
    shape: ModelShape,
    gpu: GpuInfo,
    engine_version: str | None,
    workload: Workload,
    overrides: Mapping[str, FlagValue] | None = None,
    engine: Engine | None = None,
) -> EvalResult:
    """Evaluate ordered rules against model, GPU, engine version, and workload.

    Explicit overrides take precedence first, followed by first matching rule per key.
    """
    if workload not in VALID_WORKLOADS:
        raise UserError(
            message=f"Unsupported workload: {workload!r}",
            expected=f"One of: {', '.join(sorted(VALID_WORKLOADS))}",
            found=str(workload),
            next_command="Pass --workload with chat, long, or batch.",
        )

    resolved_engine = engine
    if resolved_engine is None and rules and rules[0].engine_name:
        resolved_engine = get_engine(rules[0].engine_name)

    flags: dict[str, FlagValue] = {}
    env: dict[str, str] = {}
    decisions_map: dict[tuple[Literal["flag", "env"], str], Decision] = {}

    if overrides:
        ov_flags, ov_env = _validate_overrides(overrides, resolved_engine)
        for key, value in ov_flags.items():
            flags[key] = value
            decisions_map[("flag", key)] = Decision(
                kind="flag",
                key=key,
                value=value,
                rule_id="override",
                reason="Explicit override.",
            )
        for key, value in ov_env.items():
            env[key] = value
            decisions_map[("env", key)] = Decision(
                kind="env",
                key=key,
                value=value,
                rule_id="override",
                reason="Explicit override.",
            )

    matches: list[RuleMatch] = []
    for rule in rules:
        if not _rule_matches(
            rule,
            shape=shape,
            gpu=gpu,
            engine_version=engine_version,
            workload=workload,
        ):
            continue

        applied_flags: list[str] = []
        overridden_flags: list[str] = []
        for key in sorted(rule.flags):
            if key in flags:
                overridden_flags.append(key)
            else:
                val = rule.flags[key]
                flags[key] = val
                applied_flags.append(key)
                decisions_map[("flag", key)] = Decision(
                    kind="flag",
                    key=key,
                    value=val,
                    rule_id=rule.id,
                    reason=rule.reason,
                )

        applied_env: list[str] = []
        overridden_env: list[str] = []
        for key in sorted(rule.env):
            if key in env:
                overridden_env.append(key)
            else:
                val_str = rule.env[key]
                env[key] = val_str
                applied_env.append(key)
                decisions_map[("env", key)] = Decision(
                    kind="env",
                    key=key,
                    value=val_str,
                    rule_id=rule.id,
                    reason=rule.reason,
                )

        matches.append(
            RuleMatch(
                rule_id=rule.id,
                reason=rule.reason,
                applied_flags=tuple(applied_flags),
                applied_env=tuple(applied_env),
                overridden_flags=tuple(overridden_flags),
                overridden_env=tuple(overridden_env),
            )
        )

    sorted_flags = dict(sorted(flags.items()))
    sorted_env = dict(sorted(env.items()))
    sorted_decisions = [decisions_map[key] for key in sorted(decisions_map)]
    return EvalResult(
        flags=sorted_flags,
        env=sorted_env,
        decisions=sorted_decisions,
        matches=matches,
    )
