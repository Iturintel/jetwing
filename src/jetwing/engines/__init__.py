"""Engine registry for vLLM and SGLang."""

from __future__ import annotations

from jetwing.engines.base import BenchMetrics, Engine, FlagValue
from jetwing.engines.sglang import SglangEngine
from jetwing.engines.vllm import VllmEngine
from jetwing.errors import UserError

_ENGINES: dict[str, Engine] = {
    "sglang": SglangEngine(),
    "vllm": VllmEngine(),
}


def list_engines() -> tuple[str, ...]:
    """Return sorted supported engine names."""
    return tuple(sorted(_ENGINES))


def get_engine(name: str) -> Engine:
    """Return the Engine adapter for the given engine name."""
    key = name.strip().lower()
    engine = _ENGINES.get(key)
    if engine is None:
        known = ", ".join(list_engines())
        raise UserError(
            message=f"Unknown engine: {name!r}",
            expected=f"One of: {known}",
            found=name,
            next_command=f"Pass --engine with one of: {known}",
        )
    return engine


__all__ = [
    "BenchMetrics",
    "Engine",
    "FlagValue",
    "SglangEngine",
    "VllmEngine",
    "get_engine",
    "list_engines",
]
