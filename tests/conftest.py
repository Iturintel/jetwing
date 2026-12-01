"""Shared pytest fixtures for jetwing tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
CONFIGS_DIR = FIXTURES_DIR / "configs"
UPSTREAM_DIR = FIXTURES_DIR / "upstream"
GOLDEN_DIR = FIXTURES_DIR / "golden"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Return the root ``tests/fixtures`` directory."""
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def configs_dir() -> Path:
    """Return the ``tests/fixtures/configs`` directory."""
    return CONFIGS_DIR


@pytest.fixture(scope="session")
def upstream_dir() -> Path:
    """Return the ``tests/fixtures/upstream`` directory."""
    return UPSTREAM_DIR


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    """Return the ``tests/fixtures/golden`` directory."""
    return GOLDEN_DIR


def load_fixture_config(filename: str) -> dict[str, Any]:
    """Load a checked-in Hugging Face ``config.json`` fixture by filename."""
    data = json.loads((CONFIGS_DIR / filename).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data
