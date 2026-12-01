.PHONY: install lint format type test test-gpu docs docs-serve check

install:
	uv sync --all-extras --all-groups

lint:
	uv run ruff check src tests && uv run ruff format --check src tests

format:
	uv run ruff format src tests

type:
	uv run mypy src tests

test:
	uv run pytest --cov=jetwing --cov-report=term-missing --cov-fail-under=90

test-gpu:
	uv run pytest -m gpu --allow-hosts=127.0.0.1,localhost

docs:
	uv run mkdocs build --strict

docs-serve:
	uv run mkdocs serve

check: lint type test
