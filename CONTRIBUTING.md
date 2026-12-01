# Contributing to jetwing

Thank you for contributing to `jetwing`. Every pull request, rule proposal, engine compatibility report, and fixture recording helps keep launch kits accurate across vLLM and SGLang releases.

## Development Setup

Install [uv](https://docs.astral.sh/uv/) and run these 4 commands:

```sh
git clone https://github.com/Iturintel/jetwing.git
cd jetwing
uv sync --python 3.12 --all-extras --all-groups
uv run pytest
```

To enable local pre-commit checks on every commit:

```sh
uv run pre-commit install
```

## Makefile Targets

Each target wraps one `uv` command:

| Target | Purpose |
| --- | --- |
| `make install` | Sync virtual environment with all extras and dependency groups (`uv sync --all-extras --all-groups`) |
| `make lint` | Run `ruff check` across source, tests, and docs hooks |
| `make format` | Run `ruff format` |
| `make type` | Run `mypy --strict` on `src/jetwing` |
| `make test` | Run offline unit tests with `--disable-socket` and coverage enforcement |
| `make test-gpu` | Run GPU end-to-end tests marked `@pytest.mark.gpu` |
| `make docs` | Build the MkDocs site with `mkdocs build --strict` |
| `make docs-serve` | Serve the MkDocs site locally with live reload |
| `make check` | Run `lint`, `type`, and `test` in sequence |

Run `make check` and `make docs` before opening a pull request.

## Commit Messages and DCO Sign-off

### Conventional Commits

`jetwing` uses [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) so `release-please` can compute semantic versions and update `CHANGELOG.md` automatically.

Format: `<type>(<optional-scope>): <imperative summary>`

Examples:

```text
feat(rules): add B200 Hopper/Blackwell FP8 KV cache rule for vLLM
fix(sglang): preserve triton_X_Y_Z subdir when copying bundled MoE configs
docs(guides): add SGLang deterministic inference note
test(wing): add golden fixture for DeepSeek-V3 on H200
chore(ci): pin actionlint version
```

Common types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`.

### Developer Certificate of Origin (DCO)

Every commit must include a `Signed-off-by` trailer:

```sh
git commit -s -m "feat(rules): add vLLM chunked prefill rule for long workload"
```

Signing off certifies under the [Developer Certificate of Origin 1.1](https://developercertificate.org/) that you wrote the contribution or have the right to submit it under the Apache-2.0 license. This keeps licensing provenance clear without requiring a separate CLA.

## Adding a Rule

Rules live as data in `src/jetwing/rules/vllm.toml` and `src/jetwing/rules/sglang.toml` and are validated against `src/jetwing/rules/schema.json`. See the full walkthrough in [Writing a Rule](docs/guides/writing-a-rule.md).

Summary of requirements:

1. Every flag or environment variable set by a rule must already exist in the engine adapter's verified allowlist (`src/jetwing/engines/vllm.py` or `src/jetwing/engines/sglang.py`).
2. Every `[[rule]]` entry must include:
   - `id`: unique kebab-case identifier (e.g., `vllm-chat-prefix-and-chunked`).
   - `when`: match criteria (`model_kind`, `attention_kind`, `quantization`, `gpu_family`, `gpu_count_min`, `gpu_count_max`, `gpu_memory_gib_min`, `engine_version`, `workload`).
   - `set`: `flags` and/or `env` key-value mappings.
   - `reason`: a non-empty string citing an upstream URL, a local evidence note `docs/evidence/<rule-id>.md`, or the literal string `UNMEASURED`.
   - `since`: the `jetwing` semver version introducing the rule.
3. Run `make check` to validate both TOML files against `schema.json` and check golden fixtures.

## Adding Support for a New Engine Version

Every upstream engine fact in `src/jetwing/engines/vllm.py` and `src/jetwing/engines/sglang.py` is verified directly from upstream source and carries a comment naming the upstream file path and release tag.

When a new vLLM or SGLang version releases (or when the weekly `upstream-compat.yml` workflow opens an `engine-support` issue):

1. Inspect the upstream release tag for:
   - MoE tuned config filename pattern and device-name normalization
   - Config directory environment variable (`VLLM_TUNED_CONFIG_FOLDER` / `SGLANG_MOE_CONFIG_DIR`)
   - Deterministic / batch-invariant mode flags and env vars
   - Missing-config log warning text
   - Plugin entry-point group and allowlist env var
   - Tuner script path and CLI arguments
   - Benchmark CLI flags and result JSON/JSONL keys
   - CLI flag and env allowlists
2. Update the engine adapter with exact upstream file path and release tag comments.
3. Refresh `tests/fixtures/upstream/<engine>_<tag>_configs.txt` and benchmark result fixtures.
4. Update `supported_versions` in the adapter and the supported engines table in `README.md`.
5. Run `make check` and `make docs`.

## Recording GPU Fixtures

Unit tests run offline with sockets disabled (`--disable-socket`). When you have access to an NVIDIA GPU (A100, L4, L40S, H100, H200, B200, or B300):

1. Run the real benchmark against an installed vLLM or SGLang version using `jetwing bench <wing> --baseline`.
2. Record the raw benchmark output JSON/JSONL under `tests/fixtures/upstream/` with a note in `tests/fixtures/upstream/README.md` stating the exact engine tag, GPU model, and command line.
3. For end-to-end validation on hardware, run `make test-gpu`.
4. Never commit synthetic numbers disguised as a real GPU run in `examples/`.

## Review Expectations

- **Initial response**: Maintainers aim to triage new issues and pull requests within 3 business days.
- **CI gates**: All checks (`ruff check`, `ruff format --check`, `mypy --strict`, `pytest` with >= 90% coverage on `src/jetwing`, rule schema check, no-stubs grep, wheel smoke test, and `mkdocs build --strict`) must pass before merge.
- **No stubs**: `src/` must contain zero `TODO`, `FIXME`, `XXX`, `NotImplementedError`, or placeholder `pass` blocks.

## Issue Labels

| Label | Meaning |
| --- | --- |
| `bug` | Reproducible defect in code, scripts, or packaging |
| `enhancement` | New feature or CLI improvement |
| `rule` | New or updated tuning rule in `vllm.toml` or `sglang.toml` |
| `engine-support` | New vLLM/SGLang version support or upstream compatibility change |
| `docs` | Documentation site, README, or ADR updates |
| `good first issue` | Self-contained task suitable for first-time contributors |
| `help wanted` | Open task where community pull requests are welcome |

## First-Time Contributors

Good places to start:

- Check open issues labelled [`good first issue`](https://github.com/Iturintel/jetwing/labels/good%20first%20issue) or [`help wanted`](https://github.com/Iturintel/jetwing/labels/help%20wanted).
- Add a model architecture parser test in `tests/unit/test_model.py` using a real Hugging Face `config.json`.
- Propose a rule backed by an upstream link or benchmark run using the **Rule Proposal** issue template.
- Improve worked examples or troubleshooting notes in `docs/`.
