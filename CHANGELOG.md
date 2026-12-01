# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Releases and entries are maintained by [release-please](https://github.com/googleapis/release-please).

## [0.1.1](https://github.com/Iturintel/jetwing/compare/v0.1.0...v0.1.1) (2026-12-01)


### Features

* **agent:** add optional Anthropic tool-runner tuning agent ([632e3b8](https://github.com/Iturintel/jetwing/commit/632e3b802eb24c069bc503778f13a4af2a214930))
* **bench,report:** add serving benchmark runner and Markdown report generator ([f3efa0d](https://github.com/Iturintel/jetwing/commit/f3efa0d870a77858e9c15a632e35aebe8c91e412))
* **cli:** add CLI entry point with gen and doctor commands ([fdf80da](https://github.com/Iturintel/jetwing/commit/fdf80dac441f8b842840a0504be6f5dee02ccb81))
* **engines,rules:** add vLLM and SGLang adapters and data-driven rules ([2fb399c](https://github.com/Iturintel/jetwing/commit/2fb399c74e353f3d284e3afc0ccc6d7a3fa20f61))
* **plugin:** add startup-check MoE config guard plugin template ([b860180](https://github.com/Iturintel/jetwing/commit/b860180c6450b386a2f8c53cb8db54c248e1cf93))
* **probe,model:** add GPU detection and model shape parser ([4f58a62](https://github.com/Iturintel/jetwing/commit/4f58a62e933008c3517b63176f0f12cc151dcd33))
* **tune:** add MoE kernel tuning runner for vLLM and SGLang ([00edfbb](https://github.com/Iturintel/jetwing/commit/00edfbb70ac9dabe028e7cbde7f0cde6a1478c4d))
* **wing:** add deterministic wing generator and script templates ([8387c1f](https://github.com/Iturintel/jetwing/commit/8387c1fe383fd4e95eb73ebdfbea0e261d3f9a21))


### Documentation

* add MkDocs Material site, guides, ADRs, and CLI/API references ([a4467cb](https://github.com/Iturintel/jetwing/commit/a4467cbd158dced290a8f4e3fd9a0629a6526d68))
* add README, Apache-2.0 license, and open-source community files ([e3d0c0e](https://github.com/Iturintel/jetwing/commit/e3d0c0ee2ef5c1953302af047978c652a0289e36))

## [Unreleased]

### Added

- Initial `jetwing` CLI with `gen`, `tune`, `bench`, `doctor`, and `agent` subcommands.
- Deterministic wing generator producing `launch.sh`, `env.sh`, `wing.toml`, `moe_configs/`, `plugin/`, and `bench.sh`.
- Engine adapters for vLLM (`>=0.10.0,<1.0.0`, verified against `v0.34.0`) and SGLang (`>=1.0.0,<2.0.0`, verified against `v1.0.0`).
- Data-driven TOML rule engine validated against `src/jetwing/rules/schema.json`.
- Startup MoE guard plugin registered under `vllm.general_plugins` and `sglang.srt.plugins`.
- Benchmark runner and `REPORT.md` renderer comparing baseline and wing metrics.
- Optional Claude-powered agent mode (`pip install "jetwing[agent]"`) with USD spend cap, run cap, and deterministic Python wing selection.
- MkDocs Material documentation site and community files.
