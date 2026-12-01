# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Releases and entries are maintained by [release-please](https://github.com/googleapis/release-please).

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
