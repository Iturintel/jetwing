# jetwing

Tuned launch kits for vLLM and SGLang, per model and per GPU, with the benchmark to prove them.

[![CI](https://github.com/Iturintel/jetwing/actions/workflows/ci.yml/badge.svg)](https://github.com/Iturintel/jetwing/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/jetwing.svg)](https://pypi.org/project/jetwing/)
[![Python versions](https://img.shields.io/pypi/pyversions/jetwing.svg)](https://pypi.org/project/jetwing/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Docs](https://github.com/Iturintel/jetwing/actions/workflows/docs.yml/badge.svg)](https://iturintel.github.io/jetwing/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Iturintel/jetwing/badge)](https://scorecard.dev/viewer/?platform=github.com/Iturintel/jetwing)

## Quick Start

Install `jetwing` (`pip install jetwing` or `uv tool install jetwing`), then generate, tune, and benchmark a launch kit ("wing"):

```sh
jetwing gen Qwen/Qwen3-30B-A3B --engine vllm --gpu h100 --out ./wing
jetwing tune ./wing
jetwing bench ./wing --baseline
```

1. `jetwing gen` reads the model's Hugging Face `config.json`, evaluates data-driven engine rules, and writes a deterministic wing directory.
2. `jetwing tune` runs the installed engine's own MoE kernel tuner for that exact `(E, N, device_name, dtype, block_shape)` shape and places the tuned JSON where the engine loads it.
3. `jetwing bench --baseline` benchmarks the unconfigured engine and the wing across concurrencies and writes `REPORT.md` comparing throughput and tail latency.

## What Is a Wing

A wing is a self-contained directory generated from a model shape, target GPU, engine, and workload profile. Identical inputs produce a byte-identical wing: sorted keys, LF line endings, and zero timestamps, hostnames, or absolute paths inside the wing.

| File / Directory | Purpose |
| --- | --- |
| `launch.sh` | POSIX `sh` launch script; sources `env.sh`, installs `plugin/` if absent, sets `VLLM_TUNED_CONFIG_FOLDER` or `SGLANG_MOE_CONFIG_DIR`, and launches the server with one flag per line annotated with `# rule: <rule-id>` |
| `env.sh` | POSIX `sh` environment exports for persistent Triton/TorchInductor/FlashInfer/CUDA caches plus rule-selected engine env vars with `# rule: <rule-id>` comments |
| `wing.toml` | Machine-readable manifest (`schema_version = 1`) recording inputs, parsed model shape, GPU info, expected MoE config paths, tuner script SHA-256 metadata, and every `[[decision]]` |
| `moe_configs/` | Directory holding tuned MoE kernel JSON files (for SGLang, pre-seeded with the installed bundled `configs/triton_*/` tree so `SGLANG_MOE_CONFIG_DIR` does not hide other kernels) |
| `plugin/` | Minimal installable startup guard (`jetwing_moe_guard`) registered on `vllm.general_plugins` or `sglang.srt.plugins` that fails fast if an expected MoE config file is missing |
| `bench.sh` | Reproducible POSIX `sh` benchmark script invoking `vllm bench serve` or `sglang.benchmark.serving` with configurable `CONCURRENCY`, `NUM_PROMPTS`, `INPUT_LEN`, `OUTPUT_LEN`, `HOST`, and `PORT` |
| `REPORT.md` | Written by `jetwing bench`; contains run metadata (timestamp, host, installed versions), exact commands, missing-MoE warning checks, and baseline-vs-wing metric tables |

## How Rules Work

Engine tuning decisions live as plain TOML data in [`src/jetwing/rules/vllm.toml`](src/jetwing/rules/vllm.toml) and [`src/jetwing/rules/sglang.toml`](src/jetwing/rules/sglang.toml), validated against [`src/jetwing/rules/schema.json`](src/jetwing/rules/schema.json).

- **Data, not hidden branches**: Rules match on parsed model shape (`dense`/`moe`, `mha`/`gqa`/`mla`, dtype, quantization), GPU family, engine version specifier, and workload (`chat`, `long`, `batch`).
- **First-match precedence**: Rules are evaluated in file order; the first matching rule wins per flag or environment variable.
- **Verified allowlists**: Every flag and env var set by a rule or override is checked against an allowlist verified against the upstream engine source.
- **Auditable provenance**: Every rule carries a `reason` citing an upstream URL, a local evidence document, or `UNMEASURED`. Run `jetwing doctor ./wing` to inspect every matched rule and winning decision.

## Supported Engines and GPUs

`jetwing` does not install or vendor vLLM or SGLang. It detects installed packages via `importlib.metadata` and verifies every engine fact against upstream source.

### Engines

| Engine | Supported Version Range | Verified Upstream Tag | MoE Config Dir Env | Plugin Entry-Point Group |
| --- | --- | --- | --- | --- |
| vLLM | `>=0.10.0,<1.0.0` | `v0.34.0` | `VLLM_TUNED_CONFIG_FOLDER` | `vllm.general_plugins` |
| SGLang | `>=1.0.0,<2.0.0` | `v1.0.0` | `SGLANG_MOE_CONFIG_DIR` | `sglang.srt.plugins` |

### GPUs

| GPU | Memory | Architecture | Compute Capability |
| --- | --- | --- | --- |
| NVIDIA A100 | 40 GB / 80 GB | Ampere | SM 8.0 |
| NVIDIA L4 | 24 GB (23,034 MiB) | Ada | SM 8.9 |
| NVIDIA L40S | 48 GB (46,068 MiB) | Ada | SM 8.9 |
| NVIDIA H100 | 80 GB HBM3 | Hopper | SM 9.0 |
| NVIDIA H200 | 141 GB HBM3e | Hopper | SM 9.0 |
| NVIDIA B200 | 180 GB | Blackwell | SM 10.0 |
| NVIDIA B300 | 275 GB | Blackwell | SM 10.3 |

## Agent Mode

Optional Claude-powered experiment orchestration is available via the `agent` extra:

```sh
pip install "jetwing[agent]"
export ANTHROPIC_API_KEY="sk-ant-..."
jetwing agent Qwen/Qwen3-30B-A3B --engine vllm --gpu h100 --out ./experiments --max-usd 5 --max-runs 12
```

- **Default model**: `claude-opus-5-5` (override with `--model`).
- **Hard caps**: Stops before exceeding `--max-usd` (default `$5.00`) or `--max-runs` (default `12`), and prints total spend and measurements on exit.
- **Narrow tool surface**: The model can only call allowlist-validated `generate_variant`, `tune`, `benchmark`, and `read_report`. It has no shell, file-write, or network tools, and never receives model weights, user traffic prompts, or arbitrary local files.
- **Deterministic Python selection**: Python—not the LLM—selects the winning wing from measured benchmark JSON: highest `output_throughput` at the primary concurrency among candidates where no metric at any concurrency regresses by more than 2% versus baseline.

## What jetwing Does Not Do

- **No engine vendoring or replacement**: `jetwing` runs the vLLM or SGLang installation already on your machine and invokes their own MoE tuners and benchmark harnesses.
- **No cluster scheduling or autoscaling**: Wings target single-node serving launches (`launch.sh`), leaving Kubernetes, Ray, or Slurm orchestration to your deployment layer.
- **No hidden kernel compilation or custom CUDA ops**: All kernels come from your installed engine, PyTorch, Triton, and FlashInfer.
- **No telemetry**: `jetwing` sends nothing anywhere except:
  1. **Hugging Face** (to fetch `config.json` when given a Hub model ID),
  2. **PyPI or GitHub** (to fetch an engine's tuner script at the installed engine's exact release tag, only when the installed wheel does not include it), and
  3. **The Anthropic API** (only when you explicitly run `jetwing agent`).

## Roadmap

Planned work not yet shipped in `0.1.x` (see [docs/community/roadmap.md](docs/community/roadmap.md)):

- Multi-node pipeline/data-parallel wing templates
- Real hardware reference runs committed under `examples/` once recorded on H100/H200/B200 hardware
- Speculative decoding rule families for vLLM and SGLang
- Automated FP8/NVFP4 quantization rule verification on Blackwell (SM 10.0 / 10.3)

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the 4-command `uv` setup, Makefile targets, Conventional Commits, DCO sign-off (`git commit -s`), and how to submit new rules or engine version updates. Full documentation is hosted at <https://iturintel.github.io/jetwing/>.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.
