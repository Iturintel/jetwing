# jetwing

**Tuned launch kits for vLLM and SGLang, per model and per GPU, with the benchmark to prove them.**

`jetwing` reads a Hugging Face model's `config.json`, detects or accepts a target NVIDIA GPU, evaluates versioned TOML engine rules, and emits a deterministic launch kit called a **wing**. For Mixture-of-Experts (MoE) models, `jetwing` drives the installed engine's own Triton kernel tuner, wires the resulting config directory into the launch script, installs a fail-fast startup guard plugin, and benchmarks the wing against an unconfigured baseline.

## Core Workflow

```sh
jetwing gen Qwen/Qwen3-30B-A3B --engine vllm --gpu h100 --out ./wing
jetwing tune ./wing
jetwing bench ./wing --baseline
```

1. **`jetwing gen`** writes a byte-identical wing (`launch.sh`, `env.sh`, `wing.toml`, `moe_configs/`, `plugin/`, `bench.sh`).
2. **`jetwing tune`** runs the engine's own MoE tuner at the installed engine's release tag and installs the tuned JSON at the exact filename the engine expects.
3. **`jetwing bench --baseline`** runs the engine's benchmark harness against both an unconfigured server and the wing, writing `REPORT.md` with signed deltas for throughput and tail latency.

## Design Guarantees

- **Upstream facts verified from source**: Every MoE filename template, device-name normalizer, env var, CLI flag, plugin group, and benchmark JSON key lives in `src/jetwing/engines/vllm.py` or `src/jetwing/engines/sglang.py` with the upstream file path and release tag.
- **Deterministic output**: Identical inputs produce byte-identical wings with sorted keys, LF endings, and no timestamps, hostnames, or absolute paths. Run metadata belongs only in `REPORT.md`.
- **Small dependency surface**: Core runtime depends only on `huggingface_hub`, `packaging`, and `tomli` (on Python 3.10). vLLM and SGLang are never dependencies.
- **Zero telemetry**: `jetwing` talks only to Hugging Face (for `config.json`), PyPI/GitHub (for a missing tuner script at the installed engine's exact tag), and Anthropic (only when running `jetwing agent`).

## Where to Go Next

- [Getting Started](getting-started.md) — install `jetwing` and generate your first wing.
- [Wings](concepts/wings.md) — inspect every file inside a generated wing.
- [Rules](concepts/rules.md) — understand how TOML rules match models, GPUs, and workloads.
- [MoE Tuning](concepts/moe-tuning.md) — see how vLLM and SGLang locate tuned Triton MoE configs.
- [CLI Reference](reference/cli.md) — complete flags, defaults, and exit codes generated from `argparse`.
- [Architecture Decisions](adr/0001-rules-as-data.md) — why `jetwing` is designed the way it is.
