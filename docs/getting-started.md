# Getting Started

## Prerequisites

- Python `3.10` or newer
- For generating wings offline or on a workstation: no GPU or engine installation is required (pass `--gpu h100`, `--gpu h200`, `--gpu a100`, etc.)
- For tuning and benchmarking on a server: an NVIDIA GPU (`nvidia-smi`) with your target serving engine installed (`vllm` `>=0.10.0,<1.0.0` or `sglang` `>=1.0.0,<2.0.0`)

## Installation

Install the core package:

```sh
pip install jetwing
```

Or with `uv`:

```sh
uv tool install jetwing
```

To enable optional Claude-powered experiment orchestration (`jetwing agent`):

```sh
pip install "jetwing[agent]"
```

Verify installation and environment detection:

```sh
jetwing --version
jetwing doctor
```

## Generate a Wing

Generate a vLLM wing for `Qwen/Qwen3-30B-A3B` targeting an H100 GPU:

```sh
jetwing gen Qwen/Qwen3-30B-A3B --engine vllm --gpu h100 --workload chat --out ./qwen3-h100
```

You can also pass a local `config.json` path (or local model directory) for completely offline generation:

```sh
jetwing gen ./config.json --engine vllm --gpu h100 --out ./qwen3-h100
```

Inspect every rule match, winning flag, and generated file check:

```sh
jetwing doctor ./qwen3-h100
```

## Tune MoE Kernels (MoE Models Only)

On a GPU host with `vllm` or `sglang` installed, run the engine's MoE kernel tuner for the exact shape recorded in `wing.toml`:

```sh
jetwing tune ./qwen3-h100
```

For dense models (such as `meta-llama/Llama-3.1-8B-Instruct`), `jetwing tune` exits with code `1` and explains that dense models have no MoE kernels to tune.

## Benchmark Against Baseline

Benchmark the wing against an unconfigured baseline server and write `REPORT.md`:

```sh
jetwing bench ./qwen3-h100 --baseline --concurrency 1,8,32,64
```

`REPORT.md` records installed versions, GPU hardware, exact command lines, whether the engine emitted its missing-MoE-config warning, and comparison tables for output throughput, request throughput, TTFT (p50/p99), and ITL (p50/p99).

## Launch in Production

Once you have reviewed `wing.toml` and `REPORT.md`, launch the server directly with POSIX `sh`:

```sh
./qwen3-h100/launch.sh
```

Next, read [Wings](concepts/wings.md) to inspect every file inside the directory.
