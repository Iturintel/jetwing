# CLI Reference

<!-- Generated directly from jetwing.cli.build_parser() via docs/hooks.py -->

Tuned launch kits for vLLM and SGLang, per model and per GPU, with the benchmark to prove them.

## Usage

```text
usage: jetwing [-h] [--version] <command> ...
```

## Global Options

| Argument / Option | Default | Description |
| --- | --- | --- |
| `--version` | — | show program's version number and exit |

## Commands

### `jetwing gen`

Read a Hugging Face model config and generate a tuned wing directory.

```text
usage: jetwing gen [-h] --engine {sglang,vllm} [--gpu GPU] [--tp TP]
                   [--workload {chat,long,batch}] [--revision REVISION]
                   [--out OUT]
                   model
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `model` | — | Hugging Face model repo ID or path to a local config.json / model directory. |
| `--engine` `{sglang,vllm}` | — | Target inference engine. |
| `--gpu` `GPU` | `auto` | GPU preset name (e.g. h100, h200, a100, b200) or 'auto' to probe nvidia-smi. |
| `--tp` `TP` | — | Tensor parallel size (defaults to detected GPU count or 1). |
| `--workload` `{chat,long,batch}` | `chat` | Target serving workload profile (default: chat). |
| `--revision` `REVISION` | — | Optional Hugging Face model revision (branch, tag, or commit SHA). |
| `--out` `OUT` | — | Output wing directory path (defaults to ./wing-<model>-<engine>). |

### `jetwing tune`

Tune MoE Triton kernels and place the resulting JSON configs into the wing.

```text
usage: jetwing tune [-h] [--batch-sizes BATCH_SIZES] [--trust-remote-code]
                    wing
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `wing` | — | Path to an existing jetwing wing directory. |
| `--batch-sizes` `BATCH_SIZES` | — | Comma-separated batch sizes (token counts) to tune, e.g. 1,2,4,8,32,64. |
| `--trust-remote-code` | `false` | Forward --trust-remote-code to the engine's tuner script. |

### `jetwing bench`

Start the wing server, sweep concurrencies, and write REPORT.md.

```text
usage: jetwing bench [-h] [--baseline] [--concurrency CONCURRENCY]
                     [--num-prompts NUM_PROMPTS] [--input-len INPUT_LEN]
                     [--output-len OUTPUT_LEN] [--host HOST] [--port PORT]
                     wing
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `wing` | — | Path to an existing jetwing wing directory. |
| `--baseline` | `false` | Also benchmark an untuned clean-environment baseline server for comparison. |
| `--concurrency` `CONCURRENCY` | `1,8,32,64` | Comma-separated concurrency levels to sweep (default: 1,8,32,64). |
| `--num-prompts` `NUM_PROMPTS` | `100` | Number of random prompts per concurrency level (default: 100). |
| `--input-len` `INPUT_LEN` | `512` | Random prompt input length in tokens (default: 512). |
| `--output-len` `OUTPUT_LEN` | `256` | Random prompt output length in tokens (default: 256). |
| `--host` `HOST` | `127.0.0.1` | Host interface for the benchmark server (default: 127.0.0.1). |
| `--port` `PORT` | `8000` | TCP port for the benchmark server (default: 8000). |

### `jetwing doctor`

Report hardware and package diagnostics, rule decisions, and wing file checks.

```text
usage: jetwing doctor [-h] [wing]
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `wing` | — | Optional path to a wing directory to inspect and verify. |

### `jetwing agent`

Generate, tune, and benchmark flag variants within a strict USD and run budget.

```text
usage: jetwing agent [-h] --engine {sglang,vllm} [--gpu GPU] [--tp TP]
                     [--workload {chat,long,batch}] [--out OUT]
                     [--max-usd MAX_USD] [--max-runs MAX_RUNS]
                     [--model API_MODEL]
                     model
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `model` | — | Hugging Face model repo ID or path to a local config.json / model directory. |
| `--engine` `{sglang,vllm}` | — | Target inference engine. |
| `--gpu` `GPU` | `auto` | GPU preset name (e.g. h100, h200, a100, b200) or 'auto' to probe nvidia-smi. |
| `--tp` `TP` | — | Tensor parallel size (defaults to detected GPU count or 1). |
| `--workload` `{chat,long,batch}` | `chat` | Target serving workload profile (default: chat). |
| `--out` `OUT` | — | Output directory for candidate wings (defaults to ./agent-<model>-<engine>). |
| `--max-usd` `MAX_USD` | `5.0` | Maximum Anthropic API spend in USD (default: 5.0). |
| `--max-runs` `MAX_RUNS` | `12` | Maximum benchmark runs including baseline (default: 12). |
| `--model` `API_MODEL` | `claude-opus-5-5` | Anthropic model ID to use (default: claude-opus-5-5). |

## Exit Codes

| Exit Code | Error Class | Meaning |
| --- | --- | --- |
| `0` | — | Command succeeded |
| `1` | `UserError` | Invalid arguments, unknown model architecture, unknown GPU, or disallowed override |
| `2` | `EnvError` | Missing GPU (`nvidia-smi`), missing engine, missing `anthropic` extra, or failed wing verification |
| `3` | `ExecutionError` | Subprocess failure in engine tuner, server startup, or benchmark runner |
