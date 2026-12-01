# Roadmap

`jetwing` ships without stubs or partial features. Capabilities that are not implemented and tested in the current release series are tracked here.

## Planned Work

### Multi-Node Serving Wings
- Add wing templates for multi-node pipeline parallel and data-parallel deployments (Ray / Slurm / Kubernetes Job launchers) while keeping single-node POSIX `launch.sh` deterministic and self-contained.

### Real Hardware Reference Reports
- Record real H100, H200, and B200 runs with `jetwing gen`, `jetwing tune`, and `jetwing bench --baseline` and commit verified `REPORT.md` files under `examples/` (starting with `examples/qwen3-30b-a3b-h100-vllm/REPORT.md`).

### Speculative Decoding Rules
- Verify upstream speculative decoding flags (EAGLE, MTP, draft-model) for vLLM and SGLang and add workload-scoped rules with benchmark evidence.

### Blackwell Quantization Rules (SM 10.0 / 10.3)
- Record and verify FP8 and NVFP4 kernel tuning rules and MoE config filename patterns on B200 and B300 GPUs as upstream Triton and FlashInfer kernels stabilize.

### Additional Model Architectures
- Expand `parse_model_config` in `src/jetwing/model.py` as new dense and MoE Hugging Face architectures stabilize, always backed by real `config.json` fixtures in `tests/fixtures/configs/`.

## Proposing Roadmap Items

Open a [Feature Request](https://github.com/Iturintel/jetwing/issues/new/choose) or start a thread in [GitHub Discussions](https://github.com/Iturintel/jetwing/discussions). Architectural changes follow the ADR process in [GOVERNANCE.md](https://github.com/Iturintel/jetwing/blob/main/GOVERNANCE.md).
