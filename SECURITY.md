# Security Policy

## Supported Versions

Security fixes are released on the latest minor release series.

| Version | Supported |
| --- | --- |
| `0.1.x` (latest) | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Report security vulnerabilities privately using GitHub Private Vulnerability Reporting:

<https://github.com/Iturintel/jetwing/security/advisories/new>

Do not open a public GitHub issue or pull request for an undisclosed vulnerability.

If GitHub private reporting is unavailable, email the lead maintainer listed in [MAINTAINERS.md](MAINTAINERS.md) (`danielckv@gmail.com`) with the subject line `[SECURITY] jetwing: <short summary>`.

## Response Timeline

- **Acknowledgment**: within 3 business days.
- **Initial triage and severity assessment**: within 7 business days.
- **Fix target**: within 30 days for high/critical issues, or coordinated disclosure if an upstream engine fix is required.

## Security Scope

The following areas are explicitly in scope for security reports:

1. **Agent mode API key handling**: `ANTHROPIC_API_KEY` handling, ensuring credentials are never written into `wing.toml`, generated scripts, `REPORT.md`, or logs, and ensuring agent mode never sends model weights, user prompts, or arbitrary local files to the Anthropic API.
2. **Generated shell scripts**: Command injection, unsafe quoting, or untrusted input interpolation in `launch.sh`, `env.sh`, and `bench.sh` when model IDs, paths, or flag values contain shell metacharacters.
3. **Plugin loading and entry points**: Execution boundaries of the generated `jetwing_moe_guard` plugin installed into `vllm.general_plugins` or `sglang.srt.plugins`, and ensuring `VLLM_PLUGINS` / `SGLANG_PLUGINS` allowlists are preserved safely.
4. **Remote script fetching during `jetwing tune`**: Integrity verification (exact release tag URL and SHA-256 recording) when downloading upstream tuner scripts from GitHub.
5. **Model configuration parsing**: Denial of service or unsafe deserialization when parsing untrusted Hugging Face `config.json` files.

## Out of Scope

- Vulnerabilities inside vLLM, SGLang, PyTorch, Triton, or CUDA drivers themselves (report those directly to their respective upstream security teams).
- Denial of service requiring local write access to the machine already running `jetwing`.
