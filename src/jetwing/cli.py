"""Command-line interface for jetwing."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from jetwing import __version__
from jetwing.agent import DEFAULT_AGENT_MODEL, run_agent
from jetwing.bench import run_bench
from jetwing.engines import get_engine, list_engines
from jetwing.errors import EnvError, JetwingError, UserError
from jetwing.probe import detect_gpu, detect_versions
from jetwing.rules import Workload
from jetwing.tune import tune_wing
from jetwing.wing import generate_wing, load_wing, verify_wing_files

_WORKLOAD_CHOICES: tuple[str, ...] = ("chat", "long", "batch")


def _slugify_model(model: str) -> str:
    candidate = Path(model).stem if Path(model).exists() else model
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", candidate).strip("-").lower()
    return slug or "model"


def _parse_int_csv(raw: str, *, flag_name: str) -> list[int]:
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    if not tokens:
        raise UserError(
            message=f"Empty integer list for {flag_name}.",
            expected=f"Comma-separated positive integers for {flag_name}",
            found=repr(raw),
            next_command=f"Pass one or more positive integers, e.g. {flag_name} 1,8,32,64",
        )
    values: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError as exc:
            raise UserError(
                message=f"Invalid integer {token!r} in {flag_name}.",
                expected=f"Comma-separated positive integers for {flag_name}",
                found=repr(raw),
                next_command=f"Pass only positive integers, e.g. {flag_name} 1,8,32,64",
            ) from exc
        if value < 1:
            raise UserError(
                message=f"Non-positive integer {value} in {flag_name}.",
                expected="All values >= 1",
                found=repr(raw),
                next_command=f"Pass only positive integers, e.g. {flag_name} 1,8,32,64",
            )
        values.append(value)
    return values


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level ``jetwing`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="jetwing",
        description=(
            "Tuned launch kits for vLLM and SGLang, per model and per GPU, "
            "with the benchmark to prove them."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    subparsers.required = True
    engine_choices = list(list_engines())

    # jetwing gen
    gen_parser = subparsers.add_parser(
        "gen",
        help="Generate a deterministic launch wing for a model, engine, and GPU.",
        description="Read a Hugging Face model config and generate a tuned wing directory.",
    )
    gen_parser.add_argument(
        "model",
        help="Hugging Face model repo ID or path to a local config.json / model directory.",
    )
    gen_parser.add_argument(
        "--engine",
        required=True,
        choices=engine_choices,
        help="Target inference engine.",
    )
    gen_parser.add_argument(
        "--gpu",
        default="auto",
        help="GPU preset name (e.g. h100, h200, a100, b200) or 'auto' to probe nvidia-smi.",
    )
    gen_parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help="Tensor parallel size (defaults to detected GPU count or 1).",
    )
    gen_parser.add_argument(
        "--workload",
        default="chat",
        choices=_WORKLOAD_CHOICES,
        help="Target serving workload profile (default: chat).",
    )
    gen_parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face model revision (branch, tag, or commit SHA).",
    )
    gen_parser.add_argument(
        "--out",
        default=None,
        help="Output wing directory path (defaults to ./wing-<model>-<engine>).",
    )

    # jetwing tune
    tune_parser = subparsers.add_parser(
        "tune",
        help="Run the installed engine's MoE Triton kernel tuner for a wing.",
        description="Tune MoE Triton kernels and place the resulting JSON configs into the wing.",
    )
    tune_parser.add_argument(
        "wing",
        help="Path to an existing jetwing wing directory.",
    )
    tune_parser.add_argument(
        "--batch-sizes",
        default=None,
        help="Comma-separated batch sizes (token counts) to tune, e.g. 1,2,4,8,32,64.",
    )
    tune_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Forward --trust-remote-code to the engine's tuner script.",
    )

    # jetwing bench
    bench_parser = subparsers.add_parser(
        "bench",
        help="Benchmark a wing (and optionally a clean engine baseline) and write REPORT.md.",
        description="Start the wing server, sweep concurrencies, and write REPORT.md.",
    )
    bench_parser.add_argument(
        "wing",
        help="Path to an existing jetwing wing directory.",
    )
    bench_parser.add_argument(
        "--baseline",
        action="store_true",
        help="Also benchmark an untuned clean-environment baseline server for comparison.",
    )
    bench_parser.add_argument(
        "--concurrency",
        default="1,8,32,64",
        help="Comma-separated concurrency levels to sweep (default: 1,8,32,64).",
    )
    bench_parser.add_argument(
        "--num-prompts",
        type=int,
        default=100,
        help="Number of random prompts per concurrency level (default: 100).",
    )
    bench_parser.add_argument(
        "--input-len",
        type=int,
        default=512,
        help="Random prompt input length in tokens (default: 512).",
    )
    bench_parser.add_argument(
        "--output-len",
        type=int,
        default=256,
        help="Random prompt output length in tokens (default: 256).",
    )
    bench_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for the benchmark server (default: 127.0.0.1).",
    )
    bench_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port for the benchmark server (default: 8000).",
    )

    # jetwing doctor
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Inspect local GPU, installed engine versions, and optionally verify a wing.",
        description=(
            "Report hardware and package diagnostics, rule decisions, and wing file checks."
        ),
    )
    doctor_parser.add_argument(
        "wing",
        nargs="?",
        default=None,
        help="Optional path to a wing directory to inspect and verify.",
    )

    # jetwing agent
    agent_parser = subparsers.add_parser(
        "agent",
        help="Run a budgeted Claude-guided search over allowlisted engine flags.",
        description=(
            "Generate, tune, and benchmark flag variants within a strict USD and run budget."
        ),
    )
    agent_parser.add_argument(
        "model",
        help="Hugging Face model repo ID or path to a local config.json / model directory.",
    )
    agent_parser.add_argument(
        "--engine",
        required=True,
        choices=engine_choices,
        help="Target inference engine.",
    )
    agent_parser.add_argument(
        "--gpu",
        default="auto",
        help="GPU preset name (e.g. h100, h200, a100, b200) or 'auto' to probe nvidia-smi.",
    )
    agent_parser.add_argument(
        "--tp",
        type=int,
        default=None,
        help="Tensor parallel size (defaults to detected GPU count or 1).",
    )
    agent_parser.add_argument(
        "--workload",
        default="chat",
        choices=_WORKLOAD_CHOICES,
        help="Target serving workload profile (default: chat).",
    )
    agent_parser.add_argument(
        "--out",
        default=None,
        help="Output directory for candidate wings (defaults to ./agent-<model>-<engine>).",
    )
    agent_parser.add_argument(
        "--max-usd",
        type=float,
        default=5.0,
        help="Maximum Anthropic API spend in USD (default: 5.0).",
    )
    agent_parser.add_argument(
        "--max-runs",
        type=int,
        default=12,
        help="Maximum benchmark runs including baseline (default: 12).",
    )
    agent_parser.add_argument(
        "--model",
        dest="api_model",
        default=DEFAULT_AGENT_MODEL,
        help=f"Anthropic model ID to use (default: {DEFAULT_AGENT_MODEL}).",
    )

    return parser


def _cmd_gen(args: argparse.Namespace) -> int:
    out_dir = (
        Path(args.out)
        if args.out is not None
        else Path(f"wing-{_slugify_model(args.model)}-{args.engine}")
    )
    workload = cast(Workload, args.workload)
    written = generate_wing(
        args.model,
        engine_name=args.engine,
        gpu=args.gpu,
        tp_size=args.tp,
        workload=workload,
        out_dir=out_dir,
        revision=args.revision,
    )
    print(f"Generated wing: {written}")
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    batch_sizes = (
        _parse_int_csv(args.batch_sizes, flag_name="--batch-sizes")
        if args.batch_sizes is not None
        else None
    )
    paths = tune_wing(
        Path(args.wing),
        batch_sizes=batch_sizes,
        trust_remote_code=bool(args.trust_remote_code),
    )
    for path in paths:
        print(f"Tuned config: {path}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    concurrencies = _parse_int_csv(args.concurrency, flag_name="--concurrency")
    wing_dir = Path(args.wing)
    run_bench(
        wing_dir,
        baseline=bool(args.baseline),
        concurrencies=concurrencies,
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        host=args.host,
        port=args.port,
    )
    print(f"Wrote benchmark report: {wing_dir / 'REPORT.md'}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(f"jetwing {__version__}")
    try:
        gpu_info = detect_gpu("auto")
        print(
            f"GPU: {gpu_info.count}x {gpu_info.name} "
            f"({gpu_info.memory_gib:.1f} GiB, cc {gpu_info.compute_cap}, family={gpu_info.family})"
        )
    except EnvError as exc:
        print(f"GPU: unavailable ({exc.found or exc.message})")

    versions = detect_versions()
    print("Installed versions:")
    print(f"  vllm:   {versions.vllm or 'not installed'}")
    print(f"  sglang: {versions.sglang or 'not installed'}")
    print(f"  torch:  {versions.torch or 'not installed'}")
    print(f"  triton: {versions.triton or 'not installed'}")

    version_map = {"vllm": versions.vllm, "sglang": versions.sglang}
    for engine_name in list_engines():
        installed_ver = version_map.get(engine_name)
        if installed_ver is not None:
            engine = get_engine(engine_name)
            supported, warning = engine.check_version_supported(installed_ver)
            if not supported and warning:
                print(f"WARNING: {warning}")

    if args.wing is None:
        return 0

    wing_dir = Path(args.wing)
    wing = load_wing(wing_dir)
    print(f"\nWing: {wing_dir}")
    print(f"  engine:   {wing.engine}")
    print(f"  model:    {wing.model_id} ({wing.model_kind})")
    print(f"  gpu:      {wing.gpu_name} (tp={wing.tp_size})")
    print(f"  workload: {wing.workload}")

    print("\nRule decisions:")
    if wing.decisions:
        for decision in wing.decisions:
            print(f"  [{decision.rule_id}] {decision.key}={decision.value} -- {decision.reason}")
    else:
        print("  (none)")

    issues = verify_wing_files(wing_dir)
    if issues:
        print("\nWing file checks: FAILED")
        for issue in issues:
            print(f"  - {issue}")
        raise EnvError(
            message=f"Wing verification failed with {len(issues)} issue(s).",
            expected=f"All wing files and expected MoE configs present in {wing_dir}",
            found="; ".join(issues),
            next_command=f"Run `jetwing tune {wing_dir}` or regenerate with `jetwing gen`.",
        )

    print("\nWing file checks: OK")
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    out_dir = (
        Path(args.out)
        if args.out is not None
        else Path(f"agent-{_slugify_model(args.model)}-{args.engine}")
    )
    workload = cast(Workload, args.workload)
    run_agent(
        args.model,
        engine_name=args.engine,
        gpu=args.gpu,
        tp_size=args.tp,
        workload=workload,
        out_dir=out_dir,
        max_usd=args.max_usd,
        max_runs=args.max_runs,
        api_model=args.api_model,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``jetwing`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handlers = {
        "gen": _cmd_gen,
        "tune": _cmd_tune,
        "bench": _cmd_bench,
        "doctor": _cmd_doctor,
        "agent": _cmd_agent,
    }
    handler = handlers[args.command]
    try:
        return handler(args)
    except JetwingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code


__all__ = ["build_parser", "main"]
