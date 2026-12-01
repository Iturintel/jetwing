"""Unit tests for the jetwing CLI parser, commands, and exit codes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jetwing import __version__
from jetwing import cli as cli_mod
from jetwing.errors import EnvError, ExecutionError
from jetwing.probe import GpuInfo, InstalledVersions
from jetwing.wing import load_wing

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "configs"
QWEN_CONFIG = CONFIGS_DIR / "qwen3_30b_a3b.json"
LLAMA_CONFIG = CONFIGS_DIR / "llama3_1_8b.json"


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"jetwing {__version__}" in captured.out


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["gen", "--help"],
        ["tune", "--help"],
        ["bench", "--help"],
        ["doctor", "--help"],
        ["agent", "--help"],
    ],
)
def test_cli_help_for_every_subcommand(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(argv)
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out


def test_build_parser_exposes_all_subcommands() -> None:
    parser = cli_mod.build_parser()
    parsed = parser.parse_args(["gen", str(QWEN_CONFIG), "--engine", "vllm", "--gpu", "h100"])
    assert parsed.command == "gen"
    assert parsed.engine == "vllm"
    assert parsed.gpu == "h100"
    assert parsed.workload == "chat"


def test_cli_gen_creates_wing_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "qwen-wing"
    rc = cli_mod.main(
        [
            "gen",
            str(QWEN_CONFIG),
            "--engine",
            "vllm",
            "--gpu",
            "h100",
            "--tp",
            "1",
            "--workload",
            "chat",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "wing.toml").is_file()
    assert (out_dir / "launch.sh").is_file()
    assert str(out_dir) in capsys.readouterr().out


def test_cli_doctor_without_wing_reports_versions_and_untested_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "detect_gpu",
        lambda _gpu="auto": GpuInfo(
            name="NVIDIA H100 80GB HBM3",
            count=2,
            memory_mib=81559,
            compute_cap="9.0",
            family="hopper",
        ),
    )
    monkeypatch.setattr(
        cli_mod,
        "detect_versions",
        lambda: InstalledVersions(
            vllm="9.9.9",
            sglang=None,
            torch="2.6.0",
            triton="3.2.0",
        ),
    )

    rc = cli_mod.main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "NVIDIA H100 80GB HBM3" in out
    assert "vllm:   9.9.9" in out
    assert "sglang: not installed" in out
    assert "WARNING:" in out
    assert "outside tested range" in out


def test_cli_doctor_handles_missing_gpu_gracefully(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_gpu(_gpu: str = "auto") -> GpuInfo:
        raise EnvError(
            "nvidia-smi not found on PATH.",
            expected="nvidia-smi",
            found="nvidia-smi missing",
            next_command="Pass --gpu h100",
        )

    monkeypatch.setattr(cli_mod, "detect_gpu", no_gpu)
    monkeypatch.setattr(
        cli_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm=None, sglang=None, torch=None, triton=None),
    )

    rc = cli_mod.main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "GPU: unavailable" in out


def test_cli_doctor_with_wing_checks_files_and_prints_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "detect_gpu",
        lambda _gpu="auto": GpuInfo(
            name="NVIDIA H100 80GB HBM3",
            count=1,
            memory_mib=81559,
            compute_cap="9.0",
            family="hopper",
        ),
    )
    monkeypatch.setattr(
        cli_mod,
        "detect_versions",
        lambda: InstalledVersions(vllm="0.34.0", sglang=None, torch="2.6.0", triton="3.2.0"),
    )

    # Dense wing has no missing MoE files -> exit 0
    dense_wing = tmp_path / "dense-wing"
    assert (
        cli_mod.main(
            [
                "gen",
                str(LLAMA_CONFIG),
                "--engine",
                "vllm",
                "--gpu",
                "a100",
                "--out",
                str(dense_wing),
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_dense = cli_mod.main(["doctor", str(dense_wing)])
    assert rc_dense == 0
    out_dense = capsys.readouterr().out
    assert "Rule decisions:" in out_dense
    assert "Wing file checks: OK" in out_dense

    # MoE wing without tuned JSON file -> exit 2 with Expected/Found/Next
    moe_wing = tmp_path / "moe-wing"
    assert (
        cli_mod.main(
            [
                "gen",
                str(QWEN_CONFIG),
                "--engine",
                "vllm",
                "--gpu",
                "h100",
                "--out",
                str(moe_wing),
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc_missing = cli_mod.main(["doctor", str(moe_wing)])
    assert rc_missing == 2
    captured = capsys.readouterr()
    assert "Wing file checks: FAILED" in captured.out
    assert "Expected:" in captured.err
    assert "Found:" in captured.err
    assert "Next:" in captured.err

    # Once expected MoE file exists -> exit 0
    loaded = load_wing(moe_wing)
    for rel in loaded.expected_moe_files:
        target = moe_wing / "moe_configs" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"1": {"BLOCK_SIZE_M": 16}}', encoding="utf-8")

    rc_ok = cli_mod.main(["doctor", str(moe_wing)])
    assert rc_ok == 0
    assert "Wing file checks: OK" in capsys.readouterr().out


def test_cli_exit_codes_and_error_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 1: UserError (unknown GPU preset)
    rc1 = cli_mod.main(
        [
            "gen",
            str(QWEN_CONFIG),
            "--engine",
            "vllm",
            "--gpu",
            "unknown-gpu",
            "--out",
            str(tmp_path / "bad-gpu"),
        ]
    )
    assert rc1 == 1
    err1 = capsys.readouterr().err
    assert "Expected:" in err1
    assert "Found:" in err1
    assert "Next:" in err1

    # Exit 1: invalid CSV for --concurrency (non-int, empty, non-positive)
    rc_csv = cli_mod.main(["bench", str(tmp_path), "--concurrency", "1,abc"])
    assert rc_csv == 1
    err_csv = capsys.readouterr().err
    assert "Expected:" in err_csv
    assert "Found:" in err_csv
    assert "Next:" in err_csv

    assert cli_mod.main(["bench", str(tmp_path), "--concurrency", " , "]) == 1
    assert cli_mod.main(["bench", str(tmp_path), "--concurrency", "0"]) == 1
    _ = capsys.readouterr()

    # Default --out slug generation for gen
    monkeypatch.chdir(tmp_path)
    assert cli_mod.main(["gen", str(LLAMA_CONFIG), "--engine", "vllm", "--gpu", "a100"]) == 0
    assert (tmp_path / "wing-llama3_1_8b-vllm" / "wing.toml").is_file()
    _ = capsys.readouterr()

    # Exit 2: EnvError
    def raise_env(*_args: Any, **_kwargs: Any) -> Any:
        raise EnvError(
            "Target engine is not installed.",
            expected="vllm installed",
            found="vllm missing",
            next_command="pip install vllm",
        )

    monkeypatch.setattr(cli_mod, "tune_wing", raise_env)
    rc2 = cli_mod.main(["tune", str(tmp_path)])
    assert rc2 == 2
    err2 = capsys.readouterr().err
    assert "Expected:" in err2
    assert "Found:" in err2
    assert "Next:" in err2

    # Exit 3: ExecutionError
    def raise_exec(*_args: Any, **_kwargs: Any) -> Any:
        raise ExecutionError(
            "Benchmark command failed.",
            expected="exit code 0",
            found="exit code 1",
            next_command="Inspect logs.",
        )

    monkeypatch.setattr(cli_mod, "run_bench", raise_exec)
    rc3 = cli_mod.main(["bench", str(tmp_path), "--concurrency", "1,8"])
    assert rc3 == 3
    err3 = capsys.readouterr().err
    assert "Expected:" in err3
    assert "Found:" in err3
    assert "Next:" in err3


def test_cli_dispatches_tune_bench_and_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded: dict[str, Any] = {}

    def fake_tune(
        wing_dir: Path, *, batch_sizes: list[int] | None = None, trust_remote_code: bool = False
    ) -> list[Path]:
        recorded["tune"] = (wing_dir, batch_sizes, trust_remote_code)
        return [wing_dir / "moe_configs" / "tuned.json"]

    def fake_bench(wing_dir: Path, **kwargs: Any) -> Any:
        recorded["bench"] = (wing_dir, kwargs)
        return None

    def fake_agent(model: str, **kwargs: Any) -> Any:
        recorded["agent"] = (model, kwargs)
        return None

    monkeypatch.setattr(cli_mod, "tune_wing", fake_tune)
    monkeypatch.setattr(cli_mod, "run_bench", fake_bench)
    monkeypatch.setattr(cli_mod, "run_agent", fake_agent)

    assert (
        cli_mod.main(["tune", str(tmp_path), "--batch-sizes", "1,8,32", "--trust-remote-code"]) == 0
    )
    assert recorded["tune"] == (tmp_path, [1, 8, 32], True)

    assert (
        cli_mod.main(
            [
                "bench",
                str(tmp_path),
                "--baseline",
                "--concurrency",
                "1,16",
                "--num-prompts",
                "50",
                "--input-len",
                "256",
                "--output-len",
                "128",
                "--host",
                "0.0.0.0",
                "--port",
                "9000",
            ]
        )
        == 0
    )
    assert recorded["bench"] == (
        tmp_path,
        {
            "baseline": True,
            "concurrencies": [1, 16],
            "num_prompts": 50,
            "input_len": 256,
            "output_len": 128,
            "host": "0.0.0.0",
            "port": 9000,
        },
    )

    assert (
        cli_mod.main(
            [
                "agent",
                str(QWEN_CONFIG),
                "--engine",
                "sglang",
                "--gpu",
                "h200",
                "--tp",
                "2",
                "--workload",
                "batch",
                "--out",
                str(tmp_path / "agent-out"),
                "--max-usd",
                "3.5",
                "--max-runs",
                "6",
                "--model",
                "claude-opus-5-5",
            ]
        )
        == 0
    )
    assert recorded["agent"] == (
        str(QWEN_CONFIG),
        {
            "engine_name": "sglang",
            "gpu": "h200",
            "tp_size": 2,
            "workload": "batch",
            "out_dir": tmp_path / "agent-out",
            "max_usd": 3.5,
            "max_runs": 6,
            "api_model": "claude-opus-5-5",
        },
    )
    _ = capsys.readouterr()
