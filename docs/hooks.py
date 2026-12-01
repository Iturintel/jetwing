"""MkDocs hook that generates the CLI reference directly from jetwing.cli.build_parser."""

from __future__ import annotations

import argparse
from typing import Any


def _format_default(action: argparse.Action) -> str:
    if action.default is argparse.SUPPRESS or action.default is None:
        return "—"
    if isinstance(action.default, bool):
        return f"`{str(action.default).lower()}`"
    return f"`{action.default}`"


def _format_option_names(action: argparse.Action) -> str:
    if action.option_strings:
        names = ", ".join(f"`{opt}`" for opt in action.option_strings)
        if action.nargs != 0:
            metavar = action.metavar or action.dest.upper()
            if isinstance(metavar, tuple):
                metavar = " ".join(metavar)
            if action.choices:
                choices_str = ",".join(str(c) for c in action.choices)
                return f"{names} `{{{choices_str}}}`"
            return f"{names} `{metavar}`"
        return names
    metavar = action.metavar or action.dest
    if isinstance(metavar, tuple):
        metavar = " ".join(metavar)
    return f"`{metavar}`"


def _render_actions_table(actions: list[argparse.Action]) -> list[str]:
    visible = [
        a
        for a in actions
        if a.help is not argparse.SUPPRESS
        and not isinstance(a, argparse._SubParsersAction)
        and "--help" not in a.option_strings
    ]
    if not visible:
        return []
    lines = [
        "| Argument / Option | Default | Description |",
        "| --- | --- | --- |",
    ]
    for action in visible:
        name = _format_option_names(action)
        default = _format_default(action)
        help_text = (action.help or "").replace("|", "\\|").replace("\n", " ").strip()
        lines.append(f"| {name} | {default} | {help_text} |")
    return lines


def render_cli_reference() -> str:
    """Build Markdown CLI reference from ``jetwing.cli.build_parser()``."""
    from jetwing.cli import build_parser

    parser = build_parser()
    lines: list[str] = [
        "# CLI Reference",
        "",
        "<!-- Generated directly from jetwing.cli.build_parser() via docs/hooks.py -->",
        "",
    ]
    if parser.description:
        lines.extend([parser.description.strip(), ""])

    lines.extend(
        [
            "## Usage",
            "",
            "```text",
            parser.format_usage().strip(),
            "```",
            "",
        ]
    )

    top_table = _render_actions_table(list(parser._actions))
    if top_table:
        lines.extend(["## Global Options", "", *top_table, ""])

    subparsers: dict[str, argparse.ArgumentParser] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subparsers.update(action.choices)

    if subparsers:
        lines.extend(["## Commands", ""])
        for cmd_name, subparser in subparsers.items():
            lines.append(f"### `jetwing {cmd_name}`")
            lines.append("")
            if subparser.description:
                lines.extend([subparser.description.strip(), ""])
            lines.extend(
                [
                    "```text",
                    subparser.format_usage().strip(),
                    "```",
                    "",
                ]
            )
            sub_table = _render_actions_table(list(subparser._actions))
            if sub_table:
                lines.extend([*sub_table, ""])

    lines.extend(
        [
            "## Exit Codes",
            "",
            "| Exit Code | Error Class | Meaning |",
            "| --- | --- | --- |",
            "| `0` | — | Command succeeded |",
            (
                "| `1` | `UserError` | Invalid arguments, unknown model architecture, "
                "unknown GPU, or disallowed override |"
            ),
            (
                "| `2` | `EnvError` | Missing GPU (`nvidia-smi`), missing engine, "
                "missing `anthropic` extra, or failed wing verification |"
            ),
            (
                "| `3` | `ExecutionError` | Subprocess failure in engine tuner, "
                "server startup, or benchmark runner |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def on_page_markdown(
    markdown: str,
    *,
    page: Any,
    config: Any,
    files: Any,
) -> str:
    """Replace docs/reference/cli.md content from the live argparse parser."""
    del config, files
    if page.file.src_path == "reference/cli.md":
        return render_cli_reference()
    return markdown


if __name__ == "__main__":
    print(render_cli_reference(), end="")
