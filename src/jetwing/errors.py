"""Structured error hierarchy with deterministic CLI exit codes."""

from __future__ import annotations


class JetwingError(Exception):
    """Base error for all jetwing failures.

    Attributes:
        message: Concise summary of what failed.
        expected: What jetwing required to succeed.
        found: What jetwing actually observed.
        next_command: Concrete next step or command for the user.
        exit_code: Process exit code returned by the CLI.
    """

    exit_code: int = 1

    def __init__(
        self,
        message: str,
        *,
        expected: str = "",
        found: str = "",
        next_command: str = "",
        exit_code: int | None = None,
    ) -> None:
        self.message = message
        self.expected = expected
        self.found = found
        self.next_command = next_command
        if exit_code is not None:
            self.exit_code = exit_code
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        lines = [self.message]
        if self.expected:
            lines.append(f"  Expected: {self.expected}")
        if self.found:
            lines.append(f"  Found: {self.found}")
        if self.next_command:
            lines.append(f"  Next: {self.next_command}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self._format_message()


class UserError(JetwingError):
    """Invalid user input, unsupported model, or misconfigured options (exit 1)."""

    exit_code: int = 1


class EnvironmentError_(JetwingError):
    """Missing GPU, missing engine, or broken local environment (exit 2)."""

    exit_code: int = 2


EnvError = EnvironmentError_


class ExecutionError(JetwingError):
    """External subprocess (tuner, server, or benchmark) failed (exit 3)."""

    exit_code: int = 3


__all__ = [
    "EnvError",
    "EnvironmentError_",
    "ExecutionError",
    "JetwingError",
    "UserError",
]
