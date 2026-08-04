"""Sandboxed execution of untrusted submission code on a single stdin → stdout case.

CodeContests problems are competitive-programming style: a program reads from
stdin and writes to stdout; grading compares stdout against an expected answer.
Submissions here are model-generated and therefore untrusted, so each case runs
in a separate subprocess with CPU-time and address-space rlimits and a wall-clock
timeout.

SECURITY NOTE (v0): rlimits + subprocess isolation bound runaway CPU/memory and
catch the common failure modes, but this is NOT a hard security boundary — a
determined submission can still touch the filesystem / network of the host user.
Before running model output at scale, wrap this in a real sandbox (nsjail,
firejail, or a container with no network and a read-only FS). The
``run_submission`` interface is designed so that backend can be swapped without
touching callers. Tracked as a v1 hardening item.
"""

from __future__ import annotations

import resource
import subprocess
import sys
from dataclasses import dataclass


@dataclass
class RunResult:
    """Outcome of running a submission on one input."""

    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool

    @property
    def crashed(self) -> bool:
        return self.timed_out or (self.exit_code is not None and self.exit_code != 0)


def _set_limits(cpu_seconds: int, address_space_bytes: int) -> None:
    """preexec_fn: cap CPU time and memory in the child before exec."""
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    if address_space_bytes > 0:
        resource.setrlimit(
            resource.RLIMIT_AS, (address_space_bytes, address_space_bytes)
        )
    # No core dumps.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_submission(
    code: str,
    stdin: str,
    *,
    timeout_s: float = 5.0,
    cpu_seconds: int = 5,
    memory_mb: int = 512,
    python_executable: str | None = None,
) -> RunResult:
    """Run ``code`` as a Python program feeding ``stdin``, capturing stdout.

    Returns a :class:`RunResult`. Never raises on submission misbehavior — a
    crash/timeout/OOM is reported via the result fields, not an exception.
    """
    python_executable = python_executable or sys.executable
    # Null bytes can't appear in Python source NOR in subprocess argv (the latter raises
    # ValueError: embedded null byte). Strip them so a model completion with a stray \x00
    # fails the program naturally (syntax/runtime error) instead of crashing the grader.
    if "\x00" in code:
        code = code.replace("\x00", "")
    try:
        proc = subprocess.run(
            [python_executable, "-I", "-c", code],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=lambda: _set_limits(cpu_seconds, memory_mb * 1024 * 1024),
        )
        return RunResult(
            stdout=proc.stdout,
            stderr=proc.stderr,
            exit_code=proc.returncode,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = e.stderr or ""
        return RunResult(
            stdout=out if isinstance(out, str) else out.decode(errors="replace"),
            stderr=err if isinstance(err, str) else err.decode(errors="replace"),
            exit_code=None,
            timed_out=True,
        )
    except (ValueError, OSError) as e:
        # Subprocess construction/spawn failure (e.g. embedded null byte, ENOMEM/EAGAIN
        # under load). Honor the "never raises" contract: report as a crashed run, not a
        # grader-killing exception.
        return RunResult(stdout="", stderr=f"sandbox spawn error: {e!r}",
                         exit_code=1, timed_out=False)
