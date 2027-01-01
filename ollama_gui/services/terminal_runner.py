"""Safe terminal command execution, unified diffing, and git status helpers."""

from __future__ import annotations

import codecs
import difflib
import inspect
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

VALID_POLICIES = (
    "ask",
    "auto_readonly",
    "auto_all",
    "request_review",
    "auto",
    "turbo",
)

_PERMISSION_MODE_MAP: dict[str, str] = {
    "ask": "request_review",
    "request_review": "request_review",
    "auto_readonly": "auto",
    "auto": "auto",
    "auto_all": "turbo",
    "turbo": "turbo",
}


def normalize_permission_mode(mode: str) -> str:
    """Normalize legacy or new permission mode names to ``request_review``, ``auto``, or ``turbo``."""
    key = (mode or "").strip().lower() if isinstance(mode, str) else ""
    return _PERMISSION_MODE_MAP.get(key, "auto")

_BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+(/(\*|\s|$)|~(/|\s|$))"),
    re.compile(r"\brm\s+-[a-z]*f[a-z]*r[a-z]*\s+(/(\*|\s|$)|~(/|\s|$))"),
    re.compile(r"\brm\b(?=[^\n]*\s-[a-z]*r[a-z]*\b)[^\n]*(?:\s|:)[a-z]:[/\\]"),
    re.compile(r"\bformat-volume\b"),
    re.compile(r"\bformat\s+[a-z]:"),
    re.compile(r"\b(?:rd|rmdir|del)\b(?=[^\n]*\s/s\b)(?=[^\n]*\s/q\b)[^\n]*\s[a-z]:[/\\]"),
    re.compile(r"\bshutdown\b"),
    re.compile(r"\brestart-computer\b"),
    re.compile(r"\b(?:remove-item|ri)\b(?=[^\n]*\s-(?:r|rec|recurse)\b)[^\n]*(?:\s|:)[a-z]:[/\\]"),
)

_CHAIN_OR_REDIRECT_RE = re.compile(r"(;|&&|\|\||\||>>|>|<|`|\$\(|@\(|[\r\n&()])")

_CASE_SENSITIVE_VERSION_CMDS = frozenset(
    {
        "python -V",
        "python --version",
        "node -v",
        "node --version",
    }
)

_READONLY_EXACT_PREFIXES: tuple[str, ...] = (
    "git status",
    "git diff",
    "git log",
    "git show",
    "git rev-parse",
    "pytest",
    "python -m pytest",
    "unittest",
    "python -m unittest",
    "ruff check",
    "dir",
    "ls",
    "get-childitem",
    "gci",
    "select-string",
    "sls",
    "rg",
    "findstr",
    "where",
    "where.exe",
    "which",
    "cargo check",
    "cargo test",
    "npm test",
    "cat",
    "type",
    "get-content",
    "gc",
    "echo",
    "pwd",
    "get-location",
)


@dataclass
class CommandResult:
    """Result of executing a terminal command."""

    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False
    aborted: bool = False
    category: str = ""


def classify_command(command: str) -> str:
    """Classify a shell command as ``'blocked'``, ``'read_only'``, or ``'mutating'``."""
    raw = command or ""
    stripped = raw.strip()
    if not stripped:
        return "blocked"

    normalized = " ".join(stripped.lower().split())
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(normalized):
            return "blocked"

    if _CHAIN_OR_REDIRECT_RE.search(raw):
        return "mutating"

    if " ".join(stripped.split()) in _CASE_SENSITIVE_VERSION_CMDS:
        return "read_only"

    if normalized.startswith("ruff "):
        if "--fix" in normalized.split():
            return "mutating"
        if normalized == "ruff" or normalized.startswith("ruff check"):
            return "read_only"
        if normalized.startswith("ruff format") and "--check" in normalized.split():
            return "read_only"
        return "mutating"

    for prefix in _READONLY_EXACT_PREFIXES:
        if normalized == prefix or normalized.startswith(prefix + " "):
            return "read_only"

    return "mutating"


def _truncate_output(text: str, max_chars: int) -> str:
    """Truncate *text* cleanly to at most *max_chars* characters."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = "\n...[truncated]"
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a process (and its child tree on Windows) without hanging."""
    if proc.poll() is not None:
        return
    if os.name == "nt" or sys.platform == "win32":
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=3,
                creationflags=creationflags,
                check=False,
            )
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=1.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass


class TerminalRunner:
    """Policy-gated subprocess runner with timeout and abort support."""

    def __init__(
        self,
        policy: str = "auto_readonly",
        approval_cb: Callable[..., bool] | None = None,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Invalid policy {policy!r}; expected one of {VALID_POLICIES}")
        self.policy = policy
        self.approval_cb = approval_cb

    def run(
        self,
        command: str,
        cwd: str,
        timeout_sec: int = 60,
        stop_event: threading.Event | None = None,
        max_chars: int = 12000,
        force_review_reason: str = "",
    ) -> CommandResult:
        """Execute *command* in *cwd* subject to policy, timeout, and *stop_event*."""
        timeout_sec = max(1, min(int(timeout_sec), 300))
        if not command or not command.strip():
            return CommandResult(
                ok=False,
                exit_code=-1,
                stdout="",
                stderr="Command cannot be empty.",
                duration_sec=0.0,
                timed_out=False,
                aborted=False,
                category="blocked",
            )

        category = classify_command(command)
        if category == "blocked":
            return CommandResult(
                ok=False,
                exit_code=-1,
                stdout="",
                stderr=f"Command blocked by safety policy: {command.strip()}",
                duration_sec=0.0,
                timed_out=False,
                aborted=False,
                category=category,
            )

        clean_reason = (
            force_review_reason.strip()
            if isinstance(force_review_reason, str)
            else str(force_review_reason or "").strip()
        )
        norm_policy = normalize_permission_mode(self.policy)
        needs_approval = bool(clean_reason) or norm_policy == "request_review" or (
            norm_policy == "auto" and category != "read_only"
        )
        if needs_approval:
            if self.approval_cb is None:
                err_msg = (
                    f"Command requires review ({clean_reason}), but no approval callback is configured."
                    if clean_reason
                    else (
                        f"Command requires approval under policy '{self.policy}', "
                        "but no approval callback is configured."
                    )
                )
                return CommandResult(
                    ok=False,
                    exit_code=-1,
                    stdout="",
                    stderr=err_msg,
                    duration_sec=0.0,
                    timed_out=False,
                    aborted=False,
                    category=category,
                )
            if clean_reason:
                accepts_reason = False
                try:
                    inspect.signature(self.approval_cb).bind(command, category, clean_reason)
                    accepts_reason = True
                except (TypeError, ValueError):
                    accepts_reason = False
                if accepts_reason:
                    approved = self.approval_cb(command, category, clean_reason)
                else:
                    approved = self.approval_cb(command, category)
            else:
                approved = self.approval_cb(command, category)
            if not approved:
                return CommandResult(
                    ok=False,
                    exit_code=-1,
                    stdout="",
                    stderr="Command execution denied by user.",
                    duration_sec=0.0,
                    timed_out=False,
                    aborted=False,
                    category=category,
                )

        is_windows = os.name == "nt" or sys.platform == "win32"
        shell_cmd = (
            ["powershell", "-NoProfile", "-Command", command]
            if is_windows
            else ["sh", "-c", command]
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows else 0

        start = time.monotonic()
        try:
            proc = subprocess.Popen(
                shell_cmd,
                cwd=cwd or None,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
        except Exception as exc:
            return CommandResult(
                ok=False,
                exit_code=-1,
                stdout="",
                stderr=str(exc),
                duration_sec=round(time.monotonic() - start, 4),
                timed_out=False,
                aborted=False,
                category=category,
            )

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        def _read_stream(stream: object, target: list[str]) -> None:
            if stream is None:
                return
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            try:
                read_fn = getattr(stream, "read1", None) or getattr(stream, "read")
                while True:
                    chunk = read_fn(4096)
                    if not chunk:
                        break
                    text = decoder.decode(chunk, final=False)
                    if text:
                        target.append(text.replace("\r\n", "\n"))
                tail = decoder.decode(b"", final=True)
                if tail:
                    target.append(tail.replace("\r\n", "\n"))
            except Exception:
                pass

        t_out = threading.Thread(target=_read_stream, args=(proc.stdout, stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_read_stream, args=(proc.stderr, stderr_chunks), daemon=True)
        t_out.start()
        t_err.start()

        timed_out = False
        aborted = False
        while proc.poll() is None:
            if stop_event is not None and stop_event.is_set():
                aborted = True
                _terminate_process_tree(proc)
                break
            if timeout_sec > 0 and (time.monotonic() - start) >= timeout_sec:
                timed_out = True
                _terminate_process_tree(proc)
                break
            time.sleep(0.05)

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        if proc.returncode is None:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

        duration = round(time.monotonic() - start, 4)
        exit_code = proc.returncode if proc.returncode is not None else -1
        stdout_text = _truncate_output("".join(stdout_chunks), max_chars)
        stderr_text = _truncate_output("".join(stderr_chunks), max_chars)

        if timed_out and not stderr_text:
            stderr_text = f"Command timed out after {timeout_sec}s."
        elif aborted and not stderr_text:
            stderr_text = "Command aborted."

        ok = (not timed_out) and (not aborted) and (exit_code == 0)
        return CommandResult(
            ok=ok,
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_sec=duration,
            timed_out=timed_out,
            aborted=aborted,
            category=category,
        )


def compute_unified_diff(old_text: str, new_text: str, path_label: str) -> str:
    """Return a unified diff between *old_text* and *new_text*, or ``''`` if identical."""
    if old_text == new_text:
        return ""
    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{path_label}",
        tofile=f"b/{path_label}",
    )
    return "".join(diff_lines)


def get_git_status_map(project_root: str) -> dict[str, str]:
    """Return ``{rel_posix_path: compact_status}`` from ``git status --porcelain``."""
    if not project_root:
        return {}
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            creationflags=creationflags,
            check=False,
        )
    except Exception:
        return {}

    if proc.returncode != 0 or not proc.stdout:
        return {}

    status_map: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        xy = line[:2]
        raw_path = line[3:]
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1]
        raw_path = raw_path.strip().strip('"').replace("\\", "/")
        if not raw_path:
            continue
        compact = "?" if xy == "??" else (xy.strip() or "?")[0]
        status_map[raw_path] = compact
    return status_map
