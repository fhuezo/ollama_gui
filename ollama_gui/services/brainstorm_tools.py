"""Agentic tool registry, undo manager, and built-in tools for Brainstorm."""

from __future__ import annotations

import base64
import fnmatch
import html
import io
import json
import math
import os
import re
import threading
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

import requests

from ollama_gui.services.agent_loop import TaskChecklist, TaskItem
from ollama_gui.services.brainstorm_guide import GUIDE_TOPICS, get_guide_section
from ollama_gui.services.brainstorm_memory import (
    append_project_memory,
    load_project_memory,
)
from ollama_gui.services.context_offload import ScratchOffloader
from ollama_gui.services.mcp_manager import discover_local_mcp_configs
from ollama_gui.services.project_brain import ProjectBrain
from ollama_gui.services.terminal_runner import compute_unified_diff, normalize_permission_mode
from ollama_gui.services.voice_engine import KOKORO_VOICES, WHISPER_MODELS
from ollama_gui.utils import config, hardware

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
    }
)

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

WEB_SEARCH_PROVIDERS = ["Auto (Free)", "Tavily", "Serper (Google)", "Brave", "Ollama Web"]
_SEARCH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "how",
        "are",
        "was",
        "were",
        "tool",
        "app",
        "website",
        "search",
        "find",
        "about",
        "into",
        "your",
        "can",
        "not",
        "but",
        "all",
        "you",
        "get",
        "use",
        "best",
        "top",
        "new",
        "free",
    }
)
_BING_HONEYPOT_DOMAINS = (
    "translate.google.",
    "accounts.google.",
    "classroom.google.",
    "account.microsoft.",
    "login.microsoftonline.",
)
_WEB_SEARCH_ENV_KEYS = {
    "Tavily": "TAVILY_API_KEY",
    "Serper (Google)": "SERPER_API_KEY",
    "Brave": "BRAVE_API_KEY",
    "Ollama Web": "OLLAMA_API_KEY",
}


@dataclass
class ToolResult:
    """Structured result returned by every Brainstorm tool execution."""

    ok: bool
    summary: str
    output: str
    undo_id: str | None = None
    changed_files: list[str] = field(default_factory=list)
    diff: str = ""
    images: list[str] = field(default_factory=list)


MUTATING_FILE_TOOLS = frozenset({"create_file", "edit_file"})
SENSITIVE_CONFIG_TOOLS = frozenset(
    {
        "update_model_settings",
        "update_brainstorm_settings",
        "add_mcp_server",
        "toggle_mcp_server",
        "apply_profile",
    }
)

_MUTATING_TOOLS = frozenset(
    {
        "create_file",
        "edit_file",
        "run_command",
        "remember_decision",
        "update_model_settings",
        "update_brainstorm_settings",
        "add_mcp_server",
        "toggle_mcp_server",
        "apply_profile",
        "load_ollama_model",
        "unload_ollama_model",
        "delegate_to_model",
    }
)


class UndoManager:
    """In-memory snapshot store for reverting file creations and edits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[Path, bytes | None]] = {}

    def _new_id(self) -> str:
        return uuid.uuid4().hex[:8]

    def record_create(self, path: Path) -> str:
        """Record that *path* was newly created (undo deletes it)."""
        undo_id = self._new_id()
        with self._lock:
            self._entries[undo_id] = (Path(path), None)
        return undo_id

    def record_modify(self, path: Path, previous_bytes: bytes) -> str:
        """Record *previous_bytes* of *path* prior to modification."""
        undo_id = self._new_id()
        with self._lock:
            self._entries[undo_id] = (Path(path), previous_bytes)
        return undo_id

    def undo(self, undo_id: str) -> tuple[bool, str]:
        """Revert the mutation identified by *undo_id*."""
        with self._lock:
            entry = self._entries.pop(undo_id, None)
        if entry is None:
            return False, f"Undo ID '{undo_id}' not found."

        path, previous_bytes = entry
        try:
            if previous_bytes is None:
                if path.exists():
                    path.unlink()
                return True, f"Removed created file: {path}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(previous_bytes)
            return True, f"Restored file: {path}"
        except OSError as exc:
            return False, f"Failed to undo '{undo_id}': {exc}"

    def latest_undo_id(self) -> str | None:
        """Return the most recently recorded undo ID, or None if empty."""
        with self._lock:
            if not self._entries:
                return None
            return next(reversed(self._entries))

    def list_undo_ids(self) -> list[str]:
        """Return all active undo IDs in insertion order."""
        with self._lock:
            return list(self._entries.keys())


class _DuckDuckGoParser(HTMLParser):
    """Extract search results from DuckDuckGo's HTML endpoint."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._title_buf: list[str] = []
        self._snippet_buf: list[str] = []
        self._current_url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._title_buf = []
            self._current_url = self._clean_ddg_url(attr_map.get("href") or "")
        elif "result__snippet" in cls:
            self._in_snippet = True
            self._snippet_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._title_buf).split())
            if title and self._current_url:
                self.results.append(
                    {"title": title, "url": self._current_url, "snippet": ""}
                )
        elif self._in_snippet and tag in ("a", "div", "span", "td"):
            self._in_snippet = False
            snippet = " ".join("".join(self._snippet_buf).split())
            if self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
        elif self._in_snippet:
            self._snippet_buf.append(data)

    @staticmethod
    def _clean_ddg_url(raw_url: str) -> str:
        if not raw_url:
            return ""
        parsed = urlparse(raw_url)
        if parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
        if raw_url.startswith("//"):
            return f"https:{raw_url}"
        return raw_url


class _ReadableTextParser(HTMLParser):
    """Strip non-content tags and extract clean readable text from HTML."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "footer", "noscript"})
    _BLOCK_TAGS = frozenset(
        {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "pre"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_low = tag.lower()
        if tag_low in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and tag_low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_low = tag.lower()
        if tag_low in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth == 0 and tag_low in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        cleaned = [line for line in lines if line]
        return "\n".join(cleaned)


def _schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


class BrainstormToolRegistry:
    """Registry and executor for Brainstorm's workspace, web, self-management, and MCP tools."""

    def __init__(
        self,
        project_root_getter: Callable[[], str],
        app: Any = None,
        mcp_manager: Any = None,
        *,
        terminal_runner: Any = None,
        stop_event_getter: Callable[[], threading.Event | None] | None = None,
        active_model_getter: Callable[[], str] | None = None,
        permission_mode_getter: Callable[[], str] | None = None,
        tool_approval_cb: Callable[[str, str], bool] | None = None,
        scratch_offloader: ScratchOffloader | None = None,
        brainstorm_settings_cb: Callable[[dict[str, Any]], None] | None = None,
        on_tasks_updated: Callable[[list[TaskItem]], None] | None = None,
        brain_getter: Callable[[], ProjectBrain] | None = None,
        on_brain_updated: Callable[[], None] | None = None,
    ) -> None:
        self._project_root_getter = project_root_getter
        self._app = app
        self._mcp_manager = mcp_manager
        self._terminal_runner = terminal_runner
        self._stop_event_getter = stop_event_getter
        self._active_model_getter = active_model_getter
        self._permission_mode_getter = permission_mode_getter
        self._tool_approval_cb = tool_approval_cb
        self._offloader = scratch_offloader or ScratchOffloader()
        self._brainstorm_settings_cb = brainstorm_settings_cb
        self._on_tasks_updated = on_tasks_updated
        self._brain_getter = brain_getter
        self._on_brain_updated = on_brain_updated
        self._task_checklist = TaskChecklist()
        self.undo_manager = UndoManager()

    # ------------------------------------------------------------------
    # Path safety
    # ------------------------------------------------------------------

    def _get_project_root(self) -> Path:
        raw_root = (self._project_root_getter() or "").strip()
        if not raw_root:
            raise ValueError("No active project directory is selected.")
        root = Path(raw_root).resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Active project directory does not exist: {root}")
        return root

    def _resolve_project_path(self, rel_path: str, *, allow_root: bool = False) -> tuple[Path, Path]:
        root = self._get_project_root()
        cleaned = (rel_path or "").strip()
        if not cleaned or cleaned == ".":
            if allow_root:
                return root, root
            raise ValueError("File path is required.")

        candidate_raw = Path(cleaned)
        if candidate_raw.is_absolute():
            raise ValueError(f"Path must be relative to the project root: {rel_path}")

        target = (root / candidate_raw).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes active project directory: {rel_path}") from exc
        return root, target

    # ------------------------------------------------------------------
    # Workspace File Tools
    # ------------------------------------------------------------------

    def list_project_files(self, subdir: str = "", pattern: str = "") -> ToolResult:
        """List files within the active project directory."""
        root, base = self._resolve_project_path(subdir, allow_root=True)
        if not base.exists() or not base.is_dir():
            return ToolResult(ok=False, summary="Directory not found", output=f"Not a directory: {subdir}")

        matches: list[str] = []
        max_files = 250
        truncated = False
        pat = (pattern or "").strip()

        for path in sorted(base.rglob("*")):
            if path.is_symlink():
                continue
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            try:
                path.resolve().relative_to(root)
            except (OSError, ValueError):
                continue
            rel = path.relative_to(root).as_posix()
            if pat and not (fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.name, pat)):
                continue
            matches.append(rel)
            if len(matches) >= max_files:
                truncated = True
                break

        if not matches:
            return ToolResult(ok=True, summary="0 files found", output="No matching files found.")

        out = "\n".join(matches)
        if truncated:
            out += f"\n... (truncated at {max_files} files)"
        return ToolResult(ok=True, summary=f"{len(matches)} file(s)", output=out)

    def search_in_files(self, query: str, glob: str = "") -> ToolResult:
        """Search for *query* across text files in the active project."""
        if not query:
            return ToolResult(ok=False, summary="Empty query", output="Search query must not be empty.")

        root = self._get_project_root()
        pat = (glob or "").strip()
        needle = query.lower()
        hits: list[str] = []
        max_hits = 60

        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                continue
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            try:
                path.resolve().relative_to(root)
            except (OSError, ValueError):
                continue
            rel = path.relative_to(root).as_posix()
            if pat and not (fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path.name, pat)):
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    hits.append(f"{rel}:{idx}: {line.strip()[:200]}")
                    if len(hits) >= max_hits:
                        break
            if len(hits) >= max_hits:
                break

        if not hits:
            return ToolResult(ok=True, summary="0 matches", output=f"No matches for '{query}'.")
        return ToolResult(ok=True, summary=f"{len(hits)} match(es)", output="\n".join(hits))

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolResult:
        """Read a line range from a file inside the active project."""
        _, target = self._resolve_project_path(path)
        if not target.exists() or not target.is_file():
            return ToolResult(ok=False, summary="File not found", output=f"File not found: {path}")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = max(start, int(end_line))
        slice_lines = lines[start - 1 : end]
        numbered = [f"{i}: {ln}" for i, ln in enumerate(slice_lines, start=start)]
        header = f"{path} (lines {start}-{min(end, total)} of {total})"
        body = "\n".join(numbered) if numbered else "(empty range)"
        return ToolResult(ok=True, summary=header, output=f"{header}\n{body}")

    def create_file(self, path: str, content: str, overwrite: bool = False) -> ToolResult:
        """Create (or optionally overwrite) a file in the active project, recording undo state."""
        root, target = self._resolve_project_path(path)
        rel = target.relative_to(root).as_posix()

        if target.exists():
            if not target.is_file():
                return ToolResult(ok=False, summary="Target is a directory", output=f"Not a file: {rel}")
            if not overwrite:
                return ToolResult(
                    ok=False,
                    summary="File already exists",
                    output=f"File '{rel}' already exists and overwrite=False.",
                )
            prev_bytes = target.read_bytes()
            old_text = prev_bytes.decode("utf-8", errors="replace")
            target.write_bytes(content.encode("utf-8"))
            undo_id = self.undo_manager.record_modify(target, prev_bytes)
            diff_text = compute_unified_diff(old_text, content, rel)
            return ToolResult(
                ok=True,
                summary=f"Overwrote {rel}",
                output=f"Overwrote {rel} ({len(content)} chars). undo_id={undo_id}",
                undo_id=undo_id,
                changed_files=[rel],
                diff=diff_text,
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        undo_id = self.undo_manager.record_create(target)
        diff_text = compute_unified_diff("", content, rel)
        return ToolResult(
            ok=True,
            summary=f"Created {rel}",
            output=f"Created {rel} ({len(content)} chars). undo_id={undo_id}",
            undo_id=undo_id,
            changed_files=[rel],
            diff=diff_text,
        )

    def edit_file(self, path: str, target: str, replacement: str) -> ToolResult:
        """Replace exact occurrences of *target* with *replacement* in a project file."""
        if not target:
            return ToolResult(ok=False, summary="Empty target", output="Target string must not be empty.")

        root, file_path = self._resolve_project_path(path)
        rel = file_path.relative_to(root).as_posix()
        if not file_path.exists() or not file_path.is_file():
            return ToolResult(ok=False, summary="File not found", output=f"File not found: {rel}")

        prev_bytes = file_path.read_bytes()
        text = prev_bytes.decode("utf-8", errors="replace")
        count = text.count(target)
        if count == 0:
            return ToolResult(
                ok=False,
                summary="Target text not found",
                output=f"Target text was not found in '{rel}'.",
            )

        new_text = text.replace(target, replacement)
        file_path.write_bytes(new_text.encode("utf-8"))
        undo_id = self.undo_manager.record_modify(file_path, prev_bytes)
        diff_text = compute_unified_diff(text, new_text, rel)
        return ToolResult(
            ok=True,
            summary=f"Edited {rel} ({count} replacement(s))",
            output=f"Updated {rel} ({count} replacement(s)). undo_id={undo_id}",
            undo_id=undo_id,
            changed_files=[rel],
            diff=diff_text,
        )

    def run_command(self, command: str, timeout_sec: int = 60) -> ToolResult:
        """Execute a terminal command via TerminalRunner in the active project root."""
        if self._terminal_runner is None:
            return ToolResult(
                ok=False,
                summary="Terminal runner unavailable",
                output="Terminal runner is not configured.",
            )
        cwd = (self._project_root_getter() or "").strip() or os.getcwd()
        stop_ev = self._stop_event_getter() if self._stop_event_getter is not None else None
        timeout = max(1, min(int(timeout_sec), 300))
        res = self._terminal_runner.run(
            command,
            cwd=cwd,
            timeout_sec=timeout,
            stop_event=stop_ev,
        )
        if res.timed_out:
            summary = f"Timed out ({res.duration_sec:.2f}s)"
        elif res.aborted:
            summary = "Aborted"
        else:
            summary = f"Exit {res.exit_code} ({res.duration_sec:.2f}s)"

        parts = [f"exit_code={res.exit_code} duration={res.duration_sec:.2f}s category={res.category}"]
        if res.stdout:
            parts.append(f"STDOUT:\n{res.stdout}")
        if res.stderr:
            parts.append(f"STDERR:\n{res.stderr}")
        return ToolResult(ok=bool(res.ok), summary=summary, output="\n\n".join(parts))

    def update_tasks(self, steps: list[dict[str, Any]]) -> ToolResult:
        """Update the live multi-step task checklist shown to the user."""
        if not isinstance(steps, list):
            return ToolResult(
                ok=False,
                summary="Invalid steps",
                output="'steps' must be a list of task objects.",
            )
        items = self._task_checklist.update(steps)
        if self._on_tasks_updated is not None:
            try:
                self._on_tasks_updated(list(items))
            except Exception:
                pass
        return ToolResult(
            ok=True,
            summary=self._task_checklist.summary_line(),
            output=self._task_checklist.format_markdown(),
        )

    # ------------------------------------------------------------------
    # Web Tools
    # ------------------------------------------------------------------

    @staticmethod
    def _close_response(resp: Any) -> None:
        close_fn = getattr(resp, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    @staticmethod
    def _clean_html_fragment(raw_text: str) -> str:
        if not raw_text:
            return ""
        unescaped = html.unescape(raw_text)
        stripped = re.sub(r"<[^>]+>", " ", unescaped)
        return " ".join(html.unescape(stripped).split())

    @staticmethod
    def _format_search_results(items: list[dict[str, str]]) -> str:
        lines: list[str] = []
        for idx, item in enumerate(items, start=1):
            lines.append(f"{idx}. **[{item['title']}]({item['url']})**")
            if item.get("snippet"):
                lines.append(f"   {item['snippet']}")
        return "\n".join(lines)

    @staticmethod
    def _is_poisoned_search_results(query: str, items: list[dict[str, str]]) -> bool:
        """Return True when search results appear unrelated or dominated by honeypot login/translate pages."""
        if not items:
            return False

        all_tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
        meaningful = [t for t in all_tokens if len(t) >= 3 and t not in _SEARCH_STOPWORDS]
        if not meaningful:
            meaningful = all_tokens
        if not meaningful:
            return False

        sample = items[:5]
        honeypot_hits = sum(
            1
            for it in sample
            if any(dom in str(it.get("url", "")).lower() for dom in _BING_HONEYPOT_DOMAINS)
        )
        honeypot_query_tokens = {"google", "translate", "classroom", "microsoft", "login", "account"}
        if honeypot_hits >= max(2, (len(sample) + 1) // 2) and not any(
            t in honeypot_query_tokens for t in all_tokens
        ):
            return True

        haystack = " ".join(
            f"{it.get('title', '')} {it.get('url', '')} {it.get('snippet', '')}"
            for it in sample
        ).lower()
        has_overlap = any(
            (tok in haystack) or (len(tok) >= 5 and tok[:4] in haystack)
            for tok in meaningful
        )
        return not has_overlap

    def _search_tavily(self, query: str, limit: int, api_key: str) -> list[dict[str, str]]:
        resp = None
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "max_results": limit,
                    "search_depth": "basic",
                },
                timeout=12,
            )
            status_code = getattr(resp, "status_code", 200)
            if status_code != 200:
                resp.raise_for_status()
                raise RuntimeError(f"HTTP {status_code}")
            payload = resp.json() or {}
            items: list[dict[str, str]] = []
            for row in payload.get("results", []) or []:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or "").strip()
                url = str(row.get("url") or "").strip()
                snippet = str(row.get("content") or "").strip()
                if title and url:
                    items.append({"title": title, "url": url, "snippet": snippet})
                    if len(items) >= limit:
                        break
            return items
        finally:
            if resp is not None:
                self._close_response(resp)

    def _search_serper(self, query: str, limit: int, api_key: str) -> list[dict[str, str]]:
        resp = None
        try:
            resp = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "num": limit},
                timeout=12,
            )
            status_code = getattr(resp, "status_code", 200)
            if status_code != 200:
                resp.raise_for_status()
                raise RuntimeError(f"HTTP {status_code}")
            payload = resp.json() or {}
            items: list[dict[str, str]] = []
            for row in payload.get("organic", []) or []:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or "").strip()
                url = str(row.get("link") or "").strip()
                snippet = str(row.get("snippet") or "").strip()
                if title and url:
                    items.append({"title": title, "url": url, "snippet": snippet})
                    if len(items) >= limit:
                        break
            return items
        finally:
            if resp is not None:
                self._close_response(resp)

    def _search_brave(self, query: str, limit: int, api_key: str) -> list[dict[str, str]]:
        resp = None
        try:
            resp = requests.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
                params={"q": query, "count": limit},
                timeout=12,
            )
            status_code = getattr(resp, "status_code", 200)
            if status_code != 200:
                resp.raise_for_status()
                raise RuntimeError(f"HTTP {status_code}")
            payload = resp.json() or {}
            web_block = payload.get("web") if isinstance(payload.get("web"), dict) else {}
            items: list[dict[str, str]] = []
            for row in (web_block or {}).get("results", []) or []:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or "").strip()
                url = str(row.get("url") or "").strip()
                snippet = str(row.get("description") or "").strip()
                if title and url:
                    items.append({"title": title, "url": url, "snippet": snippet})
                    if len(items) >= limit:
                        break
            return items
        finally:
            if resp is not None:
                self._close_response(resp)

    def _search_ollama_web(self, query: str, limit: int, api_key: str) -> list[dict[str, str]]:
        resp = None
        try:
            resp = requests.post(
                "https://ollama.com/api/web_search",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"query": query, "max_results": limit},
                timeout=12,
            )
            status_code = getattr(resp, "status_code", 200)
            if status_code != 200:
                resp.raise_for_status()
                raise RuntimeError(f"HTTP {status_code}")
            payload = resp.json() or {}
            items: list[dict[str, str]] = []
            for row in payload.get("results", []) or []:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or "").strip()
                url = str(row.get("url") or "").strip()
                snippet = str(row.get("content") or "").strip()
                if title and url:
                    items.append({"title": title, "url": url, "snippet": snippet})
                    if len(items) >= limit:
                        break
            return items
        finally:
            if resp is not None:
                self._close_response(resp)

    def web_search(self, query: str, max_results: int = 5) -> ToolResult:
        """Search the web via optional API provider or free cascade: Bing RSS -> DuckDuckGo -> Wikipedia."""
        clean_q = (query or "").strip()
        if not clean_q:
            return ToolResult(ok=False, summary="Empty query", output="Search query must not be empty.")

        limit = max(1, min(int(max_results), 20))
        any_http_200 = False
        bing_poisoned = False
        errors: list[str] = []

        # 0. Optional configured API provider (falls back to free cascade if blank/error)
        provider = str(config.get("web_search_provider") or "Auto (Free)").strip()
        api_key = str(config.get("web_search_api_key") or "").strip()
        if provider != "Auto (Free)" and not api_key:
            env_key = _WEB_SEARCH_ENV_KEYS.get(provider, "")
            if env_key:
                api_key = os.environ.get(env_key, "").strip()

        if provider != "Auto (Free)" and api_key:
            provider_map: dict[str, Callable[[str, int, str], list[dict[str, str]]]] = {
                "Tavily": self._search_tavily,
                "Serper (Google)": self._search_serper,
                "Brave": self._search_brave,
                "Ollama Web": self._search_ollama_web,
            }
            search_fn = provider_map.get(provider)
            if search_fn is not None:
                try:
                    items = search_fn(clean_q, limit, api_key)
                    if items:
                        return ToolResult(
                            ok=True,
                            summary=f"{len(items)} web result(s) via {provider}",
                            output=self._format_search_results(items),
                        )
                    any_http_200 = True
                except Exception as exc:
                    err_msg = str(exc)
                    if api_key:
                        err_msg = err_msg.replace(api_key, "***")
                    errors.append(f"{provider}: {err_msg}")

        # 1. Primary — Bing RSS
        bing_resp = None
        try:
            bing_resp = requests.get(
                "https://www.bing.com/search",
                params={"q": clean_q, "format": "rss"},
                headers=_HTTP_HEADERS,
                timeout=12,
            )
            status_code = getattr(bing_resp, "status_code", 200)
            if status_code != 200:
                bing_resp.raise_for_status()
                errors.append(f"Bing RSS: HTTP {status_code}")
            else:
                root = ET.fromstring(bing_resp.text)
                items = []
                for item_el in root.findall(".//item"):
                    title = self._clean_html_fragment(item_el.findtext("title") or "")
                    link = (item_el.findtext("link") or "").strip()
                    snippet = self._clean_html_fragment(item_el.findtext("description") or "")
                    if title and link:
                        items.append({"title": title, "url": link, "snippet": snippet})
                        if len(items) >= limit:
                            break
                if items:
                    if self._is_poisoned_search_results(clean_q, items):
                        bing_poisoned = True
                        errors.append("Bing RSS: discarded unrelated anti-bot/honeypot results")
                    else:
                        any_http_200 = True
                        return ToolResult(
                            ok=True,
                            summary=f"{len(items)} web result(s) via Bing",
                            output=self._format_search_results(items),
                        )
                else:
                    any_http_200 = True
        except Exception as exc:
            errors.append(f"Bing RSS: {exc}")
        finally:
            if bing_resp is not None:
                self._close_response(bing_resp)

        # 2. Fallback 1 — DuckDuckGo HTML (skip HTTP 202 anti-bot challenge pages)
        ddg_resp = None
        try:
            ddg_resp = requests.post(
                "https://html.duckduckgo.com/html/",
                data={"q": clean_q},
                headers=_HTTP_HEADERS,
                timeout=12,
            )
            status_code = getattr(ddg_resp, "status_code", 200)
            if status_code != 200:
                if status_code >= 400:
                    ddg_resp.raise_for_status()
                errors.append(f"DuckDuckGo: HTTP {status_code}")
            else:
                parser = _DuckDuckGoParser()
                parser.feed(ddg_resp.text)
                parser.close()
                items = parser.results[:limit]
                any_http_200 = True
                if items:
                    return ToolResult(
                        ok=True,
                        summary=f"{len(items)} web result(s) via DuckDuckGo",
                        output=self._format_search_results(items),
                    )
        except Exception as exc:
            errors.append(f"DuckDuckGo: {exc}")
        finally:
            if ddg_resp is not None:
                self._close_response(ddg_resp)

        # 3. Fallback 2 — Wikipedia OpenSearch API
        wiki_resp = None
        try:
            wiki_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "opensearch",
                    "search": clean_q,
                    "limit": limit,
                    "format": "json",
                },
                headers={"User-Agent": "OllamaGUI/2.1.0 (local-desktop-client)"},
                timeout=12,
            )
            status_code = getattr(wiki_resp, "status_code", 200)
            if status_code != 200:
                wiki_resp.raise_for_status()
                errors.append(f"Wikipedia: HTTP {status_code}")
            else:
                payload = wiki_resp.json()
                if not isinstance(payload, list) or len(payload) < 4:
                    raise ValueError("Unexpected Wikipedia OpenSearch payload")
                titles = payload[1] if isinstance(payload[1], list) else []
                descriptions = payload[2] if isinstance(payload[2], list) else []
                urls = payload[3] if isinstance(payload[3], list) else []
                items = []
                for idx, (title, url) in enumerate(zip(titles, urls)):
                    clean_title = str(title or "").strip()
                    clean_url = str(url or "").strip()
                    desc = str(descriptions[idx] or "").strip() if idx < len(descriptions) else ""
                    if clean_title and clean_url:
                        items.append({"title": clean_title, "url": clean_url, "snippet": desc})
                        if len(items) >= limit:
                            break
                any_http_200 = True
                if items:
                    return ToolResult(
                        ok=True,
                        summary=f"{len(items)} web result(s) via Wikipedia",
                        output=self._format_search_results(items),
                    )
        except Exception as exc:
            errors.append(f"Wikipedia: {exc}")
        finally:
            if wiki_resp is not None:
                self._close_response(wiki_resp)

        if bing_poisoned:
            err_detail = "\n".join(f"- {e}" for e in errors) if errors else ""
            return ToolResult(
                ok=False,
                summary="Unrelated results filtered",
                output=(
                    f"Bing returned unrelated anti-bot results for '{clean_q}', "
                    "and fallback search engines returned no usable results.\n"
                    "Double-check spelling or add descriptive keywords to narrow the query.\n"
                    "Tip: For reliable searches, add an optional free Tavily or Serper API key "
                    "in Brainstorm → Settings → Agent & Models."
                    + (f"\n\nDetails:\n{err_detail}" if err_detail else "")
                ),
            )

        if any_http_200:
            return ToolResult(
                ok=True,
                summary="0 results",
                output=f"No web results for '{clean_q}'.",
            )

        err_detail = "\n".join(f"- {e}" for e in errors) if errors else "- Unknown error"
        return ToolResult(
            ok=False,
            summary="Search failed",
            output=f"All web search providers failed for '{clean_q}':\n{err_detail}",
        )

    def fetch_webpage(self, url: str, max_chars: int = 8000) -> ToolResult:
        """Fetch an http(s) webpage and return stripped readable text."""
        clean_url = (url or "").strip()
        parsed = urlparse(clean_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            return ToolResult(
                ok=False,
                summary="Invalid URL",
                output=f"Only http:// and https:// URLs are supported: {url}",
            )

        max_download_bytes = 2 * 1024 * 1024
        resp = requests.get(clean_url, headers=_HTTP_HEADERS, stream=True, timeout=15)
        try:
            resp.raise_for_status()
            headers = getattr(resp, "headers", None)
            ctype = ""
            if isinstance(headers, dict) or hasattr(headers, "get"):
                raw_ct = headers.get("Content-Type", "")
                if isinstance(raw_ct, str):
                    ctype = raw_ct.split(";", 1)[0].strip().lower()
            if ctype and not (
                ctype.startswith("text/")
                or "json" in ctype
                or "xml" in ctype
                or "html" in ctype
            ):
                return ToolResult(
                    ok=False,
                    summary="Unsupported content type",
                    output=f"Unsupported Content-Type '{ctype}' for {clean_url}",
                )

            chunks: list[bytes] = []
            total_bytes = 0
            iter_fn = getattr(resp, "iter_content", None)
            if callable(iter_fn):
                for chunk in iter_fn(chunk_size=16384):
                    if not isinstance(chunk, (bytes, bytearray)):
                        continue
                    remaining = max_download_bytes - total_bytes
                    if remaining <= 0:
                        break
                    if len(chunk) > remaining:
                        chunks.append(bytes(chunk[:remaining]))
                        total_bytes += remaining
                        break
                    chunks.append(bytes(chunk))
                    total_bytes += len(chunk)

            if chunks:
                encoding = getattr(resp, "encoding", None)
                if not isinstance(encoding, str) or not encoding:
                    encoding = "utf-8"
                html_text = b"".join(chunks).decode(encoding, errors="replace")
            else:
                raw_text = getattr(resp, "text", "")
                html_text = raw_text if isinstance(raw_text, str) else ""
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        parser = _ReadableTextParser()
        parser.feed(html_text)
        parser.close()
        text = parser.get_text()

        limit = max(100, int(max_chars))
        if len(text) > limit:
            text = text[:limit].rstrip() + "\n...[truncated]"

        return ToolResult(
            ok=True,
            summary=f"Fetched {parsed.netloc} ({len(text)} chars)",
            output=text or "(no readable text extracted)",
        )

    # ------------------------------------------------------------------
    # Ollama GUI Self-Management Tools
    # ------------------------------------------------------------------

    def _require_app(self) -> Any:
        if self._app is None:
            raise RuntimeError("Ollama GUI app context is not available.")
        return self._app

    def list_ollama_models(self) -> ToolResult:
        """List local Ollama models with running status, VRAM, and context limits."""
        app = self._require_app()
        mgr = getattr(app, "model_manager", None)
        if mgr is None:
            return ToolResult(ok=False, summary="No model manager", output="App model_manager is unavailable.")

        models = mgr.refresh_models()
        if not models:
            return ToolResult(ok=True, summary="0 models", output="No local Ollama models found.")

        lines: list[str] = []
        for m in models:
            status = "RUNNING" if getattr(m, "is_running", False) else "idle"
            nick = f" ({m.nickname})" if getattr(m, "nickname", "") else ""
            ctx_parts = []
            if getattr(m, "active_context_length", None):
                ctx_parts.append(f"active_ctx={m.active_context_length}")
            if getattr(m, "max_context_length", None):
                ctx_parts.append(f"max_ctx={m.max_context_length}")
            ctx_str = ", ".join(ctx_parts) if ctx_parts else "ctx=?"
            proc = f", {m.processor}" if getattr(m, "processor", None) else ""
            lines.append(f"- {m.name}{nick} [{status}, {getattr(m, 'size_display', '?')}, {ctx_str}{proc}]")
        return ToolResult(ok=True, summary=f"{len(models)} model(s)", output="\n".join(lines))

    def get_gpu_status(self) -> ToolResult:
        """Report local NVIDIA GPU VRAM usage and running models."""
        self._require_app()
        gpus = hardware.get_gpu_info()
        lines: list[str] = []
        if gpus:
            for g in gpus:
                lines.append(
                    f"GPU: {g.name} — {g.vram_used_mb} / {g.vram_total_mb} MB ({g.usage_percent:.1f}%)"
                )
        else:
            lines.append("GPU: No NVIDIA GPU telemetry available.")

        mgr = getattr(self._app, "model_manager", None)
        if mgr is not None:
            try:
                models = mgr.refresh_models()
                running = [m for m in models if getattr(m, "is_running", False)]
                if running:
                    lines.append("Running models:")
                    for m in running:
                        lines.append(f"- {m.name} ({getattr(m, 'processor', 'unknown')})")
            except Exception:
                pass

        return ToolResult(ok=True, summary=f"{len(gpus)} GPU(s)", output="\n".join(lines))

    def load_ollama_model(
        self,
        name: str,
        num_ctx: int | None = None,
        keep_alive: str = "1h",
    ) -> ToolResult:
        """Preload an Ollama model into memory."""
        app = self._require_app()
        mgr = getattr(app, "model_manager", None)
        if mgr is None:
            return ToolResult(ok=False, summary="No model manager", output="App model_manager is unavailable.")

        mgr.launch_model(name=name, num_ctx=num_ctx, keep_alive=keep_alive)
        ctx_msg = f" with num_ctx={num_ctx}" if num_ctx else ""
        return ToolResult(
            ok=True,
            summary=f"Loaded {name}",
            output=f"Loaded {name}{ctx_msg} (keep_alive={keep_alive}).",
        )

    def unload_ollama_model(self, name: str) -> ToolResult:
        """Unload an Ollama model from memory."""
        app = self._require_app()
        mgr = getattr(app, "model_manager", None)
        if mgr is None:
            return ToolResult(ok=False, summary="No model manager", output="App model_manager is unavailable.")

        mgr.stop_model(name)
        return ToolResult(ok=True, summary=f"Unloaded {name}", output=f"Unloaded {name} from memory.")

    def get_model_settings(self, name: str) -> ToolResult:
        """Read saved per-model settings and nickname."""
        self._require_app()
        cfg = config.get_model_config(name)
        nick = config.get_nickname(name)
        payload = {"name": name, "nickname": nick, "config": cfg}
        return ToolResult(
            ok=True,
            summary=f"Settings for {name}",
            output=json.dumps(payload, indent=2),
        )

    def update_model_settings(
        self,
        name: str,
        num_ctx: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str | None = None,
        system_prompt: str | None = None,
    ) -> ToolResult:
        """Update saved per-model runtime and sampling settings."""
        self._require_app()
        partial: dict[str, Any] = {}
        if num_ctx is not None:
            partial["num_ctx"] = int(num_ctx)
        if temperature is not None:
            partial["temperature"] = float(temperature)
        if top_p is not None:
            partial["top_p"] = float(top_p)
        if top_k is not None:
            partial["top_k"] = int(top_k)
        if repeat_penalty is not None:
            partial["repeat_penalty"] = float(repeat_penalty)
        if keep_alive is not None:
            partial["keep_alive"] = keep_alive
        if system_prompt is not None:
            partial["system"] = system_prompt

        config.update_model_config(name, partial)
        updated = config.get_model_config(name)
        return ToolResult(
            ok=True,
            summary=f"Updated settings for {name}",
            output=json.dumps({"name": name, "config": updated}, indent=2),
        )

    def list_profiles(self) -> ToolResult:
        """List saved workspace profiles."""
        self._require_app()
        profiles = config.get_profiles()
        startup = config.get("startup_profile") or ""
        if not profiles:
            return ToolResult(ok=True, summary="0 profiles", output="No workspace profiles saved.")
        lines: list[str] = []
        for pname, pdata in profiles.items():
            mark = " (startup)" if pname == startup else ""
            models = [m.get("name", "?") for m in (pdata.get("models") or [])]
            lines.append(f"- {pname}{mark}: {', '.join(models) if models else '(empty)'}")
        return ToolResult(ok=True, summary=f"{len(profiles)} profile(s)", output="\n".join(lines))

    def apply_profile(self, name: str) -> ToolResult:
        """Activate a saved workspace profile."""
        app = self._require_app()
        mgr = getattr(app, "model_manager", None)
        if mgr is None:
            return ToolResult(ok=False, summary="No model manager", output="App model_manager is unavailable.")

        mgr.apply_profile(name)
        return ToolResult(ok=True, summary=f"Applied profile {name}", output=f"Applied profile '{name}'.")

    def delegate_to_model(self, model: str, prompt: str, system: str = "") -> ToolResult:
        """Delegate a sub-task to another local Ollama model synchronously."""
        app = self._require_app()
        client = getattr(app, "client", None)
        if client is None:
            return ToolResult(ok=False, summary="No Ollama client", output="App client is unavailable.")
        target_model = str(model or "").strip()
        target_prompt = str(prompt or "").strip()
        if not target_model:
            return ToolResult(ok=False, summary="Missing model", output="model must not be empty.")
        if not target_prompt:
            return ToolResult(ok=False, summary="Missing prompt", output="prompt must not be empty.")

        messages: list[dict[str, str]] = []
        if system and str(system).strip():
            messages.append({"role": "system", "content": str(system).strip()})
        messages.append({"role": "user", "content": target_prompt})

        stop_ev = self._stop_event_getter() if self._stop_event_getter is not None else None
        res = client.chat(model=target_model, messages=messages, think=None, stop_event=stop_ev)
        if res.get("aborted"):
            return ToolResult(ok=False, summary=f"{target_model} aborted", output="Delegated call was aborted.")
        content = str(res.get("content") or "").strip()
        meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
        prompt_tokens = meta.get("prompt_eval_count")
        eval_tokens = meta.get("eval_count")
        if prompt_tokens is not None or eval_tokens is not None:
            token_summary = (
                f"[model={target_model}, prompt_tokens={prompt_tokens or 0}, "
                f"completion_tokens={eval_tokens or 0}]"
            )
        else:
            token_summary = f"[model={target_model}]"
        output = f"{content}\n\n{token_summary}" if content else token_summary
        return ToolResult(ok=True, summary=f"Delegated to {target_model}", output=output)

    def run_subagent(self, role: str, task: str, model: str = "") -> ToolResult:
        """Run an isolated read-only subagent loop (max 4 steps) and return its summary."""
        app = self._require_app()
        client = getattr(app, "client", None)
        if client is None:
            return ToolResult(ok=False, summary="No Ollama client", output="App client is unavailable.")

        clean_role = str(role or "Researcher").strip() or "Researcher"
        clean_task = str(task or "").strip()
        if not clean_task:
            return ToolResult(ok=False, summary="Missing task", output="task must not be empty.")

        target_model = str(model or "").strip()
        if not target_model and self._active_model_getter is not None:
            target_model = str(self._active_model_getter() or "").strip()
        if not target_model:
            return ToolResult(
                ok=False,
                summary="No model available",
                output="No model specified and no active model is available.",
            )

        ro_tools = self.get_ollama_tools(
            include_files=True,
            include_web=True,
            include_self=False,
            include_mcp=False,
            plan_mode=True,
        )
        allowed_names = {
            t.get("function", {}).get("name", "")
            for t in ro_tools
            if isinstance(t, dict)
        }
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"You are a focused read-only subagent acting as: {clean_role}. "
                    "Use the provided read-only tools to investigate and return a concise, factual summary."
                ),
            },
            {"role": "user", "content": clean_task},
        ]
        stop_ev = self._stop_event_getter() if self._stop_event_getter is not None else None
        final_content = ""

        for _step in range(4):
            if stop_ev is not None and stop_ev.is_set():
                return ToolResult(
                    ok=False,
                    summary=f"Subagent ({clean_role}) aborted",
                    output="Subagent execution aborted.",
                )

            res = client.chat(
                model=target_model,
                messages=messages,
                tools=ro_tools,
                think=None,
                stop_event=stop_ev,
            )
            if res.get("aborted"):
                return ToolResult(
                    ok=False,
                    summary=f"Subagent ({clean_role}) aborted",
                    output="Subagent call was aborted.",
                )

            final_content = str(res.get("content") or "").strip()
            tool_calls = res.get("tool_calls") or []
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": final_content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else {}
                fn = fn if isinstance(fn, dict) else {}
                tname = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        targs = json.loads(raw_args)
                    except json.JSONDecodeError:
                        targs = {}
                elif isinstance(raw_args, dict):
                    targs = raw_args
                else:
                    targs = {}

                if tname not in allowed_names:
                    tool_out = f"Tool '{tname}' is not allowed in read-only subagent."
                else:
                    tool_out = self.execute(tname, targs).output
                messages.append({"role": "tool", "tool_name": tname, "content": tool_out})

        return ToolResult(
            ok=True,
            summary=f"Subagent ({clean_role}) finished",
            output=final_content or "Subagent completed without a text summary.",
        )

    # ------------------------------------------------------------------
    # Project Memory Tools
    # ------------------------------------------------------------------

    def remember_decision(self, note: str) -> ToolResult:
        """Append a dated decision or fact to the active project's memory file."""
        clean_note = str(note or "").strip()
        if not clean_note:
            return ToolResult(ok=False, summary="Empty note", output="note must not be empty.")
        path = append_project_memory((self._project_root_getter() or "").strip(), clean_note)
        return ToolResult(
            ok=True,
            summary="Saved to project memory",
            output=f"Recorded decision in {path}: {clean_note}",
        )

    def read_project_memory(self) -> ToolResult:
        """Read persistent markdown memory for the active project."""
        content = load_project_memory((self._project_root_getter() or "").strip())
        if not content.strip():
            return ToolResult(ok=True, summary="Memory empty", output="No project memory recorded yet.")
        return ToolResult(ok=True, summary=f"Read {len(content)} chars", output=content)

    # ------------------------------------------------------------------
    # Project Brain Tools
    # ------------------------------------------------------------------

    def _get_brain(self) -> ProjectBrain:
        if self._brain_getter is not None:
            return self._brain_getter()
        return ProjectBrain((self._project_root_getter() or "").strip())

    def list_brain_assets(
        self,
        kind: str = "all",
        query: str = "",
        limit: int = 20,
    ) -> ToolResult:
        """List stored images, files, and artifacts in Project Brain."""
        brain = self._get_brain()
        cap = max(1, min(int(limit), 100))
        clean_kind = (kind or "all").strip().lower() or "all"
        assets = brain.list_assets(kind=clean_kind, query=query, limit=cap)
        if not assets:
            return ToolResult(
                ok=True,
                summary="0 brain assets",
                output="No matching assets found in Project Brain.",
            )

        lines: list[str] = []
        for asset in assets:
            dims_or_size = (
                f"{asset.width}x{asset.height}"
                if asset.kind == "image" and asset.width > 0 and asset.height > 0
                else f"{asset.size_bytes} B"
            )
            caption_part = f' — "{asset.caption}"' if asset.caption else ""
            tags_part = f" tags={','.join(asset.tags)}" if asset.tags else ""
            lines.append(
                f"- [{asset.id} | {asset.kind} | {dims_or_size}] {asset.name}"
                f"{caption_part}{tags_part} (path: {asset.abs_path})"
            )
        return ToolResult(
            ok=True,
            summary=f"{len(assets)} brain asset(s)",
            output="\n".join(lines),
        )

    def view_image(self, target: str) -> ToolResult:
        """Load an image from Project Brain or the active project for visual inspection."""
        clean_target = (target or "").strip()
        if not clean_target:
            return ToolResult(ok=False, summary="Empty target", output="Image target must not be empty.")

        brain = self._get_brain()
        resolved_path: Path | None = None
        display_name = ""
        asset_id = ""
        access_error: str | None = None

        # (a) Exact asset_id
        asset = brain.get_asset(clean_target)
        if asset is not None:
            if asset.kind != "image":
                return ToolResult(
                    ok=False,
                    summary="Not an image",
                    output=f"Asset '{clean_target}' is kind '{asset.kind}', not an image.",
                )
            resolved_path = Path(asset.abs_path)
            display_name = asset.name
            asset_id = asset.id

        # (b) Relative path inside brain.base_dir (reject traversal)
        if resolved_path is None and not Path(clean_target).is_absolute():
            try:
                brain_base = brain.base_dir.resolve()
                cand = (brain_base / clean_target).resolve()
                cand.relative_to(brain_base)
                if cand.is_file():
                    resolved_path = cand
                    display_name = cand.name
            except (OSError, ValueError):
                pass

        # (c) Path inside active project root (only if project root set)
        if resolved_path is None:
            raw_root = (self._project_root_getter() or "").strip()
            if raw_root and Path(raw_root).is_dir():
                try:
                    _, proj_target = self._resolve_project_path(clean_target)
                    if proj_target.is_file():
                        resolved_path = proj_target
                        display_name = proj_target.name
                except ValueError as exc:
                    access_error = str(exc)

        # (d) Exact abs_path matching an indexed BrainAsset in brain
        if resolved_path is None:
            try:
                target_norm = os.path.normcase(str(Path(clean_target).resolve()))
            except OSError:
                target_norm = os.path.normcase(clean_target)
            for item in brain.list_assets(kind="all", limit=1000):
                item_norm = os.path.normcase(item.abs_path)
                if item.abs_path == clean_target or item_norm == target_norm:
                    if item.kind != "image":
                        return ToolResult(
                            ok=False,
                            summary="Not an image",
                            output=f"Asset '{item.id}' is kind '{item.kind}', not an image.",
                        )
                    cand = Path(item.abs_path)
                    if cand.is_file():
                        resolved_path = cand
                        display_name = item.name
                        asset_id = item.id
                    break

        if resolved_path is None or not resolved_path.is_file():
            detail = access_error or f"Image not found or outside allowed directories: {clean_target}"
            return ToolResult(ok=False, summary="Image not found", output=detail)

        try:
            from PIL import Image

            with Image.open(resolved_path) as im:
                work = im.copy()
            work.thumbnail((1280, 1280))
            if work.mode not in ("RGB", "RGBA"):
                has_alpha = "A" in work.mode or "transparency" in getattr(work, "info", {})
                work = work.convert("RGBA" if has_alpha else "RGB")
            w, h = work.size
            buf = io.BytesIO()
            work.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as exc:
            return ToolResult(
                ok=False,
                summary="Invalid image",
                output=f"Failed to load image '{display_name}': {exc}",
            )

        aid = asset_id or "project_file"
        return ToolResult(
            ok=True,
            summary=f"Loaded image {display_name} ({w}x{h})",
            output=(
                f"Image loaded for visual inspection: {display_name} ({w}x{h})\n"
                f"Path: {resolved_path}\n"
                f"ID: {aid}"
            ),
            images=[b64],
        )

    def read_brain_asset(
        self,
        asset_id: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> ToolResult:
        """Read a stored Project Brain text/artifact slice, or delegate images to view_image."""
        clean_id = (asset_id or "").strip()
        if not clean_id:
            return ToolResult(ok=False, summary="Empty asset_id", output="asset_id must not be empty.")

        brain = self._get_brain()
        asset = brain.get_asset(clean_id)
        if asset is None:
            return ToolResult(
                ok=False,
                summary="Asset not found",
                output=f"Brain asset '{clean_id}' not found.",
            )

        if asset.kind == "image":
            return self.view_image(clean_id)

        try:
            text = Path(asset.abs_path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolResult(
                ok=False,
                summary="Read failed",
                output=f"Failed to read asset '{clean_id}': {exc}",
            )

        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = max(start, int(end_line))
        if end - start + 1 > 250:
            end = start + 250 - 1

        if total == 0:
            return ToolResult(
                ok=True,
                summary=f"{asset.name} (empty)",
                output=f"{asset.name} (id={asset.id}, 0 lines)\n(empty)",
            )
        if start > total:
            return ToolResult(
                ok=True,
                summary=f"{asset.name} (past EOF)",
                output=f"{asset.name} (id={asset.id}, {total} lines total); start_line={start} is past EOF.",
            )

        actual_end = min(end, total)
        header = f"{asset.name} (id={asset.id}, lines {start}-{actual_end} of {total})\n"
        out_parts = [header]
        char_count = len(header)
        max_chars = 12000
        truncated = False
        for idx in range(start, actual_end + 1):
            entry = f"{idx}: {lines[idx - 1]}\n"
            if char_count + len(entry) > max_chars:
                truncated = True
                break
            out_parts.append(entry)
            char_count += len(entry)

        output = "".join(out_parts).rstrip("\n")
        if truncated:
            note = "\n[Output capped at 12000 chars; narrow start_line/end_line to read further.]"
            if len(output) + len(note) <= max_chars:
                output += note
            else:
                output = output[: max_chars - len(note)].rstrip("\n") + note

        return ToolResult(
            ok=True,
            summary=f"{asset.name} (lines {start}-{actual_end} of {total})",
            output=output,
        )

    def save_brain_artifact(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
    ) -> ToolResult:
        """Save a Markdown specification, note, or report to Project Brain."""
        clean_title = (title or "").strip()
        if not clean_title:
            return ToolResult(
                ok=False,
                summary="Empty title",
                output="Artifact title must not be empty.",
            )
        raw_content = content if isinstance(content, str) else str(content or "")
        if not raw_content.strip():
            return ToolResult(
                ok=False,
                summary="Empty content",
                output="Artifact content must not be empty.",
            )

        brain = self._get_brain()
        asset = brain.save_artifact(clean_title, raw_content, tags=tags)
        if self._on_brain_updated is not None:
            try:
                self._on_brain_updated()
            except Exception:
                pass
        return ToolResult(
            ok=True,
            summary=f"Saved artifact {asset.name}",
            output=f"Saved artifact to Project Brain:\nID: {asset.id}\nPath: {asset.abs_path}",
        )

    # ------------------------------------------------------------------
    # Scratch Inspection, Brainstorm Guide & Self-Config Tools
    # ------------------------------------------------------------------

    def read_scratch(
        self,
        scratch_id: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> ToolResult:
        """Read a line slice from an offloaded tool output scratch file."""
        ok, out = self._offloader.read_scratch(
            scratch_id=scratch_id,
            start_line=start_line,
            end_line=end_line,
        )
        return ToolResult(
            ok=ok,
            summary=f"Read scratch {scratch_id}" if ok else "Read scratch failed",
            output=out,
        )

    def search_scratch(self, scratch_id: str, query: str) -> ToolResult:
        """Search case-insensitively inside an offloaded tool output scratch file."""
        ok, out = self._offloader.search_scratch(scratch_id=scratch_id, query=query)
        return ToolResult(
            ok=ok,
            summary=f"Searched scratch {scratch_id}" if ok else "Search scratch failed",
            output=out,
        )

    def get_brainstorm_guide(self, topic: str = "all") -> ToolResult:
        """Return Brainstorm voice/agent troubleshooting and configuration guidance."""
        text = get_guide_section(topic)
        ok = not text.startswith("Unknown guide topic:")
        return ToolResult(
            ok=ok,
            summary=f"Brainstorm guide ({topic})" if ok else "Unknown guide topic",
            output=text,
        )

    def get_brainstorm_settings(self) -> ToolResult:
        """Read current Brainstorm studio settings and valid parameter ranges/choices."""
        payload = {
            "current": {
                "brainstorm_vad_prob": config.get("brainstorm_vad_prob"),
                "brainstorm_silence_sec": config.get("brainstorm_silence_sec"),
                "brainstorm_barge_in": config.get("brainstorm_barge_in"),
                "brainstorm_kokoro_voice": config.get("brainstorm_kokoro_voice"),
                "brainstorm_speed": config.get("brainstorm_speed"),
                "brainstorm_whisper_model": config.get("brainstorm_whisper_model"),
                "brainstorm_chimes": config.get("brainstorm_chimes"),
                "brainstorm_voice_sync": config.get("brainstorm_voice_sync"),
                "brainstorm_hands_free": config.get("brainstorm_hands_free"),
                "brainstorm_smart_turn": bool(config.get("brainstorm_smart_turn")),
                "local_permissions": config.get("local_permissions"),
                "web_search_provider": str(config.get("web_search_provider") or "Auto (Free)"),
                "web_search_has_key": bool(str(config.get("web_search_api_key") or "").strip()),
            },
            "valid_options": {
                "vad_prob": "0.20–0.85",
                "silence_sec": "0.6–1.6",
                "speed": "0.8–1.5",
                "kokoro_voice": list(KOKORO_VOICES),
                "whisper_model": list(WHISPER_MODELS),
                "local_permissions": ["request_review", "auto", "turbo"],
                "web_search_provider": list(WEB_SEARCH_PROVIDERS),
                "barge_in": "boolean",
                "chimes": "boolean",
                "voice_sync": "boolean",
                "hands_free": "boolean",
                "smart_turn": "boolean",
            },
        }
        return ToolResult(
            ok=True,
            summary="Read Brainstorm settings",
            output=json.dumps(payload, indent=2),
        )

    @staticmethod
    def _validate_float_range(name: str, raw: Any, low: float, high: float) -> float:
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be a number between {low} and {high} (got {raw!r}).")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number between {low} and {high} (got {raw!r}).") from exc
        if not math.isfinite(val) or val < low or val > high:
            raise ValueError(f"{name} must be between {low} and {high} (got {val}).")
        return round(val, 2)

    @staticmethod
    def _validate_bool_arg(name: str, raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low == "true":
                return True
            if low == "false":
                return False
        raise ValueError(f"{name} must be a boolean (got {raw!r}).")

    def update_brainstorm_settings(
        self,
        vad_prob: float | None = None,
        silence_sec: float | None = None,
        barge_in: bool | None = None,
        kokoro_voice: str | None = None,
        speed: float | None = None,
        whisper_model: str | None = None,
        chimes: bool | None = None,
        voice_sync: bool | None = None,
        hands_free: bool | None = None,
        smart_turn: bool | None = None,
        local_permissions: str | None = None,
    ) -> ToolResult:
        """Validate, persist, and live-apply Brainstorm voice and permission settings."""
        config_updates: dict[str, Any] = {}
        try:
            if vad_prob is not None:
                config_updates["brainstorm_vad_prob"] = self._validate_float_range(
                    "vad_prob", vad_prob, 0.20, 0.85
                )
            if silence_sec is not None:
                config_updates["brainstorm_silence_sec"] = self._validate_float_range(
                    "silence_sec", silence_sec, 0.6, 1.6
                )
            if speed is not None:
                config_updates["brainstorm_speed"] = self._validate_float_range(
                    "speed", speed, 0.8, 1.5
                )
            if barge_in is not None:
                config_updates["brainstorm_barge_in"] = self._validate_bool_arg("barge_in", barge_in)
            if chimes is not None:
                config_updates["brainstorm_chimes"] = self._validate_bool_arg("chimes", chimes)
            if voice_sync is not None:
                config_updates["brainstorm_voice_sync"] = self._validate_bool_arg("voice_sync", voice_sync)
            if hands_free is not None:
                config_updates["brainstorm_hands_free"] = self._validate_bool_arg("hands_free", hands_free)
            if smart_turn is not None:
                config_updates["brainstorm_smart_turn"] = self._validate_bool_arg("smart_turn", smart_turn)
            if kokoro_voice is not None:
                voice_val = str(kokoro_voice).strip()
                if voice_val not in KOKORO_VOICES:
                    raise ValueError(
                        f"Invalid kokoro_voice {kokoro_voice!r}. Valid choices: {', '.join(KOKORO_VOICES)}."
                    )
                config_updates["brainstorm_kokoro_voice"] = voice_val
            if whisper_model is not None:
                whisper_val = str(whisper_model).strip()
                if whisper_val not in WHISPER_MODELS:
                    raise ValueError(
                        f"Invalid whisper_model {whisper_model!r}. Valid choices: {', '.join(WHISPER_MODELS)}."
                    )
                config_updates["brainstorm_whisper_model"] = whisper_val
            if local_permissions is not None:
                perm_val = str(local_permissions).strip().lower()
                if perm_val not in ("request_review", "auto", "turbo"):
                    raise ValueError(
                        f"Invalid local_permissions {local_permissions!r}. "
                        "Valid choices: request_review, auto, turbo."
                    )
                config_updates["local_permissions"] = perm_val
        except ValueError as exc:
            return ToolResult(ok=False, summary="Invalid Brainstorm setting", output=str(exc))

        if not config_updates:
            return ToolResult(
                ok=False,
                summary="No settings provided",
                output="Provide at least one Brainstorm setting parameter to update.",
            )

        config.save(config_updates)
        if self._brainstorm_settings_cb is not None:
            try:
                self._brainstorm_settings_cb(dict(config_updates))
            except Exception:
                pass

        lines = [f"- {k}: {v}" for k, v in config_updates.items()]
        return ToolResult(
            ok=True,
            summary=f"Updated {len(config_updates)} Brainstorm setting(s)",
            output="Updated Brainstorm settings:\n" + "\n".join(lines),
        )

    # ------------------------------------------------------------------
    # MCP Management Delegation Tools
    # ------------------------------------------------------------------

    def _require_mcp(self) -> Any:
        if self._mcp_manager is None:
            raise RuntimeError("MCP manager is not configured.")
        return self._mcp_manager

    def list_mcp_servers(self) -> ToolResult:
        """List configured MCP servers and their live status."""
        mgr = self._require_mcp()
        servers = mgr.list_servers()
        if not servers:
            return ToolResult(ok=True, summary="0 MCP servers", output="No MCP servers configured.")
        lines: list[str] = []
        for srv in servers:
            st = mgr.get_server_status(srv.name)
            conn = "connected" if st.get("connected") else "disconnected"
            en = "enabled" if srv.enabled else "disabled"
            tools_cnt = st.get("tool_count", 0)
            lines.append(f"- {srv.name} [{srv.transport}, {en}, {conn}, {tools_cnt} tool(s)]")
        return ToolResult(ok=True, summary=f"{len(servers)} MCP server(s)", output="\n".join(lines))

    def add_mcp_server(
        self,
        name: str,
        transport: str,
        command: str = "",
        args: list[str] | None = None,
        url: str = "",
        env: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> ToolResult:
        """Add or update an MCP server configuration."""
        mgr = self._require_mcp()
        cfg = mgr.add_server(
            name=name,
            transport=transport,
            command=command,
            args=args,
            url=url,
            env=env,
            headers=headers,
            enabled=enabled,
        )
        return ToolResult(
            ok=True,
            summary=f"Added MCP server {cfg.name}",
            output=f"Configured MCP server '{cfg.name}' ({cfg.transport}, enabled={cfg.enabled}).",
        )

    def discover_local_mcp_servers(self) -> ToolResult:
        """Discover MCP server configurations from other local AI tools on this machine."""
        mgr = self._require_mcp()
        discovered = discover_local_mcp_configs()
        if not discovered:
            return ToolResult(
                ok=True,
                summary="0 local MCP servers found",
                output=(
                    "No MCP server configurations found in local client configs "
                    "(Antigravity, Claude Desktop, VSCode, Cursor, Windsurf, Claude Code, Gemini CLI)."
                ),
            )

        existing_names = {srv.name for srv in mgr.list_servers()}
        lines = [
            "| Source | Name | Transport | Target | Status |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in discovered:
            cfg = item["config"]
            if cfg.transport == "http":
                target = cfg.url
            else:
                args_str = " ".join(cfg.args)
                target = f"{cfg.command} {args_str}".strip()
            status = "Already added" if item["name"] in existing_names else "Not added"
            lines.append(
                f"| {item['source']} | {item['name']} | {cfg.transport} | `{target}` | {status} |"
            )

        return ToolResult(
            ok=True,
            summary=f"{len(discovered)} local MCP server(s) discovered",
            output="\n".join(lines),
        )

    def toggle_mcp_server(self, name: str, enabled: bool) -> ToolResult:
        """Enable or disable a configured MCP server."""
        mgr = self._require_mcp()
        cfg = mgr.toggle_server(name, bool(enabled))
        if cfg is None:
            return ToolResult(ok=False, summary="Server not found", output=f"MCP server '{name}' not found.")
        state = "enabled" if cfg.enabled else "disabled"
        return ToolResult(ok=True, summary=f"{cfg.name} {state}", output=f"MCP server '{cfg.name}' is now {state}.")

    # ------------------------------------------------------------------
    # Ollama Schema & Execution Dispatch
    # ------------------------------------------------------------------

    def get_ollama_tools(
        self,
        include_files: bool = True,
        include_web: bool = True,
        include_self: bool = True,
        include_mcp: bool = True,
        plan_mode: bool = False,
    ) -> list[dict[str, Any]]:
        """Return Ollama function-calling tool schemas for enabled categories."""
        tools: list[dict[str, Any]] = []

        if include_files:
            tools.extend(
                [
                    _schema(
                        "list_project_files",
                        "List files in the active project directory.",
                        {
                            "subdir": {"type": "string", "description": "Optional relative subdirectory."},
                            "pattern": {"type": "string", "description": "Optional glob pattern (e.g. '*.py')."},
                        },
                    ),
                    _schema(
                        "search_in_files",
                        "Search for a text query across files in the active project.",
                        {
                            "query": {"type": "string", "description": "Case-insensitive substring to search for."},
                            "glob": {"type": "string", "description": "Optional file glob filter (e.g. '*.py')."},
                        },
                        required=["query"],
                    ),
                    _schema(
                        "read_file",
                        "Read a line range from a file in the active project.",
                        {
                            "path": {"type": "string", "description": "Relative file path inside the project."},
                            "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                            "end_line": {"type": "integer", "description": "1-indexed end line (default 200)."},
                        },
                        required=["path"],
                    ),
                    _schema(
                        "create_file",
                        "Create a new file in the active project (or overwrite if overwrite=true).",
                        {
                            "path": {"type": "string", "description": "Relative file path inside the project."},
                            "content": {"type": "string", "description": "Full text content to write."},
                            "overwrite": {"type": "boolean", "description": "Allow overwriting an existing file."},
                        },
                        required=["path", "content"],
                    ),
                    _schema(
                        "edit_file",
                        "Replace exact target text in an existing project file.",
                        {
                            "path": {"type": "string", "description": "Relative file path inside the project."},
                            "target": {"type": "string", "description": "Exact existing text to replace."},
                            "replacement": {"type": "string", "description": "Replacement text."},
                        },
                        required=["path", "target", "replacement"],
                    ),
                    _schema(
                        "remember_decision",
                        "Save a key decision, constraint, or fact to persistent project memory (BRAINSTORM_MEMORY.md).",
                        {
                            "note": {"type": "string", "description": "Concise note or decision to remember."},
                        },
                        required=["note"],
                    ),
                    _schema(
                        "read_project_memory",
                        "Read the persistent project memory (BRAINSTORM_MEMORY.md).",
                        {},
                    ),
                ]
            )

        if include_web:
            tools.extend(
                [
                    _schema(
                        "web_search",
                        "Search the web (Bing RSS primary with DuckDuckGo and Wikipedia fallbacks) and return top results.",
                        {
                            "query": {"type": "string", "description": "Search query."},
                            "max_results": {"type": "integer", "description": "Maximum results (default 5)."},
                        },
                        required=["query"],
                    ),
                    _schema(
                        "fetch_webpage",
                        "Fetch an http(s) webpage and return clean readable text.",
                        {
                            "url": {"type": "string", "description": "Full http:// or https:// URL."},
                            "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)."},
                        },
                        required=["url"],
                    ),
                ]
            )

        if include_self:
            tools.extend(
                [
                    _schema(
                        "get_brainstorm_settings",
                        "Read current Brainstorm studio voice/permission settings and valid ranges/choices.",
                        {},
                    ),
                    _schema(
                        "update_brainstorm_settings",
                        "Update Brainstorm studio voice, VAD, TTS, STT, or local permission settings live.",
                        {
                            "vad_prob": {"type": "number", "description": "VAD speech probability threshold (0.20–0.85)."},
                            "silence_sec": {"type": "number", "description": "End-of-speech pause in seconds (0.6–1.6)."},
                            "barge_in": {"type": "boolean", "description": "Enable voice barge-in interruption."},
                            "kokoro_voice": {
                                "type": "string",
                                "description": f"Kokoro TTS voice ({', '.join(KOKORO_VOICES)}).",
                            },
                            "speed": {"type": "number", "description": "TTS playback speed (0.8–1.5)."},
                            "whisper_model": {
                                "type": "string",
                                "description": f"Whisper STT model ({', '.join(WHISPER_MODELS)}).",
                            },
                            "chimes": {"type": "boolean", "description": "Enable subtle audio chimes."},
                            "voice_sync": {"type": "boolean", "description": "Sync text reveal with spoken TTS."},
                            "hands_free": {"type": "boolean", "description": "Enable hands-free VAD listening."},
                            "smart_turn": {
                                "type": "boolean",
                                "description": "Use Smart Turn v3.2 intonation detection on pauses.",
                            },
                            "local_permissions": {
                                "type": "string",
                                "description": "Local tool permission mode: request_review, auto, or turbo.",
                            },
                        },
                    ),
                ]
            )

        tools.extend(
            [
                _schema(
                    "read_scratch",
                    "Read a line range from an offloaded tool output scratch file.",
                    {
                        "scratch_id": {"type": "string", "description": "Scratch ID from an offloaded output preview."},
                        "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                        "end_line": {"type": "integer", "description": "1-indexed end line (default 120)."},
                    },
                    required=["scratch_id"],
                ),
                _schema(
                    "search_scratch",
                    "Search for text inside an offloaded tool output scratch file.",
                    {
                        "scratch_id": {"type": "string", "description": "Scratch ID from an offloaded output preview."},
                        "query": {"type": "string", "description": "Case-insensitive search text."},
                    },
                    required=["scratch_id", "query"],
                ),
                _schema(
                    "get_brainstorm_guide",
                    "Read Brainstorm troubleshooting and configuration tips for a topic or 'all'.",
                    {
                        "topic": {
                            "type": "string",
                            "description": f"Topic name ('all', {', '.join(GUIDE_TOPICS.keys())}).",
                        },
                    },
                ),
                _schema(
                    "update_tasks",
                    "Update the live multi-step task checklist shown to the user.",
                    {
                        "steps": {
                            "type": "array",
                            "description": "Ordered list of tasks with title and status.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string", "description": "Short task title."},
                                    "status": {
                                        "type": "string",
                                        "enum": ["pending", "in_progress", "done", "skipped"],
                                        "description": "Task status.",
                                    },
                                },
                                "required": ["title", "status"],
                            },
                        },
                    },
                    required=["steps"],
                ),
                _schema(
                    "list_brain_assets",
                    "List stored images, attached files, and artifacts in Project Brain.",
                    {
                        "kind": {
                            "type": "string",
                            "enum": ["all", "image", "file", "artifact"],
                            "description": "Filter by asset kind (default 'all').",
                        },
                        "query": {
                            "type": "string",
                            "description": "Optional case-insensitive filter matching ID, name, caption, or tags.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum assets to return (default 20).",
                        },
                    },
                ),
                _schema(
                    "view_image",
                    "Load an image (by Project Brain asset_id, brain-relative path, or project-relative path) for visual inspection.",
                    {
                        "target": {
                            "type": "string",
                            "description": "Asset ID (e.g. img_...) or relative path inside Project Brain or active project.",
                        },
                    },
                    required=["target"],
                ),
                _schema(
                    "read_brain_asset",
                    "Read a line range from a stored Project Brain file or artifact (images delegate to view_image).",
                    {
                        "asset_id": {"type": "string", "description": "Project Brain asset ID."},
                        "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                        "end_line": {"type": "integer", "description": "1-indexed end line (default 200)."},
                    },
                    required=["asset_id"],
                ),
                _schema(
                    "save_brain_artifact",
                    "Save a persistent Markdown artifact (spec, plan, note, or report) into Project Brain.",
                    {
                        "title": {"type": "string", "description": "Short descriptive title for the artifact."},
                        "content": {"type": "string", "description": "Full Markdown content to save."},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional tags for organizing/searching the artifact.",
                        },
                    },
                    required=["title", "content"],
                ),
            ]
        )

        if include_self and self._app is not None:
            tools.extend(
                [
                    _schema("list_ollama_models", "List all local Ollama models and their running status.", {}),
                    _schema("get_gpu_status", "Get local NVIDIA GPU VRAM usage and active model placement.", {}),
                    _schema(
                        "load_ollama_model",
                        "Preload an Ollama model into VRAM with optional num_ctx and keep_alive.",
                        {
                            "name": {"type": "string", "description": "Model name."},
                            "num_ctx": {"type": "integer", "description": "Optional context window size."},
                            "keep_alive": {"type": "string", "description": "Keep-alive duration (default '1h')."},
                        },
                        required=["name"],
                    ),
                    _schema(
                        "unload_ollama_model",
                        "Unload an Ollama model from memory.",
                        {"name": {"type": "string", "description": "Model name."}},
                        required=["name"],
                    ),
                    _schema(
                        "get_model_settings",
                        "Get saved per-model settings and nickname.",
                        {"name": {"type": "string", "description": "Model name."}},
                        required=["name"],
                    ),
                    _schema(
                        "update_model_settings",
                        "Update saved per-model sampling/runtime settings.",
                        {
                            "name": {"type": "string", "description": "Model name."},
                            "num_ctx": {"type": "integer"},
                            "temperature": {"type": "number"},
                            "top_p": {"type": "number"},
                            "top_k": {"type": "integer"},
                            "repeat_penalty": {"type": "number"},
                            "keep_alive": {"type": "string"},
                            "system_prompt": {"type": "string"},
                        },
                        required=["name"],
                    ),
                    _schema("list_profiles", "List saved Ollama GUI workspace profiles.", {}),
                    _schema(
                        "apply_profile",
                        "Activate a saved workspace profile.",
                        {"name": {"type": "string", "description": "Profile name."}},
                        required=["name"],
                    ),
                    _schema(
                        "delegate_to_model",
                        "Delegate a focused sub-task or second opinion to another local Ollama model.",
                        {
                            "model": {"type": "string", "description": "Target Ollama model name."},
                            "prompt": {"type": "string", "description": "Task or question for the target model."},
                            "system": {"type": "string", "description": "Optional system instruction."},
                        },
                        required=["model", "prompt"],
                    ),
                    _schema(
                        "run_subagent",
                        "Launch an isolated read-only subagent (max 4 steps) to research a focused question.",
                        {
                            "role": {"type": "string", "description": "Subagent role (e.g. 'Codebase Researcher')."},
                            "task": {"type": "string", "description": "Clear research task and what to return."},
                            "model": {"type": "string", "description": "Optional Ollama model override."},
                        },
                        required=["role", "task"],
                    ),
                ]
            )

        if self._terminal_runner is not None:
            tools.append(
                _schema(
                    "run_command",
                    "Execute a shell command in the active project directory (subject to terminal safety policy).",
                    {
                        "command": {"type": "string", "description": "Shell command to execute."},
                        "timeout_sec": {
                            "type": "integer",
                            "description": "Timeout in seconds (default 60, max 300 for builds/installs/clones).",
                        },
                    },
                    required=["command"],
                )
            )

        if include_mcp and self._mcp_manager is not None:
            tools.extend(
                [
                    _schema("list_mcp_servers", "List configured MCP servers and their connection status.", {}),
                    _schema(
                        "discover_local_mcp_servers",
                        "Scan local AI tool configs (Antigravity, Claude Desktop, VSCode, Cursor, Windsurf, Claude Code, Gemini CLI) for existing MCP servers.",
                        {},
                    ),
                    _schema(
                        "add_mcp_server",
                        "Add or update an MCP server configuration.",
                        {
                            "name": {"type": "string", "description": "Unique server name."},
                            "transport": {"type": "string", "description": "'stdio' or 'http'."},
                            "command": {"type": "string", "description": "Executable for stdio transport."},
                            "args": {"type": "array", "items": {"type": "string"}},
                            "url": {"type": "string", "description": "Endpoint URL for http transport."},
                            "env": {"type": "object"},
                            "headers": {"type": "object"},
                            "enabled": {"type": "boolean"},
                        },
                        required=["name", "transport"],
                    ),
                    _schema(
                        "toggle_mcp_server",
                        "Enable or disable a configured MCP server.",
                        {
                            "name": {"type": "string", "description": "Server name."},
                            "enabled": {"type": "boolean", "description": "Target enabled state."},
                        },
                        required=["name", "enabled"],
                    ),
                ]
            )
            try:
                mcp_tools = self._mcp_manager.get_ollama_tools()
                if isinstance(mcp_tools, list):
                    tools.extend(mcp_tools)
            except Exception:
                pass

        if plan_mode:
            tools = [
                t
                for t in tools
                if t.get("function", {}).get("name") not in _MUTATING_TOOLS
            ]

        return tools

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Execute a tool by *name* with *arguments*, returning a safe ToolResult."""
        args = dict(arguments) if isinstance(arguments, dict) else {}
        try:
            if self._permission_mode_getter is not None and name != "run_command":
                mode = normalize_permission_mode(self._permission_mode_getter())
                needs_approval = False
                if mode == "request_review":
                    needs_approval = name in _MUTATING_TOOLS or name.startswith("mcp__")
                elif mode == "auto":
                    needs_approval = (
                        name in SENSITIVE_CONFIG_TOOLS
                        or name == "unload_ollama_model"
                        or name.startswith("mcp__")
                    )

                if needs_approval:
                    if self._tool_approval_cb is None:
                        return ToolResult(
                            ok=False,
                            summary=f"Denied ({name})",
                            output=(
                                f"Tool '{name}' requires approval under Local Permissions "
                                f"('{mode}'), but no approval callback is configured."
                            ),
                        )
                    try:
                        detail = json.dumps(args, indent=2, ensure_ascii=False)
                    except TypeError:
                        detail = str(args)
                    if not self._tool_approval_cb(name, detail):
                        return ToolResult(
                            ok=False,
                            summary=f"Denied by user ({name})",
                            output=f"Tool '{name}' was denied under Local Permissions.",
                        )

            if name.startswith("mcp__"):
                mgr = self._require_mcp()
                ok, output = mgr.call_tool(name, args)
                summary = f"{name} {'ok' if ok else 'failed'}"
                res = ToolResult(ok=bool(ok), summary=summary, output=str(output))
            else:
                handlers: dict[str, Callable[..., ToolResult]] = {
                    "list_project_files": self.list_project_files,
                    "search_in_files": self.search_in_files,
                    "read_file": self.read_file,
                    "create_file": self.create_file,
                    "edit_file": self.edit_file,
                    "web_search": self.web_search,
                    "fetch_webpage": self.fetch_webpage,
                    "list_ollama_models": self.list_ollama_models,
                    "get_gpu_status": self.get_gpu_status,
                    "load_ollama_model": self.load_ollama_model,
                    "unload_ollama_model": self.unload_ollama_model,
                    "get_model_settings": self.get_model_settings,
                    "update_model_settings": self.update_model_settings,
                    "list_profiles": self.list_profiles,
                    "apply_profile": self.apply_profile,
                    "delegate_to_model": self.delegate_to_model,
                    "run_subagent": self.run_subagent,
                    "run_command": self.run_command,
                    "remember_decision": self.remember_decision,
                    "read_project_memory": self.read_project_memory,
                    "list_brain_assets": self.list_brain_assets,
                    "view_image": self.view_image,
                    "read_brain_asset": self.read_brain_asset,
                    "save_brain_artifact": self.save_brain_artifact,
                    "read_scratch": self.read_scratch,
                    "search_scratch": self.search_scratch,
                    "get_brainstorm_guide": self.get_brainstorm_guide,
                    "update_tasks": self.update_tasks,
                    "get_brainstorm_settings": self.get_brainstorm_settings,
                    "update_brainstorm_settings": self.update_brainstorm_settings,
                    "list_mcp_servers": self.list_mcp_servers,
                    "discover_local_mcp_servers": self.discover_local_mcp_servers,
                    "add_mcp_server": self.add_mcp_server,
                    "toggle_mcp_server": self.toggle_mcp_server,
                }
                handler = handlers.get(name)
                if handler is None:
                    return ToolResult(ok=False, summary="Unknown tool", output=f"Unknown tool: {name}")
                res = handler(**args)

            if (
                res.ok
                and name not in ("read_scratch", "search_scratch", "get_brainstorm_guide")
                and len(res.output) > self._offloader.threshold_chars
            ):
                compact, scratch_id = self._offloader.maybe_offload(name, res.output)
                if scratch_id is not None:
                    return ToolResult(
                        ok=res.ok,
                        summary=f"{res.summary} [offloaded:{scratch_id}]",
                        output=compact,
                        undo_id=res.undo_id,
                        changed_files=res.changed_files,
                        diff=res.diff,
                        images=res.images,
                    )
            return res
        except Exception as exc:
            return ToolResult(ok=False, summary=f"{name} error", output=f"{type(exc).__name__}: {exc}")
