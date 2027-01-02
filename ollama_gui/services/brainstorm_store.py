"""Local project discovery, file scanning, and persistent conversation threads for Brainstorm."""

from __future__ import annotations

import copy
import ctypes
import json
import os
import sys
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

BRAINSTORM_THREADS_FILE = Path.home() / ".ollama_gui" / "brainstorm" / "threads.json"

_IGNORED_DIRS = {
    ".git",
    ".ollama_brain",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".godot",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "target",
    "bin",
    "obj",
}

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
_IMAGE_EXTS = IMAGE_EXTS

_BINARY_EXTS = {
    ".ico", ".svg", ".psd",
    ".exe", ".dll", ".so", ".dylib", ".pyd", ".pyc", ".pyo", ".o", ".a", ".lib",
    ".gguf", ".onnx", ".bin", ".safetensors", ".ckpt", ".pt", ".pth", ".qvp",
    ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mov", ".avi",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".pdf", ".ttf", ".otf", ".woff", ".woff2",
    ".db", ".sqlite", ".sqlite3", ".lock",
}

_PRIORITY_DOCS = [
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "ARCHITECTURE.md",
    "DESIGN.md",
    "pyproject.toml",
    "package.json",
    "project.godot",
    "Cargo.toml",
]

_RESERVED_PROJECT_DIRS = frozenset({".git", ".ollama_brain"})
_INVALID_WINDOWS_NAME_CHARS = frozenset('<>:"|?*')

_FO_DELETE = 3
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400
_RECYCLE_FLAGS = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_SILENT | _FOF_NOERRORUI

if sys.platform == "win32":
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        """Win32 SHFILEOPSTRUCTW structure for SHFileOperationW."""

        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_uint16),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]


@dataclass
class ProjectEntry:
    """Represents a local folder/repository shown in the Brainstorm navigator."""

    name: str
    path: str
    icon: str = "📁"
    git_branch: str = ""
    pinned: bool = False


@dataclass
class BrainstormThread:
    """Persistent conversation thread scoped to a project (or General)."""

    id: str
    project_path: str = ""
    title: str = "New Brainstorm"
    created_at: str = ""
    updated_at: str = ""
    pinned: bool = False
    model: str = ""
    pinned_files: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_path(path_str: str) -> str:
    raw = (path_str or "").strip()
    if not raw:
        return ""
    try:
        return os.path.normcase(str(Path(raw).expanduser().resolve()))
    except OSError:
        return os.path.normcase(raw)


def detect_project_icon(path: Path) -> str:
    """Pick a concise icon matching the project's primary stack."""
    try:
        if (path / "project.godot").exists():
            return "🎮"
        if (path / "pyproject.toml").exists() or (path / "requirements.txt").exists() or (path / "setup.py").exists():
            return "🐍"
        if (path / "package.json").exists():
            return "📦"
        if (path / "Cargo.toml").exists():
            return "🦀"
    except OSError:
        pass
    return "📁"


def detect_git_branch(path: Path) -> str:
    """Read the current Git branch (or short detached SHA) without spawning a subprocess."""
    head_file = path / ".git" / "HEAD"
    try:
        if not head_file.is_file():
            return ""
        content = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if content.startswith("ref: refs/heads/"):
            return content[len("ref: refs/heads/") :].strip()
        if content.startswith("ref: "):
            return content.rsplit("/", 1)[-1].strip()
        if len(content) >= 7:
            return content[:7]
    except OSError:
        return ""
    return ""


def discover_default_workspace_roots(existing_project_dir: str = "") -> list[str]:
    """Find common local developer project roots that contain at least one subfolder."""
    candidates: list[Path] = [
        Path.home() / "Projects",
        Path.home() / "DevProjects",
        Path.home() / "Documents" / "Projects",
        Path(r"C:\DevProjects"),
        Path(r"D:\DevProjects"),
        Path(r"G:\DevProjects"),
    ]
    if existing_project_dir:
        p = Path(existing_project_dir)
        if p.exists() and p.is_dir():
            candidates.insert(0, p.parent)

    roots: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        try:
            if not cand.exists() or not cand.is_dir():
                continue
            key = _norm_path(str(cand))
            if key in seen:
                continue
            has_sub = any(
                child.is_dir() and not child.name.startswith(".") and child.name not in _IGNORED_DIRS
                for child in cand.iterdir()
            )
            if has_sub:
                seen.add(key)
                roots.append(str(cand))
        except OSError:
            continue
    return roots


def list_projects(workspace_roots: list[str], pinned_projects: list[str]) -> list[ProjectEntry]:
    """Merge pinned folders and subdirectories of workspace roots into a deduplicated sorted list."""
    pinned_keys = {_norm_path(p) for p in pinned_projects if p and p.strip()}
    entries: dict[str, ProjectEntry] = {}

    def _add(p: Path, is_pinned: bool) -> None:
        if not p.exists() or not p.is_dir():
            return
        key = _norm_path(str(p))
        if key in entries:
            if is_pinned:
                entries[key].pinned = True
            return
        entries[key] = ProjectEntry(
            name=p.name or str(p),
            path=str(p),
            icon=detect_project_icon(p),
            git_branch=detect_git_branch(p),
            pinned=is_pinned,
        )

    for pp in pinned_projects or []:
        if pp and pp.strip():
            _add(Path(pp.strip()), True)

    for root_str in workspace_roots or []:
        if not root_str or not root_str.strip():
            continue
        root = Path(root_str.strip())
        try:
            if not root.exists() or not root.is_dir():
                continue
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                if child.name.startswith(".") or child.name in _IGNORED_DIRS:
                    continue
                key = _norm_path(str(child))
                _add(child, key in pinned_keys)
        except OSError:
            continue

    return sorted(entries.values(), key=lambda e: (not e.pinned, e.name.lower()))


def list_project_files(project_path: str, max_files: int = 400, max_depth: int = 4) -> list[str]:
    """Return sorted relative POSIX paths for readable text/code files inside *project_path*."""
    root_str = (project_path or "").strip()
    if not root_str:
        return []
    root = Path(root_str)
    if not root.exists() or not root.is_dir():
        return []

    results: list[str] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            rel_dir = dp.relative_to(root)
            depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = sorted(
                    d for d in dirnames if d not in _IGNORED_DIRS and not d.startswith(".")
                )
            for fn in sorted(filenames):
                if fn.startswith(".") and fn not in (".env.example", ".gitignore"):
                    continue
                ext = Path(fn).suffix.lower()
                if ext in _BINARY_EXTS:
                    continue
                rel = (dp / fn).relative_to(root).as_posix()
                results.append(rel)
                if len(results) >= max_files:
                    return sorted(results, key=str.lower)
    except OSError:
        pass
    return sorted(results, key=str.lower)


def default_pinned_files(project_path: str) -> list[str]:
    """Return relative paths of priority project docs that exist inside *project_path*."""
    root_str = (project_path or "").strip()
    if not root_str:
        return []
    root = Path(root_str)
    if not root.exists() or not root.is_dir():
        return []
    found: list[str] = []
    for name in _PRIORITY_DOCS:
        candidate = root / name
        if candidate.is_file():
            found.append(name)
    return found


def build_context_from_project(
    project_path: str,
    pinned_files: list[str] | None = None,
    max_chars: int = 24000,
) -> tuple[str, list[str]]:
    """Build a compact Markdown snapshot containing the project tree and selected file contents."""
    sections: list[str] = []
    included: list[str] = []
    used_chars = 0

    def _append(label: str, body: str) -> bool:
        nonlocal used_chars
        if not body or used_chars >= max_chars:
            return False
        budget = max_chars - used_chars
        block = f"### {label}\n{body.strip()}\n"
        if len(block) > budget:
            if budget < 200:
                return False
            trimmed = body.strip()[: max(0, budget - len(f"### {label}\n\n... (truncated)"))]
            block = f"### {label}\n{trimmed}\n... (truncated)\n"
        sections.append(block)
        included.append(label)
        used_chars += len(block)
        return True

    root_str = (project_path or "").strip()
    root = Path(root_str) if root_str else None
    if root and root.exists() and root.is_dir():
        tree_lines: list[str] = []
        try:
            entries = sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for entry in entries[:60]:
                if entry.name in _IGNORED_DIRS:
                    continue
                if entry.is_dir():
                    tree_lines.append(f"- {entry.name}/")
                    try:
                        sub_entries = sorted(entry.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                        for sub in sub_entries[:25]:
                            if sub.name in _IGNORED_DIRS:
                                continue
                            tree_lines.append(f"  - {sub.name}{'/' if sub.is_dir() else ''}")
                    except OSError:
                        pass
                else:
                    tree_lines.append(f"- {entry.name}")
        except OSError:
            pass
        if tree_lines:
            _append(f"Project Tree ({root.name})", "\n".join(tree_lines))

    for fp in pinned_files or []:
        if not fp:
            continue
        p = Path(fp)
        if not p.is_absolute() and root:
            p = root / fp
            label = fp.replace("\\", "/")
        else:
            label = p.name
        try:
            if not p.exists() or not p.is_file():
                continue
            if p.suffix.lower() in IMAGE_EXTS:
                size_kb = p.stat().st_size / 1024.0
                _append(
                    label,
                    f'[Image file: {label} ({size_kb:.1f} KB) — use view_image("{label}") to inspect visually]',
                )
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            _append(label, text)
        except OSError:
            continue

    return ("\n".join(sections).strip(), included)


def auto_title_from_text(text: str, max_len: int = 44) -> str:
    """Derive a clean short thread title from the first user prompt."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "New Brainstorm"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


class BrainstormStore:
    """JSON-backed persistence for Brainstorm conversation threads."""

    def __init__(self, store_file: Path | None = None) -> None:
        self._file = store_file
        self._lock = threading.Lock()
        self._threads: list[BrainstormThread] | None = None

    @property
    def file_path(self) -> Path:
        return self._file if self._file is not None else BRAINSTORM_THREADS_FILE

    def load_threads(self) -> list[BrainstormThread]:
        with self._lock:
            if self._threads is not None:
                return list(self._threads)
            path = self.file_path
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    raw = []
            else:
                raw = []
            loaded: list[BrainstormThread] = []
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict) or not item.get("id"):
                        continue
                    loaded.append(
                        BrainstormThread(
                            id=str(item["id"]),
                            project_path=str(item.get("project_path", "")),
                            title=str(item.get("title", "New Brainstorm")),
                            created_at=str(item.get("created_at", "")),
                            updated_at=str(item.get("updated_at", "")),
                            pinned=bool(item.get("pinned", False)),
                            model=str(item.get("model", "")),
                            pinned_files=[str(x) for x in (item.get("pinned_files") or []) if x],
                            messages=[m for m in (item.get("messages") or []) if isinstance(m, dict)],
                        )
                    )
            self._threads = loaded
            return list(loaded)

    def save_threads(self) -> None:
        with self._lock:
            if self._threads is None:
                self._threads = []
            path = self.file_path
            path.parent.mkdir(parents=True, exist_ok=True)
            data = [asdict(t) for t in self._threads]
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_threads(
        self,
        project_path: str | None = None,
        query: str = "",
    ) -> list[BrainstormThread]:
        threads = self.load_threads()
        if project_path is not None:
            target = _norm_path(project_path)
            threads = [t for t in threads if _norm_path(t.project_path) == target]
        q = (query or "").strip().lower()
        if q:
            matched: list[BrainstormThread] = []
            for t in threads:
                if q in t.title.lower():
                    matched.append(t)
                    continue
                if any(q in str(m.get("content", "")).lower() for m in t.messages):
                    matched.append(t)
            threads = matched
        return sorted(threads, key=lambda t: (t.pinned, t.updated_at or t.created_at), reverse=True)

    def get_thread(self, thread_id: str) -> BrainstormThread | None:
        if not thread_id:
            return None
        for t in self.load_threads():
            if t.id == thread_id:
                return t
        return None

    def create_thread(
        self,
        project_path: str = "",
        title: str = "New Brainstorm",
        model: str = "",
        pinned_files: list[str] | None = None,
    ) -> BrainstormThread:
        now = _now_iso()
        files = list(pinned_files) if pinned_files is not None else default_pinned_files(project_path)
        thread = BrainstormThread(
            id=uuid.uuid4().hex[:12],
            project_path=project_path,
            title=title.strip() or "New Brainstorm",
            created_at=now,
            updated_at=now,
            pinned=False,
            model=model,
            pinned_files=files,
            messages=[],
        )
        self.load_threads()
        with self._lock:
            assert self._threads is not None
            self._threads.append(thread)
        self.save_threads()
        return thread

    def update_thread(self, thread_id: str, **fields: Any) -> BrainstormThread | None:
        self.load_threads()
        target: BrainstormThread | None = None
        with self._lock:
            assert self._threads is not None
            for t in self._threads:
                if t.id == thread_id:
                    target = t
                    break
            if target is None:
                return None
            touch_updated = False
            for k, v in fields.items():
                if not hasattr(target, k):
                    continue
                setattr(target, k, v)
                if k in ("messages", "title", "pinned_files", "model"):
                    touch_updated = True
            if "messages" in fields and target.title == "New Brainstorm":
                first_user = next(
                    (
                        str(m.get("display_text") or m.get("content") or "")
                        for m in target.messages
                        if m.get("role") == "user" and (m.get("display_text") or m.get("content"))
                    ),
                    "",
                )
                if first_user:
                    target.title = auto_title_from_text(first_user)
            if touch_updated and "updated_at" not in fields:
                target.updated_at = _now_iso()
        self.save_threads()
        return target

    def toggle_pin_thread(self, thread_id: str) -> bool:
        t = self.get_thread(thread_id)
        if t is None:
            return False
        new_state = not t.pinned
        self.update_thread(thread_id, pinned=new_state)
        return new_state

    def delete_thread(self, thread_id: str) -> None:
        self.load_threads()
        with self._lock:
            assert self._threads is not None
            self._threads = [t for t in self._threads if t.id != thread_id]
        self.save_threads()

    def fork_thread(
        self,
        thread_id: str,
        up_to_msg_index: int | None = None,
        title_suffix: str = " (branch)",
    ) -> BrainstormThread | None:
        """Create a branched copy of *thread_id* up to *up_to_msg_index* (inclusive)."""
        if not thread_id:
            return None
        self.load_threads()
        now = _now_iso()
        with self._lock:
            assert self._threads is not None
            source = next((t for t in self._threads if t.id == thread_id), None)
            if source is None:
                return None

            if up_to_msg_index is None:
                sliced_msgs = source.messages
            else:
                idx = int(up_to_msg_index)
                sliced_msgs = [] if idx < 0 else source.messages[: idx + 1]
            copied_messages = copy.deepcopy(sliced_msgs)

            base_title = source.title or "New Brainstorm"
            suffix = title_suffix or ""
            if suffix and not base_title.endswith(suffix):
                new_title = f"{base_title}{suffix}"
            else:
                new_title = base_title

            forked = BrainstormThread(
                id=uuid.uuid4().hex[:12],
                project_path=source.project_path,
                title=new_title,
                created_at=now,
                updated_at=now,
                pinned=False,
                model=source.model,
                pinned_files=list(source.pinned_files),
                messages=copied_messages,
            )
            self._threads.append(forked)
        self.save_threads()
        return forked

    def truncate_thread_messages(
        self,
        thread_id: str,
        keep_count: int,
    ) -> BrainstormThread | None:
        """Rewind *thread_id* messages to the first *keep_count* items."""
        if not thread_id:
            return None
        self.load_threads()
        target: BrainstormThread | None = None
        with self._lock:
            assert self._threads is not None
            for t in self._threads:
                if t.id == thread_id:
                    target = t
                    break
            if target is None:
                return None
            keep = max(0, int(keep_count))
            target.messages = list(target.messages[:keep])
            target.updated_at = _now_iso()
        self.save_threads()
        return target


def _has_invalid_filename_chars(name: str) -> bool:
    """Return True if *name* contains invalid Windows filename or control characters."""
    return any(ch in _INVALID_WINDOWS_NAME_CHARS or ord(ch) < 32 for ch in name)


def _resolve_in_project(project_path: str, rel_path: str) -> Path:
    """Resolve *rel_path* strictly inside *project_path*, blocking traversal and symlinks."""
    root_str = project_path.strip() if isinstance(project_path, str) else ""
    if not root_str:
        raise ValueError("Project path cannot be empty.")

    root_raw = Path(root_str).expanduser()
    if not root_raw.exists() or not root_raw.is_dir():
        raise ValueError(f"Project directory does not exist: {project_path}")
    root = root_raw.resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Project directory does not exist: {project_path}")

    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative path cannot be empty.")
    raw = rel_path.strip()
    if "\x00" in raw:
        raise ValueError("Path contains null byte.")

    if raw.startswith(("/", "\\")) or Path(raw).is_absolute():
        raise ValueError(f"Absolute path is not allowed: {rel_path}")
    if PureWindowsPath(raw).drive or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"Drive-prefixed path is not allowed: {rel_path}")

    raw_parts = raw.replace("\\", "/").split("/")
    if any(part == ".." for part in raw_parts):
        raise ValueError(f"Parent traversal ('..') is not allowed: {rel_path}")

    clean_parts = [part for part in raw_parts if part not in ("", ".")]
    if not clean_parts:
        raise ValueError(f"Path cannot target the project root: {rel_path}")
    if any(part.lower() in _RESERVED_PROJECT_DIRS for part in clean_parts):
        raise ValueError(f"Access to reserved directory is not allowed: {rel_path}")

    curr = root
    for part in clean_parts:
        curr = curr / part
        try:
            if curr.is_symlink():
                link_target = curr.resolve()
                if not link_target.is_relative_to(root) or link_target == root:
                    raise ValueError(f"Symlink escapes project root: {rel_path}")
                rel_target = link_target.relative_to(root)
                if any(p.lower() in _RESERVED_PROJECT_DIRS for p in rel_target.parts):
                    raise ValueError(f"Symlink targets reserved directory: {rel_path}")
        except OSError as exc:
            raise ValueError(f"Invalid path segment '{part}': {exc}") from exc

    try:
        resolved = curr.resolve()
    except OSError as exc:
        raise ValueError(f"Cannot resolve path inside project: {rel_path}") from exc

    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"Path resolves outside project root: {rel_path}")
    if any(p.lower() in _RESERVED_PROJECT_DIRS for p in resolved.relative_to(root).parts):
        raise ValueError(f"Path resolves into reserved directory: {rel_path}")

    return resolved


def rename_project_file(project_path: str, rel_path: str, new_name: str) -> tuple[bool, str, str]:
    """Safely rename or move a project file strictly within *project_path*."""
    try:
        src = _resolve_in_project(project_path, rel_path)
        root = Path(project_path).expanduser().resolve()
    except ValueError as exc:
        return (False, "", str(exc))

    if not src.is_file():
        return (False, "", f"Source file does not exist: {rel_path}")

    if not isinstance(new_name, str) or not new_name.strip():
        return (False, "", "New name cannot be empty.")
    cleaned_new = new_name.strip()

    if _has_invalid_filename_chars(cleaned_new):
        return (False, "", "New name contains invalid characters.")

    if "/" not in cleaned_new and "\\" not in cleaned_new:
        if cleaned_new in (".", "..") or cleaned_new.lower() in _RESERVED_PROJECT_DIRS:
            return (False, "", f"Invalid or reserved target name: {cleaned_new}")
        dst = src.parent / cleaned_new
    else:
        if cleaned_new.endswith(("/", "\\")):
            return (False, "", "Target path must include a filename.")
        try:
            resolved_dst = _resolve_in_project(project_path, cleaned_new)
        except ValueError as exc:
            return (False, "", str(exc))
        dst_name = cleaned_new.replace("\\", "/").rsplit("/", 1)[-1]
        if not dst_name or dst_name in (".", "..") or dst_name.lower() in _RESERVED_PROJECT_DIRS:
            return (False, "", f"Invalid or reserved target name: {dst_name}")
        # Preserve caller's requested filename casing on case-insensitive filesystems.
        dst = resolved_dst.parent / dst_name

    if dst.exists() or dst.is_symlink():
        same_file = False
        try:
            same_file = dst.exists() and src.samefile(dst)
        except OSError:
            same_file = False
        if not same_file:
            rel_dst = dst.relative_to(root).as_posix()
            return (False, "", f"Target already exists: {rel_dst}")

    try:
        src.rename(dst)
    except OSError as exc:
        return (False, "", str(exc))

    new_rel = dst.relative_to(root).as_posix()
    return (True, new_rel, f"Renamed to {new_rel}")


def _send_to_recycle_bin_win32(path: Path) -> bool:
    """Move *path* to the Windows Recycle Bin via SHFileOperationW."""
    if sys.platform != "win32":
        return False
    try:
        shell32 = ctypes.windll.shell32
        fn = shell32.SHFileOperationW
        fn.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
        fn.restype = ctypes.c_int

        buf = ctypes.create_unicode_buffer(str(path) + "\0\0")
        op = SHFILEOPSTRUCTW(
            hwnd=None,
            wFunc=_FO_DELETE,
            pFrom=ctypes.cast(buf, wintypes.LPCWSTR),
            pTo=None,
            fFlags=_RECYCLE_FLAGS,
            fAnyOperationsAborted=False,
            hNameMappings=None,
            lpszProgressTitle=None,
        )
        rc = fn(ctypes.byref(op))
        return rc == 0 and not bool(op.fAnyOperationsAborted)
    except Exception:
        return False


def delete_project_files(
    project_path: str,
    rel_paths: list[str],
    *,
    use_recycle_bin: bool = True,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Safely delete project files (moving to Recycle Bin on Windows when enabled)."""
    deleted: list[str] = []
    failed: list[tuple[str, str]] = []

    root: Path | None = None
    for rel in rel_paths:
        try:
            target = _resolve_in_project(project_path, rel)
            if root is None:
                root = Path(project_path).expanduser().resolve()
        except ValueError as exc:
            failed.append((rel, str(exc)))
            continue

        if not target.is_file():
            failed.append((rel, f"Not a file: {rel}"))
            continue

        if sys.platform == "win32" and use_recycle_bin:
            if not _send_to_recycle_bin_win32(target):
                failed.append((rel, "Failed to move file to Recycle Bin"))
                continue
        else:
            try:
                target.unlink()
            except OSError as exc:
                failed.append((rel, str(exc)))
                continue

        deleted.append(target.relative_to(root).as_posix())

    return (deleted, failed)
