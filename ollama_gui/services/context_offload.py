"""Automatic tool-output offloading and old tool-message compaction."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any

_SCRATCH_ID_RE = re.compile(r"[a-zA-Z0-9_-]+")
_SCRATCH_LINE_RE = re.compile(r"^.*scratch_id=[a-zA-Z0-9_-]+.*$", re.MULTILINE)
_TOOL_IMAGE_PREFIX = "[Visual inspection image(s) loaded by tool:"
_MAX_READ_LINES = 250
_MAX_READ_CHARS = 8000


class ScratchOffloader:
    """Offload oversized tool outputs to disk and inspect them on demand."""

    def __init__(
        self,
        base_dir: Path | None = None,
        threshold_chars: int = 3500,
        preview_chars: int = 1200,
    ) -> None:
        self.base_dir: Path = (
            Path(base_dir)
            if base_dir is not None
            else Path.home() / ".ollama_gui" / "scratch"
        )
        self.threshold_chars: int = max(1, int(threshold_chars))
        self.preview_chars: int = max(1, int(preview_chars))

    @staticmethod
    def _validate_scratch_id(scratch_id: str) -> str | None:
        """Return an error string if ``scratch_id`` is invalid, else ``None``."""
        if not isinstance(scratch_id, str) or not scratch_id:
            return "Invalid scratch_id: must be a non-empty string."
        if _SCRATCH_ID_RE.fullmatch(scratch_id) is None:
            return (
                f"Invalid scratch_id {scratch_id!r}: only letters, digits, "
                "'_' and '-' are allowed."
            )
        return None

    def _scratch_path(self, scratch_id: str) -> Path:
        return self.base_dir / f"{scratch_id}.txt"

    def maybe_offload(self, tool_name: str, text: str) -> tuple[str, str | None]:
        """Offload ``text`` to a scratch file when it exceeds ``threshold_chars``.

        Returns ``(text, None)`` untouched if within the threshold, otherwise
        ``(compact_message, scratch_id)``.
        """
        raw = text if isinstance(text, str) else str(text)
        if len(raw) <= self.threshold_chars:
            return raw, None

        safe_tool = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(tool_name or "tool")).strip("_")
        safe_tool = (safe_tool[:32] if safe_tool else "tool")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        short_hex = uuid.uuid4().hex[:6]
        scratch_id = f"{safe_tool}_{timestamp}_{short_hex}"

        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._scratch_path(scratch_id).write_text(raw, encoding="utf-8")

        total_chars = len(raw)
        total_lines = len(raw.splitlines()) if raw else 0

        preview = raw[: self.preview_chars]
        last_nl = preview.rfind("\n")
        if last_nl > self.preview_chars // 2:
            preview = preview[:last_nl]
        preview = preview.rstrip()

        compact = (
            f"[Output offloaded to scratch: scratch_id={scratch_id} | "
            f"total_chars={total_chars} | total_lines={total_lines}]\n"
            f"{preview}\n"
            f'[Preview truncated. Use read_scratch(scratch_id="{scratch_id}", '
            f'start_line=1, end_line=120) or search_scratch(scratch_id="{scratch_id}", '
            f'query="...") to inspect the full output.]'
        )
        return compact, scratch_id

    def read_scratch(
        self,
        scratch_id: str,
        start_line: int = 1,
        end_line: int = 120,
    ) -> tuple[bool, str]:
        """Read a 1-indexed inclusive line slice from an offloaded scratch file."""
        err = self._validate_scratch_id(scratch_id)
        if err:
            return False, err

        path = self._scratch_path(scratch_id)
        if not path.is_file():
            return False, f"Scratch file not found for scratch_id={scratch_id!r}."

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return False, f"Failed to read scratch file: {exc}"

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return True, f"[scratch_id={scratch_id} is empty (0 lines)]"

        start = max(1, int(start_line))
        end = max(start, int(end_line))
        if end - start + 1 > _MAX_READ_LINES:
            end = start + _MAX_READ_LINES - 1
        if start > total_lines:
            return (
                True,
                f"[scratch_id={scratch_id} has {total_lines} lines; start_line={start} is past EOF.]",
            )

        actual_end = min(end, total_lines)
        header = f"[scratch_id={scratch_id} | lines {start}-{actual_end} of {total_lines}]\n"
        out_parts: list[str] = [header]
        char_count = len(header)
        truncated = False

        for idx in range(start, actual_end + 1):
            entry = f"{idx}: {lines[idx - 1]}\n"
            if char_count + len(entry) > _MAX_READ_CHARS:
                truncated = True
                break
            out_parts.append(entry)
            char_count += len(entry)

        result = "".join(out_parts).rstrip("\n")
        if truncated:
            note = "\n[Output capped at 8000 chars; narrow start_line/end_line to read further.]"
            if len(result) + len(note) <= _MAX_READ_CHARS:
                result += note
            else:
                result = result[: _MAX_READ_CHARS - len(note)].rstrip("\n") + note
        return True, result

    def search_scratch(
        self,
        scratch_id: str,
        query: str,
        max_hits: int = 30,
    ) -> tuple[bool, str]:
        """Case-insensitive line search inside an offloaded scratch file."""
        err = self._validate_scratch_id(scratch_id)
        if err:
            return False, err

        if not isinstance(query, str) or not query.strip():
            return False, "Search query must not be empty."

        path = self._scratch_path(scratch_id)
        if not path.is_file():
            return False, f"Scratch file not found for scratch_id={scratch_id!r}."

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return False, f"Failed to read scratch file: {exc}"

        q_lower = query.lower()
        limit = max(1, int(max_hits))
        matches: list[str] = []
        total_hits = 0

        for idx, line in enumerate(content.splitlines(), start=1):
            if q_lower in line.lower():
                total_hits += 1
                if len(matches) < limit:
                    matches.append(f"{idx}: {line}")

        if not matches:
            return True, f"[No matches for {query!r} in scratch_id={scratch_id}]"

        header = f"[scratch_id={scratch_id} | matches for {query!r}: showing {len(matches)} of {total_hits}]\n"
        body = "\n".join(matches)
        combined = header + body
        if len(combined) > _MAX_READ_CHARS:
            combined = combined[: _MAX_READ_CHARS - 64].rstrip("\n") + "\n[Search output capped at 8000 chars.]"
        return True, combined

    @staticmethod
    def prune_old_tool_messages(
        messages: list[dict[str, Any]],
        keep_recent_tool_msgs: int = 3,
        max_old_chars: int = 600,
        keep_recent_tool_images: int = 2,
    ) -> list[dict[str, Any]]:
        """Return a new message list with older oversized tool outputs and older tool images compacted."""
        tool_indices = [
            idx for idx, msg in enumerate(messages) if msg.get("role") == "tool"
        ]
        keep_n = max(0, int(keep_recent_tool_msgs))
        recent_indices = set(tool_indices[-keep_n:]) if keep_n > 0 else set()

        tool_image_indices = [
            idx
            for idx, msg in enumerate(messages)
            if msg.get("role") == "user"
            and isinstance(msg.get("content"), str)
            and msg["content"].startswith(_TOOL_IMAGE_PREFIX)
            and msg.get("images")
        ]
        keep_img_n = max(0, int(keep_recent_tool_images))
        recent_image_indices = (
            set(tool_image_indices[-keep_img_n:]) if keep_img_n > 0 else set()
        )
        tool_image_index_set = set(tool_image_indices)

        limit = max(0, int(max_old_chars))
        snippet_limit = min(400, limit)
        footer = "\n[Earlier tool output compacted; re-run or use read_scratch if needed.]"

        pruned: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if idx in tool_image_index_set:
                if idx in recent_image_indices:
                    pruned.append(msg)
                else:
                    updated = dict(msg)
                    updated.pop("images", None)
                    updated["content"] = (
                        "[Visual inspection image(s) pruned from older step to save context "
                        "— call view_image again if needed]"
                    )
                    pruned.append(updated)
                continue

            if idx in recent_indices or msg.get("role") != "tool":
                pruned.append(msg)
                continue

            content = msg.get("content")
            text = content if isinstance(content, str) else str(content or "")
            if len(text) <= limit:
                pruned.append(msg)
                continue

            scratch_match = _SCRATCH_LINE_RE.search(text)
            snippet = text[:snippet_limit].rstrip()
            if scratch_match:
                scratch_line = scratch_match.group(0).strip()
                if scratch_line in snippet:
                    new_content = f"{snippet}{footer}"
                else:
                    new_content = f"{scratch_line}\n{snippet}{footer}"
            else:
                new_content = f"{snippet}{footer}"

            updated = dict(msg)
            updated["content"] = new_content
            pruned.append(updated)

        return pruned

    def cleanup_old_files(self, max_age_hours: int = 72) -> int:
        """Delete ``.txt`` scratch files older than ``max_age_hours`` hours."""
        if not self.base_dir.is_dir():
            return 0

        cutoff = time.time() - (max(0, int(max_age_hours)) * 3600.0)
        deleted = 0
        for path in self.base_dir.glob("*.txt"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    deleted += 1
            except OSError:
                continue
        return deleted
