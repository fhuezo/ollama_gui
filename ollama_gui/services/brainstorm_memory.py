"""Persistent project memory and thread compaction helpers for Brainstorm mode."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

_MEMORY_HEADER = "# Brainstorm Memory\n\n"


def memory_file_path(project_path: str) -> Path:
    """Return the markdown memory file path for a project or general workspace."""
    if project_path and project_path.strip():
        candidate = Path(project_path)
        if candidate.is_dir():
            return candidate / "BRAINSTORM_MEMORY.md"
    return Path.home() / ".ollama_gui" / "brainstorm" / "general_memory.md"


def load_project_memory(project_path: str, max_chars: int = 4000) -> str:
    """Load UTF-8 memory text, preserving the tail if longer than ``max_chars``."""
    if max_chars <= 0:
        return ""
    path = memory_file_path(project_path)
    try:
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""
    if len(text) > max_chars:
        return text[-max_chars:]
    return text


def save_project_memory(project_path: str, content: str) -> Path:
    """Ensure parent directories exist, write UTF-8 memory content, and return path."""
    path = memory_file_path(project_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def append_project_memory(project_path: str, note: str) -> Path:
    """Append a dated bullet note to the memory file, creating it if needed."""
    path = memory_file_path(project_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")
    bullet = f"- [{stamp}] {note.strip()}\n"

    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        path.write_text(existing + bullet, encoding="utf-8")
    else:
        path.write_text(_MEMORY_HEADER + bullet, encoding="utf-8")
    return path


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate token count for a message list using a 4-chars-per-token heuristic."""
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        thinking = msg.get("thinking", "")
        total_chars += len("" if content is None else str(content))
        total_chars += len("" if thinking is None else str(thinking))
    return max(0, total_chars // 4)


def should_compact_thread(
    messages: list[dict[str, Any]],
    num_ctx: int,
    ratio: float = 0.60,
    min_messages: int = 10,
) -> bool:
    """Return True when message count and estimated tokens warrant thread compaction."""
    if len(messages) < min_messages or num_ctx <= 0:
        return False
    return estimate_messages_tokens(messages) >= int(num_ctx * ratio)


def build_compaction_prompt(old_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build system and user messages requesting a concise bullet summary."""
    transcript_lines: list[str] = []
    for msg in old_messages:
        role = str(msg.get("role", "user")).upper()
        content = str(msg.get("content", "") or "").strip()
        if content:
            transcript_lines.append(f"[{role}]: {content}")

    transcript = "\n\n".join(transcript_lines)
    return [
        {
            "role": "system",
            "content": (
                "You summarize earlier brainstorming turns into a crisp, factual "
                "bulleted handoff. Capture only key goals, decisions, constraints, "
                "referenced file paths, and open questions."
            ),
        },
        {
            "role": "user",
            "content": (
                "Summarize the following earlier conversation into concise bullets "
                "covering key goals, decisions, constraints, file paths, and open "
                "questions:\n\n"
                f"{transcript}"
            ),
        },
    ]


def apply_compaction(
    messages: list[dict[str, Any]],
    summary_text: str,
    keep_recent: int = 6,
) -> list[dict[str, Any]]:
    """Replace older messages with a summary pair while keeping the most recent turns."""
    if len(messages) <= keep_recent:
        return list(messages)

    recent = list(messages[-keep_recent:]) if keep_recent > 0 else []
    summary_pair: list[dict[str, Any]] = [
        {"role": "user", "content": "[Earlier conversation summary]"},
        {"role": "assistant", "content": summary_text.strip()},
    ]
    return summary_pair + recent
