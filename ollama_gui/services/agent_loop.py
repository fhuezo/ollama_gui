"""Pure-Python agent loop primitives: deferred-action detection, task checklist, and loop guard."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_AGENT_STEPS = 25
MAX_AUTO_NUDGES = 2
MAX_CONSECUTIVE_TOOL_ERRORS = 3
MAX_TASK_ITEMS = 12

VALID_TASK_STATUSES = frozenset({"pending", "in_progress", "done", "skipped"})

ACT_DONT_ANNOUNCE_INSTRUCTION = (
    "Execution Rules:\n"
    "- ACT IMMEDIATELY: When a task needs a tool, emit the tool call in this same turn. "
    "Never end a turn saying \"I will run X\" or \"Let me check Y\" without actually invoking the tool.\n"
    "- For multi-step tasks (3+ steps), call `update_tasks` to maintain a short checklist "
    "(`pending`, `in_progress`, `done`, `skipped`) and keep working step-by-step until every task "
    "is complete or you genuinely need user input.\n"
    "- For long-running commands (builds, installs, git clones), pass an explicit `timeout_sec` up to 300."
)

_DEFERRED_INTENT_RE = re.compile(
    r"\b(?:i['’]ll|i will|let me|i am going to|i['’]m going to|i just need to|i need to|"
    r"now i['’]ll|next,?\s+i['’]ll|first,?\s+i['’]ll)\s+"
    r"(?:run|execute|check|search|read|open|edit|create|write|install|inspect|fetch|call|"
    r"query|look up|test|verify|configure|update|add|start|list|clone|sync)\b",
    re.IGNORECASE,
)

_HOLD_ON_NARRATION_RE = re.compile(
    r"\b(?:hold on|one moment|just a moment|hang on|give me a (?:second|moment))\b"
    r".*\b(?:while i|as i|to)\b",
    re.IGNORECASE | re.DOTALL,
)

_BRACKET_NARRATION_RE = re.compile(
    r"\[(?:searching|running|checking|reading|calling|executing)[^\]]{1,120}\]",
    re.IGNORECASE,
)

_PERMISSION_PHRASES = (
    "would you like me to",
    "should i",
    "do you want me to",
)


def is_deferred_action_promise(text: str) -> bool:
    """Return True when *text* promises an immediate tool action without invoking one."""
    stripped = (text or "").strip()
    if not stripped or stripped.endswith("?"):
        return False

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", stripped) if p.strip()]
    last_para = paragraphs[-1] if paragraphs else stripped

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\r?\n+", last_para) if s.strip()]
    last_sentence = sentences[-1] if sentences else last_para
    last_sentence_lower = last_sentence.lower()
    if last_sentence.endswith("?") or any(phrase in last_sentence_lower for phrase in _PERMISSION_PHRASES):
        return False

    if len(stripped) <= 650 and _BRACKET_NARRATION_RE.search(stripped):
        return True

    use_last_para = len(paragraphs) > 1 and len(last_para) <= 320
    if len(stripped) > 650 and not use_last_para:
        return False

    target = last_para if use_last_para else stripped
    return bool(
        _DEFERRED_INTENT_RE.search(target)
        or _HOLD_ON_NARRATION_RE.search(target)
        or _BRACKET_NARRATION_RE.search(target)
    )


@dataclass
class TaskItem:
    """Single item in the Brainstorm agent's live task checklist."""

    title: str
    status: str = "pending"

    def __post_init__(self) -> None:
        self.title = str(self.title or "").strip()
        norm = str(self.status or "pending").strip().lower()
        self.status = norm if norm in VALID_TASK_STATUSES else "pending"


class TaskChecklist:
    """Maintains an ordered, capped checklist of TaskItems for an agent turn/session."""

    def __init__(self) -> None:
        self.items: list[TaskItem] = []

    def update(self, raw_steps: list[dict[str, Any]]) -> list[TaskItem]:
        """Replace checklist items from raw tool arguments, capping at 12 non-empty steps."""
        parsed: list[TaskItem] = []
        if isinstance(raw_steps, list):
            for step in raw_steps:
                if not isinstance(step, dict):
                    continue
                title = str(step.get("title") or "").strip()
                if not title:
                    continue
                status = str(step.get("status") or "pending").strip().lower()
                parsed.append(TaskItem(title=title, status=status))
                if len(parsed) >= MAX_TASK_ITEMS:
                    break
        self.items = parsed
        return list(self.items)

    def clear(self) -> None:
        """Clear all checklist items."""
        self.items.clear()

    def has_incomplete(self) -> bool:
        """Return True if any task is still pending or in progress."""
        return any(item.status in ("pending", "in_progress") for item in self.items)

    def has_in_progress(self) -> bool:
        """Return True if any task is currently marked in_progress."""
        return any(item.status == "in_progress" for item in self.items)

    def summary_line(self) -> str:
        """Return a compact one-line progress summary."""
        if not self.items:
            return "0 tasks"
        done_cnt = sum(1 for item in self.items if item.status == "done")
        total = len(self.items)
        in_prog = next((item for item in self.items if item.status == "in_progress"), None)
        if in_prog is not None:
            return f"{done_cnt}/{total} done · ▶ {in_prog.title}"
        if done_cnt == total:
            return f"{done_cnt}/{total} done ✓"
        return f"{done_cnt}/{total} done"

    def format_markdown(self) -> str:
        """Render the checklist as Markdown task items."""
        if not self.items:
            return "No tasks."
        badges = {
            "done": "[x]",
            "in_progress": "[~]",
            "pending": "[ ]",
            "skipped": "[-]",
        }
        return "\n".join(f"- {badges.get(item.status, '[ ]')} {item.title}" for item in self.items)


class LoopGuard:
    """Detects identical repeated tool calls and consecutive failing tool steps."""

    def __init__(self) -> None:
        self._last_signature: tuple[tuple[str, str], ...] | None = None
        self._repeat_count: int = 0
        self._consecutive_error_steps: int = 0

    def record_step(
        self,
        tool_calls: list[dict[str, Any]],
        step_results: list[tuple[bool, str]],
    ) -> str | None:
        """Record one step's tool calls and results; return a hint, 'abort_stuck', or None."""
        sig = tuple(
            (
                str(tc.get("name") or ""),
                json.dumps(tc.get("args") or {}, sort_keys=True, default=str),
            )
            for tc in tool_calls
        )

        if step_results and all(not ok for ok, _ in step_results):
            self._consecutive_error_steps += 1
        else:
            self._consecutive_error_steps = 0

        if self._consecutive_error_steps >= MAX_CONSECUTIVE_TOOL_ERRORS:
            return "abort_stuck"

        if sig and sig == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature = sig
            self._repeat_count = 1 if sig else 0

        if self._repeat_count >= 3:
            return "abort_stuck"
        if self._repeat_count == 2:
            return (
                "You just repeated the exact same tool call with identical arguments. "
                "Do not repeat it — adjust your arguments, try a different tool, "
                "or report the blocker to the user."
            )
        return None
