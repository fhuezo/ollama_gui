"""Plan mode state, markdown checklist parsing/formatting, and prompt instructions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_VALID_STATUSES = frozenset({"pending", "in_progress", "done", "skipped"})

_CHECKBOX_RE = re.compile(r"^\s*[-*]\s+\[([ xX])\]\s+(.+?)\s*$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(?:\[([ xX])\]\s+)?(.+?)\s*$")
_BOLD_ASTERISK_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__")


@dataclass
class PlanStep:
    """A single step in an implementation plan."""

    title: str
    status: str = "pending"

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUSES:
            self.status = "pending"


@dataclass
class PlanState:
    """Tracks the current plan goal, parsed steps, raw markdown, and approval state."""

    goal: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    raw_markdown: str = ""
    approved: bool = False


def _clean_step_title(raw: str) -> str:
    """Strip markdown bold wrapper noise and surrounding whitespace from a step title."""
    cleaned = _BOLD_ASTERISK_RE.sub(r"\1", raw)
    cleaned = _BOLD_UNDERSCORE_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def parse_plan_from_markdown(text: str) -> list[PlanStep]:
    """Parse checklist and numbered steps from markdown, ignoring fenced code blocks."""
    if not text:
        return []

    steps: list[PlanStep] = []
    fence_marker: str | None = None

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if fence_marker is None:
                fence_marker = marker
            elif fence_marker == marker:
                fence_marker = None
            continue

        if fence_marker is not None:
            continue

        checkbox_match = _CHECKBOX_RE.match(line)
        if checkbox_match:
            mark, raw_title = checkbox_match.groups()
            title = _clean_step_title(raw_title)
            if title:
                status = "done" if mark.lower() == "x" else "pending"
                steps.append(PlanStep(title=title, status=status))
            continue

        numbered_match = _NUMBERED_RE.match(line)
        if numbered_match:
            mark, raw_title = numbered_match.groups()
            title = _clean_step_title(raw_title)
            if title:
                status = "done" if mark and mark.lower() == "x" else "pending"
                steps.append(PlanStep(title=title, status=status))

    return steps


def format_plan_markdown(plan: PlanState) -> str:
    """Render a PlanState as a markdown goal header and checkbox checklist."""
    lines: list[str] = []
    goal = plan.goal.strip()
    if goal:
        lines.append(f"**Goal:** {goal}")
        lines.append("")

    for step in plan.steps:
        mark = "x" if step.status == "done" else " "
        lines.append(f"- [{mark}] {step.title}")

    return "\n".join(lines)


def build_plan_mode_instruction() -> str:
    """Return a model-agnostic system instruction for read-only Plan Mode."""
    return (
        "PLAN MODE IS ACTIVE.\n"
        "- Perform read-only research only (inspect files, search code, and read documentation).\n"
        "- Do NOT create, edit, delete, or modify any files, and do NOT run mutating commands.\n"
        "- Present your proposed implementation plan as a crisp numbered list or `- [ ]` step checklist.\n"
        "- Stop after presenting the plan and wait for explicit user approval before making any changes."
    )
