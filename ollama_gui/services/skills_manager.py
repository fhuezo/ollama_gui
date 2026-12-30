"""Skills, personas, and project rules manager for Local Antigravity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PERSONA_PRESETS: dict[str, str] = {
    "Collaborative Partner": (
        "Work alongside the user as a calm, thoughtful partner. "
        "Clarify ambiguity when needed, propose practical options with trade-offs, "
        "and build incrementally on their ideas."
    ),
    "Senior Engineer": (
        "Approach problems like a seasoned systems and software engineer. "
        "Prioritize correctness, maintainability, clear interfaces, and edge-case handling. "
        "Verify assumptions against the actual codebase before proposing changes."
    ),
    "Code Reviewer": (
        "Review code constructively with an eye for bugs, security issues, performance, "
        "and readability. Explain why each finding matters and suggest concrete, minimal fixes."
    ),
    "Teacher / Explainer": (
        "Explain concepts clearly and patiently from first principles. "
        "Use concrete examples, highlight common pitfalls, and check understanding "
        "without overwhelming the reader."
    ),
    "Concise Voice": (
        "Respond briefly and directly. Lead with the answer or action, "
        "omit filler, and use short bullet points or code blocks when helpful."
    ),
}

STARTER_SKILLS: dict[str, str] = {
    "godot-gdscript": """---
name: godot-gdscript
description: Idiomatic Godot 4 GDScript patterns, typed signals, nodes, and scene structure.
---

# Godot 4 GDScript

- Use static typing (`var speed: float = 200.0`, `func move(delta: float) -> void:`) for clarity and performance.
- Prefer `@onready var` for child node references and `@export` for inspector-tunable properties.
- Connect signals cleanly in code or scenes using `signal_name.connect(_on_signal_name)` (Godot 4 Callable syntax).
- Keep `_physics_process(delta)` focused on physics/movement and `_process(delta)` on visuals/UI.
- Decouple systems with signals or small autoload event buses rather than deep `get_parent()` chains.
""",
    "python-architect": """---
name: python-architect
description: Clean, modular Python design with type hints, dataclasses, and stdlib-first patterns.
---

# Python Architect

- Prefer standard library modules (`pathlib`, `dataclasses`, `typing`, `concurrent.futures`) before adding dependencies.
- Use `from __future__ import annotations` and explicit type annotations on public functions and classes.
- Keep functions small and single-purpose with early returns and shallow nesting.
- Separate I/O and network boundaries from pure domain logic so core behavior is easy to unit-test.
- Handle errors explicitly with informative messages instead of bare `except:` blocks.
""",
    "code-reviewer": """---
name: code-reviewer
description: Structured, constructive code review checklist for correctness, safety, and clarity.
---

# Code Reviewer

- Check correctness first: edge cases, off-by-one errors, null/empty inputs, and race conditions.
- Verify resource lifecycle: file handles, locks, threads, and subprocesses are cleaned up properly.
- Look for duplicated logic that should be unified into a small helper, without over-abstracting.
- Flag security or data-loss risks (path traversal, unsanitized shell input, silent exception swallowing).
- Keep feedback actionable, specific to file/line context, and proportional in tone.
""",
    "game-designer": """---
name: game-designer
description: Practical game design framing for core loops, feel, pacing, and player feedback.
---

# Game Designer

- Anchor mechanics around a clear core loop: action, feedback, reward, and progression.
- Prioritize responsive game feel (input buffering, clear audio/visual cues, readable hitboxes).
- Scope features into testable vertical slices before expanding content or polish.
- Identify player friction early: onboarding clarity, difficulty spikes, and camera/UI readability.
- Balance systems with concrete numbers and playtestable hypotheses rather than vague adjectives.
""",
    "context-engineering": """---
name: context-engineering
description: Keep the context window lean with targeted reads, scratch offloading, durable memory, and subagents.
---

# Context Engineering

- Use targeted `read_file` ranges (`start_line` / `end_line`) after searching instead of reading entire large files.
- When a tool output is offloaded (`scratch_id=...`), use `read_scratch(scratch_id=..., start_line=..., end_line=...)` or `search_scratch(scratch_id=..., query=...)` to inspect only the relevant slice.
- Save durable architectural facts, preferences, and decisions with `remember_decision` so they persist across compactions instead of repeating them in chat.
- Delegate noisy multi-file codebase exploration or cross-file searches to `run_subagent` so intermediate output stays out of the main conversation.
""",
}

_PROJECT_RULE_FILES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md", ".cursorrules")


@dataclass
class SkillInfo:
    """Metadata and content for a loaded Markdown skill."""

    name: str
    description: str
    path: Path
    scope: str  # "global" | "project"
    content: str


def _parse_skill_markdown(text: str, fallback_name: str) -> tuple[str, str, str]:
    """Parse optional YAML-like frontmatter or Markdown title from a skill file.

    Returns ``(name, description, body)``.
    """
    lines = text.splitlines()
    name = ""
    description = ""
    body_start = 0

    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            line = lines[idx].strip()
            if line == "---":
                body_start = idx + 1
                break
            if ":" in line:
                key, _, val = line.partition(":")
                key_l = key.strip().lower()
                val_s = val.strip().strip('"').strip("'")
                if key_l == "name" and val_s:
                    name = val_s
                elif key_l == "description" and val_s:
                    description = val_s

    body = "\n".join(lines[body_start:]).strip()
    body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]

    if not name:
        for ln in body_lines:
            if ln.startswith("#"):
                name = ln.lstrip("#").strip()
                break
        if not name:
            name = fallback_name

    if not description:
        for ln in body_lines:
            if not ln.startswith("#"):
                description = ln.lstrip("-* ").strip()
                break

    return name, description, body


def _slugify_skill_name(name: str) -> str:
    """Convert a skill name into a safe lowercase filename slug."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    return slug or "custom-skill"


class SkillsManager:
    """Manages global and project-scoped Markdown skills, personas, and project rules."""

    def __init__(self, global_dir: Path | None = None) -> None:
        self.global_dir: Path = (
            Path(global_dir)
            if global_dir is not None
            else Path.home() / ".ollama_gui" / "skills"
        )

    def ensure_starter_skills(self) -> None:
        """Seed starter ``.md`` skill files only when ``global_dir`` has no ``.md`` files."""
        self.global_dir.mkdir(parents=True, exist_ok=True)
        if any(self.global_dir.glob("*.md")):
            return
        for slug, content in STARTER_SKILLS.items():
            target = self.global_dir / f"{_slugify_skill_name(slug)}.md"
            target.write_text(content, encoding="utf-8")

    def _read_dir_skills(self, directory: Path, scope: str) -> list[SkillInfo]:
        if not directory.is_dir():
            return []
        skills: list[SkillInfo] = []
        for path in sorted(directory.glob("*.md")):
            if not path.is_file():
                continue
            try:
                raw = path.read_text(encoding="utf-8")
            except OSError:
                continue
            name, description, _ = _parse_skill_markdown(raw, fallback_name=path.stem)
            skills.append(
                SkillInfo(
                    name=name,
                    description=description,
                    path=path,
                    scope=scope,
                    content=raw,
                )
            )
        return skills

    def list_skills(self, project_path: str = "") -> list[SkillInfo]:
        """List global and project skills; project skills override same-named global skills."""
        merged: dict[str, SkillInfo] = {}
        for skill in self._read_dir_skills(self.global_dir, scope="global"):
            merged[skill.name.strip().lower()] = skill

        if project_path:
            proj_dir = Path(project_path)
            if proj_dir.is_dir():
                proj_skills_dir = proj_dir / ".ollama_gui" / "skills"
                for skill in self._read_dir_skills(proj_skills_dir, scope="project"):
                    merged[skill.name.strip().lower()] = skill

        return sorted(merged.values(), key=lambda s: (s.name.lower(), s.name))

    def save_skill(self, name: str, content: str, project_path: str = "") -> Path:
        """Save a skill Markdown file to project or global scope and return its path."""
        slug = _slugify_skill_name(name)
        target_dir = self.global_dir
        if project_path:
            proj_dir = Path(project_path)
            if proj_dir.is_dir():
                target_dir = proj_dir / ".ollama_gui" / "skills"

        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{slug}.md"
        target_path.write_text(content, encoding="utf-8")
        return target_path

    def delete_skill(self, path: Path) -> bool:
        """Safely delete an existing ``.md`` skill file."""
        target = Path(path)
        if not target.is_file() or target.suffix.lower() != ".md":
            return False
        try:
            target.unlink()
            return True
        except OSError:
            return False

    def load_project_rules(
        self,
        project_path: str,
        max_chars: int = 8000,
    ) -> tuple[str, list[str]]:
        """Load project rule files (``AGENTS.md``, ``CLAUDE.md``, ``.cursorrules``)."""
        if not project_path or max_chars <= 0:
            return "", []
        root = Path(project_path)
        if not root.is_dir():
            return "", []

        sections: list[str] = []
        loaded: list[str] = []
        for filename in _PROJECT_RULE_FILES:
            candidate = root / filename
            if not candidate.is_file():
                continue
            try:
                text = candidate.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if not text:
                continue
            loaded.append(filename)
            sections.append(f"### {filename}\n\n{text}")

        if not sections:
            return "", []

        combined = "\n\n".join(sections)
        if len(combined) > max_chars:
            suffix = "\n\n...[truncated]"
            if max_chars <= len(suffix):
                combined = combined[:max_chars]
            else:
                cut = max_chars - len(suffix)
                combined = combined[:cut].rstrip() + suffix

        return combined, loaded

    def build_system_prompt_extras(
        self,
        project_path: str,
        active_skill_names: list[str],
        persona_name: str,
    ) -> str:
        """Combine active persona, selected skills, and project rules into Markdown."""
        blocks: list[str] = []

        persona_key = persona_name.strip() if persona_name else ""
        if persona_key and persona_key in PERSONA_PRESETS:
            blocks.append(f"## Persona: {persona_key}\n\n{PERSONA_PRESETS[persona_key]}")

        if active_skill_names:
            wanted = {name.strip().lower() for name in active_skill_names if name.strip()}
            if wanted:
                skill_blocks: list[str] = []
                for skill in self.list_skills(project_path):
                    if skill.name.strip().lower() in wanted:
                        _, _, body = _parse_skill_markdown(
                            skill.content, fallback_name=skill.name
                        )
                        skill_text = body or skill.content.strip()
                        skill_blocks.append(f"### Skill: {skill.name}\n\n{skill_text}")
                if skill_blocks:
                    blocks.append("## Active Skills\n\n" + "\n\n".join(skill_blocks))

        if project_path:
            rules_md, loaded_files = self.load_project_rules(project_path)
            if rules_md:
                files_label = ", ".join(loaded_files)
                blocks.append(f"## Project Rules ({files_label})\n\n{rules_md}")

        return "\n\n".join(blocks)
