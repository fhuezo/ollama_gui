"""Unit tests for SkillsManager, personas, starter skills, and project rules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ollama_gui.services.skills_manager import (
    PERSONA_PRESETS,
    STARTER_SKILLS,
    SkillsManager,
)


class TestSkillsManager(unittest.TestCase):
    """Isolated tests for SkillsManager using temporary directories."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self.global_dir = self._root / "global_skills"
        self.project_dir = self._root / "project"
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.manager = SkillsManager(global_dir=self.global_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_presets_and_starters_defined(self) -> None:
        self.assertEqual(
            set(PERSONA_PRESETS.keys()),
            {
                "Collaborative Partner",
                "Senior Engineer",
                "Code Reviewer",
                "Teacher / Explainer",
                "Concise Voice",
            },
        )
        self.assertEqual(
            set(STARTER_SKILLS.keys()),
            {
                "godot-gdscript",
                "python-architect",
                "code-reviewer",
                "game-designer",
                "context-engineering",
            },
        )

    def test_ensure_starter_skills_seeds_once_and_preserves_edits(self) -> None:
        self.manager.ensure_starter_skills()
        seeded = {p.stem for p in self.global_dir.glob("*.md")}
        self.assertEqual(seeded, set(STARTER_SKILLS.keys()))

        # Modify one starter skill and delete another; re-running must not overwrite.
        edited = self.global_dir / "python-architect.md"
        edited.write_text("# Custom Python\nUser edited content.", encoding="utf-8")
        (self.global_dir / "game-designer.md").unlink()

        self.manager.ensure_starter_skills()
        self.assertIn("User edited content.", edited.read_text(encoding="utf-8"))
        self.assertFalse((self.global_dir / "game-designer.md").exists())

    def test_list_skills_global_and_project_override(self) -> None:
        self.manager.ensure_starter_skills()
        proj_skill_content = (
            "---\n"
            "name: python-architect\n"
            "description: Project-specific Python rules.\n"
            "---\n\n"
            "# Project Python\nAlways use project conventions."
        )
        self.manager.save_skill(
            "python-architect", proj_skill_content, project_path=str(self.project_dir)
        )
        self.manager.save_skill(
            "alpha-helper",
            "# Alpha Helper\nFirst alphabetically.",
            project_path=str(self.project_dir),
        )

        skills = self.manager.list_skills(str(self.project_dir))
        names = [s.name for s in skills]
        self.assertEqual(names, sorted(names, key=str.lower))

        by_name = {s.name: s for s in skills}
        self.assertEqual(by_name["python-architect"].scope, "project")
        self.assertEqual(
            by_name["python-architect"].description, "Project-specific Python rules."
        )
        self.assertEqual(by_name["Alpha Helper"].scope, "project")
        self.assertEqual(by_name["Alpha Helper"].description, "First alphabetically.")
        self.assertEqual(by_name["godot-gdscript"].scope, "global")

    def test_save_and_delete_skill(self) -> None:
        saved_global = self.manager.save_skill("My Custom Skill!", "# My Custom Skill\nBody.")
        self.assertEqual(saved_global.parent, self.global_dir)
        self.assertEqual(saved_global.name, "my-custom-skill.md")
        self.assertTrue(saved_global.is_file())

        self.assertTrue(self.manager.delete_skill(saved_global))
        self.assertFalse(saved_global.exists())
        self.assertFalse(self.manager.delete_skill(saved_global))

        # Non-.md files should not be deleted by delete_skill.
        txt_file = self._root / "keep.txt"
        txt_file.write_text("keep", encoding="utf-8")
        self.assertFalse(self.manager.delete_skill(txt_file))
        self.assertTrue(txt_file.exists())

    def test_load_project_rules_and_truncation(self) -> None:
        empty_md, empty_files = self.manager.load_project_rules(str(self.project_dir))
        self.assertEqual(empty_md, "")
        self.assertEqual(empty_files, [])

        (self.project_dir / "AGENTS.md").write_text("Agent rule A.\n" * 50, encoding="utf-8")
        (self.project_dir / ".cursorrules").write_text("Cursor rule B.", encoding="utf-8")

        combined, loaded = self.manager.load_project_rules(str(self.project_dir))
        self.assertEqual(loaded, ["AGENTS.md", ".cursorrules"])
        self.assertIn("### AGENTS.md", combined)
        self.assertIn("### .cursorrules", combined)

        truncated, loaded_t = self.manager.load_project_rules(
            str(self.project_dir), max_chars=120
        )
        self.assertEqual(loaded_t, ["AGENTS.md", ".cursorrules"])
        self.assertLessEqual(len(truncated), 120)
        self.assertTrue(truncated.endswith("...[truncated]"))

    def test_build_system_prompt_extras(self) -> None:
        self.manager.ensure_starter_skills()
        (self.project_dir / "CLAUDE.md").write_text("Follow repo style.", encoding="utf-8")

        # Empty when nothing is configured
        empty = self.manager.build_system_prompt_extras(
            project_path="", active_skill_names=[], persona_name="Unknown Persona"
        )
        self.assertEqual(empty, "")

        extras = self.manager.build_system_prompt_extras(
            project_path=str(self.project_dir),
            active_skill_names=["godot-gdscript", "code-reviewer"],
            persona_name="Senior Engineer",
        )
        self.assertIn("## Persona: Senior Engineer", extras)
        self.assertIn(PERSONA_PRESETS["Senior Engineer"], extras)
        self.assertIn("## Active Skills", extras)
        self.assertIn("### Skill: godot-gdscript", extras)
        self.assertIn("### Skill: code-reviewer", extras)
        self.assertIn("## Project Rules (CLAUDE.md)", extras)
        self.assertIn("Follow repo style.", extras)


if __name__ == "__main__":
    unittest.main()
