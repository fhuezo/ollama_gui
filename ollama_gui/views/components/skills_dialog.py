"""Modal dialog for managing Brainstorm personas, Markdown skills, and project rules."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import customtkinter as ctk

from ollama_gui.services.skills_manager import PERSONA_PRESETS, SkillInfo, SkillsManager
from ollama_gui.utils import theme


class SkillsManagerDialog(ctk.CTkToplevel):
    """Modal dialog to select persona, toggle skills, edit skills, and inspect project rules."""

    def __init__(
        self,
        master,
        skills_manager: SkillsManager,
        project_path: str,
        persona_name: str,
        active_skills: list[str],
        on_apply: Callable[[str, list[str]], None],
    ) -> None:
        super().__init__(master)
        self.title("Skills, Persona & Project Rules")
        self.minsize(640, 520)
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self.destroy())

        self._skills_manager = skills_manager
        self._project_path = (project_path or "").strip()
        self._on_apply = on_apply

        presets = list(PERSONA_PRESETS.keys())
        default_persona = persona_name if persona_name in PERSONA_PRESETS else (presets[0] if presets else "")
        self._persona_var = ctk.StringVar(value=default_persona)

        self._active_set: set[str] = {s.strip().lower() for s in (active_skills or []) if s.strip()}
        self._skill_vars: dict[str, ctk.BooleanVar] = {}
        self._skills: list[SkillInfo] = []
        self._editing_skill: SkillInfo | None = None

        self._build()
        self._refresh_skills_list()
        self._update_persona_preview(default_persona)
        theme.center_window(self, master, 780, 660)

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        ctk.CTkLabel(
            header,
            text="🎭 Skills, Persona & Project Rules",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text="Shape Brainstorm's behavior with a persona preset, reusable Markdown skills, and repo rules.",
            font=ctk.CTkFont(size=12),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 0))

        # Persona Card
        persona_card = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
        )
        persona_card.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 8))
        persona_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            persona_card,
            text="Persona:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 6))

        presets = list(PERSONA_PRESETS.keys()) or ["Collaborative Partner"]
        self._persona_menu = ctk.CTkOptionMenu(
            persona_card,
            values=presets,
            variable=self._persona_var,
            command=self._update_persona_preview,
            width=220,
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
        )
        self._persona_menu.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=(10, 6))

        self._persona_preview = ctk.CTkTextbox(
            persona_card,
            height=58,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT_DIM,
            font=ctk.CTkFont(size=12),
            wrap="word",
        )
        self._persona_preview.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 10))
        self._persona_preview.configure(state="disabled")

        # Project Rules Indicator
        rules_card = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
        )
        rules_card.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 8))
        _, loaded_rules = self._skills_manager.load_project_rules(self._project_path)
        if loaded_rules:
            rules_text = f"Auto-loaded Project Rules: {', '.join(loaded_rules)}"
            rules_color = theme.GREEN
        else:
            rules_text = "Auto-loaded Project Rules: None found (AGENTS.md, CLAUDE.md, .cursorrules)"
            rules_color = theme.TEXT_DIM
        ctk.CTkLabel(
            rules_card,
            text=rules_text,
            font=ctk.CTkFont(size=12, weight="bold" if loaded_rules else "normal"),
            text_color=rules_color,
        ).pack(anchor="w", padx=12, pady=8)

        # Skills List + Inline Editor Container
        skills_card = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
        )
        skills_card.grid(row=3, column=0, sticky="nsew", padx=18, pady=(0, 10))
        skills_card.grid_columnconfigure(0, weight=1)
        skills_card.grid_rowconfigure(1, weight=1)

        skills_top = ctk.CTkFrame(skills_card, fg_color="transparent")
        skills_top.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 6))
        ctk.CTkLabel(
            skills_top,
            text="Active Skills",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=theme.TEXT,
        ).pack(side="left")

        ctk.CTkButton(
            skills_top,
            text="+ New Skill",
            width=100,
            height=28,
            corner_radius=6,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._open_new_skill_editor,
        ).pack(side="right")

        self._skills_scroll = ctk.CTkScrollableFrame(
            skills_card,
            fg_color=theme.INPUT_BG,
            corner_radius=8,
        )
        self._skills_scroll.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))
        self._skills_scroll.grid_columnconfigure(0, weight=1)

        # Inline Editor (hidden until + New Skill or Edit is clicked)
        self._editor_frame = ctk.CTkFrame(
            skills_card,
            fg_color=theme.SURFACE,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            corner_radius=8,
        )
        self._editor_frame.grid_columnconfigure(1, weight=1)

        self._editor_title = ctk.CTkLabel(
            self._editor_frame,
            text="New Skill",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        )
        self._editor_title.grid(row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(8, 6))

        ctk.CTkLabel(
            self._editor_frame,
            text="Name:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=theme.TEXT_DIM,
        ).grid(row=1, column=0, sticky="w", padx=(10, 6), pady=(0, 6))

        self._skill_name_var = ctk.StringVar()
        self._skill_name_entry = ctk.CTkEntry(
            self._editor_frame,
            textvariable=self._skill_name_var,
            placeholder_text="e.g. rust-async",
            height=28,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
        )
        self._skill_name_entry.grid(row=1, column=1, sticky="ew", padx=(0, 8), pady=(0, 6))

        has_proj = bool(self._project_path and Path(self._project_path).is_dir())
        scope_vals = ["Global", "Project"] if has_proj else ["Global"]
        self._scope_var = ctk.StringVar(value="Global")
        self._scope_seg = ctk.CTkSegmentedButton(
            self._editor_frame,
            values=scope_vals,
            variable=self._scope_var,
            height=28,
        )
        self._scope_seg.grid(row=1, column=2, sticky="e", padx=(0, 10), pady=(0, 6))

        self._skill_content_box = ctk.CTkTextbox(
            self._editor_frame,
            height=130,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="word",
        )
        self._skill_content_box.grid(row=2, column=0, columnspan=3, sticky="ew", padx=10, pady=(0, 8))

        ed_btns = ctk.CTkFrame(self._editor_frame, fg_color="transparent")
        ed_btns.grid(row=3, column=0, columnspan=3, sticky="e", padx=10, pady=(0, 8))

        ctk.CTkButton(
            ed_btns,
            text="Cancel",
            width=80,
            height=28,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self._close_editor,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            ed_btns,
            text="Save Skill",
            width=96,
            height=28,
            fg_color=theme.GREEN,
            hover_color=theme.GREEN_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_editor,
        ).pack(side="left")

        # Footer buttons
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, sticky="ew", padx=18, pady=(0, 14))

        ctk.CTkButton(
            footer,
            text="Apply",
            width=110,
            height=34,
            corner_radius=8,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._apply,
        ).pack(side="right", padx=(8, 0))

        ctk.CTkButton(
            footer,
            text="Cancel",
            width=90,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="right")

    def _update_persona_preview(self, persona_name: str) -> None:
        desc = PERSONA_PRESETS.get(persona_name, "")
        self._persona_preview.configure(state="normal")
        self._persona_preview.delete("1.0", "end")
        self._persona_preview.insert("1.0", desc)
        self._persona_preview.configure(state="disabled")

    def _sync_active_set_from_vars(self) -> None:
        for name, var in self._skill_vars.items():
            key = name.strip().lower()
            if var.get():
                self._active_set.add(key)
            else:
                self._active_set.discard(key)

    def _refresh_skills_list(self) -> None:
        self._sync_active_set_from_vars()
        for child in self._skills_scroll.winfo_children():
            child.destroy()
        self._skill_vars.clear()

        self._skills = self._skills_manager.list_skills(self._project_path)
        if not self._skills:
            ctk.CTkLabel(
                self._skills_scroll,
                text="No skills found. Click '+ New Skill' to create one.",
                font=ctk.CTkFont(size=12),
                text_color=theme.TEXT_DIM,
            ).pack(pady=20)
            return

        for idx, skill in enumerate(self._skills):
            row = ctk.CTkFrame(
                self._skills_scroll,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                corner_radius=8,
            )
            row.grid(row=idx, column=0, sticky="ew", padx=4, pady=3)
            row.grid_columnconfigure(2, weight=1)

            var = ctk.BooleanVar(value=skill.name.strip().lower() in self._active_set)
            self._skill_vars[skill.name] = var

            chk = ctk.CTkCheckBox(
                row,
                text=skill.name,
                variable=var,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=theme.TEXT,
            )
            chk.grid(row=0, column=0, sticky="w", padx=(10, 8), pady=8)

            badge_bg = theme.GREEN_PILL_BG if skill.scope == "project" else theme.SURFACE
            badge_fg = theme.GREEN_PILL_FG if skill.scope == "project" else theme.TEXT_DIM
            ctk.CTkLabel(
                row,
                text=skill.scope,
                font=ctk.CTkFont(size=10, weight="bold"),
                fg_color=badge_bg,
                text_color=badge_fg,
                corner_radius=6,
                padx=7,
                pady=2,
            ).grid(row=0, column=1, sticky="w", padx=(0, 8), pady=8)

            ctk.CTkLabel(
                row,
                text=skill.description or "",
                font=ctk.CTkFont(size=11),
                text_color=theme.TEXT_DIM,
                anchor="w",
            ).grid(row=0, column=2, sticky="ew", padx=(0, 8), pady=8)

            ctk.CTkButton(
                row,
                text="Edit",
                width=54,
                height=26,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=theme.TEXT,
                font=ctk.CTkFont(size=11),
                command=lambda s=skill: self._open_edit_skill_editor(s),
            ).grid(row=0, column=3, padx=(0, 4), pady=8)

            ctk.CTkButton(
                row,
                text="Delete",
                width=60,
                height=26,
                fg_color=theme.SURFACE,
                hover_color=theme.RED,
                text_color=theme.TEXT,
                font=ctk.CTkFont(size=11),
                command=lambda s=skill: self._delete_skill(s),
            ).grid(row=0, column=4, padx=(0, 8), pady=8)

    def _open_new_skill_editor(self) -> None:
        self._editing_skill = None
        self._editor_title.configure(text="New Skill")
        self._skill_name_var.set("")
        self._scope_var.set("Global")
        template = "---\nname: my-skill\ndescription: Short summary of this skill.\n---\n\n# My Skill\n\n- Guideline 1\n"
        self._skill_content_box.delete("1.0", "end")
        self._skill_content_box.insert("1.0", template)
        self._editor_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))
        self._skill_name_entry.focus_set()

    def _open_edit_skill_editor(self, skill: SkillInfo) -> None:
        self._editing_skill = skill
        self._editor_title.configure(text=f"Edit Skill: {skill.name}")
        self._skill_name_var.set(skill.name)
        has_proj = bool(self._project_path and Path(self._project_path).is_dir())
        self._scope_var.set("Project" if skill.scope == "project" and has_proj else "Global")
        self._skill_content_box.delete("1.0", "end")
        self._skill_content_box.insert("1.0", skill.content)
        self._editor_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))
        self._skill_content_box.focus_set()

    def _close_editor(self) -> None:
        self._editing_skill = None
        self._editor_frame.grid_forget()

    @staticmethod
    def _sync_frontmatter_name(content: str, name: str) -> str:
        """Ensure YAML frontmatter ``name:`` matches *name* when frontmatter is present."""
        lines = content.splitlines()
        if not lines or lines[0].strip() != "---":
            return content
        end_idx = -1
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx == -1:
            return content

        replaced = False
        for idx in range(1, end_idx):
            if re.match(r"^\s*name\s*:", lines[idx], flags=re.IGNORECASE):
                lines[idx] = f"name: {name}"
                replaced = True
                break
        if not replaced:
            lines.insert(1, f"name: {name}")
        return "\n".join(lines)

    def _save_editor(self) -> None:
        name = self._skill_name_var.get().strip()
        content = self._skill_content_box.get("1.0", "end").strip()
        if not name or not content:
            return
        synced_content = self._sync_frontmatter_name(content, name)
        proj_arg = self._project_path if self._scope_var.get() == "Project" else ""
        old_skill = self._editing_skill
        saved_path = self._skills_manager.save_skill(
            name=name,
            content=synced_content + "\n",
            project_path=proj_arg,
        )
        if old_skill is not None:
            try:
                old_norm = os.path.normcase(str(old_skill.path.resolve()))
                new_norm = os.path.normcase(str(saved_path.resolve()))
            except OSError:
                old_norm = os.path.normcase(str(old_skill.path))
                new_norm = os.path.normcase(str(saved_path))
            if old_norm != new_norm:
                self._skills_manager.delete_skill(old_skill.path)
            old_key = old_skill.name.strip().lower()
            if old_key != name.lower():
                self._active_set.discard(old_key)
                self._skill_vars.pop(old_skill.name, None)
        self._active_set.add(name.lower())
        self._close_editor()
        self._refresh_skills_list()

    def _delete_skill(self, skill: SkillInfo) -> None:
        if self._skills_manager.delete_skill(skill.path):
            self._active_set.discard(skill.name.strip().lower())
            self._skill_vars.pop(skill.name, None)
            if self._editing_skill and self._editing_skill.path == skill.path:
                self._close_editor()
            self._refresh_skills_list()

    def _apply(self) -> None:
        self._sync_active_set_from_vars()
        selected_names = [
            skill.name
            for skill in self._skills
            if skill.name.strip().lower() in self._active_set
        ]
        selected_persona = self._persona_var.get().strip()
        self._on_apply(selected_persona, selected_names)
        self.destroy()
