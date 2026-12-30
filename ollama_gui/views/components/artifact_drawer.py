"""Collapsible right-hand Inspector drawer with Plan, Diffs, and Artifacts tabs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Callable

import customtkinter as ctk

from ollama_gui.services.plan_tracker import PlanState, PlanStep
from ollama_gui.utils import theme


@dataclass
class _DiffEntry:
    label: str
    path_label: str
    diff_text: str
    undo_id: str | None = None


@dataclass
class _ArtifactEntry:
    label: str
    title: str
    content: str


class ArtifactDrawer(ctk.CTkFrame):
    """Collapsible right-hand Inspector panel for Plans, Diffs, and Artifacts."""

    def __init__(
        self,
        master,
        on_proceed: Callable[[], None] | None = None,
        on_undo: Callable[[str], None] | None = None,
        on_close: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("fg_color", theme.CARD_BG)
        kwargs.setdefault("border_color", theme.BORDER)
        kwargs.setdefault("border_width", 1)
        kwargs.setdefault("corner_radius", 10)
        super().__init__(master, **kwargs)

        self._on_proceed = on_proceed
        self._on_undo = on_undo
        self._on_close = on_close

        self._plan = PlanState()
        self._diffs: list[_DiffEntry] = []
        self._artifacts: list[_ArtifactEntry] = []

        self._diff_var = ctk.StringVar(value="(no diffs)")
        self._artifact_var = ctk.StringVar(value="(no artifacts)")

        self._build()
        self.apply_theme_tags()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header bar
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="Inspector",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            header,
            text="✕",
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_DIM,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._handle_close,
        ).grid(row=0, column=1, sticky="e")

        # Tabs
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=theme.INPUT_BG,
            segmented_button_fg_color=theme.SURFACE,
            segmented_button_selected_color=theme.BLUE,
            segmented_button_selected_hover_color=theme.BLUE_HOVER,
            segmented_button_unselected_color=theme.SURFACE,
            segmented_button_unselected_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            corner_radius=8,
        )
        self._tabs.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        self._tab_plan = self._tabs.add("Plan")
        self._tab_diffs = self._tabs.add("Diffs")
        self._tab_artifacts = self._tabs.add("Artifacts")

        self._build_plan_tab()
        self._build_diffs_tab()
        self._build_artifacts_tab()

    # ------------------------------------------------------------------
    # Plan Tab
    # ------------------------------------------------------------------

    def _build_plan_tab(self) -> None:
        tab = self._tab_plan
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        self._plan_goal_lbl = ctk.CTkLabel(
            tab,
            text="No active plan yet.",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=280,
        )
        self._plan_goal_lbl.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 6))

        self._plan_scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        self._plan_scroll.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 6))
        self._plan_scroll.grid_columnconfigure(0, weight=1)

        self._proceed_btn = ctk.CTkButton(
            tab,
            text="▶ Proceed / Execute Plan",
            height=34,
            corner_radius=8,
            fg_color=theme.GREEN,
            hover_color=theme.GREEN_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            state="disabled",
            command=self._handle_proceed,
        )
        self._proceed_btn.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 6))

    def _render_plan(self) -> None:
        for child in self._plan_scroll.winfo_children():
            child.destroy()

        goal_text = (self._plan.goal or "").strip()
        if goal_text:
            self._plan_goal_lbl.configure(text=f"Goal: {goal_text}", text_color=theme.TEXT)
        elif self._plan.steps:
            self._plan_goal_lbl.configure(text="Implementation Plan", text_color=theme.TEXT)
        else:
            self._plan_goal_lbl.configure(text="No active plan yet.", text_color=theme.TEXT_DIM)

        if not self._plan.steps:
            ctk.CTkLabel(
                self._plan_scroll,
                text="Switch on Plan Mode or ask for a step-by-step plan to populate this checklist.",
                font=ctk.CTkFont(size=11),
                text_color=theme.TEXT_DIM,
                wraplength=260,
                justify="left",
            ).pack(anchor="w", padx=6, pady=12)
            self._proceed_btn.configure(
                state="normal" if self._plan.raw_markdown.strip() else "disabled"
            )
            return

        for idx, step in enumerate(self._plan.steps):
            row = ctk.CTkFrame(
                self._plan_scroll,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                corner_radius=8,
            )
            row.grid(row=idx, column=0, sticky="ew", padx=4, pady=3)
            row.grid_columnconfigure(1, weight=1)

            icon, color = self._step_badge(step.status)
            toggle_btn = ctk.CTkButton(
                row,
                text=icon,
                width=30,
                height=26,
                corner_radius=6,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=color,
                font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
                command=lambda s=step: self._toggle_step(s),
            )
            toggle_btn.grid(row=0, column=0, sticky="nw", padx=(6, 6), pady=6)

            title_lbl = ctk.CTkLabel(
                row,
                text=step.title,
                font=ctk.CTkFont(size=12),
                text_color=theme.TEXT_DIM if step.status == "done" else theme.TEXT,
                anchor="w",
                justify="left",
                wraplength=230,
            )
            title_lbl.grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=6)
            title_lbl.bind("<Button-1>", lambda _e, s=step: self._toggle_step(s))

        self._proceed_btn.configure(state="normal")

    @staticmethod
    def _step_badge(status: str) -> tuple[str, str | tuple[str, str]]:
        if status == "done":
            return "[✓]", theme.GREEN
        if status == "in_progress":
            return "[•]", theme.AMBER
        if status == "skipped":
            return "[-]", theme.TEXT_DIM
        return "[ ]", theme.TEXT_DIM

    def _toggle_step(self, step: PlanStep) -> None:
        step.status = "pending" if step.status == "done" else "done"
        self._render_plan()

    # ------------------------------------------------------------------
    # Diffs Tab
    # ------------------------------------------------------------------

    def _build_diffs_tab(self) -> None:
        tab = self._tab_diffs
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 6))
        top.grid_columnconfigure(0, weight=1)

        self._diff_menu = ctk.CTkOptionMenu(
            top,
            values=["(no diffs)"],
            variable=self._diff_var,
            command=self._on_diff_selected,
            height=28,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
        )
        self._diff_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self._undo_btn = ctk.CTkButton(
            top,
            text="↩ Undo",
            width=74,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.RED,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled",
            command=self._handle_undo,
        )
        self._undo_btn.grid(row=0, column=1, sticky="e")

        self._diff_box = ctk.CTkTextbox(
            tab,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="none",
        )
        self._diff_box.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._diff_box.configure(state="disabled")

    def _render_selected_diff(self) -> None:
        selected = self._diff_var.get()
        entry = next((d for d in self._diffs if d.label == selected), None)
        self._diff_box.configure(state="normal")
        self._diff_box.delete("1.0", "end")

        if entry is None:
            self._diff_box.insert("1.0", "No diffs recorded yet.")
            self._diff_box.configure(state="disabled")
            self._undo_btn.configure(state="disabled")
            return

        for line in (entry.diff_text or "(empty diff)").splitlines(keepends=True):
            if line.startswith("+++") or line.startswith("---"):
                self._diff_box._textbox.insert("end", line, "diff_meta")
            elif line.startswith("+"):
                self._diff_box._textbox.insert("end", line, "diff_add")
            elif line.startswith("-"):
                self._diff_box._textbox.insert("end", line, "diff_del")
            elif line.startswith("@@"):
                self._diff_box._textbox.insert("end", line, "diff_hunk")
            else:
                self._diff_box._textbox.insert("end", line)

        self._diff_box.configure(state="disabled")
        self._undo_btn.configure(state="normal" if entry.undo_id else "disabled")

    def _on_diff_selected(self, _value: str) -> None:
        self._render_selected_diff()

    # ------------------------------------------------------------------
    # Artifacts Tab
    # ------------------------------------------------------------------

    def _build_artifacts_tab(self) -> None:
        tab = self._tab_artifacts
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 6))
        top.grid_columnconfigure(0, weight=1)

        self._artifact_menu = ctk.CTkOptionMenu(
            top,
            values=["(no artifacts)"],
            variable=self._artifact_var,
            command=self._on_artifact_selected,
            height=28,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
        )
        self._artifact_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self._copy_btn = ctk.CTkButton(
            top,
            text="Copy",
            width=54,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            state="disabled",
            command=self._copy_artifact,
        )
        self._copy_btn.grid(row=0, column=1, padx=(0, 4))

        self._save_btn = ctk.CTkButton(
            top,
            text="Save .md",
            width=72,
            height=28,
            corner_radius=6,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled",
            command=self._save_artifact,
        )
        self._save_btn.grid(row=0, column=2)

        self._artifact_box = ctk.CTkTextbox(
            tab,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=12),
            wrap="word",
        )
        self._artifact_box.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._artifact_box.configure(state="disabled")

    def _render_selected_artifact(self) -> None:
        selected = self._artifact_var.get()
        entry = next((a for a in self._artifacts if a.label == selected), None)
        self._artifact_box.configure(state="normal")
        self._artifact_box.delete("1.0", "end")
        if entry is None:
            self._artifact_box.insert("1.0", "No artifacts saved yet.")
            self._artifact_box.configure(state="disabled")
            self._copy_btn.configure(state="disabled")
            self._save_btn.configure(state="disabled")
            return
        self._artifact_box.insert("1.0", entry.content)
        self._artifact_box.configure(state="disabled")
        self._copy_btn.configure(state="normal")
        self._save_btn.configure(state="normal")

    def _on_artifact_selected(self, _value: str) -> None:
        self._render_selected_artifact()

    def _copy_artifact(self) -> None:
        selected = self._artifact_var.get()
        entry = next((a for a in self._artifacts if a.label == selected), None)
        if entry is None:
            return
        self.clipboard_clear()
        self.clipboard_append(entry.content)

    def _save_artifact(self) -> None:
        selected = self._artifact_var.get()
        entry = next((a for a in self._artifacts if a.label == selected), None)
        if entry is None:
            return
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in entry.title).strip("_")
        file_path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".md",
            initialfile=f"{safe_stem or 'artifact'}.md",
            filetypes=[("Markdown files", "*.md"), ("All files", "*.*")],
        )
        if file_path:
            Path(file_path).write_text(entry.content, encoding="utf-8")

    # ------------------------------------------------------------------
    # Public API & Callbacks
    # ------------------------------------------------------------------

    def set_plan(self, plan: PlanState) -> None:
        """Update the Plan tab with *plan* and render its checklist."""
        self._plan = plan
        self._render_plan()

    def add_diff(self, path_label: str, diff_text: str, undo_id: str | None = None) -> None:
        """Append a unified diff entry and select it in the Diffs tab."""
        idx = len(self._diffs) + 1
        label = f"#{idx}: {path_label}"
        self._diffs.append(
            _DiffEntry(label=label, path_label=path_label, diff_text=diff_text, undo_id=undo_id)
        )
        labels = [d.label for d in self._diffs]
        self._diff_menu.configure(values=labels)
        self._diff_var.set(label)
        self._render_selected_diff()

    def add_artifact(self, title: str, content: str) -> None:
        """Append a Markdown artifact entry and select it in the Artifacts tab."""
        idx = len(self._artifacts) + 1
        clean_title = (title or "Artifact").strip() or "Artifact"
        label = f"#{idx}: {clean_title}"
        self._artifacts.append(_ArtifactEntry(label=label, title=clean_title, content=content))
        labels = [a.label for a in self._artifacts]
        self._artifact_menu.configure(values=labels)
        self._artifact_var.set(label)
        self._render_selected_artifact()

    def select_tab(self, tab_name: str) -> None:
        """Switch the active Inspector tab ('Plan', 'Diffs', or 'Artifacts')."""
        if tab_name in ("Plan", "Diffs", "Artifacts"):
            self._tabs.set(tab_name)

    def clear(self) -> None:
        """Reset Plan, Diffs, and Artifacts state for a fresh project or thread."""
        self._plan = PlanState()
        self._diffs.clear()
        self._artifacts.clear()
        self._diff_menu.configure(values=["(no diffs)"])
        self._diff_var.set("(no diffs)")
        self._artifact_menu.configure(values=["(no artifacts)"])
        self._artifact_var.set("(no artifacts)")
        self._render_plan()
        self._render_selected_diff()
        self._render_selected_artifact()

    def apply_theme_tags(self) -> None:
        """Apply adaptive Tk text tag colors for Light/Dark appearance modes."""
        tb = self._diff_box._textbox
        tb.tag_configure("diff_add", foreground=theme.get_tk_color(theme.GREEN))
        tb.tag_configure("diff_del", foreground=theme.get_tk_color(theme.RED))
        tb.tag_configure("diff_hunk", foreground=theme.get_tk_color(theme.BLUE))
        tb.tag_configure("diff_meta", foreground=theme.get_tk_color(theme.TEXT_DIM))

    def _handle_proceed(self) -> None:
        if self._on_proceed is not None:
            self._on_proceed()

    def _handle_undo(self) -> None:
        if self._on_undo is None:
            return
        selected = self._diff_var.get()
        entry = next((d for d in self._diffs if d.label == selected), None)
        if entry is not None and entry.undo_id:
            uid = entry.undo_id
            self._on_undo(uid)
            entry.undo_id = None
            self._render_selected_diff()

    def _handle_close(self) -> None:
        if self._on_close is not None:
            self._on_close()
