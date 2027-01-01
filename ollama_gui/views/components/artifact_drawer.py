"""Collapsible right-hand Inspector drawer with Plan, Diffs, Artifacts, and Brain tabs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.services.plan_tracker import PlanState, PlanStep
from ollama_gui.utils import icons, theme
from ollama_gui.utils.formatting import format_bytes

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional fallback
    Image = None  # type: ignore[assignment]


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
    """Collapsible right-hand Inspector panel for Plans, Diffs, Artifacts, and Brain."""

    def __init__(
        self,
        master,
        on_proceed: Callable[[], None] | None = None,
        on_undo: Callable[[str], None] | None = None,
        on_close: Callable[[], None] | None = None,
        on_open_brain_folder: Callable[[], None] | None = None,
        on_delete_brain_asset: Callable[[str], None] | None = None,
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
        self._on_open_brain_folder = on_open_brain_folder
        self._on_delete_brain_asset = on_delete_brain_asset

        self._plan = PlanState()
        self._diffs: list[_DiffEntry] = []
        self._artifacts: list[_ArtifactEntry] = []
        self._brain_assets: list[dict[str, Any]] = []
        self._brain_filtered: list[dict[str, Any]] = []
        self._brain_label_map: dict[str, dict[str, Any]] = {}
        self._brain_preview_ctk_img: ctk.CTkImage | None = None
        self._brain_copy_after_id: str | None = None
        self._drawer_width: int = max(180, int(kwargs.get("width") or 300))
        self._plan_step_labels: list[ctk.CTkLabel] = []
        self._plan_empty_lbl: ctk.CTkLabel | None = None

        self._diff_var = ctk.StringVar(value="(no diffs)")
        self._artifact_var = ctk.StringVar(value="(no artifacts)")
        self._brain_filter_var = ctk.StringVar(value="All")
        self._brain_asset_var = ctk.StringVar(value="(no brain assets)")

        try:
            tk_root = self._root()
            if getattr(tk_root, "_ogui_icon_cache_bound", False) is not True:
                icons.clear_cache()
                setattr(tk_root, "_ogui_icon_cache_bound", True)
        except Exception:
            pass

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
            font=theme.font(theme.FONT_SUBHEAD, "bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            header,
            text="",
            image=icons.get_icon("close", 16, "dim"),
            width=30,
            height=30,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_DIM,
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
        self._tab_brain = self._tabs.add("Brain")

        self._build_plan_tab()
        self._build_diffs_tab()
        self._build_artifacts_tab()
        self._build_brain_tab()

    # ------------------------------------------------------------------
    # Plan Tab
    # ------------------------------------------------------------------

    def _build_plan_tab(self) -> None:
        tab = self._tab_plan
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        wrap_w = max(180, self._drawer_width - 64)
        self._plan_goal_lbl = ctk.CTkLabel(
            tab,
            text="No active plan yet.",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=wrap_w,
        )
        self._plan_goal_lbl.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 6))

        self._plan_scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        self._plan_scroll.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 6))
        self._plan_scroll.grid_columnconfigure(0, weight=1)

        self._proceed_btn = ctk.CTkButton(
            tab,
            text="Proceed / Execute Plan",
            image=icons.get_icon("play", 15, "on_accent"),
            compound="left",
            height=34,
            corner_radius=8,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_BODY, "bold"),
            state="disabled",
            command=self._handle_proceed,
        )
        self._proceed_btn.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 6))

    def _render_plan(self) -> None:
        self._plan_step_labels.clear()
        self._plan_empty_lbl = None
        for child in self._plan_scroll.winfo_children():
            child.destroy()

        wrap_w = max(180, self._drawer_width - 64)
        goal_text = (self._plan.goal or "").strip()
        if goal_text:
            self._plan_goal_lbl.configure(text=f"Goal: {goal_text}", text_color=theme.TEXT)
        elif self._plan.steps:
            self._plan_goal_lbl.configure(text="Implementation Plan", text_color=theme.TEXT)
        else:
            self._plan_goal_lbl.configure(text="No active plan yet.", text_color=theme.TEXT_DIM)

        if not self._plan.steps:
            self._plan_empty_lbl = ctk.CTkLabel(
                self._plan_scroll,
                text="Switch on Plan Mode or ask for a step-by-step plan to populate this checklist.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                wraplength=wrap_w,
                justify="left",
            )
            self._plan_empty_lbl.pack(anchor="w", padx=6, pady=12)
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
                width=32,
                height=30,
                corner_radius=6,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=color,
                font=theme.font(theme.FONT_CAPTION, "bold", mono=True),
                command=lambda s=step: self._toggle_step(s),
            )
            toggle_btn.grid(row=0, column=0, sticky="nw", padx=(6, 6), pady=6)

            title_lbl = ctk.CTkLabel(
                row,
                text=step.title,
                font=theme.font(theme.FONT_BODY),
                text_color=theme.TEXT_DIM if step.status == "done" else theme.TEXT,
                anchor="w",
                justify="left",
                wraplength=wrap_w,
            )
            title_lbl.grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=6)
            title_lbl.bind("<Button-1>", lambda _e, s=step: self._toggle_step(s))
            self._plan_step_labels.append(title_lbl)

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
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._diff_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self._undo_btn = ctk.CTkButton(
            top,
            text="Undo",
            image=icons.get_icon("undo", 15, "default"),
            compound="left",
            width=82,
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.RED_BTN,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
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
            font=theme.font(theme.FONT_CAPTION, mono=True),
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
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._artifact_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self._copy_btn = ctk.CTkButton(
            top,
            text="Copy",
            image=icons.get_icon("copy", 15, "default"),
            compound="left",
            width=74,
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            state="disabled",
            command=self._copy_artifact,
        )
        self._copy_btn.grid(row=0, column=1, padx=(0, 4))

        self._save_btn = ctk.CTkButton(
            top,
            text="Save .md",
            image=icons.get_icon("download", 15, "on_accent"),
            compound="left",
            width=92,
            height=30,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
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
            font=theme.font(theme.FONT_BODY),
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
    # Brain Tab
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_brain_asset(item: Any) -> dict[str, Any]:
        """Normalize a brain asset dict or dataclass/object into a uniform dict."""
        if isinstance(item, dict):
            getter = item.get
        else:
            def getter(key: str, default: Any = None) -> Any:
                return getattr(item, key, default)

        def _safe_int(val: Any) -> int:
            try:
                return int(val) if val is not None else 0
            except (TypeError, ValueError):
                return 0

        abs_path = str(getter("abs_path") or "")
        asset_id = str(getter("id") or "")
        kind = str(getter("kind") or "file").strip().lower() or "file"
        raw_name = getter("name")
        name = str(raw_name) if raw_name else (Path(abs_path).name if abs_path else asset_id or "unnamed")

        return {
            "id": asset_id,
            "kind": kind,
            "name": name,
            "abs_path": abs_path,
            "caption": str(getter("caption") or ""),
            "width": _safe_int(getter("width")),
            "height": _safe_int(getter("height")),
            "size_bytes": _safe_int(getter("size_bytes")),
            "created_at": str(getter("created_at") or ""),
            "source": str(getter("source") or ""),
        }

    def _build_brain_tab(self) -> None:
        tab = self._tab_brain
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(3, weight=1)

        wrap_w = max(180, self._drawer_width - 64)
        self._brain_filter_seg = ctk.CTkSegmentedButton(
            tab,
            values=["All", "Images", "Files", "Artifacts"],
            variable=self._brain_filter_var,
            command=self._on_brain_filter_changed,
            height=30,
            fg_color=theme.SURFACE,
            selected_color=theme.BLUE,
            selected_hover_color=theme.BLUE_HOVER,
            unselected_color=theme.SURFACE,
            unselected_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._brain_filter_seg.grid(row=0, column=0, sticky="ew", padx=6, pady=(6, 4))

        self._brain_menu = ctk.CTkOptionMenu(
            tab,
            values=["(no brain assets)"],
            variable=self._brain_asset_var,
            command=self._on_brain_asset_selected,
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._brain_menu.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 4))

        self._brain_meta_lbl = ctk.CTkLabel(
            tab,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=wrap_w,
        )
        self._brain_meta_lbl.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 4))

        self._brain_preview_frame = ctk.CTkFrame(
            tab,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
        )
        self._brain_preview_frame.grid(row=3, column=0, sticky="nsew", padx=6, pady=(0, 6))
        self._brain_preview_frame.grid_columnconfigure(0, weight=1)
        self._brain_preview_frame.grid_rowconfigure(0, weight=1)

        self._brain_image_lbl = ctk.CTkLabel(
            self._brain_preview_frame,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            wraplength=wrap_w,
            justify="center",
        )
        self._brain_image_lbl.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self._brain_text_box = ctk.CTkTextbox(
            self._brain_preview_frame,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=0,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
        )
        self._brain_text_box.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._brain_text_box.configure(state="disabled")
        self._brain_text_box.grid_remove()

        actions = ctk.CTkFrame(tab, fg_color="transparent")
        actions.grid(row=4, column=0, sticky="ew", padx=6, pady=(0, 6))
        actions.grid_columnconfigure(0, weight=1)
        actions.grid_columnconfigure(1, weight=1)
        actions.grid_columnconfigure(2, weight=1)

        self._brain_copy_btn = ctk.CTkButton(
            actions,
            text="Copy Path",
            image=icons.get_icon("copy", 15, "default"),
            compound="left",
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            state="disabled",
            command=self._copy_brain_path,
        )
        self._brain_copy_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self._brain_folder_btn = ctk.CTkButton(
            actions,
            text="Folder",
            image=icons.get_icon("folder_open", 15, "default"),
            compound="left",
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._handle_open_brain_folder,
        )
        self._brain_folder_btn.grid(row=0, column=1, sticky="ew", padx=3)

        self._brain_remove_btn = ctk.CTkButton(
            actions,
            text="Remove",
            image=icons.get_icon("trash", 15, "default"),
            compound="left",
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.RED_BTN,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            state="disabled",
            command=self._handle_delete_brain_asset,
        )
        self._brain_remove_btn.grid(row=0, column=2, sticky="ew", padx=(3, 0))

        self._brain_status_lbl = ctk.CTkLabel(
            actions,
            text="",
            font=theme.font(theme.FONT_MICRO),
            text_color=theme.GREEN,
            height=14,
        )
        self._brain_status_lbl.grid(row=1, column=0, columnspan=3, sticky="w", padx=2, pady=(2, 0))

        self._render_selected_brain_asset()

    def _on_brain_filter_changed(self, value: str | None = None) -> None:
        if value is not None:
            self._brain_filter_var.set(value)
        self._apply_brain_filter()

    def _on_brain_asset_selected(self, _value: str) -> None:
        self._render_selected_brain_asset()

    def _apply_brain_filter(self) -> None:
        selected_prev = self._get_selected_brain_asset()
        prev_id = selected_prev["id"] if selected_prev and selected_prev.get("id") else None

        filt = self._brain_filter_var.get()
        kind_map = {
            "Images": "image",
            "Files": "file",
            "Artifacts": "artifact",
        }
        target_kind = kind_map.get(filt)
        if target_kind is None:
            self._brain_filtered = list(self._brain_assets)
        else:
            self._brain_filtered = [a for a in self._brain_assets if a.get("kind") == target_kind]

        self._brain_label_map.clear()
        if not self._brain_filtered:
            self._brain_menu.configure(values=["(no brain assets)"])
            self._brain_asset_var.set("(no brain assets)")
            self._render_selected_brain_asset()
            return

        icon_map = {"image": "🖼", "artifact": "📝", "file": "📄"}
        base_labels = [
            f"{icon_map.get(a.get('kind', 'file'), '📄')} {a.get('name', 'unnamed')}"
            for a in self._brain_filtered
        ]
        counts = Counter(base_labels)

        labels: list[str] = []
        selected_label: str | None = None
        for idx, (asset, base) in enumerate(zip(self._brain_filtered, base_labels)):
            label = base
            if counts[base] > 1:
                suffix = (asset.get("id") or "")[-6:] or str(idx + 1)
                label = f"{base} ({suffix})"
            if label in self._brain_label_map:
                label = f"{label} #{idx + 1}"
            self._brain_label_map[label] = asset
            labels.append(label)
            if prev_id is not None and asset.get("id") == prev_id:
                selected_label = label

        self._brain_menu.configure(values=labels)
        self._brain_asset_var.set(selected_label or labels[0])
        self._render_selected_brain_asset()

    def _get_selected_brain_asset(self) -> dict[str, Any] | None:
        return self._brain_label_map.get(self._brain_asset_var.get())

    def _clear_brain_image_label(self, text: str = "") -> None:
        """Clear any attached Tk PhotoImage before dropping our CTkImage reference."""
        # CTkLabel._update_image() does not clear _label's image option when image=None.
        if hasattr(self._brain_image_lbl, "_label"):
            self._brain_image_lbl._label.configure(image="")
        self._brain_image_lbl.configure(image=None, text=text)
        self._brain_preview_ctk_img = None

    def _render_selected_brain_asset(self) -> None:
        asset = self._get_selected_brain_asset()
        if asset is None:
            self._brain_meta_lbl.configure(text="")
            self._brain_text_box.grid_remove()
            self._clear_brain_image_label(
                "No assets stored in .ollama_brain/ yet.\n"
                "Images and files sent in Brainstorm are saved here automatically."
            )
            self._brain_image_lbl.grid()
            self._brain_copy_btn.configure(state="disabled")
            self._brain_remove_btn.configure(state="disabled")
            return

        meta_parts: list[str] = []
        if asset["width"] > 0 and asset["height"] > 0:
            meta_parts.append(f"{asset['width']}×{asset['height']}")
        if asset["size_bytes"] > 0:
            meta_parts.append(format_bytes(asset["size_bytes"]))
        if asset["source"]:
            meta_parts.append(f"Source: {asset['source']}")
        meta_line = " • ".join(meta_parts)
        caption = asset["caption"].strip()
        if caption:
            meta_text = f"{meta_line}\n{caption}" if meta_line else caption
        else:
            meta_text = meta_line or asset["kind"].capitalize()
        self._brain_meta_lbl.configure(text=meta_text)

        has_path = bool(asset["abs_path"])
        self._brain_copy_btn.configure(state="normal" if has_path else "disabled")
        self._brain_remove_btn.configure(state="normal")

        kind = asset["kind"]
        abs_path = asset["abs_path"]
        file_path = Path(abs_path) if abs_path else None

        if kind == "image":
            self._brain_text_box.grid_remove()
            self._brain_image_lbl.grid()
            if Image is None:
                self._clear_brain_image_label("Image preview unavailable (Pillow is not installed).")
                return
            if file_path is None or not file_path.is_file():
                self._clear_brain_image_label(
                    f"Image file not found:\n{abs_path or asset['name']}"
                )
                return
            max_file_bytes = 25 * 1024 * 1024
            max_pixels = 40_000_000
            try:
                file_size = file_path.stat().st_size
            except OSError as exc:
                self._clear_brain_image_label(f"Unable to preview image:\n{exc}")
                return
            if file_size > max_file_bytes:
                self._clear_brain_image_label(
                    f"Image too large to preview ({format_bytes(file_size)} > 25 MB limit)."
                )
                return
            try:
                thumb_w = max(220, int(self._drawer_width) - 56)
                thumb_h = max(200, int((int(self._drawer_width) - 56) * 0.8))
                with Image.open(file_path) as opened:
                    w, h = opened.size
                    if w <= 0 or h <= 0 or (w * h) > max_pixels:
                        self._clear_brain_image_label(
                            f"Image dimensions too large to preview ({w}×{h} > 40 MP limit)."
                        )
                        return
                    try:
                        opened.draft("RGB", (thumb_w, thumb_h))
                    except Exception:
                        pass
                    thumb = opened.copy()
                if thumb.mode not in ("RGB", "RGBA"):
                    thumb = thumb.convert("RGBA")
                thumb.thumbnail((thumb_w, thumb_h))
                ctk_img = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
                self._brain_preview_ctk_img = ctk_img
                self._brain_image_lbl.configure(image=ctk_img, text="")
            except Exception as exc:
                self._clear_brain_image_label(f"Unable to preview image:\n{exc}")
            return

        # Text / artifact preview
        self._brain_image_lbl.grid_remove()
        self._clear_brain_image_label("")
        self._brain_text_box.grid()

        if file_path is not None and file_path.is_file():
            try:
                with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                    preview_text = fh.read(6000)
                if not preview_text:
                    preview_text = "(empty file)"
            except Exception as exc:
                preview_text = f"Unable to read file:\n{exc}"
        elif caption:
            preview_text = f"File not found: {abs_path or asset['name']}\n\n{caption}"
        else:
            preview_text = f"File not found:\n{abs_path or asset['name']}"

        self._brain_text_box.configure(state="normal")
        self._brain_text_box.delete("1.0", "end")
        self._brain_text_box.insert("1.0", preview_text)
        self._brain_text_box.configure(state="disabled")

    def _copy_brain_path(self) -> None:
        asset = self._get_selected_brain_asset()
        if asset is None or not asset.get("abs_path"):
            return
        self.clipboard_clear()
        self.clipboard_append(asset["abs_path"])
        if self._brain_copy_after_id is not None:
            try:
                self.after_cancel(self._brain_copy_after_id)
            except Exception:
                pass
            self._brain_copy_after_id = None
        self._brain_status_lbl.configure(text="Copied!")
        self._brain_copy_after_id = self.after(1500, self._clear_brain_copy_status)

    def _clear_brain_copy_status(self) -> None:
        self._brain_copy_after_id = None
        if self.winfo_exists() and self._brain_status_lbl.winfo_exists():
            self._brain_status_lbl.configure(text="")

    def _handle_open_brain_folder(self) -> None:
        if self._on_open_brain_folder is not None:
            self._on_open_brain_folder()

    def _handle_delete_brain_asset(self) -> None:
        if self._on_delete_brain_asset is None:
            return
        asset = self._get_selected_brain_asset()
        if asset is not None:
            self._on_delete_brain_asset(asset["id"])

    def destroy(self) -> None:
        if self._brain_copy_after_id is not None:
            try:
                self.after_cancel(self._brain_copy_after_id)
            except Exception:
                pass
            self._brain_copy_after_id = None
        self._brain_preview_ctk_img = None
        super().destroy()

    # ------------------------------------------------------------------
    # Public API & Callbacks
    # ------------------------------------------------------------------

    def set_drawer_width(self, width: int) -> None:
        """Update drawer width-dependent wraplengths and re-scale any active Brain preview image."""
        self._drawer_width = max(180, int(width))
        wrap_w = max(180, self._drawer_width - 64)
        for lbl in (
            getattr(self, "_plan_goal_lbl", None),
            getattr(self, "_brain_meta_lbl", None),
            getattr(self, "_brain_image_lbl", None),
            getattr(self, "_plan_empty_lbl", None),
            *list(getattr(self, "_plan_step_labels", [])),
        ):
            if lbl is not None:
                try:
                    if lbl.winfo_exists():
                        lbl.configure(wraplength=wrap_w)
                except Exception:
                    pass
        asset = self._get_selected_brain_asset()
        if asset is not None and asset.get("kind") == "image":
            self._render_selected_brain_asset()

    def set_brain_assets(self, assets: list[Any]) -> None:
        """Normalize *assets*, apply the active filter, and refresh the Brain tab."""
        self._brain_assets = [self._normalize_brain_asset(item) for item in (assets or [])]
        self._apply_brain_filter()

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
        """Switch the active Inspector tab ('Plan', 'Diffs', 'Artifacts', or 'Brain')."""
        if tab_name in ("Plan", "Diffs", "Artifacts", "Brain"):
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
        if hasattr(self, "_brain_text_box"):
            self._brain_text_box.configure(
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                text_color=theme.TEXT,
            )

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
