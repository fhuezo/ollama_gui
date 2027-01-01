"""Full-page Scheduled Local Automations management view."""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk

from ollama_gui.services.automation_runner import (
    AUTOMATION_TEMPLATES,
    AutomationJob,
    AutomationRunRecord,
    AutomationRunner,
)
from ollama_gui.utils import icons, theme
from ollama_gui.utils.formatting import truncate
from ollama_gui.utils.threading_utils import run_in_thread


class AutomationsView(ctk.CTkFrame):
    """Full-page view to create, schedule, run, and inspect local LLM automations."""

    def __init__(self, master, app=None, **kwargs) -> None:
        super().__init__(master, fg_color=theme.BG, corner_radius=0, **kwargs)
        self._app = app
        self._closing = False
        self._runner: AutomationRunner = (
            getattr(app, "automation_runner", None)
            or AutomationRunner(lambda: getattr(app, "client", None), app=app)
        )
        self._form_visible = False
        self._expanded_outputs: set[str] = set()
        self._known_models: list[str] = []
        self._runner_listener = lambda: self._post_ui(self.refresh)

        self._build_ui()
        if hasattr(self._runner, "add_listener"):
            self._runner.add_listener(self._runner_listener)
        self.refresh()

    def _post_ui(self, fn) -> None:
        if getattr(self, "_closing", False) is True:
            return
        try:
            self.after(0, lambda: (getattr(self, "_closing", False) is not True) and self.winfo_exists() and fn())
        except (RuntimeError, tk.TclError):
            pass

    def destroy(self) -> None:
        self._closing = True
        if hasattr(self._runner, "remove_listener"):
            try:
                self._runner.remove_listener(self._runner_listener)
            except Exception:
                pass
        super().destroy()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Row 0: Header + Action Toolbar
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 10))
        hdr.grid_columnconfigure(0, weight=1)

        title_col = ctk.CTkFrame(hdr, fg_color="transparent")
        title_col.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_col,
            text="  Automations",
            image=icons.get_icon("automations", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text="Schedule recurring local LLM tasks and read-only project audits.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        toolbar = ctk.CTkFrame(hdr, fg_color="transparent")
        toolbar.grid(row=0, column=1, sticky="e")

        self._template_var = ctk.StringVar(value="Templates...")
        self._template_menu = ctk.CTkOptionMenu(
            toolbar,
            variable=self._template_var,
            values=["Templates...", *AUTOMATION_TEMPLATES.keys()],
            width=152,
            height=32,
            corner_radius=8,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_template_selected,
        )
        self._template_menu.pack(side="left", padx=(0, 8))

        self._toggle_form_btn = ctk.CTkButton(
            toolbar,
            text="New Automation",
            image=icons.get_icon("plus", size=15, tone="on_accent"),
            compound="left",
            width=146,
            height=32,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._toggle_add_form,
        )
        self._toggle_form_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="Refresh",
            image=icons.get_icon("refresh", size=15, tone="default"),
            compound="left",
            width=96,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self.refresh,
        ).pack(side="left")

        # Row 1: Collapsible New Automation Form (hidden initially)
        self._form_frame = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._build_add_form()

        # Row 2: Feedback & Store Path Bar
        status_row = ctk.CTkFrame(self, fg_color="transparent")
        status_row.grid(row=2, column=0, sticky="ew", padx=28, pady=(0, 8))
        status_row.grid_columnconfigure(0, weight=1)

        self._feedback_lbl = ctk.CTkLabel(
            status_row,
            text="Ready.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self._feedback_lbl.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            status_row,
            text=f"Store: {self._runner.store_path}",
            font=theme.font(theme.FONT_MICRO),
            text_color=theme.TEXT_DIM,
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        # Row 3: Scrollable Job Cards
        self._list_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=theme.BG,
            corner_radius=0,
        )
        self._list_frame.grid(row=3, column=0, sticky="nsew", padx=24, pady=(0, 18))
        self._list_frame.grid_columnconfigure(0, weight=1)

    def _build_add_form(self) -> None:
        self._form_frame.grid_columnconfigure((1, 3), weight=1)

        # Row 0: Name + Model
        ctk.CTkLabel(
            self._form_frame,
            text="Name",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=0, column=0, padx=(14, 6), pady=(12, 6), sticky="w")
        self._name_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="e.g. Nightly Project Audit",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._name_entry.grid(row=0, column=1, padx=(0, 12), pady=(12, 6), sticky="ew")

        ctk.CTkLabel(
            self._form_frame,
            text="Model",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=0, column=2, padx=(4, 6), pady=(12, 6), sticky="w")
        self._model_combo = ctk.CTkComboBox(
            self._form_frame,
            values=[],
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._model_combo.set("")
        self._model_combo.grid(row=0, column=3, padx=(0, 14), pady=(12, 6), sticky="ew")

        # Row 1: Project Path + Schedule Type + Time/Minutes
        ctk.CTkLabel(
            self._form_frame,
            text="Project",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=1, column=0, padx=(14, 6), pady=6, sticky="w")

        proj_row = ctk.CTkFrame(self._form_frame, fg_color="transparent")
        proj_row.grid(row=1, column=1, padx=(0, 12), pady=6, sticky="ew")
        proj_row.grid_columnconfigure(0, weight=1)

        self._project_entry = ctk.CTkEntry(
            proj_row,
            placeholder_text="Optional workspace folder path",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._project_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            proj_row,
            text="Browse",
            width=66,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._browse_project_dir,
        ).grid(row=0, column=1)

        ctk.CTkLabel(
            self._form_frame,
            text="Schedule",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=1, column=2, padx=(4, 6), pady=6, sticky="w")

        sched_row = ctk.CTkFrame(self._form_frame, fg_color="transparent")
        sched_row.grid(row=1, column=3, padx=(0, 14), pady=6, sticky="ew")
        sched_row.grid_columnconfigure(2, weight=1)

        self._sched_type_var = ctk.StringVar(value="Daily")
        ctk.CTkOptionMenu(
            sched_row,
            variable=self._sched_type_var,
            values=["Daily", "Interval"],
            width=96,
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_schedule_type_changed,
        ).grid(row=0, column=0, padx=(0, 8))

        self._sched_value_lbl = ctk.CTkLabel(
            sched_row,
            text="Time (HH:MM)",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        )
        self._sched_value_lbl.grid(row=0, column=1, padx=(0, 6))

        self._sched_value_entry = ctk.CTkEntry(
            sched_row,
            height=30,
            width=84,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._sched_value_entry.insert(0, "02:00")
        self._sched_value_entry.grid(row=0, column=2, sticky="w")

        # Row 2: Prompt
        ctk.CTkLabel(
            self._form_frame,
            text="Prompt",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=2, column=0, padx=(14, 6), pady=6, sticky="nw")

        self._prompt_box = ctk.CTkTextbox(
            self._form_frame,
            height=76,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._prompt_box.grid(
            row=2, column=1, columnspan=3, padx=(0, 14), pady=6, sticky="ew"
        )

        # Row 3: Use Tools switch + Save button
        footer = ctk.CTkFrame(self._form_frame, fg_color="transparent")
        footer.grid(row=3, column=1, columnspan=3, padx=(0, 14), pady=(4, 12), sticky="ew")
        footer.grid_columnconfigure(0, weight=1)

        self._use_tools_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            footer,
            text="Use Tools (read-only terminal, project files, web, MCP)",
            variable=self._use_tools_var,
            progress_color=theme.GREEN,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            footer,
            text="Save Automation",
            image=icons.get_icon("check", size=15, tone="on_accent"),
            compound="left",
            width=146,
            height=30,
            corner_radius=8,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._save_new_job,
        ).grid(row=0, column=1, sticky="e")

    # ------------------------------------------------------------------
    # Form & Toolbar Actions
    # ------------------------------------------------------------------

    def _toggle_add_form(self, force: bool | None = None) -> None:
        self._form_visible = (not self._form_visible) if force is None else force
        if self._form_visible:
            self._form_frame.grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 10))
            self._toggle_form_btn.configure(
                text="Close Form",
                image=icons.get_icon("close", size=15, tone="on_accent"),
            )
            self._refresh_model_choices()
        else:
            self._form_frame.grid_forget()
            self._toggle_form_btn.configure(
                text="New Automation",
                image=icons.get_icon("plus", size=15, tone="on_accent"),
            )

    def _set_feedback(self, text: str, color: str | tuple[str, str] | None = None) -> None:
        if not self.winfo_exists():
            return
        self._feedback_lbl.configure(text=text, text_color=color or theme.TEXT_DIM)

    def _refresh_model_choices(self) -> None:
        if self._app is None:
            return
        model_mgr = getattr(self._app, "model_manager", None)
        client = getattr(self._app, "client", None)
        if model_mgr is None and client is None:
            return

        def _fetch() -> list[str]:
            if model_mgr is not None:
                return [m.name for m in model_mgr.list_models()]
            raw = client.list_models() if client is not None else []
            return [str(m.get("name") or m.get("model") or "") for m in raw if isinstance(m, dict)]

        def _apply(names: list[str]) -> None:
            cleaned = [n for n in names if n]
            if not cleaned or not self.winfo_exists():
                return
            self._known_models = cleaned
            self._model_combo.configure(values=cleaned)
            if not self._model_combo.get().strip():
                self._model_combo.set(cleaned[0])

        run_in_thread(
            _fetch,
            on_success=lambda names: self._post_ui(lambda n=names: _apply(n)),
            on_error=lambda _e: None,
        )

    def _browse_project_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Select Project Directory")
        if chosen:
            self._project_entry.delete(0, "end")
            self._project_entry.insert(0, chosen)

    def _on_schedule_type_changed(self, choice: str) -> None:
        if choice == "Interval":
            self._sched_value_lbl.configure(text="Every (min)")
            cur = self._sched_value_entry.get().strip()
            if ":" in cur or not cur:
                self._sched_value_entry.delete(0, "end")
                self._sched_value_entry.insert(0, "60")
        else:
            self._sched_value_lbl.configure(text="Time (HH:MM)")
            cur = self._sched_value_entry.get().strip()
            if ":" not in cur:
                self._sched_value_entry.delete(0, "end")
                self._sched_value_entry.insert(0, "02:00")

    def _on_template_selected(self, choice: str) -> None:
        self._template_var.set("Templates...")
        tpl = AUTOMATION_TEMPLATES.get(choice)
        if not tpl:
            return
        if not self._form_visible:
            self._toggle_add_form(force=True)

        self._name_entry.delete(0, "end")
        self._name_entry.insert(0, str(tpl.get("name") or choice))

        sched_type = str(tpl.get("schedule_type") or "daily")
        if sched_type == "interval":
            self._sched_type_var.set("Interval")
            self._on_schedule_type_changed("Interval")
            self._sched_value_entry.delete(0, "end")
            self._sched_value_entry.insert(0, str(tpl.get("interval_minutes") or 60))
        else:
            self._sched_type_var.set("Daily")
            self._on_schedule_type_changed("Daily")
            self._sched_value_entry.delete(0, "end")
            self._sched_value_entry.insert(0, str(tpl.get("daily_time") or "02:00"))

        self._use_tools_var.set(bool(tpl.get("use_tools", True)))
        self._prompt_box.delete("1.0", "end")
        self._prompt_box.insert("1.0", str(tpl.get("prompt") or ""))
        self._set_feedback(f"Loaded template '{choice}'. Select a model and click Save Automation.", theme.BLUE)

    def _save_new_job(self) -> None:
        name = self._name_entry.get().strip()
        model = self._model_combo.get().strip()
        project_path = self._project_entry.get().strip()
        prompt = self._prompt_box.get("1.0", "end").strip()
        sched_label = self._sched_type_var.get().strip().lower()
        raw_val = self._sched_value_entry.get().strip()
        use_tools = bool(self._use_tools_var.get())

        if not name:
            self._set_feedback("Automation name is required.", theme.RED)
            return
        if not model:
            self._set_feedback("Model name is required.", theme.RED)
            return
        if not prompt:
            self._set_feedback("Prompt is required.", theme.RED)
            return

        if sched_label == "interval":
            try:
                interval_minutes = max(1, int(raw_val or 60))
            except ValueError:
                self._set_feedback("Interval minutes must be a positive integer.", theme.RED)
                return
            schedule_type = "interval"
            daily_time = "02:00"
        else:
            schedule_type = "daily"
            raw_time = raw_val or "02:00"
            m = re.fullmatch(r"(\d{1,2}):(\d{2})", raw_time)
            if not m:
                self._set_feedback("Daily time must be in HH:MM format (00:00–23:59).", theme.RED)
                return
            hour, minute = int(m.group(1)), int(m.group(2))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                self._set_feedback("Daily time must be between 00:00 and 23:59.", theme.RED)
                return
            daily_time = f"{hour:02d}:{minute:02d}"
            interval_minutes = 60

        job = self._runner.add_job(
            name=name,
            prompt=prompt,
            model=model,
            project_path=project_path,
            schedule_type=schedule_type,
            interval_minutes=interval_minutes,
            daily_time=daily_time,
            enabled=True,
            use_tools=use_tools,
        )

        self._name_entry.delete(0, "end")
        self._prompt_box.delete("1.0", "end")
        if self._form_visible:
            self._toggle_add_form(force=False)
        self._set_feedback(f"Saved automation '{job.name}'.", theme.GREEN)
        self.refresh()

    # ------------------------------------------------------------------
    # Job List & Cards
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Reload and render all configured automation job cards."""
        if not self.winfo_exists():
            return
        self._refresh_model_choices()
        for child in self._list_frame.winfo_children():
            child.destroy()

        jobs = self._runner.list_jobs()
        if not jobs:
            empty = ctk.CTkFrame(
                self._list_frame,
                fg_color=theme.CARD_BG,
                corner_radius=10,
                border_width=1,
                border_color=theme.BORDER,
            )
            empty.grid(row=0, column=0, sticky="ew", padx=4, pady=24)
            ctk.CTkLabel(
                empty,
                text=(
                    "No automations configured yet.\n"
                    "Use 'New Automation' or 'Templates...' above to schedule a task."
                ),
                font=theme.font(theme.FONT_BODY),
                text_color=theme.TEXT_DIM,
                justify="center",
            ).pack(pady=42, padx=24)
            return

        for idx, job in enumerate(jobs):
            self._render_job_card(idx, job)

    def _render_job_card(self, row_idx: int, job: AutomationJob) -> None:
        running = self._runner.is_running(job.id)

        card = ctk.CTkFrame(
            self._list_frame,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        card.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=5)
        card.grid_columnconfigure(0, weight=1)

        top_row = ctk.CTkFrame(card, fg_color="transparent")
        top_row.grid(row=0, column=0, sticky="ew", padx=14, pady=12)
        top_row.grid_columnconfigure(0, weight=1)

        info = ctk.CTkFrame(top_row, fg_color="transparent")
        info.grid(row=0, column=0, sticky="ew")

        title_row = ctk.CTkFrame(info, fg_color="transparent")
        title_row.pack(fill="x")

        ctk.CTkLabel(
            title_row,
            text=job.name,
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")

        ctk.CTkLabel(
            title_row,
            text=truncate(job.model or "(no model)", 36),
            font=theme.font(theme.FONT_MICRO, "bold"),
            text_color=theme.BLUE,
            fg_color=theme.SURFACE,
            corner_radius=4,
            padx=7,
            pady=1,
        ).pack(side="left", padx=(8, 0))

        # Status pill
        if running:
            pill_text = "⟳ Running"
            pill_fg = theme.BLUE
        elif job.last_status == "ok":
            pill_text = "● OK"
            pill_fg = theme.GREEN
        elif job.last_status == "error":
            pill_text = "● Error"
            pill_fg = theme.RED
        elif job.last_status == "skipped":
            pill_text = "○ Skipped"
            pill_fg = theme.AMBER
        elif not job.enabled:
            pill_text = "○ Disabled"
            pill_fg = theme.TEXT_DIM
        else:
            pill_text = "○ Scheduled"
            pill_fg = theme.TEXT_DIM

        ctk.CTkLabel(
            title_row,
            text=pill_text,
            font=theme.font(theme.FONT_MICRO, "bold"),
            text_color=pill_fg,
            fg_color=theme.SURFACE,
            corner_radius=10,
            padx=8,
            pady=1,
        ).pack(side="left", padx=(8, 0))

        sched_desc = (
            f"Every {job.interval_minutes}m"
            if job.schedule_type == "interval"
            else f"Daily @ {job.daily_time}"
        )
        next_desc = _short_ts(job.next_run_at) if job.enabled else "Paused"
        last_desc = _short_ts(job.last_run_at) if job.last_run_at else "Never"
        meta_parts = [sched_desc, f"Next: {next_desc}", f"Last: {last_desc}"]
        if job.project_path:
            meta_parts.append(f"Project: {truncate(job.project_path, 40)}")

        ctk.CTkLabel(
            info,
            text="  •  ".join(meta_parts),
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        # Controls
        ctrl = ctk.CTkFrame(top_row, fg_color="transparent")
        ctrl.grid(row=0, column=1, sticky="e", padx=(12, 0))

        enabled_var = ctk.BooleanVar(value=job.enabled)
        ctk.CTkSwitch(
            ctrl,
            text="",
            variable=enabled_var,
            width=40,
            switch_width=34,
            switch_height=18,
            progress_color=theme.GREEN,
            command=lambda jid=job.id, v=enabled_var: self._on_toggle_job(jid, bool(v.get())),
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            ctrl,
            text="Running..." if running else "Run Now",
            image=None if running else icons.get_icon("play", size=15, tone="on_accent"),
            compound="left",
            width=102,
            height=28,
            corner_radius=7,
            fg_color=theme.BLUE_BTN if not running else theme.SURFACE,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff" if not running else theme.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            state="disabled" if running else "normal",
            command=lambda jid=job.id: self._on_run_now(jid),
        ).pack(side="left", padx=(0, 6))

        output_open = job.id in self._expanded_outputs
        ctk.CTkButton(
            ctrl,
            text="Hide Output" if output_open else "Output",
            image=icons.get_icon("file", size=15, tone="default"),
            compound="left",
            width=102,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda jid=job.id: self._toggle_output(jid),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            ctrl,
            text="Delete",
            image=icons.get_icon("trash", size=15, tone="red"),
            compound="left",
            width=86,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.RED_BTN_HOVER,
            text_color=theme.RED,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda jid=job.id: self._on_delete_job(jid),
        ).pack(side="left")

        if output_open:
            self._render_output_drawer(card, job)

    def _render_output_drawer(self, card: ctk.CTkFrame, job: AutomationJob) -> None:
        drawer = ctk.CTkFrame(
            card,
            fg_color=theme.THINK_BG,
            corner_radius=8,
            border_width=1,
            border_color=theme.BORDER,
        )
        drawer.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))
        drawer.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            drawer,
            text="Latest Output",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 4))

        out_box = ctk.CTkTextbox(
            drawer,
            height=110,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
        )
        out_box.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 8))
        out_box.insert("1.0", job.last_output or "(No output recorded yet.)")
        out_box.configure(state="disabled")

        recent = self._runner.list_history(job_id=job.id, limit=5)
        if recent:
            ctk.CTkLabel(
                drawer,
                text="Recent Runs",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=theme.TEXT_DIM,
                anchor="w",
            ).grid(row=2, column=0, sticky="w", padx=10, pady=(2, 4))
            for i, rec in enumerate(recent):
                line = f"[{rec.status.upper()}] {_short_ts(rec.finished_at)} — {truncate(rec.summary, 90)}"
                ctk.CTkLabel(
                    drawer,
                    text=line,
                    font=theme.font(theme.FONT_MICRO),
                    text_color=theme.TEXT_DIM,
                    anchor="w",
                ).grid(row=3 + i, column=0, sticky="w", padx=12, pady=(0, 4))

    # ------------------------------------------------------------------
    # Card Action Handlers
    # ------------------------------------------------------------------

    def _on_toggle_job(self, job_id: str, enabled: bool) -> None:
        self._runner.update_job(job_id, enabled=enabled)
        self._set_feedback(
            f"Automation {'enabled' if enabled else 'paused'}.",
            theme.GREEN if enabled else theme.TEXT_DIM,
        )
        self.refresh()

    def _on_run_now(self, job_id: str) -> None:
        def _done(rec: AutomationRunRecord) -> None:
            self._post_ui(lambda r=rec: self._on_run_complete(r))

        thread = self._runner.run_job_now(job_id, on_complete=_done)
        if thread is None:
            self._set_feedback("Job is already running or unavailable.", theme.AMBER)
        else:
            self._set_feedback("Running automation...", theme.BLUE)
            self.refresh()

    def _on_run_complete(self, rec: AutomationRunRecord) -> None:
        if not self.winfo_exists():
            return
        color = theme.GREEN if rec.status == "ok" else (theme.AMBER if rec.status == "skipped" else theme.RED)
        self._set_feedback(f"{rec.job_name}: {rec.status.upper()} — {truncate(rec.summary, 80)}", color)
        self.refresh()

    def _toggle_output(self, job_id: str) -> None:
        if job_id in self._expanded_outputs:
            self._expanded_outputs.discard(job_id)
        else:
            self._expanded_outputs.add(job_id)
        self.refresh()

    def _on_delete_job(self, job_id: str) -> None:
        self._runner.delete_job(job_id)
        self._expanded_outputs.discard(job_id)
        self._set_feedback("Automation deleted.", theme.TEXT_DIM)
        self.refresh()


def _short_ts(iso_str: str) -> str:
    text = (iso_str or "").strip()
    if not text:
        return "—"
    return text.replace("T", " ")[:16] + " UTC"
