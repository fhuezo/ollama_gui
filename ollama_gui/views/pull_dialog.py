"""Pull dialog — modal for downloading or updating a model with progress tracking."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.models.data_models import PullProgress
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import theme
from ollama_gui.utils.formatting import format_bytes
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.progress_bar import ProgressBarWithLabel


class PullDialog(ctk.CTkToplevel):
    """Modal dialog to pull/download a model with live progress."""

    def __init__(
        self,
        master,
        manager: ModelManager,
        on_complete: Callable[[], None] | None = None,
        initial_name: str = "",
    ) -> None:
        super().__init__(master)
        self.title("Pull / Update Model" if initial_name else "Pull Model")
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self._cancel())

        self._manager = manager
        self._on_complete = on_complete
        self._initial_name = initial_name
        self._pulling = False

        self._build()
        theme.center_window(self, master, 500, 310)

    def _build(self) -> None:
        heading = "Update Model" if self._initial_name else "Download a Model"
        ctk.CTkLabel(
            self,
            text=heading,
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
        ).pack(pady=(22, 4))

        ctk.CTkLabel(
            self,
            text="Enter a model name from ollama.com (e.g. llama3.2, qwen3:8b)",
            font=ctk.CTkFont(size=12),
            text_color=theme.TEXT_DIM,
        ).pack(pady=(0, 14))

        self._name_var = ctk.StringVar(value=self._initial_name)
        self._entry = ctk.CTkEntry(
            self,
            textvariable=self._name_var,
            placeholder_text="Model name...",
            width=420,
            height=38,
            corner_radius=8,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            placeholder_text_color=theme.TEXT_DIM,
        )
        self._entry.pack()
        self._entry.focus_set()
        self._entry.bind("<Return>", lambda _: self._start_pull())

        # Dedicated progress slot ABOVE buttons so it never clips
        self._progress_slot = ctk.CTkFrame(self, fg_color="transparent", height=64)
        self._progress_slot.pack(fill="x", padx=40, pady=(14, 0))
        self._progress_slot.pack_propagate(False)

        self._progress = ProgressBarWithLabel(self._progress_slot)

        # Buttons
        self._btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self._btn_frame.pack(pady=(14, 20))

        self._cancel_btn = ctk.CTkButton(
            self._btn_frame,
            text="Cancel",
            width=100,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self._cancel,
        )
        self._cancel_btn.pack(side="left", padx=8)

        self._pull_btn = ctk.CTkButton(
            self._btn_frame,
            text="Pull",
            width=110,
            height=36,
            corner_radius=8,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(weight="bold"),
            command=self._start_pull,
        )
        self._pull_btn.pack(side="left", padx=8)

    def _start_pull(self) -> None:
        name = self._name_var.get().strip()
        if not name or self._pulling:
            return

        self._pulling = True
        self._pull_btn.configure(state="disabled", text="Pulling...")
        self._cancel_btn.configure(state="disabled")
        self._entry.configure(state="disabled")
        self._progress.pack(fill="x")
        self._progress.reset()

        def _pull():
            self._manager.pull_with_progress(name, self._on_progress)

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, self._pull_complete)

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._pull_error(str(exc)))

        run_in_thread(_pull, on_success=_on_done, on_error=_on_error)

    def _on_progress(self, progress: PullProgress) -> None:
        """Called from the worker thread — marshal to main thread."""
        if not self.winfo_exists():
            return
        status = progress.status
        if progress.total > 0:
            dl = format_bytes(progress.completed)
            tot = format_bytes(progress.total)
            status = f"{progress.status}  ({dl} / {tot})"
        self.after(0, lambda: self.winfo_exists() and self._progress.update_progress(progress.percent, status))

    def _pull_complete(self) -> None:
        if not self.winfo_exists():
            return
        self._pulling = False
        self._progress.update_progress(100.0, "✅ Complete!")
        self._cancel_btn.configure(state="normal")
        self._pull_btn.configure(
            text="Done",
            state="normal",
            fg_color=theme.GREEN,
            hover_color=theme.GREEN_HOVER,
            command=self._close_and_refresh,
        )

    def _pull_error(self, msg: str) -> None:
        if not self.winfo_exists():
            return
        self._pulling = False
        self._progress.update_progress(0, f"❌ Error: {msg}")
        self._cancel_btn.configure(state="normal")
        self._pull_btn.configure(
            text="Retry",
            state="normal",
            fg_color=theme.RED,
            hover_color=theme.RED_HOVER,
            command=self._reset,
        )
        self._entry.configure(state="normal")

    def _reset(self) -> None:
        self._progress.reset()
        self._pull_btn.configure(
            text="Pull",
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            command=self._start_pull,
        )

    def _cancel(self) -> None:
        if not self._pulling:
            self.destroy()

    def _close_and_refresh(self) -> None:
        if self._on_complete:
            self._on_complete()
        self.destroy()
