"""Styled modal dialog for cloning/copying an existing Ollama model."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import theme
from ollama_gui.utils.threading_utils import run_in_thread


class CloneDialog(ctk.CTkToplevel):
    """Modal dialog to duplicate an existing model under a new name:tag."""

    def __init__(
        self,
        master,
        source_name: str,
        manager: ModelManager,
        on_cloned: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Clone Model")
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: not self._cloning and self.destroy())

        self._source_name = source_name
        self._manager = manager
        self._on_cloned = on_cloned
        self._cloning = False

        self._build()
        theme.center_window(self, master, 460, 270)

    def _build(self) -> None:
        ctk.CTkLabel(
            self,
            text="🧬  Clone Model",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
        ).pack(pady=(20, 4))

        ctk.CTkLabel(
            self,
            text=f"Source: {self._source_name}",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            wraplength=420,
        ).pack(pady=(0, 14))

        form = ctk.CTkFrame(self, fg_color="transparent")
        form.pack(fill="x", padx=28)

        ctk.CTkLabel(
            form,
            text="New model name (e.g. my-model:custom):",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).pack(anchor="w", pady=(0, 6))

        suggested = f"{self._source_name.split(':')[0]}-copy"
        self._name_var = ctk.StringVar(value=suggested)
        self._entry = ctk.CTkEntry(
            form,
            textvariable=self._name_var,
            height=38,
            corner_radius=8,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
        )
        self._entry.pack(fill="x")
        self._entry.focus_set()
        self._entry.bind("<Return>", lambda _: self._do_clone())

        self._status_lbl = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
        )
        self._status_lbl.pack(pady=(8, 4))

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(pady=(4, 18))

        self._cancel_btn = ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=95,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        )
        self._cancel_btn.pack(side="left", padx=6)

        self._clone_btn = ctk.CTkButton(
            btn_row,
            text="Clone Model",
            width=125,
            height=36,
            corner_radius=8,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(weight="bold"),
            command=self._do_clone,
        )
        self._clone_btn.pack(side="left", padx=6)

    def _do_clone(self) -> None:
        if self._cloning:
            return
        new_name = self._name_var.get().strip()
        if not new_name:
            self._status_lbl.configure(text="⚠ Please enter a destination model name.", text_color=theme.AMBER)
            return
        if new_name == self._source_name:
            self._status_lbl.configure(text="⚠ New name must differ from source model.", text_color=theme.AMBER)
            return

        self._cloning = True
        self._clone_btn.configure(state="disabled", text="Cloning...")
        self._cancel_btn.configure(state="disabled")
        self._entry.configure(state="disabled")
        self._status_lbl.configure(text="Cloning model reference...", text_color=theme.BLUE)

        def _work():
            self._manager.copy_model(self._source_name, new_name)

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._on_success(new_name))

        def _err(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._on_error(str(exc)))

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _on_success(self, new_name: str) -> None:
        if not self.winfo_exists():
            return
        self._status_lbl.configure(text=f"✅ Cloned to {new_name}", text_color=theme.GREEN)
        if self._on_cloned:
            self._on_cloned(new_name)
        self.after(450, lambda: self.winfo_exists() and self.destroy())

    def _on_error(self, msg: str) -> None:
        if not self.winfo_exists():
            return
        self._cloning = False
        self._clone_btn.configure(state="normal", text="Clone Model")
        self._cancel_btn.configure(state="normal")
        self._entry.configure(state="normal")
        self._status_lbl.configure(text=f"❌ {msg}", text_color=theme.RED)
