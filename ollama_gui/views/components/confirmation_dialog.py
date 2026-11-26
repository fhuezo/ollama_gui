"""Confirmation dialog for destructive actions."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.utils import theme


class ConfirmationDialog(ctk.CTkToplevel):
    """Modal "Are you sure?" dialog with Cancel / Confirm buttons."""

    def __init__(
        self,
        master,
        title: str = "Confirm",
        message: str = "Are you sure?",
        confirm_text: str = "Delete",
        on_confirm: Callable[[], None] | None = None,
        danger: bool = True,
    ) -> None:
        super().__init__(master)
        self.title(title)
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self.destroy())

        self._on_confirm = on_confirm

        # Message
        ctk.CTkLabel(
            self,
            text=message,
            font=ctk.CTkFont(size=14),
            text_color=theme.TEXT,
            wraplength=370,
        ).pack(pady=(28, 20), padx=24)

        # Button row
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(pady=(0, 20))

        ctk.CTkButton(
            btn_frame,
            text="Cancel",
            width=100,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="left", padx=8)

        confirm_color = theme.RED if danger else theme.BLUE
        confirm_hover = theme.RED_HOVER if danger else theme.BLUE_HOVER
        ctk.CTkButton(
            btn_frame,
            text=confirm_text,
            width=100,
            height=36,
            corner_radius=8,
            fg_color=confirm_color,
            hover_color=confirm_hover,
            font=ctk.CTkFont(weight="bold"),
            command=self._confirm,
        ).pack(side="left", padx=8)

        theme.center_window(self, master, 420, 190)

    def _confirm(self) -> None:
        if self._on_confirm:
            self._on_confirm()
        self.destroy()
