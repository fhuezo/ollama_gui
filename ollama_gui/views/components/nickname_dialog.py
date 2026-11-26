"""Modal dialog for setting and editing persistent model nicknames."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.utils import config, theme


class NicknameDialog(ctk.CTkToplevel):
    """Modal dialog to assign or change a model's short friendly nickname."""

    def __init__(
        self,
        master,
        model_name: str,
        current_nickname: str = "",
        on_saved: Callable[[str, str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Set Model Nickname")
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self.destroy())

        self._model_name = model_name
        self._on_saved = on_saved
        self._initial_nickname = current_nickname or config.get_nickname(model_name)

        self._build()
        theme.center_window(self, master, 460, 260)

    def _build(self) -> None:
        ctk.CTkLabel(
            self,
            text="🏷️  Set Model Nickname",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
        ).pack(pady=(20, 4))

        ctk.CTkLabel(
            self,
            text=f"Model: {self._model_name}",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            wraplength=420,
        ).pack(pady=(0, 16))

        input_frame = ctk.CTkFrame(self, fg_color="transparent")
        input_frame.pack(fill="x", padx=30, pady=(0, 20))

        ctk.CTkLabel(
            input_frame,
            text="Nickname (short & friendly):",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).pack(anchor="w", pady=(0, 6))

        self._nick_var = ctk.StringVar(value=self._initial_nickname)
        self._entry = ctk.CTkEntry(
            input_frame,
            textvariable=self._nick_var,
            placeholder_text="e.g. Daily Coder, Godot Master, Fast Chat...",
            height=38,
            corner_radius=8,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            placeholder_text_color=theme.TEXT_DIM,
        )
        self._entry.pack(fill="x")
        self._entry.focus_set()
        self._entry.bind("<Return>", lambda _: self._save())

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(pady=(0, 20))

        ctk.CTkButton(
            btn_frame,
            text="Cancel",
            width=90,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="left", padx=6)

        if self._initial_nickname:
            ctk.CTkButton(
                btn_frame,
                text="Clear",
                width=80,
                height=36,
                corner_radius=8,
                fg_color=theme.SURFACE,
                hover_color=theme.RED,
                text_color=theme.TEXT,
                command=self._clear,
            ).pack(side="left", padx=6)

        ctk.CTkButton(
            btn_frame,
            text="Save Nickname",
            width=130,
            height=36,
            corner_radius=8,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(weight="bold"),
            command=self._save,
        ).pack(side="left", padx=6)

    def _save(self) -> None:
        nick = self._nick_var.get().strip()
        config.set_nickname(self._model_name, nick)
        if self._on_saved:
            self._on_saved(self._model_name, nick)
        self.destroy()

    def _clear(self) -> None:
        config.set_nickname(self._model_name, "")
        if self._on_saved:
            self._on_saved(self._model_name, "")
        self.destroy()
