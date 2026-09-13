"""Modal dialog for launching/preloading a model with custom context window and keep-alive."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config
from ollama_gui.utils.threading_utils import run_in_thread


class LaunchDialog(ctk.CTkToplevel):
    """Launch & Preload dialog: configure num_ctx and keep_alive before running."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    BLUE = "#3b82f6"
    GREEN = "#10b981"
    AMBER = "#f59e0b"

    KEEP_ALIVE_OPTIONS = {
        "5 minutes": "5m",
        "30 minutes": "30m",
        "1 hour (Recommended)": "1h",
        "4 hours": "4h",
        "24 hours": "24h",
        "Indefinite / Always Loaded": -1,
    }

    def __init__(
        self,
        master,
        model_name: str,
        manager: ModelManager,
        nickname: str = "",
        max_context: int | None = None,
        on_launched: Callable[[str, bool], None] | None = None,
    ) -> None:
        """*on_launched(model_name, open_chat)* callback upon launch completion."""
        super().__init__(master)
        self.title("Launch & Preload Model")
        self.geometry("540x530")
        self.resizable(False, False)
        self.configure(fg_color=self.BG)
        self.grab_set()
        self.transient(master)

        self._model_name = model_name
        self._manager = manager
        self._nickname = nickname or config.get_nickname(model_name)
        self._max_context = max_context
        self._on_launched = on_launched
        self._launching = False

        self._build()

    def _build(self) -> None:
        # Title bar
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(20, 12))

        title = f"▶ Launch: {self._nickname}" if self._nickname else "▶ Launch Model"
        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text=self._model_name,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        # Main Card
        card = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=10, border_width=1, border_color=self.BORDER)
        card.pack(fill="both", expand=True, padx=24, pady=(0, 16))

        # 1. Context Window Setting
        ctx_section = ctk.CTkFrame(card, fg_color="transparent")
        ctx_section.pack(fill="x", padx=20, pady=(16, 12))

        ctx_hdr = ctk.CTkFrame(ctx_section, fg_color="transparent")
        ctx_hdr.pack(fill="x")

        ctk.CTkLabel(
            ctx_hdr,
            text="Context Window (num_ctx)",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        if self._max_context:
            ctx_k = self._max_context // 1024 if self._max_context >= 1024 else self._max_context
            max_lbl = f"Max architecture: {self._max_context:,} ({ctx_k}k)"
            ctk.CTkLabel(
                ctx_hdr,
                text=max_lbl,
                font=ctk.CTkFont(size=11),
                text_color=self.AMBER,
            ).pack(side="right")

        ctk.CTkLabel(
            ctx_section,
            text="Controls memory allocated for conversation & codebase tokens in VSCode.",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 8))

        # Context dropdown presets
        saved_ctx = config.get_model_context(self._model_name, default=8192)
        ctx_choices = ["2048 (2k)", "4096 (4k)", "8192 (8k - Recommended)", "16384 (16k)", "32768 (32k)", "65536 (64k)", "131072 (128k)"]
        
        # Match saved_ctx to choice or format custom
        initial_choice = f"{saved_ctx} ({saved_ctx // 1024}k)"
        matching = [c for c in ctx_choices if c.startswith(str(saved_ctx))]
        if matching:
            initial_choice = matching[0]
        elif saved_ctx not in [2048, 4096, 8192, 16384, 32768, 65536, 131072]:
            ctx_choices.insert(0, f"{saved_ctx} (Custom)")
            initial_choice = f"{saved_ctx} (Custom)"

        self._ctx_var = ctk.StringVar(value=initial_choice)
        self._ctx_menu = ctk.CTkOptionMenu(
            ctx_section,
            variable=self._ctx_var,
            values=ctx_choices,
            height=34,
            corner_radius=8,
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color=self.TEXT,
            font=ctk.CTkFont(size=12),
        )
        self._ctx_menu.pack(fill="x")

        # Save as preferred default checkbox
        self._save_pref_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            ctx_section,
            text="Remember this context window for this model",
            variable=self._save_pref_var,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            fg_color=self.BLUE,
            hover_color="#2563eb",
            border_color="#475569",
            corner_radius=4,
            height=20,
        ).pack(anchor="w", pady=(8, 0))

        # Separator
        ctk.CTkFrame(card, height=1, fg_color=self.BORDER).pack(fill="x", padx=16, pady=8)

        # 2. Keep-Alive Duration
        keep_section = ctk.CTkFrame(card, fg_color="transparent")
        keep_section.pack(fill="x", padx=20, pady=(4, 16))

        ctk.CTkLabel(
            keep_section,
            text="Keep in Memory Duration",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w")

        ctk.CTkLabel(
            keep_section,
            text="How long the model stays loaded in VRAM waiting for VSCode requests.",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 8))

        self._keep_alive_var = ctk.StringVar(value="1 hour (Recommended)")
        ctk.CTkOptionMenu(
            keep_section,
            variable=self._keep_alive_var,
            values=list(self.KEEP_ALIVE_OPTIONS.keys()),
            height=34,
            corner_radius=8,
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            text_color=self.TEXT,
            font=ctk.CTkFont(size=12),
        ).pack(fill="x")

        # Status / Feedback label
        self._status_label = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=self.GREEN,
        )
        self._status_label.pack(pady=(0, 4))

        # Bottom Buttons
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=24, pady=(0, 20))

        self._cancel_btn = ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=80,
            height=38,
            corner_radius=8,
            fg_color="#334155",
            hover_color="#475569",
            command=self.destroy,
        )
        self._cancel_btn.pack(side="left")

        self._chat_btn = ctk.CTkButton(
            btn_row,
            text="💬 Launch & Chat",
            height=38,
            corner_radius=8,
            fg_color="#1e293b",
            border_color="#3b82f6",
            border_width=1,
            hover_color="#2563eb",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._do_launch(open_chat=True),
        )
        self._chat_btn.pack(side="right", padx=(8, 0))

        self._launch_btn = ctk.CTkButton(
            btn_row,
            text="⚡ Load for VSCode",
            height=38,
            corner_radius=8,
            fg_color=self.BLUE,
            hover_color="#2563eb",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._do_launch(open_chat=False),
        )
        self._launch_btn.pack(side="right")

    def _parse_selected_ctx(self) -> int:
        raw = self._ctx_var.get().split()[0]
        try:
            return int(raw)
        except ValueError:
            return 8192

    def _do_launch(self, open_chat: bool = False) -> None:
        if self._launching:
            return

        num_ctx = self._parse_selected_ctx()
        keep_alive = self.KEEP_ALIVE_OPTIONS.get(self._keep_alive_var.get(), "1h")

        # Save preference if requested
        if self._save_pref_var.get():
            config.set_model_context(self._model_name, num_ctx)

        self._launching = True
        self._launch_btn.configure(state="disabled", text="Loading weights...")
        self._chat_btn.configure(state="disabled")
        self._cancel_btn.configure(state="disabled")
        self._status_label.configure(
            text="⚡ Preloading model weights & allocating VRAM...",
            text_color=self.BLUE,
        )

        def _work():
            return self._manager.launch_model(
                name=self._model_name,
                num_ctx=num_ctx,
                keep_alive=keep_alive,
            )

        def _on_done(_):
            self.after(0, lambda: self._launch_succeeded(open_chat))

        def _on_error(exc):
            self.after(0, lambda: self._launch_failed(str(exc)))

        run_in_thread(_work, on_success=_on_done, on_error=_on_error)

    def _launch_succeeded(self, open_chat: bool) -> None:
        self._status_label.configure(
            text="✅ Model loaded successfully into VRAM!",
            text_color=self.GREEN,
        )
        if self._on_launched:
            self._on_launched(self._model_name, open_chat)
        self.after(600, self.destroy)

    def _launch_failed(self, error_msg: str) -> None:
        self._launching = False
        self._launch_btn.configure(state="normal", text="⚡ Load for VSCode")
        self._chat_btn.configure(state="normal")
        self._cancel_btn.configure(state="normal")
        self._status_label.configure(
            text=f"❌ Error: {error_msg}",
            text_color="#f87171",
        )
