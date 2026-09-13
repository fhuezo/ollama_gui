"""Modal dialog showing copyable VSCode (Continue / Cline) integration configurations."""

from __future__ import annotations

import json
import customtkinter as ctk

from ollama_gui.utils import config


class VSCodeDialog(ctk.CTkToplevel):
    """Generates ready-to-use VSCode extension configurations."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    BLUE = "#3b82f6"
    GREEN = "#10b981"

    def __init__(
        self,
        master,
        model_name: str,
        nickname: str = "",
        context_length: int = 8192,
    ) -> None:
        super().__init__(master)
        self.title("VSCode / Continue Integration")
        self.geometry("560x520")
        self.resizable(False, False)
        self.configure(fg_color=self.BG)
        self.grab_set()
        self.transient(master)

        self._model_name = model_name
        self._nickname = nickname or config.get_nickname(model_name) or model_name
        self._context_length = context_length or config.get_model_context(model_name, 8192)
        self._server_url = config.get("server_url")

        self._build()

    def _build(self) -> None:
        # Title
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(20, 8))

        ctk.CTkLabel(
            header,
            text="⚡ VSCode Integration Helper",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text=f"Model: {self._model_name} · Context Window: {self._context_length:,} tokens",
            font=ctk.CTkFont(size=12),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        # Instructions / Tips
        tip_card = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=8)
        tip_card.pack(fill="x", padx=24, pady=(0, 12))
        ctk.CTkLabel(
            tip_card,
            text="💡 Tip: Preload this model in Ollama GUI before opening VSCode for instant, zero-latency code completions.",
            font=ctk.CTkFont(size=11),
            text_color=self.BLUE,
            wraplength=500,
            justify="left",
        ).pack(padx=12, pady=8)

        # Tabview for Continue vs Cline/OpenAI
        tabview = ctk.CTkTabview(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            segmented_button_fg_color="#1e293b",
            segmented_button_selected_color=self.BLUE,
            segmented_button_unselected_color="#1e293b",
        )
        tabview.pack(fill="both", expand=True, padx=24, pady=(0, 16))

        tab_continue = tabview.add("Continue (config.json)")
        tab_cline = tabview.add("Cline / OpenAI API")

        # 1. Continue tab
        continue_obj = {
            "title": self._nickname,
            "provider": "ollama",
            "model": self._model_name,
            "apiBase": self._server_url,
            "contextLength": self._context_length,
        }
        continue_code = json.dumps(continue_obj, indent=2)

        self._create_code_box(
            tab_continue,
            code=continue_code,
            help_text="Paste into the \"models\" array in your ~/.continue/config.json:",
        )

        # 2. Cline / Generic tab
        cline_info = (
            f"API Provider: Ollama\n"
            f"Base URL: {self._server_url}/v1\n"
            f"Model ID: {self._model_name}\n"
            f"Context Window: {self._context_length} tokens\n"
            f"Max Output Tokens: 4096"
        )
        self._create_code_box(
            tab_cline,
            code=cline_info,
            help_text="Enter these settings in the Cline or Roo Code extension UI:",
        )

        # Bottom Close Button
        ctk.CTkButton(
            self,
            text="Close",
            width=100,
            height=36,
            corner_radius=8,
            fg_color="#334155",
            hover_color="#475569",
            command=self.destroy,
        ).pack(pady=(0, 20))

    def _create_code_box(self, parent, code: str, help_text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=help_text,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(10, 4))

        box = ctk.CTkTextbox(
            parent,
            height=160,
            fg_color="#0b0f19",
            text_color="#38bdf8",
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="none",
            border_width=1,
            border_color=self.BORDER,
        )
        box.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        box.insert("1.0", code)
        box.configure(state="disabled")

        btn_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 8))

        copy_lbl = ctk.CTkLabel(btn_row, text="", font=ctk.CTkFont(size=11), text_color=self.GREEN)
        copy_lbl.pack(side="left")

        def _copy():
            self.clipboard_clear()
            self.clipboard_append(code)
            copy_lbl.configure(text="✅ Copied to clipboard!")
            self.after(2500, lambda: copy_lbl.configure(text=""))

        ctk.CTkButton(
            btn_row,
            text="📋 Copy Snippet",
            width=120,
            height=30,
            corner_radius=6,
            fg_color=self.BLUE,
            hover_color="#2563eb",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=_copy,
        ).pack(side="right")
