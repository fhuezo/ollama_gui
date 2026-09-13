"""Running models view — live monitor of models loaded in memory with context usage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel, ServerStatus
from ollama_gui.utils.formatting import format_bytes
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.model_card import _get_model_icon

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class RunningView(ctk.CTkFrame):
    """Live view of models currently loaded in memory with context window tracking."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    GREEN = "#10b981"
    YELLOW = "#f59e0b"
    RED = "#ef4444"
    BLUE = "#3b82f6"

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header row
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        top.grid_columnconfigure(0, weight=1)

        title_frame = ctk.CTkFrame(top, fg_color="transparent")
        title_frame.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_frame, text="Running Models",
            font=ctk.CTkFont(size=24, weight="bold"), text_color=self.TEXT,
        ).pack(side="left")

        self._stats_badge = ctk.CTkLabel(
            title_frame, text="",
            font=ctk.CTkFont(size=12), text_color=self.GREEN,
        )
        self._stats_badge.pack(side="left", padx=(16, 0))

        btn_row = ctk.CTkFrame(top, fg_color="transparent")
        btn_row.grid(row=0, column=1, sticky="e")

        ctk.CTkButton(
            btn_row, text="🔄 Refresh", width=90, height=36,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=self._app.refresh_status,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_row, text="⏹  Stop All", width=110, height=36,
            corner_radius=8, font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=self.RED, hover_color="#dc2626",
            command=self._stop_all,
        ).pack(side="left")

        # Scrollable container
        self._scroll = ctk.CTkScrollableFrame(
            self, fg_color="transparent",
            scrollbar_button_color="#1e293b",
            scrollbar_button_hover_color="#334155",
        )
        self._scroll.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self._scroll.grid_columnconfigure(0, weight=1)

        self._empty_label = ctk.CTkLabel(
            self._scroll,
            text="No models currently loaded in memory",
            font=ctk.CTkFont(size=14), text_color=self.TEXT_DIM,
        )
        self._empty_label.pack(pady=40)

    def update_status(self, status: ServerStatus) -> None:
        """Called by the app when StatusMonitor fires."""
        for w in self._scroll.winfo_children():
            w.destroy()

        if not status.is_online:
            self._stats_badge.configure(text="")
            ctk.CTkLabel(
                self._scroll, text="● Ollama server is offline",
                font=ctk.CTkFont(size=14), text_color=self.RED,
            ).pack(pady=40)
            return

        if not status.running_models:
            self._stats_badge.configure(text="0 models loaded")
            ctk.CTkLabel(
                self._scroll,
                text="No models currently loaded in memory.\nLaunch a model from the Models tab to preload it for VSCode.",
                font=ctk.CTkFont(size=14), text_color=self.TEXT_DIM,
                justify="center",
            ).pack(pady=40)
            return

        # Update stats badge
        total_vram = sum(m.vram_size or 0 for m in status.running_models)
        vram_str = format_bytes(total_vram) if total_vram else "0 B"
        count = len(status.running_models)
        self._stats_badge.configure(
            text=f"⚡ {count} active · {vram_str} VRAM in use"
        )

        # Context window info banner
        info_card = ctk.CTkFrame(self._scroll, fg_color="#1e293b", corner_radius=8)
        info_card.pack(fill="x", padx=4, pady=(0, 10))
        ctk.CTkLabel(
            info_card,
            text="💡 The Active Context Window is the KV memory allocated in VRAM for this LLM. VSCode extensions (Continue, Cline) will utilize this exact window.",
            font=ctk.CTkFont(size=11), text_color=self.BLUE,
        ).pack(padx=14, pady=8, anchor="w")

        # Unified single table container for guaranteed pixel-aligned columns
        table = ctk.CTkFrame(
            self._scroll, fg_color=self.CARD_BG, corner_radius=10,
            border_width=1, border_color=self.BORDER,
        )
        table.pack(fill="x", padx=4, pady=(0, 10))

        table.grid_columnconfigure(0, weight=3, minsize=200)
        table.grid_columnconfigure(1, weight=3, minsize=200)
        table.grid_columnconfigure(2, weight=1, minsize=110)
        table.grid_columnconfigure(3, weight=1, minsize=100)
        table.grid_columnconfigure(4, weight=0, minsize=130)

        # 1. Header Row
        hdr_bg = ctk.CTkFrame(table, fg_color="#1e293b", corner_radius=0, height=38)
        hdr_bg.grid(row=0, column=0, columnspan=5, sticky="nsew")

        headers = ["Model / Nickname", "Active Context Window", "VRAM Usage", "Processor", "Actions"]
        for col, text in enumerate(headers):
            ctk.CTkLabel(
                table, text=text, font=ctk.CTkFont(size=12, weight="bold"),
                text_color=self.TEXT_DIM, anchor="w",
            ).grid(row=0, column=col, padx=16, pady=9, sticky="w")

        # 2. Model Rows
        for row_idx, rm in enumerate(status.running_models, start=1):
            self._render_table_row(table, row_idx, rm)

    def _render_table_row(self, table: ctk.CTkFrame, row_idx: int, model: LocalModel) -> None:
        # Subtle horizontal divider before each row (except first)
        if row_idx > 1:
            sep = ctk.CTkFrame(table, height=1, fg_color=self.BORDER)
            sep.grid(row=row_idx * 2 - 2, column=0, columnspan=5, sticky="ew", padx=8)

        grid_row = row_idx * 2 - 1

        # Col 0: Avatar + Model / Nickname
        m_col = ctk.CTkFrame(table, fg_color="transparent")
        m_col.grid(row=grid_row, column=0, padx=16, pady=12, sticky="w")

        icon_sym, icon_bg, icon_fg = _get_model_icon(model)
        av = ctk.CTkFrame(m_col, width=32, height=32, fg_color=icon_bg, corner_radius=6)
        av.pack(side="left", padx=(0, 10))
        av.pack_propagate(False)

        icon_lbl = ctk.CTkLabel(
            av, text=icon_sym, font=ctk.CTkFont(size=16),
            width=32, height=32, anchor="center", text_color=icon_fg,
        )
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        info_box = ctk.CTkFrame(m_col, fg_color="transparent")
        info_box.pack(side="left")

        if model.nickname:
            ctk.CTkLabel(
                info_box, text=model.nickname,
                font=ctk.CTkFont(size=13, weight="bold"), text_color=self.TEXT, anchor="w",
            ).pack(anchor="w")
            ctk.CTkLabel(
                info_box, text=model.name,
                font=ctk.CTkFont(size=10), text_color=self.TEXT_DIM, anchor="w",
            ).pack(anchor="w")
        else:
            ctk.CTkLabel(
                info_box, text=model.name,
                font=ctk.CTkFont(size=13, weight="bold"), text_color=self.TEXT, anchor="w",
            ).pack(anchor="w")

        # Col 1: Active Context Window (tokens + capacity bar)
        ctx_col = ctk.CTkFrame(table, fg_color="transparent")
        ctx_col.grid(row=grid_row, column=1, padx=16, pady=12, sticky="w")

        if model.active_context_length:
            ctx_val = model.active_context_length
            ctx_k = ctx_val // 1024 if ctx_val >= 1024 else ctx_val
            ctx_str = f"⚡ {ctx_val:,} tokens ({ctx_k}k)"
            ctk.CTkLabel(
                ctx_col, text=ctx_str,
                font=ctk.CTkFont(size=13, weight="bold"), text_color=self.BLUE, anchor="w",
            ).pack(anchor="w")

            if model.max_context_length:
                max_k = model.max_context_length // 1024
                pct = int((ctx_val / model.max_context_length) * 100)
                sub_txt = f"{pct}% of {max_k}k architecture capacity"
                ctk.CTkLabel(
                    ctx_col, text=sub_txt,
                    font=ctk.CTkFont(size=10), text_color=self.TEXT_DIM, anchor="w",
                ).pack(anchor="w")
        else:
            ctk.CTkLabel(
                ctx_col, text="Default context (2,048 tokens)",
                font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM, anchor="w",
            ).pack(anchor="w")

        # Col 2: VRAM
        vram = format_bytes(model.vram_size) if model.vram_size else "N/A"
        ctk.CTkLabel(
            table, text=vram,
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.TEXT, anchor="w",
        ).grid(row=grid_row, column=2, padx=16, pady=12, sticky="w")

        # Col 3: Processor
        ctk.CTkLabel(
            table, text=model.processor or "—",
            font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM, anchor="w",
        ).grid(row=grid_row, column=3, padx=16, pady=12, sticky="w")

        # Col 4: Action buttons (Chat & Stop)
        act_box = ctk.CTkFrame(table, fg_color="transparent")
        act_box.grid(row=grid_row, column=4, padx=16, pady=12, sticky="e")

        ctk.CTkButton(
            act_box, text="💬 Chat", width=68, height=28,
            corner_radius=6, font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=self.BLUE, hover_color="#2563eb",
            command=lambda n=model.name: self._open_chat(n),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            act_box, text="Stop", width=56, height=28,
            corner_radius=6, font=ctk.CTkFont(size=11),
            fg_color="#334155", hover_color=self.YELLOW,
            command=lambda n=model.name: self._stop_model(n),
        ).pack(side="left")

    def _open_chat(self, name: str) -> None:
        self._app.navigate("Chat")
        chat_view = self._app._views.get("Chat")
        if chat_view and hasattr(chat_view, "select_model"):
            chat_view.select_model(name)

    def _stop_model(self, name: str) -> None:
        def _stop():
            self._app.model_manager.stop_model(name)

        def _on_done(_):
            self.after(0, lambda: self._app.refresh_status())

        run_in_thread(_stop, on_success=_on_done)

    def _stop_all(self) -> None:
        status = self._app.monitor.last_status
        if not status or not status.running_models:
            return
        for rm in status.running_models:
            self._stop_model(rm.name)
