"""Running models view — live monitor of models loaded in memory with context, VRAM, and expiry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel, ServerStatus
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import format_bytes, format_ctx_short, format_time_until
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.model_card import _get_model_icon

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class RunningView(ctk.CTkFrame):
    """Live view of models currently loaded in memory with context window & expiry tracking."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    GREEN = theme.GREEN
    YELLOW = theme.AMBER
    RED = theme.RED
    BLUE = theme.BLUE

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._last_signature: Any = None
        self._stopping_models: set[str] = set()
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        top.grid_columnconfigure(0, weight=1)

        title_frame = ctk.CTkFrame(top, fg_color="transparent")
        title_frame.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_frame,
            text="  Running Models",
            image=icons.get_icon("running", size=22, tone="green"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        self._stats_badge = ctk.CTkLabel(
            title_frame,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.GREEN,
        )
        self._stats_badge.pack(side="left", padx=(16, 0))

        btn_row = ctk.CTkFrame(top, fg_color="transparent")
        btn_row.grid(row=0, column=1, sticky="e")

        ctk.CTkButton(
            btn_row,
            text="Refresh",
            image=icons.get_icon("refresh", size=16, tone="default"),
            compound="left",
            width=100,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._app.refresh_status,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="Stop All",
            image=icons.get_icon("stop", size=16, tone="on_accent"),
            compound="left",
            width=108,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
            text_color="#ffffff",
            command=self._stop_all,
        ).pack(side="left")

        # Inline error banner
        self._err_banner = ctk.CTkFrame(self, fg_color=theme.SURFACE, corner_radius=8, border_width=1, border_color=self.RED)
        self._err_lbl = ctk.CTkLabel(self._err_banner, text="", font=theme.font(theme.FONT_CAPTION), text_color=self.RED)
        self._err_lbl.pack(side="left", padx=12, pady=6)
        ctk.CTkButton(
            self._err_banner,
            text="Dismiss",
            width=70,
            height=24,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda: self._err_banner.grid_forget(),
        ).pack(side="right", padx=8, pady=6)

        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._scroll.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self._scroll.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self._scroll,
            text="No models currently loaded in memory",
            font=theme.font(theme.FONT_BODY_LG),
            text_color=self.TEXT_DIM,
        ).pack(pady=40)

    def _compute_signature(self, status: ServerStatus) -> tuple:
        rm_sig = tuple(
            (
                rm.name,
                rm.nickname,
                rm.active_context_length,
                rm.max_context_length,
                rm.vram_size,
                rm.ram_size,
                rm.processor,
                format_time_until(rm.expires_at),
                config.get_model_config(rm.name).get("think"),
                rm.name in self._stopping_models,
            )
            for rm in status.running_models
        )
        gpu_sig = tuple((g.name, g.vram_used_mb, g.vram_total_mb) for g in (status.gpu_info or []))
        return (status.is_online, rm_sig, gpu_sig)

    def update_status(self, status: ServerStatus) -> None:
        """Called by the app when StatusMonitor fires; only redraws when state changes."""
        active_names = {rm.name for rm in status.running_models}
        self._stopping_models.intersection_update(active_names)

        sig = self._compute_signature(status)
        if sig == self._last_signature:
            return
        self._last_signature = sig

        for w in self._scroll.winfo_children():
            w.destroy()

        if not status.is_online:
            self._stats_badge.configure(text="")
            ctk.CTkLabel(
                self._scroll,
                text="● Ollama server is offline",
                font=theme.font(theme.FONT_BODY_LG),
                text_color=self.RED,
            ).pack(pady=40)
            return

        # GPU Telemetry Banner (if available)
        if status.gpu_info:
            for gpu in status.gpu_info[:2]:
                gpu_card = ctk.CTkFrame(self._scroll, fg_color=theme.SURFACE, corner_radius=8)
                gpu_card.pack(fill="x", padx=4, pady=(0, 8))
                used_gb = gpu.vram_used_mb / 1024.0
                tot_gb = gpu.vram_total_mb / 1024.0
                ctk.CTkLabel(
                    gpu_card,
                    text=f"{gpu.name} — {used_gb:.1f} / {tot_gb:.1f} GB VRAM used ({gpu.usage_percent:.0f}%)",
                    font=theme.font(theme.FONT_CAPTION, "bold"),
                    text_color=self.TEXT,
                ).pack(anchor="w", padx=14, pady=(8, 4))
                bar = ctk.CTkProgressBar(
                    gpu_card,
                    height=10,
                    corner_radius=5,
                    progress_color=self.YELLOW if gpu.usage_percent > 88 else self.BLUE,
                    fg_color=theme.BORDER_STRONG,
                )
                bar.pack(fill="x", padx=14, pady=(0, 10))
                bar.set(gpu.usage_percent / 100.0)

        if not status.running_models:
            self._stats_badge.configure(text="0 models loaded")
            ctk.CTkLabel(
                self._scroll,
                text="No models currently loaded in memory.\nLaunch a model from the Models tab to preload it for VSCode.",
                font=theme.font(theme.FONT_BODY_LG),
                text_color=self.TEXT_DIM,
                justify="center",
            ).pack(pady=40)
            return

        total_vram = sum(m.vram_size or 0 for m in status.running_models)
        total_ram = sum(m.ram_size or 0 for m in status.running_models)
        count = len(status.running_models)
        if total_ram > 0:
            if total_vram > 0:
                self._stats_badge.configure(
                    text=f"{count} active · {format_bytes(total_vram)} VRAM + {format_bytes(total_ram)} RAM"
                )
            else:
                self._stats_badge.configure(
                    text=f"{count} active · {format_bytes(total_ram)} RAM"
                )
        else:
            vram_str = format_bytes(total_vram) if total_vram else "0 B"
            self._stats_badge.configure(text=f"{count} active · {vram_str} VRAM in use")

        info_card = ctk.CTkFrame(self._scroll, fg_color=theme.SURFACE, corner_radius=8)
        info_card.pack(fill="x", padx=4, pady=(0, 10))
        ctk.CTkLabel(
            info_card,
            text="  The Active Context Window is the KV memory allocated in VRAM for this LLM. VSCode extensions (Continue, Cline) will utilize this exact window.",
            image=icons.get_icon("running", size=16, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.BLUE,
            wraplength=760,
            justify="left",
        ).pack(padx=14, pady=8, anchor="w")

        # Unified single table container for guaranteed pixel-aligned columns
        table = ctk.CTkFrame(
            self._scroll,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        table.pack(fill="x", padx=4, pady=(0, 10))

        table.grid_columnconfigure(0, weight=3, minsize=200)
        table.grid_columnconfigure(1, weight=3, minsize=190)
        table.grid_columnconfigure(2, weight=1, minsize=130)
        table.grid_columnconfigure(3, weight=1, minsize=110)
        table.grid_columnconfigure(4, weight=1, minsize=85)
        table.grid_columnconfigure(5, weight=0, minsize=165)

        hdr_bg = ctk.CTkFrame(table, fg_color=theme.SURFACE, corner_radius=0, height=38)
        hdr_bg.grid(row=0, column=0, columnspan=6, sticky="nsew")

        headers = ["Model / Nickname", "Active Context Window", "Memory", "Processor", "Expires", "Actions"]
        for col, text in enumerate(headers):
            ctk.CTkLabel(
                table,
                text=text,
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=self.TEXT_DIM,
                anchor="w",
            ).grid(row=0, column=col, padx=14, pady=9, sticky="w")

        for row_idx, rm in enumerate(status.running_models, start=1):
            self._render_table_row(table, row_idx, rm)

    def _render_table_row(self, table: ctk.CTkFrame, row_idx: int, model: LocalModel) -> None:
        if row_idx > 1:
            sep = ctk.CTkFrame(table, height=1, fg_color=self.BORDER)
            sep.grid(row=row_idx * 2 - 2, column=0, columnspan=6, sticky="ew", padx=8)

        grid_row = row_idx * 2 - 1

        # Col 0: Avatar + Model / Nickname + Effort Pill
        m_col = ctk.CTkFrame(table, fg_color="transparent")
        m_col.grid(row=grid_row, column=0, padx=14, pady=12, sticky="w")

        icon_sym, icon_bg, icon_fg = _get_model_icon(model)
        av = ctk.CTkFrame(m_col, width=32, height=32, fg_color=icon_bg, corner_radius=6)
        av.pack(side="left", padx=(0, 10))
        av.pack_propagate(False)

        icon_lbl = ctk.CTkLabel(
            av,
            text=icon_sym,
            font=theme.font(16),
            width=32,
            height=32,
            anchor="center",
            text_color=icon_fg,
        )
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        info_box = ctk.CTkFrame(m_col, fg_color="transparent")
        info_box.pack(side="left")

        if model.nickname:
            ctk.CTkLabel(
                info_box,
                text=model.nickname,
                font=theme.font(theme.FONT_BODY, "bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(anchor="w")
            ctk.CTkLabel(
                info_box,
                text=model.name,
                font=theme.font(theme.FONT_MICRO),
                text_color=self.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")
        else:
            ctk.CTkLabel(
                info_box,
                text=model.name,
                font=theme.font(theme.FONT_BODY, "bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(anchor="w")

        think_val = config.get_model_config(model.name).get("think")
        if think_val is not None and think_val != "":
            eff_txt = ("On" if think_val else "Off") if isinstance(think_val, bool) else str(think_val).capitalize()
            ctk.CTkLabel(
                info_box,
                text=f"Default Effort: {eff_txt}",
                font=theme.font(theme.FONT_MICRO),
                text_color=self.YELLOW,
                anchor="w",
            ).pack(anchor="w")

        # Col 1: Active Context Window
        ctx_col = ctk.CTkFrame(table, fg_color="transparent")
        ctx_col.grid(row=grid_row, column=1, padx=14, pady=12, sticky="w")

        if model.active_context_length:
            ctx_val = model.active_context_length
            ctx_k = format_ctx_short(ctx_val)
            ctk.CTkLabel(
                ctx_col,
                text=f"{ctx_val:,} tokens ({ctx_k})",
                font=theme.font(theme.FONT_BODY, "bold"),
                text_color=self.BLUE,
                anchor="w",
            ).pack(anchor="w")

            if model.max_context_length:
                max_k = format_ctx_short(model.max_context_length)
                pct = int((ctx_val / model.max_context_length) * 100)
                ctk.CTkLabel(
                    ctx_col,
                    text=f"{pct}% of {max_k} architecture capacity",
                    font=theme.font(theme.FONT_MICRO),
                    text_color=self.TEXT_DIM,
                    anchor="w",
                ).pack(anchor="w")
        else:
            ctk.CTkLabel(
                ctx_col,
                text="Default context (2,048 tokens)",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")

        # Col 2: Memory (VRAM + optional RAM spill)
        mem_col = ctk.CTkFrame(table, fg_color="transparent")
        mem_col.grid(row=grid_row, column=2, padx=14, pady=12, sticky="w")

        has_vram = bool(model.vram_size and model.vram_size > 0)
        has_ram = bool(model.ram_size and model.ram_size > 0)
        if has_vram and has_ram:
            ctk.CTkLabel(
                mem_col,
                text=f"{format_bytes(model.vram_size)} VRAM",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(anchor="w")
            ctk.CTkLabel(
                mem_col,
                text=f"+ {format_bytes(model.ram_size)} RAM",
                font=theme.font(theme.FONT_MICRO),
                text_color=self.YELLOW,
                anchor="w",
            ).pack(anchor="w")
        elif has_vram:
            ctk.CTkLabel(
                mem_col,
                text=f"{format_bytes(model.vram_size)} VRAM",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(anchor="w")
        elif has_ram:
            ctk.CTkLabel(
                mem_col,
                text=f"{format_bytes(model.ram_size)} RAM",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=self.YELLOW,
                anchor="w",
            ).pack(anchor="w")
        else:
            ctk.CTkLabel(
                mem_col,
                text="N/A",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=self.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")

        # Col 3: Processor
        ctk.CTkLabel(
            table,
            text=model.processor or "—",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).grid(row=grid_row, column=3, padx=14, pady=12, sticky="w")

        # Col 4: Expires
        exp_txt = format_time_until(model.expires_at)
        ctk.CTkLabel(
            table,
            text=exp_txt,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.GREEN if exp_txt == "Indefinite" else self.TEXT_DIM,
            anchor="w",
        ).grid(row=grid_row, column=4, padx=14, pady=12, sticky="w")

        # Col 5: Action buttons
        act_box = ctk.CTkFrame(table, fg_color="transparent")
        act_box.grid(row=grid_row, column=5, padx=14, pady=12, sticky="e")

        ctk.CTkButton(
            act_box,
            text="Chat",
            image=icons.get_icon("chat", size=16, tone="on_accent"),
            compound="left",
            width=82,
            height=32,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=lambda n=model.name: self._open_chat(n),
        ).pack(side="left", padx=(0, 6))

        is_stopping = model.name in self._stopping_models
        stop_btn = ctk.CTkButton(
            act_box,
            text="..." if is_stopping else "Stop",
            image=None if is_stopping else icons.get_icon("stop", size=16, tone="on_accent"),
            compound="left",
            width=76,
            height=32,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
            text_color="#ffffff",
            state="disabled" if is_stopping else "normal",
        )
        stop_btn.configure(command=lambda n=model.name, b=stop_btn: self._stop_model(n, b))
        stop_btn.pack(side="left")

    def _open_chat(self, name: str) -> None:
        self._app.navigate("Chat")
        chat_view = self._app._views.get("Chat")
        if chat_view and hasattr(chat_view, "select_model"):
            chat_view.select_model(name)

    def _stop_model(self, name: str, btn: ctk.CTkButton | None = None) -> None:
        self._stopping_models.add(name)
        if btn is not None and btn.winfo_exists():
            btn.configure(state="disabled", text="...", image=None)

        def _stop():
            self._app.model_manager.stop_model(name)

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._app.refresh_status())

        def _on_error(exc):
            self._stopping_models.discard(name)
            if self.winfo_exists():
                self.after(0, lambda: self._show_error(f"Failed to stop {name}: {exc}"))

        run_in_thread(_stop, on_success=_on_done, on_error=_on_error)

    def _show_error(self, msg: str) -> None:
        self._err_lbl.configure(text=msg)
        self._err_banner.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 8))
        self._last_signature = None

    def _stop_all(self) -> None:
        status = self._app.monitor.last_status
        if not status or not status.running_models:
            return
        for rm in status.running_models:
            self._stop_model(rm.name)
