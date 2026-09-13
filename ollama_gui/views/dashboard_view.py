"""Dashboard view — landing page with server status, model summary, and quick actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.models.data_models import ServerStatus
from ollama_gui.utils import config
from ollama_gui.utils.formatting import format_bytes
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.model_card import _get_model_icon

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class DashboardView(ctk.CTkFrame):
    """Birds-eye overview: server health, model counts, VRAM usage, and active models."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    GREEN = "#10b981"
    RED = "#ef4444"
    BLUE = "#3b82f6"
    AMBER = "#f59e0b"

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # Header
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(24, 16))

        ctk.CTkLabel(
            header_frame,
            text="Dashboard",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(side="left")

        ctk.CTkButton(
            header_frame,
            text="🔄  Refresh Status",
            width=130,
            height=32,
            corner_radius=8,
            font=ctk.CTkFont(size=12),
            fg_color="#1e293b",
            hover_color="#334155",
            command=lambda: self._app.refresh_status(),
        ).pack(side="right")

        # Row 1: Server Status + Models Summary
        self._server_card = self._create_card(self, row=1, col=0)
        self._models_card = self._create_card(self, row=1, col=1)

        # Row 2: Running & Memory + Quick Actions
        self._running_card = self._create_card(self, row=2, col=0)
        self._actions_card = self._create_card(self, row=2, col=1)

        # Default content
        self._populate_offline()
        self._populate_quick_actions()

    def _create_card(self, parent, row: int, col: int) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.grid(row=row, column=col, padx=12, pady=8, sticky="nsew")
        parent.grid_rowconfigure(row, weight=1)
        return card

    def _clear_card(self, card: ctk.CTkFrame) -> None:
        for w in card.winfo_children():
            w.destroy()

    def _populate_offline(self) -> None:
        """Show offline state for server and empty cards."""
        self._clear_card(self._server_card)
        ctk.CTkLabel(
            self._server_card, text="🖥️  Server Status",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 4))
        ctk.CTkLabel(
            self._server_card, text="●  Offline",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=self.RED,
        ).pack(anchor="w", padx=20, pady=(0, 4))
        ctk.CTkLabel(
            self._server_card, text=f"Target: {config.get('server_url')}\nMake sure Ollama is running (`ollama serve`).",
            font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM, wraplength=320,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 18))

        self._clear_card(self._models_card)
        ctk.CTkLabel(
            self._models_card, text="📦  Installed Models",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 4))
        ctk.CTkLabel(
            self._models_card, text="—",
            font=ctk.CTkFont(size=14), text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 18))

        self._clear_card(self._running_card)
        ctk.CTkLabel(
            self._running_card, text="⚡  Memory & Running Models",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 4))
        ctk.CTkLabel(
            self._running_card, text="No models loaded in memory",
            font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 18))

    def _populate_quick_actions(self) -> None:
        self._clear_card(self._actions_card)
        ctk.CTkLabel(
            self._actions_card, text="⚡  Quick Actions",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 12))

        ctk.CTkButton(
            self._actions_card, text="📦  Manage Models (Launch & Nicknames)",
            height=36, corner_radius=8, font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=self.BLUE, hover_color="#2563eb",
            command=lambda: self._app.navigate("Models"),
        ).pack(fill="x", padx=20, pady=4)

        ctk.CTkButton(
            self._actions_card, text="💬  Test Model in Chat",
            height=36, corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=lambda: self._app.navigate("Chat"),
        ).pack(fill="x", padx=20, pady=4)

        ctk.CTkButton(
            self._actions_card, text="⚡  View Memory & Context Usage",
            height=36, corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=lambda: self._app.navigate("Running"),
        ).pack(fill="x", padx=20, pady=(4, 18))

    def update_status(self, status: ServerStatus) -> None:
        """Called by the app whenever the StatusMonitor fires."""
        # --- 1. Server Card ---
        self._clear_card(self._server_card)
        ctk.CTkLabel(
            self._server_card, text="🖥️  Server Status",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 4))

        if status.is_online:
            row_on = ctk.CTkFrame(self._server_card, fg_color="transparent")
            row_on.pack(fill="x", padx=20, pady=(0, 4))

            ctk.CTkLabel(
                row_on, text="●  Online",
                font=ctk.CTkFont(size=15, weight="bold"), text_color=self.GREEN,
            ).pack(side="left")

            ver = f"v{status.version}" if status.version else ""
            if ver:
                ctk.CTkLabel(
                    row_on, text=f"({ver})",
                    font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM,
                ).pack(side="left", padx=8)

            ctk.CTkLabel(
                self._server_card, text=f"Endpoint: {config.get('server_url')}\nReady for local and VSCode requests.",
                font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM, justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))
        else:
            ctk.CTkLabel(
                self._server_card, text="●  Offline",
                font=ctk.CTkFont(size=14, weight="bold"), text_color=self.RED,
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._server_card, text=f"Target: {config.get('server_url')}\nServer unreachable. Start Ollama with `ollama serve`.",
                font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM, wraplength=320,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))

        # --- 2. Models Summary Card ---
        self._clear_card(self._models_card)
        ctk.CTkLabel(
            self._models_card, text="📦  Installed Models",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 4))

        if status.is_online:
            count_text = f"{status.model_count} model{'s' if status.model_count != 1 else ''} available"
            ctk.CTkLabel(
                self._models_card, text=count_text,
                font=ctk.CTkFont(size=18, weight="bold"), text_color=self.TEXT,
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._models_card, text=f"Total disk storage: {status.total_disk_usage}",
                font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM,
            ).pack(anchor="w", padx=20, pady=(0, 18))
        else:
            ctk.CTkLabel(
                self._models_card, text="—",
                font=ctk.CTkFont(size=14), text_color=self.TEXT_DIM,
            ).pack(anchor="w", padx=20, pady=(0, 18))

        # --- 3. Running Models & Memory Card ---
        self._clear_card(self._running_card)
        ctk.CTkLabel(
            self._running_card, text="⚡  Memory & Running Models",
            font=ctk.CTkFont(size=16, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 6))

        if status.is_online and status.running_models:
            total_vram = sum(rm.vram_size or 0 for rm in status.running_models)
            vram_txt = format_bytes(total_vram) if total_vram else "N/A"
            ctk.CTkLabel(
                self._running_card,
                text=f"{len(status.running_models)} loaded  ·  {vram_txt} VRAM",
                font=ctk.CTkFont(size=13, weight="bold"), text_color=self.GREEN,
            ).pack(anchor="w", padx=20, pady=(0, 6))

            # Show list of running models with context window
            for rm in status.running_models[:3]:
                row = ctk.CTkFrame(self._running_card, fg_color="#1e293b", corner_radius=6)
                row.pack(fill="x", padx=20, pady=2)

                disp_name = rm.nickname or rm.name
                ctx_info = ""
                if rm.active_context_length:
                    ctx_k = rm.active_context_length // 1024
                    ctx_info = f" · {ctx_k}k ctx"

                ctk.CTkLabel(
                    row, text=f"⚡ {disp_name}{ctx_info}",
                    font=ctk.CTkFont(size=11, weight="bold"), text_color=self.TEXT,
                ).pack(side="left", padx=8, pady=4)

                ctk.CTkButton(
                    row, text="Stop", width=46, height=22,
                    corner_radius=4, font=ctk.CTkFont(size=10),
                    fg_color="#334155", hover_color=self.RED,
                    command=lambda n=rm.name: self._stop_model(n),
                ).pack(side="right", padx=6, pady=4)

            ctk.CTkLabel(self._running_card, text="", height=4).pack()
        else:
            ctk.CTkLabel(
                self._running_card, text="No models currently loaded in memory",
                font=ctk.CTkFont(size=12), text_color=self.TEXT_DIM,
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._running_card, text="Tip: Launch a model from the Models tab to preload it for VSCode.",
                font=ctk.CTkFont(size=11), text_color=self.BLUE, wraplength=300, justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))

    def _stop_model(self, name: str) -> None:
        def _stop():
            self._app.model_manager.stop_model(name)
        def _on_done(_):
            self.after(0, self._app.refresh_status)
        run_in_thread(_stop, on_success=_on_done)
