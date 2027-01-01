"""Dashboard view — landing page with server status, GPU telemetry, profiles, and quick actions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import ServerStatus
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import format_bytes, format_ctx_short
from ollama_gui.utils.threading_utils import run_in_thread

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class DashboardView(ctk.CTkFrame):
    """Birds-eye overview: server health, model counts, VRAM usage, and workspace profiles."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    GREEN = theme.GREEN
    RED = theme.RED
    BLUE = theme.BLUE
    AMBER = theme.AMBER

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._last_signature: Any = None
        self._last_status: ServerStatus | None = None
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(24, 16))

        ctk.CTkLabel(
            header_frame,
            text="  Dashboard",
            image=icons.get_icon("dashboard", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(side="left")

        ctk.CTkButton(
            header_frame,
            text="Refresh Status",
            image=icons.get_icon("refresh", size=16, tone="default"),
            compound="left",
            width=140,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.refresh_status(),
        ).pack(side="right")

        self._server_card = self._create_card(self, row=1, col=0)
        self._models_card = self._create_card(self, row=1, col=1)
        self._running_card = self._create_card(self, row=2, col=0)
        self._actions_card = self._create_card(self, row=2, col=1)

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

    def _card_title(self, card: ctk.CTkFrame, title: str, icon_name: str, tone: str = "blue") -> None:
        ctk.CTkLabel(
            card,
            text=f"  {title}",
            image=icons.get_icon(icon_name, size=18, tone=tone),
            compound="left",
            font=theme.font(theme.FONT_SUBHEAD, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(18, 6))

    def _populate_offline(self) -> None:
        self._clear_card(self._server_card)
        self._card_title(self._server_card, "Server Status", "remote", "blue")
        ctk.CTkLabel(
            self._server_card,
            text="●  Offline",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.RED,
        ).pack(anchor="w", padx=20, pady=(0, 4))
        ctk.CTkLabel(
            self._server_card,
            text=f"Target: {config.get('server_url')}\nMake sure Ollama is running (`ollama serve`).",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            wraplength=460,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 18))

        self._clear_card(self._models_card)
        self._card_title(self._models_card, "Installed Models", "models", "blue")
        ctk.CTkLabel(
            self._models_card,
            text="—",
            font=theme.font(theme.FONT_BODY_LG),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 18))

        self._clear_card(self._running_card)
        self._card_title(self._running_card, "Memory & Running Models", "running", "green")
        ctk.CTkLabel(
            self._running_card,
            text="No models loaded in memory",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            wraplength=460,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 18))

    def _populate_quick_actions(self) -> None:
        self._clear_card(self._actions_card)
        self._card_title(self._actions_card, "Quick Actions & Profiles", "automations", "amber")

        ctk.CTkButton(
            self._actions_card,
            text="Manage Models (Launch & Nicknames)",
            image=icons.get_icon("models", size=18, tone="on_accent"),
            compound="left",
            height=36,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=lambda: self._app.navigate("Models"),
        ).pack(fill="x", padx=20, pady=3)

        ctk.CTkButton(
            self._actions_card,
            text="Create Custom Model Variant",
            image=icons.get_icon("variant", size=18, tone="default"),
            compound="left",
            height=36,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.open_create_model_dialog(),
        ).pack(fill="x", padx=20, pady=3)

        row_btns = ctk.CTkFrame(self._actions_card, fg_color="transparent")
        row_btns.pack(fill="x", padx=20, pady=3)
        row_btns.grid_columnconfigure(0, weight=1)
        row_btns.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            row_btns,
            text="Test in Chat",
            image=icons.get_icon("chat", size=18, tone="default"),
            compound="left",
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.navigate("Chat"),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            row_btns,
            text="A/B Benchmark",
            image=icons.get_icon("benchmark", size=18, tone="default"),
            compound="left",
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.navigate("Benchmark"),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Workspace Profiles section
        ctk.CTkFrame(self._actions_card, height=1, fg_color=self.BORDER).pack(fill="x", padx=20, pady=(10, 8))

        prof_hdr = ctk.CTkFrame(self._actions_card, fg_color="transparent")
        prof_hdr.pack(fill="x", padx=20, pady=(0, 6))

        ctk.CTkLabel(
            prof_hdr,
            text="Workspace Profiles",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        ctk.CTkButton(
            prof_hdr,
            text="Manage...",
            width=86,
            height=26,
            corner_radius=6,
            font=theme.font(theme.FONT_MICRO),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._open_profiles_dialog,
        ).pack(side="right")

        profiles = config.get_profiles()
        self._profile_status_lbl = ctk.CTkLabel(
            self._actions_card,
            text="",
            font=theme.font(theme.FONT_MICRO),
            text_color=self.GREEN,
        )
        if not profiles:
            ctk.CTkLabel(
                self._actions_card,
                text="No profiles yet. Save model + num_ctx combos for one-click preload.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 14))
        else:
            p_row = ctk.CTkFrame(self._actions_card, fg_color="transparent")
            p_row.pack(fill="x", padx=20, pady=(0, 4))
            for pname in list(profiles.keys())[:4]:
                ctk.CTkButton(
                    p_row,
                    text=pname,
                    image=icons.get_icon("play", size=14, tone="on_accent"),
                    compound="left",
                    height=30,
                    corner_radius=6,
                    font=theme.font(theme.FONT_CAPTION, "bold"),
                    fg_color=theme.GREEN_BTN,
                    hover_color=theme.GREEN_BTN_HOVER,
                    text_color="#ffffff",
                    command=lambda n=pname: self._activate_profile(n),
                ).pack(side="left", padx=(0, 6), pady=2)
            self._profile_status_lbl.pack(anchor="w", padx=20, pady=(0, 10))

    def refresh_profiles(self) -> None:
        """Rebuild the Quick Actions & Profiles card."""
        self._last_signature = None
        self._populate_quick_actions()

    def _open_profiles_dialog(self) -> None:
        from ollama_gui.views.components.profile_dialog import ProfileDialog

        models = self._last_status.all_models if self._last_status else []
        ProfileDialog(
            self,
            manager=self._app.model_manager,
            available_models=models,
            on_profiles_changed=self.refresh_profiles,
            on_activated=lambda _: self._app.refresh_status(),
        )

    def _activate_profile(self, name: str) -> None:
        if hasattr(self, "_profile_status_lbl") and self._profile_status_lbl.winfo_exists():
            self._profile_status_lbl.configure(text=f"Loading profile '{name}'...", text_color=self.BLUE)

        def _work():
            self._app.model_manager.apply_profile(name)

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._on_profile_done(name))

        def _err(exc):
            if self.winfo_exists():
                self.after(
                    0,
                    lambda: hasattr(self, "_profile_status_lbl")
                    and self._profile_status_lbl.winfo_exists()
                    and self._profile_status_lbl.configure(text=f"Error: {exc}", text_color=self.RED),
                )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _on_profile_done(self, name: str) -> None:
        if hasattr(self, "_profile_status_lbl") and self._profile_status_lbl.winfo_exists():
            self._profile_status_lbl.configure(text=f"Profile '{name}' loaded!", text_color=self.GREEN)
        self._app.refresh_status()

    def _compute_signature(self, status: ServerStatus) -> tuple:
        running_sig = tuple(
            (rm.name, rm.nickname, rm.active_context_length, rm.vram_size, rm.processor)
            for rm in status.running_models
        )
        gpu_sig = tuple((g.name, g.vram_used_mb, g.vram_total_mb) for g in (status.gpu_info or []))
        prof_sig = tuple(sorted(config.get_profiles().keys()))
        return (
            status.is_online,
            status.version,
            status.model_count,
            status.total_disk_usage,
            config.get("server_url"),
            running_sig,
            gpu_sig,
            prof_sig,
        )

    def update_status(self, status: ServerStatus) -> None:
        """Called by the app whenever StatusMonitor fires; skips redraw when unchanged."""
        self._last_status = status
        sig = self._compute_signature(status)
        if sig == self._last_signature:
            return
        self._last_signature = sig

        # --- 1. Server Card ---
        self._clear_card(self._server_card)
        self._card_title(self._server_card, "Server Status", "remote", "blue")

        if status.is_online:
            row_on = ctk.CTkFrame(self._server_card, fg_color="transparent")
            row_on.pack(fill="x", padx=20, pady=(0, 4))

            ctk.CTkLabel(
                row_on,
                text="●  Online",
                font=theme.font(theme.FONT_SUBHEAD, "bold"),
                text_color=self.GREEN,
            ).pack(side="left")

            ver = f"v{status.version}" if status.version else ""
            if ver:
                ctk.CTkLabel(
                    row_on,
                    text=f"({ver})",
                    font=theme.font(theme.FONT_CAPTION),
                    text_color=self.TEXT_DIM,
                ).pack(side="left", padx=8)

            ctk.CTkLabel(
                self._server_card,
                text=f"Endpoint: {config.get('server_url')}\nReady for local, VSCode, and CLI requests.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))
        else:
            ctk.CTkLabel(
                self._server_card,
                text="●  Offline",
                font=theme.font(theme.FONT_BODY_LG, "bold"),
                text_color=self.RED,
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._server_card,
                text=f"Target: {config.get('server_url')}\nServer unreachable. Start Ollama with `ollama serve`.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))

        # --- 2. Models Summary Card ---
        self._clear_card(self._models_card)
        self._card_title(self._models_card, "Installed Models", "models", "blue")

        if status.is_online:
            count_text = f"{status.model_count} model{'s' if status.model_count != 1 else ''} available"
            ctk.CTkLabel(
                self._models_card,
                text=count_text,
                font=theme.font(18, "bold"),
                text_color=self.TEXT,
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._models_card,
                text=f"Total disk storage: {status.total_disk_usage}",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))
        else:
            ctk.CTkLabel(
                self._models_card,
                text="—",
                font=theme.font(theme.FONT_BODY_LG),
                text_color=self.TEXT_DIM,
            ).pack(anchor="w", padx=20, pady=(0, 18))

        # --- 3. Running Models & Memory Card ---
        self._clear_card(self._running_card)
        self._card_title(self._running_card, "Memory & Running Models", "running", "green")

        # Optional Live GPU VRAM telemetry bar
        if status.gpu_info:
            for gpu in status.gpu_info[:2]:
                gpu_box = ctk.CTkFrame(self._running_card, fg_color=theme.SURFACE, corner_radius=6)
                gpu_box.pack(fill="x", padx=20, pady=(0, 6))
                used_gb = gpu.vram_used_mb / 1024.0
                tot_gb = gpu.vram_total_mb / 1024.0
                ctk.CTkLabel(
                    gpu_box,
                    text=f"{gpu.name}: {used_gb:.1f} / {tot_gb:.1f} GB ({gpu.usage_percent:.0f}%)",
                    font=theme.font(theme.FONT_MICRO, "bold"),
                    text_color=self.TEXT,
                ).pack(anchor="w", padx=10, pady=(6, 2))
                bar = ctk.CTkProgressBar(
                    gpu_box,
                    height=8,
                    corner_radius=4,
                    progress_color=self.AMBER if gpu.usage_percent > 88 else self.BLUE,
                    fg_color=theme.BORDER_STRONG,
                )
                bar.pack(fill="x", padx=10, pady=(0, 6))
                bar.set(gpu.usage_percent / 100.0)

        if status.is_online and status.running_models:
            total_vram = sum(rm.vram_size or 0 for rm in status.running_models)
            vram_txt = format_bytes(total_vram) if total_vram else "N/A"
            ctk.CTkLabel(
                self._running_card,
                text=f"{len(status.running_models)} loaded  ·  {vram_txt} VRAM",
                font=theme.font(theme.FONT_BODY, "bold"),
                text_color=self.GREEN,
            ).pack(anchor="w", padx=20, pady=(0, 6))

            for rm in status.running_models[:3]:
                row = ctk.CTkFrame(self._running_card, fg_color=theme.SURFACE, corner_radius=6)
                row.pack(fill="x", padx=20, pady=2)

                disp_name = rm.nickname or rm.name
                ctx_info = ""
                if rm.active_context_length:
                    ctx_k = format_ctx_short(rm.active_context_length)
                    ctx_info = f" · {ctx_k} ctx"

                ctk.CTkLabel(
                    row,
                    text=f"  {disp_name}{ctx_info}",
                    image=icons.get_icon("running", size=14, tone="green"),
                    compound="left",
                    font=theme.font(theme.FONT_CAPTION, "bold"),
                    text_color=self.TEXT,
                ).pack(side="left", padx=8, pady=4)

                ctk.CTkButton(
                    row,
                    text="Stop",
                    image=icons.get_icon("stop", size=14, tone="default"),
                    compound="left",
                    width=70,
                    height=28,
                    corner_radius=6,
                    font=theme.font(theme.FONT_CAPTION),
                    fg_color=theme.SURFACE_HOVER,
                    hover_color=theme.RED_BTN,
                    text_color=self.TEXT,
                    command=lambda n=rm.name: self._stop_model(n),
                ).pack(side="right", padx=6, pady=4)

            if len(status.running_models) > 3:
                extra = len(status.running_models) - 3
                ctk.CTkButton(
                    self._running_card,
                    text=f"+{extra} more → View all",
                    height=26,
                    fg_color="transparent",
                    hover_color=theme.SURFACE,
                    text_color=self.BLUE,
                    font=theme.font(theme.FONT_CAPTION, "bold"),
                    anchor="w",
                    command=lambda: self._app.navigate("Running"),
                ).pack(anchor="w", padx=16, pady=(4, 12))
            else:
                ctk.CTkLabel(self._running_card, text="", height=6).pack()
        else:
            ctk.CTkLabel(
                self._running_card,
                text="No models currently loaded in memory",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 4))
            ctk.CTkLabel(
                self._running_card,
                text="Tip: Launch a model from Models or activate a Profile to preload it for VSCode.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.BLUE,
                wraplength=460,
                justify="left",
            ).pack(anchor="w", padx=20, pady=(0, 18))

    def _stop_model(self, name: str) -> None:
        def _stop():
            self._app.model_manager.stop_model(name)

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, self._app.refresh_status)

        run_in_thread(_stop, on_success=_on_done)
