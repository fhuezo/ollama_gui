"""Settings view — scrollable configuration panel for server URL, theme, polling, and startup profile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.services.terminal_runner import normalize_permission_mode
from ollama_gui.utils import config, theme

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


_SCALE_PRESETS: dict[str, float] = {
    "90%": 0.90,
    "100%": 1.00,
    "110%": 1.10,
    "125%": 1.25,
    "140%": 1.40,
    "150%": 1.50,
}


class SettingsView(ctk.CTkFrame):
    """Configuration panel persisted to ~/.ollama_gui/config.json."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            self,
            text="Settings",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w", padx=24, pady=(24, 10))

        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._scroll.grid(row=1, column=0, sticky="nsew", padx=24, pady=(0, 12))
        self._scroll.grid_columnconfigure(0, weight=1)

        # --- Server URL ---
        card1 = self._card(row=0)
        ctk.CTkLabel(
            card1,
            text="Ollama Server URL",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card1,
            text="The base URL where Ollama is running",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        self._url_var = ctk.StringVar(value=config.get("server_url"))
        ctk.CTkEntry(
            card1,
            textvariable=self._url_var,
            width=420,
            height=36,
            corner_radius=8,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(0, 16))

        # --- Appearance & Display Scale ---
        card2 = self._card(row=1)
        ctk.CTkLabel(
            card2,
            text="Appearance",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card2,
            text="Switch theme with live preview, or adjust UI scale for high-DPI displays.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        theme_frame = ctk.CTkFrame(card2, fg_color="transparent")
        theme_frame.pack(anchor="w", padx=20, pady=(4, 14))

        self._theme_var = ctk.StringVar(value=config.get("theme"))
        for label in ["dark", "light", "system"]:
            ctk.CTkRadioButton(
                theme_frame,
                text=label.capitalize(),
                variable=self._theme_var,
                value=label,
                font=theme.font(theme.FONT_BODY),
                text_color=self.TEXT,
                fg_color=self.BLUE,
                hover_color=theme.BLUE_HOVER,
                border_color=theme.BORDER_STRONG,
                command=self._on_theme_preview,
            ).pack(side="left", padx=(0, 16))

        ctk.CTkLabel(
            card2,
            text="Display & UI Scale",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(4, 4))

        scale_row = ctk.CTkFrame(card2, fg_color="transparent")
        scale_row.pack(anchor="w", padx=20, pady=(2, 4))

        self._ui_scale_seg = ctk.CTkSegmentedButton(
            scale_row,
            values=list(_SCALE_PRESETS.keys()),
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.SURFACE,
            selected_color=theme.BLUE_BTN,
            selected_hover_color=theme.BLUE_BTN_HOVER,
            unselected_color=theme.SURFACE,
            unselected_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._on_ui_scale_selected,
        )
        self._ui_scale_seg.pack(side="left")

        self._ui_scale_readout = ctk.CTkLabel(
            scale_row,
            text="",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.BLUE,
        )
        self._ui_scale_readout.pack(side="left", padx=(12, 0))
        self.set_ui_scale_display(float(config.get("ui_scale") or 1.0))

        ctk.CTkLabel(
            card2,
            text="Keyboard shortcuts: Ctrl+= / Ctrl+- / Ctrl+0",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(2, 16))

        # --- Refresh Interval ---
        card3 = self._card(row=2)
        ctk.CTkLabel(
            card3,
            text="Status Refresh Interval",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))

        slider_frame = ctk.CTkFrame(card3, fg_color="transparent")
        slider_frame.pack(fill="x", padx=20, pady=(4, 16))

        self._interval_label = ctk.CTkLabel(
            slider_frame,
            text=f"{config.get('refresh_interval')}s",
            font=ctk.CTkFont(size=13),
            text_color=self.TEXT,
            width=40,
        )
        self._interval_label.pack(side="right", padx=(8, 0))

        self._interval_slider = ctk.CTkSlider(
            slider_frame,
            from_=1,
            to=30,
            number_of_steps=29,
            progress_color=self.BLUE,
            button_color=self.BLUE,
            button_hover_color=theme.BLUE_HOVER,
            fg_color=theme.BORDER_STRONG,
            command=self._on_slider,
        )
        self._interval_slider.set(config.get("refresh_interval"))
        self._interval_slider.pack(fill="x", expand=True)

        # --- Connection Timeout ---
        card4 = self._card(row=3)
        ctk.CTkLabel(
            card4,
            text="Connection Timeout",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))

        self._timeout_var = ctk.StringVar(value=str(config.get("connect_timeout")))
        timeout_frame = ctk.CTkFrame(card4, fg_color="transparent")
        timeout_frame.pack(anchor="w", padx=20, pady=(4, 16))
        ctk.CTkEntry(
            timeout_frame,
            textvariable=self._timeout_var,
            width=80,
            height=36,
            corner_radius=8,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=self.TEXT,
        ).pack(side="left")
        ctk.CTkLabel(
            timeout_frame,
            text="seconds",
            font=ctk.CTkFont(size=12),
            text_color=self.TEXT_DIM,
        ).pack(side="left", padx=8)

        # --- Startup Auto-Preload Profile ---
        card5 = self._card(row=4)
        ctk.CTkLabel(
            card5,
            text="Startup Auto-Preload Profile",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card5,
            text="Automatically load a saved Workspace Profile when Ollama GUI detects an online server on launch.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        self._startup_profile_var = ctk.StringVar(value="None")
        self._startup_profile_menu = ctk.CTkOptionMenu(
            card5,
            variable=self._startup_profile_var,
            values=["None"],
            width=260,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=self.TEXT,
        )
        self._startup_profile_menu.pack(anchor="w", padx=20, pady=(0, 16))
        self.refresh_profiles()

        # --- System Tray ---
        card6 = self._card(row=5)
        ctk.CTkLabel(
            card6,
            text="System Tray",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card6,
            text="Keep Brainstorm hotkeys, Hands-Free voice, and the API gateway running in the background when you close the window.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        self._tray_var = ctk.BooleanVar(value=bool(config.get("minimize_to_tray")))
        ctk.CTkSwitch(
            card6,
            text="Minimize to system tray when closing window",
            variable=self._tray_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            progress_color=self.BLUE,
        ).pack(anchor="w", padx=20, pady=(0, 16))

        # --- Default Local Permissions ---
        card7 = self._card(row=6)
        ctk.CTkLabel(
            card7,
            text="Default Local Permissions",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card7,
            text="Default Brainstorm agent permission mode on startup (can be overridden per session).",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=20, pady=(0, 8))

        perm_frame = ctk.CTkFrame(card7, fg_color="transparent")
        perm_frame.pack(anchor="w", padx=20, pady=(4, 16))

        self._local_perm_var = ctk.StringVar(
            value=normalize_permission_mode(str(config.get("local_permissions") or "auto"))
        )
        for label, value in (
            ("Request Review", "request_review"),
            ("Auto", "auto"),
            ("Turbo", "turbo"),
        ):
            ctk.CTkRadioButton(
                perm_frame,
                text=label,
                variable=self._local_perm_var,
                value=value,
                font=ctk.CTkFont(size=13),
                text_color=self.TEXT,
                fg_color=self.BLUE,
                hover_color=theme.BLUE_HOVER,
                border_color=theme.BORDER_STRONG,
            ).pack(side="left", padx=(0, 16))

        # --- Memory Mapping (Windows RAM Saver) ---
        card8 = self._card(row=7)
        ctk.CTkLabel(
            card8,
            text="Memory Mapping (Windows RAM Saver)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.TEXT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card8,
            text=(
                "Prevents Windows from holding a duplicate copy of the model file in system RAM "
                "alongside GPU VRAM (sends use_mmap: false when loading or chatting). "
                "Reload active models for changes to take effect."
            ),
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            wraplength=680,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 8))

        self._disable_mmap_var = ctk.BooleanVar(value=bool(config.get("disable_mmap")))
        ctk.CTkSwitch(
            card8,
            text="Disable mmap (save system RAM on Windows)",
            variable=self._disable_mmap_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            progress_color=self.BLUE,
        ).pack(anchor="w", padx=20, pady=(0, 16))

        # --- Save button ---
        save_row = ctk.CTkFrame(self._scroll, fg_color="transparent")
        save_row.grid(row=8, column=0, sticky="w", padx=0, pady=(12, 16))

        ctk.CTkButton(
            save_row,
            text="💾  Save Settings",
            width=160,
            height=40,
            corner_radius=8,
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            command=self._save,
        ).pack(side="left")

        self._save_msg = ctk.CTkLabel(
            save_row,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.GREEN,
        )
        self._save_msg.pack(side="left", padx=14)

    def _card(self, row: int) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            self._scroll,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.grid(row=row, column=0, sticky="ew", padx=0, pady=6)
        return card

    def set_ui_scale_display(self, scale: float) -> None:
        """Sync the UI scale segmented button and readout label with *scale*."""
        pct = round(float(scale) * 100)
        matched = ""
        for label, preset in _SCALE_PRESETS.items():
            if abs(float(scale) - preset) < 0.015:
                matched = label
                break
        if hasattr(self, "_ui_scale_seg"):
            self._ui_scale_seg.set(matched)
        if hasattr(self, "_ui_scale_readout"):
            self._ui_scale_readout.configure(text=f"{pct}%")

    def _on_ui_scale_selected(self, label: str) -> None:
        scale = _SCALE_PRESETS.get(label)
        if scale is not None and hasattr(self._app, "apply_ui_scale"):
            self._app.apply_ui_scale(scale)

    def _on_theme_preview(self) -> None:
        ctk.set_appearance_mode(self._theme_var.get())
        self._app.on_theme_changed()

    def refresh_profiles(self) -> None:
        """Reload available workspace profiles into the startup dropdown."""
        profiles = list(config.get_profiles().keys())
        values = ["None"] + profiles
        self._startup_profile_menu.configure(values=values)
        current = config.get("startup_profile") or "None"
        if current not in values:
            current = "None"
        self._startup_profile_var.set(current)

    def _on_slider(self, value: float) -> None:
        self._interval_label.configure(text=f"{int(value)}s")

    def _save(self) -> None:
        try:
            timeout = max(1, int(self._timeout_var.get()))
        except ValueError:
            timeout = 5

        raw_url = self._url_var.get().strip().rstrip("/")
        if raw_url and not raw_url.startswith(("http://", "https://")):
            raw_url = "http://" + raw_url

        startup_prof = self._startup_profile_var.get()
        if startup_prof == "None":
            startup_prof = ""

        updates = {
            "server_url": raw_url,
            "theme": self._theme_var.get(),
            "refresh_interval": int(self._interval_slider.get()),
            "connect_timeout": timeout,
            "startup_profile": startup_prof,
            "minimize_to_tray": bool(self._tray_var.get()),
            "local_permissions": normalize_permission_mode(self._local_perm_var.get()),
            "disable_mmap": bool(self._disable_mmap_var.get()),
        }
        config.save(updates)

        ctk.set_appearance_mode(updates["theme"])
        self._app.on_theme_changed()
        self._app.monitor.set_interval(updates["refresh_interval"])
        self._app.update_server_url(updates["server_url"])

        self._save_msg.configure(text="✅ Settings saved!")
        self.after(3000, lambda: self.winfo_exists() and self._save_msg.configure(text=""))
