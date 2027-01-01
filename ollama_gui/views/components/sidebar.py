"""Navigation sidebar component with custom app icon, collapsible rail, and aligned navigation items."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk
from PIL import Image

from ollama_gui.utils import config, icons, theme
from ollama_gui.views.components.tooltip import ToolTip


class NavButton(ctk.CTkFrame):
    """A sidebar button with a fixed-width icon, aligned label, and right-aligned count pill."""

    def __init__(
        self,
        master,
        icon: str,
        label: str,
        command: Callable[[], None],
        is_active: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            master,
            height=40,
            corner_radius=8,
            fg_color=theme.NAV_ACTIVE_BG if is_active else "transparent",
            cursor="hand2",
            **kwargs,
        )
        self.pack_propagate(False)
        self._command = command
        self._label = label
        self._is_active = is_active
        self._collapsed = False
        self._count = 0

        if icon in icons.ICON_NAMES:
            self._icon_active = icons.get_icon(icon, size=18, tone="on_accent")
            self._icon_dim = icons.get_icon(icon, size=18, tone="dim")
            self._icon_hover = icons.get_icon(icon, size=18, tone="default")
            self.icon_lbl = ctk.CTkLabel(
                self,
                text="",
                image=self._icon_active if is_active else self._icon_dim,
                width=28,
                anchor="center",
            )
        else:
            self._icon_active = None
            self._icon_dim = None
            self._icon_hover = None
            self.icon_lbl = ctk.CTkLabel(
                self,
                text=icon,
                width=28,
                anchor="center",
                font=theme.font(theme.FONT_BODY_LG),
                text_color=theme.NAV_ACTIVE_TEXT if is_active else theme.TEXT_DIM,
            )
        self.icon_lbl.pack(side="left", padx=(10, 6))

        # Nav label
        self.text_lbl = ctk.CTkLabel(
            self,
            text=label,
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.NAV_ACTIVE_TEXT if is_active else theme.TEXT_DIM,
            anchor="w",
        )
        self.text_lbl.pack(side="left")

        # Right-aligned count pill badge
        self.badge = ctk.CTkLabel(
            self,
            text="",
            width=26,
            height=22,
            corner_radius=11,
            fg_color="transparent",
            font=theme.font(theme.FONT_MICRO, "bold"),
            text_color=theme.TEXT_DIM,
        )
        self.badge.pack(side="right", padx=10)

        self._tooltips = [ToolTip(self, ""), ToolTip(self.icon_lbl, "")]

        # Bind click and hover on all child widgets
        for w in (self, self.icon_lbl, self.text_lbl, self.badge):
            w.bind("<Button-1>", lambda _: self._command())
            w.bind("<Enter>", lambda _: self._on_enter())
            w.bind("<Leave>", lambda _: self._on_leave())

    def _on_enter(self) -> None:
        if not self._is_active:
            self.configure(fg_color=theme.SURFACE_HOVER)
            self.text_lbl.configure(text_color=theme.TEXT)
            if self._icon_hover is not None:
                self.icon_lbl.configure(image=self._icon_hover)
            else:
                self.icon_lbl.configure(text_color=theme.TEXT)

    def _on_leave(self) -> None:
        if not self._is_active:
            self.configure(fg_color="transparent")
            self.text_lbl.configure(text_color=theme.TEXT_DIM)
            if self._icon_dim is not None:
                self.icon_lbl.configure(image=self._icon_dim)
            else:
                self.icon_lbl.configure(text_color=theme.TEXT_DIM)

    def set_active(self, active: bool) -> None:
        self._is_active = active
        self.configure(fg_color=theme.NAV_ACTIVE_BG if active else "transparent")
        color = theme.NAV_ACTIVE_TEXT if active else theme.TEXT_DIM
        self.text_lbl.configure(text_color=color)
        if self._icon_active is not None:
            self.icon_lbl.configure(image=self._icon_active if active else self._icon_dim)
        else:
            self.icon_lbl.configure(text_color=color)
        if self._count > 0:
            self.badge.configure(
                fg_color=theme.NAV_ACTIVE_BADGE_BG if active else theme.SURFACE,
                text_color=theme.NAV_ACTIVE_TEXT if active else theme.TEXT_DIM,
            )

    def set_badge(self, count: int) -> None:
        self._count = count
        if count > 0:
            self.badge.configure(
                text=str(count),
                fg_color=theme.NAV_ACTIVE_BADGE_BG if self._is_active else theme.SURFACE,
                text_color=theme.NAV_ACTIVE_TEXT if self._is_active else theme.TEXT_DIM,
            )
        else:
            self.badge.configure(text="", fg_color="transparent")
        self._sync_tooltip()

    update_badge = set_badge

    def set_collapsed(self, collapsed: bool) -> None:
        """Toggle between full label+badge view and compact icon-only rail mode."""
        self._collapsed = collapsed
        self.icon_lbl.pack_forget()
        self.text_lbl.pack_forget()
        self.badge.pack_forget()
        if collapsed:
            self.icon_lbl.pack(expand=True)
        else:
            self.icon_lbl.pack(side="left", padx=(10, 6))
            self.text_lbl.pack(side="left")
            self.badge.pack(side="right", padx=10)
        self._sync_tooltip()

    def _sync_tooltip(self) -> None:
        tip = ""
        if self._collapsed:
            tip = f"{self._label} ({self._count})" if self._count > 0 else self._label
        for t in self._tooltips:
            t.text = tip


class Sidebar(ctk.CTkFrame):
    """Collapsible navigation sidebar with grouped sections, scrollable nav rail, and pinned footer."""

    BG = theme.SIDEBAR_BG
    BORDER = theme.BORDER
    EXPANDED_WIDTH = 212
    COLLAPSED_WIDTH = 62

    NAV_SECTIONS: list[tuple[str, list[tuple[str, str]]]] = [
        ("CORE", [("dashboard", "Dashboard"), ("models", "Models"), ("running", "Running")]),
        ("STUDIO", [("chat", "Chat"), ("brainstorm", "Brainstorm"), ("benchmark", "Benchmark")]),
        ("EXTENSIONS", [("mcp", "MCP"), ("automations", "Automations"), ("remote", "Remote")]),
    ]

    NAV_ITEMS: list[tuple[str, str]] = [
        item for _, items in NAV_SECTIONS for item in items
    ] + [("settings", "Settings")]

    def __init__(
        self,
        master: ctk.CTk,
        on_navigate: Callable[[str], None],
        **kwargs,
    ) -> None:
        self._collapsed = bool(config.get("sidebar_collapsed"))
        initial_w = self.COLLAPSED_WIDTH if self._collapsed else self.EXPANDED_WIDTH
        super().__init__(
            master,
            width=initial_w,
            corner_radius=0,
            fg_color=self.BG,
            border_width=0,
            **kwargs,
        )
        self.grid_propagate(False)
        self._on_navigate = on_navigate
        self._nav_buttons: dict[str, NavButton] = {}
        self._section_headers: list[ctk.CTkLabel] = []
        self._section_dividers: list[ctk.CTkFrame] = []
        self._active: str = "Dashboard"

        self._build()
        self._apply_collapsed_state()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Row 0: Logo / title + collapse toggle
        self._title_frame = ctk.CTkFrame(self, fg_color="transparent")
        self._title_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(16, 10))

        self._app_icon_lbl: ctk.CTkLabel | None = None
        icon_path = theme.get_assets_dir() / "app_icon_64.png"
        if icon_path.exists():
            try:
                pil_img = Image.open(icon_path)
                ctk_icon = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(32, 32))
                self._app_icon_lbl = ctk.CTkLabel(self._title_frame, text="", image=ctk_icon)
            except Exception:
                self._app_icon_lbl = None

        self._text_box = ctk.CTkFrame(self._title_frame, fg_color="transparent")
        ctk.CTkLabel(
            self._text_box,
            text="Ollama GUI",
            font=theme.font(17, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            self._text_box,
            text="Local LLM Studio",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.BLUE,
            anchor="w",
        ).pack(anchor="w")

        self._icon_collapse = icons.get_icon("panel_left", size=16, tone="dim")
        self._icon_expand = icons.get_icon("panel_right", size=16, tone="dim")
        self._collapse_btn = ctk.CTkButton(
            self._title_frame,
            text="",
            image=self._icon_collapse,
            width=28,
            height=28,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=self.toggle_collapsed,
        )
        self._collapse_tip = ToolTip(self._collapse_btn, "Collapse sidebar")

        # Row 1: Top separator
        ctk.CTkFrame(self, height=1, fg_color=self.BORDER).grid(
            row=1, column=0, sticky="ew", padx=10, pady=(4, 4)
        )

        # Row 2: Borderless scrollable navigation sections
        self._nav_scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            border_width=0,
            corner_radius=0,
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._nav_scroll.grid(row=2, column=0, sticky="nsew", padx=0, pady=0)
        self._nav_scroll.grid_columnconfigure(0, weight=1)

        for idx, (section_title, items) in enumerate(self.NAV_SECTIONS):
            if idx > 0:
                div = ctk.CTkFrame(self._nav_scroll, height=1, fg_color=self.BORDER)
                self._section_dividers.append(div)

            hdr = ctk.CTkLabel(
                self._nav_scroll,
                text=section_title,
                font=theme.font(theme.FONT_MICRO, "bold"),
                text_color=theme.TEXT_DIM,
                anchor="w",
            )
            self._section_headers.append(hdr)

            for icon_name, label in items:
                btn = NavButton(
                    self._nav_scroll,
                    icon=icon_name,
                    label=label,
                    command=lambda name=label: self._navigate(name),
                    is_active=(label == "Dashboard"),
                )
                btn.pack(fill="x", padx=8, pady=2)
                self._nav_buttons[label] = btn

        # Row 3: Footer separator
        ctk.CTkFrame(self, height=1, fg_color=self.BORDER).grid(
            row=3, column=0, sticky="ew", padx=10, pady=(4, 4)
        )

        # Row 4: Pinned Settings footer outside scroll area
        self._footer_frame = ctk.CTkFrame(self, fg_color="transparent")
        self._footer_frame.grid(row=4, column=0, sticky="ew", padx=0, pady=(2, 10))

        settings_btn = NavButton(
            self._footer_frame,
            icon="settings",
            label="Settings",
            command=lambda: self._navigate("Settings"),
            is_active=False,
        )
        settings_btn.pack(fill="x", padx=8, pady=2)
        self._nav_buttons["Settings"] = settings_btn

        self._set_active("Dashboard")

    def toggle_collapsed(self) -> None:
        """Toggle expanded/collapsed icon rail mode and persist to config."""
        self._collapsed = not self._collapsed
        config.save({"sidebar_collapsed": self._collapsed})
        self._apply_collapsed_state()

    def _apply_collapsed_state(self) -> None:
        target_w = self.COLLAPSED_WIDTH if self._collapsed else self.EXPANDED_WIDTH
        self.configure(width=target_w)
        try:
            self._nav_scroll.configure(width=max(32, target_w - 16))
        except Exception:
            pass

        # Header layout
        if self._app_icon_lbl is not None:
            self._app_icon_lbl.pack_forget()
        self._text_box.pack_forget()
        self._collapse_btn.pack_forget()

        if self._collapsed:
            self._title_frame.grid_configure(padx=8, pady=(14, 8))
            if self._app_icon_lbl is not None:
                self._app_icon_lbl.pack(side="top", pady=(0, 6))
            self._collapse_btn.configure(image=self._icon_expand)
            self._collapse_btn.pack(side="top")
            self._collapse_tip.text = "Expand sidebar"
        else:
            self._title_frame.grid_configure(padx=12, pady=(16, 10))
            if self._app_icon_lbl is not None:
                self._app_icon_lbl.pack(side="left", padx=(0, 8))
            self._text_box.pack(side="left", fill="x", expand=True)
            self._collapse_btn.configure(image=self._icon_collapse)
            self._collapse_btn.pack(side="right")
            self._collapse_tip.text = "Collapse sidebar"

        # Section headers vs dividers inside scroll frame
        for w in self._nav_scroll.winfo_children():
            w.pack_forget()

        div_idx = 0
        for idx, (_section_title, items) in enumerate(self.NAV_SECTIONS):
            if idx > 0:
                div = self._section_dividers[div_idx]
                div_idx += 1
                if self._collapsed:
                    div.pack(fill="x", padx=8, pady=6)

            hdr = self._section_headers[idx]
            if not self._collapsed:
                hdr.pack(fill="x", padx=14, pady=(10 if idx > 0 else 4, 2))

            for _icon_name, label in items:
                btn = self._nav_buttons[label]
                btn.set_collapsed(self._collapsed)
                btn.pack(fill="x", padx=4 if self._collapsed else 8, pady=2)

        settings_btn = self._nav_buttons["Settings"]
        settings_btn.set_collapsed(self._collapsed)
        settings_btn.pack_configure(padx=6 if self._collapsed else 8)

    def _navigate(self, label: str) -> None:
        self._set_active(label)
        self._on_navigate(label)

    def _set_active(self, label: str) -> None:
        if self._active in self._nav_buttons:
            self._nav_buttons[self._active].set_active(False)
        if label in self._nav_buttons:
            self._nav_buttons[label].set_active(True)
        self._active = label

    set_active = _set_active

    def update_counts(self, model_count: int, running_count: int) -> None:
        """Update model and running count badge pills."""
        if "Models" in self._nav_buttons:
            self._nav_buttons["Models"].set_badge(model_count)
        if "Running" in self._nav_buttons:
            self._nav_buttons["Running"].set_badge(running_count)
