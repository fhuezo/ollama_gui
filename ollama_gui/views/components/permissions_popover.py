"""Antigravity-style Local Permissions popover and pill formatting helpers."""

from __future__ import annotations

import tkinter as tk
from typing import Callable

import customtkinter as ctk

from ollama_gui.services.terminal_runner import normalize_permission_mode
from ollama_gui.utils import icons, theme

_PERMISSION_PILLS: dict[str, tuple[str, str | tuple[str, str]]] = {
    "request_review": ("🔒 Request Review ▾", theme.BLUE),
    "auto": ("🛡 Auto ▾", theme.TEXT_DIM),
    "turbo": ("⚡ Turbo ▾", theme.AMBER),
}

_PERMISSION_OPTIONS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "request_review",
        "lock",
        "blue",
        "Request Review",
        "Ask before running commands or sensitive operations.",
    ),
    (
        "auto",
        "shield",
        "dim",
        "Auto",
        "Automatically decide if commands and edits run.",
    ),
    (
        "turbo",
        "automations",
        "amber",
        "Turbo",
        "Run all commands and tools without restrictions.",
    ),
)


def format_permission_pill(mode: str) -> tuple[str, str | tuple[str, str]]:
    """Return ``(label, color)`` for the Local Permissions pill button."""
    norm = normalize_permission_mode(mode)
    return _PERMISSION_PILLS.get(norm, _PERMISSION_PILLS["auto"])


class LocalPermissionsPopover(ctk.CTkToplevel):
    """Floating Antigravity-style Local Permissions selector anchored to a button."""

    def __init__(
        self,
        master,
        anchor_widget,
        current_mode: str,
        settings_default: str,
        on_select: Callable[[str], None],
    ) -> None:
        super().__init__(master)
        self._on_select = on_select
        self._current_mode = normalize_permission_mode(current_mode)
        self._settings_default = normalize_permission_mode(settings_default)
        self._closed_by_focus_out = False

        self._deactivate_windows_window_header_manipulation = True
        self.overrideredirect(True)
        self.configure(fg_color=theme.CARD_BG)
        self.attributes("-topmost", True)

        container = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            border_width=1,
            border_color=theme.BORDER,
            corner_radius=10,
        )
        container.pack(fill="both", expand=True)

        header = ctk.CTkFrame(container, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(12, 8))
        ctk.CTkLabel(
            header,
            text="Local Permissions",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(side="left")

        for mode_key, icon_name, icon_tone, title, subtitle in _PERMISSION_OPTIONS:
            self._build_option_row(container, mode_key, icon_name, icon_tone, title, subtitle)

        # Bottom padding
        ctk.CTkFrame(container, fg_color="transparent", height=6).pack(fill="x")

        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<FocusOut>", self._on_focus_out)

        self._position_above(anchor_widget)
        self.focus_force()

    def _build_option_row(
        self,
        parent: ctk.CTkFrame,
        mode_key: str,
        icon_name: str,
        icon_tone: str,
        title: str,
        subtitle: str,
    ) -> None:
        is_selected = mode_key == self._current_mode
        is_default = mode_key == self._settings_default

        base_bg = theme.SURFACE if is_selected else "transparent"
        hover_bg = theme.SURFACE_HOVER

        row = ctk.CTkFrame(
            parent,
            fg_color=base_bg,
            corner_radius=8,
            cursor="hand2",
        )
        row.pack(fill="x", padx=8, pady=2)
        row.grid_columnconfigure(1, weight=1)

        icon_lbl = ctk.CTkLabel(
            row,
            text="",
            image=icons.get_icon(icon_name, size=16, tone=icon_tone),
            width=26,
        )
        icon_lbl.grid(row=0, column=0, rowspan=2, padx=(10, 8), pady=10, sticky="n")

        title_row = ctk.CTkFrame(row, fg_color="transparent")
        title_row.grid(row=0, column=1, sticky="ew", pady=(8, 0))

        title_lbl = ctk.CTkLabel(
            title_row,
            text=title,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        )
        title_lbl.pack(side="left")

        badge_lbl = None
        if is_default:
            badge_lbl = ctk.CTkLabel(
                title_row,
                text="From settings",
                font=theme.font(theme.FONT_MICRO),
                text_color=theme.TEXT_DIM,
                fg_color=theme.SURFACE,
                corner_radius=6,
                padx=6,
                pady=1,
            )
            badge_lbl.pack(side="left", padx=(8, 0))

        sub_lbl = ctk.CTkLabel(
            row,
            text=subtitle,
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=260,
        )
        sub_lbl.grid(row=1, column=1, sticky="ew", pady=(2, 8))

        check_lbl = ctk.CTkLabel(
            row,
            text="",
            image=icons.get_icon("check", size=15, tone="blue") if is_selected else None,
            width=24,
        )
        check_lbl.grid(row=0, column=2, rowspan=2, padx=(6, 10), sticky="e")

        def _select(_event=None) -> None:
            if self.winfo_exists():
                self.destroy()
            self._on_select(mode_key)

        def _enter(_event=None) -> None:
            if row.winfo_exists():
                row.configure(fg_color=hover_bg)

        def _leave(_event=None) -> None:
            if row.winfo_exists():
                row.configure(fg_color=base_bg)

        targets = [row, icon_lbl, title_row, title_lbl, sub_lbl, check_lbl]
        if badge_lbl is not None:
            targets.append(badge_lbl)

        for widget in targets:
            widget.bind("<Button-1>", _select)
            widget.bind("<Enter>", _enter)
            widget.bind("<Leave>", _leave)

    def _position_above(self, anchor_widget) -> None:
        try:
            self.update_idletasks()
            base_w = int(round(self._apply_window_scaling(360)))
            base_h = int(round(self._apply_window_scaling(220)))
            width = max(base_w, self.winfo_reqwidth())
            height = max(base_h, self.winfo_reqheight())
            ax = anchor_widget.winfo_rootx()
            ay = anchor_widget.winfo_rooty()
            aw = anchor_widget.winfo_width()
            ah = anchor_widget.winfo_height()

            x = ax + aw - width
            y = ay - height - 6
            mon_left, mon_top, mon_right, mon_bottom = theme.get_monitor_work_area(
                anchor_widget, ax + aw // 2, ay + ah // 2
            )
            if y < mon_top + 8:
                y = ay + ah + 6
            x = max(mon_left + 8, min(x, max(mon_left + 8, mon_right - width - 8)))
            y = max(mon_top + 8, min(y, max(mon_top + 8, mon_bottom - height - 8)))
            tk.Toplevel.geometry(self, f"{width}x{height}+{x}+{y}")
        except Exception:
            tk.Toplevel.geometry(self, "340x230")

    def _on_focus_out(self, _event=None) -> None:
        if not self.winfo_exists():
            return
        self.after(15, self._check_focus)

    def _check_focus(self) -> None:
        if not self.winfo_exists():
            return
        focused = self.focus_get()
        if focused is None:
            self._closed_by_focus_out = True
            self.destroy()
            return
        try:
            if focused.winfo_toplevel() is not self:
                self._closed_by_focus_out = True
                self.destroy()
        except Exception:
            self._closed_by_focus_out = True
            self.destroy()
