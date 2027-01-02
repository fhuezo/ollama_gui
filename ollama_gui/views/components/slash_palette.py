"""Floating slash-command and skill autocomplete palette overlay."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import customtkinter as ctk

from ollama_gui.utils import theme


def filter_items(
    items: list[dict[str, str]],
    query: str,
) -> list[dict[str, str]]:
    """Filter slash commands and skills by query, preferring command prefix matches.

    Matches case-insensitively against ``item["command"]``, ``item.get("label", "")``,
    and ``item.get("category", "")``. Leading ``"/"`` characters are stripped from
    *query*; an empty query or ``"/"`` returns all items in order.
    """
    if not items:
        return []

    q = (query or "").strip().lstrip("/").lower()
    if not q:
        return list(items)

    prefix_matches: list[dict[str, str]] = []
    substring_matches: list[dict[str, str]] = []

    for item in items:
        cmd_raw = str(item.get("command", ""))
        cmd_lower = cmd_raw.lower()
        cmd_stripped = cmd_lower.lstrip("/")
        label_lower = str(item.get("label", "")).lower()
        category_lower = str(item.get("category", "")).lower()

        if cmd_stripped.startswith(q):
            prefix_matches.append(item)
        elif q in cmd_lower or q in label_lower or q in category_lower:
            substring_matches.append(item)

    return prefix_matches + substring_matches


class SlashPalette(ctk.CTkFrame):
    """Theme-native floating autocomplete palette placed directly inside a parent container.

    Uses ``place()`` instead of ``CTkToplevel`` so it never steals keyboard focus
    from the composer input box on Windows.
    """

    def __init__(
        self,
        master: Any,
        on_select: Callable[[str], None],
        max_visible: int = 8,
        **kwargs: Any,
    ) -> None:
        self._anchor_widget = kwargs.pop("anchor_widget", None)
        kwargs.setdefault("fg_color", theme.CARD_BG)
        kwargs.setdefault("border_width", 1)
        kwargs.setdefault("border_color", theme.BORDER)
        kwargs.setdefault("corner_radius", 10)
        super().__init__(master, **kwargs)

        self._on_select = on_select
        self._max_visible = max(1, int(max_visible))
        self._visible = False
        self._visible_items: list[dict[str, str]] = []
        self._selected_index = 0
        self._rows: list[dict[str, Any]] = []

        self.grid_columnconfigure(0, weight=1)

        self._list_frame = ctk.CTkFrame(self, fg_color="transparent")
        self._list_frame.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._list_frame.grid_columnconfigure(0, weight=1)

    def set_anchor(self, widget: Any) -> None:
        """Set an optional anchor widget above which the palette is placed."""
        self._anchor_widget = widget

    def is_visible(self) -> bool:
        """Return True when the palette is currently shown and managed by place()."""
        return bool(self._visible and self.winfo_manager() == "place")

    def show(self, items: list[dict[str, str]], query: str = "") -> bool:
        """Filter *items* by *query*, render rows, and display above the composer.

        Hides the palette and returns ``False`` if no items match.
        """
        filtered = filter_items(items, query)[: self._max_visible]
        if not filtered:
            self.hide()
            return False

        self._visible_items = filtered
        self._selected_index = 0
        self._rebuild_rows(filtered)
        self._update_row_highlights()
        self._place_above_composer()
        self._visible = True
        self.lift()
        return True

    def hide(self) -> None:
        """Hide the palette without stealing focus."""
        self._visible = False
        self._visible_items = []
        self._selected_index = 0
        self.place_forget()

    def move_selection(self, delta: int) -> None:
        """Move the active row selection by *delta*, wrapping cleanly."""
        if not self._visible_items:
            return
        count = len(self._visible_items)
        self._selected_index = (self._selected_index + int(delta)) % count
        self._update_row_highlights()

    def confirm_selection(self) -> str | None:
        """Invoke ``on_select`` with the selected command, hide, and return it."""
        if not self._visible or not self._visible_items:
            return None
        idx = max(0, min(self._selected_index, len(self._visible_items) - 1))
        cmd = str(self._visible_items[idx].get("command", ""))
        self.hide()
        if cmd and self._on_select is not None:
            self._on_select(cmd)
        return cmd or None

    def _clear_rows(self) -> None:
        for row_info in self._rows:
            frame = row_info.get("frame")
            if frame is not None:
                try:
                    frame.destroy()
                except Exception:
                    pass
        self._rows.clear()

    def _rebuild_rows(self, items: list[dict[str, str]]) -> None:
        self._clear_rows()
        for idx, item in enumerate(items):
            row = ctk.CTkFrame(
                self._list_frame,
                fg_color="transparent",
                corner_radius=6,
                height=30,
                cursor="hand2",
            )
            row.grid(row=idx, column=0, sticky="ew", pady=1)
            row.grid_columnconfigure(2, weight=1)

            accent = ctk.CTkFrame(
                row,
                width=3,
                height=18,
                corner_radius=2,
                fg_color="transparent",
            )
            accent.grid(row=0, column=0, padx=(4, 6), pady=5)

            cmd_lbl = ctk.CTkLabel(
                row,
                text=str(item.get("command", "")),
                font=theme.font(theme.FONT_CAPTION, "bold", mono=True),
                text_color=theme.TEXT,
                anchor="w",
            )
            cmd_lbl.grid(row=0, column=1, padx=(0, 10), pady=4, sticky="w")

            desc_lbl = ctk.CTkLabel(
                row,
                text=str(item.get("label", "")),
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                anchor="w",
            )
            desc_lbl.grid(row=0, column=2, padx=(0, 8), pady=4, sticky="ew")

            category = str(item.get("category", "")).strip()
            cat_lbl = None
            if category:
                cat_lbl = ctk.CTkLabel(
                    row,
                    text=category,
                    font=theme.font(theme.FONT_MICRO, "bold"),
                    fg_color=theme.SURFACE,
                    text_color=theme.TEXT_DIM,
                    corner_radius=5,
                    padx=6,
                    pady=1,
                )
                cat_lbl.grid(row=0, column=3, padx=(0, 6), pady=4, sticky="e")

            widgets = [w for w in (row, accent, cmd_lbl, desc_lbl, cat_lbl) if w is not None]
            for w in widgets:
                w.bind("<Button-1>", lambda _e, i=idx: self._on_row_click(i))
                w.bind("<Enter>", lambda _e, i=idx: self._on_row_hover(i))

            self._rows.append(
                {
                    "frame": row,
                    "accent": accent,
                    "cmd": cmd_lbl,
                    "desc": desc_lbl,
                    "cat": cat_lbl,
                }
            )

    def _on_row_click(self, index: int) -> str:
        if 0 <= index < len(self._visible_items):
            self._selected_index = index
            self.confirm_selection()
        return "break"

    def _on_row_hover(self, index: int) -> None:
        if 0 <= index < len(self._visible_items) and self._selected_index != index:
            self._selected_index = index
            self._update_row_highlights()

    def _update_row_highlights(self) -> None:
        for idx, row_info in enumerate(self._rows):
            is_sel = idx == self._selected_index
            row_info["frame"].configure(
                fg_color=theme.SURFACE_HOVER if is_sel else "transparent"
            )
            row_info["accent"].configure(
                fg_color=theme.BLUE_BTN if is_sel else "transparent"
            )

    def _place_above_composer(self) -> None:
        anchor = self._anchor_widget
        if anchor is not None:
            try:
                if anchor.winfo_exists():
                    anchor.update_idletasks()
                    ax = anchor.winfo_x()
                    ay = anchor.winfo_y()
                    aw = anchor.winfo_width()
                    if ay > 40:
                        target_w = min(560, max(340, aw)) if aw > 60 else 440
                        self.configure(width=target_w)
                        self.place(x=ax, y=ay - 6, anchor="sw")
                        return
            except Exception:
                pass
        self.place(x=14, rely=1.0, y=-76, anchor="sw")
