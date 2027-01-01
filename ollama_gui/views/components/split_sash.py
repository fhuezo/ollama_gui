"""Lightweight vertical drag-sash handle for resizable split-pane layouts."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.utils import theme


class SplitSash(ctk.CTkFrame):
    """6px hit-target sash with a centered 2px grip line that highlights on hover/drag."""

    def __init__(
        self,
        master,
        on_drag: Callable[[float], None],
        on_drag_end: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        on_drag_start: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("width", 6)
        kwargs.setdefault("corner_radius", 0)
        kwargs.setdefault("fg_color", "transparent")
        kwargs.setdefault("cursor", "sb_h_double_arrow")
        super().__init__(master, **kwargs)

        self._on_drag = on_drag
        self._on_drag_end = on_drag_end
        self._on_reset = on_reset
        self._on_drag_start = on_drag_start

        self._dragging = False
        self._hovered = False
        self._drag_start_x = 0

        self.grid_propagate(False)
        self._grip = ctk.CTkFrame(
            self,
            width=2,
            corner_radius=1,
            fg_color=theme.SASH_IDLE,
            cursor="sb_h_double_arrow",
        )
        self._grip.place(relx=0.5, rely=0.5, relheight=1.0, anchor="center")

        for target in (self, self._grip):
            target.bind("<Enter>", self._handle_enter)
            target.bind("<Leave>", self._handle_leave)
            target.bind("<ButtonPress-1>", self._handle_press)
            target.bind("<B1-Motion>", self._handle_motion)
            target.bind("<ButtonRelease-1>", self._handle_release)
            target.bind("<Double-Button-1>", self._handle_double_click)

    def _refresh_grip_color(self) -> None:
        color = theme.SASH_HOVER if (self._hovered or self._dragging) else theme.SASH_IDLE
        self._grip.configure(fg_color=color)

    def _logical_delta(self, x_root: int) -> float:
        try:
            scaling = float(self._get_widget_scaling())
        except Exception:
            scaling = 1.0
        return (x_root - self._drag_start_x) / max(0.4, scaling)

    def _handle_enter(self, _event=None) -> None:
        self._hovered = True
        self._refresh_grip_color()

    def _handle_leave(self, _event=None) -> None:
        self._hovered = False
        self._refresh_grip_color()

    def _handle_press(self, event) -> None:
        self._drag_start_x = int(getattr(event, "x_root", 0))
        self._dragging = True
        self._refresh_grip_color()
        if self._on_drag_start is not None:
            self._on_drag_start()

    def _handle_motion(self, event) -> None:
        if not self._dragging:
            return
        delta = self._logical_delta(int(getattr(event, "x_root", 0)))
        self._on_drag(delta)

    def _handle_release(self, _event=None) -> None:
        was_dragging = self._dragging
        self._dragging = False
        self._refresh_grip_color()
        if was_dragging and self._on_drag_end is not None:
            self._on_drag_end()

    def _handle_double_click(self, _event=None) -> None:
        self._dragging = False
        self._refresh_grip_color()
        if self._on_reset is not None:
            self._on_reset()
