"""Navigation sidebar component with custom app icon and aligned navigation items."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import customtkinter as ctk
from PIL import Image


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
            height=42,
            corner_radius=8,
            fg_color="#2563eb" if is_active else "transparent",
            cursor="hand2",
            **kwargs,
        )
        self.pack_propagate(False)
        self._command = command
        self._is_active = is_active

        # Fixed width icon slot for guaranteed vertical icon alignment
        self.icon_lbl = ctk.CTkLabel(
            self,
            text=icon,
            width=28,
            anchor="center",
            font=ctk.CTkFont(size=14),
            text_color="#ffffff" if is_active else "#94a3b8",
        )
        self.icon_lbl.pack(side="left", padx=(12, 6))

        # Nav label
        self.text_lbl = ctk.CTkLabel(
            self,
            text=label,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#ffffff" if is_active else "#94a3b8",
            anchor="w",
        )
        self.text_lbl.pack(side="left")

        # Right-aligned count pill badge
        self.badge = ctk.CTkLabel(
            self,
            text="",
            width=22,
            height=20,
            corner_radius=10,
            fg_color="transparent",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#94a3b8",
        )
        self.badge.pack(side="right", padx=12)

        # Bind click and hover on all child widgets
        for w in (self, self.icon_lbl, self.text_lbl, self.badge):
            w.bind("<Button-1>", lambda _: self._command())
            w.bind("<Enter>", lambda _: self._on_enter())
            w.bind("<Leave>", lambda _: self._on_leave())

    def _on_enter(self) -> None:
        if not self._is_active:
            self.configure(fg_color="#1e293b")
            self.text_lbl.configure(text_color="#f8fafc")
            self.icon_lbl.configure(text_color="#f8fafc")

    def _on_leave(self) -> None:
        if not self._is_active:
            self.configure(fg_color="transparent")
            self.text_lbl.configure(text_color="#94a3b8")
            self.icon_lbl.configure(text_color="#94a3b8")

    def set_active(self, active: bool) -> None:
        self._is_active = active
        self.configure(fg_color="#2563eb" if active else "transparent")
        color = "#ffffff" if active else "#94a3b8"
        self.text_lbl.configure(text_color=color)
        self.icon_lbl.configure(text_color=color)
        if hasattr(self, "_count") and self._count > 0:
            self.badge.configure(
                fg_color="#1d4ed8" if active else "#1e293b",
                text_color="#ffffff" if active else "#94a3b8",
            )

    def set_badge(self, count: int) -> None:
        self._count = count
        if count > 0:
            self.badge.configure(
                text=str(count),
                fg_color="#1d4ed8" if self._is_active else "#1e293b",
                text_color="#ffffff" if self._is_active else "#94a3b8",
            )
        else:
            self.badge.configure(text="", fg_color="transparent")


class Sidebar(ctk.CTkFrame):
    """Fixed-width navigation sidebar with icon-labeled buttons and count badges."""

    BG = "#0b0f19"
    BORDER = "#1f2937"

    NAV_ITEMS = [
        ("📊", "Dashboard"),
        ("📦", "Models"),
        ("⚡", "Running"),
        ("💬", "Chat"),
        ("⚙️", "Settings"),
    ]

    def __init__(
        self,
        master: ctk.CTk,
        on_navigate: Callable[[str], None],
        **kwargs,
    ) -> None:
        super().__init__(
            master,
            width=230,
            corner_radius=0,
            fg_color=self.BG,
            border_width=0,
            **kwargs,
        )
        self.grid_propagate(False)
        self._on_navigate = on_navigate
        self._nav_buttons: dict[str, NavButton] = {}
        self._active: str = "Dashboard"

        self._build()

    def _build(self) -> None:
        # Logo / title area
        title_frame = ctk.CTkFrame(self, fg_color="transparent")
        title_frame.pack(fill="x", padx=16, pady=(20, 10))

        # App icon
        icon_path = Path(__file__).resolve().parent.parent.parent / "assets" / "app_icon_64.png"
        if icon_path.exists():
            try:
                pil_img = Image.open(icon_path)
                ctk_icon = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(36, 36))
                icon_lbl = ctk.CTkLabel(title_frame, text="", image=ctk_icon)
                icon_lbl.pack(side="left", padx=(0, 10))
            except Exception:
                pass

        text_box = ctk.CTkFrame(title_frame, fg_color="transparent")
        text_box.pack(side="left")

        ctk.CTkLabel(
            text_box,
            text="Ollama GUI",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#ffffff",
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            text_box,
            text="Local LLM Studio",
            font=ctk.CTkFont(size=11),
            text_color="#3b82f6",
            anchor="w",
        ).pack(anchor="w")

        # Separator
        sep = ctk.CTkFrame(self, height=1, fg_color=self.BORDER)
        sep.pack(fill="x", padx=16, pady=(16, 12))

        # Nav items
        for icon, label in self.NAV_ITEMS:
            btn = NavButton(
                self,
                icon=icon,
                label=label,
                command=lambda l=label: self._navigate(l),
                is_active=(label == "Dashboard"),
            )
            btn.pack(fill="x", padx=12, pady=3)
            self._nav_buttons[label] = btn

        self._set_active("Dashboard")

    def _navigate(self, label: str) -> None:
        self._set_active(label)
        self._on_navigate(label)

    def _set_active(self, label: str) -> None:
        if self._active in self._nav_buttons:
            self._nav_buttons[self._active].set_active(False)
        if label in self._nav_buttons:
            self._nav_buttons[label].set_active(True)
        self._active = label

    def update_counts(self, model_count: int, running_count: int) -> None:
        """Update model and running count badge pills."""
        if "Models" in self._nav_buttons:
            self._nav_buttons["Models"].set_badge(model_count)
        if "Running" in self._nav_buttons:
            self._nav_buttons["Running"].set_badge(running_count)
