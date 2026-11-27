"""Centralized color tokens, Tk color resolution, and dialog centering helpers."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import sys

import customtkinter as ctk

# Adaptive (light, dark) color tokens
BG = ("#f1f5f9", "#0b0f19")
STATUS_BG = ("#e2e8f0", "#070a12")
SIDEBAR_BG = ("#e2e8f0", "#0b0f19")
CARD_BG = ("#ffffff", "#111827")
SURFACE = ("#f8fafc", "#1e293b")
SURFACE_HOVER = ("#e2e8f0", "#334155")
INPUT_BG = ("#f8fafc", "#0b0f19")
BORDER = ("#cbd5e1", "#1f2937")
BORDER_STRONG = ("#94a3b8", "#334155")
TEXT = ("#0f172a", "#f8fafc")
TEXT_DIM = ("#475569", "#94a3b8")
BLUE = ("#2563eb", "#3b82f6")
BLUE_HOVER = ("#1d4ed8", "#2563eb")
GREEN = ("#059669", "#10b981")
GREEN_HOVER = ("#047857", "#059669")
GREEN_PILL_BG = ("#d1fae5", "#064e3b")
GREEN_PILL_FG = ("#065f46", "#34d399")
AMBER = ("#d97706", "#f59e0b")
RED = ("#dc2626", "#ef4444")
RED_HOVER = ("#b91c1c", "#dc2626")
PURPLE = ("#7c3aed", "#c084fc")
CODE_TEXT = ("#0369a1", "#38bdf8")
THINK_BG = ("#f1f5f9", "#0f172a")
THINK_TEXT = ("#64748b", "#94a3b8")

NAV_ACTIVE_BG = ("#2563eb", "#2563eb")
NAV_ACTIVE_BADGE_BG = ("#1d4ed8", "#1d4ed8")
NAV_ACTIVE_TEXT = ("#ffffff", "#ffffff")


def get_assets_dir() -> Path:
    """Return the package assets directory, working both from source and PyInstaller bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "ollama_gui" / "assets"
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().parent.parent / "assets"


def get_tk_color(token: str | tuple[str, str]) -> str:
    """Resolve a (light, dark) color tuple to a single hex string for raw Tk widgets."""
    if isinstance(token, str):
        return token
    mode = ctk.get_appearance_mode().lower()
    return token[0] if mode == "light" else token[1]


def get_monitor_work_area(widget, x: int, y: int) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) work area of the monitor containing *(x, y)*.

    Falls back to primary screen dimensions on non-Windows platforms or API errors.
    """
    if sys.platform == "win32":
        try:
            class _MONITORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD),
                ]

            pt = wintypes.POINT(int(x), int(y))
            user32 = ctypes.windll.user32
            hmon = user32.MonitorFromPoint(pt, 2)  # MONITOR_DEFAULTTONEAREST
            if hmon:
                mi = _MONITORINFO()
                mi.cbSize = ctypes.sizeof(_MONITORINFO)
                if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    rc = mi.rcWork
                    return (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))
        except Exception:
            pass

    return (0, 0, int(widget.winfo_screenwidth()), int(widget.winfo_screenheight()))


def center_window(dialog: ctk.CTkToplevel, parent, width: int, height: int) -> None:
    """Center *dialog* over *parent*'s toplevel window, clamped within its monitor bounds."""
    try:
        dialog.update_idletasks()
        top = parent.winfo_toplevel() if parent is not None else None
        if top is not None and top.winfo_exists():
            top.update_idletasks()
            px = top.winfo_rootx()
            py = top.winfo_rooty()
            pw = top.winfo_width()
            ph = top.winfo_height()
            anchor_x = px + pw // 2
            anchor_y = py + ph // 2
            x = px + (pw - width) // 2
            y = py + (ph - height) // 2
        else:
            sw = dialog.winfo_screenwidth()
            sh = dialog.winfo_screenheight()
            anchor_x = sw // 2
            anchor_y = sh // 2
            x = (sw - width) // 2
            y = (sh - height) // 2

        mon_left, mon_top, mon_right, mon_bottom = get_monitor_work_area(dialog, anchor_x, anchor_y)
        x = max(mon_left + 12, min(x, max(mon_left + 12, mon_right - width - 12)))
        y = max(mon_top + 12, min(y, max(mon_top + 12, mon_bottom - height - 12)))
        dialog.geometry(f"{width}x{height}+{x}+{y}")
    except Exception:
        dialog.geometry(f"{width}x{height}")
