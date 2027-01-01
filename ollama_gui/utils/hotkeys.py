"""Global hotkey listener using native Win32 RegisterHotKey (no extra dependencies)."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Callable

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
_HOTKEY_ID = 1

_SPECIAL_KEYS: dict[str, int] = {
    "space": 0x20,
    "spacebar": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "insert": 0x2D,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
}
for _i in range(1, 13):
    _SPECIAL_KEYS[f"f{_i}"] = 0x6F + _i


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse a hotkey spec like ``'Ctrl+Alt+Space'`` into Win32 ``(modifiers, vk)``.

    Returns ``None`` if disabled or invalid.
    """
    raw = (spec or "").strip()
    if not raw or raw.lower() in ("disabled", "none", "off"):
        return None

    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if len(parts) < 2:
        return None

    mods = 0
    vk: int | None = None
    for part in parts:
        low = part.lower()
        if low in ("ctrl", "control"):
            mods |= MOD_CONTROL
        elif low == "alt":
            mods |= MOD_ALT
        elif low == "shift":
            mods |= MOD_SHIFT
        elif low in ("win", "super", "meta"):
            mods |= MOD_WIN
        elif vk is None:
            if low in _SPECIAL_KEYS:
                vk = _SPECIAL_KEYS[low]
            elif len(part) == 1 and part.isalnum():
                vk = ord(part.upper())
            else:
                return None
        else:
            return None

    if vk is None or mods == 0:
        return None
    return (mods | MOD_NOREPEAT, vk)


class GlobalHotkeyManager:
    """Registers a single system-wide hotkey on a background message-loop thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._active_spec: str = ""

    @property
    def active_spec(self) -> str:
        with self._lock:
            return self._active_spec

    def start(self, spec: str, on_trigger: Callable[[], None]) -> tuple[bool, str]:
        """Register *spec* globally. Returns ``(ok, status_message)``."""
        self.stop()

        parsed = parse_hotkey(spec)
        if parsed is None:
            if (spec or "").strip().lower() in ("", "disabled", "none", "off"):
                return (False, "Disabled")
            return (False, f"Invalid hotkey: {spec}")

        if sys.platform != "win32":
            return (False, "Global hotkeys are supported on Windows.")

        mods, vk = parsed
        ready = threading.Event()
        result: dict[str, object] = {"ok": False, "msg": "Failed to register hotkey"}

        def _loop() -> None:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            tid = kernel32.GetCurrentThreadId()
            with self._lock:
                self._thread_id = tid

            # Ensure the message queue exists before PostThreadMessageW can target it
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

            if not user32.RegisterHotKey(None, _HOTKEY_ID, mods, vk):
                err = ctypes.get_last_error() or kernel32.GetLastError()
                with self._lock:
                    if self._thread_id == tid:
                        self._thread_id = 0
                result["ok"] = False
                result["msg"] = f"Already in use or blocked (code {err})"
                ready.set()
                return

            result["ok"] = True
            result["msg"] = f"Active: {spec}"
            ready.set()

            try:
                while True:
                    ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                    if ret <= 0:
                        break
                    if msg.message == WM_HOTKEY and msg.wParam == _HOTKEY_ID:
                        try:
                            on_trigger()
                        except Exception:
                            pass
            finally:
                user32.UnregisterHotKey(None, _HOTKEY_ID)
                with self._lock:
                    if self._thread_id == tid:
                        self._thread_id = 0

        t = threading.Thread(target=_loop, daemon=True, name="global-hotkey")
        with self._lock:
            self._thread = t
            self._active_spec = spec
        t.start()
        ready.wait(timeout=2.0)

        ok = bool(result.get("ok"))
        msg_str = str(result.get("msg", ""))
        if not ok:
            with self._lock:
                self._thread = None
                self._active_spec = ""
        return (ok, msg_str)

    def stop(self) -> None:
        """Unregister the active hotkey and exit its listener thread."""
        with self._lock:
            t = self._thread
            tid = self._thread_id
            self._thread = None
            self._active_spec = ""

        if sys.platform == "win32" and tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:
                pass
        if t and t.is_alive():
            t.join(timeout=1.5)
