"""System tray integration using pystray (lazy-imported for headless CI compatibility)."""

from __future__ import annotations

import threading
from typing import Any, Callable

from ollama_gui.utils import theme


class SystemTrayManager:
    """Manages a Windows/desktop system tray icon while the main window is hidden."""

    def __init__(
        self,
        on_open: Callable[[], None],
        on_brainstorm: Callable[[], None] | None = None,
        on_toggle_talk: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self._on_open = on_open
        self._on_brainstorm = on_brainstorm
        self._on_toggle_talk = on_toggle_talk
        self._on_quit = on_quit
        self._lock = threading.Lock()
        self._icon: Any = None

    @staticmethod
    def is_available() -> bool:
        """Return True if pystray is importable in this environment."""
        try:
            import pystray  # noqa: F401

            return True
        except Exception:
            return False

    @property
    def is_running(self) -> bool:
        return self._icon is not None

    def _load_icon_image(self) -> Any:
        from PIL import Image

        assets = theme.get_assets_dir()
        for candidate in ("app_icon_64.png", "app_icon.png"):
            path = assets / candidate
            if path.exists():
                try:
                    return Image.open(path).convert("RGBA")
                except Exception:
                    continue
        return Image.new("RGBA", (64, 64), (59, 130, 246, 255))

    def start(self) -> bool:
        """Display the tray icon on a detached background thread. Returns True on success."""
        with self._lock:
            if self._icon is not None:
                return True
        try:
            import pystray

            img = self._load_icon_image()
            items = [
                pystray.MenuItem(
                    "Open Ollama GUI",
                    lambda icon, item: self._on_open(),
                    default=True,
                ),
            ]
            if self._on_brainstorm:
                items.append(
                    pystray.MenuItem("Brainstorm", lambda icon, item: self._on_brainstorm())
                )
            if self._on_toggle_talk:
                items.append(
                    pystray.MenuItem("Talk / Interrupt", lambda icon, item: self._on_toggle_talk())
                )
            if self._on_quit:
                items.append(pystray.Menu.SEPARATOR)
                items.append(
                    pystray.MenuItem("Quit Ollama GUI", lambda icon, item: self._on_quit())
                )

            icon = pystray.Icon("OllamaGUI", img, "Ollama GUI", menu=pystray.Menu(*items))
            with self._lock:
                self._icon = icon
            icon.run_detached()
            return True
        except Exception:
            with self._lock:
                self._icon = None
            return False

    def stop(self) -> None:
        """Hide and stop the tray icon if running."""
        with self._lock:
            icon = self._icon
            self._icon = None
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
