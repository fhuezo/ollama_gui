"""Ollama GUI — main application shell and entry point."""

from __future__ import annotations

import ctypes
import tkinter as tk
from typing import Any

import customtkinter as ctk
from PIL import Image, ImageTk

from ollama_gui.models.data_models import ServerStatus
from ollama_gui.services.api_proxy import APIProxyServer, ProxyLogEntry
from ollama_gui.services.automation_runner import AutomationRunner
from ollama_gui.services.brainstorm_tools import BrainstormToolRegistry
from ollama_gui.services.mcp_manager import MCPManager
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.status_monitor import StatusMonitor
from ollama_gui.utils import config, theme
from ollama_gui.utils.formatting import format_bytes, format_ctx_short
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.utils.tray import SystemTrayManager
from ollama_gui.views.automations_view import AutomationsView
from ollama_gui.views.benchmark_view import BenchmarkView
from ollama_gui.views.brainstorm_view import BrainstormView
from ollama_gui.views.chat_view import ChatView
from ollama_gui.views.components.create_model_dialog import CreateModelDialog
from ollama_gui.views.components.sidebar import Sidebar
from ollama_gui.views.components.status_badge import StatusBadge
from ollama_gui.views.components.tooltip import ToolTip
from ollama_gui.views.dashboard_view import DashboardView
from ollama_gui.views.mcp_view import MCPView
from ollama_gui.views.model_detail_view import ModelDetailView
from ollama_gui.views.models_view import ModelsView
from ollama_gui.views.remote_view import RemoteView
from ollama_gui.views.running_view import RunningView
from ollama_gui.views.settings_view import SettingsView

# Set Windows Application User Model ID for proper taskbar icon persistence
try:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ollamagui.desktop.app.1.0")
except Exception:
    pass


def format_active_model_memory(vram_size: int | None, ram_size: int | None) -> str:
    """Format active model VRAM and system RAM spill for compact status display."""
    has_vram = bool(vram_size and vram_size > 0)
    has_ram = bool(ram_size and ram_size > 0)
    if has_vram and has_ram:
        return f"{format_bytes(vram_size)} VRAM + {format_bytes(ram_size)} RAM"
    if has_vram:
        return f"{format_bytes(vram_size)} VRAM"
    if has_ram:
        return f"{format_bytes(ram_size)} RAM"
    return ""


class OllamaGUI(ctk.CTk):
    """Main application window — sidebar + swappable content area + status bar."""

    BG = theme.BG
    STATUS_BG = theme.STATUS_BG
    TEXT_DIM = theme.TEXT_DIM

    def __init__(self) -> None:
        cfg = config.load()
        theme.configure_default_font()
        super().__init__()
        self._closing = False

        ctk.set_widget_scaling(float(cfg.get("ui_scale", 1.0)))

        self.title("Ollama GUI")
        self.minsize(960, 620)
        self._apply_startup_geometry(int(cfg["window_width"]), int(cfg["window_height"]))
        self.configure(fg_color=self.BG)
        ctk.set_appearance_mode(cfg.get("theme", "dark"))
        ctk.set_default_color_theme("blue")

        assets_dir = theme.get_assets_dir()
        icon_ico = assets_dir / "app_icon.ico"
        icon_png = assets_dir / "app_icon.png"

        if icon_ico.exists():
            try:
                self.iconbitmap(default=str(icon_ico))
            except Exception:
                pass
        if icon_png.exists():
            try:
                self._icon_img = ImageTk.PhotoImage(Image.open(icon_png))
                self.iconphoto(False, self._icon_img)
            except Exception:
                pass

        self.client = OllamaClient(cfg["server_url"])
        self.model_manager = ModelManager(self.client)
        self.api_proxy = APIProxyServer(
            target_url_getter=lambda: config.get("server_url"),
            on_log=self._on_proxy_log,
            on_state_change=self._on_proxy_state,
        )
        self.mcp_manager = MCPManager()
        self.automation_runner = AutomationRunner(lambda: self.client, app=self)
        self._gateway_tools = BrainstormToolRegistry(lambda: "", app=self, mcp_manager=self.mcp_manager)
        self.api_proxy.set_mcp_handler(self._handle_gateway_mcp)
        self.monitor = StatusMonitor(
            client=self.client,
            on_status=self._on_status_update,
            interval=cfg["refresh_interval"],
        )
        self._tray = SystemTrayManager(
            on_open=lambda: self.restore_from_tray(),
            on_brainstorm=lambda: self.restore_from_tray("Brainstorm"),
            on_toggle_talk=lambda: self._post_ui(
                lambda: "Brainstorm" in self._views
                and self._views["Brainstorm"]._handle_hotkey_on_ui()
            ),
            on_quit=lambda: self._post_ui(self._on_close),
        )
        self._startup_profile_applied = False

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._sidebar = Sidebar(self, on_navigate=self.navigate)
        self._sidebar.grid(row=0, column=0, rowspan=2, sticky="ns")

        self._content = ctk.CTkFrame(self, fg_color=self.BG, corner_radius=0)
        self._content.grid(row=0, column=1, sticky="nsew")
        self._content.grid_columnconfigure(0, weight=1)
        self._content.grid_rowconfigure(0, weight=1)

        self._status_bar = ctk.CTkFrame(self, height=36, fg_color=self.STATUS_BG, corner_radius=0)
        self._status_bar.grid(row=1, column=1, sticky="ew")
        self._status_bar.grid_propagate(False)

        self._status_badge = StatusBadge(self._status_bar)
        self._status_badge.pack(side="left", padx=12)

        self._status_context = ctk.CTkLabel(
            self._status_bar,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        )
        self._status_context.pack(side="left", padx=(14, 6))

        self._status_info = ctk.CTkLabel(
            self._status_bar,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        )
        self._status_info.pack(side="right", padx=12)
        self._status_info_tooltip = ToolTip(self._status_info, "")

        self._views: dict[str, ctk.CTkFrame] = {}
        self._views["Dashboard"] = DashboardView(self._content, app=self)
        self._views["Models"] = ModelsView(self._content, app=self)
        self._views["ModelDetail"] = ModelDetailView(self._content, app=self)
        self._views["Running"] = RunningView(self._content, app=self)
        self._views["Chat"] = ChatView(self._content, app=self)
        self._views["Brainstorm"] = BrainstormView(self._content, app=self)
        self._views["MCP"] = MCPView(self._content, app=self)
        self._views["Automations"] = AutomationsView(self._content, app=self)
        self._views["Benchmark"] = BenchmarkView(self._content, app=self)
        self._views["Remote"] = RemoteView(self._content, app=self)
        self._views["Settings"] = SettingsView(self._content, app=self)

        self._current_view: str = ""
        self.navigate("Dashboard")

        self.bind("<Control-plus>", lambda _e: self._step_ui_scale(0.10))
        self.bind("<Control-equal>", lambda _e: self._step_ui_scale(0.10))
        self.bind("<Control-KP_Add>", lambda _e: self._step_ui_scale(0.10))
        self.bind("<Control-minus>", lambda _e: self._step_ui_scale(-0.10))
        self.bind("<Control-KP_Subtract>", lambda _e: self._step_ui_scale(-0.10))
        self.bind("<Control-0>", lambda _e: self.apply_ui_scale(1.0))

        self.monitor.start()
        self.automation_runner.start()
        if cfg.get("proxy_auto_start"):
            proxy_host = str(cfg.get("proxy_host") or "0.0.0.0")
            proxy_port = int(cfg.get("proxy_port") or 11435)
            proxy_auth = bool(cfg.get("proxy_require_auth", True))
            proxy_key = config.get_or_create_proxy_api_key()
            run_in_thread(
                lambda: self.api_proxy.start(
                    host=proxy_host,
                    port=proxy_port,
                    require_auth=proxy_auth,
                    api_key=proxy_key,
                ),
                on_error=lambda exc: self._on_proxy_state(False, str(exc)),
            )
        self.protocol("WM_DELETE_WINDOW", self._on_window_close_request)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def navigate(self, view_name: str) -> None:
        """Switch the content area to *view_name*."""
        if view_name == self._current_view:
            return

        if self._current_view and self._current_view in self._views:
            self._views[self._current_view].grid_forget()

        target = view_name
        if target in self._views:
            self._views[target].grid(row=0, column=0, sticky="nsew")
            self._current_view = target

            if target == "Models":
                self._views["Models"].refresh()
            elif target == "Chat":
                self._views["Chat"].refresh_models()
            elif target == "Brainstorm":
                self._views["Brainstorm"].refresh_models()
                self._views["Brainstorm"].on_activated()
            elif target == "MCP":
                self._views["MCP"].refresh()
            elif target == "Automations":
                self._views["Automations"].refresh()
            elif target == "Benchmark":
                self._views["Benchmark"].refresh_models()
            elif target == "Remote":
                self._views["Remote"].refresh_models()
            elif target == "Settings":
                self._views["Settings"].refresh_profiles()
            elif target == "Dashboard":
                self._views["Dashboard"].refresh_profiles()

        if view_name in ("Dashboard", "Models", "Running", "Chat", "Brainstorm", "MCP", "Automations", "Benchmark", "Remote", "Settings"):
            self._sidebar._set_active(view_name)

    def show_model_detail(self, name: str) -> None:
        """Navigate to the model detail view for a specific model."""
        self.navigate("ModelDetail")
        self._views["ModelDetail"].load_model(name)

    def open_create_model_dialog(
        self,
        base_model: str | None = None,
        edit_existing: bool = False,
        initial_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Open the Custom Model Variant Builder modal from any view."""
        status = getattr(self.monitor, "last_status", None)
        available = status.all_models if (status and status.all_models) else []

        def _on_created(new_name: str, launch_after: bool) -> None:
            self.refresh_status()
            if "Models" in self._views:
                self._views["Models"].refresh()
            if launch_after:
                def _preload():
                    ctx = config.get_model_config(new_name).get("num_ctx")
                    ka = config.get_model_config(new_name).get("keep_alive", "1h")
                    self.model_manager.launch_model(new_name, num_ctx=ctx, keep_alive=ka)

                run_in_thread(
                    _preload,
                    on_success=lambda _: self._post_ui(self.refresh_status),
                )

        CreateModelDialog(
            self,
            manager=self.model_manager,
            available_models=available,
            base_model=base_model,
            edit_existing=edit_existing,
            initial_overrides=initial_overrides,
            on_created=_on_created,
        )

    # ------------------------------------------------------------------
    # Status updates
    # ------------------------------------------------------------------

    def _post_ui(self, fn) -> None:
        if getattr(self, "_closing", False) is True:
            return
        try:
            self.after(0, lambda: (getattr(self, "_closing", False) is not True) and self.winfo_exists() and fn())
        except (RuntimeError, tk.TclError):
            pass

    def update_context_status(self, text: str, color: str | tuple[str, str] | None = None) -> None:
        """Update the compact context window usage label in the bottom status bar."""
        if not hasattr(self, "_status_context") or getattr(self, "_closing", False):
            return
        kwargs: dict[str, Any] = {"text": text}
        if color is not None:
            kwargs["text_color"] = color
        self._status_context.configure(**kwargs)

    def _on_status_update(self, status: ServerStatus) -> None:
        """Called from StatusMonitor thread — marshal to main thread."""
        self._post_ui(lambda s=status: self._apply_status(s))

    def _apply_status(self, status: ServerStatus) -> None:
        """Update all views with the latest status."""
        self._sidebar.update_counts(status.model_count, status.running_count)

        if status.is_online:
            self._status_badge.set_status("online", "Online")
            ver = f"v{status.version}" if status.version else ""

            if status.running_models:
                active_parts = []
                for rm in status.running_models:
                    d_name = rm.nickname or rm.name.split("/")[-1].split(":")[0]
                    meta_parts: list[str] = []
                    if rm.active_context_length:
                        meta_parts.append(f"{format_ctx_short(rm.active_context_length)} ctx")
                    mem_str = format_active_model_memory(rm.vram_size, rm.ram_size)
                    if mem_str:
                        meta_parts.append(mem_str)
                    if meta_parts:
                        active_parts.append(f"{d_name} ({' · '.join(meta_parts)})")
                    else:
                        active_parts.append(d_name)
                active_str = " · ".join(active_parts)
                info = f"⚡ Active: {active_str}   |   {status.model_count} models   ·   {status.total_disk_usage}   ·   {ver}"
            else:
                info = f"{status.model_count} models   ·   0 running   ·   {status.total_disk_usage}   ·   {ver}"

            if self.api_proxy.is_running:
                info = f"🌐 API :{self.api_proxy.port}   |   {info}"

            self._set_status_info(info)

            if not self._startup_profile_applied:
                self._startup_profile_applied = True
                startup_prof = config.get("startup_profile")
                if startup_prof and startup_prof in config.get_profiles():
                    run_in_thread(
                        lambda: self.model_manager.apply_profile(startup_prof),
                        on_success=lambda _: self._post_ui(self.refresh_status),
                    )
        else:
            self._status_badge.set_status("offline", "Offline")
            if self.api_proxy.is_running:
                self._set_status_info(f"🌐 API :{self.api_proxy.port}   |   Ollama server not reachable")
            else:
                self._set_status_info("Ollama server not reachable")

        if "Dashboard" in self._views:
            self._views["Dashboard"].update_status(status)
        if "Running" in self._views:
            self._views["Running"].update_status(status)
        if "Chat" in self._views:
            self._views["Chat"].on_status_update(status)
        if "Brainstorm" in self._views:
            self._views["Brainstorm"].on_status_update(status)

    def _on_proxy_log(self, entry: ProxyLogEntry) -> None:
        """Called from proxy worker thread — marshal log entry to main thread."""
        self._post_ui(lambda e=entry: "Remote" in self._views and self._views["Remote"].on_proxy_log(e))

    def _on_proxy_state(self, running: bool, error: str = "") -> None:
        """Called from proxy lifecycle — marshal state change to main thread."""
        def _apply() -> None:
            if "Remote" in self._views:
                self._views["Remote"].on_proxy_state(running, error)
            last = getattr(self.monitor, "last_status", None)
            if last is not None:
                self._apply_status(last)

        self._post_ui(_apply)

    def _handle_gateway_mcp(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Expose Ollama GUI's self-management and MCP tools over POST /mcp."""
        if method == "tools/list":
            raw_tools = self._gateway_tools.get_ollama_tools(
                include_files=False,
                include_web=False,
                include_self=True,
                include_mcp=True,
            )
            mcp_tools: list[dict[str, Any]] = []
            for item in raw_tools:
                fn = item.get("function") or {}
                mcp_tools.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "inputSchema": fn.get("parameters") or {"type": "object", "properties": {}},
                    }
                )
            return {"tools": mcp_tools}

        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            res = self._gateway_tools.execute(name, args)
            return {
                "content": [{"type": "text", "text": res.output}],
                "isError": not res.ok,
            }

        return {}

    def refresh_status(self) -> None:
        """Force an immediate status refresh."""
        self.monitor.force_refresh()

    # ------------------------------------------------------------------
    # Settings & scaling callbacks
    # ------------------------------------------------------------------

    def _apply_startup_geometry(self, width: int, height: int) -> None:
        """Clamp startup window geometry so it fits comfortably within the active monitor."""
        try:
            self.update_idletasks()
            mon_left, mon_top, mon_right, mon_bottom = theme.get_monitor_work_area(
                self, self.winfo_pointerx(), self.winfo_pointery()
            )
            win_scale = self._get_window_scaling() if hasattr(self, "_get_window_scaling") else 1.0
            win_scale = max(0.5, float(win_scale))
            max_w = max(960, int((mon_right - mon_left - 24) / win_scale))
            max_h = max(620, int((mon_bottom - mon_top - 24) / win_scale))
            w = max(960, min(int(width), max_w))
            h = max(620, min(int(height), max_h))
        except Exception:
            w = max(960, int(width))
            h = max(620, int(height))
        self.geometry(f"{w}x{h}")

    def _set_status_info(self, full_text: str) -> None:
        """Display *full_text* in the status bar, truncating cleanly with a tooltip if long."""
        if len(full_text) > 95:
            display = full_text[:94] + "…"
            self._status_info_tooltip.text = full_text
        else:
            display = full_text
            self._status_info_tooltip.text = ""
        self._status_info.configure(text=display)

    def _step_ui_scale(self, delta: float) -> str:
        """Increment/decrement UI scale by *delta* from a keyboard shortcut."""
        if getattr(self, "_closing", False):
            return "break"
        current = float(config.get("ui_scale") or 1.0)
        self.apply_ui_scale(current + delta)
        return "break"

    def apply_ui_scale(self, scale: float) -> float:
        """Clamp, persist, and apply live UI scaling across CTk and raw Tk widgets."""
        clamped = round(max(0.85, min(1.6, float(scale))), 2)
        config.save({"ui_scale": clamped})
        ctk.set_widget_scaling(clamped)
        self.on_theme_changed()
        if "Settings" in self._views and hasattr(self._views["Settings"], "set_ui_scale_display"):
            self._views["Settings"].set_ui_scale_display(clamped)
        return clamped

    def on_theme_changed(self) -> None:
        """Notify views with raw Tk text tags to refresh colors after appearance change."""
        if "Chat" in self._views:
            self._views["Chat"].apply_theme_tags()
        if "Brainstorm" in self._views:
            self._views["Brainstorm"].apply_theme_tags()
        if "Benchmark" in self._views:
            self._views["Benchmark"].apply_theme_tags()

    def update_server_url(self, url: str) -> None:
        """Recreate the client and manager when the server URL changes."""
        self.client = OllamaClient(url)
        self.model_manager = ModelManager(self.client)
        self.monitor.stop()
        self.monitor = StatusMonitor(
            client=self.client,
            on_status=self._on_status_update,
            interval=config.get("refresh_interval"),
        )
        self.monitor.start()
        self.automation_runner.start()

        if self._current_view == "Models":
            self._views["Models"].refresh()
        elif self._current_view == "Chat":
            self._views["Chat"].refresh_models()
        elif self._current_view == "Brainstorm":
            self._views["Brainstorm"].refresh_models()
        elif self._current_view == "Benchmark":
            self._views["Benchmark"].refresh_models()

    # ------------------------------------------------------------------
    # System Tray & Cleanup
    # ------------------------------------------------------------------

    def _on_window_close_request(self) -> None:
        """Minimize to system tray when enabled, otherwise exit cleanly."""
        if bool(config.get("minimize_to_tray")) and self._tray.is_available():
            if self._tray.start():
                self.withdraw()
                return
        self._on_close()

    def restore_from_tray(self, navigate_to: str | None = None) -> None:
        """Restore the hidden window from the system tray on the Tk main thread."""
        def _apply() -> None:
            self._tray.stop()
            self.deiconify()
            self.lift()
            self.focus_force()
            if navigate_to:
                self.navigate(navigate_to)

        self._post_ui(_apply)

    def _on_close(self) -> None:
        """Persist logical window size and shut down cleanly."""
        self._closing = True
        try:
            geom = self.geometry()
            size_part = geom.split("+", 1)[0].split("-", 1)[0]
            w_str, h_str = size_part.split("x", 1)
            w, h = int(w_str), int(h_str)
            if w > 200 and h > 200:
                config.save({"window_width": w, "window_height": h})
        except Exception:
            try:
                scale = self._get_window_scaling() if hasattr(self, "_get_window_scaling") else 1.0
                w = round(self.winfo_width() / max(0.5, float(scale)))
                h = round(self.winfo_height() / max(0.5, float(scale)))
                if w > 200 and h > 200:
                    config.save({"window_width": w, "window_height": h})
            except Exception:
                pass
        self._tray.stop()
        if "Brainstorm" in self._views:
            self._views["Brainstorm"].shutdown()
        self.automation_runner.stop()
        self.mcp_manager.shutdown_all()
        self.api_proxy.stop()
        self.monitor.stop()
        self.destroy()


def main() -> None:
    """Entry point."""
    app = OllamaGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
