"""Full-page MCP (Model Context Protocol) server management view."""

from __future__ import annotations

import json
import shlex
import tkinter as tk
from typing import Any

import customtkinter as ctk

from ollama_gui.services.mcp_manager import MCP_PRESETS, MCPManager, MCPServerConfig
from ollama_gui.utils import icons, theme
from ollama_gui.utils.formatting import truncate
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.mcp_dialog import _AutoDetectMCPDialog, _ImportMCPJsonDialog


class MCPView(ctk.CTkFrame):
    """Full-page view to configure, test, inspect, and manage MCP servers."""

    def __init__(self, master, app=None, **kwargs) -> None:
        super().__init__(master, fg_color=theme.BG, corner_radius=0, **kwargs)
        self._app = app
        self._closing = False
        self._mcp: MCPManager = getattr(app, "mcp_manager", None) or MCPManager()
        self._form_visible = False
        self._expanded_tools: set[str] = set()
        self._expanded_logs: set[str] = set()

        self._build_ui()
        self.refresh()

    def _post_ui(self, fn) -> None:
        if getattr(self, "_closing", False) is True:
            return
        try:
            self.after(0, lambda: (getattr(self, "_closing", False) is not True) and self.winfo_exists() and fn())
        except (RuntimeError, tk.TclError):
            pass

    def destroy(self) -> None:
        self._closing = True
        super().destroy()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Row 0: Header + Action Toolbar
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=28, pady=(24, 10))
        hdr.grid_columnconfigure(0, weight=1)

        title_col = ctk.CTkFrame(hdr, fg_color="transparent")
        title_col.grid(row=0, column=0, sticky="ew")

        ctk.CTkLabel(
            title_col,
            text="  MCP Servers",
            image=icons.get_icon("mcp", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text="Manage external STDIO and HTTP Model Context Protocol tool servers for Brainstorm.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=760,
        ).pack(anchor="w", pady=(2, 0))

        toolbar = ctk.CTkFrame(hdr, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="w", pady=(10, 0))

        self._preset_var = ctk.StringVar(value="Presets...")
        self._preset_menu = ctk.CTkOptionMenu(
            toolbar,
            variable=self._preset_var,
            values=["Presets...", *MCP_PRESETS.keys()],
            width=126,
            height=32,
            corner_radius=8,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_preset_selected,
        )
        self._preset_menu.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="Auto-Detect",
            image=icons.get_icon("search", size=15, tone="default"),
            compound="left",
            width=124,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._open_autodetect_dialog,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="Import JSON",
            width=102,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._open_import_dialog,
        ).pack(side="left", padx=(0, 8))

        self._toggle_form_btn = ctk.CTkButton(
            toolbar,
            text="Add Server",
            image=icons.get_icon("plus", size=15, tone="on_accent"),
            compound="left",
            width=118,
            height=32,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._toggle_add_form,
        )
        self._toggle_form_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            toolbar,
            text="Refresh",
            image=icons.get_icon("refresh", size=15, tone="default"),
            compound="left",
            width=96,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self.refresh,
        ).pack(side="left")

        # Row 1: Collapsible Add Server Form (hidden initially)
        self._form_frame = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._build_add_form()

        # Row 2: Feedback & Config Path Bar
        status_row = ctk.CTkFrame(self, fg_color="transparent")
        status_row.grid(row=2, column=0, sticky="ew", padx=28, pady=(0, 8))
        status_row.grid_columnconfigure(0, weight=1)

        self._feedback_lbl = ctk.CTkLabel(
            status_row,
            text="Ready.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self._feedback_lbl.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            status_row,
            text=f"Config: {self._mcp.config_path}",
            font=theme.font(theme.FONT_MICRO),
            text_color=theme.TEXT_DIM,
            anchor="e",
        ).grid(row=0, column=1, sticky="e")

        # Row 3: Scrollable Server Cards
        self._list_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=theme.BG,
            corner_radius=0,
        )
        self._list_frame.grid(row=3, column=0, sticky="nsew", padx=24, pady=(0, 18))
        self._list_frame.grid_columnconfigure(0, weight=1)

    def _build_add_form(self) -> None:
        self._form_frame.grid_columnconfigure((1, 3), weight=1)

        ctk.CTkLabel(
            self._form_frame, text="Name", font=theme.font(theme.FONT_CAPTION), text_color=theme.TEXT_DIM
        ).grid(row=0, column=0, padx=(14, 6), pady=(12, 6), sticky="w")
        self._name_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="e.g. filesystem",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._name_entry.grid(row=0, column=1, padx=(0, 12), pady=(12, 6), sticky="ew")

        ctk.CTkLabel(
            self._form_frame,
            text="Transport",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).grid(row=0, column=2, padx=(4, 6), pady=(12, 6), sticky="w")
        self._transport_var = ctk.StringVar(value="stdio")
        ctk.CTkOptionMenu(
            self._form_frame,
            variable=self._transport_var,
            values=["stdio", "http"],
            width=110,
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=3, padx=(0, 14), pady=(12, 6), sticky="w")

        ctk.CTkLabel(
            self._form_frame, text="Command", font=theme.font(theme.FONT_CAPTION), text_color=theme.TEXT_DIM
        ).grid(row=1, column=0, padx=(14, 6), pady=6, sticky="w")
        self._cmd_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="npx / uvx / python",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._cmd_entry.grid(row=1, column=1, padx=(0, 12), pady=6, sticky="ew")

        ctk.CTkLabel(
            self._form_frame, text="Args", font=theme.font(theme.FONT_CAPTION), text_color=theme.TEXT_DIM
        ).grid(row=1, column=2, padx=(4, 6), pady=6, sticky="w")
        self._args_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="-y @modelcontextprotocol/server-filesystem .",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._args_entry.grid(row=1, column=3, padx=(0, 14), pady=6, sticky="ew")

        ctk.CTkLabel(
            self._form_frame, text="URL", font=theme.font(theme.FONT_CAPTION), text_color=theme.TEXT_DIM
        ).grid(row=2, column=0, padx=(14, 6), pady=(6, 12), sticky="w")
        self._url_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="http://127.0.0.1:8188/mcp (for http transport)",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._url_entry.grid(
            row=2, column=1, columnspan=2, padx=(0, 12), pady=(6, 12), sticky="ew"
        )

        ctk.CTkButton(
            self._form_frame,
            text="Save Server",
            image=icons.get_icon("check", size=15, tone="on_accent"),
            compound="left",
            width=124,
            height=30,
            corner_radius=8,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._save_new_server,
        ).grid(row=2, column=3, padx=(0, 14), pady=(6, 12), sticky="e")

    # ------------------------------------------------------------------
    # Actions & Form Handling
    # ------------------------------------------------------------------

    def _toggle_add_form(self) -> None:
        self._form_visible = not self._form_visible
        if self._form_visible:
            self._form_frame.grid(row=1, column=0, sticky="ew", padx=28, pady=(0, 10))
            self._toggle_form_btn.configure(
                text="Close Form",
                image=icons.get_icon("close", size=15, tone="on_accent"),
            )
        else:
            self._form_frame.grid_forget()
            self._toggle_form_btn.configure(
                text="Add Server",
                image=icons.get_icon("plus", size=15, tone="on_accent"),
            )

    def _set_feedback(self, text: str, color: str | tuple[str, str] | None = None) -> None:
        if not self.winfo_exists():
            return
        self._feedback_lbl.configure(text=text, text_color=color or theme.TEXT_DIM)

    @staticmethod
    def _parse_args(raw: str) -> list[str]:
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except json.JSONDecodeError:
                pass
        try:
            return shlex.split(text, posix=False)
        except ValueError:
            return text.split()

    def _save_new_server(self) -> None:
        name = self._name_entry.get().strip()
        transport = self._transport_var.get().strip().lower()
        command = self._cmd_entry.get().strip()
        args = self._parse_args(self._args_entry.get())
        url = self._url_entry.get().strip()

        if not name:
            self._set_feedback("Server name is required.", theme.RED)
            return
        if transport == "stdio" and not command:
            self._set_feedback("STDIO servers require a command.", theme.RED)
            return
        if transport == "http" and not url:
            self._set_feedback("HTTP servers require a URL.", theme.RED)
            return

        try:
            self._mcp.add_server(
                name=name,
                transport=transport,
                command=command,
                args=args,
                url=url,
                enabled=True,
            )
        except Exception as exc:
            self._set_feedback(f"Failed to save server: {exc}", theme.RED)
            return

        self._name_entry.delete(0, "end")
        self._cmd_entry.delete(0, "end")
        self._args_entry.delete(0, "end")
        self._url_entry.delete(0, "end")
        if self._form_visible:
            self._toggle_add_form()
        self._set_feedback(
            f"Saved MCP server '{name}'. Click Connect / Test to start it.", theme.GREEN
        )
        self.refresh()

    def _on_preset_selected(self, choice: str) -> None:
        self._preset_var.set("Presets...")
        if choice not in MCP_PRESETS:
            return
        preset = MCP_PRESETS[choice]
        self._mcp.add_server(
            name=choice,
            transport=str(preset.get("transport", "stdio")),
            command=str(preset.get("command", "")),
            args=list(preset.get("args") or []),
            url=str(preset.get("url", "")),
            env=dict(preset.get("env") or {}),
            headers=dict(preset.get("headers") or {}),
            enabled=bool(preset.get("enabled", True)),
        )
        self._set_feedback(f"Added preset '{choice}'.", theme.GREEN)
        self.refresh()

    def _open_import_dialog(self) -> None:
        def _on_done(imported: list[str]) -> None:
            self._set_feedback(
                f"Imported {len(imported)} server(s): {', '.join(imported)}", theme.GREEN
            )
            self.refresh()

        _ImportMCPJsonDialog(self, self._mcp, on_imported=_on_done)

    def _open_autodetect_dialog(self) -> None:
        _AutoDetectMCPDialog(self, self._mcp, on_imported=self.refresh)

    # ------------------------------------------------------------------
    # Server List & Cards
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Reload and render all configured MCP server cards."""
        if not self.winfo_exists():
            return
        for child in self._list_frame.winfo_children():
            child.destroy()

        servers = self._mcp.list_servers()
        if not servers:
            empty = ctk.CTkFrame(
                self._list_frame,
                fg_color=theme.CARD_BG,
                corner_radius=10,
                border_width=1,
                border_color=theme.BORDER,
            )
            empty.grid(row=0, column=0, sticky="ew", padx=4, pady=24)
            ctk.CTkLabel(
                empty,
                text=(
                    "No MCP servers configured yet.\n"
                    "Use 'Add Server', 'Presets...', or 'Import JSON' above to add one."
                ),
                font=theme.font(theme.FONT_BODY),
                text_color=theme.TEXT_DIM,
                justify="center",
            ).pack(pady=42, padx=24)
            return

        for idx, cfg in enumerate(servers):
            self._render_server_card(idx, cfg)

    def _render_server_card(self, row_idx: int, cfg: MCPServerConfig) -> None:
        status: dict[str, Any] = self._mcp.get_server_status(cfg.name)
        connected = bool(status.get("connected"))
        tool_count = int(status.get("tool_count") or 0)
        last_error = str(status.get("last_error") or "")
        stderr_tail: list[str] = list(status.get("stderr_tail") or [])

        card = ctk.CTkFrame(
            self._list_frame,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        card.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=5)
        card.grid_columnconfigure(0, weight=1)

        # Top row: info (left) + controls (right)
        top_row = ctk.CTkFrame(card, fg_color="transparent")
        top_row.grid(row=0, column=0, sticky="ew", padx=14, pady=12)
        top_row.grid_columnconfigure(0, weight=1)

        info = ctk.CTkFrame(top_row, fg_color="transparent")
        info.grid(row=0, column=0, sticky="ew")

        title_row = ctk.CTkFrame(info, fg_color="transparent")
        title_row.pack(fill="x")

        ctk.CTkLabel(
            title_row,
            text=cfg.name,
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")

        ctk.CTkLabel(
            title_row,
            text=cfg.transport.upper(),
            font=theme.font(theme.FONT_MICRO, "bold"),
            text_color=theme.BLUE,
            fg_color=theme.SURFACE,
            corner_radius=4,
            padx=7,
            pady=1,
        ).pack(side="left", padx=(8, 0))

        # Status dot + label
        if connected:
            status_text = "● Connected"
            status_color = theme.GREEN
        elif last_error:
            status_text = f"● Error: {truncate(last_error, 64)}"
            status_color = theme.RED
        elif not cfg.enabled:
            status_text = "○ Disabled"
            status_color = theme.TEXT_DIM
        else:
            status_text = "○ Disconnected"
            status_color = theme.TEXT_DIM

        ctk.CTkLabel(
            title_row,
            text=status_text,
            font=theme.font(theme.FONT_CAPTION),
            text_color=status_color,
        ).pack(side="left", padx=(10, 0))

        # Tool count pill
        pill_text = f"{tool_count} tool{'s' if tool_count != 1 else ''}"
        ctk.CTkLabel(
            title_row,
            text=pill_text,
            font=theme.font(theme.FONT_MICRO, "bold"),
            text_color=theme.GREEN if connected and tool_count > 0 else theme.TEXT_DIM,
            fg_color=theme.SURFACE,
            corner_radius=10,
            padx=8,
            pady=1,
        ).pack(side="left", padx=(8, 0))

        endpoint = (
            cfg.url
            if cfg.transport == "http"
            else f"{cfg.command} {' '.join(cfg.args)}".strip()
        )
        ctk.CTkLabel(
            info,
            text=truncate(endpoint or "(no command/url)", 96),
            font=theme.font(theme.FONT_CAPTION, mono=True),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        # Controls
        ctrl = ctk.CTkFrame(top_row, fg_color="transparent")
        ctrl.grid(row=0, column=1, sticky="e", padx=(12, 0))

        enabled_var = ctk.BooleanVar(value=cfg.enabled)
        ctk.CTkSwitch(
            ctrl,
            text="",
            variable=enabled_var,
            width=40,
            switch_width=34,
            switch_height=18,
            progress_color=theme.GREEN,
            command=lambda n=cfg.name, v=enabled_var: self._on_toggle_server(n, bool(v.get())),
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            ctrl,
            text="Reconnect" if connected else "Connect / Test",
            width=114,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda n=cfg.name: self._on_connect_server(n),
        ).pack(side="left", padx=(0, 6))

        tools_open = cfg.name in self._expanded_tools
        ctk.CTkButton(
            ctrl,
            text="Hide Tools" if tools_open else "Inspect Tools",
            width=102,
            height=28,
            corner_radius=7,
            fg_color=theme.BLUE_BTN if tools_open else theme.SURFACE,
            hover_color=theme.BLUE_BTN_HOVER if tools_open else theme.SURFACE_HOVER,
            text_color="#ffffff" if tools_open else theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda n=cfg.name: self._toggle_tools_panel(n),
        ).pack(side="left", padx=(0, 6))

        logs_open = cfg.name in self._expanded_logs
        ctk.CTkButton(
            ctrl,
            text="Hide Logs" if logs_open else "Logs",
            width=80,
            height=28,
            corner_radius=7,
            fg_color=theme.BLUE_BTN if logs_open else theme.SURFACE,
            hover_color=theme.BLUE_BTN_HOVER if logs_open else theme.SURFACE_HOVER,
            text_color="#ffffff" if logs_open else theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda n=cfg.name: self._toggle_logs_panel(n),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            ctrl,
            text="Remove",
            image=icons.get_icon("trash", size=14, tone="on_accent"),
            compound="left",
            width=86,
            height=28,
            corner_radius=7,
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda n=cfg.name: self._on_remove_server(n),
        ).pack(side="left")

        # Expandable Tools Inspector
        next_row = 1
        if tools_open:
            tools_box = ctk.CTkFrame(
                card,
                fg_color=theme.SURFACE,
                corner_radius=8,
                border_width=1,
                border_color=theme.BORDER,
            )
            tools_box.grid(row=next_row, column=0, sticky="ew", padx=14, pady=(0, 10))
            next_row += 1

            tools = list(getattr(self._mcp, "_tools_by_server", {}).get(cfg.name, []))
            if not connected:
                ctk.CTkLabel(
                    tools_box,
                    text="Server is not connected. Click 'Connect / Test' to discover tools.",
                    font=theme.font(theme.FONT_CAPTION),
                    text_color=theme.TEXT_DIM,
                    anchor="w",
                ).pack(fill="x", padx=12, pady=8)
            elif not tools:
                ctk.CTkLabel(
                    tools_box,
                    text="Connected, but this server exposed 0 tools.",
                    font=theme.font(theme.FONT_CAPTION),
                    text_color=theme.TEXT_DIM,
                    anchor="w",
                ).pack(fill="x", padx=12, pady=8)
            else:
                ctk.CTkLabel(
                    tools_box,
                    text=f"Discovered Tools ({len(tools)})",
                    font=theme.font(theme.FONT_CAPTION, "bold"),
                    text_color=theme.TEXT,
                    anchor="w",
                ).pack(fill="x", padx=12, pady=(8, 4))
                for tool in tools:
                    t_name = str(tool.get("name") or "")
                    t_desc = str(tool.get("description") or "No description.")
                    t_row = ctk.CTkFrame(tools_box, fg_color="transparent")
                    t_row.pack(fill="x", padx=12, pady=2)
                    ctk.CTkLabel(
                        t_row,
                        text=f"• {t_name}",
                        font=theme.font(theme.FONT_CAPTION, "bold", mono=True),
                        text_color=theme.BLUE,
                        anchor="w",
                    ).pack(side="left", padx=(0, 8))
                    ctk.CTkLabel(
                        t_row,
                        text=truncate(t_desc, 110),
                        font=theme.font(theme.FONT_CAPTION),
                        text_color=theme.TEXT_DIM,
                        anchor="w",
                    ).pack(side="left", fill="x", expand=True)
                ctk.CTkFrame(tools_box, height=6, fg_color="transparent").pack()

        # Expandable Logs Panel
        if logs_open:
            logs_box = ctk.CTkFrame(
                card,
                fg_color=theme.SURFACE,
                corner_radius=8,
                border_width=1,
                border_color=theme.BORDER,
            )
            logs_box.grid(row=next_row, column=0, sticky="ew", padx=14, pady=(0, 12))

            ctk.CTkLabel(
                logs_box,
                text="Server stderr logs (tail)",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=theme.TEXT,
                anchor="w",
            ).pack(fill="x", padx=12, pady=(8, 4))

            log_text = "\n".join(stderr_tail) if stderr_tail else "(No stderr output recorded.)"
            textbox = ctk.CTkTextbox(
                logs_box,
                height=min(160, max(54, 18 * max(1, len(stderr_tail)))),
                fg_color=theme.INPUT_BG,
                border_color=theme.BORDER,
                border_width=1,
                corner_radius=6,
                text_color=theme.TEXT_DIM,
                font=theme.font(theme.FONT_CAPTION, mono=True),
                wrap="word",
            )
            textbox.pack(fill="x", padx=12, pady=(0, 10))
            textbox.insert("1.0", log_text)
            textbox.configure(state="disabled")

    # ------------------------------------------------------------------
    # Server Card Callbacks
    # ------------------------------------------------------------------

    def _toggle_tools_panel(self, name: str) -> None:
        if name in self._expanded_tools:
            self._expanded_tools.discard(name)
        else:
            self._expanded_tools.add(name)
        self.refresh()

    def _toggle_logs_panel(self, name: str) -> None:
        if name in self._expanded_logs:
            self._expanded_logs.discard(name)
        else:
            self._expanded_logs.add(name)
        self.refresh()

    def _on_toggle_server(self, name: str, enabled: bool) -> None:
        self._mcp.toggle_server(name, enabled)
        self._set_feedback(f"{'Enabled' if enabled else 'Disabled'} '{name}'.")
        self.refresh()

    def _on_remove_server(self, name: str) -> None:
        self._expanded_tools.discard(name)
        self._expanded_logs.discard(name)
        self._mcp.remove_server(name)
        self._set_feedback(f"Removed '{name}'.")
        self.refresh()

    def _on_connect_server(self, name: str) -> None:
        self._set_feedback(f"Connecting to '{name}'...", theme.BLUE)

        def _work() -> tuple[bool, str]:
            return self._mcp.start_server(name)

        def _done(res: tuple[bool, str]) -> None:
            ok, msg = res
            self._post_ui(
                lambda: (
                    self._set_feedback(
                        f"{'✓' if ok else '❌'} {name}: {msg}",
                        theme.GREEN if ok else theme.RED,
                    ),
                    self.refresh(),
                )
            )

        def _err(exc: Exception) -> None:
            err_msg = str(exc)
            self._post_ui(
                lambda msg=err_msg: (
                    self._set_feedback(f"❌ {name}: {msg}", theme.RED),
                    self.refresh(),
                )
            )

        run_in_thread(_work, on_success=_done, on_error=_err)
