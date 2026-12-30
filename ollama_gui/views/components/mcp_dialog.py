"""Modal dialog for managing MCP (Model Context Protocol) servers."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.services.mcp_manager import (
    MCP_PRESETS,
    MCPManager,
    MCPServerConfig,
    discover_local_mcp_configs,
)
from ollama_gui.utils import theme
from ollama_gui.utils.formatting import truncate
from ollama_gui.utils.threading_utils import run_in_thread


class _ImportMCPJsonDialog(ctk.CTkToplevel):
    """Sub-modal for pasting or loading an ``mcpServers`` JSON configuration."""

    def __init__(self, master, mcp_manager: MCPManager, on_imported) -> None:
        super().__init__(master)
        self.title("Import MCP JSON")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self.destroy())

        self._mcp = mcp_manager
        self._on_imported = on_imported

        ctk.CTkLabel(
            self,
            text="Paste Claude Desktop / Cursor / Antigravity mcpServers JSON or load a .json file:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(fill="x", padx=16, pady=(14, 6))

        self._textbox = ctk.CTkTextbox(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="none",
        )
        self._textbox.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self._textbox.insert(
            "1.0",
            '{\n  "mcpServers": {\n    \n  }\n}',
        )

        self._err_lbl = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=theme.RED,
            anchor="w",
        )
        self._err_lbl.pack(fill="x", padx=16, pady=(0, 6))

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkButton(
            btn_row,
            text="Browse .json...",
            width=110,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._browse_file,
        ).pack(side="left")

        ctk.CTkButton(
            btn_row,
            text="Import",
            width=90,
            height=30,
            corner_radius=7,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._do_import,
        ).pack(side="right")

        ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=80,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self.destroy,
        ).pack(side="right", padx=(0, 8))

        theme.center_window(self, master, 540, 380)

    def _browse_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select MCP JSON Config",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8")
            self._textbox.delete("1.0", "end")
            self._textbox.insert("1.0", content)
            self._err_lbl.configure(text="")
        except OSError as exc:
            self._err_lbl.configure(text=f"Could not read file: {exc}")

    def _do_import(self) -> None:
        raw = self._textbox.get("1.0", "end").strip()
        try:
            imported = self._mcp.import_from_json(raw)
        except Exception as exc:
            self._err_lbl.configure(text=f"Import failed: {exc}")
            return
        if not imported:
            self._err_lbl.configure(text="No valid server entries found in JSON.")
            return
        if self._on_imported:
            self._on_imported(imported)
        self.destroy()


class _AutoDetectMCPDialog(ctk.CTkToplevel):
    """Modal dialog for 1-click discovery and import of local MCP server configs."""

    def __init__(
        self,
        master,
        mcp_manager: MCPManager,
        on_imported: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Auto-Detect Local MCP Servers")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self.destroy())

        self._mcp = mcp_manager
        self._on_imported = on_imported
        self._selections: list[tuple[ctk.BooleanVar, MCPServerConfig]] = []

        self._build_ui()
        theme.center_window(self, master, 640, 500)
        self._start_scan()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            hdr,
            text="🔍 Auto-Detect Local MCP Servers",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        self._status_lbl = ctk.CTkLabel(
            self,
            text="Scanning Antigravity, Claude Desktop, Cursor, and Windsurf configs...",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self._status_lbl.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 8))

        self._list_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=theme.BG,
            corner_radius=0,
        )
        self._list_frame.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 8))
        self._list_frame.grid_columnconfigure(0, weight=1)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 14))

        self._import_btn = ctk.CTkButton(
            footer,
            text="Import Selected",
            width=124,
            height=30,
            corner_radius=7,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            state="disabled",
            command=self._import_selected,
        )
        self._import_btn.pack(side="right")

        ctk.CTkButton(
            footer,
            text="Cancel",
            width=82,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self.destroy,
        ).pack(side="right", padx=(0, 8))

    def _start_scan(self) -> None:
        def _on_success(items: list[dict[str, Any]]) -> None:
            if self.winfo_exists():
                self.after(0, lambda: self._populate_results(items))

        def _on_error(exc: Exception) -> None:
            if self.winfo_exists():
                self.after(0, lambda: self._show_error(str(exc)))

        run_in_thread(discover_local_mcp_configs, on_success=_on_success, on_error=_on_error)

    def _show_error(self, msg: str) -> None:
        if not self.winfo_exists():
            return
        self._status_lbl.configure(text=f"Scan failed: {msg}", text_color=theme.RED)

    def _populate_results(self, items: list[dict[str, Any]]) -> None:
        if not self.winfo_exists():
            return
        for child in self._list_frame.winfo_children():
            child.destroy()
        self._selections.clear()

        if not items:
            self._status_lbl.configure(
                text="No local MCP configurations found.",
                text_color=theme.TEXT_DIM,
            )
            ctk.CTkLabel(
                self._list_frame,
                text=(
                    "No MCP servers were found in Antigravity, Claude Desktop,\n"
                    "Cursor, or Windsurf config files on this machine."
                ),
                font=ctk.CTkFont(size=12),
                text_color=theme.TEXT_DIM,
                justify="center",
            ).grid(row=0, column=0, pady=48)
            self._import_btn.configure(state="disabled")
            return

        self._status_lbl.configure(
            text=f"Found {len(items)} server(s). Select entries to import:",
            text_color=theme.TEXT_DIM,
        )
        self._import_btn.configure(state="normal")

        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            grouped.setdefault(str(item["source"]), []).append(item)

        row_idx = 0
        for source, group_items in grouped.items():
            hdr_row = ctk.CTkFrame(self._list_frame, fg_color="transparent")
            hdr_row.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=(8, 2))
            row_idx += 1

            ctk.CTkLabel(
                hdr_row,
                text=source,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=theme.TEXT,
            ).pack(side="left")

            ctk.CTkLabel(
                hdr_row,
                text=truncate(str(group_items[0].get("path", "")), 64),
                font=ctk.CTkFont(size=10),
                text_color=theme.TEXT_DIM,
            ).pack(side="left", padx=(8, 0))

            for item in group_items:
                cfg: MCPServerConfig = item["config"]
                already_added = self._mcp.get_server(cfg.name) is not None
                var = ctk.BooleanVar(value=not already_added)
                self._selections.append((var, cfg))

                card = ctk.CTkFrame(
                    self._list_frame,
                    fg_color=theme.CARD_BG,
                    corner_radius=8,
                    border_width=1,
                    border_color=theme.BORDER,
                )
                card.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=3)
                card.grid_columnconfigure(1, weight=1)
                row_idx += 1

                ctk.CTkCheckBox(
                    card,
                    text="",
                    variable=var,
                    width=24,
                    checkbox_width=18,
                    checkbox_height=18,
                    fg_color=theme.BLUE,
                    hover_color=theme.BLUE_HOVER,
                ).grid(row=0, column=0, padx=(10, 4), pady=8, sticky="nw")

                info = ctk.CTkFrame(card, fg_color="transparent")
                info.grid(row=0, column=1, sticky="ew", padx=(0, 10), pady=8)

                title_row = ctk.CTkFrame(info, fg_color="transparent")
                title_row.pack(fill="x")

                ctk.CTkLabel(
                    title_row,
                    text=cfg.name,
                    font=ctk.CTkFont(size=12, weight="bold"),
                    text_color=theme.TEXT,
                ).pack(side="left")

                ctk.CTkLabel(
                    title_row,
                    text=cfg.transport.upper(),
                    font=ctk.CTkFont(size=9, weight="bold"),
                    text_color=theme.BLUE,
                    fg_color=theme.SURFACE,
                    corner_radius=4,
                    padx=6,
                    pady=1,
                ).pack(side="left", padx=(8, 0))

                if already_added:
                    ctk.CTkLabel(
                        title_row,
                        text="Already added",
                        font=ctk.CTkFont(size=9, weight="bold"),
                        text_color=theme.AMBER,
                        fg_color=theme.SURFACE,
                        corner_radius=4,
                        padx=6,
                        pady=1,
                    ).pack(side="left", padx=(6, 0))

                endpoint = (
                    cfg.url
                    if cfg.transport == "http"
                    else f"{cfg.command} {' '.join(cfg.args)}".strip()
                )
                ctk.CTkLabel(
                    info,
                    text=truncate(endpoint or "(no command/url)", 76),
                    font=ctk.CTkFont(family="Consolas", size=10),
                    text_color=theme.TEXT_DIM,
                    anchor="w",
                ).pack(fill="x", pady=(2, 0))

    def _import_selected(self) -> None:
        selected = [cfg for var, cfg in self._selections if var.get()]
        for cfg in selected:
            self._mcp.add_server(
                name=cfg.name,
                transport=cfg.transport,
                command=cfg.command,
                args=cfg.args,
                url=cfg.url,
                env=cfg.env,
                headers=cfg.headers,
                enabled=cfg.enabled,
            )
        if self._on_imported:
            self._on_imported()
        self.destroy()


class MCPManagerDialog(ctk.CTkToplevel):
    """Modal dialog to configure, test, enable/disable, and import MCP servers."""

    def __init__(self, master, mcp_manager: MCPManager) -> None:
        super().__init__(master)
        self.title("MCP Servers")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self.destroy())

        self._mcp = mcp_manager
        self._form_visible = False

        self._build_ui()
        self._refresh_servers()
        theme.center_window(self, master, 740, 560)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Row 0: Header & Top Actions
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 8))
        hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hdr,
            text="🔌 MCP Servers",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        actions = ctk.CTkFrame(hdr, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e")

        self._preset_var = ctk.StringVar(value="Presets...")
        self._preset_menu = ctk.CTkOptionMenu(
            actions,
            variable=self._preset_var,
            values=["Presets...", *MCP_PRESETS.keys()],
            width=120,
            height=30,
            corner_radius=7,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._on_preset_selected,
        )
        self._preset_menu.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            actions,
            text="🔍 Auto-Detect",
            width=112,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._open_autodetect_dialog,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            actions,
            text="Import JSON",
            width=96,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._open_import_dialog,
        ).pack(side="left", padx=(0, 6))

        self._toggle_form_btn = ctk.CTkButton(
            actions,
            text="+ Add Server",
            width=104,
            height=30,
            corner_radius=7,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._toggle_add_form,
        )
        self._toggle_form_btn.pack(side="left")

        # Row 1: Collapsible Add Server Form (hidden initially)
        self._form_frame = ctk.CTkFrame(
            self,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._build_add_form()

        # Row 2: Feedback / Status Bar
        self._feedback_lbl = ctk.CTkLabel(
            self,
            text="Manage external Model Context Protocol servers for Brainstorm tools.",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self._feedback_lbl.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 6))

        # Row 3: Scrollable Server List
        self._list_frame = ctk.CTkScrollableFrame(
            self,
            fg_color=theme.BG,
            corner_radius=0,
        )
        self._list_frame.grid(row=3, column=0, sticky="nsew", padx=14, pady=(0, 8))
        self._list_frame.grid_columnconfigure(0, weight=1)

        # Row 4: Footer
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, sticky="ew", padx=18, pady=(0, 14))

        ctk.CTkLabel(
            footer,
            text=f"Config: {self._mcp.config_path}",
            font=ctk.CTkFont(size=10),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(side="left")

        ctk.CTkButton(
            footer,
            text="Close",
            width=84,
            height=30,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self.destroy,
        ).pack(side="right")

    def _build_add_form(self) -> None:
        self._form_frame.grid_columnconfigure((1, 3), weight=1)

        ctk.CTkLabel(
            self._form_frame, text="Name", font=ctk.CTkFont(size=11), text_color=theme.TEXT_DIM
        ).grid(row=0, column=0, padx=(12, 6), pady=(10, 4), sticky="w")
        self._name_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="e.g. filesystem",
            height=28,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        )
        self._name_entry.grid(row=0, column=1, padx=(0, 10), pady=(10, 4), sticky="ew")

        ctk.CTkLabel(
            self._form_frame, text="Transport", font=ctk.CTkFont(size=11), text_color=theme.TEXT_DIM
        ).grid(row=0, column=2, padx=(4, 6), pady=(10, 4), sticky="w")
        self._transport_var = ctk.StringVar(value="stdio")
        ctk.CTkOptionMenu(
            self._form_frame,
            variable=self._transport_var,
            values=["stdio", "http"],
            width=110,
            height=28,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        ).grid(row=0, column=3, padx=(0, 12), pady=(10, 4), sticky="w")

        ctk.CTkLabel(
            self._form_frame, text="Command", font=ctk.CTkFont(size=11), text_color=theme.TEXT_DIM
        ).grid(row=1, column=0, padx=(12, 6), pady=4, sticky="w")
        self._cmd_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="npx / uvx / python",
            height=28,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        )
        self._cmd_entry.grid(row=1, column=1, padx=(0, 10), pady=4, sticky="ew")

        ctk.CTkLabel(
            self._form_frame, text="Args", font=ctk.CTkFont(size=11), text_color=theme.TEXT_DIM
        ).grid(row=1, column=2, padx=(4, 6), pady=4, sticky="w")
        self._args_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text='-y @modelcontextprotocol/server-filesystem .',
            height=28,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        )
        self._args_entry.grid(row=1, column=3, padx=(0, 12), pady=4, sticky="ew")

        ctk.CTkLabel(
            self._form_frame, text="URL", font=ctk.CTkFont(size=11), text_color=theme.TEXT_DIM
        ).grid(row=2, column=0, padx=(12, 6), pady=(4, 10), sticky="w")
        self._url_entry = ctk.CTkEntry(
            self._form_frame,
            placeholder_text="http://127.0.0.1:8188/mcp (for http transport)",
            height=28,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        )
        self._url_entry.grid(row=2, column=1, columnspan=2, padx=(0, 10), pady=(4, 10), sticky="ew")

        ctk.CTkButton(
            self._form_frame,
            text="Save Server",
            width=100,
            height=28,
            corner_radius=7,
            fg_color=theme.GREEN,
            hover_color=theme.GREEN_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._save_new_server,
        ).grid(row=2, column=3, padx=(0, 12), pady=(4, 10), sticky="e")

    def _toggle_add_form(self) -> None:
        self._form_visible = not self._form_visible
        if self._form_visible:
            self._form_frame.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 8))
            self._toggle_form_btn.configure(text="Close Form")
        else:
            self._form_frame.grid_forget()
            self._toggle_form_btn.configure(text="+ Add Server")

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
        self._set_feedback(f"Saved MCP server '{name}'. Click Connect / Test to start it.", theme.GREEN)
        self._refresh_servers()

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
        self._refresh_servers()

    def _open_import_dialog(self) -> None:
        def _on_done(imported: list[str]) -> None:
            self._set_feedback(f"Imported {len(imported)} server(s): {', '.join(imported)}", theme.GREEN)
            self._refresh_servers()

        _ImportMCPJsonDialog(self, self._mcp, on_imported=_on_done)

    def _open_autodetect_dialog(self) -> None:
        def _on_done() -> None:
            self._set_feedback("Auto-detected MCP servers updated.", theme.GREEN)
            self._refresh_servers()

        _AutoDetectMCPDialog(self, self._mcp, on_imported=_on_done)

    def _refresh_servers(self) -> None:
        for child in self._list_frame.winfo_children():
            child.destroy()

        servers = self._mcp.list_servers()
        if not servers:
            ctk.CTkLabel(
                self._list_frame,
                text="No MCP servers configured yet.\nUse '+ Add Server', 'Presets...', or 'Import JSON' above.",
                font=ctk.CTkFont(size=12),
                text_color=theme.TEXT_DIM,
                justify="center",
            ).grid(row=0, column=0, pady=48)
            return

        for idx, cfg in enumerate(servers):
            self._render_server_row(idx, cfg)

    def _render_server_row(self, row_idx: int, cfg: MCPServerConfig) -> None:
        status: dict[str, Any] = self._mcp.get_server_status(cfg.name)
        connected = bool(status.get("connected"))
        tool_count = int(status.get("tool_count") or 0)
        last_error = str(status.get("last_error") or "")

        card = ctk.CTkFrame(
            self._list_frame,
            fg_color=theme.CARD_BG,
            corner_radius=9,
            border_width=1,
            border_color=theme.BORDER,
        )
        card.grid(row=row_idx, column=0, sticky="ew", padx=4, pady=4)
        card.grid_columnconfigure(0, weight=1)

        info = ctk.CTkFrame(card, fg_color="transparent")
        info.grid(row=0, column=0, sticky="ew", padx=12, pady=10)

        title_row = ctk.CTkFrame(info, fg_color="transparent")
        title_row.pack(fill="x")

        ctk.CTkLabel(
            title_row,
            text=cfg.name,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=theme.TEXT,
        ).pack(side="left")

        ctk.CTkLabel(
            title_row,
            text=cfg.transport.upper(),
            font=ctk.CTkFont(size=9, weight="bold"),
            text_color=theme.BLUE,
            fg_color=theme.SURFACE,
            corner_radius=4,
            padx=6,
            pady=1,
        ).pack(side="left", padx=(8, 0))

        if connected:
            status_text = f"● Connected · {tool_count} tool{'s' if tool_count != 1 else ''}"
            status_color = theme.GREEN
        elif last_error:
            status_text = f"● Error: {truncate(last_error, 72)}"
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
            font=ctk.CTkFont(size=11),
            text_color=status_color,
        ).pack(side="left", padx=(10, 0))

        endpoint = (
            cfg.url
            if cfg.transport == "http"
            else f"{cfg.command} {' '.join(cfg.args)}".strip()
        )
        ctk.CTkLabel(
            info,
            text=truncate(endpoint or "(no command/url)", 88),
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", pady=(3, 0))

        ctrl = ctk.CTkFrame(card, fg_color="transparent")
        ctrl.grid(row=0, column=1, sticky="e", padx=12, pady=10)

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

        connect_btn = ctk.CTkButton(
            ctrl,
            text="Reconnect" if connected else "Connect / Test",
            width=108,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=lambda n=cfg.name: self._on_connect_server(n),
        )
        connect_btn.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            ctrl,
            text="Remove",
            width=70,
            height=28,
            corner_radius=7,
            fg_color=theme.RED,
            hover_color=theme.RED_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda n=cfg.name: self._on_remove_server(n),
        ).pack(side="left")

    def _on_toggle_server(self, name: str, enabled: bool) -> None:
        self._mcp.toggle_server(name, enabled)
        self._set_feedback(f"{'Enabled' if enabled else 'Disabled'} '{name}'.")
        self._refresh_servers()

    def _on_remove_server(self, name: str) -> None:
        self._mcp.remove_server(name)
        self._set_feedback(f"Removed '{name}'.")
        self._refresh_servers()

    def _on_connect_server(self, name: str) -> None:
        self._set_feedback(f"Connecting to '{name}'...", theme.BLUE)

        def _work() -> tuple[bool, str]:
            return self._mcp.start_server(name)

        def _done(res: tuple[bool, str]) -> None:
            ok, msg = res
            if self.winfo_exists():
                self.after(
                    0,
                    lambda: (
                        self._set_feedback(
                            f"{'✓' if ok else '❌'} {name}: {msg}",
                            theme.GREEN if ok else theme.RED,
                        ),
                        self._refresh_servers(),
                    ),
                )

        def _err(exc: Exception) -> None:
            if self.winfo_exists():
                self.after(
                    0,
                    lambda: (
                        self._set_feedback(f"❌ {name}: {exc}", theme.RED),
                        self._refresh_servers(),
                    ),
                )

        run_in_thread(_work, on_success=_done, on_error=_err)
