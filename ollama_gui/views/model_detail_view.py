"""Model detail view — full info panel with tabs, launch controls, and VSCode integration."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.models.data_models import ModelDetails
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.launch_dialog import LaunchDialog
from ollama_gui.views.components.nickname_dialog import NicknameDialog
from ollama_gui.views.components.vscode_dialog import VSCodeDialog

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class ModelDetailView(ctk.CTkFrame):
    """Shows full details for a single model with launch and VSCode config controls."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    BLUE = "#3b82f6"
    GREEN = "#10b981"
    AMBER = "#f59e0b"

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._manager: ModelManager = app.model_manager
        self._model_name: str = ""
        self._details: ModelDetails | None = None
        self._nickname: str = ""
        self._build_skeleton()

    def _build_skeleton(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Back button + title row + action buttons
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            top, text="← Back", width=80, height=34,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=lambda: self._app.navigate("Models"),
        ).grid(row=0, column=0, sticky="w")

        title_box = ctk.CTkFrame(top, fg_color="transparent")
        title_box.grid(row=0, column=1, sticky="w", padx=16)

        self._title_label = ctk.CTkLabel(
            title_box, text="Model Details",
            font=ctk.CTkFont(size=20, weight="bold"), text_color=self.TEXT,
            anchor="w",
        )
        self._title_label.pack(anchor="w")

        self._sub_label = ctk.CTkLabel(
            title_box, text="",
            font=ctk.CTkFont(size=11), text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._sub_label.pack(anchor="w")

        # Top Action buttons
        actions = ctk.CTkFrame(top, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e")

        self._launch_btn = ctk.CTkButton(
            actions, text="▶ Launch Model", width=120, height=34,
            corner_radius=8, font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=self.BLUE, hover_color="#2563eb",
            command=self._open_launch,
        )
        self._launch_btn.pack(side="left", padx=4)

        self._vscode_btn = ctk.CTkButton(
            actions, text="⚡ VSCode Config", width=120, height=34,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=self._open_vscode,
        )
        self._vscode_btn.pack(side="left", padx=4)

        self._nick_btn = ctk.CTkButton(
            actions, text="🏷️ Nickname", width=95, height=34,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=self._open_nickname,
        )
        self._nick_btn.pack(side="left", padx=4)

        # Header card (badges row)
        self._header_card = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=10, border_width=1, border_color=self.BORDER)
        self._header_card.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 12))

        # Tabview
        self._tabview = ctk.CTkTabview(
            self, fg_color=self.CARD_BG, corner_radius=10,
            segmented_button_fg_color="#1e293b",
            segmented_button_selected_color=self.BLUE,
            segmented_button_unselected_color="#1e293b",
        )
        self._tabview.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 24))
        self._tabview.add("VSCode & Context")
        self._tabview.add("Info")
        self._tabview.add("Modelfile")
        self._tabview.add("License")

    def load_model(self, name: str) -> None:
        """Fetch and display details for the given model name."""
        self._model_name = name
        self._nickname = config.get_nickname(name)

        if self._nickname:
            self._title_label.configure(text=self._nickname)
            self._sub_label.configure(text=name)
        else:
            self._title_label.configure(text=name)
            self._sub_label.configure(text="")

        # Show loading state
        self._clear_header()
        ctk.CTkLabel(
            self._header_card, text="Fetching model details...",
            font=ctk.CTkFont(size=13), text_color=self.TEXT_DIM,
        ).pack(padx=16, pady=12)

        def _fetch():
            return self._manager.get_model_details(name)

        def _on_done(details):
            self.after(0, lambda: self._populate(details))

        def _on_error(exc):
            self.after(0, lambda: self._show_error(str(exc)))

        run_in_thread(_fetch, on_success=_on_done, on_error=_on_error)

    def _clear_header(self) -> None:
        for w in self._header_card.winfo_children():
            w.destroy()

    def _populate(self, details: ModelDetails) -> None:
        self._details = details

        # Header Badges
        self._clear_header()
        row = ctk.CTkFrame(self._header_card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=12)

        ctx_str = f"{details.context_length:,}" if details.context_length else None
        if details.context_length and details.context_length >= 1024:
            ctx_str = f"{details.context_length // 1024}k ({details.context_length:,})"

        badges = [
            ("Family", details.family),
            ("Parameters", details.parameter_size),
            ("Quantization", details.quantization),
            ("Format", details.format),
            ("Max Context", ctx_str),
        ]
        for label, value in badges:
            if not value or value == "?":
                continue
            f = ctk.CTkFrame(row, fg_color="#1e293b", corner_radius=6, border_width=1, border_color=self.BORDER)
            f.pack(side="left", padx=(0, 8))
            ctk.CTkLabel(
                f, text=f"{label}: {value}",
                font=ctk.CTkFont(size=12), text_color=self.TEXT,
            ).pack(padx=10, pady=4)

        # Copy model button
        ctk.CTkButton(
            row, text="📋 Copy / Clone", width=110, height=30,
            corner_radius=6, font=ctk.CTkFont(size=12),
            fg_color="#1e293b", hover_color="#334155",
            command=self._copy_model,
        ).pack(side="right")

        # 1. VSCode & Context Tab
        self._populate_vscode_tab()

        # 2. Info Tab
        info_tab = self._tabview.tab("Info")
        for w in info_tab.winfo_children():
            w.destroy()
        if details.system_prompt:
            self._add_section(info_tab, "System Prompt", details.system_prompt)
        if details.template:
            self._add_section(info_tab, "Template", details.template)
        if not details.system_prompt and not details.template:
            ctk.CTkLabel(info_tab, text="No system prompt or template metadata found.", text_color=self.TEXT_DIM).pack(pady=20)

        # 3. Modelfile Tab
        mf_tab = self._tabview.tab("Modelfile")
        for w in mf_tab.winfo_children():
            w.destroy()
        mf_text = ctk.CTkTextbox(
            mf_tab, fg_color="#0b0f19", text_color=self.TEXT,
            font=ctk.CTkFont(family="Consolas", size=12), wrap="word",
        )
        mf_text.pack(fill="both", expand=True, padx=8, pady=8)
        mf_text.insert("1.0", details.modelfile or "(empty)")
        mf_text.configure(state="disabled")

        # 4. License Tab
        lic_tab = self._tabview.tab("License")
        for w in lic_tab.winfo_children():
            w.destroy()
        lic_text = ctk.CTkTextbox(
            lic_tab, fg_color="#0b0f19", text_color=self.TEXT,
            font=ctk.CTkFont(size=12), wrap="word",
        )
        lic_text.pack(fill="both", expand=True, padx=8, pady=8)
        lic_text.insert("1.0", details.license or "(no license info)")
        lic_text.configure(state="disabled")

    def _populate_vscode_tab(self) -> None:
        tab = self._tabview.tab("VSCode & Context")
        for w in tab.winfo_children():
            w.destroy()

        saved_ctx = config.get_model_context(self._model_name, 8192)
        max_ctx = self._details.context_length if self._details else None

        # Container frame
        container = ctk.CTkFrame(tab, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=12, pady=12)

        # Context Settings Row
        ctrl_card = ctk.CTkFrame(container, fg_color="#1e293b", corner_radius=8)
        ctrl_card.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            ctrl_card, text="⚙️  Default Context Window (num_ctx)",
            font=ctk.CTkFont(size=14, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", padx=16, pady=(12, 4))

        max_info = f"Max architecture capability: {max_ctx:,} tokens" if max_ctx else "Standard architecture"
        ctk.CTkLabel(
            ctrl_card, text=f"Choose the default context window when launching this model. {max_info}",
            font=ctk.CTkFont(size=11), text_color=self.TEXT_DIM,
        ).pack(anchor="w", padx=16, pady=(0, 8))

        row_ctrl = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        row_ctrl.pack(fill="x", padx=16, pady=(0, 12))

        ctx_choices = ["2048", "4096", "8192", "16384", "32768", "65536", "131072"]
        if str(saved_ctx) not in ctx_choices:
            ctx_choices.append(str(saved_ctx))

        self._ctx_select_var = ctk.StringVar(value=str(saved_ctx))
        ctk.CTkOptionMenu(
            row_ctrl, variable=self._ctx_select_var,
            values=ctx_choices, width=130, height=32,
            fg_color="#0b0f19", button_color="#334155",
            font=ctk.CTkFont(size=12),
        ).pack(side="left", padx=(0, 10))

        save_status = ctk.CTkLabel(row_ctrl, text="", font=ctk.CTkFont(size=11), text_color=self.GREEN)

        def _save_ctx():
            val = int(self._ctx_select_var.get())
            config.set_model_context(self._model_name, val)
            save_status.configure(text=f"✅ Saved {val:,} tokens as default!")
            self.after(2500, lambda: save_status.configure(text=""))

        ctk.CTkButton(
            row_ctrl, text="Save Default", width=100, height=32,
            corner_radius=6, font=ctk.CTkFont(size=12),
            fg_color=self.BLUE, hover_color="#2563eb",
            command=_save_ctx,
        ).pack(side="left", padx=(0, 10))

        save_status.pack(side="left")

        # Ready-to-copy snippet for Continue
        ctk.CTkLabel(
            container, text="📋 Continue Extension Config (~/.continue/config.json):",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=self.TEXT,
        ).pack(anchor="w", pady=(8, 4))

        continue_obj = {
            "title": self._nickname or self._model_name,
            "provider": "ollama",
            "model": self._model_name,
            "apiBase": config.get("server_url"),
            "contextLength": saved_ctx,
        }
        json_str = json.dumps(continue_obj, indent=2)

        code_box = ctk.CTkTextbox(
            container, height=130, fg_color="#0b0f19", text_color="#38bdf8",
            font=ctk.CTkFont(family="Consolas", size=12), wrap="none",
        )
        code_box.pack(fill="x", pady=(0, 8))
        code_box.insert("1.0", json_str)
        code_box.configure(state="disabled")

        copy_btn_row = ctk.CTkFrame(container, fg_color="transparent")
        copy_btn_row.pack(fill="x")

        copy_fb = ctk.CTkLabel(copy_btn_row, text="", font=ctk.CTkFont(size=11), text_color=self.GREEN)
        copy_fb.pack(side="left")

        def _copy_cfg():
            self.clipboard_clear()
            self.clipboard_append(json_str)
            copy_fb.configure(text="✅ Copied to clipboard!")
            self.after(2500, lambda: copy_fb.configure(text=""))

        ctk.CTkButton(
            copy_btn_row, text="Copy Snippet", width=110, height=28,
            corner_radius=6, font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=self.BLUE, hover_color="#2563eb",
            command=_copy_cfg,
        ).pack(side="right")

    def _open_launch(self) -> None:
        max_ctx = self._details.context_length if self._details else None
        LaunchDialog(
            self,
            model_name=self._model_name,
            manager=self._manager,
            nickname=self._nickname,
            max_context=max_ctx,
            on_launched=self._on_launched,
        )

    def _on_launched(self, model_name: str, open_chat: bool) -> None:
        self._app.refresh_status()
        if open_chat:
            self._app.navigate("Chat")
            chat_view = self._app._views.get("Chat")
            if chat_view and hasattr(chat_view, "select_model"):
                chat_view.select_model(model_name)

    def _open_vscode(self) -> None:
        ctx = config.get_model_context(self._model_name, 8192)
        VSCodeDialog(
            self,
            model_name=self._model_name,
            nickname=self._nickname,
            context_length=ctx,
        )

    def _open_nickname(self) -> None:
        NicknameDialog(
            self,
            model_name=self._model_name,
            current_nickname=self._nickname,
            on_saved=self._on_nickname_saved,
        )

    def _on_nickname_saved(self, model_name: str, new_nick: str) -> None:
        self._nickname = new_nick
        if new_nick:
            self._title_label.configure(text=new_nick)
            self._sub_label.configure(text=model_name)
        else:
            self._title_label.configure(text=model_name)
            self._sub_label.configure(text="")
        self._populate_vscode_tab()

    def _add_section(self, parent, title: str, content: str) -> None:
        ctk.CTkLabel(
            parent, text=title,
            font=ctk.CTkFont(size=14, weight="bold"), text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(12, 4))
        box = ctk.CTkTextbox(
            parent, height=120, fg_color="#0b0f19", text_color=self.TEXT_DIM,
            font=ctk.CTkFont(family="Consolas", size=12), wrap="word",
        )
        box.pack(fill="x", padx=12, pady=(0, 8))
        box.insert("1.0", content)
        box.configure(state="disabled")

    def _copy_model(self) -> None:
        if not self._model_name:
            return
        dialog = ctk.CTkInputDialog(
            text=f"New name for copy of '{self._model_name}':",
            title="Copy Model",
        )
        new_name = dialog.get_input()
        if new_name and new_name.strip():
            def _copy():
                self._manager.copy_model(self._model_name, new_name.strip())
            run_in_thread(_copy)

    def _show_error(self, msg: str) -> None:
        self._clear_header()
        ctk.CTkLabel(
            self._header_card, text=f"Error: {msg}",
            font=ctk.CTkFont(size=13), text_color="#f87171",
        ).pack(padx=16, pady=12)
