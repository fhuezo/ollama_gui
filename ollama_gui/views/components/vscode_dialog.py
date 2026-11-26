"""Modal dialog showing copyable IDE & CLI (Continue YAML/JSON, Cline, Aider/OpenCode) configs."""

from __future__ import annotations

import json
import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.utils import config, theme


class VSCodeDialog(ctk.CTkToplevel):
    """Generates ready-to-use IDE extension and CLI configurations."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN

    def __init__(
        self,
        master,
        model_name: str,
        nickname: str = "",
        context_length: int = 8192,
        all_models: list[LocalModel] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("IDE & CLI Integration Helper")
        self.resizable(False, False)
        self.configure(fg_color=self.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self.destroy())

        self._model_name = model_name
        self._nickname = nickname or config.get_nickname(model_name) or model_name
        self._saved_cfg = config.get_model_config(model_name)
        self._context_length = context_length or int(self._saved_cfg.get("num_ctx") or 8192)
        self._server_url = config.get("server_url")
        self._all_models = all_models or []

        self._build()
        theme.center_window(self, master, 640, 580)

    def _build_continue_yaml(self, export_all: bool) -> str:
        models = self._all_models if (export_all and self._all_models) else [None]
        lines = ["models:"]
        for m in models:
            if m is None:
                m_name = self._model_name
                m_title = self._nickname
                cfg = self._saved_cfg
                ctx = self._context_length
            else:
                m_name = m.name
                m_title = m.nickname or m.name
                cfg = config.get_model_config(m.name)
                ctx = int(cfg.get("num_ctx") or config.get_model_context(m.name, 8192))

            lines.append(f"  - name: {json.dumps(m_title)}")
            lines.append("    provider: ollama")
            lines.append(f"    model: {json.dumps(m_name)}")
            lines.append(f"    apiBase: {json.dumps(self._server_url)}")
            lines.append("    defaultCompletionOptions:")
            lines.append(f"      contextLength: {ctx}")
            if "temperature" in cfg:
                lines.append(f"      temperature: {cfg['temperature']}")
            if "num_predict" in cfg:
                lines.append(f"      maxTokens: {cfg['num_predict']}")
        return "\n".join(lines)

    def _build(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(18, 8))

        ctk.CTkLabel(
            header,
            text="⚡ IDE & CLI Integration Helper",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text=f"Model: {self._model_name} · Context Window: {self._context_length:,} tokens",
            font=ctk.CTkFont(size=12),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        tip_card = ctk.CTkFrame(self, fg_color=theme.SURFACE, corner_radius=8)
        tip_card.pack(fill="x", padx=24, pady=(0, 10))
        ctk.CTkLabel(
            tip_card,
            text="💡 Tip: Preload this model in Ollama GUI (or bake settings into a Variant) so IDE requests have zero cold-start lag.",
            font=ctk.CTkFont(size=11),
            text_color=self.BLUE,
            wraplength=580,
            justify="left",
        ).pack(padx=12, pady=8)

        tabview = ctk.CTkTabview(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            segmented_button_fg_color=theme.SURFACE,
            segmented_button_selected_color=self.BLUE,
            segmented_button_unselected_color=theme.SURFACE,
        )
        tabview.pack(fill="both", expand=True, padx=24, pady=(0, 14))

        tab_yaml = tabview.add("Continue (YAML)")
        tab_json = tabview.add("Continue (JSON)")
        tab_cline = tabview.add("Cline / Roo Code")
        tab_cli = tabview.add("CLI (Aider / OpenCode)")

        # 1. Continue YAML tab
        yaml_box = self._create_code_box(
            tab_yaml,
            code=self._build_continue_yaml(export_all=False),
            help_text="Paste into ~/.continue/config.yaml:",
            extra_toggle=("Export all local models", bool(self._all_models)),
        )
        if yaml_box is not None:
            box_widget, toggle_var = yaml_box

            def _refresh_yaml():
                new_code = self._build_continue_yaml(export_all=toggle_var.get())
                box_widget.configure(state="normal")
                box_widget.delete("1.0", "end")
                box_widget.insert("1.0", new_code)
                box_widget.configure(state="disabled")

            toggle_var.trace_add("write", lambda *_: _refresh_yaml())

        # 2. Continue JSON (legacy) tab
        continue_obj: dict = {
            "title": self._nickname,
            "provider": "ollama",
            "model": self._model_name,
            "apiBase": self._server_url,
            "contextLength": self._context_length,
        }
        if "temperature" in self._saved_cfg or "num_predict" in self._saved_cfg:
            comp_opts: dict = {}
            if "temperature" in self._saved_cfg:
                comp_opts["temperature"] = self._saved_cfg["temperature"]
            if "num_predict" in self._saved_cfg:
                comp_opts["maxTokens"] = self._saved_cfg["num_predict"]
            continue_obj["completionOptions"] = comp_opts
        continue_code = json.dumps(continue_obj, indent=2)

        self._create_code_box(
            tab_json,
            code=continue_code,
            help_text='Paste into the "models" array in ~/.continue/config.json:',
        )

        # 3. Cline / Roo Code tab
        max_out = int(self._saved_cfg.get("num_predict") or 4096)
        cline_info = (
            f"API Provider: Ollama\n"
            f"Base URL: {self._server_url}/v1\n"
            f"Model ID: {self._model_name}\n"
            f"Context Window: {self._context_length} tokens\n"
            f"Max Output Tokens: {max_out}"
        )
        if "temperature" in self._saved_cfg:
            cline_info += f"\nTemperature: {self._saved_cfg['temperature']}"
        self._create_code_box(
            tab_cline,
            code=cline_info,
            help_text="Enter these settings in the Cline or Roo Code extension UI:",
        )

        # 4. CLI (Aider / OpenCode) tab
        opencode_json = json.dumps(
            {
                "provider": {
                    "ollama": {
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {"baseURL": f"{self._server_url}/v1"},
                        "models": {
                            self._model_name: {
                                "name": self._nickname,
                                "limit": {"context": self._context_length, "output": max_out},
                            }
                        },
                    }
                }
            },
            indent=2,
        )
        cli_snippet = (
            f"# Aider\n"
            f"set OLLAMA_API_BASE={self._server_url}\n"
            f"aider --model ollama_chat/{self._model_name}\n\n"
            f"# OpenCode (opencode.json)\n"
            f"{opencode_json}"
        )
        self._create_code_box(
            tab_cli,
            code=cli_snippet,
            help_text="Use with Aider or OpenCode CLI:",
        )

        ctk.CTkButton(
            self,
            text="Close",
            width=100,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self.destroy,
        ).pack(pady=(0, 18))

    def _create_code_box(
        self,
        parent,
        code: str,
        help_text: str,
        extra_toggle: tuple[str, bool] | None = None,
    ):
        top_row = ctk.CTkFrame(parent, fg_color="transparent")
        top_row.pack(fill="x", padx=12, pady=(10, 4))

        ctk.CTkLabel(
            top_row,
            text=help_text,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(side="left")

        toggle_var = None
        if extra_toggle and extra_toggle[1]:
            toggle_var = ctk.BooleanVar(value=False)
            ctk.CTkCheckBox(
                top_row,
                text=extra_toggle[0],
                variable=toggle_var,
                font=ctk.CTkFont(size=11),
                text_color=self.TEXT_DIM,
                fg_color=self.BLUE,
                hover_color=theme.BLUE_HOVER,
                height=18,
            ).pack(side="right")

        box = ctk.CTkTextbox(
            parent,
            height=180,
            fg_color=theme.INPUT_BG,
            text_color=theme.CODE_TEXT,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="none",
            border_width=1,
            border_color=self.BORDER,
        )
        box.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        box.insert("1.0", code)
        box.configure(state="disabled")

        btn_row = ctk.CTkFrame(parent, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 8))

        copy_lbl = ctk.CTkLabel(btn_row, text="", font=ctk.CTkFont(size=11), text_color=self.GREEN)
        copy_lbl.pack(side="left")

        def _copy():
            content = box.get("1.0", "end").rstrip()
            self.clipboard_clear()
            self.clipboard_append(content)
            copy_lbl.configure(text="✅ Copied to clipboard!")
            self.after(2500, lambda: self.winfo_exists() and copy_lbl.configure(text=""))

        ctk.CTkButton(
            btn_row,
            text="📋 Copy Snippet",
            width=120,
            height=30,
            corner_radius=6,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=_copy,
        ).pack(side="right")

        if toggle_var is not None:
            return box, toggle_var
        return None
