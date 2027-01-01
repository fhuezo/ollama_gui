"""Model detail view — inspection, per-model configuration/effort defaults, IDE export, and variant creation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel, ModelDetails
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import estimate_vram_bytes, format_bytes, format_ctx_short, truncate
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.clone_dialog import CloneDialog
from ollama_gui.views.components.confirmation_dialog import ConfirmationDialog
from ollama_gui.views.components.launch_dialog import LaunchDialog
from ollama_gui.views.components.nickname_dialog import NicknameDialog
from ollama_gui.views.components.tooltip import SETTING_TOOLTIPS, ToolTip, create_help_icon
from ollama_gui.views.components.vscode_dialog import VSCodeDialog
from ollama_gui.views.pull_dialog import PullDialog

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class ModelDetailView(ctk.CTkFrame):
    """Shows full details, default configuration & effort settings, Modelfile, and IDE export."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    AMBER = theme.AMBER

    CTX_CHOICES = ["2048", "4096", "8192", "16384", "32768", "65536", "131072"]
    EFFORT_CHOICES = ["Auto / Inherit", "Off", "On", "Low", "Medium", "High"]
    KEEP_ALIVE_CHOICES = ["5m", "30m", "1h", "4h", "24h", "-1"]

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._model_name: str = ""
        self._details: ModelDetails | None = None
        self._local_model: LocalModel | None = None
        self._nickname: str = ""
        self._build_skeleton()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    def _build_skeleton(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            top,
            text="Back",
            image=icons.get_icon("chevron_left", size=16, tone="default"),
            compound="left",
            width=76,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.navigate("Models"),
        ).grid(row=0, column=0, sticky="w")

        title_box = ctk.CTkFrame(top, fg_color="transparent")
        title_box.grid(row=0, column=1, sticky="ew", padx=14)

        self._title_label = ctk.CTkLabel(
            title_box,
            text="Model Details",
            font=theme.font(theme.FONT_TITLE, "bold"),
            text_color=self.TEXT,
            anchor="w",
        )
        self._title_label.pack(anchor="w")
        self._title_tooltip = ToolTip(self._title_label, "")

        self._sub_label = ctk.CTkLabel(
            title_box,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._sub_label.pack(anchor="w")
        self._sub_tooltip = ToolTip(self._sub_label, "")

        actions = ctk.CTkFrame(top, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e")

        self._stop_btn = ctk.CTkButton(
            actions,
            text="Stop",
            image=icons.get_icon("stop", size=16, tone="default"),
            compound="left",
            width=74,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.SURFACE,
            hover_color=self.AMBER,
            text_color=self.TEXT,
            command=self._stop_model,
        )

        self._launch_btn = ctk.CTkButton(
            actions,
            text="Launch",
            image=icons.get_icon("play", size=16, tone="on_accent"),
            compound="left",
            width=88,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            command=self._open_launch,
        )
        self._launch_btn.pack(side="left", padx=3)

        ctk.CTkButton(
            actions,
            text="Variant",
            image=icons.get_icon("variant", size=16, tone="default"),
            compound="left",
            width=86,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._open_variant_builder,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            actions,
            text="Update",
            image=icons.get_icon("refresh", size=16, tone="default"),
            compound="left",
            width=84,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._open_update_pull,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            actions,
            text="IDE",
            image=icons.get_icon("code", size=16, tone="default"),
            compound="left",
            width=68,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._open_vscode,
        ).pack(side="left", padx=3)

        ctk.CTkButton(
            actions,
            text="Nickname",
            image=icons.get_icon("edit", size=16, tone="default"),
            compound="left",
            width=96,
            height=34,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._open_nickname,
        ).pack(side="left", padx=3)

        del_btn = ctk.CTkButton(
            actions,
            text="",
            image=icons.get_icon("trash", size=16, tone="on_accent"),
            width=36,
            height=34,
            corner_radius=8,
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
            command=self._confirm_delete,
        )
        del_btn.pack(side="left", padx=(3, 0))
        ToolTip(del_btn, "Delete model")

        self._header_card = ctk.CTkFrame(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        self._header_card.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 12))

        self._tabview = ctk.CTkTabview(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            segmented_button_fg_color=theme.SURFACE,
            segmented_button_selected_color=theme.BLUE_BTN,
            segmented_button_selected_hover_color=theme.BLUE_BTN_HOVER,
            segmented_button_unselected_color=theme.SURFACE,
        )
        self._tabview.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 24))
        self._tabview.add("Configuration")
        self._tabview.add("Info")
        self._tabview.add("Modelfile")
        self._tabview.add("License")

    def _update_title_display(self) -> None:
        if self._nickname:
            self._title_label.configure(text=truncate(self._nickname, 26))
            self._title_tooltip.text = f"{self._nickname} ({self._model_name})"
            self._sub_label.configure(text=truncate(self._model_name, 42))
            self._sub_tooltip.text = self._model_name if len(self._model_name) > 42 else ""
        else:
            self._title_label.configure(text=truncate(self._model_name, 28))
            self._title_tooltip.text = self._model_name if len(self._model_name) > 28 else ""
            self._sub_label.configure(text="")
            self._sub_tooltip.text = ""

    def load_model(self, name: str) -> None:
        """Fetch and display details for the given model name."""
        self._model_name = name
        self._nickname = config.get_nickname(name)
        status = getattr(self._app.monitor, "last_status", None)
        self._local_model = (
            next((m for m in status.all_models if m.name == name), None)
            if status and status.all_models
            else None
        )

        self._update_title_display()

        if self._local_model and self._local_model.is_running:
            self._stop_btn.pack(side="left", padx=3, before=self._launch_btn)
        else:
            self._stop_btn.pack_forget()

        self._clear_header()
        ctk.CTkLabel(
            self._header_card,
            text="Fetching model details...",
            font=theme.font(theme.FONT_BODY),
            text_color=self.TEXT_DIM,
        ).pack(padx=16, pady=12)

        def _fetch():
            return self._manager.get_model_details(name)

        def _on_done(details):
            if self.winfo_exists():
                self.after(0, lambda: self._populate(details))

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._show_error(str(exc)))

        run_in_thread(_fetch, on_success=_on_done, on_error=_on_error)

    def _clear_header(self) -> None:
        for w in self._header_card.winfo_children():
            w.destroy()

    def _populate(self, details: ModelDetails) -> None:
        if not self.winfo_exists():
            return
        self._details = details

        self._clear_header()
        row = ctk.CTkFrame(self._header_card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=12)

        if self._local_model and self._local_model.is_running:
            run_pill = ctk.CTkFrame(row, fg_color=theme.GREEN_PILL_BG, corner_radius=6)
            run_pill.pack(side="left", padx=(0, 8))
            ctx_txt = (
                f" · {format_ctx_short(self._local_model.active_context_length)} ctx"
                if self._local_model.active_context_length
                else ""
            )
            ctk.CTkLabel(
                run_pill,
                text=f"Running{ctx_txt}",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                text_color=theme.GREEN_PILL_FG,
            ).pack(padx=10, pady=4)

        ctx_str = f"{details.context_length:,}" if details.context_length else None
        if details.context_length and details.context_length >= 1024:
            ctx_str = f"{format_ctx_short(details.context_length)} ({details.context_length:,})"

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
            f = ctk.CTkFrame(row, fg_color=theme.SURFACE, corner_radius=6, border_width=1, border_color=self.BORDER)
            f.pack(side="left", padx=(0, 8))
            ctk.CTkLabel(
                f,
                text=f"{label}: {value}",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT,
            ).pack(padx=10, pady=4)

        ctk.CTkButton(
            row,
            text="Clone Model",
            image=icons.get_icon("variant", size=15, tone="default"),
            compound="left",
            width=116,
            height=30,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._copy_model,
        ).pack(side="right", padx=(6, 0))

        self._copy_icon = icons.get_icon("copy", size=15, tone="default")
        self._check_icon = icons.get_icon("check", size=15, tone="green")
        self._copy_name_btn = ctk.CTkButton(
            row,
            text="Copy Name",
            image=self._copy_icon,
            compound="left",
            width=112,
            height=30,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._copy_full_name,
        )
        self._copy_name_btn.pack(side="right")

        # 1. Configuration Tab
        self._populate_config_tab()

        # 2. Info Tab
        info_tab = self._tabview.tab("Info")
        for w in info_tab.winfo_children():
            w.destroy()
        info_scroll = ctk.CTkScrollableFrame(info_tab, fg_color="transparent")
        info_scroll.pack(fill="both", expand=True, padx=4, pady=4)

        if details.parent_model or details.capabilities or details.thinking_levels:
            meta_card = ctk.CTkFrame(info_scroll, fg_color=theme.SURFACE, corner_radius=8)
            meta_card.pack(fill="x", padx=8, pady=(6, 8))
            parts: list[str] = []
            if details.parent_model:
                parts.append(f"Parent: {details.parent_model}")
            if details.capabilities:
                parts.append(f"Capabilities: {', '.join(details.capabilities)}")
            if details.thinking_levels:
                parts.append(f"Thinking Levels: {', '.join(details.thinking_levels)}")
            ctk.CTkLabel(
                meta_card,
                text="  ·  ".join(parts),
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT,
                wraplength=760,
                justify="left",
            ).pack(anchor="w", padx=12, pady=10)

        if details.parameters:
            param_str = "\n".join(f"{k}: {v}" for k, v in details.parameters.items())
            self._add_section(info_scroll, "Baked Modelfile Parameters", param_str, height=90)
        if details.system_prompt:
            self._add_section(info_scroll, "System Prompt", details.system_prompt)
        if details.template:
            self._add_section(info_scroll, "Template", details.template)
        if not (details.system_prompt or details.template or details.parameters):
            ctk.CTkLabel(
                info_scroll,
                text="No system prompt, parameter, or template metadata found.",
                font=theme.font(theme.FONT_BODY),
                text_color=self.TEXT_DIM,
            ).pack(pady=20)

        # 3. Modelfile Tab
        mf_tab = self._tabview.tab("Modelfile")
        for w in mf_tab.winfo_children():
            w.destroy()
        mf_hdr = ctk.CTkFrame(mf_tab, fg_color="transparent")
        mf_hdr.pack(fill="x", padx=8, pady=(6, 2))
        ctk.CTkButton(
            mf_hdr,
            text="Open in Variant Builder",
            image=icons.get_icon("variant", size=16, tone="on_accent"),
            compound="left",
            width=190,
            height=32,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._open_variant_builder,
        ).pack(side="right")

        mf_text = ctk.CTkTextbox(
            mf_tab,
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
        )
        mf_text.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        mf_text.insert("1.0", details.modelfile or "(empty)")
        mf_text.configure(state="disabled")

        # 4. License Tab
        lic_tab = self._tabview.tab("License")
        for w in lic_tab.winfo_children():
            w.destroy()
        lic_text = ctk.CTkTextbox(
            lic_tab,
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            wrap="word",
        )
        lic_text.pack(fill="both", expand=True, padx=8, pady=8)
        lic_text.insert("1.0", details.license or "(no license info)")
        lic_text.configure(state="disabled")

    def _populate_config_tab(self) -> None:
        tab = self._tabview.tab("Configuration")
        for w in tab.winfo_children():
            w.destroy()

        saved_cfg = config.get_model_config(self._model_name)
        baked_params = self._details.parameters if self._details else {}
        saved_ctx = int(saved_cfg.get("num_ctx") or baked_params.get("num_ctx") or config.get_model_context(self._model_name, 8192))
        max_ctx = self._details.context_length if self._details else None

        scroll = ctk.CTkScrollableFrame(tab, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=6, pady=6)
        scroll.grid_columnconfigure(0, weight=1)

        # Card 1: Runtime & Effort Defaults
        cfg_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        cfg_card.pack(fill="x", padx=6, pady=(4, 10))
        for c in range(3):
            cfg_card.grid_columnconfigure(c, weight=1)

        hdr = ctk.CTkFrame(cfg_card, fg_color="transparent")
        hdr.grid(row=0, column=0, columnspan=3, sticky="ew", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            hdr,
            text="  Default Configuration & Reasoning Effort",
            image=icons.get_icon("settings", size=18, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        effort_hint = (
            f"Detected thinking levels: {', '.join(self._details.thinking_levels)}"
            if (self._details and self._details.thinking_levels)
            else "Standard model"
        )
        ctk.CTkLabel(
            hdr,
            text=effort_hint,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.AMBER if (self._details and self._details.thinking_levels) else self.TEXT_DIM,
        ).pack(side="right")

        max_info = f"Max architecture: {max_ctx:,} tokens" if max_ctx else "Standard architecture"
        ctk.CTkLabel(
            cfg_card,
            text=f"Saved per-model defaults apply to Launch, Chat, and IDE exports. Bake them into a Variant to apply globally ({max_info}).",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            wraplength=760,
            justify="left",
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=14, pady=(0, 10))

        # Row 2: num_ctx, thinking effort, keep_alive
        self._cfg_ctx_var = ctk.StringVar(value=str(saved_ctx))
        self._cfg_ctx_var.trace_add("write", lambda *_: self._update_cfg_vram())

        saved_think = saved_cfg.get("think")
        init_eff = "Auto / Inherit"
        if isinstance(saved_think, bool):
            init_eff = "On" if saved_think else "Off"
        elif isinstance(saved_think, str) and saved_think.capitalize() in self.EFFORT_CHOICES:
            init_eff = saved_think.capitalize()
        self._cfg_effort_var = ctk.StringVar(value=init_eff)

        self._cfg_ka_var = ctk.StringVar(value=str(saved_cfg.get("keep_alive") or "1h"))

        self._cfg_label(cfg_card, "Default Context (num_ctx)", 2, 0, pad_left=14, tooltip=SETTING_TOOLTIPS["num_ctx"])
        ctk.CTkComboBox(
            cfg_card,
            variable=self._cfg_ctx_var,
            values=self.CTX_CHOICES,
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            button_color=theme.CARD_BG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._update_cfg_vram(),
        ).grid(row=3, column=0, padx=(14, 8), pady=(0, 8), sticky="ew")

        self._cfg_label(cfg_card, "Default Thinking / Effort", 2, 1, tooltip=SETTING_TOOLTIPS["think"])
        ctk.CTkOptionMenu(
            cfg_card,
            variable=self._cfg_effort_var,
            values=self.EFFORT_CHOICES,
            height=32,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            button_hover_color=theme.BLUE_BTN,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=3, column=1, padx=8, pady=(0, 8), sticky="ew")

        self._cfg_label(cfg_card, "Keep-Alive", 2, 2, pad_right=14, tooltip=SETTING_TOOLTIPS["keep_alive"])
        ctk.CTkOptionMenu(
            cfg_card,
            variable=self._cfg_ka_var,
            values=self.KEEP_ALIVE_CHOICES,
            height=32,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            button_hover_color=theme.BLUE_BTN,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=3, column=2, padx=(8, 14), pady=(0, 8), sticky="ew")

        # Row 4: Sampling params (temperature, top_p, top_k)
        def _val(key: str) -> str:
            v = saved_cfg.get(key)
            if v is None:
                v = baked_params.get(key)
            return "" if v is None else str(v)

        self._cfg_temp_var = ctk.StringVar(value=_val("temperature"))
        self._cfg_top_p_var = ctk.StringVar(value=_val("top_p"))
        self._cfg_top_k_var = ctk.StringVar(value=_val("top_k"))
        self._cfg_repeat_var = ctk.StringVar(value=_val("repeat_penalty"))
        self._cfg_predict_var = ctk.StringVar(value=_val("num_predict"))

        self._cfg_entry(cfg_card, "Temperature (0.0 - 2.0)", self._cfg_temp_var, "Model default", 4, 0, pad_left=14, tooltip=SETTING_TOOLTIPS["temperature"])
        self._cfg_entry(cfg_card, "Top P (0.0 - 1.0)", self._cfg_top_p_var, "Model default", 4, 1, tooltip=SETTING_TOOLTIPS["top_p"])
        self._cfg_entry(cfg_card, "Top K", self._cfg_top_k_var, "Model default", 4, 2, pad_right=14, tooltip=SETTING_TOOLTIPS["top_k"])

        self._cfg_entry(cfg_card, "Repeat Penalty", self._cfg_repeat_var, "Model default", 6, 0, pad_left=14, tooltip=SETTING_TOOLTIPS["repeat_penalty"])
        self._cfg_entry(cfg_card, "Max Output (num_predict)", self._cfg_predict_var, "Infinite", 6, 1, tooltip=SETTING_TOOLTIPS["num_predict"])

        self._cfg_vram_lbl = ctk.CTkLabel(
            cfg_card,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._cfg_vram_lbl.grid(row=7, column=2, padx=(8, 14), pady=(0, 8), sticky="w")

        # Row 8: Default System Prompt
        sys_hdr = ctk.CTkFrame(cfg_card, fg_color="transparent")
        sys_hdr.grid(row=8, column=0, columnspan=3, padx=14, pady=(4, 2), sticky="w")
        ctk.CTkLabel(
            sys_hdr,
            text="Default System Prompt Override (optional):",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT_DIM,
        ).pack(side="left")
        create_help_icon(sys_hdr, SETTING_TOOLTIPS["system"]).pack(side="left", padx=(4, 0))

        self._cfg_sys_box = ctk.CTkTextbox(
            cfg_card,
            height=64,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            wrap="word",
        )
        self._cfg_sys_box.grid(row=9, column=0, columnspan=3, padx=14, pady=(0, 10), sticky="ew")
        init_sys = saved_cfg.get("system") or (self._details.system_prompt if self._details else "") or ""
        if init_sys:
            self._cfg_sys_box.insert("1.0", init_sys)

        # Action row
        act_row = ctk.CTkFrame(cfg_card, fg_color="transparent")
        act_row.grid(row=10, column=0, columnspan=3, padx=14, pady=(0, 14), sticky="ew")

        ctk.CTkButton(
            act_row,
            text="Save Defaults",
            image=icons.get_icon("check", size=16, tone="on_accent"),
            compound="left",
            width=136,
            height=34,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=self._save_configuration,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            act_row,
            text="Bake into New Variant",
            image=icons.get_icon("variant", size=16, tone="default"),
            compound="left",
            width=192,
            height=34,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.CARD_BG,
            border_color=theme.BLUE_BTN,
            border_width=1,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color=self.TEXT,
            command=self._bake_current_into_variant,
        ).pack(side="left")

        self._cfg_status_lbl = ctk.CTkLabel(act_row, text="", font=theme.font(theme.FONT_CAPTION), text_color=self.GREEN)
        self._cfg_status_lbl.pack(side="left", padx=12)

        # Card 2: Live IDE Config Preview (Continue YAML)
        ide_hdr = ctk.CTkFrame(scroll, fg_color="transparent")
        ide_hdr.pack(fill="x", padx=6, pady=(4, 4))

        ctk.CTkLabel(
            ide_hdr,
            text="  Continue Config Preview (~/.continue/config.yaml):",
            image=icons.get_icon("code", size=16, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        ctk.CTkButton(
            ide_hdr,
            text="Open Full IDE Export...",
            width=160,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._open_vscode,
        ).pack(side="right")

        self._ide_preview_box = ctk.CTkTextbox(
            scroll,
            height=135,
            fg_color=theme.INPUT_BG,
            text_color=theme.CODE_TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="none",
        )
        self._ide_preview_box.pack(fill="x", padx=6, pady=(0, 8))

        copy_row = ctk.CTkFrame(scroll, fg_color="transparent")
        copy_row.pack(fill="x", padx=6, pady=(0, 8))
        self._ide_copy_lbl = ctk.CTkLabel(copy_row, text="", font=theme.font(theme.FONT_CAPTION), text_color=self.GREEN)
        self._ide_copy_lbl.pack(side="left")

        ctk.CTkButton(
            copy_row,
            text="Copy YAML Snippet",
            image=icons.get_icon("copy", size=15, tone="on_accent"),
            compound="left",
            width=155,
            height=30,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=self._copy_ide_preview,
        ).pack(side="right")

        self._update_cfg_vram()
        self._refresh_ide_preview()

    def _cfg_label(
        self,
        parent,
        text: str,
        row: int,
        col: int,
        pad_left: int = 8,
        pad_right: int = 8,
        tooltip: str | None = None,
    ) -> None:
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.grid(row=row, column=col, padx=(pad_left, pad_right), pady=(0, 2), sticky="w")
        ctk.CTkLabel(
            hdr,
            text=text,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT_DIM,
        ).pack(side="left")
        if tooltip:
            create_help_icon(hdr, tooltip).pack(side="left", padx=(4, 0))

    def _cfg_entry(
        self,
        parent,
        label: str,
        var: ctk.StringVar,
        placeholder: str,
        label_row: int,
        col: int,
        pad_left: int = 8,
        pad_right: int = 8,
        tooltip: str | None = None,
    ) -> None:
        self._cfg_label(parent, label, label_row, col, pad_left, pad_right, tooltip=tooltip)
        ctk.CTkEntry(
            parent,
            textvariable=var,
            placeholder_text=placeholder,
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=label_row + 1, column=col, padx=(pad_left, pad_right), pady=(0, 8), sticky="ew")

    def _update_cfg_vram(self) -> None:
        try:
            ctx = int(self._cfg_ctx_var.get().strip().split()[0].replace(",", ""))
        except ValueError:
            self._cfg_vram_lbl.configure(text="")
            return
        if self._local_model and self._local_model.size > 0 and ctx > 0:
            kv_bpt = self._details.kv_bytes_per_token if self._details else None
            cpu_ram = self._details.cpu_resident_bytes if self._details else 0
            kv_prof = self._details.kv_cache_profile if self._details else None
            est = estimate_vram_bytes(
                self._local_model.size,
                ctx,
                self._local_model.parameter_size,
                kv_bytes_per_token=kv_bpt,
                cpu_resident_bytes=cpu_ram,
                kv_cache_profile=kv_prof,
            )
            lbl_text = f"Est. VRAM: ~{format_bytes(est)}"
            if cpu_ram > 0:
                lbl_text += f" (+ ~{format_bytes(cpu_ram)} CPU RAM)"
            self._cfg_vram_lbl.configure(text=lbl_text)
        else:
            self._cfg_vram_lbl.configure(text=f"Context: {ctx:,} tokens")

    def _collect_cfg_form(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {}
        try:
            ctx = int(self._cfg_ctx_var.get().strip().split()[0].replace(",", ""))
            if ctx > 0:
                cfg["num_ctx"] = ctx
        except ValueError:
            raise ValueError("num_ctx must be a positive integer")

        eff = self._cfg_effort_var.get()
        if eff != "Auto / Inherit":
            cfg["think"] = eff.lower()

        ka = self._cfg_ka_var.get().strip()
        if ka:
            cfg["keep_alive"] = -1 if ka == "-1" else ka

        for key, var, parser in (
            ("temperature", self._cfg_temp_var, float),
            ("top_p", self._cfg_top_p_var, float),
            ("top_k", self._cfg_top_k_var, int),
            ("repeat_penalty", self._cfg_repeat_var, float),
            ("num_predict", self._cfg_predict_var, int),
        ):
            raw = var.get().strip()
            if raw:
                try:
                    cfg[key] = parser(raw)
                except ValueError:
                    raise ValueError(f"Invalid number for {key}: {raw}")

        sys_txt = self._cfg_sys_box.get("1.0", "end").strip()
        if sys_txt and (not self._details or sys_txt != (self._details.system_prompt or "").strip()):
            cfg["system"] = sys_txt
        elif sys_txt:
            cfg["system"] = sys_txt

        return cfg

    def _save_configuration(self) -> None:
        try:
            cfg = self._collect_cfg_form()
        except ValueError as exc:
            self._cfg_status_lbl.configure(text=f"{exc}", text_color=self.AMBER)
            return

        config.set_model_config(self._model_name, cfg)
        self._refresh_ide_preview()
        self._cfg_status_lbl.configure(text="Saved model defaults!", text_color=self.GREEN)
        self.after(2500, lambda: self.winfo_exists() and self._cfg_status_lbl.configure(text=""))

    def _refresh_ide_preview(self) -> None:
        saved = config.get_model_config(self._model_name)
        ctx = int(saved.get("num_ctx") or config.get_model_context(self._model_name, 8192))
        lines = [
            "models:",
            f"  - name: {json.dumps(self._nickname or self._model_name)}",
            "    provider: ollama",
            f"    model: {json.dumps(self._model_name)}",
            f"    apiBase: {json.dumps(config.get('server_url'))}",
            "    defaultCompletionOptions:",
            f"      contextLength: {ctx}",
        ]
        if "temperature" in saved:
            lines.append(f"      temperature: {saved['temperature']}")
        if "num_predict" in saved:
            lines.append(f"      maxTokens: {saved['num_predict']}")
        yaml_str = "\n".join(lines)
        self._ide_preview_box.configure(state="normal")
        self._ide_preview_box.delete("1.0", "end")
        self._ide_preview_box.insert("1.0", yaml_str)
        self._ide_preview_box.configure(state="disabled")

    def _copy_ide_preview(self) -> None:
        content = self._ide_preview_box.get("1.0", "end").rstrip()
        self.clipboard_clear()
        self.clipboard_append(content)
        self._ide_copy_lbl.configure(text="Copied to clipboard!")
        self.after(2500, lambda: self.winfo_exists() and self._ide_copy_lbl.configure(text=""))

    def _bake_current_into_variant(self) -> None:
        try:
            overrides = self._collect_cfg_form()
        except ValueError as exc:
            self._cfg_status_lbl.configure(text=f"{exc}", text_color=self.AMBER)
            return
        self._app.open_create_model_dialog(base_model=self._model_name, initial_overrides=overrides)

    def _open_variant_builder(self) -> None:
        self._app.open_create_model_dialog(base_model=self._model_name)

    def _open_launch(self) -> None:
        max_ctx = self._details.context_length if self._details else None
        LaunchDialog(
            self,
            model_name=self._model_name,
            manager=self._manager,
            nickname=self._nickname,
            max_context=max_ctx,
            model_size=self._local_model.size if self._local_model else 0,
            parameter_size=self._local_model.parameter_size if self._local_model else "",
            on_launched=self._on_launched,
        )

    def _on_launched(self, model_name: str, open_chat: bool) -> None:
        self._app.refresh_status()
        if open_chat:
            self._app.navigate("Chat")
            chat_view = self._app._views.get("Chat")
            if chat_view and hasattr(chat_view, "select_model"):
                chat_view.select_model(model_name)
        else:
            self.load_model(model_name)

    def _stop_model(self) -> None:
        def _stop():
            self._manager.stop_model(self._model_name)

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: (self._app.refresh_status(), self.load_model(self._model_name)))

        run_in_thread(_stop, on_success=_done)

    def _open_update_pull(self) -> None:
        PullDialog(
            self,
            self._manager,
            initial_name=self._model_name,
            on_complete=lambda: (self._app.refresh_status(), self.load_model(self._model_name)),
        )

    def _open_vscode(self) -> None:
        ctx = config.get_model_context(self._model_name, 8192)
        status = getattr(self._app.monitor, "last_status", None)
        all_models = status.all_models if status else []
        VSCodeDialog(
            self,
            model_name=self._model_name,
            nickname=self._nickname,
            context_length=ctx,
            all_models=all_models,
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
        self._update_title_display()
        self._refresh_ide_preview()

    def _add_section(self, parent, title: str, content: str, height: int = 120) -> None:
        ctk.CTkLabel(
            parent,
            text=title,
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(10, 4))
        box = ctk.CTkTextbox(
            parent,
            height=height,
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
        )
        box.pack(fill="x", padx=12, pady=(0, 8))
        box.insert("1.0", content)
        box.configure(state="disabled")

    def _copy_model(self) -> None:
        if not self._model_name:
            return
        CloneDialog(
            self,
            source_name=self._model_name,
            manager=self._manager,
            on_cloned=lambda new_name: (self._app.refresh_status(), self.load_model(new_name)),
        )

    def _confirm_delete(self) -> None:
        if not self._model_name:
            return
        ConfirmationDialog(
            self,
            title="Delete Model",
            message=f"Are you sure you want to delete '{self._model_name}'?\n\nThis action cannot be undone.",
            confirm_text="Delete",
            on_confirm=self._do_delete,
            danger=True,
        )

    def _do_delete(self) -> None:
        target = self._model_name

        def _delete():
            self._manager.delete_model(target)

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: (self._app.refresh_status(), self._app.navigate("Models")))

        run_in_thread(_delete, on_success=_done)

    def _copy_full_name(self) -> None:
        if not self._model_name:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(self._model_name)
            self.update()
        except Exception:
            pass
        self._copy_name_btn.configure(text="Copied!", image=self._check_icon, text_color=self.GREEN)
        self.after(
            1500,
            lambda: self.winfo_exists()
            and self._copy_name_btn.configure(text="Copy Name", image=self._copy_icon, text_color=self.TEXT),
        )

    def _show_error(self, msg: str) -> None:
        self._clear_header()
        ctk.CTkLabel(
            self._header_card,
            text=f"Error: {msg}",
            font=theme.font(theme.FONT_BODY),
            text_color=theme.RED,
        ).pack(padx=16, pady=12)
