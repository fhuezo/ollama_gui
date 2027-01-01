"""Modal dialog for creating custom model variants, editing variants, or importing local GGUF files."""

from __future__ import annotations

from tkinter import filedialog
from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel, ModelDetails
from ollama_gui.services.model_manager import ModelManager, prepare_effort_overrides
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import estimate_vram_bytes, format_bytes
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.progress_bar import ProgressBarWithLabel
from ollama_gui.views.components.tooltip import SETTING_TOOLTIPS, create_help_icon


class CreateModelDialog(ctk.CTkToplevel):
    """Guided & Raw Modelfile builder using Ollama's POST /api/create API."""

    EFFORT_OPTIONS = ["Inherit", "Off", "On", "Low", "Medium", "High"]
    CTX_CHOICES = ["2048", "4096", "8192", "16384", "32768", "65536", "131072"]

    def __init__(
        self,
        master,
        manager: ModelManager,
        available_models: list[LocalModel],
        base_model: str | None = None,
        edit_existing: bool = False,
        initial_overrides: dict[str, Any] | None = None,
        on_created: Callable[[str, bool], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Edit Model Variant" if edit_existing else "Create Custom Model Variant")
        self.resizable(False, False)
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: not self._creating and self.destroy())

        self._manager = manager
        self._available_models = available_models or []
        self._model_map = {m.name: m for m in self._available_models}
        self._base_model = base_model or (self._available_models[0].name if self._available_models else "")
        self._edit_existing = edit_existing
        self._initial_overrides = dict(initial_overrides) if initial_overrides else {}
        self._on_created = on_created
        self._creating = False
        self._base_details: ModelDetails | None = None
        self._base_template = ""
        self._tpl_visible = False

        self._build()
        theme.center_window(self, master, 720, 720)

        if self._base_model:
            self._load_base_details(self._base_model, apply_overrides=True)

    def _build(self) -> None:
        # Header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(16, 8))

        title_text = "  Edit Model Variant" if self._edit_existing else "  Create Custom Model Variant"
        ctk.CTkLabel(
            hdr,
            text=title_text,
            image=icons.get_icon("variant", size=18, tone="blue"),
            compound="left",
            font=theme.font(18, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            hdr,
            text="Derived variants reuse the base model's GGUF weight blobs (~0 GB extra disk space).",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.BLUE,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        # Tabview
        self._tabs = ctk.CTkTabview(
            self,
            fg_color=theme.CARD_BG,
            corner_radius=10,
            segmented_button_fg_color=theme.SURFACE,
            segmented_button_selected_color=theme.BLUE,
            segmented_button_unselected_color=theme.SURFACE,
            command=self._on_tab_switched,
        )
        self._tabs.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        guided_tab = self._tabs.add("Guided Builder")
        raw_tab = self._tabs.add("Modelfile Preview / Raw")

        self._build_guided_tab(guided_tab)
        self._build_raw_tab(raw_tab)

        # Progress & footer
        self._progress = ProgressBarWithLabel(self)

        self._status_lbl = ctk.CTkLabel(
            self,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        )
        self._status_lbl.pack(pady=(0, 2))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=20, pady=(4, 16))

        self._cancel_btn = ctk.CTkButton(
            footer,
            text="Cancel",
            width=90,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._cancel,
        )
        self._cancel_btn.pack(side="left")

        self._create_launch_btn = ctk.CTkButton(
            footer,
            text="Create & Launch",
            image=icons.get_icon("play", size=15, tone="default"),
            compound="left",
            width=155,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            border_color=theme.BLUE,
            border_width=1,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._start_create(launch_after=True),
        )
        self._create_launch_btn.pack(side="right", padx=(8, 0))

        self._create_btn = ctk.CTkButton(
            footer,
            text="Create Variant",
            image=icons.get_icon("variant", size=15, tone="on_accent"),
            compound="left",
            width=155,
            height=36,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._start_create(launch_after=False),
        )
        self._create_btn.pack(side="right")

    def _build_guided_tab(self, parent) -> None:
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=4, pady=4)
        scroll.grid_columnconfigure(0, weight=1)

        # 1. Source Mode
        src_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        src_card.pack(fill="x", padx=6, pady=(4, 8))

        mode_row = ctk.CTkFrame(src_card, fg_color="transparent")
        mode_row.pack(fill="x", padx=12, pady=(10, 6))

        ctk.CTkLabel(
            mode_row,
            text="Source:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left", padx=(0, 10))

        self._src_mode_var = ctk.StringVar(value="From Installed Model")
        self._src_seg = ctk.CTkSegmentedButton(
            mode_row,
            values=["From Installed Model", "From Local GGUF File"],
            variable=self._src_mode_var,
            command=self._on_source_mode_changed,
            fg_color=theme.INPUT_BG,
            selected_color=theme.BLUE,
            selected_hover_color=theme.BLUE_HOVER,
            unselected_color=theme.CARD_BG,
            unselected_hover_color=theme.SURFACE_HOVER,
            font=theme.font(theme.FONT_CAPTION),
            height=28,
        )
        self._src_seg.pack(side="left")

        # Installed model picker
        self._base_row = ctk.CTkFrame(src_card, fg_color="transparent")
        self._base_row.pack(fill="x", padx=12, pady=(4, 10))
        self._base_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            self._base_row,
            text="Base Model:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            width=105,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        model_names = [m.name for m in self._available_models] or ["(no local models)"]
        self._base_var = ctk.StringVar(value=self._base_model or model_names[0])
        self._base_menu = ctk.CTkOptionMenu(
            self._base_row,
            variable=self._base_var,
            values=model_names,
            height=32,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda name: self._load_base_details(name, apply_overrides=False),
        )
        self._base_menu.grid(row=0, column=1, sticky="ew")

        # GGUF picker (hidden initially)
        self._gguf_row = ctk.CTkFrame(src_card, fg_color="transparent")
        self._gguf_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            self._gguf_row,
            text="GGUF File:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            width=105,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._gguf_var = ctk.StringVar()
        ctk.CTkEntry(
            self._gguf_row,
            textvariable=self._gguf_var,
            placeholder_text="Select a .gguf file on disk...",
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=1, sticky="ew", padx=(0, 8))

        ctk.CTkButton(
            self._gguf_row,
            text="Browse...",
            width=85,
            height=32,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._browse_gguf,
        ).grid(row=0, column=2)

        # 2. Target Name & Nickname
        id_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        id_card.pack(fill="x", padx=6, pady=(0, 8))
        id_card.grid_columnconfigure(1, weight=1)
        id_card.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(
            id_card,
            text="New Model Name:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=0, padx=(12, 8), pady=10, sticky="w")

        default_new_name = (
            self._base_model
            if self._edit_existing
            else (f"{self._base_model.split(':')[0]}:custom" if self._base_model else "my-model:custom")
        )
        self._new_name_var = ctk.StringVar(value=default_new_name)
        ctk.CTkEntry(
            id_card,
            textvariable=self._new_name_var,
            placeholder_text="e.g. qwen3-coder:32k-low",
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=1, padx=(0, 12), pady=10, sticky="ew")

        ctk.CTkLabel(
            id_card,
            text="Nickname:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=2, padx=(0, 8), pady=10, sticky="w")

        self._nick_var = ctk.StringVar(
            value=config.get_nickname(self._base_model) if self._edit_existing else ""
        )
        ctk.CTkEntry(
            id_card,
            textvariable=self._nick_var,
            placeholder_text="Optional display name",
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=3, padx=(0, 12), pady=10, sticky="ew")

        # 3. Default Reasoning / Thinking Effort
        eff_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        eff_card.pack(fill="x", padx=6, pady=(0, 8))

        eff_top = ctk.CTkFrame(eff_card, fg_color="transparent")
        eff_top.pack(fill="x", padx=12, pady=(10, 4))

        ctk.CTkLabel(
            eff_top,
            text="Default Reasoning / Thinking Effort:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        create_help_icon(eff_top, SETTING_TOOLTIPS["think"]).pack(side="left", padx=(4, 0))

        self._effort_hint_lbl = ctk.CTkLabel(
            eff_top,
            text="",
            font=theme.font(theme.FONT_MICRO),
            text_color=theme.AMBER,
        )
        self._effort_hint_lbl.pack(side="right")

        eff_ctrl = ctk.CTkFrame(eff_card, fg_color="transparent")
        eff_ctrl.pack(fill="x", padx=12, pady=(0, 10))

        self._effort_var = ctk.StringVar(value="Inherit")
        ctk.CTkOptionMenu(
            eff_ctrl,
            variable=self._effort_var,
            values=self.EFFORT_OPTIONS,
            width=130,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).pack(side="left", padx=(0, 14))

        self._bake_effort_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            eff_ctrl,
            text="Bake effort into variant template/system prompt (for VSCode/IDE clients)",
            variable=self._bake_effort_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            height=20,
        ).pack(side="left")
        create_help_icon(eff_ctrl, SETTING_TOOLTIPS["bake_effort"]).pack(side="left", padx=(4, 0))

        # 4. Parameters Grid
        param_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        param_card.pack(fill="x", padx=6, pady=(0, 8))
        for c in range(4):
            param_card.grid_columnconfigure(c, weight=1)

        hdr_p = ctk.CTkFrame(param_card, fg_color="transparent")
        hdr_p.grid(row=0, column=0, columnspan=4, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(
            hdr_p,
            text="Modelfile Parameters (leave blank to inherit base default)",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        self._vram_lbl = ctk.CTkLabel(
            hdr_p,
            text="",
            font=theme.font(theme.FONT_MICRO),
            text_color=theme.TEXT_DIM,
        )
        self._vram_lbl.pack(side="right")

        self._num_ctx_var = ctk.StringVar(value="8192")
        self._num_ctx_var.trace_add("write", lambda *_: self._update_vram_hint())
        self._temp_var = ctk.StringVar()
        self._top_p_var = ctk.StringVar()
        self._top_k_var = ctk.StringVar()
        self._min_p_var = ctk.StringVar()
        self._repeat_var = ctk.StringVar()
        self._predict_var = ctk.StringVar()
        self._num_gpu_var = ctk.StringVar()
        self._stop_var = ctk.StringVar()

        # Row 1: num_ctx, temperature, top_p, top_k
        self._param_label(param_card, "num_ctx", 1, 0, tooltip=SETTING_TOOLTIPS["num_ctx"])
        ctk.CTkComboBox(
            param_card,
            variable=self._num_ctx_var,
            values=self.CTX_CHOICES,
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._update_vram_hint(),
        ).grid(row=2, column=0, padx=(12, 6), pady=(0, 8), sticky="ew")

        self._param_entry(param_card, "temperature (0-2)", self._temp_var, "e.g. 0.2", 1, 1, tooltip=SETTING_TOOLTIPS["temperature"])
        self._param_entry(param_card, "top_p (0-1)", self._top_p_var, "e.g. 0.9", 1, 2, tooltip=SETTING_TOOLTIPS["top_p"])
        self._param_entry(param_card, "top_k", self._top_k_var, "e.g. 40", 1, 3, pad_right=12, tooltip=SETTING_TOOLTIPS["top_k"])

        # Row 2: min_p, repeat_penalty, num_predict, num_gpu
        self._param_entry(param_card, "min_p", self._min_p_var, "e.g. 0.05", 3, 0, pad_left=12, tooltip=SETTING_TOOLTIPS["min_p"])
        self._param_entry(param_card, "repeat_penalty", self._repeat_var, "e.g. 1.1", 3, 1, tooltip=SETTING_TOOLTIPS["repeat_penalty"])
        self._param_entry(param_card, "num_predict", self._predict_var, "e.g. 4096", 3, 2, tooltip=SETTING_TOOLTIPS["num_predict"])
        self._param_entry(param_card, "num_gpu", self._num_gpu_var, "auto / 99", 3, 3, pad_right=12, tooltip=SETTING_TOOLTIPS["num_gpu"])

        # Row 3: stop sequences
        stop_hdr = ctk.CTkFrame(param_card, fg_color="transparent")
        stop_hdr.grid(row=5, column=0, columnspan=4, padx=12, pady=(2, 2), sticky="w")
        ctk.CTkLabel(
            stop_hdr,
            text="stop sequences (comma-separated):",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
        ).pack(side="left")
        create_help_icon(stop_hdr, SETTING_TOOLTIPS["stop"], font_size=12).pack(side="left", padx=(4, 0))
        ctk.CTkEntry(
            param_card,
            textvariable=self._stop_var,
            placeholder_text="Optional, e.g. <|im_end|>, <|endoftext|>",
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=6, column=0, columnspan=4, padx=12, pady=(0, 10), sticky="ew")

        # 5. System Prompt
        sys_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        sys_card.pack(fill="x", padx=6, pady=(0, 8))

        sys_title = ctk.CTkFrame(sys_card, fg_color="transparent")
        sys_title.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(
            sys_title,
            text="System Prompt",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        create_help_icon(sys_title, SETTING_TOOLTIPS["system"]).pack(side="left", padx=(4, 0))

        self._system_box = ctk.CTkTextbox(
            sys_card,
            height=84,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            wrap="word",
        )
        self._system_box.pack(fill="x", padx=12, pady=(0, 10))

        # 6. Template Override (collapsible)
        tpl_card = ctk.CTkFrame(scroll, fg_color=theme.SURFACE, corner_radius=8)
        tpl_card.pack(fill="x", padx=6, pady=(0, 8))

        tpl_hdr = ctk.CTkFrame(tpl_card, fg_color="transparent")
        tpl_hdr.pack(fill="x", padx=12, pady=8)

        self._tpl_toggle_btn = ctk.CTkButton(
            tpl_hdr,
            text="Template Override (Advanced)",
            image=icons.get_icon("chevron_right", size=14, tone="default"),
            compound="left",
            width=225,
            height=26,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            anchor="w",
            command=self._toggle_template_box,
        )
        self._tpl_toggle_btn.pack(side="left")
        create_help_icon(tpl_hdr, SETTING_TOOLTIPS["template"]).pack(side="left", padx=(2, 0))

        ctk.CTkButton(
            tpl_hdr,
            text="Reset to Base Template",
            width=155,
            height=26,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
            command=self._reset_template,
        ).pack(side="right")

        self._tpl_box = ctk.CTkTextbox(
            tpl_card,
            height=100,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            text_color=theme.CODE_TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="none",
        )

    def _param_label(
        self,
        parent,
        label: str,
        row: int,
        col: int,
        pad_left: int = 6,
        pad_right: int = 6,
        tooltip: str | None = None,
    ) -> None:
        if col == 0:
            pad_left = 12
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.grid(row=row, column=col, padx=(pad_left, pad_right), pady=(2, 2), sticky="w")
        ctk.CTkLabel(
            hdr,
            text=label,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
        ).pack(side="left")
        if tooltip:
            create_help_icon(hdr, tooltip, font_size=12).pack(side="left", padx=(4, 0))

    def _param_entry(
        self,
        parent,
        label: str,
        var: ctk.StringVar,
        placeholder: str,
        label_row: int,
        col: int,
        pad_left: int = 6,
        pad_right: int = 6,
        tooltip: str | None = None,
    ) -> None:
        if col == 0:
            pad_left = 12
        self._param_label(parent, label, label_row, col, pad_left, pad_right, tooltip=tooltip)
        ctk.CTkEntry(
            parent,
            textvariable=var,
            placeholder_text=placeholder,
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=label_row + 1, column=col, padx=(pad_left, pad_right), pady=(0, 8), sticky="ew")

    def _build_raw_tab(self, parent) -> None:
        top = ctk.CTkFrame(parent, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(8, 4))

        self._use_raw_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            top,
            text="Use raw Modelfile directly on Create (ignores Guided form changes)",
            variable=self._use_raw_var,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            height=20,
        ).pack(side="left")

        ctk.CTkButton(
            top,
            text="Sync from Guided",
            width=130,
            height=28,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._sync_raw_from_guided,
        ).pack(side="right")

        self._raw_box = ctk.CTkTextbox(
            parent,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            text_color=theme.CODE_TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="none",
        )
        self._raw_box.pack(fill="both", expand=True, padx=10, pady=(4, 10))

    def _on_source_mode_changed(self, mode: str) -> None:
        if mode == "From Local GGUF File":
            self._base_row.pack_forget()
            self._gguf_row.pack(fill="x", padx=12, pady=(4, 10))
            self._effort_hint_lbl.configure(text="Local GGUF import")
        else:
            self._gguf_row.pack_forget()
            self._base_row.pack(fill="x", padx=12, pady=(4, 10))
            self._load_base_details(self._base_var.get(), apply_overrides=False)

    def _browse_gguf(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select GGUF Model File",
            filetypes=[("GGUF Files", "*.gguf"), ("All Files", "*.*")],
        )
        if path:
            self._gguf_var.set(path)
            if not self._new_name_var.get().strip() or self._new_name_var.get().endswith(":custom"):
                stem = path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0].lower().replace(" ", "-")
                self._new_name_var.set(stem[:48])

    def _toggle_template_box(self) -> None:
        if self._tpl_visible:
            self._tpl_box.pack_forget()
            self._tpl_toggle_btn.configure(image=icons.get_icon("chevron_right", size=14, tone="default"))
            self._tpl_visible = False
        else:
            self._tpl_box.pack(fill="x", padx=12, pady=(0, 10))
            self._tpl_toggle_btn.configure(image=icons.get_icon("chevron_down", size=14, tone="default"))
            self._tpl_visible = True

    def _reset_template(self) -> None:
        self._tpl_box.delete("1.0", "end")
        if self._base_template:
            self._tpl_box.insert("1.0", self._base_template)

    def _load_base_details(self, model_name: str, apply_overrides: bool = False) -> None:
        if not model_name or model_name == "(no local models)":
            return
        self._status_lbl.configure(text=f"Loading base metadata for {model_name}...", text_color=theme.TEXT_DIM)

        def _fetch():
            return self._manager.get_model_details(model_name)

        def _done(details: ModelDetails):
            if self.winfo_exists():
                self.after(0, lambda: self._apply_base_details(details, apply_overrides))

        def _err(_exc):
            if self.winfo_exists():
                self.after(0, lambda: self.winfo_exists() and self._status_lbl.configure(text=""))

        run_in_thread(_fetch, on_success=_done, on_error=_err)

    def _apply_base_details(self, details: ModelDetails, apply_overrides: bool) -> None:
        if not self.winfo_exists():
            return
        self._base_details = details
        self._base_template = details.template or ""
        self._status_lbl.configure(text="")

        if details.thinking_levels:
            self._effort_hint_lbl.configure(text=f"Supported: {', '.join(details.thinking_levels)}")
        else:
            self._effort_hint_lbl.configure(text="Standard model")

        params = dict(details.parameters or {})
        saved_cfg = config.get_model_config(details.name)

        # Populate parameters
        ctx_val = (
            self._initial_overrides.get("num_ctx") if apply_overrides else None
        ) or params.get("num_ctx") or saved_cfg.get("num_ctx") or 8192
        self._num_ctx_var.set(str(ctx_val))

        def _pick(key: str) -> str:
            if apply_overrides and key in self._initial_overrides and self._initial_overrides[key] is not None:
                return str(self._initial_overrides[key])
            if key in params and params[key] is not None:
                return str(params[key])
            if apply_overrides and key in saved_cfg and saved_cfg[key] is not None:
                return str(saved_cfg[key])
            return ""

        self._temp_var.set(_pick("temperature"))
        self._top_p_var.set(_pick("top_p"))
        self._top_k_var.set(_pick("top_k"))
        self._min_p_var.set(_pick("min_p"))
        self._repeat_var.set(_pick("repeat_penalty"))
        self._predict_var.set(_pick("num_predict"))
        self._num_gpu_var.set(_pick("num_gpu"))

        stop_val = params.get("stop")
        if isinstance(stop_val, list):
            self._stop_var.set(", ".join(str(s) for s in stop_val))
        elif stop_val:
            self._stop_var.set(str(stop_val))
        else:
            self._stop_var.set("")

        # System prompt
        sys_txt = (
            (self._initial_overrides.get("system") if apply_overrides else None)
            or details.system_prompt
            or (saved_cfg.get("system") if apply_overrides else "")
            or ""
        )
        self._system_box.delete("1.0", "end")
        if sys_txt:
            self._system_box.insert("1.0", sys_txt)

        # Template
        self._tpl_box.delete("1.0", "end")
        if self._base_template:
            self._tpl_box.insert("1.0", self._base_template)

        # Effort
        if apply_overrides and self._initial_overrides.get("think"):
            eff = str(self._initial_overrides["think"]).capitalize()
            if eff in self.EFFORT_OPTIONS:
                self._effort_var.set(eff)

        self._update_vram_hint()
        self._sync_raw_from_guided()

    def _update_vram_hint(self) -> None:
        base_name = self._base_var.get()
        m = self._model_map.get(base_name)
        try:
            ctx = int(self._num_ctx_var.get().strip().split()[0])
        except ValueError:
            self._vram_lbl.configure(text="")
            return
        if m and m.size > 0 and ctx > 0:
            kv_bpt = self._base_details.kv_bytes_per_token if (self._base_details and self._base_details.name == base_name) else None
            est = estimate_vram_bytes(m.size, ctx, m.parameter_size, kv_bytes_per_token=kv_bpt)
            self._vram_lbl.configure(text=f"Est. VRAM: ~{format_bytes(est)}")
        else:
            self._vram_lbl.configure(text="")

    def _collect_parameters(self) -> dict[str, Any]:
        params: dict[str, Any] = {}

        def _parse_int(val: str) -> int | None:
            s = val.strip()
            if not s:
                return None
            return int(s.split()[0].replace(",", ""))

        def _parse_float(val: str) -> float | None:
            s = val.strip()
            if not s:
                return None
            return float(s)

        for key, var, parser in (
            ("num_ctx", self._num_ctx_var, _parse_int),
            ("temperature", self._temp_var, _parse_float),
            ("top_p", self._top_p_var, _parse_float),
            ("top_k", self._top_k_var, _parse_int),
            ("min_p", self._min_p_var, _parse_float),
            ("repeat_penalty", self._repeat_var, _parse_float),
            ("num_predict", self._predict_var, _parse_int),
            ("num_gpu", self._num_gpu_var, _parse_int),
        ):
            raw = var.get().strip()
            if raw:
                try:
                    parsed = parser(raw)
                    if parsed is not None:
                        params[key] = parsed
                except ValueError:
                    raise ValueError(f"Invalid numeric value for '{key}': {raw}")

        stop_raw = self._stop_var.get().strip()
        if stop_raw:
            stops = [s.strip() for s in stop_raw.split(",") if s.strip()]
            if stops:
                params["stop"] = stops

        return params

    def _build_modelfile_preview(self) -> str:
        lines: list[str] = []
        is_gguf = self._src_mode_var.get() == "From Local GGUF File"
        if is_gguf:
            gguf = self._gguf_var.get().strip() or "/path/to/model.gguf"
            lines.append(f"FROM {gguf}")
        else:
            lines.append(f"FROM {self._base_var.get().strip()}")

        try:
            params = self._collect_parameters()
        except ValueError:
            params = {}

        for k, v in params.items():
            if k == "stop" and isinstance(v, list):
                for s in v:
                    lines.append(f'PARAMETER stop "{s}"')
            else:
                lines.append(f"PARAMETER {k} {v}")

        sys_txt = self._system_box.get("1.0", "end").strip()
        tpl_txt = self._tpl_box.get("1.0", "end").strip()
        effort = self._effort_var.get()
        if self._bake_effort_var.get() and effort != "Inherit":
            sys_txt_baked, tpl_txt_baked = prepare_effort_overrides(
                self._base_details, effort.lower(), sys_txt or None, tpl_txt or None
            )
            sys_txt = sys_txt_baked or ""
            tpl_txt = tpl_txt_baked or ""

        if sys_txt:
            lines.append(f'SYSTEM """\n{sys_txt}\n"""')
        if tpl_txt and tpl_txt != self._base_template.strip():
            lines.append(f'TEMPLATE """\n{tpl_txt}\n"""')

        return "\n".join(lines)

    def _sync_raw_from_guided(self) -> None:
        if getattr(self, "_use_raw_var", None) and self._use_raw_var.get():
            return
        preview = self._build_modelfile_preview()
        self._raw_box.delete("1.0", "end")
        self._raw_box.insert("1.0", preview)

    def _on_tab_switched(self) -> None:
        if self._tabs.get() == "Modelfile Preview / Raw":
            self._sync_raw_from_guided()

    def _start_create(self, launch_after: bool) -> None:
        if self._creating:
            return

        new_name = self._new_name_var.get().strip()
        if not new_name:
            self._status_lbl.configure(text="⚠ Please enter a name for the new model.", text_color=theme.AMBER)
            return

        is_gguf = self._src_mode_var.get() == "From Local GGUF File"
        use_raw = self._use_raw_var.get()
        raw_modelfile = self._raw_box.get("1.0", "end").strip() if use_raw else None

        gguf_path = self._gguf_var.get().strip() if is_gguf else None
        from_model = None if is_gguf else self._base_var.get().strip()

        if not use_raw:
            if is_gguf and not gguf_path:
                self._status_lbl.configure(text="⚠ Please select a .gguf file.", text_color=theme.AMBER)
                return
            if not is_gguf and (not from_model or from_model == "(no local models)"):
                self._status_lbl.configure(text="⚠ Please select a base model.", text_color=theme.AMBER)
                return

        try:
            parameters = {} if use_raw else self._collect_parameters()
        except ValueError as exc:
            self._status_lbl.configure(text=f"⚠ {exc}", text_color=theme.AMBER)
            return

        sys_txt = self._system_box.get("1.0", "end").strip() or None
        tpl_raw = self._tpl_box.get("1.0", "end").strip()
        tpl_override = tpl_raw if (tpl_raw and tpl_raw != self._base_template.strip()) else None
        effort = self._effort_var.get().lower()
        bake_effort = self._bake_effort_var.get()
        nickname = self._nick_var.get().strip()

        self._creating = True
        self._create_btn.configure(state="disabled", text="Creating...", image=None)
        self._create_launch_btn.configure(state="disabled")
        self._cancel_btn.configure(state="disabled")
        self._progress.pack(fill="x", padx=20, pady=(0, 6))
        self._progress.reset()
        self._status_lbl.configure(text="Sending request to Ollama...", text_color=theme.BLUE)

        def _on_prog(status: str, pct: float) -> None:
            if self.winfo_exists():
                self.after(0, lambda: self.winfo_exists() and self._progress.update_progress(pct, status))

        def _work():
            self._manager.create_custom_model(
                name=new_name,
                from_model=from_model,
                gguf_path=gguf_path,
                system=sys_txt,
                template=tpl_override,
                parameters=parameters or None,
                raw_modelfile=raw_modelfile,
                default_effort=None if effort == "inherit" else effort,
                bake_effort=bake_effort,
                nickname=nickname,
                base_details=self._base_details,
                progress_callback=_on_prog,
            )

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._on_create_success(new_name, launch_after))

        def _err(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._on_create_error(str(exc)))

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _on_create_success(self, new_name: str, launch_after: bool) -> None:
        if not self.winfo_exists():
            return
        self._creating = False
        self._progress.update_progress(100.0, f"✅ Created {new_name}")
        self._status_lbl.configure(text=f"✅ Model '{new_name}' created!", text_color=theme.GREEN)
        if self._on_created:
            self._on_created(new_name, launch_after)
        self.after(550, lambda: self.winfo_exists() and self.destroy())

    def _on_create_error(self, msg: str) -> None:
        if not self.winfo_exists():
            return
        self._creating = False
        self._create_btn.configure(
            state="normal",
            text="Create Variant",
            image=icons.get_icon("variant", size=15, tone="on_accent"),
        )
        self._create_launch_btn.configure(state="normal")
        self._cancel_btn.configure(state="normal")
        self._progress.update_progress(0.0, f"❌ {msg}")
        self._status_lbl.configure(text=f"❌ {msg}", text_color=theme.RED)

    def _cancel(self) -> None:
        if not self._creating:
            self.destroy()
