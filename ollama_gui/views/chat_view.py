"""Chat view — multi-turn developer testing interface with thinking trace, effort control, and abort."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import ChatMessage, ServerStatus
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import format_ctx_short
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.tooltip import ToolTip

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class ChatView(ctk.CTkFrame):
    """Multi-turn chat panel with per-model effort defaults, thinking trace view, and generation abort."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    AMBER = theme.AMBER

    EFFORT_VALUES = ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"]
    CTX_VALUES = ["Active / Saved", "2048", "4096", "8192", "16384", "32768", "65536", "131072"]

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._generating = False
        self._stop_event = threading.Event()
        self._models_list: list[str] = []
        self._display_to_model: dict[str, str] = {}
        self._model_to_display: dict[str, str] = {}
        self._setting_preset = False
        self._last_meta: dict[str, Any] | None = None
        self._messages: list[ChatMessage] = []
        self._in_thinking_block = False
        self._last_assistant_text = ""
        self._build()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    @property
    def _client(self) -> OllamaClient:
        return self._app.client

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 8))
        top.grid_columnconfigure(2, weight=1)

        ctk.CTkLabel(
            top,
            text="  Chat",
            image=icons.get_icon("chat", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w")

        self._model_var = ctk.StringVar(value="Select a model...")
        self._model_var.trace_add("write", lambda *_: self._on_model_selected())

        self._model_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._model_var,
            values=["Loading..."],
            width=190,
            height=34,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._model_dropdown.grid(row=0, column=1, padx=(12, 8), sticky="w")

        self._active_ctx_badge = ctk.CTkLabel(
            top,
            text="",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.BLUE,
            anchor="w",
        )
        self._active_ctx_badge.grid(row=0, column=2, padx=4, sticky="w")
        self._active_ctx_tooltip = ToolTip(self._active_ctx_badge, "")

        btn_frame = ctk.CTkFrame(top, fg_color="transparent")
        btn_frame.grid(row=0, column=3, sticky="e")

        self._multi_turn_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            btn_frame,
            text="Multi-turn",
            variable=self._multi_turn_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            progress_color=self.BLUE,
            width=80,
        ).pack(side="left", padx=(0, 6))

        self._copy_icon = icons.get_icon("copy", size=16, tone="default")
        self._check_icon = icons.get_icon("check", size=16, tone="green")
        self._copy_last_btn = ctk.CTkButton(
            btn_frame,
            text="",
            image=self._copy_icon,
            width=32,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._copy_last_response,
        )
        self._copy_last_btn.pack(side="left", padx=2)
        ToolTip(self._copy_last_btn, "Copy last assistant response")

        clear_btn = ctk.CTkButton(
            btn_frame,
            text="",
            image=icons.get_icon("trash", size=16, tone="default"),
            width=32,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._clear_chat,
        )
        clear_btn.pack(side="left", padx=2)
        ToolTip(clear_btn, "Clear chat history")

        self._sys_toggle_btn = ctk.CTkButton(
            btn_frame,
            text="System ●",
            image=icons.get_icon("edit", size=15, tone="default"),
            compound="left",
            width=96,
            height=32,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._toggle_system_prompt,
        )
        self._sys_toggle_btn.pack(side="left", padx=2)
        ToolTip(self._sys_toggle_btn, "Show or hide active system prompt")

        self._params_toggle_btn = ctk.CTkButton(
            btn_frame,
            text="Settings",
            image=icons.get_icon("settings", size=15, tone="default"),
            compound="left",
            width=94,
            height=32,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._toggle_params,
        )
        self._params_toggle_btn.pack(side="left", padx=(2, 0))
        ToolTip(self._params_toggle_btn, "Toggle model sampling and context parameters")

        # System prompt drawer (hidden by default, still active when non-empty!)
        self._sys_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=8, border_width=1, border_color=theme.BORDER)
        self._sys_visible = False

        sys_hdr = ctk.CTkFrame(self._sys_frame, fg_color="transparent")
        sys_hdr.pack(fill="x", padx=12, pady=(8, 2))
        ctk.CTkLabel(
            sys_hdr,
            text="Active System Prompt (applies even when collapsed):",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT_DIM,
        ).pack(side="left")
        ctk.CTkButton(
            sys_hdr,
            text="Load Model Default",
            width=136,
            height=26,
            corner_radius=6,
            font=theme.font(theme.FONT_MICRO),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._load_model_default_system,
        ).pack(side="right")

        self._sys_entry = ctk.CTkTextbox(
            self._sys_frame,
            height=64,
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_BODY),
            wrap="word",
            border_color=theme.BORDER_STRONG,
            border_width=1,
        )
        self._sys_entry.pack(fill="x", padx=12, pady=(2, 10))
        self._sys_entry.insert("1.0", "You are a senior software developer. Write clean, well-documented code.")
        self._sys_entry.bind("<KeyRelease>", lambda _: self._update_sys_indicator())

        # Model settings drawer (hidden by default)
        self._params_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=8, border_width=1, border_color=theme.BORDER)
        self._params_visible = False
        for c in range(4):
            self._params_frame.grid_columnconfigure(c, weight=1)

        presets_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        presets_frame.grid(row=0, column=0, columnspan=4, padx=12, pady=(10, 4), sticky="ew")

        ctk.CTkLabel(
            presets_frame,
            text="Presets:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT,
        ).pack(side="left", padx=(0, 8))

        self._preset_btn = ctk.CTkSegmentedButton(
            presets_frame,
            values=["Default", "Coding", "Reasoning", "Creative"],
            command=self._on_preset_changed,
            fg_color=theme.INPUT_BG,
            selected_color=theme.BLUE_BTN,
            selected_hover_color=theme.BLUE_BTN_HOVER,
            unselected_color=theme.SURFACE,
            unselected_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            height=28,
        )
        self._preset_btn.pack(side="left")
        self._preset_btn.set("Default")

        self._show_thinking_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            presets_frame,
            text="Show Thinking Trace",
            variable=self._show_thinking_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            height=22,
        ).pack(side="right")

        ctx_tip = (
            "Controls the context window for this request.\n\n"
            "'Active / Saved' respects whatever context is currently loaded in VRAM "
            "or configured in Model Details, preventing unnecessary reloads."
        )
        temp_tip = "Controls randomness (0.0 = deterministic coding, 1.0+ = creative)."
        predict_tip = "Maximum tokens to generate per turn (-1 = unlimited)."
        effort_tip = (
            "Controls reasoning/thinking depth sent via Ollama's top-level 'think' API field.\n"
            "• Off / On: binary toggle (Qwen3, DeepSeek-R1)\n"
            "• Low / Medium / High: variable effort (GPT-OSS)"
        )

        # Col 0: num_ctx
        ctx_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        ctx_frame.grid(row=1, column=0, padx=12, pady=(4, 12), sticky="nsew")
        ctx_title = ctk.CTkFrame(ctx_frame, fg_color="transparent")
        ctx_title.pack(fill="x")
        ctk.CTkLabel(ctx_title, text="Context (num_ctx)", font=theme.font(theme.FONT_CAPTION, "bold"), text_color=self.TEXT).pack(side="left")
        ci = ctk.CTkLabel(ctx_title, text="ⓘ", font=theme.font(theme.FONT_CAPTION), text_color=self.BLUE, cursor="hand2")
        ci.pack(side="left", padx=4)
        ToolTip(ci, ctx_tip)

        self._ctx_var = ctk.StringVar(value="Active / Saved")
        ctk.CTkOptionMenu(
            ctx_frame,
            variable=self._ctx_var,
            values=self.CTX_VALUES,
            width=140,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.SURFACE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_param_changed,
        ).pack(anchor="w", pady=(4, 0))

        # Col 1: temperature
        temp_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        temp_frame.grid(row=1, column=1, padx=12, pady=(4, 12), sticky="nsew")
        temp_title = ctk.CTkFrame(temp_frame, fg_color="transparent")
        temp_title.pack(fill="x")
        ctk.CTkLabel(temp_title, text="Temperature", font=theme.font(theme.FONT_CAPTION, "bold"), text_color=self.TEXT).pack(side="left")
        ti = ctk.CTkLabel(temp_title, text="ⓘ", font=theme.font(theme.FONT_CAPTION), text_color=self.BLUE, cursor="hand2")
        ti.pack(side="left", padx=4)
        ToolTip(ti, temp_tip)
        self._temp_lbl = ctk.CTkLabel(temp_title, text="0.7", font=theme.font(theme.FONT_CAPTION), text_color=self.BLUE)
        self._temp_lbl.pack(side="right")

        self._temp_slider = ctk.CTkSlider(
            temp_frame,
            from_=0.0,
            to=2.0,
            number_of_steps=20,
            width=145,
            height=16,
            progress_color=self.BLUE,
            button_color=self.BLUE,
            button_hover_color=theme.BLUE_HOVER,
            fg_color=theme.BORDER_STRONG,
            command=self._on_temp_slider,
        )
        self._temp_slider.set(0.7)
        self._temp_slider.pack(anchor="w", pady=(8, 0))

        # Col 2: num_predict
        predict_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        predict_frame.grid(row=1, column=2, padx=12, pady=(4, 12), sticky="nsew")
        predict_title = ctk.CTkFrame(predict_frame, fg_color="transparent")
        predict_title.pack(fill="x")
        ctk.CTkLabel(predict_title, text="Max Tokens", font=theme.font(theme.FONT_CAPTION, "bold"), text_color=self.TEXT).pack(side="left")
        pi = ctk.CTkLabel(predict_title, text="ⓘ", font=theme.font(theme.FONT_CAPTION), text_color=self.BLUE, cursor="hand2")
        pi.pack(side="left", padx=4)
        ToolTip(pi, predict_tip)

        self._predict_var = ctk.StringVar(value="Default (Infinite)")
        ctk.CTkOptionMenu(
            predict_frame,
            variable=self._predict_var,
            values=["Default (Infinite)", "512", "1024", "2048", "4096", "8192"],
            width=140,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.SURFACE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_param_changed,
        ).pack(anchor="w", pady=(4, 0))

        # Col 3: Thinking / Effort
        eff_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        eff_frame.grid(row=1, column=3, padx=12, pady=(4, 12), sticky="nsew")
        eff_title = ctk.CTkFrame(eff_frame, fg_color="transparent")
        eff_title.pack(fill="x")
        ctk.CTkLabel(eff_title, text="Thinking / Effort", font=theme.font(theme.FONT_CAPTION, "bold"), text_color=self.TEXT).pack(side="left")
        ei = ctk.CTkLabel(eff_title, text="ⓘ", font=theme.font(theme.FONT_CAPTION), text_color=self.BLUE, cursor="hand2")
        ei.pack(side="left", padx=4)
        ToolTip(ei, effort_tip)

        self._effort_var = ctk.StringVar(value="Auto")
        ctk.CTkOptionMenu(
            eff_frame,
            variable=self._effort_var,
            values=self.EFFORT_VALUES,
            width=125,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.SURFACE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_param_changed,
        ).pack(anchor="w", pady=(4, 0))

        # Chat history (scrollable)
        self._chat_area = ctk.CTkTextbox(
            self,
            fg_color=self.CARD_BG,
            corner_radius=12,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_BODY_LG),
            wrap="word",
            state="disabled",
            border_color=theme.BORDER_STRONG,
            border_width=1,
        )
        self._chat_area.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 8))
        self.apply_theme_tags()

        # Input area
        input_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=12, border_width=1, border_color=theme.BORDER)
        input_frame.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 20))
        input_frame.grid_columnconfigure(0, weight=1)

        self._input_box = ctk.CTkTextbox(
            input_frame,
            height=64,
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_BODY_LG),
            wrap="word",
            border_width=0,
        )
        self._input_box.grid(row=0, column=0, sticky="ew", padx=(12, 0), pady=10)
        self._input_box.bind("<Shift-Return>", lambda e: None)
        self._input_box.bind("<Return>", self._on_enter)

        self._send_icon = icons.get_icon("send", size=16, tone="on_accent")
        self._stop_icon = icons.get_icon("stop", size=16, tone="on_accent")
        self._send_btn = ctk.CTkButton(
            input_frame,
            text="Send",
            image=self._send_icon,
            compound="left",
            width=96,
            height=40,
            corner_radius=8,
            font=theme.font(theme.FONT_BODY, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=self._on_send_or_stop,
        )
        self._send_btn.grid(row=0, column=1, padx=12, pady=10)

    def apply_theme_tags(self) -> None:
        """Apply resolved theme colors and scaled fonts to underlying Tk textbox tags."""
        tb = self._chat_area._textbox
        tb.tag_configure(
            "user",
            foreground=theme.get_tk_color(theme.BLUE),
            font=theme.tk_font(theme.FONT_BODY_LG, "bold", widget=tb),
        )
        tb.tag_configure(
            "assistant",
            foreground=theme.get_tk_color(theme.GREEN),
            font=theme.tk_font(theme.FONT_BODY_LG, "bold", widget=tb),
        )
        tb.tag_configure(
            "dim",
            foreground=theme.get_tk_color(theme.TEXT_DIM),
            font=theme.tk_font(theme.FONT_CAPTION, mono=True, widget=tb),
        )
        tb.tag_configure(
            "thinking",
            foreground=theme.get_tk_color(theme.THINK_TEXT),
            font=theme.tk_font(theme.FONT_BODY, mono=True, widget=tb),
        )
        tb.tag_configure(
            "thinking_hdr",
            foreground=theme.get_tk_color(theme.AMBER),
            font=theme.tk_font(theme.FONT_BODY, "bold", widget=tb),
        )

    def _on_enter(self, event) -> str:
        if not event.state & 0x1:
            self._send_message()
            return "break"
        return ""

    def _on_send_or_stop(self) -> None:
        if self._generating:
            self._stop_event.set()
            self._send_btn.configure(state="disabled", text="Stopping...", image=None)
        else:
            self._send_message()

    def refresh_models(self) -> None:
        def _fetch():
            return self._manager.refresh_models()

        def _on_done(models):
            if self.winfo_exists():
                self.after(0, lambda: self._update_models(models))

        run_in_thread(_fetch, on_success=_on_done)

    def _update_models(self, models) -> None:
        self._display_to_model.clear()
        self._model_to_display.clear()
        display_names = []

        for m in models:
            display = f"{m.nickname} ({m.name})" if m.nickname else m.name
            self._display_to_model[display] = m.name
            self._model_to_display[m.name] = display
            display_names.append(display)

        self._models_list = [m.name for m in models]
        if display_names:
            self._model_dropdown.configure(values=display_names)
            curr = self._model_var.get()
            if curr in ("Select a model...", "Loading...", "No models available") or curr not in display_names:
                self._model_var.set(display_names[0])
        else:
            self._model_dropdown.configure(values=["No models available"])
            self._model_var.set("No models available")
        self._on_model_selected()

    def select_model(self, model_name: str) -> None:
        self.refresh_models()
        display = self._model_to_display.get(model_name)
        self._model_var.set(display if display else model_name)
        self._on_model_selected()

    def _current_model_name(self) -> str:
        sel = self._model_var.get()
        return self._display_to_model.get(sel, sel)

    def _on_model_selected(self) -> None:
        self._update_active_ctx_badge()
        model_name = self._current_model_name()
        if not model_name or model_name in ("Select a model...", "Loading...", "No models available"):
            return
        saved_cfg = config.get_model_config(model_name)
        self._setting_preset = True
        try:
            think = saved_cfg.get("think")
            if isinstance(think, bool):
                self._effort_var.set("On" if think else "Off")
            elif isinstance(think, str) and (
                matched_eff := next(
                    (v for v in self.EFFORT_VALUES if v.lower() == think.strip().lower()),
                    None,
                )
            ):
                self._effort_var.set(matched_eff)
            else:
                self._effort_var.set("Auto")

            if "temperature" in saved_cfg:
                t = float(saved_cfg["temperature"])
                self._temp_slider.set(t)
                self._temp_lbl.configure(text=f"{t:.1f}")
        finally:
            self._setting_preset = False

    def on_status_update(self, _status: ServerStatus) -> None:
        """Keep the active context badge in sync with background StatusMonitor ticks."""
        if self.winfo_exists():
            self._update_active_ctx_badge()

    def _update_active_ctx_badge(self) -> None:
        model_name = self._current_model_name()
        if not model_name or model_name in ("Select a model...", "Loading...", "No models available"):
            self._active_ctx_badge.configure(text="")
            self._active_ctx_tooltip.text = ""
            return

        status = getattr(self._app.monitor, "last_status", None)
        running_model = None
        if status and status.running_models:
            running_model = next((rm for rm in status.running_models if rm.name == model_name), None)

        if running_model and running_model.active_context_length:
            ctx_val = running_model.active_context_length
            ctx_k = format_ctx_short(ctx_val)
            self._active_ctx_badge.configure(
                text=f"● {ctx_k} VRAM",
                text_color=self.GREEN,
            )
            self._active_ctx_tooltip.text = f"Active in VRAM: {ctx_val:,} tokens ({ctx_k})"
        else:
            saved_ctx = config.get_model_context(model_name, 8192)
            ctx_k = format_ctx_short(saved_ctx)
            self._active_ctx_badge.configure(
                text=f"{ctx_k} saved",
                text_color=self.BLUE,
            )
            self._active_ctx_tooltip.text = f"Saved default context: {saved_ctx:,} tokens ({ctx_k})"

    def _update_sys_indicator(self) -> None:
        has_sys = bool(self._sys_entry.get("1.0", "end").strip())
        self._sys_toggle_btn.configure(text="System ●" if has_sys else "System")

    def _load_model_default_system(self) -> None:
        model_name = self._current_model_name()
        if not model_name or model_name in ("Select a model...", "Loading...", "No models available"):
            return

        def _fetch():
            return self._manager.get_model_details(model_name)

        def _done(details):
            if not self.winfo_exists():
                return

            def _apply():
                sys_txt = config.get_model_config(model_name).get("system") or details.system_prompt or ""
                self._sys_entry.delete("1.0", "end")
                if sys_txt:
                    self._sys_entry.insert("1.0", sys_txt)
                self._update_sys_indicator()

            self.after(0, _apply)

        run_in_thread(_fetch, on_success=_done)

    def _toggle_system_prompt(self) -> None:
        if self._sys_visible:
            self._sys_frame.grid_forget()
            self._sys_visible = False
        else:
            if self._params_visible:
                self._toggle_params()
            self._sys_frame.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 8))
            self._sys_visible = True

    def _toggle_params(self) -> None:
        if self._params_visible:
            self._params_frame.grid_forget()
            self._params_visible = False
        else:
            if self._sys_visible:
                self._toggle_system_prompt()
            self._params_frame.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 8))
            self._params_visible = True

    def _on_temp_slider(self, val: float) -> None:
        self._temp_lbl.configure(text=f"{val:.1f}")
        if not self._setting_preset:
            self._preset_btn.set(None)

    def _on_param_changed(self, *_args) -> None:
        if not self._setting_preset:
            self._preset_btn.set(None)

    def _on_preset_changed(self, preset_name: str) -> None:
        self._setting_preset = True
        try:
            if preset_name == "Default":
                self._ctx_var.set("Active / Saved")
                self._temp_slider.set(0.7)
                self._temp_lbl.configure(text="0.7")
                self._predict_var.set("Default (Infinite)")
                self._effort_var.set("Auto")
            elif preset_name == "Coding":
                self._ctx_var.set("16384")
                self._temp_slider.set(0.2)
                self._temp_lbl.configure(text="0.2")
                self._predict_var.set("4096")
                self._effort_var.set("Off")
            elif preset_name == "Reasoning":
                self._ctx_var.set("16384")
                self._temp_slider.set(0.6)
                self._temp_lbl.configure(text="0.6")
                self._predict_var.set("8192")
                self._effort_var.set("High")
            elif preset_name == "Creative":
                self._ctx_var.set("8192")
                self._temp_slider.set(1.0)
                self._temp_lbl.configure(text="1.0")
                self._predict_var.set("2048")
                self._effort_var.set("Off")
        finally:
            self._setting_preset = False

    def _clear_chat(self) -> None:
        if self._generating:
            return
        self._messages.clear()
        self._last_assistant_text = ""
        self._chat_area.configure(state="normal")
        self._chat_area.delete("1.0", "end")
        self._chat_area.configure(state="disabled")

    def _copy_last_response(self) -> None:
        if not self._last_assistant_text:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(self._last_assistant_text)
            self.update()
        except Exception:
            pass
        self._copy_last_btn.configure(image=self._check_icon)
        self.after(
            1500,
            lambda: self.winfo_exists() and self._copy_last_btn.configure(image=self._copy_icon),
        )

    def _append_text(self, text: str, tag: str = "") -> None:
        if not self.winfo_exists():
            return
        self._chat_area.configure(state="normal")
        if tag:
            self._chat_area.insert("end", text, tag)
        else:
            self._chat_area.insert("end", text)
        self._chat_area.see("end")
        self._chat_area.configure(state="disabled")

    def _resolve_think_param(self, model_name: str) -> bool | str | None:
        choice = self._effort_var.get()
        if choice == "Auto":
            saved = config.get_model_config(model_name).get("think")
            if saved is None or saved == "":
                return None
            if str(saved).lower() == "on":
                return True
            if str(saved).lower() == "off":
                return False
            return saved
        if choice == "On":
            return True
        if choice == "Off":
            return False
        return choice.lower()

    def _resolve_num_ctx(self, model_name: str) -> tuple[int | None, int]:
        """Return (num_ctx_to_send_or_None, display_ctx_for_stats)."""
        sel = self._ctx_var.get()
        status = getattr(self._app.monitor, "last_status", None)
        running = (
            next((rm for rm in status.running_models if rm.name == model_name), None)
            if (status and status.running_models)
            else None
        )
        if sel == "Active / Saved":
            if running and running.active_context_length:
                return running.active_context_length, running.active_context_length
            saved_ctx = config.get_model_config(model_name).get("num_ctx")
            if saved_ctx:
                return int(saved_ctx), int(saved_ctx)
            return None, 8192
        try:
            val = int(sel)
            return val, val
        except ValueError:
            return None, 8192

    def _send_message(self) -> None:
        if self._generating:
            return
        prompt = self._input_box.get("1.0", "end").strip()
        if not prompt:
            return
        selected_display = self._model_var.get()
        if selected_display in ("Select a model...", "Loading...", "No models available"):
            return

        model = self._display_to_model.get(selected_display, selected_display)
        self._input_box.delete("1.0", "end")

        self._append_text(f"\n{'─' * 60}\n", "dim")
        self._append_text("You:\n", "user")
        self._append_text(f"{prompt}\n\n")

        self._append_text(f"{selected_display}:\n", "assistant")

        # System prompt ALWAYS applies when non-empty, even when drawer is collapsed
        system = self._sys_entry.get("1.0", "end").strip() or None

        api_messages: list[dict[str, str]] = []
        if system:
            api_messages.append({"role": "system", "content": system})
        if self._multi_turn_var.get():
            for m in self._messages:
                api_messages.append({"role": m.role, "content": m.content})
        api_messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {}
        num_ctx_send, display_ctx = self._resolve_num_ctx(model)
        if num_ctx_send is not None:
            options["num_ctx"] = num_ctx_send

        predict_val = self._predict_var.get()
        if predict_val not in ("Default", "Default (Infinite)"):
            try:
                options["num_predict"] = int(predict_val)
            except ValueError:
                pass

        options["temperature"] = round(float(self._temp_slider.get()), 2)

        saved_cfg = config.get_model_config(model)
        for extra_k in ("top_p", "top_k", "min_p", "repeat_penalty"):
            if extra_k in saved_cfg:
                options[extra_k] = saved_cfg[extra_k]

        think_val = self._resolve_think_param(model)
        keep_alive = saved_cfg.get("keep_alive")

        self._generating = True
        self._stop_event.clear()
        self._last_meta = None
        self._in_thinking_block = False
        self._send_btn.configure(
            state="normal",
            text="Stop",
            image=self._stop_icon,
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
        )

        def _chat_worker():
            config.record_model_used(model, min_interval_seconds=30)
            return self._client.chat(
                model=model,
                messages=api_messages,
                options=options,
                think=think_val,
                keep_alive=keep_alive,
                callback=self._on_chat_chunk,
                stop_event=self._stop_event,
            )

        def _on_done(result: dict[str, Any]):
            if self.winfo_exists():
                self.after(0, lambda: self._generation_complete(prompt, result, display_ctx))

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._generation_error(str(exc)))

        run_in_thread(_chat_worker, on_success=_on_done, on_error=_on_error)

    def _on_chat_chunk(self, content: str, thinking: str, is_done: bool, meta: dict | None = None) -> None:
        if meta:
            self._last_meta = meta
        if not self.winfo_exists():
            return

        def _render():
            if not self.winfo_exists():
                return
            if thinking and self._show_thinking_var.get():
                if not self._in_thinking_block:
                    self._in_thinking_block = True
                    self._append_text("Thinking:\n", "thinking_hdr")
                self._append_text(thinking, "thinking")
            if content:
                if self._in_thinking_block:
                    self._in_thinking_block = False
                    self._append_text("\n\nAnswer:\n", "assistant")
                self._append_text(content)

        self.after(0, _render)

    def _generation_complete(self, prompt: str, result: dict[str, Any], active_ctx: int) -> None:
        self._generating = False
        self._send_btn.configure(
            state="normal",
            text="Send",
            image=self._send_icon,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
        )
        self._append_text("\n")

        content = result.get("content", "")
        thinking = result.get("thinking", "")
        aborted = bool(result.get("aborted", False))
        self._last_assistant_text = content

        if self._multi_turn_var.get() and (content or thinking):
            self._messages.append(ChatMessage(role="user", content=prompt))
            self._messages.append(ChatMessage(role="assistant", content=content, thinking=thinking, meta=self._last_meta))

        if aborted:
            self._append_text("Generation stopped by user.\n", "dim")
            return

        meta = result.get("meta") or self._last_meta
        if meta:
            prompt_tokens = meta.get("prompt_eval_count", 0)
            eval_tokens = meta.get("eval_count", 0)
            total_tokens = prompt_tokens + eval_tokens
            eval_dur = meta.get("eval_duration", 0)
            tps = (eval_tokens / (eval_dur / 1e9)) if eval_dur > 0 else 0.0
            pct = (total_tokens / active_ctx * 100) if active_ctx > 0 else 0.0
            stats_line = (
                f"Context: {prompt_tokens} prompt + {eval_tokens} output = "
                f"{total_tokens} / {active_ctx:,} tokens ({pct:.1f}%) · {tps:.1f} tok/s\n"
            )
            self._append_text(stats_line, "dim")

    def _generation_error(self, msg: str) -> None:
        self._generating = False
        self._send_btn.configure(
            state="normal",
            text="Send",
            image=self._send_icon,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
        )
        self._append_text(f"\nError: {msg}\n", "dim")
