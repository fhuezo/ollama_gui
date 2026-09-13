"""Chat view — developer-oriented model testing interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.tooltip import ToolTip

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class ChatView(ctk.CTkFrame):
    """Lightweight chat panel for testing model coding ability before using in VSCode."""

    BG = "#0b0f19"
    CARD_BG = "#111827"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    USER_BG = "#1e293b"
    ASSISTANT_BG = "#0b0f19"
    BLUE = "#3b82f6"
    GREEN = "#10b981"
    AMBER = "#f59e0b"

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._manager: ModelManager = app.model_manager
        self._generating = False
        self._models_list: list[str] = []
        self._display_to_model: dict[str, str] = {}
        self._model_to_display: dict[str, str] = {}
        self._setting_preset = False
        self._last_meta: dict | None = None
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)  # chat area expands

        # Top bar: model selector + system prompt toggle
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 8))
        top.grid_columnconfigure(2, weight=1)

        ctk.CTkLabel(
            top, text="💬 Chat",
            font=ctk.CTkFont(size=24, weight="bold"), text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w")

        # Model selector
        self._model_var = ctk.StringVar(value="Select a model...")
        self._model_var.trace_add("write", lambda *_: self._update_active_ctx_badge())

        self._model_dropdown = ctk.CTkOptionMenu(
            top, variable=self._model_var,
            values=["Loading..."],
            width=260, height=36, corner_radius=8,
            fg_color="#111827", button_color="#1e293b",
            button_hover_color="#334155",
            text_color=self.TEXT,
            font=ctk.CTkFont(size=13),
        )
        self._model_dropdown.grid(row=0, column=1, padx=(16, 8), sticky="w")

        # Active Context indicator badge
        self._active_ctx_badge = ctk.CTkLabel(
            top, text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=self.BLUE,
            anchor="w",
        )
        self._active_ctx_badge.grid(row=0, column=2, padx=8, sticky="w")

        # Clear + System prompt buttons
        btn_frame = ctk.CTkFrame(top, fg_color="transparent")
        btn_frame.grid(row=0, column=3, sticky="e")

        ctk.CTkButton(
            btn_frame, text="🗑 Clear", width=80, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#334155", hover_color="#475569",
            command=self._clear_chat,
        ).pack(side="left", padx=4)

        self._sys_toggle_btn = ctk.CTkButton(
            btn_frame, text="⚙ System Prompt", width=140, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#334155", hover_color="#475569",
            command=self._toggle_system_prompt,
        )
        self._sys_toggle_btn.pack(side="left", padx=4)

        self._params_toggle_btn = ctk.CTkButton(
            btn_frame, text="⚙ Model Settings", width=140, height=32,
            corner_radius=8, font=ctk.CTkFont(size=12),
            fg_color="#334155", hover_color="#475569",
            command=self._toggle_params,
        )
        self._params_toggle_btn.pack(side="left", padx=4)

        # System prompt (hidden by default)
        self._sys_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=8)
        self._sys_visible = False

        self._sys_entry = ctk.CTkTextbox(
            self._sys_frame, height=60,
            fg_color="#0f0f0f", text_color=self.TEXT,
            font=ctk.CTkFont(size=12), wrap="word",
            border_color="#334155", border_width=1,
        )
        self._sys_entry.pack(fill="x", padx=12, pady=12)
        self._sys_entry.insert("1.0", "You are a senior software developer. Write clean, well-documented code.")

        # Model settings parameters (hidden by default)
        self._params_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=8)
        self._params_visible = False
        
        self._params_frame.grid_columnconfigure(0, weight=1)
        self._params_frame.grid_columnconfigure(1, weight=1)
        self._params_frame.grid_columnconfigure(2, weight=1)

        # 0. Presets
        presets_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        presets_frame.grid(row=0, column=0, columnspan=3, padx=12, pady=(12, 4), sticky="ew")

        ctk.CTkLabel(
            presets_frame, 
            text="Presets:", 
            font=ctk.CTkFont(size=11, weight="bold"), 
            text_color=self.TEXT
        ).pack(side="left", padx=(0, 8))

        self._preset_btn = ctk.CTkSegmentedButton(
            presets_frame,
            values=["Default", "Coding", "Reasoning", "Creative Writing"],
            command=self._on_preset_changed,
            fg_color="#0f0f0f",
            selected_color=self.BLUE,
            selected_hover_color="#3b82f6",
            unselected_color="#1a1a2e",
            unselected_hover_color="#334155",
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11, weight="bold"),
            height=28
        )
        self._preset_btn.pack(side="left")
        self._preset_btn.set("Default")
        
        # Tooltip content strings
        ctx_tip = (
            "Controls the size of the model's memory (context window).\n\n"
            "• Higher values: Allows the model to remember longer conversations and process larger inputs, "
            "but increases memory (RAM/VRAM) usage and can slow down responses.\n"
            "• Lower values: Uses less memory and increases speed, but the model will forget older "
            "messages sooner.\n\n"
            "Default: 2048 tokens"
        )
        
        temp_tip = (
            "Controls the creativity and randomness of responses.\n\n"
            "• Higher values (e.g., 1.0 - 2.0): Makes responses more creative, random, and diverse. "
            "Great for brainstorming and creative writing.\n"
            "• Lower values (e.g., 0.0 - 0.5): Makes responses more focused, precise, and deterministic. "
            "Best for coding, math, and factual questions.\n\n"
            "Default: 0.8"
        )
        
        predict_tip = (
            "Controls the maximum length of generated response.\n\n"
            "• Higher values: Enables the model to write longer answers, complete code blocks, or extensive reasoning.\n"
            "• Lower values: Forces the model to keep answers short and concise, reducing generation time.\n\n"
            "Default: Infinite (-1)"
        )
        
        # 1. num_ctx
        ctx_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        ctx_frame.grid(row=1, column=0, padx=12, pady=(4, 12), sticky="nsew")
        
        ctx_title_frame = ctk.CTkFrame(ctx_frame, fg_color="transparent")
        ctx_title_frame.pack(fill="x")
        ctk.CTkLabel(ctx_title_frame, text="Context Window (num_ctx)", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.TEXT).pack(side="left")
        ctx_info = ctk.CTkLabel(ctx_title_frame, text="ⓘ", font=ctk.CTkFont(size=11), text_color=self.BLUE, cursor="hand2")
        ctx_info.pack(side="left", padx=4)
        ToolTip(ctx_info, ctx_tip)

        self._ctx_var = ctk.StringVar(value="Default (2048)")
        self._ctx_menu = ctk.CTkOptionMenu(
            ctx_frame, variable=self._ctx_var,
            values=["Default (2048)", "1024", "2048", "4096", "8192"],
            width=130, height=28, fg_color="#0f0f0f",
            button_color="#334155", font=ctk.CTkFont(size=12),
            command=self._on_param_changed
        )
        self._ctx_menu.pack(anchor="w", pady=(4, 0))
        
        # 2. temperature
        temp_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        temp_frame.grid(row=1, column=1, padx=12, pady=(4, 12), sticky="nsew")
        temp_title_frame = ctk.CTkFrame(temp_frame, fg_color="transparent")
        temp_title_frame.pack(fill="x")
        ctk.CTkLabel(temp_title_frame, text="Temperature", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.TEXT).pack(side="left")
        
        temp_info = ctk.CTkLabel(temp_title_frame, text="ⓘ", font=ctk.CTkFont(size=11), text_color=self.BLUE, cursor="hand2")
        temp_info.pack(side="left", padx=4)
        ToolTip(temp_info, temp_tip)

        self._temp_lbl = ctk.CTkLabel(temp_title_frame, text="0.8", font=ctk.CTkFont(size=11), text_color=self.BLUE)
        self._temp_lbl.pack(side="right")
        
        self._temp_slider = ctk.CTkSlider(temp_frame, from_=0.0, to=2.0, number_of_steps=20, width=150, height=16, progress_color=self.BLUE, button_color=self.BLUE, fg_color="#334155", command=self._on_temp_slider)
        self._temp_slider.set(0.8)
        self._temp_slider.pack(anchor="w", pady=(6, 0))

        # 3. num_predict
        predict_frame = ctk.CTkFrame(self._params_frame, fg_color="transparent")
        predict_frame.grid(row=1, column=2, padx=12, pady=(4, 12), sticky="nsew")
        
        predict_title_frame = ctk.CTkFrame(predict_frame, fg_color="transparent")
        predict_title_frame.pack(fill="x")
        ctk.CTkLabel(predict_title_frame, text="Max Tokens (num_predict)", font=ctk.CTkFont(size=11, weight="bold"), text_color=self.TEXT).pack(side="left")
        predict_info = ctk.CTkLabel(predict_title_frame, text="ⓘ", font=ctk.CTkFont(size=11), text_color=self.BLUE, cursor="hand2")
        predict_info.pack(side="left", padx=4)
        ToolTip(predict_info, predict_tip)

        self._predict_var = ctk.StringVar(value="Default (Infinite)")
        self._predict_menu = ctk.CTkOptionMenu(
            predict_frame, variable=self._predict_var,
            values=["Default (Infinite)", "256", "512", "1024", "2048", "4096"],
            width=130, height=28, fg_color="#0f0f0f",
            button_color="#334155", font=ctk.CTkFont(size=12),
            command=self._on_param_changed
        )
        self._predict_menu.pack(anchor="w", pady=(4, 0))

        # Chat history (scrollable)
        self._chat_area = ctk.CTkTextbox(
            self, fg_color=self.CARD_BG, corner_radius=12,
            text_color=self.TEXT,
            font=ctk.CTkFont(family="Consolas", size=13),
            wrap="word", state="disabled",
            border_color="#334155", border_width=1,
        )
        self._chat_area.grid(row=2, column=0, sticky="nsew", padx=24, pady=(0, 8))

        # Configure tags for user/assistant messages
        self._chat_area.tag_config("user", foreground=self.BLUE)
        self._chat_area.tag_config("assistant", foreground=self.GREEN)
        self._chat_area.tag_config("dim", foreground=self.TEXT_DIM)

        # Input area
        input_frame = ctk.CTkFrame(self, fg_color=self.CARD_BG, corner_radius=12)
        input_frame.grid(row=3, column=0, sticky="ew", padx=24, pady=(0, 24))
        input_frame.grid_columnconfigure(0, weight=1)

        self._input_box = ctk.CTkTextbox(
            input_frame, height=60,
            fg_color="#0f0f0f", text_color=self.TEXT,
            font=ctk.CTkFont(family="Consolas", size=13),
            wrap="word", border_width=0,
        )
        self._input_box.grid(row=0, column=0, sticky="ew", padx=(12, 0), pady=12)
        self._input_box.bind("<Shift-Return>", lambda e: None)  # allow newlines with Shift+Enter
        self._input_box.bind("<Return>", self._on_enter)

        self._send_btn = ctk.CTkButton(
            input_frame, text="Send ➤", width=80, height=40,
            corner_radius=8, font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=self.BLUE, hover_color="#3b82f6",
            command=self._send_message,
        )
        self._send_btn.grid(row=0, column=1, padx=12, pady=12)

    def _on_enter(self, event) -> str:
        """Send on Enter (without Shift)."""
        if not event.state & 0x1:  # Shift not pressed
            self._send_message()
            return "break"
        return ""

    def refresh_models(self) -> None:
        """Reload the model list for the dropdown with nicknames."""
        def _fetch():
            return self._manager.refresh_models()

        def _on_done(models):
            self.after(0, lambda: self._update_models(models))

        run_in_thread(_fetch, on_success=_on_done)

    def _update_models(self, models) -> None:
        self._display_to_model.clear()
        self._model_to_display.clear()
        display_names = []

        for m in models:
            if m.nickname:
                display = f"🏷️ {m.nickname} ({m.name})"
            else:
                display = m.name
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

    def select_model(self, model_name: str) -> None:
        """Programmatically select a model in the dropdown."""
        self.refresh_models()
        display = self._model_to_display.get(model_name)
        if display:
            self._model_var.set(display)
        else:
            self._model_var.set(model_name)
        self._update_active_ctx_badge()

    def _update_active_ctx_badge(self) -> None:
        """Update the active context badge next to the model dropdown."""
        selected_display = self._model_var.get()
        model_name = self._display_to_model.get(selected_display, selected_display)
        if not model_name or model_name in ("Select a model...", "Loading...", "No models available"):
            self._active_ctx_badge.configure(text="")
            return

        # Check if currently running in status monitor
        status = getattr(self._app.monitor, "last_status", None)
        running_model = None
        if status and status.running_models:
            running_model = next((rm for rm in status.running_models if rm.name == model_name), None)

        if running_model and running_model.active_context_length:
            ctx_val = running_model.active_context_length
            ctx_k = ctx_val // 1024 if ctx_val >= 1024 else ctx_val
            self._active_ctx_badge.configure(
                text=f"⚡ Active in VRAM: {ctx_val:,} tokens ({ctx_k}k)",
                text_color=self.GREEN,
            )
        else:
            saved_ctx = config.get_model_context(model_name, 8192)
            ctx_k = saved_ctx // 1024 if saved_ctx >= 1024 else saved_ctx
            self._active_ctx_badge.configure(
                text=f"⚙️ Configured Context: {saved_ctx:,} tokens ({ctx_k}k)",
                text_color=self.BLUE,
            )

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
        if not getattr(self, "_setting_preset", False):
            if hasattr(self, "_preset_btn"):
                self._preset_btn.set(None)

    def _on_param_changed(self, *args) -> None:
        if not getattr(self, "_setting_preset", False):
            if hasattr(self, "_preset_btn"):
                self._preset_btn.set(None)

    def _on_preset_changed(self, preset_name: str) -> None:
        self._setting_preset = True
        try:
            if preset_name == "Default":
                self._ctx_var.set("Default (2048)")
                self._temp_slider.set(0.8)
                self._temp_lbl.configure(text="0.8")
                self._predict_var.set("Default (Infinite)")
            elif preset_name == "Coding":
                self._ctx_var.set("8192")
                self._temp_slider.set(0.2)
                self._temp_lbl.configure(text="0.2")
                self._predict_var.set("4096")
            elif preset_name == "Reasoning":
                self._ctx_var.set("8192")
                self._temp_slider.set(0.2)
                self._temp_lbl.configure(text="0.2")
                self._predict_var.set("4096")
            elif preset_name == "Creative Writing":
                self._ctx_var.set("4096")
                self._temp_slider.set(1.0)
                self._temp_lbl.configure(text="1.0")
                self._predict_var.set("2048")
        finally:
            self._setting_preset = False

    def _clear_chat(self) -> None:
        self._chat_area.configure(state="normal")
        self._chat_area.delete("1.0", "end")
        self._chat_area.configure(state="disabled")

    def _append_text(self, text: str, tag: str = "") -> None:
        self._chat_area.configure(state="normal")
        if tag:
            self._chat_area.insert("end", text, tag)
        else:
            self._chat_area.insert("end", text)
        self._chat_area.see("end")
        self._chat_area.configure(state="disabled")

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

        # Clear input
        self._input_box.delete("1.0", "end")

        # Display user message
        self._append_text(f"\n{'─' * 60}\n", "dim")
        self._append_text("You:\n", "user")
        self._append_text(f"{prompt}\n\n")

        # Display assistant header
        header_name = selected_display.replace("🏷️ ", "")
        self._append_text(f"{header_name}:\n", "assistant")

        # Get system prompt
        system = None
        if self._sys_visible:
            system = self._sys_entry.get("1.0", "end").strip()
            if not system:
                system = None

        # Get options parameters
        options = {}
        ctx_val = self._ctx_var.get()
        if ctx_val not in ("Default", "Default (2048)"):
            try:
                options["num_ctx"] = int(ctx_val)
            except ValueError:
                options["num_ctx"] = 2048
        else:
            options["num_ctx"] = 2048
            
        predict_val = self._predict_var.get()
        if predict_val not in ("Default", "Default (Infinite)"):
            try:
                options["num_predict"] = int(predict_val)
            except ValueError:
                pass
            
        options["temperature"] = float(self._temp_slider.get())

        self._generating = True
        self._last_meta = None
        self._send_btn.configure(state="disabled", text="...")

        def _generate():
            self._app.client.generate(
                model=model,
                prompt=prompt,
                system=system,
                options=options,
                callback=self._on_token,
            )

        def _on_done(_):
            self.after(0, lambda: self._generation_complete(options.get("num_ctx", 2048)))

        def _on_error(exc):
            self.after(0, lambda: self._generation_error(str(exc)))

        run_in_thread(_generate, on_success=_on_done, on_error=_on_error)

    def _on_token(self, token: str, is_done: bool, meta: dict | None = None) -> None:
        """Called from worker thread for each streamed token."""
        if meta:
            self._last_meta = meta
        self.after(0, lambda: self._append_text(token))

    def _generation_complete(self, active_ctx: int = 2048) -> None:
        self._generating = False
        self._send_btn.configure(state="normal", text="Send ➤")
        self._append_text("\n")

        # Display token and context metrics if available
        if self._last_meta:
            prompt_tokens = self._last_meta.get("prompt_eval_count", 0)
            eval_tokens = self._last_meta.get("eval_count", 0)
            total_tokens = prompt_tokens + eval_tokens
            eval_dur = self._last_meta.get("eval_duration", 0)
            tps = (eval_tokens / (eval_dur / 1e9)) if eval_dur > 0 else 0.0
            pct = (total_tokens / active_ctx * 100) if active_ctx > 0 else 0.0

            stats_line = (
                f"📊 Context: {prompt_tokens} prompt + {eval_tokens} generated = "
                f"{total_tokens} / {active_ctx:,} tokens ({pct:.1f}% used) · {tps:.1f} tok/s\n"
            )
            self._append_text(stats_line, "dim")

    def _generation_error(self, msg: str) -> None:
        self._generating = False
        self._send_btn.configure(state="normal", text="Send ➤")
        self._append_text(f"\n❌ Error: {msg}\n", "dim")
