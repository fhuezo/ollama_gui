"""Modal Studio Settings dialog for Brainstorm voice, agent, and workspace actions."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.utils import theme
from ollama_gui.views.components.tooltip import ToolTip


class BrainstormSettingsDialog(ctk.CTkToplevel):
    """Modal studio settings dialog with Voice & Audio, Agent & Models, and Actions tabs."""

    def __init__(
        self,
        master,
        state: dict[str, Any],
        callbacks: dict[str, Callable[..., Any]],
    ) -> None:
        super().__init__(master)
        self._state: dict[str, Any] = dict(state or {})
        self._callbacks: dict[str, Callable[..., Any]] = dict(callbacks or {})

        self.title("Studio Settings")
        self.minsize(580, 520)
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self._close())
        self.protocol("WM_DELETE_WINDOW", self._close)

        self._vars: dict[str, Any] = {}
        self._widgets: dict[str, Any] = {}
        self._closing = False
        self._key_status_after_id: str | None = None
        self._last_saved_api_key = str(self._state.get("web_search_api_key") or "").strip()

        self._build()
        theme.center_window(self, master, 680, 620)

    def _close(self) -> None:
        """Release modal grab and destroy the dialog cleanly."""
        self._closing = True
        if self._key_status_after_id is not None:
            try:
                self.after_cancel(self._key_status_after_id)
            except Exception:
                pass
            self._key_status_after_id = None
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            if self.winfo_exists():
                self.destroy()
        except Exception:
            pass

    def _invoke(self, key: str, *args: Any) -> Any:
        """Defensively invoke a callback by key if provided."""
        cb = self._callbacks.get(key)
        if cb:
            return cb(*args)
        return None

    def _on_option_selected(self, callback_key: str, val: str, status_key: str | None = None) -> None:
        """Invoke an option menu callback and update its paired status label if returned."""
        res = self._invoke(callback_key, val)
        if status_key is not None and isinstance(res, str) and res.strip():
            status_lbl = self._widgets.get(status_key)
            if status_lbl is not None and status_lbl.winfo_exists():
                clean = res.strip()
                status_lbl.configure(text=clean, text_color=self._status_color(clean))

    def _invoke_action_and_close(self, key: str) -> None:
        """Release grab and destroy this dialog BEFORE invoking action/modal callbacks."""
        cb = self._callbacks.get(key)
        self._close()
        if cb:
            cb()

    @staticmethod
    def _resolve_option(state_val: Any, values: list[str], fallback: str) -> tuple[list[str], str]:
        opts = list(values) if values else [fallback]
        if state_val is not None:
            val_str = str(state_val)
            if val_str in opts:
                return opts, val_str
        return opts, opts[0]

    @staticmethod
    def _status_color(status_text: str) -> str | tuple[str, str]:
        low = status_text.lower()
        if "active" in low or "registered" in low or status_text.startswith("●"):
            return theme.GREEN
        if "fail" in low or "error" in low or "conflict" in low:
            return theme.RED
        return theme.TEXT_DIM

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))
        header.grid_columnconfigure(0, weight=1)

        title_col = ctk.CTkFrame(header, fg_color="transparent")
        title_col.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            title_col,
            text="⚙ Studio Settings",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="Configure CPU voice pipeline, agent models, and studio actions.",
            font=ctk.CTkFont(size=12),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 0))

        self._close_btn = ctk.CTkButton(
            header,
            text="Close",
            width=76,
            height=30,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._close,
        )
        self._close_btn.grid(row=0, column=1, sticky="e")

        # Tabview
        self._tabview = ctk.CTkTabview(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
            segmented_button_fg_color=theme.SURFACE,
            segmented_button_selected_color=theme.BLUE,
            segmented_button_selected_hover_color=theme.BLUE_HOVER,
            segmented_button_unselected_color=theme.SURFACE,
            segmented_button_unselected_hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
        )
        self._tabview.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 14))

        tab_voice = self._tabview.add("Voice & Audio")
        tab_agent = self._tabview.add("Agent & Models")
        tab_actions = self._tabview.add("Actions & Export")

        self._build_voice_tab(tab_voice)
        self._build_agent_tab(tab_agent)
        self._build_actions_tab(tab_actions)

    def _make_section_card(self, parent, title: str) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent,
            fg_color=theme.SURFACE,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
        )
        card.pack(fill="x", padx=4, pady=(0, 10))
        card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=14, pady=(10, 6))
        return card

    def _add_switch_row(
        self,
        card: ctk.CTkFrame,
        row: int,
        label: str,
        description: str,
        state_key: str,
        callback_key: str,
        default: bool,
        tooltip: str,
        progress_color: str | tuple[str, str] = theme.GREEN,
    ) -> ctk.CTkSwitch:
        var = ctk.BooleanVar(value=bool(self._state.get(state_key, default)))
        self._vars[state_key] = var

        text_box = ctk.CTkFrame(card, fg_color="transparent")
        text_box.grid(row=row, column=0, columnspan=2, sticky="ew", padx=(14, 10), pady=6)
        ctk.CTkLabel(
            text_box,
            text=label,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            text_box,
            text=description,
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w")

        sw = ctk.CTkSwitch(
            card,
            text="",
            variable=var,
            width=46,
            switch_width=38,
            switch_height=20,
            progress_color=progress_color,
            command=lambda k=callback_key, v=var: self._invoke(k, bool(v.get())),
        )
        sw.grid(row=row, column=2, sticky="e", padx=14, pady=6)
        self._widgets[state_key] = sw
        ToolTip(sw, tooltip)
        return sw

    def _add_option_row(
        self,
        card: ctk.CTkFrame,
        row: int,
        label: str,
        state_key: str,
        values_key: str,
        callback_key: str,
        default_values: list[str],
        tooltip: str,
        status_key: str | None = None,
    ) -> ctk.CTkOptionMenu:
        raw_vals = self._state.get(values_key) or default_values
        opts, selected = self._resolve_option(self._state.get(state_key), list(raw_vals), default_values[0])
        var = ctk.StringVar(value=selected)
        self._vars[state_key] = var

        ctk.CTkLabel(
            card,
            text=label,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=row, column=0, sticky="w", padx=(14, 10), pady=6)

        right = ctk.CTkFrame(card, fg_color="transparent")
        right.grid(row=row, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        if status_key is not None:
            status_text = str(self._state.get(status_key) or "")
            status_lbl = ctk.CTkLabel(
                right,
                text=status_text,
                font=ctk.CTkFont(size=11),
                text_color=self._status_color(status_text),
            )
            status_lbl.pack(side="left", padx=(0, 8))
            self._widgets[status_key] = status_lbl

        menu = ctk.CTkOptionMenu(
            right,
            variable=var,
            values=opts,
            width=210,
            height=28,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
            command=lambda val, k=callback_key, sk=status_key: self._on_option_selected(k, val, sk),
        )
        menu.pack(side="right")
        self._widgets[state_key] = menu
        ToolTip(menu, tooltip)
        return menu

    def _build_voice_tab(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", corner_radius=8)
        scroll.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._voice_scroll = scroll

        # 1. Voice Behavior Switches
        sw_card = self._make_section_card(scroll, "Voice Pipeline & Behavior")
        self._add_switch_row(
            sw_card,
            row=1,
            label="Hands-Free Auto-VAD",
            description="Continuously listen and send each phrase after a pause.",
            state_key="hands_free",
            callback_key="on_hands_free",
            default=False,
            tooltip="Hands-Free Auto-VAD Mode\n\nAutomatically detects speech and sends after your pause delay.",
            progress_color=theme.GREEN,
        )
        self._add_switch_row(
            sw_card,
            row=2,
            label="Smart Turn (Intonation)",
            description="Use Smart Turn v3.2 (CPU ONNX, ~8 MB) to detect end-of-turn intonation.",
            state_key="smart_turn",
            callback_key="on_smart_turn",
            default=True,
            tooltip=(
                "Smart Turn v3.2 (CPU ONNX, ~8 MB)\n\n"
                "Listens to your cadence and intonation on pauses so complete sentences "
                "send quickly (~0.38s) while trailing thoughts stay open instead of cutting you off."
            ),
            progress_color=theme.GREEN,
        )
        self._add_switch_row(
            sw_card,
            row=3,
            label="Speak Replies Aloud",
            description="Stream assistant sentences to Kokoro CPU TTS.",
            state_key="speak",
            callback_key="on_speak",
            default=True,
            tooltip="Speak Replies Aloud (Kokoro CPU TTS)\n\nSkips fenced code blocks automatically.",
            progress_color=theme.BLUE,
        )
        self._add_switch_row(
            sw_card,
            row=4,
            label="Sync Text with Speech",
            description="Reveal transcript sentences in lockstep with spoken audio.",
            state_key="voice_sync",
            callback_key="on_voice_sync",
            default=True,
            tooltip="Sync Text with Speech\n\nSynchronizes visual transcript pacing with Kokoro TTS playback.",
            progress_color=theme.BLUE,
        )
        self._add_switch_row(
            sw_card,
            row=5,
            label="Voice Barge-In",
            description="Interrupt assistant speech automatically when you start talking.",
            state_key="barge_in",
            callback_key="on_barge_in",
            default=False,
            tooltip="Automatic Voice Barge-In\n\nBest with headphones; turn off if speaker output feeds into your mic.",
            progress_color=theme.AMBER,
        )
        self._add_switch_row(
            sw_card,
            row=6,
            label="Audio Chimes",
            description="Play subtle earcons on speech lock-on, barge-in, and tools.",
            state_key="chimes",
            callback_key="on_chimes",
            default=False,
            tooltip="Audio Chimes\n\nLow-volume synthesized cues for voice pipeline events.",
            progress_color=theme.GREEN,
        )

        # 2. Devices & TTS
        dev_card = self._make_section_card(scroll, "Devices & TTS Voice")
        self._add_option_row(
            dev_card,
            row=1,
            label="Microphone",
            state_key="mic",
            values_key="mic_values",
            callback_key="on_mic",
            default_values=["System Default"],
            tooltip="Microphone Input Device (16 kHz mono capture).",
        )
        self._add_option_row(
            dev_card,
            row=2,
            label="Speaker",
            state_key="spk",
            values_key="spk_values",
            callback_key="on_spk",
            default_values=["System Default"],
            tooltip="Speaker Output Device for Kokoro TTS playback.",
        )
        self._add_option_row(
            dev_card,
            row=3,
            label="Kokoro Voice",
            state_key="voice",
            values_key="voice_values",
            callback_key="on_voice",
            default_values=["af_heart", "af_bella", "am_adam", "bf_emma", "bm_george"],
            tooltip="Kokoro CPU TTS voice preset (af_/am_ US English, bf_/bm_ UK English).",
        )
        self._add_option_row(
            dev_card,
            row=4,
            label="Speech Speed",
            state_key="speed",
            values_key="speed_values",
            callback_key="on_speed",
            default_values=["0.9x", "1.0x", "1.1x", "1.2x", "1.4x"],
            tooltip="Playback speed multiplier for Kokoro TTS.",
        )

        # 3. STT, VAD & Hotkeys
        rec_card = self._make_section_card(scroll, "Speech Recognition, VAD & Hotkeys")
        self._add_option_row(
            rec_card,
            row=1,
            label="Whisper Model",
            state_key="whisper",
            values_key="whisper_values",
            callback_key="on_whisper",
            default_values=["base.en", "small.en", "medium.en", "distil-large-v3"],
            tooltip="Whisper CPU INT8 model used for local speech-to-text.",
        )
        self._add_option_row(
            rec_card,
            row=2,
            label="Pause Delay",
            state_key="pause",
            values_key="pause_values",
            callback_key="on_pause",
            default_values=["0.6s", "0.9s", "1.2s", "1.6s"],
            tooltip="How long of a silence pause finalizes your spoken phrase.",
        )

        # VAD Sensitivity Slider
        raw_vad = self._state.get("vad_prob")
        vad_prob = max(0.20, min(0.85, float(raw_vad if raw_vad is not None else 0.45)))
        ctk.CTkLabel(
            rec_card,
            text="VAD Sensitivity",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=3, column=0, sticky="w", padx=(14, 10), pady=6)

        vad_wrap = ctk.CTkFrame(rec_card, fg_color="transparent")
        vad_wrap.grid(row=3, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        self._vad_lbl = ctk.CTkLabel(
            vad_wrap,
            text=f"VAD {vad_prob:.2f}",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=theme.TEXT_DIM,
            width=68,
            anchor="e",
        )
        self._vad_lbl.pack(side="right", padx=(8, 0))

        self._vad_slider = ctk.CTkSlider(
            vad_wrap,
            from_=0.20,
            to=0.85,
            number_of_steps=13,
            width=160,
            height=16,
            command=self._on_vad_changed,
        )
        self._vad_slider.set(vad_prob)
        self._vad_slider.pack(side="right")
        self._widgets["vad_prob"] = self._vad_slider
        vad_tip = (
            "Silero Voice Activity Detection Threshold\n\n"
            "• 0.20: Ultra-sensitive (quiet microphones).\n"
            "• 0.45: Balanced default.\n"
            "• 0.85: Strict (rejects background chatter)."
        )
        ToolTip(self._vad_slider, vad_tip)
        ToolTip(self._vad_lbl, vad_tip)

        self._add_option_row(
            rec_card,
            row=4,
            label="Talk Hotkey",
            state_key="hotkey",
            values_key="hotkey_values",
            callback_key="on_hotkey",
            default_values=["Ctrl+Alt+Space", "Ctrl+Shift+Space", "Alt+F9", "Ctrl+Alt+B", "Disabled"],
            tooltip="Global push-to-talk / interrupt hotkey.",
            status_key="hotkey_status",
        )
        self._add_option_row(
            rec_card,
            row=5,
            label="Mute Hotkey",
            state_key="mute_hotkey",
            values_key="mute_hotkey_values",
            callback_key="on_mute_hotkey",
            default_values=["Ctrl+Alt+M", "Ctrl+Shift+M", "Alt+F10", "Disabled"],
            tooltip="Global microphone mute toggle hotkey.",
            status_key="mute_hotkey_status",
        )

    def _on_vad_changed(self, value: float) -> None:
        val = round(max(0.20, min(0.85, float(value))), 2)
        self._vad_lbl.configure(text=f"VAD {val:.2f}")
        self._invoke("on_vad", val)

    def _build_agent_tab(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", corner_radius=8)
        scroll.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._agent_scroll = scroll

        # 1. Agent & Reasoning Settings
        model_card = self._make_section_card(scroll, "Model & Reasoning Controls")
        self._add_switch_row(
            model_card,
            row=1,
            label="Agentic Tools",
            description="Allow the assistant to inspect files, run tools, and query MCP servers.",
            state_key="tools",
            callback_key="on_tools",
            default=True,
            tooltip="Agentic Tools\n\nEnables workspace file reading, search, terminal, and MCP tool calls.",
            progress_color=theme.GREEN,
        )
        self._add_option_row(
            model_card,
            row=2,
            label="Reasoning Effort",
            state_key="effort",
            values_key="effort_values",
            callback_key="on_effort",
            default_values=["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"],
            tooltip="Thinking depth before responding. Options adapt to the active model.",
        )
        self._add_option_row(
            model_card,
            row=3,
            label="Temperature",
            state_key="temperature",
            values_key="temperature_values",
            callback_key="on_temperature",
            default_values=["🌡 Auto", "🌡 0.2", "🌡 0.4", "🌡 0.6", "🌡 0.8", "🌡 1.0"],
            tooltip=(
                "Sampling Temperature\n\n"
                "• Auto: Inherit per-model config or Ollama default.\n"
                "• 0.2–0.6: Improves deterministic tool calling.\n"
                "• 0.8–1.0: More creative, varied responses."
            ),
        )
        self._add_option_row(
            model_card,
            row=4,
            label="Dual-Model Planner",
            state_key="planner",
            values_key="planner_values",
            callback_key="on_planner",
            default_values=["Same as Active"],
            tooltip="Optional dedicated planner model used when Plan Mode is enabled.",
        )

        # 2. Web Search Engine
        search_card = self._make_section_card(scroll, "Web Search Engine")
        provider_values = [
            "Auto (Free)",
            "Tavily",
            "Serper (Google)",
            "Brave",
            "Ollama Web",
        ]
        provider_tip = (
            "Web Search Engine\n\n"
            "• Auto (Free): Zero-config Bing (anti-poison filtered) → DuckDuckGo → Wikipedia.\n"
            "• Tavily: 1,000 AI searches/month free, no credit card (app.tavily.com).\n"
            "• Serper (Google): 2,500 real Google searches free, no credit card (serper.dev).\n"
            "• Brave: $5/mo free credit (~1,000 queries) at api.search.brave.com.\n"
            "• Ollama Web: Uses your Ollama cloud API key (ollama.com/settings/keys)."
        )
        provider_menu = self._add_option_row(
            search_card,
            row=1,
            label="Search Provider",
            state_key="web_search_provider",
            values_key="web_search_provider_values",
            callback_key="on_web_search_provider",
            default_values=provider_values,
            tooltip=provider_tip,
        )
        provider_menu.configure(command=self._on_web_search_provider_changed)

        ctk.CTkLabel(
            search_card,
            text="API Key (optional)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).grid(row=2, column=0, sticky="w", padx=(14, 10), pady=6)

        key_wrap = ctk.CTkFrame(search_card, fg_color="transparent")
        key_wrap.grid(row=2, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        status_lbl = ctk.CTkLabel(
            key_wrap,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=theme.GREEN,
        )
        status_lbl.pack(side="left", padx=(0, 8))
        self._widgets["web_search_key_status"] = status_lbl

        key_var = ctk.StringVar(value=str(self._state.get("web_search_api_key") or ""))
        self._vars["web_search_api_key"] = key_var
        key_entry = ctk.CTkEntry(
            key_wrap,
            textvariable=key_var,
            show="•",
            width=185,
            height=28,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=11),
        )
        key_entry.pack(side="left")
        key_entry.bind("<Return>", lambda _e: self._save_web_search_api_key(only_if_changed=False))
        key_entry.bind("<FocusOut>", lambda _e: self._save_web_search_api_key(only_if_changed=True))
        self._widgets["web_search_api_key"] = key_entry
        ToolTip(
            key_entry,
            "Optional API key for Tavily, Serper, Brave, or Ollama Web.\n"
            "Stored locally in ~/.ollama_gui/config.json and never sent to local models.",
        )

        reveal_btn = ctk.CTkButton(
            key_wrap,
            text="👁",
            width=30,
            height=28,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=12),
            command=self._toggle_web_search_key_visibility,
        )
        reveal_btn.pack(side="left", padx=(6, 0))
        self._widgets["web_search_key_reveal"] = reveal_btn
        ToolTip(reveal_btn, "Show or hide the API key.")

        save_btn = ctk.CTkButton(
            key_wrap,
            text="Save",
            width=58,
            height=28,
            corner_radius=6,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            text_color="#ffffff",
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._save_web_search_api_key(only_if_changed=False),
        )
        save_btn.pack(side="left", padx=(6, 0))
        self._widgets["web_search_key_save"] = save_btn

        hint_lbl = ctk.CTkLabel(
            search_card,
            text=self._web_search_hint_for(str(self._vars["web_search_provider"].get() or "Auto (Free)")),
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            wraplength=540,
            justify="left",
            anchor="w",
        )
        hint_lbl.grid(row=3, column=0, columnspan=3, sticky="w", padx=14, pady=(0, 10))
        self._widgets["web_search_hint"] = hint_lbl

        # 3. Quick-Launch Extensions & Memory
        ext_card = self._make_section_card(scroll, "Persona, Integrations & Memory")
        launch_items = [
            (
                "🎭 Skills & Personas...",
                "Choose a persona preset, toggle Markdown skills, and view project rules.",
                "on_open_skills",
            ),
            (
                "🔌 MCP Servers...",
                "Inspect connected Model Context Protocol servers and toggle active tools.",
                "on_open_mcp",
            ),
            (
                "🧠 Project Memory...",
                "View or edit BRAINSTORM_MEMORY.md persisted for the active workspace.",
                "on_open_memory",
            ),
        ]
        for idx, (btn_text, desc, cb_key) in enumerate(launch_items, start=1):
            self._add_action_row(ext_card, idx, btn_text, desc, cb_key)

    _WEB_SEARCH_HINTS: dict[str, str] = {
        "Auto (Free)": "Zero-config free cascade: Bing (with anti-poison filter) → DuckDuckGo → Wikipedia.",
        "Tavily": "Free tier: 1,000 AI searches/month, no credit card (app.tavily.com). Falls back to Free if blank.",
        "Serper (Google)": "Free tier: 2,500 real Google searches, no credit card (serper.dev). Falls back to Free if blank.",
        "Brave": "$5/mo free credit (~1,000 queries) at api.search.brave.com. Falls back to Free if blank.",
        "Ollama Web": "Uses your Ollama cloud API key (ollama.com/settings/keys). Falls back to Free if blank.",
    }

    @classmethod
    def _web_search_hint_for(cls, provider: str) -> str:
        return cls._WEB_SEARCH_HINTS.get(
            provider,
            cls._WEB_SEARCH_HINTS["Auto (Free)"],
        )

    def _on_web_search_provider_changed(self, value: str) -> None:
        hint_lbl = self._widgets.get("web_search_hint")
        if hint_lbl is not None and hint_lbl.winfo_exists():
            hint_lbl.configure(text=self._web_search_hint_for(value))
        self._invoke("on_web_search_provider", value)

    def _toggle_web_search_key_visibility(self) -> None:
        entry = self._widgets.get("web_search_api_key")
        if entry is None or not entry.winfo_exists():
            return
        cur_show = entry.cget("show")
        entry.configure(show="" if cur_show else "•")

    def _save_web_search_api_key(self, *, only_if_changed: bool = False) -> None:
        if self._closing or not self.winfo_exists():
            return
        key_var = self._vars.get("web_search_api_key")
        if key_var is None:
            return
        val = str(key_var.get() or "").strip()
        if only_if_changed and val == self._last_saved_api_key:
            return
        self._last_saved_api_key = val
        self._invoke("on_web_search_api_key", val)

        status_lbl = self._widgets.get("web_search_key_status")
        if status_lbl is not None and status_lbl.winfo_exists():
            if self._key_status_after_id is not None:
                try:
                    self.after_cancel(self._key_status_after_id)
                except Exception:
                    pass
                self._key_status_after_id = None
            status_lbl.configure(text="✓ Saved")

            def _clear_status() -> None:
                self._key_status_after_id = None
                try:
                    if self.winfo_exists() and status_lbl.winfo_exists():
                        status_lbl.configure(text="")
                except Exception:
                    pass

            self._key_status_after_id = self.after(2000, _clear_status)

    def _build_actions_tab(self, parent) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent", corner_radius=8)
        scroll.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self._actions_scroll = scroll

        # 1. Thread Actions & Export
        act_card = self._make_section_card(scroll, "Thread Actions & Export")
        action_items = [
            (
                "📋 Generate Spec Doc",
                "Distill this brainstorm thread into a structured Markdown spec file.",
                "on_generate_spec",
                False,
            ),
            (
                "📋 Copy Notes",
                "Copy the current conversation as clean Markdown to your clipboard.",
                "on_copy_notes",
                False,
            ),
            (
                "💾 Export .md",
                "Save the active brainstorm conversation to a Markdown file on disk.",
                "on_export_notes",
                False,
            ),
            (
                "🗑 Clear Thread",
                "Remove all messages from the active brainstorm thread.",
                "on_clear_thread",
                True,
            ),
        ]
        for idx, (btn_text, desc, cb_key, danger) in enumerate(action_items, start=1):
            self._add_action_row(act_card, idx, btn_text, desc, cb_key, danger=danger)

        # 2. Local Voice Models
        weights_card = self._make_section_card(scroll, "Local Voice Weights")
        kokoro_ready = bool(self._state.get("kokoro_ready", True))
        smart_turn_ready = bool(self._state.get("smart_turn_ready", False))
        if not kokoro_ready:
            status_txt = str(
                self._state.get("kokoro_status")
                or "Kokoro CPU TTS voice pack not downloaded yet (Whisper & Smart Turn download automatically on use)."
            )
            ctk.CTkLabel(
                weights_card,
                text=status_txt,
                font=ctk.CTkFont(size=11),
                text_color=theme.TEXT_DIM,
                wraplength=360,
                justify="left",
                anchor="w",
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=14, pady=(2, 12))

            dl_btn = ctk.CTkButton(
                weights_card,
                text="⬇ Download Voice Models (~340 MB)",
                width=230,
                height=32,
                corner_radius=8,
                fg_color=theme.BLUE,
                hover_color=theme.BLUE_HOVER,
                text_color="#ffffff",
                font=ctk.CTkFont(size=12, weight="bold"),
                command=lambda: self._invoke_action_and_close("on_download_models"),
            )
            dl_btn.grid(row=1, column=2, sticky="e", padx=14, pady=(2, 12))
            self._widgets["on_download_models"] = dl_btn
            ToolTip(
                dl_btn,
                "Downloads Kokoro ONNX v1.0 (~337 MB) for CPU TTS into ~/.ollama_gui/voice_models/.",
            )
        else:
            badge_text = (
                "✓ Local voice models ready"
                if smart_turn_ready
                else "✓ Kokoro ready · Smart Turn (~8 MB) downloads automatically when enabled"
            )
            badge = ctk.CTkLabel(
                weights_card,
                text=badge_text,
                font=ctk.CTkFont(size=12, weight="bold"),
                fg_color=theme.GREEN_PILL_BG,
                text_color=theme.GREEN_PILL_FG,
                corner_radius=8,
                padx=12,
                pady=6,
                wraplength=540,
                justify="left",
            )
            badge.grid(row=1, column=0, columnspan=3, sticky="w", padx=14, pady=(2, 12))
            self._widgets["kokoro_ready_badge"] = badge

    def _add_action_row(
        self,
        card: ctk.CTkFrame,
        row: int,
        button_text: str,
        description: str,
        callback_key: str,
        danger: bool = False,
    ) -> ctk.CTkButton:
        ctk.CTkLabel(
            card,
            text=description,
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            wraplength=360,
            justify="left",
            anchor="w",
        ).grid(row=row, column=0, columnspan=2, sticky="w", padx=(14, 10), pady=6)

        fg = theme.RED if danger else theme.CARD_BG
        hover = theme.RED_HOVER if danger else theme.SURFACE_HOVER
        txt_col = "#ffffff" if danger else theme.TEXT

        btn = ctk.CTkButton(
            card,
            text=button_text,
            width=190,
            height=30,
            corner_radius=8,
            fg_color=fg,
            hover_color=hover,
            border_color=theme.BORDER if not danger else theme.RED,
            border_width=1 if not danger else 0,
            text_color=txt_col,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda k=callback_key: self._invoke_action_and_close(k),
        )
        btn.grid(row=row, column=2, sticky="e", padx=14, pady=6)
        self._widgets[callback_key] = btn
        return btn
