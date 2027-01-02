"""Modal Studio Settings dialog for Brainstorm voice, agent, and workspace actions."""

from __future__ import annotations

import inspect
import re
from tkinter import filedialog
from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import truncate, truncate_path_smart
from ollama_gui.views.components.tooltip import ToolTip, create_help_icon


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

        try:
            tk_root = self._root()
            if getattr(tk_root, "_ogui_icon_cache_bound", False) is not True:
                icons.clear_cache()
                setattr(tk_root, "_ogui_icon_cache_bound", True)
        except Exception:
            pass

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
        title_row = ctk.CTkFrame(title_col, fg_color="transparent")
        title_row.pack(anchor="w")
        ctk.CTkLabel(
            title_row,
            text="",
            image=icons.get_icon("settings", 20, "default"),
        ).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(
            title_row,
            text="Studio Settings",
            font=theme.font(theme.FONT_TITLE, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        ctk.CTkLabel(
            title_col,
            text="Configure CPU voice pipeline, agent models, and studio actions.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 0))

        self._close_btn = ctk.CTkButton(
            header,
            text="Close",
            width=80,
            height=32,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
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
            font=theme.font(theme.FONT_BODY_LG, "bold"),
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
        help_icon_text: str | None = None,
    ) -> ctk.CTkSwitch:
        var = ctk.BooleanVar(value=bool(self._state.get(state_key, default)))
        self._vars[state_key] = var

        text_box = ctk.CTkFrame(card, fg_color="transparent")
        text_box.grid(row=row, column=0, columnspan=2, sticky="ew", padx=(14, 10), pady=6)
        lbl_row = ctk.CTkFrame(text_box, fg_color="transparent")
        lbl_row.pack(anchor="w")
        ctk.CTkLabel(
            lbl_row,
            text=label,
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        if help_icon_text:
            create_help_icon(lbl_row, help_icon_text).pack(side="left", padx=(6, 0))
        ctk.CTkLabel(
            text_box,
            text=description,
            font=theme.font(theme.FONT_CAPTION),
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
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=row, column=0, sticky="w", padx=(14, 10), pady=6)

        right = ctk.CTkFrame(card, fg_color="transparent")
        right.grid(row=row, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        if status_key is not None:
            status_text = str(self._state.get(status_key) or "")
            status_lbl = ctk.CTkLabel(
                right,
                text=status_text,
                font=theme.font(theme.FONT_MICRO),
                text_color=self._status_color(status_text),
            )
            status_lbl.pack(side="left", padx=(0, 8))
            self._widgets[status_key] = status_lbl

        menu = ctk.CTkOptionMenu(
            right,
            variable=var,
            values=opts,
            width=216,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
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
                "send promptly while trailing thoughts stay open instead of cutting you off."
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

        # 2. Expressive Voice & TTS Engine
        expr_card = self._make_section_card(scroll, "Expressive Voice & TTS Engine")
        engine_raw = str(self._state.get("tts_engine") or "kokoro").strip().lower()
        engine_display = "Pocket TTS (Expressive)" if engine_raw == "pocket" else "Kokoro (Fast)"
        engine_var = ctk.StringVar(value=engine_display)
        self._vars["tts_engine"] = engine_var

        ctk.CTkLabel(
            expr_card,
            text="TTS Engine",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=1, column=0, sticky="w", padx=(14, 10), pady=6)

        engine_menu = ctk.CTkOptionMenu(
            expr_card,
            variable=engine_var,
            values=["Kokoro (Fast)", "Pocket TTS (Expressive)"],
            width=216,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_tts_engine_selected,
        )
        engine_menu.grid(row=1, column=1, columnspan=2, sticky="e", padx=14, pady=6)
        self._widgets["tts_engine"] = engine_menu
        ToolTip(
            engine_menu,
            "Text-to-Speech CPU Engine\n\n"
            "• Kokoro (Fast): Ultra-fast ONNX CPU TTS with voice presets and blended voices.\n"
            "• Pocket TTS (Expressive): Kyutai CPU ONNX TTS with natural expressive delivery & 5s WAV cloning.",
        )

        prosody_tip = (
            "Expressive Prosody\n\n"
            "Modulates pacing, clause/sentence pauses, and cadence from ellipses (…), "
            "em-dashes (—), exclamation/question inflection, and optional [tone:...] cues "
            "(tags are stripped automatically before display and speech)."
        )
        self._add_switch_row(
            expr_card,
            row=2,
            label="Expressive Prosody",
            description="Modulate cadence, pauses, and tone cues from conversational punctuation.",
            state_key="expressive_voice",
            callback_key="on_expressive_voice_change",
            default=True,
            tooltip=prosody_tip,
            progress_color=theme.BLUE,
            help_icon_text=prosody_tip,
        )

        self._add_option_row(
            expr_card,
            row=3,
            label="Pocket Voice",
            state_key="pocket_voice",
            values_key="pocket_voice_values",
            callback_key="on_pocket_voice_change",
            default_values=["alba", "cosette", "javert", "male1", "custom"],
            tooltip="Kyutai Pocket TTS built-in voices, or 'custom' to clone from a 5-second WAV sample.",
        )

        ctk.CTkLabel(
            expr_card,
            text="Clone Voice WAV",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=4, column=0, sticky="w", padx=(14, 10), pady=6)

        clone_wrap = ctk.CTkFrame(expr_card, fg_color="transparent")
        clone_wrap.grid(row=4, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        init_wav = str(self._state.get("pocket_clone_wav") or "").strip()
        self._vars["pocket_clone_wav"] = ctk.StringVar(value=init_wav)
        clone_lbl = ctk.CTkLabel(
            clone_wrap,
            text=truncate_path_smart(init_wav, 24) if init_wav else "None (preset voice)",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT if init_wav else theme.TEXT_DIM,
            anchor="e",
        )
        clone_lbl.pack(side="left", padx=(0, 8))
        self._widgets["pocket_clone_wav_lbl"] = clone_lbl
        ToolTip(clone_lbl, init_wav or "Optional 5-second mono/stereo WAV sample for Pocket TTS voice cloning.")

        browse_btn = ctk.CTkButton(
            clone_wrap,
            text="Browse",
            image=icons.get_icon("folder_open", 14, "default"),
            compound="left",
            width=84,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._browse_pocket_clone_wav,
        )
        browse_btn.pack(side="left", padx=(0, 4))
        self._widgets["pocket_clone_wav_browse"] = browse_btn

        clear_btn = ctk.CTkButton(
            clone_wrap,
            text="",
            image=icons.get_icon("close", 14, "dim"),
            width=30,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_color=theme.BORDER,
            border_width=1,
            command=self._clear_pocket_clone_wav,
        )
        clear_btn.pack(side="left")
        self._widgets["pocket_clone_wav_clear"] = clear_btn
        ToolTip(clear_btn, "Clear custom clone WAV and use preset Pocket voice.")

        # 3. Devices & TTS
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
            tooltip="Speaker Output Device for TTS playback.",
        )
        self._add_option_row(
            dev_card,
            row=3,
            label="Kokoro Voice",
            state_key="voice",
            values_key="voice_values",
            callback_key="on_voice",
            default_values=[
                "af_heart",
                "af_bella",
                "af_sarah",
                "af_nicole",
                "am_adam",
                "am_michael",
                "bf_emma",
                "bm_george",
                "af_heart+af_bella",
                "af_bella+af_sarah",
                "am_michael+bm_george",
            ],
            tooltip="Kokoro CPU TTS voice preset or expressive blend (af_/am_ US English, bf_/bm_ UK English).",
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

        # 4. STT, VAD & Hotkeys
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
            default_values=["0.6s", "0.9s", "1.2s", "1.5s", "2.0s"],
            tooltip="How long of a silence pause finalizes your spoken phrase.",
        )

        # Smart Turn Patience
        patience_map = {"snappy": "Snappy", "balanced": "Balanced", "patient": "Patient"}
        raw_patience = str(self._state.get("smart_turn_patience") or "balanced").strip().lower()
        patience_disp = patience_map.get(raw_patience, "Balanced")
        patience_var = ctk.StringVar(value=patience_disp)
        self._vars["smart_turn_patience"] = patience_var

        ctk.CTkLabel(
            rec_card,
            text="Smart Turn Patience",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=3, column=0, sticky="w", padx=(14, 10), pady=6)

        patience_menu = ctk.CTkOptionMenu(
            rec_card,
            variable=patience_var,
            values=["Snappy", "Balanced", "Patient"],
            width=216,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_smart_turn_patience_selected,
        )
        patience_menu.grid(row=3, column=1, columnspan=2, sticky="e", padx=14, pady=6)
        self._widgets["smart_turn_patience"] = patience_menu
        ToolTip(
            patience_menu,
            "Smart Turn Patience\n\n"
            "Controls how cautious Smart Turn v3.2 is before ending your turn early on a pause:\n"
            "• Snappy: Fast turn-taking (>= 0.45s / 50% of Pause, >= 72% confidence).\n"
            "• Balanced: Waits >= 0.6s (65% of Pause) and requires >= 85% confidence to end early, "
            "preventing mid-thought cutoffs.\n"
            "• Patient: Extra breathing room (>= 0.85s / 80% of Pause, >= 92% confidence) for thinking aloud.",
        )

        # VAD Sensitivity Slider
        raw_vad = self._state.get("vad_prob")
        vad_prob = max(0.20, min(0.85, float(raw_vad if raw_vad is not None else 0.45)))
        ctk.CTkLabel(
            rec_card,
            text="VAD Sensitivity",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=4, column=0, sticky="w", padx=(14, 10), pady=6)

        vad_wrap = ctk.CTkFrame(rec_card, fg_color="transparent")
        vad_wrap.grid(row=4, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        self._vad_lbl = ctk.CTkLabel(
            vad_wrap,
            text=f"VAD {vad_prob:.2f}",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            width=76,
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
            row=5,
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
            row=6,
            label="Mute Hotkey",
            state_key="mute_hotkey",
            values_key="mute_hotkey_values",
            callback_key="on_mute_hotkey",
            default_values=["Ctrl+Alt+M", "Ctrl+Shift+M", "Alt+F10", "Disabled"],
            tooltip="Global microphone mute toggle hotkey.",
            status_key="mute_hotkey_status",
        )

    def _on_smart_turn_patience_selected(self, value: str) -> None:
        key = str(value or "balanced").strip().lower()
        if key not in ("snappy", "balanced", "patient"):
            key = "balanced"
        self._invoke("on_smart_turn_patience", key)

    def _on_tts_engine_selected(self, value: str) -> None:
        low = str(value or "").strip().lower()
        engine = "pocket" if "pocket" in low else "kokoro"
        expected_disp = "Pocket TTS (Expressive)" if engine == "pocket" else "Kokoro (Fast)"
        var = self._vars.get("tts_engine")
        if var is not None and var.get() != expected_disp:
            var.set(expected_disp)
        self._invoke("on_tts_engine_change", engine)

    def _browse_pocket_clone_wav(self) -> None:
        chosen = filedialog.askopenfilename(
            parent=self,
            title="Select Reference Voice WAV (~5 seconds)",
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],
        )
        if not chosen:
            return
        self._vars["pocket_clone_wav"].set(chosen)
        lbl = self._widgets.get("pocket_clone_wav_lbl")
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(text=truncate_path_smart(chosen, 24), text_color=theme.TEXT)
            ToolTip(lbl, chosen)
        self._invoke("on_pocket_clone_wav_change", chosen)

    def _clear_pocket_clone_wav(self) -> None:
        self._vars["pocket_clone_wav"].set("")
        lbl = self._widgets.get("pocket_clone_wav_lbl")
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(text="None (preset voice)", text_color=theme.TEXT_DIM)
            ToolTip(lbl, "Optional 5-second mono/stereo WAV sample for Pocket TTS voice cloning.")
        self._invoke("on_pocket_clone_wav_change", "")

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
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).grid(row=2, column=0, sticky="w", padx=(14, 10), pady=6)

        key_wrap = ctk.CTkFrame(search_card, fg_color="transparent")
        key_wrap.grid(row=2, column=1, columnspan=2, sticky="e", padx=14, pady=6)

        status_lbl = ctk.CTkLabel(
            key_wrap,
            text="",
            font=theme.font(theme.FONT_MICRO, "bold"),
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
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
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
            text="",
            image=icons.get_icon("eye", 15, "default"),
            width=32,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            command=self._toggle_web_search_key_visibility,
        )
        reveal_btn.pack(side="left", padx=(6, 0))
        self._widgets["web_search_key_reveal"] = reveal_btn
        ToolTip(reveal_btn, "Show or hide the API key.")

        save_btn = ctk.CTkButton(
            key_wrap,
            text="Save",
            width=62,
            height=30,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._save_web_search_api_key(only_if_changed=False),
        )
        save_btn.pack(side="left", padx=(6, 0))
        self._widgets["web_search_key_save"] = save_btn

        hint_lbl = ctk.CTkLabel(
            search_card,
            text=self._web_search_hint_for(str(self._vars["web_search_provider"].get() or "Auto (Free)")),
            font=theme.font(theme.FONT_CAPTION),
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
                "Skills & Personas...",
                "Choose a persona preset, toggle Markdown skills, and view project rules.",
                "on_open_skills",
                "star",
            ),
            (
                "MCP Servers...",
                "Inspect connected Model Context Protocol servers and toggle active tools.",
                "on_open_mcp",
                "mcp",
            ),
            (
                "Project Memory...",
                "View or edit BRAINSTORM_MEMORY.md persisted for the active workspace.",
                "on_open_memory",
                "brainstorm",
            ),
        ]
        for idx, (btn_text, desc, cb_key, icon_name) in enumerate(launch_items, start=1):
            self._add_action_row(ext_card, idx, btn_text, desc, cb_key, icon_name=icon_name)

        # 4. Autonomy & Context
        auto_card = self._make_section_card(scroll, "Autonomy & Context")
        preset_sw_tip = (
            "Autonomous Task Preset Switching\n\n"
            "When enabled, the agent can invoke switch_preset() mid-turn to adjust\n"
            "reasoning effort, sampling parameters, and guidance for specialized tasks."
        )
        self._add_switch_row(
            auto_card,
            row=1,
            label="Allow agent to switch Task Presets",
            description="Let the model switch between Auto, Coding, Visual Artist, and custom presets.",
            state_key="brainstorm_allow_agent_preset_switch",
            callback_key="on_allow_agent_preset_switch",
            default=True,
            tooltip=preset_sw_tip,
            progress_color=theme.BLUE,
            help_icon_text=preset_sw_tip,
        )

        mcp_sw_tip = (
            "Autonomous MCP Server Connection\n\n"
            "When enabled, the agent can connect, toggle, or add configured MCP servers\n"
            "during a turn and immediately use their newly exposed tools."
        )
        self._add_switch_row(
            auto_card,
            row=2,
            label="Allow agent to connect/reconnect MCP servers",
            description="Allow mid-turn MCP connection and automatic tool-list refresh.",
            state_key="brainstorm_allow_agent_mcp_connect",
            callback_key="on_allow_agent_mcp_connect",
            default=True,
            tooltip=mcp_sw_tip,
            progress_color=theme.GREEN,
            help_icon_text=mcp_sw_tip,
        )

        raw_compact = self._state.get("brainstorm_auto_compact_pct", 75)
        try:
            compact_int = int(raw_compact) if raw_compact is not None else 75
        except (TypeError, ValueError):
            compact_int = 75
        compact_display = "Off" if compact_int == 0 else f"{compact_int}%"
        compact_opts = ["Off", "65%", "75%", "85%"]
        if compact_display not in compact_opts:
            compact_opts.append(compact_display)
        compact_var = ctk.StringVar(value=compact_display)
        self._vars["brainstorm_auto_compact_pct"] = compact_var

        compact_lbl_wrap = ctk.CTkFrame(auto_card, fg_color="transparent")
        compact_lbl_wrap.grid(row=3, column=0, sticky="w", padx=(14, 10), pady=6)
        ctk.CTkLabel(
            compact_lbl_wrap,
            text="Auto-Compact Threshold",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        compact_tip = (
            "Automatic Thread Compaction Threshold\n\n"
            "Summarizes older turns once estimated thread usage exceeds this\n"
            "percentage of the active model's num_ctx. Choose Off to disable."
        )
        create_help_icon(compact_lbl_wrap, compact_tip).pack(side="left", padx=(6, 0))

        compact_menu = ctk.CTkOptionMenu(
            auto_card,
            variable=compact_var,
            values=compact_opts,
            width=160,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_auto_compact_selected,
        )
        compact_menu.grid(row=3, column=1, columnspan=2, sticky="e", padx=14, pady=(6, 10))
        self._widgets["brainstorm_auto_compact_pct"] = compact_menu
        ToolTip(compact_menu, compact_tip)

        # 5. Project MCP Scope
        mcp_card = self._make_section_card(scroll, "Project MCP Scope")
        mcp_hdr_row = ctk.CTkFrame(mcp_card, fg_color="transparent")
        mcp_hdr_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))
        mcp_hdr_row.grid_columnconfigure(0, weight=1)

        raw_servers = self._state.get("mcp_servers") or []
        server_names: list[str] = []
        for srv in raw_servers:
            if isinstance(srv, dict):
                nm = str(srv.get("name") or "").strip()
            else:
                nm = str(getattr(srv, "name", srv) or "").strip()
            if nm and nm not in server_names:
                server_names.append(nm)

        scoped_raw = self._state.get("project_mcp_servers")
        scoped_list = (
            [str(s) for s in scoped_raw if str(s).strip()]
            if isinstance(scoped_raw, list)
            else None
        )
        scope_status_text = (
            "Scope: All connected servers (default)"
            if scoped_list is None
            else f"Scope: {len(scoped_list)} server(s) selected for this project"
        )
        scope_status_lbl = ctk.CTkLabel(
            mcp_hdr_row,
            text=scope_status_text,
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        scope_status_lbl.grid(row=0, column=0, sticky="w")
        self._widgets["mcp_scope_status"] = scope_status_lbl

        all_btn = ctk.CTkButton(
            mcp_hdr_row,
            text="All Connected (Default)",
            image=icons.get_icon("mcp", 14, "default"),
            compound="left",
            width=184,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._reset_project_mcp_scope,
        )
        all_btn.grid(row=0, column=1, sticky="e")
        self._widgets["mcp_scope_all_btn"] = all_btn
        ToolTip(all_btn, "Clear per-project MCP restrictions so all connected servers are available.")

        self._mcp_scope_vars: dict[str, ctk.BooleanVar] = {}
        mcp_list_wrap = ctk.CTkFrame(mcp_card, fg_color="transparent")
        mcp_list_wrap.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 10))
        if not server_names:
            ctk.CTkLabel(
                mcp_list_wrap,
                text="No MCP servers configured. Use MCP Servers... above to add one.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w", pady=(2, 2))
        else:
            for srv_name in server_names:
                checked = True if scoped_list is None else (srv_name in scoped_list)
                var = ctk.BooleanVar(value=checked)
                self._mcp_scope_vars[srv_name] = var
                cb = ctk.CTkCheckBox(
                    mcp_list_wrap,
                    text=srv_name,
                    variable=var,
                    height=26,
                    checkbox_width=18,
                    checkbox_height=18,
                    corner_radius=4,
                    font=theme.font(theme.FONT_CAPTION),
                    text_color=theme.TEXT,
                    fg_color=theme.BLUE,
                    border_color=theme.BORDER_STRONG,
                    command=self._on_project_mcp_checkbox_changed,
                )
                cb.pack(anchor="w", pady=2)
                self._widgets[f"mcp_scope_{srv_name}"] = cb

        # 6. Custom Presets & Slash Snippets
        cust_card = self._make_section_card(scroll, "Custom Presets & Slash Snippets")
        cust_card.grid_columnconfigure(0, weight=1)

        preset_hdr = ctk.CTkFrame(cust_card, fg_color="transparent")
        preset_hdr.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 4))
        ctk.CTkLabel(
            preset_hdr,
            text="Custom Task Presets",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        create_help_icon(
            preset_hdr,
            "Save reusable Task Presets (thinking depth, temperature, and guidance) "
            "available in the top-bar Preset dropdown and /preset command.",
        ).pack(side="left", padx=(6, 0))

        preset_form = ctk.CTkFrame(cust_card, fg_color="transparent")
        preset_form.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))
        preset_form.grid_columnconfigure(3, weight=1)

        self._new_preset_name = ctk.CTkEntry(
            preset_form,
            placeholder_text="Preset name",
            width=120,
            height=30,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._new_preset_name.grid(row=0, column=0, padx=(0, 4))

        self._new_preset_think_var = ctk.StringVar(value="medium")
        ctk.CTkOptionMenu(
            preset_form,
            variable=self._new_preset_think_var,
            values=["auto", "off", "on", "low", "medium", "high", "xhigh"],
            width=92,
            height=30,
            corner_radius=6,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).grid(row=0, column=1, padx=(0, 4))

        self._new_preset_temp = ctk.CTkEntry(
            preset_form,
            placeholder_text="Temp",
            width=64,
            height=30,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._new_preset_temp.grid(row=0, column=2, padx=(0, 4))

        self._new_preset_guidance = ctk.CTkEntry(
            preset_form,
            placeholder_text="System guidance (optional)",
            height=30,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._new_preset_guidance.grid(row=0, column=3, sticky="ew", padx=(0, 4))

        add_preset_btn = ctk.CTkButton(
            preset_form,
            text="Save",
            image=icons.get_icon("plus", 14, "on_accent"),
            compound="left",
            width=76,
            height=30,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._save_custom_preset_row,
        )
        add_preset_btn.grid(row=0, column=4)
        self._widgets["save_custom_preset_btn"] = add_preset_btn

        self._custom_presets_list_frame = ctk.CTkFrame(cust_card, fg_color="transparent")
        self._custom_presets_list_frame.grid(row=3, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 10))
        self._custom_presets_list_frame.grid_columnconfigure(0, weight=1)
        self._render_custom_presets_list()

        snip_hdr = ctk.CTkFrame(cust_card, fg_color="transparent")
        snip_hdr.grid(row=4, column=0, columnspan=3, sticky="ew", padx=14, pady=(2, 4))
        ctk.CTkLabel(
            snip_hdr,
            text="Slash Prompt Snippets",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        create_help_icon(
            snip_hdr,
            "Save reusable prompt templates triggered in the composer via /<name>.",
        ).pack(side="left", padx=(6, 0))

        snip_form = ctk.CTkFrame(cust_card, fg_color="transparent")
        snip_form.grid(row=5, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6))
        snip_form.grid_columnconfigure(1, weight=1)

        self._new_snippet_name = ctk.CTkEntry(
            snip_form,
            placeholder_text="name (e.g. review)",
            width=140,
            height=30,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._new_snippet_name.grid(row=0, column=0, padx=(0, 4))

        self._new_snippet_prompt = ctk.CTkEntry(
            snip_form,
            placeholder_text="Snippet prompt text...",
            height=30,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._new_snippet_prompt.grid(row=0, column=1, sticky="ew", padx=(0, 4))

        add_snip_btn = ctk.CTkButton(
            snip_form,
            text="Save",
            image=icons.get_icon("plus", 14, "on_accent"),
            compound="left",
            width=76,
            height=30,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._save_prompt_snippet_row,
        )
        add_snip_btn.grid(row=0, column=2)
        self._widgets["save_prompt_snippet_btn"] = add_snip_btn

        self._snippets_list_frame = ctk.CTkFrame(cust_card, fg_color="transparent")
        self._snippets_list_frame.grid(row=6, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))
        self._snippets_list_frame.grid_columnconfigure(0, weight=1)
        self._render_prompt_snippets_list()

    def _on_auto_compact_selected(self, value: str) -> None:
        clean = str(value or "").strip().lower()
        if clean == "off":
            pct = 0
        else:
            try:
                pct = int(clean.rstrip("%"))
            except ValueError:
                pct = 75
        self._invoke("on_auto_compact_pct", pct)

    def _on_project_mcp_checkbox_changed(self) -> None:
        selected = [name for name, var in self._mcp_scope_vars.items() if bool(var.get())]
        lbl = self._widgets.get("mcp_scope_status")
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(text=f"Scope: {len(selected)} server(s) selected for this project")
        self._invoke("on_project_mcp_scope", selected)

    def _reset_project_mcp_scope(self) -> None:
        for var in self._mcp_scope_vars.values():
            var.set(True)
        lbl = self._widgets.get("mcp_scope_status")
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(text="Scope: All connected servers (default)")
        self._invoke("on_project_mcp_scope", None)

    def _get_dialog_custom_presets(self) -> dict[str, dict[str, Any]]:
        if isinstance(self._state.get("custom_presets"), dict):
            return {
                str(k): dict(v)
                for k, v in self._state["custom_presets"].items()
                if k and isinstance(v, dict)
            }
        return config.get_custom_presets()

    def _render_custom_presets_list(self) -> None:
        frame = getattr(self, "_custom_presets_list_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        for child in frame.winfo_children():
            child.destroy()
        presets = self._get_dialog_custom_presets()
        if not presets:
            ctk.CTkLabel(
                frame,
                text="No custom presets saved yet.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")
            return
        for pid, data in presets.items():
            row = ctk.CTkFrame(frame, fg_color=theme.CARD_BG, corner_radius=6)
            row.pack(fill="x", pady=2)
            label = str(data.get("label") or pid)
            think = str(data.get("thinking") or "auto")
            temp = data.get("temperature")
            temp_txt = f", temp {temp}" if temp is not None else ""
            ctk.CTkLabel(
                row,
                text=f"{label}  ({think}{temp_txt})",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT,
                anchor="w",
            ).pack(side="left", padx=8, pady=4)
            ctk.CTkButton(
                row,
                text="",
                image=icons.get_icon("trash", 14, "dim"),
                width=28,
                height=26,
                corner_radius=5,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda p=pid: self._delete_custom_preset_row(p),
            ).pack(side="right", padx=4, pady=2)

    def _save_custom_preset_row(self) -> None:
        label = str(self._new_preset_name.get() or "").strip()
        if not label:
            return
        pid = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "custom_preset"
        think = str(self._new_preset_think_var.get() or "auto").strip().lower()
        temp_raw = str(self._new_preset_temp.get() or "").strip()
        temp_val: float | None = None
        if temp_raw:
            try:
                temp_val = max(0.0, min(2.0, float(temp_raw)))
            except ValueError:
                temp_val = None
        guidance = str(self._new_preset_guidance.get() or "").strip()
        payload: dict[str, Any] = {
            "id": pid,
            "label": label,
            "thinking": think,
            "temperature": temp_val,
            "system_guidance": guidance,
        }
        if isinstance(self._state.get("custom_presets"), dict):
            self._state["custom_presets"][pid] = dict(payload)
        else:
            config.save_custom_preset(pid, payload)
        self._new_preset_name.delete(0, "end")
        self._new_preset_temp.delete(0, "end")
        self._new_preset_guidance.delete(0, "end")
        self._render_custom_presets_list()
        self._invoke("on_presets_changed")

    def _delete_custom_preset_row(self, preset_id: str) -> None:
        if isinstance(self._state.get("custom_presets"), dict):
            self._state["custom_presets"].pop(preset_id, None)
        else:
            config.delete_custom_preset(preset_id)
        self._render_custom_presets_list()
        self._invoke("on_presets_changed")

    def _get_dialog_prompt_snippets(self) -> dict[str, str]:
        if isinstance(self._state.get("prompt_snippets"), dict):
            return {
                str(k): str(v)
                for k, v in self._state["prompt_snippets"].items()
                if k and isinstance(v, str)
            }
        return config.get_prompt_snippets()

    def _render_prompt_snippets_list(self) -> None:
        frame = getattr(self, "_snippets_list_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        for child in frame.winfo_children():
            child.destroy()
        snippets = self._get_dialog_prompt_snippets()
        if not snippets:
            ctk.CTkLabel(
                frame,
                text="No slash snippets saved yet.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                anchor="w",
            ).pack(anchor="w")
            return
        for name, prompt_text in snippets.items():
            row = ctk.CTkFrame(frame, fg_color=theme.CARD_BG, corner_radius=6)
            row.pack(fill="x", pady=2)
            preview = truncate(" ".join(prompt_text.split()), 48)
            ctk.CTkLabel(
                row,
                text=f"/{name}  —  {preview}",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT,
                anchor="w",
            ).pack(side="left", padx=8, pady=4)
            ctk.CTkButton(
                row,
                text="",
                image=icons.get_icon("trash", 14, "dim"),
                width=28,
                height=26,
                corner_radius=5,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda n=name: self._delete_prompt_snippet_row(n),
            ).pack(side="right", padx=4, pady=2)

    def _save_prompt_snippet_row(self) -> None:
        raw_name = str(self._new_snippet_name.get() or "").strip().lstrip("/")
        clean_name = re.sub(r"\s+", "_", raw_name)
        prompt_text = str(self._new_snippet_prompt.get() or "").strip()
        if not clean_name or not prompt_text:
            return
        if isinstance(self._state.get("prompt_snippets"), dict):
            self._state["prompt_snippets"][clean_name] = prompt_text
        else:
            config.save_prompt_snippet(clean_name, prompt_text)
        self._new_snippet_name.delete(0, "end")
        self._new_snippet_prompt.delete(0, "end")
        self._render_prompt_snippets_list()
        self._invoke("on_snippets_changed")

    def _delete_prompt_snippet_row(self, name: str) -> None:
        if isinstance(self._state.get("prompt_snippets"), dict):
            self._state["prompt_snippets"].pop(name, None)
        else:
            config.delete_prompt_snippet(name)
        self._render_prompt_snippets_list()
        self._invoke("on_snippets_changed")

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
                "Generate Spec Doc",
                "Distill this brainstorm thread into a structured Markdown spec file.",
                "on_generate_spec",
                False,
                "file",
            ),
            (
                "Copy Notes",
                "Copy the current conversation as clean Markdown to your clipboard.",
                "on_copy_notes",
                False,
                "copy",
            ),
            (
                "Export .md",
                "Save the active brainstorm conversation to a Markdown file on disk.",
                "on_export_notes",
                False,
                "download",
            ),
            (
                "Clear Thread",
                "Remove all messages from the active brainstorm thread.",
                "on_clear_thread",
                True,
                "trash",
            ),
        ]
        for idx, (btn_text, desc, cb_key, danger, icon_name) in enumerate(action_items, start=1):
            self._add_action_row(act_card, idx, btn_text, desc, cb_key, danger=danger, icon_name=icon_name)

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
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                wraplength=340,
                justify="left",
                anchor="w",
            ).grid(row=1, column=0, columnspan=2, sticky="w", padx=14, pady=(2, 10))

            dl_btn = ctk.CTkButton(
                weights_card,
                text="Download Voice Models (~340 MB)",
                image=icons.get_icon("download", 15, "on_accent"),
                compound="left",
                width=246,
                height=34,
                corner_radius=8,
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
                text_color="#ffffff",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                command=lambda: self._invoke_action_and_close("on_download_models"),
            )
            dl_btn.grid(row=1, column=2, sticky="e", padx=14, pady=(2, 10))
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
                font=theme.font(theme.FONT_CAPTION, "bold"),
                fg_color=theme.GREEN_PILL_BG,
                text_color=theme.GREEN_PILL_FG,
                corner_radius=8,
                padx=12,
                pady=6,
                wraplength=540,
                justify="left",
            )
            badge.grid(row=1, column=0, columnspan=3, sticky="w", padx=14, pady=(2, 10))
            self._widgets["kokoro_ready_badge"] = badge

        # Pocket TTS (~228 MB) weights row
        pocket_ready = bool(self._state.get("pocket_ready", False))
        if pocket_ready:
            pocket_badge = ctk.CTkLabel(
                weights_card,
                text="✓ Pocket TTS ready (~228 MB · Kyutai expressive + 5s WAV cloning)",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                fg_color=theme.GREEN_PILL_BG,
                text_color=theme.GREEN_PILL_FG,
                corner_radius=8,
                padx=12,
                pady=6,
                wraplength=540,
                justify="left",
            )
            pocket_badge.grid(row=2, column=0, columnspan=3, sticky="w", padx=14, pady=(0, 12))
            self._widgets["pocket_ready_badge"] = pocket_badge
        else:
            pocket_status_txt = str(
                self._state.get("pocket_status")
                or "Pocket TTS (~228 MB) not downloaded yet — optional expressive CPU voice & 5s WAV cloning."
            )
            pocket_status_lbl = ctk.CTkLabel(
                weights_card,
                text=pocket_status_txt,
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
                wraplength=340,
                justify="left",
                anchor="w",
            )
            pocket_status_lbl.grid(row=2, column=0, columnspan=2, sticky="w", padx=14, pady=(0, 8))
            self._widgets["pocket_status_lbl"] = pocket_status_lbl

            pocket_dl_btn = ctk.CTkButton(
                weights_card,
                text="Download Pocket TTS (~228 MB)",
                image=icons.get_icon("download", 15, "on_accent"),
                compound="left",
                width=246,
                height=34,
                corner_radius=8,
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
                text_color="#ffffff",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                command=self._handle_download_pocket,
            )
            pocket_dl_btn.grid(row=2, column=2, sticky="e", padx=14, pady=(0, 8))
            self._widgets["on_download_pocket"] = pocket_dl_btn
            ToolTip(
                pocket_dl_btn,
                "Downloads Kyutai Pocket TTS English ONNX (~228 MB) into ~/.ollama_gui/voice_models/.",
            )

            pocket_progress = ctk.CTkProgressBar(
                weights_card,
                height=8,
                progress_color=theme.GREEN,
            )
            pocket_progress.set(0.0)
            self._widgets["pocket_progress"] = pocket_progress

    def _handle_download_pocket(self) -> None:
        cb = self._callbacks.get("on_download_pocket")
        if cb is None:
            return
        dl_btn = self._widgets.get("on_download_pocket")
        status_lbl = self._widgets.get("pocket_status_lbl")
        progress_bar = self._widgets.get("pocket_progress")

        if dl_btn is not None and dl_btn.winfo_exists():
            dl_btn.configure(state="disabled", text="Downloading...")
        if progress_bar is not None and progress_bar.winfo_exists():
            progress_bar.set(0.0)
            progress_bar.grid(row=3, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))

        def _on_progress(fname: str, done: int, total: int) -> None:
            pct = (done / total) if total > 0 else 0.0
            mb_done = done / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            msg = f"Downloading {fname}: {mb_done:.1f} / {mb_tot:.1f} MB" if total > 0 else f"Downloading {fname}: {mb_done:.1f} MB"

            def _ui() -> None:
                if self._closing or not self.winfo_exists():
                    return
                if status_lbl is not None and status_lbl.winfo_exists():
                    status_lbl.configure(text=msg, text_color=theme.TEXT)
                if progress_bar is not None and progress_bar.winfo_exists():
                    progress_bar.set(pct)

            try:
                self.after(0, _ui)
            except Exception:
                pass

        def _on_done(ok: bool, err: str = "") -> None:
            def _ui() -> None:
                if self._closing or not self.winfo_exists():
                    return
                if progress_bar is not None and progress_bar.winfo_exists():
                    progress_bar.grid_forget()
                if ok:
                    if status_lbl is not None and status_lbl.winfo_exists():
                        status_lbl.configure(
                            text="✓ Pocket TTS ready (~228 MB)",
                            text_color=theme.GREEN,
                        )
                    if dl_btn is not None and dl_btn.winfo_exists():
                        dl_btn.configure(state="disabled", text="Downloaded")
                else:
                    if status_lbl is not None and status_lbl.winfo_exists():
                        status_lbl.configure(
                            text=f"Download failed: {err or 'unknown error'}",
                            text_color=theme.RED,
                        )
                    if dl_btn is not None and dl_btn.winfo_exists():
                        dl_btn.configure(state="normal", text="Retry Pocket TTS")

            try:
                self.after(0, _ui)
            except Exception:
                pass

        try:
            sig = inspect.signature(cb)
            params = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_varkw or len(params) >= 2:
                cb(_on_progress, _on_done)
            elif len(params) == 1:
                cb(_on_progress)
            else:
                cb()
        except (TypeError, ValueError):
            cb()

    def _add_action_row(
        self,
        card: ctk.CTkFrame,
        row: int,
        button_text: str,
        description: str,
        callback_key: str,
        danger: bool = False,
        icon_name: str | None = None,
    ) -> ctk.CTkButton:
        ctk.CTkLabel(
            card,
            text=description,
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            wraplength=350,
            justify="left",
            anchor="w",
        ).grid(row=row, column=0, columnspan=2, sticky="w", padx=(14, 10), pady=6)

        fg = theme.RED_BTN if danger else theme.CARD_BG
        hover = theme.RED_BTN_HOVER if danger else theme.SURFACE_HOVER
        txt_col = "#ffffff" if danger else theme.TEXT
        btn_img = (
            icons.get_icon(icon_name, 15, "on_accent" if danger else "default")
            if icon_name
            else None
        )

        btn = ctk.CTkButton(
            card,
            text=button_text,
            image=btn_img,
            compound="left",
            width=200,
            height=32,
            corner_radius=8,
            fg_color=fg,
            hover_color=hover,
            border_color=theme.BORDER if not danger else theme.RED_BTN,
            border_width=1 if not danger else 0,
            text_color=txt_col,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda k=callback_key: self._invoke_action_and_close(k),
        )
        btn.grid(row=row, column=2, sticky="e", padx=14, pady=6)
        self._widgets[callback_key] = btn
        return btn
