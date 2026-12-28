"""Brainstorm view — Codex-style local voice conversation with CPU Whisper STT + streaming Kokoro TTS."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import ChatMessage, ServerStatus
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.voice_engine import (
    BRAINSTORM_SYSTEM_PROMPT,
    KOKORO_VOICES,
    WHISPER_MODELS,
    SentenceSplitter,
    VoiceEngine,
    load_project_context,
)
from ollama_gui.utils import config, theme
from ollama_gui.utils.formatting import format_ctx_short
from ollama_gui.utils.hotkeys import GlobalHotkeyManager
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.tooltip import ToolTip

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class BrainstormView(ctk.CTkFrame):
    """Real-time spoken brainstorming studio with project context & global hotkey."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    AMBER = theme.AMBER
    RED = theme.RED

    EFFORT_VALUES = ["Off", "Auto", "Low", "Medium", "High"]
    SPEED_VALUES = ["0.9x", "1.0x", "1.1x", "1.2x", "1.3x", "1.4x"]
    HOTKEY_VALUES = ["Ctrl+Alt+Space", "Ctrl+Shift+Space", "Alt+F9", "Ctrl+Alt+B", "Disabled"]

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._voice = VoiceEngine()
        self._hotkey = GlobalHotkeyManager()
        self._splitter = SentenceSplitter()

        self._generating = False
        self._transcribing = False
        self._downloading_models = False
        self._stop_event = threading.Event()
        self._first_token_at: float | None = None
        self._turn_t0: float = 0.0
        self._last_stt_sec: float = 0.0
        self._last_meta: dict[str, Any] | None = None
        self._in_thinking_block = False
        self._pending_code_buf = ""

        self._messages: list[ChatMessage] = []
        self._display_to_model: dict[str, str] = {}
        self._model_to_display: dict[str, str] = {}
        self._input_dev_map: dict[str, int | None] = {"System Default": None}
        self._output_dev_map: dict[str, int | None] = {"System Default": None}

        self._project_dir: str = str(config.get("brainstorm_project_dir") or "")
        self._extra_files: list[str] = []
        self._project_context_md: str = ""
        self._project_labels: list[str] = []

        self._deps_ok, self._missing_deps = self._voice.check_dependencies()
        self._build()
        self.apply_theme_tags()
        self._restore_project_context()
        self._refresh_audio_devices()
        self._update_setup_banner()
        self._register_hotkey()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    @property
    def _client(self) -> OllamaClient:
        return self._app.client

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # Row 0: Top Bar
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 6))
        top.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(
            top,
            text="🎙️ Brainstorm",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w")

        self._model_var = ctk.StringVar(value="Select a model...")
        self._model_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._model_var,
            values=["Loading..."],
            width=230,
            height=34,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=12),
            command=self._on_model_changed,
        )
        self._model_dropdown.grid(row=0, column=1, padx=(12, 6), sticky="w")

        saved_eff = str(config.get("brainstorm_effort") or "Off")
        if saved_eff not in self.EFFORT_VALUES:
            saved_eff = "Off"
        self._effort_var = ctk.StringVar(value=saved_eff)
        eff_menu = ctk.CTkOptionMenu(
            top,
            variable=self._effort_var,
            values=self.EFFORT_VALUES,
            width=82,
            height=34,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=lambda v: config.save({"brainstorm_effort": v}),
        )
        eff_menu.grid(row=0, column=2, padx=(0, 8), sticky="w")
        ToolTip(eff_menu, "Reasoning / thinking effort (Off is fastest for spoken replies)")

        self._active_ctx_badge = ctk.CTkLabel(
            top,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.BLUE,
            anchor="w",
        )
        self._active_ctx_badge.grid(row=0, column=3, padx=4, sticky="w")

        actions = ctk.CTkFrame(top, fg_color="transparent")
        actions.grid(row=0, column=4, sticky="e")

        self._copy_btn = ctk.CTkButton(
            actions,
            text="📋 Copy Notes",
            width=102,
            height=30,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._copy_notes,
        )
        self._copy_btn.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            actions,
            text="💾 Export .md",
            width=96,
            height=30,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._export_notes,
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            actions,
            text="🗑 Clear",
            width=70,
            height=30,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._clear_session,
        ).pack(side="left")

        # Row 1: Project Context Bar
        ctx_bar = ctk.CTkFrame(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        ctx_bar.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 6))
        ctx_bar.grid_columnconfigure(3, weight=1)

        ctk.CTkButton(
            ctx_bar,
            text="📁 Attach Project Folder",
            width=155,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._attach_folder,
        ).grid(row=0, column=0, padx=(10, 6), pady=7)

        ctk.CTkButton(
            ctx_bar,
            text="📄 Add File",
            width=84,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._add_context_file,
        ).grid(row=0, column=1, padx=(0, 6), pady=7)

        self._clear_ctx_btn = ctk.CTkButton(
            ctx_bar,
            text="✕ Clear",
            width=66,
            height=28,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=ctk.CTkFont(size=11),
            command=self._clear_context,
        )
        self._clear_ctx_btn.grid(row=0, column=2, padx=(0, 8), pady=7)

        self._ctx_status_lbl = ctk.CTkLabel(
            ctx_bar,
            text="No project context attached",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._ctx_status_lbl.grid(row=0, column=3, padx=(0, 12), pady=7, sticky="ew")

        # Row 2: Voice Controls & Setup Card
        voice_card = ctk.CTkFrame(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        voice_card.grid(row=2, column=0, sticky="ew", padx=24, pady=(0, 6))
        voice_card.grid_columnconfigure(0, weight=1)

        # Optional Setup Banner (hidden once Kokoro weights exist)
        self._setup_banner = ctk.CTkFrame(voice_card, fg_color=theme.SURFACE, corner_radius=8)
        self._setup_lbl = ctk.CTkLabel(
            self._setup_banner,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            anchor="w",
        )
        self._setup_lbl.pack(side="left", padx=12, pady=6)

        self._setup_btn = ctk.CTkButton(
            self._setup_banner,
            text="⬇ Setup Voice Models (~340 MB)",
            width=215,
            height=28,
            corner_radius=6,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._download_voice_models,
        )
        self._setup_btn.pack(side="right", padx=10, pady=6)

        self._setup_progress = ctk.CTkProgressBar(self._setup_banner, width=140, height=8, progress_color=self.GREEN)
        self._setup_progress.set(0)

        # Main action row
        main_row = ctk.CTkFrame(voice_card, fg_color="transparent")
        main_row.grid(row=1, column=0, sticky="ew", padx=12, pady=(10, 6))
        main_row.grid_columnconfigure(4, weight=1)

        self._talk_btn = ctk.CTkButton(
            main_row,
            text="🎙 Start Talking",
            width=155,
            height=38,
            corner_radius=8,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_talk_clicked,
        )
        self._talk_btn.grid(row=0, column=0, padx=(0, 12))

        self._hands_free_var = ctk.BooleanVar(value=False)
        self._hf_switch = ctk.CTkSwitch(
            main_row,
            text="Hands-Free (Auto-VAD)",
            variable=self._hands_free_var,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            progress_color=self.GREEN,
            command=self._on_hands_free_toggled,
        )
        self._hf_switch.grid(row=0, column=1, padx=(0, 12))

        self._speak_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            main_row,
            text="Speak Replies",
            variable=self._speak_var,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            progress_color=self.BLUE,
            command=lambda: not self._speak_var.get() and self._voice.stop_speaking(),
        ).grid(row=0, column=2, padx=(0, 12))

        self._state_pill = ctk.CTkLabel(
            main_row,
            text="● Idle",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.TEXT_DIM,
            fg_color=theme.SURFACE,
            corner_radius=6,
            width=116,
            height=26,
        )
        self._state_pill.grid(row=0, column=3, padx=(0, 10))

        level_wrap = ctk.CTkFrame(main_row, fg_color="transparent")
        level_wrap.grid(row=0, column=4, sticky="ew")
        level_wrap.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            level_wrap,
            text="Mic",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
        ).grid(row=0, column=0, padx=(0, 6))
        self._level_bar = ctk.CTkProgressBar(
            level_wrap,
            height=10,
            corner_radius=5,
            fg_color=theme.SURFACE,
            progress_color=self.GREEN,
        )
        self._level_bar.set(0.0)
        self._level_bar.grid(row=0, column=1, sticky="ew")

        # Compact settings row
        cfg_row = ctk.CTkFrame(voice_card, fg_color="transparent")
        cfg_row.grid(row=2, column=0, sticky="ew", padx=12, pady=(2, 10))

        self._mic_var = ctk.StringVar(value="System Default")
        self._mic_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._mic_var,
            values=["System Default"],
            width=145,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_mic_changed,
        )
        self._mic_menu.pack(side="left", padx=(0, 5))
        ToolTip(self._mic_menu, "Microphone input device")

        self._spk_var = ctk.StringVar(value="System Default")
        self._spk_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._spk_var,
            values=["System Default"],
            width=145,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_output_device": v}),
        )
        self._spk_menu.pack(side="left", padx=(0, 5))
        ToolTip(self._spk_menu, "Speaker output device")

        saved_voice = str(config.get("brainstorm_kokoro_voice") or "af_heart")
        if saved_voice not in KOKORO_VOICES:
            saved_voice = "af_heart"
        self._voice_var = ctk.StringVar(value=saved_voice)
        voice_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._voice_var,
            values=KOKORO_VOICES,
            width=96,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_kokoro_voice": v}),
        )
        voice_menu.pack(side="left", padx=(0, 5))
        ToolTip(voice_menu, "Kokoro CPU TTS voice")

        saved_speed = float(config.get("brainstorm_speed") or 1.1)
        speed_label = f"{saved_speed:.1f}x"
        if speed_label not in self.SPEED_VALUES:
            speed_label = "1.1x"
        self._speed_var = ctk.StringVar(value=speed_label)
        speed_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._speed_var,
            values=self.SPEED_VALUES,
            width=64,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_speed_changed,
        )
        speed_menu.pack(side="left", padx=(0, 5))
        ToolTip(speed_menu, "Speech speed")

        saved_stt = str(config.get("brainstorm_whisper_model") or "small.en")
        if saved_stt not in WHISPER_MODELS:
            saved_stt = "small.en"
        self._whisper_var = ctk.StringVar(value=saved_stt)
        stt_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._whisper_var,
            values=WHISPER_MODELS,
            width=102,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_whisper_model": v}),
        )
        stt_menu.pack(side="left", padx=(0, 5))
        ToolTip(stt_menu, "Whisper CPU INT8 STT model (downloads automatically on first use)")

        saved_hk = str(config.get("brainstorm_hotkey") or "Ctrl+Alt+Space")
        if saved_hk not in self.HOTKEY_VALUES:
            saved_hk = "Ctrl+Alt+Space"
        self._hotkey_var = ctk.StringVar(value=saved_hk)
        hk_menu = ctk.CTkOptionMenu(
            cfg_row,
            variable=self._hotkey_var,
            values=self.HOTKEY_VALUES,
            width=118,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_hotkey_changed,
        )
        hk_menu.pack(side="left", padx=(0, 5))
        ToolTip(hk_menu, "Global hotkey (works while coding in VSCode / Godot)")

        self._hk_status_lbl = ctk.CTkLabel(
            cfg_row,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
        )
        self._hk_status_lbl.pack(side="left", padx=(0, 8))

        vad_lbl = ctk.CTkLabel(cfg_row, text="VAD", font=ctk.CTkFont(size=10), text_color=self.TEXT_DIM)
        vad_lbl.pack(side="right", padx=(0, 2))
        self._vad_slider = ctk.CTkSlider(
            cfg_row,
            from_=0.006,
            to=0.08,
            number_of_steps=37,
            width=76,
            height=14,
            command=lambda v: config.save({"brainstorm_vad_threshold": round(float(v), 4)}),
        )
        self._vad_slider.set(float(config.get("brainstorm_vad_threshold") or 0.02))
        self._vad_slider.pack(side="right", padx=(0, 4))
        ToolTip(self._vad_slider, "Hands-free voice sensitivity (left = more sensitive, right = ignores background noise)")

        # Row 3: Transcript Box
        self._transcript = ctk.CTkTextbox(
            self,
            fg_color=self.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=13),
            wrap="word",
            state="disabled",
        )
        self._transcript.grid(row=3, column=0, sticky="nsew", padx=24, pady=(0, 8))
        self._append_text(
            "Ready to brainstorm! Attach a project folder for codebase context, then press Start Talking "
            "or your global hotkey (Ctrl+Alt+Space) from VSCode/Godot.\n\n",
            "dim",
        )

        # Row 4: Hybrid Text Input
        input_row = ctk.CTkFrame(self, fg_color="transparent")
        input_row.grid(row=4, column=0, sticky="ew", padx=24, pady=(0, 14))
        input_row.grid_columnconfigure(0, weight=1)

        self._input_box = ctk.CTkTextbox(
            input_row,
            height=54,
            corner_radius=8,
            fg_color=self.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=12),
            wrap="word",
        )
        self._input_box.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._input_box.bind("<Return>", self._on_enter_pressed)

        self._send_btn = ctk.CTkButton(
            input_row,
            text="Send ➤",
            width=92,
            height=54,
            corner_radius=8,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._send_text_input,
        )
        self._send_btn.grid(row=0, column=1)

    def apply_theme_tags(self) -> None:
        tb = self._transcript._textbox
        dark = ctk.get_appearance_mode().lower() == "dark"
        tb.tag_configure("user", foreground="#60a5fa" if dark else "#1d4ed8", font=("Segoe UI", 12, "bold"))
        tb.tag_configure("assistant", foreground="#34d399" if dark else "#047857", font=("Segoe UI", 12, "bold"))
        tb.tag_configure("thinking", foreground="#94a3b8" if dark else "#64748b", font=("Segoe UI", 11, "italic"))
        tb.tag_configure("dim", foreground="#94a3b8" if dark else "#64748b", font=("Segoe UI", 10))
        tb.tag_configure("error", foreground="#f87171" if dark else "#dc2626", font=("Segoe UI", 11, "bold"))
        tb.tag_configure(
            "code",
            foreground="#e2e8f0" if dark else "#0f172a",
            background="#1e293b" if dark else "#e2e8f0",
            font=("Consolas", 11),
        )

    # ------------------------------------------------------------------
    # Setup / Devices / Hotkey
    # ------------------------------------------------------------------

    def _update_setup_banner(self) -> None:
        if not self._deps_ok:
            missing = ", ".join(self._missing_deps)
            self._setup_lbl.configure(text=f"⚠ Optional voice packages missing: {missing}")
            self._setup_btn.configure(state="disabled", text="Install voice extras")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))
            return

        if self._voice.is_kokoro_ready():
            self._setup_banner.grid_forget()
        else:
            self._setup_lbl.configure(
                text="Kokoro CPU TTS voice pack not downloaded yet (Whisper downloads automatically on first use)."
            )
            self._setup_btn.configure(state="normal", text="⬇ Setup Voice Models (~340 MB)")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))

    def _download_voice_models(self) -> None:
        if self._downloading_models or not self._deps_ok:
            return
        self._downloading_models = True
        self._setup_btn.configure(state="disabled", text="Downloading...")
        self._setup_progress.pack(side="right", padx=(0, 8), pady=6)
        self._setup_progress.set(0)

        def _prog(fname: str, done: int, total: int) -> None:
            pct = (done / total) if total > 0 else 0.0
            mb_done = done / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            txt = f"Downloading {fname}: {mb_done:.1f} / {mb_tot:.1f} MB"
            if self.winfo_exists():
                self.after(0, lambda: self.winfo_exists() and (self._setup_lbl.configure(text=txt), self._setup_progress.set(pct)))

        def _work():
            self._voice.download_kokoro(progress_cb=_prog)
            return True

        def _done(_):
            self._downloading_models = False
            if self.winfo_exists():
                self.after(0, lambda: (self._setup_progress.pack_forget(), self._update_setup_banner()))

        def _err(exc):
            self._downloading_models = False
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(
                    0,
                    lambda msg=err_msg: (
                        self._setup_progress.pack_forget(),
                        self._setup_lbl.configure(text=f"❌ Download failed: {msg}"),
                        self._setup_btn.configure(state="normal", text="Retry Download"),
                    ),
                )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _refresh_audio_devices(self) -> None:
        inputs, outputs = self._voice.list_audio_devices()
        self._input_dev_map = {label: idx for idx, label in inputs}
        self._output_dev_map = {label: idx for idx, label in outputs}

        in_labels = [label for _, label in inputs]
        out_labels = [label for _, label in outputs]
        self._mic_menu.configure(values=in_labels)
        self._spk_menu.configure(values=out_labels)

        saved_in = str(config.get("brainstorm_input_device") or "System Default")
        saved_out = str(config.get("brainstorm_output_device") or "System Default")
        self._mic_var.set(saved_in if saved_in in self._input_dev_map else "System Default")
        self._spk_var.set(saved_out if saved_out in self._output_dev_map else "System Default")

    def _on_mic_changed(self, value: str) -> None:
        config.save({"brainstorm_input_device": value})
        if self._hands_free_var.get():
            self._stop_hands_free()
            self._start_hands_free()

    def _on_speed_changed(self, value: str) -> None:
        try:
            speed = float(value.rstrip("x"))
        except ValueError:
            speed = 1.1
        config.save({"brainstorm_speed": speed})

    def _on_hotkey_changed(self, value: str) -> None:
        config.save({"brainstorm_hotkey": value})
        self._register_hotkey()

    def _register_hotkey(self) -> None:
        spec = self._hotkey_var.get()
        ok, msg = self._hotkey.start(spec, self._on_global_hotkey)
        if ok:
            self._hk_status_lbl.configure(text=f"● {spec}", text_color=self.GREEN)
        else:
            self._hk_status_lbl.configure(text=msg if spec != "Disabled" else "", text_color=self.TEXT_DIM)

    def _on_global_hotkey(self) -> None:
        if self.winfo_exists():
            self.after(0, self._handle_hotkey_on_ui)

    def _handle_hotkey_on_ui(self) -> None:
        if not self.winfo_exists():
            return
        if self._generating or self._voice.is_speaking:
            self._interrupt_all()
            self._start_ptt_recording()
        elif self._voice.is_recording:
            self._stop_ptt_and_send()
        elif not self._transcribing:
            self._start_ptt_recording()

    # ------------------------------------------------------------------
    # Model Selection & Status Updates
    # ------------------------------------------------------------------

    def refresh_models(self) -> None:
        def _fetch():
            return self._manager.refresh_models()

        def _done(models):
            if self.winfo_exists():
                self.after(0, lambda: self._populate_models(models))

        run_in_thread(_fetch, on_success=_done)

    def _populate_models(self, models) -> None:
        if not models:
            self._model_dropdown.configure(values=["No models"])
            self._model_var.set("No models")
            return

        current_model = self._display_to_model.get(self._model_var.get(), "")
        saved_model = str(config.get("brainstorm_model") or "")

        self._display_to_model.clear()
        self._model_to_display.clear()
        display_list: list[str] = []
        running_pick = ""
        gemma_pick = ""
        fav_pick = ""

        for m in models:
            label = f"{m.nickname} ({m.name.split('/')[-1].split(':')[0]})" if m.nickname else m.name
            if label in self._display_to_model:
                label = m.name
            self._display_to_model[label] = m.name
            self._model_to_display[m.name] = label
            display_list.append(label)
            if m.is_running and not running_pick:
                running_pick = m.name
            if "gemma-4" in m.name.lower() and not gemma_pick:
                gemma_pick = m.name
            if getattr(m, "is_favorite", False) and not fav_pick:
                fav_pick = m.name

        self._model_dropdown.configure(values=display_list)

        chosen = ""
        for candidate in (current_model, saved_model, running_pick, gemma_pick, fav_pick, models[0].name):
            if candidate and candidate in self._model_to_display:
                chosen = candidate
                break
        if chosen:
            self._model_var.set(self._model_to_display[chosen])

        last_status = getattr(self._app.monitor, "last_status", None)
        if last_status:
            self.on_status_update(last_status)

    def _on_model_changed(self, display_val: str) -> None:
        model_name = self._display_to_model.get(display_val, "")
        if model_name:
            config.save({"brainstorm_model": model_name})
        last_status = getattr(self._app.monitor, "last_status", None)
        if last_status:
            self.on_status_update(last_status)

    def on_status_update(self, status: ServerStatus) -> None:
        model_name = self._display_to_model.get(self._model_var.get(), "")
        if not model_name or not status.is_online:
            self._active_ctx_badge.configure(text="")
            return
        running = next((m for m in status.running_models if m.name == model_name), None)
        if running and running.active_context_length:
            ctx_k = format_ctx_short(running.active_context_length)
            self._active_ctx_badge.configure(text=f"⚡ {ctx_k} ctx", text_color=self.GREEN)
        elif running:
            self._active_ctx_badge.configure(text="⚡ Loaded", text_color=self.GREEN)
        else:
            self._active_ctx_badge.configure(text="Cold (loads on send)", text_color=self.TEXT_DIM)

    # ------------------------------------------------------------------
    # Project Context Controls
    # ------------------------------------------------------------------

    def _restore_project_context(self) -> None:
        if self._project_dir and Path(self._project_dir).is_dir():
            self._reload_context()
        else:
            self._project_dir = ""
            self._update_context_label()

    def _attach_folder(self) -> None:
        chosen = filedialog.askdirectory(title="Select Project Folder for Brainstorm Context")
        if not chosen:
            return
        self._project_dir = chosen
        config.save({"brainstorm_project_dir": chosen})
        self._reload_context()

    def _add_context_file(self) -> None:
        chosen = filedialog.askopenfilename(title="Attach Additional Context File")
        if not chosen:
            return
        if chosen not in self._extra_files:
            self._extra_files.append(chosen)
        self._reload_context()

    def _clear_context(self) -> None:
        self._project_dir = ""
        self._extra_files = []
        self._project_context_md = ""
        self._project_labels = []
        config.save({"brainstorm_project_dir": ""})
        self._update_context_label()

    def _reload_context(self) -> None:
        ctx_md, labels = load_project_context(self._project_dir, self._extra_files)
        self._project_context_md = ctx_md
        self._project_labels = labels
        self._update_context_label()

    def _update_context_label(self) -> None:
        if not self._project_labels:
            self._ctx_status_lbl.configure(text="No project context attached", text_color=self.TEXT_DIM)
            return
        k_chars = len(self._project_context_md) / 1000.0
        summary = ", ".join(self._project_labels[:5])
        if len(self._project_labels) > 5:
            summary += f" (+{len(self._project_labels) - 5} more)"
        self._ctx_status_lbl.configure(
            text=f"Loaded: {summary}  ·  {k_chars:.1f}k chars",
            text_color=self.GREEN,
        )

    # ------------------------------------------------------------------
    # Voice Recording & Hands-Free Controls
    # ------------------------------------------------------------------

    def _set_state_ui(self, label: str, color: str) -> None:
        if not self.winfo_exists():
            return
        self._state_pill.configure(text=f"● {label}", text_color=color)
        if self._generating or self._voice.is_speaking:
            self._talk_btn.configure(text="⏹ Interrupt", fg_color=self.RED, hover_color=theme.RED_HOVER)
        elif self._voice.is_recording:
            self._talk_btn.configure(text="⏹ Stop & Send", fg_color=self.AMBER, hover_color="#d97706")
        elif self._transcribing:
            self._talk_btn.configure(text="Transcribing...", fg_color=theme.SURFACE, hover_color=theme.SURFACE_HOVER)
        else:
            self._talk_btn.configure(text="🎙 Start Talking", fg_color=self.BLUE, hover_color=theme.BLUE_HOVER)

    def _on_level(self, level: float) -> None:
        if self.winfo_exists():
            self.after(0, lambda: self.winfo_exists() and self._level_bar.set(level))

    def _on_talk_clicked(self) -> None:
        if not self._deps_ok:
            self._append_text("❌ Voice dependencies missing. Install with: pip install sounddevice numpy faster-whisper kokoro-onnx\n", "error")
            return
        if self._generating or self._voice.is_speaking:
            self._interrupt_all()
            return
        if self._transcribing:
            return
        if self._voice.is_recording:
            self._stop_ptt_and_send()
        else:
            self._start_ptt_recording()

    def _start_ptt_recording(self) -> None:
        if not self._deps_ok or self._voice.is_recording:
            return
        dev_idx = self._input_dev_map.get(self._mic_var.get())
        try:
            self._voice.set_busy(True)
            self._voice.start_recording(device_index=dev_idx, on_level=self._on_level)
            self._set_state_ui("Listening...", self.AMBER)
        except Exception as exc:
            self._voice.set_busy(False)
            self._append_text(f"❌ Mic error: {exc}\n", "error")
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _stop_ptt_and_send(self) -> None:
        if not self._voice.is_recording:
            return
        stt_model = self._whisper_var.get()
        self._transcribing = True
        self._set_state_ui("Transcribing...", self.BLUE)
        self._level_bar.set(0.0)

        def _work():
            return self._voice.stop_recording_and_transcribe(model_size=stt_model)

        def _done(res):
            text, elapsed = res
            if self.winfo_exists():
                self.after(0, lambda: self._on_transcript_ready(text, elapsed))

        def _err(exc):
            self._transcribing = False
            self._voice.set_busy(False)
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(0, lambda msg=err_msg: (self._append_text(f"❌ STT error: {msg}\n", "error"), self._set_state_ui("Idle", self.TEXT_DIM)))

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _on_hands_free_toggled(self) -> None:
        if not self._deps_ok:
            self._hands_free_var.set(False)
            return
        if self._hands_free_var.get():
            self._start_hands_free()
        else:
            self._stop_hands_free()

    def _start_hands_free(self) -> None:
        dev_idx = self._input_dev_map.get(self._mic_var.get())
        try:
            self._voice.set_busy(self._generating or self._transcribing or self._voice.is_speaking)
            self._voice.start_hands_free(
                device_index=dev_idx,
                threshold_getter=lambda: float(self._vad_slider.get()),
                silence_getter=lambda: float(config.get("brainstorm_silence_sec") or 1.2),
                on_level=self._on_level,
                on_speech_start=lambda: self.winfo_exists() and self.after(0, lambda: self._set_state_ui("Listening...", self.AMBER)),
                on_utterance_audio=self._on_hands_free_utterance,
            )
            self._set_state_ui("Listening (VAD)", self.GREEN)
        except Exception as exc:
            self._hands_free_var.set(False)
            self._append_text(f"❌ Hands-free mic error: {exc}\n", "error")
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _stop_hands_free(self) -> None:
        self._voice.stop_hands_free()
        self._level_bar.set(0.0)
        if not self._generating and not self._transcribing and not self._voice.is_speaking:
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _on_hands_free_utterance(self, audio_np: Any) -> None:
        if self._generating or self._transcribing or self._voice.is_speaking:
            return
        self._voice.set_busy(True)
        self._transcribing = True
        if self.winfo_exists():
            self.after(0, lambda: self._set_state_ui("Transcribing...", self.BLUE))
        try:
            text, elapsed = self._voice.transcribe_audio(audio_np, model_size=self._whisper_var.get())
        except Exception as exc:
            self._transcribing = False
            self._voice.set_busy(False)
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(0, lambda msg=err_msg: (self._append_text(f"❌ STT error: {msg}\n", "error"), self._set_state_ui("Idle", self.TEXT_DIM)))
            return
        if self.winfo_exists():
            self.after(0, lambda: self._on_transcript_ready(text, elapsed))

    def _on_transcript_ready(self, text: str, elapsed: float) -> None:
        self._transcribing = False
        clean = (text or "").strip()
        if not clean:
            self._voice.set_busy(False)
            if self._hands_free_var.get():
                self._set_state_ui("Listening (VAD)", self.GREEN)
            else:
                self._set_state_ui("Idle", self.TEXT_DIM)
            return
        self._last_stt_sec = elapsed
        self._start_turn(clean)

    # ------------------------------------------------------------------
    # LLM Streaming + Sentence-by-Sentence Kokoro TTS
    # ------------------------------------------------------------------

    def _on_enter_pressed(self, event):
        if event.state & 0x0001:  # Shift+Enter inserts newline
            return None
        self._send_text_input()
        return "break"

    def _send_text_input(self) -> None:
        text = self._input_box.get("1.0", "end").strip()
        if not text:
            return
        if self._generating or self._voice.is_speaking:
            self._interrupt_all()
        self._input_box.delete("1.0", "end")
        self._last_stt_sec = 0.0
        self._start_turn(text)

    def _resolve_think_param(self) -> str | bool | None:
        eff = self._effort_var.get()
        if eff == "Auto":
            return None
        if eff == "Off":
            return False
        return eff.lower()

    def _build_api_messages(self, user_text: str) -> list[dict[str, str]]:
        sys_parts = [BRAINSTORM_SYSTEM_PROMPT]
        if self._project_context_md:
            sys_parts.append(f"\nAttached Project Context:\n\n{self._project_context_md}")
        msgs: list[dict[str, str]] = [{"role": "system", "content": "\n".join(sys_parts)}]
        for m in self._messages:
            msgs.append({"role": m.role, "content": m.content})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def _start_turn(self, user_text: str) -> None:
        model = self._display_to_model.get(self._model_var.get(), "")
        if not model:
            self._append_text("⚠ Select an Ollama model first.\n", "error")
            self._voice.set_busy(False)
            return

        self._stop_event.clear()
        self._splitter.reset()
        self._generating = True
        self._voice.set_busy(True)
        self._first_token_at = None
        self._turn_t0 = time.perf_counter()
        self._last_meta = None
        self._in_thinking_block = False

        self._append_text("You\n", "user")
        self._append_text(f"{user_text}\n\n")
        nick = self._model_var.get()
        self._append_text(f"{nick}\n", "assistant")
        self._set_state_ui("Thinking...", self.BLUE)

        speak_enabled = bool(self._speak_var.get() and self._deps_ok and self._voice.is_kokoro_ready())
        if speak_enabled:
            try:
                speed = float(self._speed_var.get().rstrip("x"))
            except ValueError:
                speed = 1.1
            self._voice.begin_speech_session(
                voice=self._voice_var.get(),
                speed=speed,
                output_device_index=self._output_dev_map.get(self._spk_var.get()),
                on_speaking_change=self._on_speaking_changed,
            )

        api_messages = self._build_api_messages(user_text)
        saved_cfg = config.get_model_config(model)
        options: dict[str, Any] = {}
        if saved_cfg.get("num_ctx"):
            options["num_ctx"] = int(saved_cfg["num_ctx"])
        for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty"):
            if k in saved_cfg:
                options[k] = saved_cfg[k]

        think_val = self._resolve_think_param()
        keep_alive = saved_cfg.get("keep_alive")

        def _on_chunk(content: str, thinking: str, meta: dict[str, Any] | None) -> None:
            if meta:
                self._last_meta = meta
            if self._first_token_at is None and (content or thinking):
                self._first_token_at = time.perf_counter()
            if content and speak_enabled and not self._stop_event.is_set():
                for sent in self._splitter.feed(content):
                    self._voice.enqueue_sentence(sent)
            if (content or thinking) and self.winfo_exists():
                self.after(0, lambda c=content, t=thinking: self._append_stream_chunk(c, t))

        def _work():
            config.record_model_used(model, min_interval_seconds=30)
            return self._client.chat(
                model=model,
                messages=api_messages,
                options=options or None,
                think=think_val,
                keep_alive=keep_alive,
                callback=_on_chunk,
                stop_event=self._stop_event,
            )

        def _done(result: dict[str, Any]):
            if speak_enabled and not result.get("aborted") and not self._stop_event.is_set():
                for sent in self._splitter.flush():
                    self._voice.enqueue_sentence(sent)
                self._voice.finish_speech_session()
            elif speak_enabled:
                self._voice.stop_speaking()
            if self.winfo_exists():
                self.after(0, lambda: self._finish_turn(user_text, result, speak_enabled))

        def _err(exc):
            if speak_enabled:
                self._voice.stop_speaking()
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(0, lambda msg=err_msg: self._turn_error(msg))

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _append_stream_chunk(self, content: str, thinking: str) -> None:
        if not self.winfo_exists():
            return
        if thinking:
            if not self._in_thinking_block:
                self._in_thinking_block = True
                self._append_text("💭 ", "thinking")
            self._append_text(thinking, "thinking")
        if content:
            if self._in_thinking_block:
                self._in_thinking_block = False
                self._append_text("\n")
            self._append_text(content)

    def _finish_turn(self, user_text: str, result: dict[str, Any], speak_enabled: bool) -> None:
        self._generating = False
        self._append_text("\n")
        content = result.get("content", "")
        thinking = result.get("thinking", "")
        aborted = bool(result.get("aborted", False))

        if content or thinking:
            self._messages.append(ChatMessage(role="user", content=user_text))
            self._messages.append(
                ChatMessage(role="assistant", content=content, thinking=thinking, meta=self._last_meta)
            )

        if aborted:
            self._append_text("⏹ Interrupted.\n\n", "dim")
        else:
            meta = result.get("meta") or self._last_meta or {}
            eval_tokens = meta.get("eval_count", 0)
            eval_dur = meta.get("eval_duration", 0)
            tps = (eval_tokens / (eval_dur / 1e9)) if eval_dur > 0 else 0.0
            ttft = (self._first_token_at - self._turn_t0) if self._first_token_at else 0.0
            parts = []
            if self._last_stt_sec > 0:
                parts.append(f"STT {self._last_stt_sec:.2f}s")
            parts.append(f"TTFT {ttft:.2f}s")
            if tps > 0:
                parts.append(f"{tps:.1f} tok/s")
            if eval_tokens:
                parts.append(f"{eval_tokens} out")
            self._append_text(f"📊 {' · '.join(parts)}\n\n", "dim")

        if not speak_enabled or not self._voice.is_speaking:
            self._voice.set_busy(False)
            if self._hands_free_var.get():
                self._set_state_ui("Listening (VAD)", self.GREEN)
            else:
                self._set_state_ui("Idle", self.TEXT_DIM)

    def _turn_error(self, msg: str) -> None:
        self._generating = False
        self._voice.set_busy(False)
        self._append_text(f"\n❌ Error: {msg}\n\n", "error")
        if self._hands_free_var.get():
            self._set_state_ui("Listening (VAD)", self.GREEN)
        else:
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _on_speaking_changed(self, speaking: bool) -> None:
        def _apply() -> None:
            if not self.winfo_exists():
                return
            if speaking:
                self._voice.set_busy(True)
                self._set_state_ui("Speaking...", self.GREEN)
            elif not self._generating and not self._transcribing and not self._voice.is_recording:
                self._voice.set_busy(False)
                if self._hands_free_var.get():
                    self._set_state_ui("Listening (VAD)", self.GREEN)
                else:
                    self._set_state_ui("Idle", self.TEXT_DIM)

        if self.winfo_exists():
            self.after(0, _apply)

    def _interrupt_all(self) -> None:
        self._stop_event.set()
        self._voice.stop_speaking()
        self._generating = False
        self._voice.set_busy(False)
        self._set_state_ui("Idle", self.TEXT_DIM)

    # ------------------------------------------------------------------
    # Transcript & Notes Export
    # ------------------------------------------------------------------

    def _append_text(self, text: str, tag: str | None = None) -> None:
        self._transcript.configure(state="normal")
        if tag:
            self._transcript._textbox.insert("end", text, tag)
        else:
            self._transcript._textbox.insert("end", text)
        self._transcript._textbox.see("end")
        self._transcript.configure(state="disabled")

    def _build_notes_markdown(self) -> str:
        lines = ["# Brainstorm Notes", ""]
        if self._project_labels:
            lines.append(f"**Project Context:** {', '.join(self._project_labels)}")
            lines.append("")
        for msg in self._messages:
            role = "You" if msg.role == "user" else "Assistant"
            lines.append(f"## {role}")
            lines.append(msg.content.strip())
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _copy_notes(self) -> None:
        md = self._build_notes_markdown()
        self.clipboard_clear()
        self.clipboard_append(md)
        self._copy_btn.configure(text="✓ Copied!")
        self.after(1500, lambda: self.winfo_exists() and self._copy_btn.configure(text="📋 Copy Notes"))

    def _export_notes(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Brainstorm Notes",
            defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")],
            initialfile="brainstorm_notes.md",
        )
        if not path:
            return
        Path(path).write_text(self._build_notes_markdown(), encoding="utf-8")
        self._append_text(f"💾 Exported notes to {path}\n\n", "dim")

    def _clear_session(self) -> None:
        self._interrupt_all()
        self._messages.clear()
        self._transcript.configure(state="normal")
        self._transcript._textbox.delete("1.0", "end")
        self._transcript.configure(state="disabled")
        self._append_text("Session cleared. Ready for a new brainstorm!\n\n", "dim")

    def shutdown(self) -> None:
        """Cleanly stop hotkeys, microphone streams, and TTS playback."""
        self._stop_event.set()
        self._hotkey.stop()
        self._voice.shutdown()
