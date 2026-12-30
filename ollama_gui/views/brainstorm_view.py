"""Brainstorm view — Codex-style local voice studio with Projects, Threads, Files & CPU STT/TTS."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.models.data_models import ServerStatus
from ollama_gui.services.brainstorm_store import (
    BrainstormStore,
    BrainstormThread,
    ProjectEntry,
    build_context_from_project,
    default_pinned_files,
    discover_default_workspace_roots,
    list_project_files,
    list_projects,
)
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.voice_engine import (
    BRAINSTORM_SYSTEM_PROMPT,
    KOKORO_VOICES,
    WHISPER_MODELS,
    SentenceSplitter,
    VoiceEngine,
    get_voice_logger,
)
from ollama_gui.utils import config, theme
from ollama_gui.utils.formatting import format_ctx_short, format_relative_time, truncate
from ollama_gui.utils.hotkeys import GlobalHotkeyManager
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.confirmation_dialog import ConfirmationDialog
from ollama_gui.views.components.tooltip import ToolTip, create_help_icon

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class _FilePreviewDialog(ctk.CTkToplevel):
    """Read-only modal file viewer for inspecting project files inside Brainstorm."""

    def __init__(self, master, title: str, file_path: Path) -> None:
        super().__init__(master)
        self.title(f"Preview — {title}")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self.destroy())

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(
            hdr,
            text=f"📄 {title}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(side="left")
        ctk.CTkButton(
            hdr,
            text="Close",
            width=72,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="right")

        box = ctk.CTkTextbox(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="none",
        )
        box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if len(content) > 200_000:
                content = content[:200_000] + "\n\n... (preview truncated at 200k chars)"
        except OSError as exc:
            content = f"Could not read file: {exc}"
        box.insert("1.0", content)
        box.configure(state="disabled")

        theme.center_window(self, master, 760, 560)


class BrainstormView(ctk.CTkFrame):
    """Codex-inspired workspace navigator + real-time CPU voice brainstorming studio."""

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
    MAX_CONTEXT_CHARS = 24000

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._voice = VoiceEngine()
        self._hotkey = GlobalHotkeyManager()
        self._store = BrainstormStore()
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
        # Plain floats read by audio/VAD worker threads (never touch Tk widgets off main thread)
        self._vad_prob: float = max(0.20, min(0.85, float(config.get("brainstorm_vad_prob") or 0.45)))
        self._silence_sec: float = float(config.get("brainstorm_silence_sec") or 0.9)
        self._hf_hearing_speech: bool = False

        self._display_to_model: dict[str, str] = {}
        self._model_to_display: dict[str, str] = {}
        self._input_dev_map: dict[str, int | None] = {"System Default": None}
        self._output_dev_map: dict[str, int | None] = {"System Default": None}

        # Navigator state
        self._nav_visible = True
        self._nav_tab = "Projects"  # "Projects" | "Files"
        self._projects: list[ProjectEntry] = []
        self._project_files: list[str] = []
        self._active_project_path: str = str(config.get("brainstorm_active_project") or "")
        self._active_thread: BrainstormThread | None = None
        self._project_context_md: str = ""
        self._project_labels: list[str] = []

        self._deps_ok, self._missing_deps = self._voice.check_dependencies()
        self._init_workspace_roots()
        self._build()
        self.apply_theme_tags()
        self._reload_projects_and_thread()
        self._refresh_audio_devices()
        self._update_setup_banner()
        self._register_hotkey()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    @property
    def _client(self) -> OllamaClient:
        return self._app.client

    def _init_workspace_roots(self) -> None:
        if not config.get("brainstorm_roots_initialized"):
            existing_dir = str(config.get("brainstorm_project_dir") or "")
            roots = discover_default_workspace_roots(existing_dir)
            config.save({
                "brainstorm_workspace_roots": roots,
                "brainstorm_roots_initialized": True,
            })

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_navigator()
        self._build_main_studio()

    def _build_navigator(self) -> None:
        self._nav_panel = ctk.CTkFrame(
            self,
            width=265,
            corner_radius=0,
            fg_color=theme.SIDEBAR_BG,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._nav_panel.grid(row=0, column=0, sticky="nsew")
        self._nav_panel.grid_propagate(False)
        self._nav_panel.grid_columnconfigure(0, weight=1)
        self._nav_panel.grid_rowconfigure(3, weight=1)

        # Search bar
        self._nav_search_var = ctk.StringVar()
        self._nav_search_var.trace_add("write", lambda *_: self._render_nav_content())
        search_entry = ctk.CTkEntry(
            self._nav_panel,
            textvariable=self._nav_search_var,
            placeholder_text="🔍 Search projects, threads, files...",
            height=30,
            corner_radius=7,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            placeholder_text_color=self.TEXT_DIM,
            font=ctk.CTkFont(size=11),
        )
        search_entry.grid(row=0, column=0, sticky="ew", padx=10, pady=(12, 6))
        ToolTip(
            search_entry,
            "Filter Projects, Threads & Files\n\n"
            "Type to match project names, thread titles/messages,\n"
            "or relative file paths in the active project.",
        )

        # Tab switcher: Projects | Files
        tab_bar = ctk.CTkFrame(self._nav_panel, fg_color=theme.CARD_BG, corner_radius=8)
        tab_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))
        tab_bar.grid_columnconfigure((0, 1), weight=1)

        self._tab_projects_btn = ctk.CTkButton(
            tab_bar,
            text="📁 Projects",
            height=28,
            corner_radius=6,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._set_nav_tab("Projects"),
        )
        self._tab_projects_btn.grid(row=0, column=0, padx=3, pady=3, sticky="ew")
        ToolTip(
            self._tab_projects_btn,
            "Projects & Threads Navigator\n\n"
            "Browse local project folders and switch between\n"
            "persistent brainstorming conversations per project.",
        )

        self._tab_files_btn = ctk.CTkButton(
            tab_bar,
            text="📄 Files",
            height=28,
            corner_radius=6,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=lambda: self._set_nav_tab("Files"),
        )
        self._tab_files_btn.grid(row=0, column=1, padx=3, pady=3, sticky="ew")
        ToolTip(
            self._tab_files_btn,
            "Project Files & Context Picker\n\n"
            "Check files to pin into the model's context for this\n"
            "thread, or click 👁 to preview any file right here.",
        )

        # Dynamic sub-toolbar (Projects vs Files actions)
        self._nav_toolbar = ctk.CTkFrame(self._nav_panel, fg_color="transparent")
        self._nav_toolbar.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))

        # Scrollable list area
        self._nav_scroll = ctk.CTkScrollableFrame(
            self._nav_panel,
            fg_color="transparent",
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._nav_scroll.grid(row=3, column=0, sticky="nsew", padx=4, pady=(0, 4))
        self._nav_scroll.grid_columnconfigure(0, weight=1)

        # Footer budget label
        self._nav_footer_lbl = ctk.CTkLabel(
            self._nav_panel,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._nav_footer_lbl.grid(row=4, column=0, sticky="ew", padx=12, pady=(2, 8))
        ToolTip(
            self._nav_footer_lbl,
            "Context Budget\n\n"
            "Shows how many pinned files and characters are sent\n"
            "alongside the compact project directory tree (max 24k chars).",
        )

    def _build_main_studio(self) -> None:
        self._main = ctk.CTkFrame(self, fg_color=self.BG, corner_radius=0)
        self._main.grid(row=0, column=1, sticky="nsew")
        self._main.grid_columnconfigure(0, weight=1)
        self._main.grid_rowconfigure(3, weight=1)

        # Row 0: Header Bar
        top = ctk.CTkFrame(self._main, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        top.grid_columnconfigure(4, weight=1)

        self._nav_toggle_btn = ctk.CTkButton(
            top,
            text="◧",
            width=30,
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=14),
            command=self._toggle_nav_panel,
        )
        self._nav_toggle_btn.grid(row=0, column=0, padx=(0, 8), sticky="w")
        ToolTip(
            self._nav_toggle_btn,
            "Toggle Navigator Panel\n\n"
            "Show or hide the Projects, Threads & Files sidebar\n"
            "for more transcript space.",
        )

        ctk.CTkLabel(
            top,
            text="🧠 Brainstorm",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=1, sticky="w")

        self._model_var = ctk.StringVar(value="Select a model...")
        self._model_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._model_var,
            values=["Loading..."],
            width=195,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._on_model_changed,
        )
        self._model_dropdown.grid(row=0, column=2, padx=(10, 5), sticky="w")
        ToolTip(
            self._model_dropdown,
            "Brainstorm Model\n\n"
            "Select which local Ollama model powers this session.\n"
            "Auto-prefers your saved brainstorm model, running model, or gemma-4.",
        )

        saved_eff = str(config.get("brainstorm_effort") or "Off")
        if saved_eff not in self.EFFORT_VALUES:
            saved_eff = "Off"
        self._effort_var = ctk.StringVar(value=saved_eff)
        eff_menu = ctk.CTkOptionMenu(
            top,
            variable=self._effort_var,
            values=self.EFFORT_VALUES,
            width=74,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=lambda v: config.save({"brainstorm_effort": v}),
        )
        eff_menu.grid(row=0, column=3, padx=(0, 6), sticky="w")
        ToolTip(
            eff_menu,
            "Reasoning / Thinking Effort\n\n"
            "• Off: Fastest responses — best for natural spoken conversation.\n"
            "• Auto: Uses the model's built-in default.\n"
            "• Low / Medium / High: Deeper chain-of-thought (slower to start speaking).",
        )

        self._active_ctx_badge = ctk.CTkLabel(
            top,
            text="",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=self.BLUE,
            anchor="w",
        )
        self._active_ctx_badge.grid(row=0, column=4, padx=2, sticky="w")
        ToolTip(
            self._active_ctx_badge,
            "Model Warm Status & Context Window\n\n"
            "Green means the model is already loaded in VRAM with that\n"
            "context window; 'Cold' means Ollama will load it on first send.",
        )

        actions = ctk.CTkFrame(top, fg_color="transparent")
        actions.grid(row=0, column=5, sticky="e")

        self._copy_btn = ctk.CTkButton(
            actions,
            text="📋 Copy",
            width=66,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._copy_notes,
        )
        self._copy_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            self._copy_btn,
            "Copy Brainstorm Notes\n\n"
            "Copies this thread as clean Markdown so you can paste\n"
            "decisions directly into VSCode or Antigravity.",
        )

        export_btn = ctk.CTkButton(
            actions,
            text="💾 .md",
            width=54,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._export_notes,
        )
        export_btn.pack(side="left", padx=(0, 4))
        ToolTip(export_btn, "Export Thread as Markdown\n\nSave the current brainstorm conversation to a .md file.")

        clear_btn = ctk.CTkButton(
            actions,
            text="🗑",
            width=30,
            height=28,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._clear_session,
        )
        clear_btn.pack(side="left")
        ToolTip(clear_btn, "Clear Thread Messages\n\nWipes the messages in the current conversation (keeps the thread).")

        # Row 1: Active Context & Thread Strip
        strip = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=9,
            border_width=1,
            border_color=theme.BORDER,
        )
        strip.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))
        strip.grid_columnconfigure(1, weight=1)

        self._active_proj_badge = ctk.CTkLabel(
            strip,
            text="💡 General",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=self.BLUE,
            fg_color=theme.SURFACE,
            corner_radius=6,
        )
        self._active_proj_badge.grid(row=0, column=0, padx=(10, 8), pady=6)
        ToolTip(
            self._active_proj_badge,
            "Active Project Scope\n\n"
            "Displays the selected project folder (and Git branch if available).\n"
            "Switch projects in the left navigator.",
        )

        self._active_thread_lbl = ctk.CTkLabel(
            strip,
            text="New Brainstorm",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            anchor="w",
        )
        self._active_thread_lbl.grid(row=0, column=1, sticky="ew", pady=6)
        ToolTip(self._active_thread_lbl, "Active Conversation Thread\n\nAuto-titled from your first message; rename anytime with ✎ in the sidebar.")

        self._ctx_summary_lbl = ctk.CTkLabel(
            strip,
            text="No files pinned",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
        )
        self._ctx_summary_lbl.grid(row=0, column=2, padx=(6, 8), pady=6)
        ToolTip(
            self._ctx_summary_lbl,
            "Pinned Context Summary\n\n"
            "Number of project files and total characters injected into\n"
            "the system prompt for this thread.",
        )

        new_t_btn = ctk.CTkButton(
            strip,
            text="+ Thread",
            width=70,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10, weight="bold"),
            command=lambda: self._create_new_thread(self._active_project_path),
        )
        new_t_btn.grid(row=0, column=3, padx=(0, 4), pady=6)
        ToolTip(new_t_btn, "Start New Thread\n\nCreates a fresh conversation inside the current project.")

        files_btn = ctk.CTkButton(
            strip,
            text="Files ▸",
            width=58,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._open_files_tab,
        )
        files_btn.grid(row=0, column=4, padx=(0, 8), pady=6)
        ToolTip(files_btn, "Open Files Tab\n\nQuickly jump to the Files tab to inspect or pin project files into context.")

        # Row 2: Voice Controls & Settings Card
        voice_card = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        voice_card.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 6))
        voice_card.grid_columnconfigure(0, weight=1)

        # Optional Setup Banner
        self._setup_banner = ctk.CTkFrame(voice_card, fg_color=theme.SURFACE, corner_radius=8)
        self._setup_lbl = ctk.CTkLabel(
            self._setup_banner,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            anchor="w",
        )
        self._setup_lbl.pack(side="left", padx=10, pady=6)

        self._setup_btn = ctk.CTkButton(
            self._setup_banner,
            text="⬇ Setup Voice Models (~340 MB)",
            width=210,
            height=26,
            corner_radius=6,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=11, weight="bold"),
            command=self._download_voice_models,
        )
        self._setup_btn.pack(side="right", padx=8, pady=6)
        ToolTip(
            self._setup_btn,
            "Download Local Voice Weights\n\n"
            "Downloads Kokoro ONNX v1.0 (~337 MB) for CPU TTS into\n"
            "~/.ollama_gui/voice_models/. Whisper downloads on first use.",
        )

        self._setup_progress = ctk.CTkProgressBar(self._setup_banner, width=120, height=8, progress_color=self.GREEN)
        self._setup_progress.set(0)

        # Main action row
        main_row = ctk.CTkFrame(voice_card, fg_color="transparent")
        main_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(8, 4))
        main_row.grid_columnconfigure(4, weight=1)

        self._talk_btn = ctk.CTkButton(
            main_row,
            text="🎙 Start Talking",
            width=138,
            height=34,
            corner_radius=8,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._on_talk_clicked,
        )
        self._talk_btn.grid(row=0, column=0, padx=(0, 8))
        ToolTip(
            self._talk_btn,
            "Talk / Stop / Interrupt\n\n"
            "• Idle: Start recording from your microphone.\n"
            "• Listening: Stop recording, transcribe on CPU, and send.\n"
            "• Thinking / Speaking: Immediately cut off reply and stop.",
        )

        self._hands_free_var = ctk.BooleanVar(value=bool(config.get("brainstorm_hands_free")))
        self._hf_switch = ctk.CTkSwitch(
            main_row,
            text="Hands-Free",
            variable=self._hands_free_var,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            progress_color=self.GREEN,
            width=95,
            command=self._on_hands_free_toggled,
        )
        self._hf_switch.grid(row=0, column=1, padx=(0, 8))
        ToolTip(
            self._hf_switch,
            "Hands-Free Auto-VAD Mode\n\n"
            "Continuously monitors your mic and automatically sends\n"
            "each phrase after a brief pause. Pauses while the AI speaks.",
        )

        self._speak_var = ctk.BooleanVar(value=True)
        speak_sw = ctk.CTkSwitch(
            main_row,
            text="Speak",
            variable=self._speak_var,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT,
            progress_color=self.BLUE,
            width=72,
            command=lambda: not self._speak_var.get() and self._voice.stop_speaking(),
        )
        speak_sw.grid(row=0, column=2, padx=(0, 8))
        ToolTip(
            speak_sw,
            "Speak Replies Aloud (Kokoro CPU TTS)\n\n"
            "Streams assistant replies sentence-by-sentence to your speakers.\n"
            "Skips fenced code blocks automatically. Turn off for silent text mode.",
        )

        self._state_pill = ctk.CTkLabel(
            main_row,
            text="● Idle",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=self.TEXT_DIM,
            fg_color=theme.SURFACE,
            corner_radius=6,
            width=102,
            height=24,
        )
        self._state_pill.grid(row=0, column=3, padx=(0, 8))
        ToolTip(
            self._state_pill,
            "Voice Pipeline Status\n\n"
            "Shows the current stage: Idle, Listening, Transcribing\n"
            "(CPU Whisper), Thinking (Ollama), or Speaking (CPU Kokoro).",
        )

        level_wrap = ctk.CTkFrame(main_row, fg_color="transparent")
        level_wrap.grid(row=0, column=4, sticky="ew")
        level_wrap.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(level_wrap, text="Mic", font=ctk.CTkFont(size=10), text_color=self.TEXT_DIM).grid(
            row=0, column=0, padx=(0, 4)
        )
        self._level_bar = ctk.CTkProgressBar(
            level_wrap,
            height=9,
            corner_radius=5,
            fg_color=theme.SURFACE,
            progress_color=self.GREEN,
        )
        self._level_bar.set(0.0)
        self._level_bar.grid(row=0, column=1, sticky="ew")
        ToolTip(
            self._level_bar,
            "Live Microphone Input Level\n\n"
            "Moves when your mic picks up audio during Push-to-Talk\n"
            "or Hands-Free mode. Helps tune VAD sensitivity.",
        )

        # Compact settings row 1 (Devices + Voice + Speed)
        cfg_row1 = ctk.CTkFrame(voice_card, fg_color="transparent")
        cfg_row1.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 2))

        self._mic_var = ctk.StringVar(value="System Default")
        self._mic_menu = ctk.CTkOptionMenu(
            cfg_row1,
            variable=self._mic_var,
            values=["System Default"],
            width=140,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_mic_changed,
        )
        self._mic_menu.pack(side="left", padx=(0, 5))
        ToolTip(self._mic_menu, "Microphone Input Device\n\nChoose which microphone captures your voice (16 kHz mono).")

        self._spk_var = ctk.StringVar(value="System Default")
        self._spk_menu = ctk.CTkOptionMenu(
            cfg_row1,
            variable=self._spk_var,
            values=["System Default"],
            width=140,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_output_device": v}),
        )
        self._spk_menu.pack(side="left", padx=(0, 5))
        ToolTip(self._spk_menu, "Speaker Output Device\n\nChoose which headphones/speakers play Kokoro TTS replies.")

        saved_voice = str(config.get("brainstorm_kokoro_voice") or "af_heart")
        if saved_voice not in KOKORO_VOICES:
            saved_voice = "af_heart"
        self._voice_var = ctk.StringVar(value=saved_voice)
        voice_menu = ctk.CTkOptionMenu(
            cfg_row1,
            variable=self._voice_var,
            values=KOKORO_VOICES,
            width=92,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_kokoro_voice": v}),
        )
        voice_menu.pack(side="left", padx=(0, 5))
        ToolTip(
            voice_menu,
            "Kokoro TTS Voice (100% CPU)\n\n"
            "• af_ / am_: US English female / male\n"
            "• bf_ / bm_: UK English female / male",
        )

        saved_speed = float(config.get("brainstorm_speed") or 1.1)
        speed_label = f"{saved_speed:.1f}x"
        if speed_label not in self.SPEED_VALUES:
            speed_label = "1.1x"
        self._speed_var = ctk.StringVar(value=speed_label)
        speed_menu = ctk.CTkOptionMenu(
            cfg_row1,
            variable=self._speed_var,
            values=self.SPEED_VALUES,
            width=60,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_speed_changed,
        )
        speed_menu.pack(side="left", padx=(0, 5))
        ToolTip(speed_menu, "Speech Speed\n\nAdjust how fast Kokoro speaks (1.0x is normal, 1.1x–1.2x feels brisk).")

        # Help info icon summarizing CPU voice architecture
        help_icon = create_help_icon(
            cfg_row1,
            "100% CPU Voice Pipeline\n\n"
            "• STT (faster-whisper int8) and TTS (kokoro-onnx CPUExecutionProvider)\n"
            "  run purely on your CPU so 100% of GPU VRAM stays free for Ollama.\n"
            "• Press your Global Hotkey from VSCode/Godot to talk, send, or interrupt.\n"
            "• Code blocks appear in the transcript but are skipped during speech.",
            font_size=12,
        )
        help_icon.pack(side="right", padx=(4, 2))

        # Compact settings row 2 (Whisper + Hotkey + VAD)
        cfg_row2 = ctk.CTkFrame(voice_card, fg_color="transparent")
        cfg_row2.grid(row=3, column=0, sticky="ew", padx=10, pady=(2, 8))

        saved_stt = str(config.get("brainstorm_whisper_model") or "small.en")
        if saved_stt not in WHISPER_MODELS:
            saved_stt = "small.en"
        self._whisper_var = ctk.StringVar(value=saved_stt)
        stt_menu = ctk.CTkOptionMenu(
            cfg_row2,
            variable=self._whisper_var,
            values=WHISPER_MODELS,
            width=102,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=lambda v: config.save({"brainstorm_whisper_model": v}),
        )
        stt_menu.pack(side="left", padx=(0, 5))
        ToolTip(
            stt_menu,
            "Whisper CPU INT8 STT Model\n\n"
            "• base.en: Fastest (~145 MB)\n"
            "• small.en: Best balance for tech/coding terms (~480 MB, recommended)\n"
            "• medium.en / distil-large-v3: Higher accuracy, slower (~1.5 GB)",
        )

        saved_hk = str(config.get("brainstorm_hotkey") or "Ctrl+Alt+Space")
        if saved_hk not in self.HOTKEY_VALUES:
            saved_hk = "Ctrl+Alt+Space"
        self._hotkey_var = ctk.StringVar(value=saved_hk)
        hk_menu = ctk.CTkOptionMenu(
            cfg_row2,
            variable=self._hotkey_var,
            values=self.HOTKEY_VALUES,
            width=116,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._on_hotkey_changed,
        )
        hk_menu.pack(side="left", padx=(0, 5))
        ToolTip(
            hk_menu,
            "Global Push-to-Talk Hotkey (Windows)\n\n"
            "Works even when Ollama GUI is in the background while coding.\n"
            "Press once to talk, again to send, or during a reply to interrupt.",
        )

        self._hk_status_lbl = ctk.CTkLabel(
            cfg_row2,
            text="",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
        )
        self._hk_status_lbl.pack(side="left", padx=(0, 6))
        ToolTip(self._hk_status_lbl, "Global Hotkey Status\n\nGreen means the hotkey is registered system-wide with Windows.")

        self._vad_lbl = ctk.CTkLabel(
            cfg_row2,
            text=f"VAD {self._vad_prob:.2f}",
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT_DIM,
        )
        self._vad_lbl.pack(side="right", padx=(0, 2))
        self._vad_slider = ctk.CTkSlider(
            cfg_row2,
            from_=0.20,
            to=0.85,
            number_of_steps=13,
            width=82,
            height=14,
            command=self._on_vad_slider_changed,
        )
        self._vad_slider.set(self._vad_prob)
        self._vad_slider.pack(side="right", padx=(0, 4))
        vad_tip = (
            "Silero AI Voice Detection Sensitivity\n\n"
            "• 0.20: Ultra-sensitive (great for quiet USB mics).\n"
            "• 0.45: Balanced default (works across most mics).\n"
            "• 0.85: Strict (ignores background noise or TV).\n"
            "Mic bar turns amber when voice is locked on."
        )
        ToolTip(self._vad_lbl, vad_tip)
        ToolTip(self._vad_slider, vad_tip)

        # Row 3: Transcript Box
        self._transcript = ctk.CTkTextbox(
            self._main,
            fg_color=self.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=13),
            wrap="word",
            state="disabled",
        )
        self._transcript.grid(row=3, column=0, sticky="nsew", padx=16, pady=(0, 6))

        # Row 4: Hybrid Text Input
        input_row = ctk.CTkFrame(self._main, fg_color="transparent")
        input_row.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 12))
        input_row.grid_columnconfigure(0, weight=1)

        self._input_box = ctk.CTkTextbox(
            input_row,
            height=50,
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
        ToolTip(
            self._input_box,
            "Hybrid Text Input\n\n"
            "Type or paste code/errors mid-conversation.\n"
            "Press Enter to send, Shift+Enter for a newline.",
        )

        self._send_btn = ctk.CTkButton(
            input_row,
            text="Send ➤",
            width=84,
            height=50,
            corner_radius=8,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._send_text_input,
        )
        self._send_btn.grid(row=0, column=1)
        ToolTip(self._send_btn, "Send Text Message\n\nSends your typed prompt using the active project context and thread.")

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
    # Left Navigator: Projects, Threads & Files
    # ------------------------------------------------------------------

    def _toggle_nav_panel(self) -> None:
        self._nav_visible = not self._nav_visible
        if self._nav_visible:
            self._nav_panel.grid(row=0, column=0, sticky="nsew")
        else:
            self._nav_panel.grid_forget()

    def _set_nav_tab(self, tab: str) -> None:
        self._nav_tab = tab
        if tab == "Projects":
            self._tab_projects_btn.configure(fg_color=self.BLUE, text_color="#ffffff")
            self._tab_files_btn.configure(fg_color="transparent", text_color=self.TEXT_DIM)
        else:
            self._tab_files_btn.configure(fg_color=self.BLUE, text_color="#ffffff")
            self._tab_projects_btn.configure(fg_color="transparent", text_color=self.TEXT_DIM)
        self._render_nav_content()

    def _open_files_tab(self) -> None:
        if not self._nav_visible:
            self._toggle_nav_panel()
        self._set_nav_tab("Files")

    def _reload_projects_and_thread(self) -> None:
        roots = list(config.get("brainstorm_workspace_roots") or [])
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        self._projects = list_projects(roots, pinned)

        # Validate active project still exists
        if self._active_project_path and not Path(self._active_project_path).is_dir():
            self._active_project_path = ""
            config.save({"brainstorm_active_project": ""})

        # Restore active thread or create/select one for the active project
        saved_tid = str(config.get("brainstorm_active_thread_id") or "")
        thread = self._store.get_thread(saved_tid) if saved_tid else None
        if thread and os.path.normcase(thread.project_path or "") == os.path.normcase(self._active_project_path or ""):
            self._active_thread = thread
        else:
            existing = self._store.list_threads(project_path=self._active_project_path)
            if existing:
                self._active_thread = existing[0]
            else:
                self._active_thread = self._store.create_thread(
                    project_path=self._active_project_path,
                    model=self._display_to_model.get(self._model_var.get(), ""),
                )
            config.save({"brainstorm_active_thread_id": self._active_thread.id})

        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._set_nav_tab(self._nav_tab)

    def _refresh_project_files(self) -> None:
        if self._active_project_path and Path(self._active_project_path).is_dir():
            self._project_files = list_project_files(self._active_project_path)
        else:
            self._project_files = []

    def _render_nav_content(self) -> None:
        for w in self._nav_toolbar.winfo_children():
            w.destroy()
        for w in self._nav_scroll.winfo_children():
            w.destroy()

        if self._nav_tab == "Projects":
            self._render_projects_tab()
        else:
            self._render_files_tab()
        self._update_context_labels()

    def _render_projects_tab(self) -> None:
        add_root_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ Root",
            width=64,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._add_workspace_root,
        )
        add_root_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            add_root_btn,
            "Add Workspace Root\n\n"
            "Pick a parent folder (like G:\\DevProjects) to automatically\n"
            "discover and list all project subfolders inside it.",
        )

        add_proj_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ Folder",
            width=72,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._add_single_project,
        )
        add_proj_btn.pack(side="left", padx=(0, 4))
        ToolTip(add_proj_btn, "Add Single Project\n\nPin an individual folder anywhere on your PC into the list.")

        rescan_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="↻",
            width=28,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=self._rescan_projects,
        )
        rescan_btn.pack(side="right")
        ToolTip(rescan_btn, "Rescan Projects\n\nRefresh discovered folders and Git branch names from disk.")

        q = self._nav_search_var.get().strip().lower()
        active_norm = os.path.normcase(self._active_project_path or "")

        # General pseudo-project
        gen_threads = self._store.list_threads(project_path="", query=q)
        if not q or "general" in q or gen_threads:
            self._render_project_group(
                name="General",
                path="",
                icon="💡",
                git_branch="",
                pinned=False,
                is_active=(active_norm == ""),
                threads=gen_threads,
                show_threads=(active_norm == "" or bool(q)),
                is_general=True,
            )

        for proj in self._projects:
            p_norm = os.path.normcase(proj.path)
            is_active = p_norm == active_norm
            threads = self._store.list_threads(project_path=proj.path, query=q)
            if q and q not in proj.name.lower() and not threads:
                continue
            self._render_project_group(
                name=proj.name,
                path=proj.path,
                icon=proj.icon,
                git_branch=proj.git_branch,
                pinned=proj.pinned,
                is_active=is_active,
                threads=threads,
                show_threads=(is_active or bool(q)),
                is_general=False,
            )

    def _render_project_group(
        self,
        *,
        name: str,
        path: str,
        icon: str,
        git_branch: str,
        pinned: bool,
        is_active: bool,
        threads: list[BrainstormThread],
        show_threads: bool,
        is_general: bool,
    ) -> None:
        hdr = ctk.CTkFrame(
            self._nav_scroll,
            fg_color=theme.NAV_ACTIVE_BG if is_active else "transparent",
            corner_radius=7,
            height=30,
        )
        hdr.pack(fill="x", padx=2, pady=(2, 1))
        hdr.pack_propagate(False)

        display = truncate(f"{icon} {name}", 22)
        title_btn = ctk.CTkButton(
            hdr,
            text=display,
            anchor="w",
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER if not is_active else theme.NAV_ACTIVE_BG,
            text_color=theme.NAV_ACTIVE_TEXT if is_active else self.TEXT,
            font=ctk.CTkFont(size=11, weight="bold" if is_active else "normal"),
            height=26,
            command=lambda p=path: self._select_project(p),
        )
        title_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
        tip_txt = f"{name}\n\nClick to select project and view its threads."
        if path:
            tip_txt += f"\nPath: {path}"
        if git_branch:
            tip_txt += f"\nBranch: {git_branch}"
        ToolTip(title_btn, tip_txt)

        if not is_general:
            open_btn = ctk.CTkButton(
                hdr,
                text="📂",
                width=22,
                height=22,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT_DIM,
                font=ctk.CTkFont(size=10),
                command=lambda p=path: self._open_in_explorer(p),
            )
            open_btn.pack(side="right", padx=(0, 2))
            ToolTip(open_btn, "Open in File Explorer")

            pin_btn = ctk.CTkButton(
                hdr,
                text="📌",
                width=22,
                height=22,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.AMBER if pinned else self.TEXT_DIM,
                font=ctk.CTkFont(size=10),
                command=lambda p=path: self._toggle_pin_project(p),
            )
            pin_btn.pack(side="right", padx=(0, 1))
            ToolTip(pin_btn, "Unpin project" if pinned else "Pin project to top")

        new_btn = ctk.CTkButton(
            hdr,
            text="+",
            width=22,
            height=22,
            corner_radius=4,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=lambda p=path: self._create_new_thread(p),
        )
        new_btn.pack(side="right", padx=(0, 1))
        ToolTip(new_btn, f"New Brainstorm thread in {name}")

        if not show_threads:
            return

        if not threads:
            empty_lbl = ctk.CTkLabel(
                self._nav_scroll,
                text="   No threads yet — click +",
                font=ctk.CTkFont(size=10),
                text_color=self.TEXT_DIM,
                anchor="w",
            )
            empty_lbl.pack(fill="x", padx=12, pady=(0, 4))
            return

        active_tid = self._active_thread.id if self._active_thread else ""
        for t in threads:
            is_cur = t.id == active_tid
            row = ctk.CTkFrame(
                self._nav_scroll,
                fg_color=theme.SURFACE if is_cur else "transparent",
                corner_radius=6,
                height=26,
            )
            row.pack(fill="x", padx=(14, 4), pady=1)
            row.pack_propagate(False)

            prefix = "📌 " if t.pinned else "• "
            t_btn = ctk.CTkButton(
                row,
                text=truncate(f"{prefix}{t.title}", 23),
                anchor="w",
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT if is_cur else self.TEXT_DIM,
                font=ctk.CTkFont(size=10, weight="bold" if is_cur else "normal"),
                height=22,
                command=lambda tid=t.id: self._select_thread(tid),
            )
            t_btn.pack(side="left", fill="x", expand=True, padx=(2, 0))
            rel = format_relative_time(t.updated_at or t.created_at)
            ToolTip(t_btn, f"{t.title}\nUpdated {rel} · {len(t.messages)} msgs")

            del_btn = ctk.CTkButton(
                row,
                text="🗑",
                width=20,
                height=20,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT_DIM,
                font=ctk.CTkFont(size=9),
                command=lambda tid=t.id, ttl=t.title: self._confirm_delete_thread(tid, ttl),
            )
            del_btn.pack(side="right", padx=(0, 1))
            ToolTip(del_btn, "Delete thread")

            ren_btn = ctk.CTkButton(
                row,
                text="✎",
                width=20,
                height=20,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT_DIM,
                font=ctk.CTkFont(size=9),
                command=lambda tid=t.id, ttl=t.title: self._rename_thread(tid, ttl),
            )
            ren_btn.pack(side="right")
            ToolTip(ren_btn, "Rename thread")

            pin_t_btn = ctk.CTkButton(
                row,
                text="★" if t.pinned else "☆",
                width=20,
                height=20,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.AMBER if t.pinned else self.TEXT_DIM,
                font=ctk.CTkFont(size=10),
                command=lambda tid=t.id: self._toggle_pin_thread(tid),
            )
            pin_t_btn.pack(side="right")
            ToolTip(pin_t_btn, "Unpin thread" if t.pinned else "Pin thread to top")

    def _render_files_tab(self) -> None:
        add_file_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ File",
            width=60,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._add_external_file,
        )
        add_file_btn.pack(side="left", padx=(0, 4))
        ToolTip(add_file_btn, "Attach External File\n\nPin any file from outside the active project into context.")

        ide_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="💻 IDE",
            width=58,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=10),
            command=self._open_active_in_ide,
        )
        ide_btn.pack(side="left", padx=(0, 4))
        ToolTip(ide_btn, "Open in VSCode\n\nLaunches the active project folder in VSCode (or Explorer if code CLI is missing).")

        refresh_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="↻",
            width=28,
            height=24,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=ctk.CTkFont(size=11),
            command=lambda: (self._refresh_project_files(), self._rebuild_context(), self._render_nav_content()),
        )
        refresh_btn.pack(side="right")
        ToolTip(refresh_btn, "Refresh File List\n\nRescans the active project directory for newly added files.")

        pinned = list(self._active_thread.pinned_files) if self._active_thread else []
        pinned_set = set(pinned)
        q = self._nav_search_var.get().strip().lower()

        # External absolute files first
        ext_files = [f for f in pinned if Path(f).is_absolute()]
        rel_files = [f for f in self._project_files if not q or q in f.lower()]

        if not self._active_project_path and not ext_files:
            ctk.CTkLabel(
                self._nav_scroll,
                text="Select a project in the\nProjects tab, or click + File\nto attach context files.",
                font=ctk.CTkFont(size=11),
                text_color=self.TEXT_DIM,
                justify="center",
            ).pack(pady=30, padx=10)
            return

        shown_count = 0
        for abs_fp in ext_files:
            if q and q not in abs_fp.lower():
                continue
            self._render_file_row(abs_fp, Path(abs_fp).name, True, Path(abs_fp))
            shown_count += 1

        for rel in rel_files[:160]:
            full = Path(self._active_project_path) / rel
            self._render_file_row(rel, rel, rel in pinned_set, full)
            shown_count += 1

        if shown_count == 0:
            ctk.CTkLabel(
                self._nav_scroll,
                text="No matching files found.",
                font=ctk.CTkFont(size=11),
                text_color=self.TEXT_DIM,
            ).pack(pady=24)

    def _render_file_row(self, key_path: str, display_label: str, is_checked: bool, full_path: Path) -> None:
        row = ctk.CTkFrame(self._nav_scroll, fg_color="transparent", height=24)
        row.pack(fill="x", padx=4, pady=1)
        row.pack_propagate(False)

        var = ctk.BooleanVar(value=is_checked)
        cb = ctk.CTkCheckBox(
            row,
            text=truncate(display_label, 25),
            variable=var,
            checkbox_width=15,
            checkbox_height=15,
            corner_radius=4,
            font=ctk.CTkFont(size=10),
            text_color=self.TEXT if is_checked else self.TEXT_DIM,
            fg_color=self.BLUE,
            border_color=theme.BORDER_STRONG,
            command=lambda kp=key_path, v=var: self._toggle_pinned_file(kp, bool(v.get())),
        )
        cb.pack(side="left", fill="x", expand=True)
        ToolTip(cb, f"{display_label}\n\nCheck to include this file in the model's context for this thread.")

        eye_btn = ctk.CTkButton(
            row,
            text="👁",
            width=22,
            height=20,
            corner_radius=4,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=ctk.CTkFont(size=10),
            command=lambda fp=full_path, lbl=display_label: self._preview_file(fp, lbl),
        )
        eye_btn.pack(side="right")
        ToolTip(eye_btn, f"Preview {display_label}\n\nOpen a read-only viewer for this file.")

    # ------------------------------------------------------------------
    # Project / Thread / File Actions
    # ------------------------------------------------------------------

    def _add_workspace_root(self) -> None:
        chosen = filedialog.askdirectory(title="Select Parent Folder Containing Projects (e.g. G:\\DevProjects)")
        if not chosen:
            return
        roots = list(config.get("brainstorm_workspace_roots") or [])
        if chosen not in roots:
            roots.append(chosen)
            config.save({"brainstorm_workspace_roots": roots})
        self._rescan_projects()

    def _add_single_project(self) -> None:
        chosen = filedialog.askdirectory(title="Select Project Folder to Add")
        if not chosen:
            return
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        if chosen not in pinned:
            pinned.append(chosen)
            config.save({"brainstorm_pinned_projects": pinned})
        self._rescan_projects()
        self._select_project(chosen)

    def _rescan_projects(self) -> None:
        roots = list(config.get("brainstorm_workspace_roots") or [])
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        self._projects = list_projects(roots, pinned)
        self._refresh_project_files()
        self._render_nav_content()

    def _toggle_pin_project(self, path: str) -> None:
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        target = os.path.normcase(path)
        existing = [p for p in pinned if os.path.normcase(p) == target]
        if existing:
            pinned = [p for p in pinned if os.path.normcase(p) != target]
        else:
            pinned.append(path)
        config.save({"brainstorm_pinned_projects": pinned})
        self._rescan_projects()

    def _open_in_explorer(self, path: str) -> None:
        if not path or not Path(path).exists():
            return
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    def _open_active_in_ide(self) -> None:
        if not self._active_project_path or not Path(self._active_project_path).exists():
            return
        code_bin = shutil.which("code")
        if code_bin:
            try:
                subprocess.Popen([code_bin, self._active_project_path])
                return
            except Exception:
                pass
        self._open_in_explorer(self._active_project_path)

    def _select_project(self, path: str) -> None:
        self._interrupt_all()
        self._active_project_path = path
        config.save({"brainstorm_active_project": path})
        existing = self._store.list_threads(project_path=path)
        if existing:
            self._active_thread = existing[0]
        else:
            self._active_thread = self._store.create_thread(
                project_path=path,
                model=self._display_to_model.get(self._model_var.get(), ""),
            )
        config.save({"brainstorm_active_thread_id": self._active_thread.id})
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _create_new_thread(self, project_path: str) -> None:
        self._interrupt_all()
        self._active_project_path = project_path
        config.save({"brainstorm_active_project": project_path})
        self._active_thread = self._store.create_thread(
            project_path=project_path,
            model=self._display_to_model.get(self._model_var.get(), ""),
            pinned_files=default_pinned_files(project_path),
        )
        config.save({"brainstorm_active_thread_id": self._active_thread.id})
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _select_thread(self, thread_id: str) -> None:
        t = self._store.get_thread(thread_id)
        if not t:
            return
        self._interrupt_all()
        self._active_thread = t
        self._active_project_path = t.project_path
        config.save({
            "brainstorm_active_project": t.project_path,
            "brainstorm_active_thread_id": t.id,
        })
        if t.model and t.model in self._model_to_display:
            self._model_var.set(self._model_to_display[t.model])
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _rename_thread(self, thread_id: str, current_title: str) -> None:
        dlg = ctk.CTkInputDialog(text=f"Rename thread (currently '{current_title}'):", title="Rename Thread")
        new_title = dlg.get_input()
        if not new_title or not new_title.strip():
            return
        updated = self._store.update_thread(thread_id, title=new_title.strip())
        if updated and self._active_thread and self._active_thread.id == thread_id:
            self._active_thread = updated
            self._update_context_labels()
        self._render_nav_content()

    def _toggle_pin_thread(self, thread_id: str) -> None:
        self._store.toggle_pin_thread(thread_id)
        if self._active_thread and self._active_thread.id == thread_id:
            self._active_thread = self._store.get_thread(thread_id)
        self._render_nav_content()

    def _confirm_delete_thread(self, thread_id: str, title: str) -> None:
        ConfirmationDialog(
            self,
            title="Delete Thread",
            message=f"Delete brainstorm thread '{title}'?\n\nThis cannot be undone.",
            confirm_text="Delete",
            on_confirm=lambda: self._do_delete_thread(thread_id),
            danger=True,
        )

    def _do_delete_thread(self, thread_id: str) -> None:
        was_active = self._active_thread is not None and self._active_thread.id == thread_id
        self._store.delete_thread(thread_id)
        if was_active:
            remaining = self._store.list_threads(project_path=self._active_project_path)
            if remaining:
                self._active_thread = remaining[0]
            else:
                self._active_thread = self._store.create_thread(
                    project_path=self._active_project_path,
                    model=self._display_to_model.get(self._model_var.get(), ""),
                )
            config.save({"brainstorm_active_thread_id": self._active_thread.id})
            self._rebuild_context()
            self._render_active_thread()
        self._render_nav_content()

    def _add_external_file(self) -> None:
        chosen = filedialog.askopenfilename(title="Attach External File to Thread Context")
        if not chosen or not self._active_thread:
            return
        files = list(self._active_thread.pinned_files)
        if chosen not in files:
            files.append(chosen)
            self._active_thread = self._store.update_thread(self._active_thread.id, pinned_files=files)
        self._rebuild_context()
        self._render_nav_content()

    def _toggle_pinned_file(self, key_path: str, checked: bool) -> None:
        if not self._active_thread:
            return
        files = list(self._active_thread.pinned_files)
        if checked and key_path not in files:
            files.append(key_path)
        elif not checked and key_path in files:
            files.remove(key_path)
        self._active_thread = self._store.update_thread(self._active_thread.id, pinned_files=files)
        self._rebuild_context()
        self._update_context_labels()

    def _preview_file(self, full_path: Path, title: str) -> None:
        if not full_path.exists():
            return
        _FilePreviewDialog(self, title, full_path)

    def _rebuild_context(self) -> None:
        pinned = self._active_thread.pinned_files if self._active_thread else []
        ctx_md, labels = build_context_from_project(
            self._active_project_path,
            pinned_files=pinned,
            max_chars=self.MAX_CONTEXT_CHARS,
        )
        self._project_context_md = ctx_md
        self._project_labels = labels

    def _update_context_labels(self) -> None:
        if self._active_project_path:
            entry = next(
                (p for p in self._projects if os.path.normcase(p.path) == os.path.normcase(self._active_project_path)),
                None,
            )
            p_icon = entry.icon if entry else "📁"
            p_name = entry.name if entry else Path(self._active_project_path).name
            branch = f" · {entry.git_branch}" if (entry and entry.git_branch) else ""
            self._active_proj_badge.configure(text=f" {p_icon} {truncate(p_name, 18)}{branch} ", text_color=self.GREEN)
        else:
            self._active_proj_badge.configure(text=" 💡 General ", text_color=self.BLUE)

        t_title = self._active_thread.title if self._active_thread else "New Brainstorm"
        self._active_thread_lbl.configure(text=truncate(t_title, 44))

        n_files = len(self._active_thread.pinned_files) if self._active_thread else 0
        k_chars = len(self._project_context_md) / 1000.0
        if n_files > 0 or self._active_project_path:
            self._ctx_summary_lbl.configure(
                text=f"{n_files} file{'s' if n_files != 1 else ''} · {k_chars:.1f}k chars",
                text_color=self.GREEN if n_files > 0 else self.TEXT_DIM,
            )
            self._nav_footer_lbl.configure(
                text=f"Context: {n_files} file{'s' if n_files != 1 else ''} · {k_chars:.1f}k / {self.MAX_CONTEXT_CHARS // 1000}k"
            )
        else:
            self._ctx_summary_lbl.configure(text="No files pinned", text_color=self.TEXT_DIM)
            self._nav_footer_lbl.configure(text="Context: 0 files pinned")

    def _render_active_thread(self) -> None:
        self._transcript.configure(state="normal")
        self._transcript._textbox.delete("1.0", "end")
        self._transcript.configure(state="disabled")

        if not self._active_thread or not self._active_thread.messages:
            self._append_text(
                "Ready to brainstorm! Pick a project & pin files on the left, then press "
                "Start Talking or your global hotkey (Ctrl+Alt+Space) from VSCode/Godot.\n\n",
                "dim",
            )
            self._update_context_labels()
            return

        for m in self._active_thread.messages:
            role = m.get("role", "")
            content = str(m.get("content", ""))
            thinking = str(m.get("thinking", ""))
            if role == "user":
                self._append_text("You\n", "user")
                self._append_text(f"{content}\n\n")
            else:
                model_label = m.get("model") or self._model_var.get()
                self._append_text(f"{model_label}\n", "assistant")
                if thinking:
                    self._append_text(f"💭 {thinking}\n", "thinking")
                self._append_text(f"{content}\n\n")
        self._update_context_labels()

    # ------------------------------------------------------------------
    # Setup / Devices / Hotkey
    # ------------------------------------------------------------------

    def _update_setup_banner(self) -> None:
        if not self._deps_ok:
            missing = ", ".join(self._missing_deps)
            self._setup_lbl.configure(text=f"⚠ Optional voice packages missing: {missing}")
            self._setup_btn.configure(state="disabled", text="Install voice extras")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))
            return

        if self._voice.is_kokoro_ready():
            self._setup_banner.grid_forget()
        else:
            self._setup_lbl.configure(
                text="Kokoro CPU TTS voice pack not downloaded yet (Whisper downloads automatically on first use)."
            )
            self._setup_btn.configure(state="normal", text="⬇ Setup Voice Models (~340 MB)")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))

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
                self.after(
                    0,
                    lambda t=txt, p=pct: self.winfo_exists() and (self._setup_lbl.configure(text=t), self._setup_progress.set(p)),
                )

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

        self._mic_menu.configure(values=[label for _, label in inputs])
        self._spk_menu.configure(values=[label for _, label in outputs])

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

    def _on_vad_slider_changed(self, value: float) -> None:
        val = round(max(0.20, min(0.85, float(value))), 2)
        self._vad_prob = val
        if hasattr(self, "_vad_lbl"):
            self._vad_lbl.configure(text=f"VAD {val:.2f}")
        config.save({"brainstorm_vad_prob": val})

    def _on_hotkey_changed(self, value: str) -> None:
        config.save({"brainstorm_hotkey": value})
        self._register_hotkey()

    def _register_hotkey(self) -> None:
        spec = self._hotkey_var.get()
        ok, msg = self._hotkey.start(spec, self._on_global_hotkey)
        if ok:
            self._hk_status_lbl.configure(text="● Active", text_color=self.GREEN)
        else:
            self._hk_status_lbl.configure(text=msg if spec != "Disabled" else "", text_color=self.TEXT_DIM)

    def _on_global_hotkey(self) -> None:
        if self.winfo_exists():
            self.after(0, self._handle_hotkey_on_ui)

    def _handle_hotkey_on_ui(self) -> None:
        if not self.winfo_exists():
            return
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._interrupt_all()
            if not self._hands_free_var.get():
                self._start_ptt_recording()
        elif self._hands_free_var.get() and self._hf_hearing_speech:
            self._voice.force_send_hands_free()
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
        thread_model = self._active_thread.model if self._active_thread else ""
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
        for candidate in (current_model, thread_model, saved_model, running_pick, gemma_pick, fav_pick, models[0].name):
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
            if self._active_thread:
                self._active_thread = self._store.update_thread(self._active_thread.id, model=model_name)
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
            self._active_ctx_badge.configure(text="Cold", text_color=self.TEXT_DIM)

    # ------------------------------------------------------------------
    # Voice Recording & Hands-Free Controls
    # ------------------------------------------------------------------

    def _set_state_ui(self, label: str, color: str) -> None:
        if not self.winfo_exists():
            return
        self._state_pill.configure(text=f"● {label}", text_color=color)
        if hasattr(self, "_level_bar"):
            bar_color = self.AMBER if (self._hf_hearing_speech or self._voice.is_recording) else self.GREEN
            self._level_bar.configure(progress_color=bar_color)
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._talk_btn.configure(text="⏹ Interrupt", fg_color=self.RED, hover_color=theme.RED_HOVER)
        elif self._transcribing:
            self._talk_btn.configure(text="Transcribing...", fg_color=theme.SURFACE, hover_color=theme.SURFACE_HOVER)
        elif self._voice.is_recording:
            self._talk_btn.configure(text="⏹ Stop & Send", fg_color=self.AMBER, hover_color="#d97706")
        elif self._hands_free_var.get():
            if self._hf_hearing_speech:
                self._talk_btn.configure(text="➤ Send Now", fg_color=self.AMBER, hover_color="#d97706")
            else:
                self._talk_btn.configure(text="👂 Hands-Free Active", fg_color="#065f46", hover_color="#047857")
        else:
            self._talk_btn.configure(text="🎙 Start Talking", fg_color=self.BLUE, hover_color=theme.BLUE_HOVER)

    def _restore_idle_state(self) -> None:
        self._hf_hearing_speech = False
        if self._hands_free_var.get():
            self._set_state_ui("Ready (Just talk)", self.GREEN)
        else:
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _on_level(self, level: float) -> None:
        if self.winfo_exists():
            self.after(0, lambda lv=level: self.winfo_exists() and self._level_bar.set(lv))

    def _on_talk_clicked(self) -> None:
        if not self._deps_ok:
            self._append_text("❌ Voice dependencies missing. Install with: pip install sounddevice numpy faster-whisper kokoro-onnx\n", "error")
            return
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._interrupt_all()
            return
        if self._transcribing:
            return
        if self._voice.is_recording:
            self._stop_ptt_and_send()
            return
        if self._hands_free_var.get():
            if self._hf_hearing_speech:
                self._voice.force_send_hands_free()
            else:
                # Quick toggle off to mute Hands-Free mic
                self._hands_free_var.set(False)
                self._on_hands_free_toggled()
            return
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
                self.after(0, lambda t=text, e=elapsed: self._on_transcript_ready(t, e))

        def _err(exc):
            self._transcribing = False
            self._voice.set_busy(False)
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(
                    0,
                    lambda msg=err_msg: (
                        self._append_text(f"❌ STT error: {msg}\n", "error"),
                        self._set_state_ui("Idle", self.TEXT_DIM),
                    ),
                )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def on_activated(self) -> None:
        """Auto-start Hands-Free listening when the user opens Brainstorm."""
        if (
            self._hands_free_var.get()
            and self._deps_ok
            and not self._voice.is_hands_free
            and not self._voice.is_recording
        ):
            self._start_hands_free()

    def _on_hands_free_toggled(self) -> None:
        enabled = bool(self._hands_free_var.get())
        config.save({"brainstorm_hands_free": enabled})
        if not self._deps_ok:
            self._hands_free_var.set(False)
            return
        if enabled:
            self._start_hands_free()
        else:
            self._stop_hands_free()

    def _start_hands_free(self) -> None:
        logger = get_voice_logger()
        dev_idx = self._input_dev_map.get(self._mic_var.get())
        try:
            self._hf_hearing_speech = False
            self._voice.set_busy(
                self._generating or self._transcribing or self._voice.is_speaking or self._voice.is_speech_session_active
            )

            def _on_speech_start() -> None:
                self._hf_hearing_speech = True
                if self.winfo_exists():
                    self.after(0, lambda: self._set_state_ui("Hearing you...", self.AMBER))

            self._voice.start_hands_free(
                device_index=dev_idx,
                threshold_getter=lambda: self._vad_prob,
                silence_getter=lambda: self._silence_sec,
                on_level=self._on_level,
                on_speech_start=_on_speech_start,
                on_utterance_audio=self._on_hands_free_utterance,
            )
            logger.info("UI Hands-Free activated: mic=%s prob=%.2f", self._mic_var.get(), self._vad_prob)
            self._set_state_ui("Ready (Just talk)", self.GREEN)
        except Exception as exc:
            logger.exception("UI Hands-Free failed to start")
            self._hands_free_var.set(False)
            self._hf_hearing_speech = False
            self._append_text(f"❌ Hands-free mic error: {exc}\n", "error")
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _stop_hands_free(self) -> None:
        get_voice_logger().info("UI Hands-Free stopped")
        self._hf_hearing_speech = False
        self._voice.stop_hands_free()
        self._level_bar.set(0.0)
        self._level_bar.configure(progress_color=self.GREEN)
        if not self._generating and not self._transcribing and not self._voice.is_speaking:
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _on_hands_free_utterance(self, audio_np: Any) -> None:
        logger = get_voice_logger()
        self._hf_hearing_speech = False
        if self._generating or self._transcribing or self._voice.is_speaking or self._voice.is_speech_session_active:
            logger.info("Skipping hands-free utterance because pipeline is busy")
            return
        self._voice.set_busy(True)
        self._transcribing = True
        logger.info("UI starting hands-free STT: samples=%d model=%s", len(audio_np), self._whisper_var.get())
        if self.winfo_exists():
            self.after(0, lambda: self._set_state_ui("Transcribing...", self.BLUE))
        try:
            text, elapsed = self._voice.transcribe_audio(audio_np, model_size=self._whisper_var.get())
        except Exception as exc:
            logger.exception("UI hands-free STT error")
            self._transcribing = False
            self._voice.set_busy(False)
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(
                    0,
                    lambda msg=err_msg: (
                        self._append_text(f"❌ STT error: {msg}\n", "error"),
                        self._restore_idle_state(),
                    ),
                )
            return
        if self.winfo_exists():
            self.after(0, lambda t=text, e=elapsed: self._on_transcript_ready(t, e))

    def _on_transcript_ready(self, text: str, elapsed: float) -> None:
        logger = get_voice_logger()
        self._transcribing = False
        self._hf_hearing_speech = False
        clean = (text or "").strip()
        if not clean:
            logger.info("Transcript empty after %.2fs; returning to idle", elapsed)
            self._voice.set_busy(False)
            self._restore_idle_state()
            return
        logger.info("Transcript ready (%.2fs, %d chars) -> starting turn", elapsed, len(clean))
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
        if self._active_thread:
            for m in self._active_thread.messages:
                msgs.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def _start_turn(self, user_text: str) -> None:
        model = self._display_to_model.get(self._model_var.get(), "")
        if not model:
            self._append_text("⚠ Select an Ollama model first.\n", "error")
            self._voice.set_busy(False)
            return

        if not self._active_thread:
            self._active_thread = self._store.create_thread(project_path=self._active_project_path, model=model)
            config.save({"brainstorm_active_thread_id": self._active_thread.id})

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
                on_session_done=self._on_speech_session_done,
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

        def _on_chunk(content: str, thinking: str, done: bool, meta: dict[str, Any] | None) -> None:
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
                self.after(0, lambda r=result: self._finish_turn(user_text, model, r, speak_enabled))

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

    def _finish_turn(self, user_text: str, model: str, result: dict[str, Any], speak_enabled: bool) -> None:
        self._generating = False
        self._append_text("\n")
        content = result.get("content", "")
        thinking = result.get("thinking", "")
        aborted = bool(result.get("aborted", False))

        if (content or thinking) and self._active_thread:
            msgs = list(self._active_thread.messages)
            msgs.append({"role": "user", "content": user_text})
            msgs.append({"role": "assistant", "content": content, "thinking": thinking, "model": self._model_var.get()})
            updated = self._store.update_thread(self._active_thread.id, messages=msgs, model=model)
            if updated:
                self._active_thread = updated
            if self._nav_tab == "Projects":
                self._render_nav_content()
            else:
                self._update_context_labels()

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

        if not speak_enabled:
            self._voice.set_busy(False)
            self._restore_idle_state()

    def _turn_error(self, msg: str) -> None:
        self._generating = False
        self._voice.set_busy(False)
        self._append_text(f"\n❌ Error: {msg}\n\n", "error")
        self._restore_idle_state()

    def _on_speaking_changed(self, speaking: bool) -> None:
        def _apply() -> None:
            if not self.winfo_exists():
                return
            if speaking:
                self._voice.set_busy(True)
                self._set_state_ui("Speaking...", self.GREEN)
            elif not self._generating and not self._transcribing and not self._voice.is_recording and not self._voice.is_speech_session_active:
                self._voice.set_busy(False)
                self._restore_idle_state()

        if self.winfo_exists():
            self.after(0, _apply)

    def _on_speech_session_done(self) -> None:
        def _apply() -> None:
            if not self.winfo_exists():
                return
            if not self._generating and not self._transcribing and not self._voice.is_recording:
                self._voice.set_busy(False)
                self._restore_idle_state()

        if self.winfo_exists():
            self.after(0, _apply)

    def _interrupt_all(self) -> None:
        self._stop_event.set()
        self._voice.stop_speaking()
        self._generating = False
        self._voice.set_busy(False)
        self._restore_idle_state()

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
        title = self._active_thread.title if self._active_thread else "Brainstorm Notes"
        lines = [f"# {title}", ""]
        if self._active_project_path:
            lines.append(f"**Project:** `{self._active_project_path}`")
        if self._project_labels:
            lines.append(f"**Context:** {', '.join(self._project_labels)}")
        if self._active_project_path or self._project_labels:
            lines.append("")
        if self._active_thread:
            for msg in self._active_thread.messages:
                role = "You" if msg.get("role") == "user" else (msg.get("model") or "Assistant")
                lines.append(f"## {role}")
                lines.append(str(msg.get("content", "")).strip())
                lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _copy_notes(self) -> None:
        md = self._build_notes_markdown()
        self.clipboard_clear()
        self.clipboard_append(md)
        self._copy_btn.configure(text="✓ Copied!")
        self.after(1500, lambda: self.winfo_exists() and self._copy_btn.configure(text="📋 Copy"))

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
        if self._active_thread:
            updated = self._store.update_thread(self._active_thread.id, messages=[])
            if updated:
                self._active_thread = updated
        self._render_active_thread()
        if self._nav_tab == "Projects":
            self._render_nav_content()

    def shutdown(self) -> None:
        """Cleanly stop hotkeys, microphone streams, and TTS playback."""
        self._stop_event.set()
        self._hotkey.stop()
        self._voice.shutdown()
