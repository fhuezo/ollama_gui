"""Modal dialog for launching/preloading a model with custom context, keep-alive, and effort."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import estimate_vram_bytes, format_bytes, format_ctx_short
from ollama_gui.utils.hardware import get_gpu_info
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.tooltip import ToolTip


class LaunchDialog(ctk.CTkToplevel):
    """Launch & Preload dialog: configure num_ctx, keep_alive, and default effort before running."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    AMBER = theme.AMBER

    KEEP_ALIVE_OPTIONS: dict[str, str | int] = {
        "5 minutes": "5m",
        "30 minutes": "30m",
        "1 hour (Recommended)": "1h",
        "4 hours": "4h",
        "24 hours": "24h",
        "Indefinite / Always Loaded": -1,
    }

    EFFORT_CHOICES = ["Auto / Inherit", "Off", "On", "Low", "Medium", "High"]

    def __init__(
        self,
        master,
        model_name: str,
        manager: ModelManager,
        nickname: str = "",
        max_context: int | None = None,
        model_size: int = 0,
        parameter_size: str = "",
        on_launched: Callable[[str, bool], None] | None = None,
    ) -> None:
        """*on_launched(model_name, open_chat)* callback upon launch completion."""
        super().__init__(master)
        self.title("Launch & Preload Model")
        self.resizable(False, False)
        self.configure(fg_color=self.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: not self._launching and self.destroy())

        self._model_name = model_name
        self._manager = manager
        self._nickname = nickname or config.get_nickname(model_name)
        self._max_context = max_context
        self._model_size = model_size
        self._parameter_size = parameter_size
        self._on_launched = on_launched
        self._launching = False
        self._gpu_vram_mb: int | None = None
        self._kv_bytes_per_token: int | None = None
        self._cpu_resident_bytes: int = 0
        self._kv_cache_profile: dict[str, int] | None = None

        self._saved_cfg = config.get_model_config(model_name)
        self._build()
        theme.center_window(self, master, 580, 680)
        self._probe_gpu_async()
        self._probe_details_async()

    def _probe_details_async(self) -> None:
        def _probe():
            return self._manager.get_model_details(self._model_name)

        def _done(details):
            if not details or not self.winfo_exists():
                return

            def _apply():
                if not self.winfo_exists():
                    return
                self._kv_bytes_per_token = details.kv_bytes_per_token
                self._cpu_resident_bytes = details.cpu_resident_bytes
                self._kv_cache_profile = details.kv_cache_profile
                if not self._max_context and details.context_length:
                    self._max_context = details.context_length
                self._update_vram_estimate()

            self.after(0, _apply)

        run_in_thread(_probe, on_success=_done)

    def _probe_gpu_async(self) -> None:
        def _probe():
            gpus = get_gpu_info()
            if gpus:
                return sum(g.vram_total_mb for g in gpus)
            return None

        def _done(total_mb):
            if self.winfo_exists() and total_mb:
                self._gpu_vram_mb = total_mb
                self.after(0, lambda: self.winfo_exists() and self._update_vram_estimate())

        run_in_thread(_probe, on_success=_done)

    def _build(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(18, 10))

        title = f"  Launch: {self._nickname}" if self._nickname else "  Launch Model"
        ctk.CTkLabel(
            header,
            text=title,
            image=icons.get_icon("play", size=18, tone="blue"),
            compound="left",
            font=theme.font(18, "bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text=self._model_name,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        card = ctk.CTkFrame(
            self,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.pack(fill="both", expand=True, padx=24, pady=(0, 12))

        # 1. Context Window Setting
        ctx_section = ctk.CTkFrame(card, fg_color="transparent")
        ctx_section.pack(fill="x", padx=20, pady=(14, 10))

        ctx_hdr = ctk.CTkFrame(ctx_section, fg_color="transparent")
        ctx_hdr.pack(fill="x")

        ctk.CTkLabel(
            ctx_hdr,
            text="Context Window (num_ctx)",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=self.TEXT,
        ).pack(side="left")

        if self._max_context:
            ctx_k = format_ctx_short(self._max_context)
            max_lbl = f"Max architecture: {self._max_context:,} ({ctx_k})"
            ctk.CTkLabel(
                ctx_hdr,
                text=max_lbl,
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.AMBER,
            ).pack(side="right")

        ctk.CTkLabel(
            ctx_section,
            text="Pick a preset or enter any custom token count for VSCode & Chat.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 6))

        saved_ctx = int(self._saved_cfg.get("num_ctx") or config.get_model_context(self._model_name, default=8192))
        ctx_choices = [
            "2048 (2k)",
            "4096 (4k)",
            "8192 (8k - Recommended)",
            "16384 (16k)",
            "32768 (32k)",
            "65536 (64k)",
            "131072 (128k)",
        ]
        matching = [c for c in ctx_choices if c.startswith(f"{saved_ctx} ")]
        initial_choice = matching[0] if matching else str(saved_ctx)

        self._ctx_var = ctk.StringVar(value=initial_choice)
        self._ctx_var.trace_add("write", lambda *_: self._update_vram_estimate())
        self._ctx_menu = ctk.CTkComboBox(
            ctx_section,
            variable=self._ctx_var,
            values=ctx_choices,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            border_color=theme.BORDER_STRONG,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._update_vram_estimate(),
        )
        self._ctx_menu.pack(fill="x")

        self._vram_est_lbl = ctk.CTkLabel(
            ctx_section,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._vram_est_lbl.pack(anchor="w", pady=(6, 0))

        # Separator
        ctk.CTkFrame(card, height=1, fg_color=self.BORDER).pack(fill="x", padx=16, pady=6)

        # 2. Keep-Alive Duration
        keep_section = ctk.CTkFrame(card, fg_color="transparent")
        keep_section.pack(fill="x", padx=20, pady=(4, 10))

        ctk.CTkLabel(
            keep_section,
            text="Keep in Memory Duration",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w")

        ctk.CTkLabel(
            keep_section,
            text="How long the model stays loaded in VRAM waiting for requests.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 6))

        saved_ka = self._saved_cfg.get("keep_alive", "1h")
        initial_ka_label = "1 hour (Recommended)"
        for lbl, val in self.KEEP_ALIVE_OPTIONS.items():
            if val == saved_ka:
                initial_ka_label = lbl
                break

        self._keep_alive_var = ctk.StringVar(value=initial_ka_label)
        ctk.CTkOptionMenu(
            keep_section,
            variable=self._keep_alive_var,
            values=list(self.KEEP_ALIVE_OPTIONS.keys()),
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).pack(fill="x")

        # Separator
        ctk.CTkFrame(card, height=1, fg_color=self.BORDER).pack(fill="x", padx=16, pady=6)

        # 3. Default Reasoning / Thinking Effort
        eff_section = ctk.CTkFrame(card, fg_color="transparent")
        eff_section.pack(fill="x", padx=20, pady=(4, 12))

        ctk.CTkLabel(
            eff_section,
            text="Default Reasoning / Thinking Effort",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=self.TEXT,
        ).pack(anchor="w")

        ctk.CTkLabel(
            eff_section,
            text="Saved default effort used by Chat & Benchmark (for thinking-capable models).",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        ).pack(anchor="w", pady=(2, 6))

        saved_think = self._saved_cfg.get("think")
        initial_eff = "Auto / Inherit"
        if isinstance(saved_think, bool):
            initial_eff = "On" if saved_think else "Off"
        elif isinstance(saved_think, str) and saved_think.capitalize() in self.EFFORT_CHOICES:
            initial_eff = saved_think.capitalize()

        self._effort_var = ctk.StringVar(value=initial_eff)
        ctk.CTkOptionMenu(
            eff_section,
            variable=self._effort_var,
            values=self.EFFORT_CHOICES,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        ).pack(fill="x")

        # Save as preferred defaults checkbox
        self._save_pref_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            eff_section,
            text="Remember context, keep-alive, and effort defaults for this model",
            variable=self._save_pref_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            border_color=theme.BORDER_STRONG,
            corner_radius=4,
            height=20,
        ).pack(anchor="w", pady=(10, 0))

        # Disable mmap checkbox (Windows RAM Saver)
        self._disable_mmap_var = ctk.BooleanVar(value=bool(config.get("disable_mmap")))
        mmap_chk = ctk.CTkCheckBox(
            eff_section,
            text="Disable mmap (prevent duplicate RAM usage on Windows)",
            variable=self._disable_mmap_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            fg_color=self.BLUE,
            hover_color=theme.BLUE_HOVER,
            border_color=theme.BORDER_STRONG,
            corner_radius=4,
            height=20,
        )
        mmap_chk.pack(anchor="w", pady=(6, 0))
        ToolTip(
            mmap_chk,
            "On Windows, Ollama otherwise memory-maps the GGUF file and caches a duplicate copy "
            "of the weights in system RAM alongside GPU VRAM. Disabling mmap saves system RAM "
            "and speeds up model loading.",
        )

        # Status / Feedback label
        self._status_label = ctk.CTkLabel(
            self,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.GREEN,
        )
        self._status_label.pack(pady=(0, 4))

        # Bottom Buttons
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=24, pady=(0, 18))

        self._cancel_btn = ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=80,
            height=38,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self.destroy,
        )
        self._cancel_btn.pack(side="left")

        self._chat_btn = ctk.CTkButton(
            btn_row,
            text="Launch & Chat",
            image=icons.get_icon("chat", size=15, tone="default"),
            compound="left",
            height=38,
            corner_radius=8,
            fg_color=theme.SURFACE,
            border_color=self.BLUE,
            border_width=1,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._do_launch(open_chat=True),
        )
        self._chat_btn.pack(side="right", padx=(8, 0))

        self._launch_btn = ctk.CTkButton(
            btn_row,
            text="Load for VSCode",
            image=icons.get_icon("automations", size=15, tone="on_accent"),
            compound="left",
            height=38,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._do_launch(open_chat=False),
        )
        self._launch_btn.pack(side="right")

        self._update_vram_estimate()

    def _parse_selected_ctx(self) -> int | None:
        raw = self._ctx_var.get().strip()
        if not raw:
            return None
        token = raw.split()[0].replace(",", "")
        try:
            val = int(token)
            return val if val > 0 else None
        except ValueError:
            return None

    def _update_vram_estimate(self) -> None:
        num_ctx = self._parse_selected_ctx()
        if not num_ctx:
            self._vram_est_lbl.configure(
                text="⚠ Enter a positive integer for num_ctx.",
                text_color=self.AMBER,
            )
            return

        warnings: list[str] = []
        if self._max_context and num_ctx > self._max_context:
            warnings.append(f"exceeds max {self._max_context:,}")

        if self._model_size > 0:
            est_bytes = estimate_vram_bytes(
                self._model_size,
                num_ctx,
                self._parameter_size,
                kv_bytes_per_token=self._kv_bytes_per_token,
                cpu_resident_bytes=self._cpu_resident_bytes,
                kv_cache_profile=self._kv_cache_profile,
            )
            est_str = f"~{format_bytes(est_bytes)} est. VRAM"
            if self._cpu_resident_bytes > 0:
                est_str += f" (+ ~{format_bytes(self._cpu_resident_bytes)} CPU RAM)"
            if self._gpu_vram_mb and est_bytes > self._gpu_vram_mb * 1024 * 1024:
                warnings.append(f"may spill to CPU (GPU: {self._gpu_vram_mb / 1024:.1f} GB)")
        else:
            est_str = f"Context: {num_ctx:,} tokens"

        if warnings:
            self._vram_est_lbl.configure(
                text=f"⚠ {est_str} · {', '.join(warnings)}",
                text_color=self.AMBER,
            )
        else:
            self._vram_est_lbl.configure(
                text=f"💾 {est_str}",
                text_color=self.TEXT_DIM,
            )

    def _parse_effort_value(self) -> Any:
        choice = self._effort_var.get()
        if choice == "Auto / Inherit":
            return None
        if choice == "Off":
            return "off"
        if choice == "On":
            return "on"
        return choice.lower()

    def _do_launch(self, open_chat: bool = False) -> None:
        if self._launching:
            return

        num_ctx = self._parse_selected_ctx()
        if not num_ctx:
            self._status_label.configure(text="❌ Invalid context window size.", text_color=theme.RED)
            return

        keep_alive = self.KEEP_ALIVE_OPTIONS.get(self._keep_alive_var.get(), "1h")
        effort = self._parse_effort_value()

        if self._save_pref_var.get():
            partial: dict[str, Any] = {
                "num_ctx": num_ctx,
                "keep_alive": keep_alive,
                "think": effort,
            }
            config.update_model_config(self._model_name, partial)

        # Pass saved sampling options if configured, plus explicit use_mmap toggle
        extra_opts: dict[str, Any] = {
            "use_mmap": not bool(self._disable_mmap_var.get()),
        }
        for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "num_predict"):
            if k in self._saved_cfg:
                extra_opts[k] = self._saved_cfg[k]

        self._launching = True
        self._launch_btn.configure(state="disabled", text="Loading weights...", image=None)
        self._chat_btn.configure(state="disabled")
        self._cancel_btn.configure(state="disabled")
        self._status_label.configure(
            text="Preloading model weights & allocating VRAM...",
            text_color=self.BLUE,
        )

        def _work():
            return self._manager.launch_model(
                name=self._model_name,
                num_ctx=num_ctx,
                keep_alive=keep_alive,
                options=extra_opts,
            )

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._launch_succeeded(open_chat))

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._launch_failed(str(exc)))

        run_in_thread(_work, on_success=_on_done, on_error=_on_error)

    def _launch_succeeded(self, open_chat: bool) -> None:
        if not self.winfo_exists():
            return
        self._status_label.configure(
            text="✅ Model loaded successfully into VRAM!",
            text_color=self.GREEN,
        )
        if self._on_launched:
            self._on_launched(self._model_name, open_chat)
        self.after(550, lambda: self.winfo_exists() and self.destroy())

    def _launch_failed(self, error_msg: str) -> None:
        if not self.winfo_exists():
            return
        self._launching = False
        self._launch_btn.configure(
            state="normal",
            text="Load for VSCode",
            image=icons.get_icon("automations", size=15, tone="on_accent"),
        )
        self._chat_btn.configure(state="normal")
        self._cancel_btn.configure(state="normal")
        self._status_label.configure(
            text=f"❌ Error: {error_msg}",
            text_color=theme.RED,
        )
