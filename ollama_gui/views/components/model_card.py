"""Single model row/card used in the models list view with launch, nickname, and badges."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.utils.formatting import format_bytes, format_relative_time


def _get_model_icon(model: LocalModel) -> tuple[str, str, str]:
    """Return (icon_symbol, bg_color, text_color) based on family/name/capabilities."""
    name_lower = model.name.lower()
    fam_lower = model.family.lower()
    caps = [c.lower() for c in model.capabilities]

    # Prioritize model architecture / primary identity
    if "coder" in name_lower or "code" in name_lower or "godot" in name_lower:
        return "💻", "#0f3747", "#38bdf8"
    if "qwen" in fam_lower or "qwen" in name_lower:
        return "⚡", "#172554", "#60a5fa"
    if "llama" in fam_lower or "llama" in name_lower:
        return "🦙", "#451a03", "#fbbf24"
    if "mistral" in fam_lower or "devstral" in name_lower or "mistral" in name_lower:
        return "🔮", "#4c0519", "#f43f5e"
    if "deepseek" in name_lower:
        return "🧠", "#064e3b", "#34d399"
    if "gemma" in fam_lower or "gemma" in name_lower:
        return "💎", "#312e81", "#a5b4fc"
    if "vision" in caps or "vision" in name_lower:
        return "👁️", "#3b1e54", "#c084fc"
    return "🤖", "#1e293b", "#94a3b8"


class ModelCard(ctk.CTkFrame):
    """A rich card representing one local model with launch controls, badges, and nickname."""

    BG = "#111827"
    BORDER = "#1f2937"
    TEXT = "#f8fafc"
    TEXT_DIM = "#94a3b8"
    GREEN = "#10b981"
    RED = "#ef4444"
    BLUE = "#3b82f6"
    AMBER = "#f59e0b"

    def __init__(
        self,
        master,
        model: LocalModel,
        on_launch: Callable[[LocalModel], None] | None = None,
        on_chat: Callable[[str], None] | None = None,
        on_details: Callable[[str], None] | None = None,
        on_delete: Callable[[str], None] | None = None,
        on_stop: Callable[[str], None] | None = None,
        on_edit_nickname: Callable[[str], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            master,
            fg_color=self.BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
            height=76,
            **kwargs,
        )
        self.grid_propagate(False)
        self._model = model
        self._on_launch = on_launch
        self._on_chat = on_chat
        self._on_details = on_details
        self._on_delete = on_delete
        self._on_stop = on_stop
        self._on_edit_nickname = on_edit_nickname

        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(1, weight=1)

        # 1. Left Avatar Icon (pixel-centered)
        icon_sym, icon_bg, icon_fg = _get_model_icon(self._model)
        avatar = ctk.CTkFrame(
            self,
            width=46,
            height=46,
            fg_color=icon_bg,
            corner_radius=8,
            border_width=1,
            border_color=self.BORDER,
        )
        avatar.grid(row=0, column=0, rowspan=2, padx=(14, 12), pady=15)
        avatar.pack_propagate(False)

        icon_lbl = ctk.CTkLabel(
            avatar,
            text=icon_sym,
            font=ctk.CTkFont(size=22),
            text_color=icon_fg,
            width=46,
            height=46,
            anchor="center",
        )
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        # 2. Main Center Info Frame
        center = ctk.CTkFrame(self, fg_color="transparent")
        center.grid(row=0, column=1, rowspan=2, sticky="nsew", pady=10)
        center.grid_columnconfigure(0, weight=1)

        # Row 1: Nickname / Name + Edit Nickname button
        top_row = ctk.CTkFrame(center, fg_color="transparent")
        top_row.pack(fill="x", anchor="w")

        if self._model.nickname:
            # Display Nickname in bold, original tag adjacent
            ctk.CTkLabel(
                top_row,
                text=self._model.nickname,
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(side="left")

            ctk.CTkLabel(
                top_row,
                text=f"({self._model.name})",
                font=ctk.CTkFont(size=11),
                text_color=self.TEXT_DIM,
                anchor="w",
            ).pack(side="left", padx=(6, 0))
        else:
            ctk.CTkLabel(
                top_row,
                text=self._model.name,
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=self.TEXT,
                anchor="w",
            ).pack(side="left")

        # Edit nickname button (✎)
        edit_nick_btn = ctk.CTkButton(
            top_row,
            text="✎",
            width=22,
            height=20,
            corner_radius=4,
            fg_color="transparent",
            hover_color="#334155",
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
            command=lambda: self._on_edit_nickname and self._on_edit_nickname(self._model.name),
        )
        edit_nick_btn.pack(side="left", padx=(6, 0))

        # Row 2: Badges (Param size, Quantization, Context Window, Running status, Disk size)
        badge_row = ctk.CTkFrame(center, fg_color="transparent")
        badge_row.pack(fill="x", anchor="w", pady=(4, 0))

        # Running status pill or modified time
        if self._model.is_running:
            run_pill = ctk.CTkFrame(badge_row, fg_color="#064e3b", corner_radius=4)
            run_pill.pack(side="left", padx=(0, 6))

            ctx_display = ""
            if self._model.active_context_length:
                ctx_k = self._model.active_context_length // 1024 if self._model.active_context_length >= 1024 else self._model.active_context_length
                ctx_display = f" · {ctx_k}k ctx ({self._model.active_context_length:,} tokens)"

            ctk.CTkLabel(
                run_pill,
                text=f"⚡ Running{ctx_display}",
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color="#34d399",
            ).pack(padx=8, pady=2)
        else:
            mod_text = format_relative_time(self._model.modified_at)
            ctk.CTkLabel(
                badge_row,
                text=mod_text,
                font=ctk.CTkFont(size=11),
                text_color=self.TEXT_DIM,
            ).pack(side="left", padx=(0, 8))

        # Size pill
        ctk.CTkLabel(
            badge_row,
            text=self._model.size_display,
            font=ctk.CTkFont(size=11),
            text_color=self.TEXT_DIM,
        ).pack(side="left", padx=(0, 8))

        # Parameters badge (e.g. 26.9B, 9B)
        if self._model.parameter_size and self._model.parameter_size != "?":
            self._add_badge(badge_row, self._model.parameter_size, "#1e293b", "#94a3b8")

        # Quantization badge (e.g. Q4_K_M)
        if self._model.quantization and self._model.quantization not in ("?", "unknown"):
            self._add_badge(badge_row, self._model.quantization, "#1e293b", "#94a3b8")

        # Max Context Window badge
        if self._model.max_context_length:
            ctx_k = self._model.max_context_length // 1024 if self._model.max_context_length >= 1024 else self._model.max_context_length
            self._add_badge(badge_row, f"{ctx_k}k max ctx", "#1e293b", self.BLUE)

        # Capabilities badges (Vision, Tools)
        for cap in self._model.capabilities:
            if cap in ("vision", "tools", "thinking"):
                self._add_badge(badge_row, cap.capitalize(), "#1e293b", "#c084fc")

        # 3. Action Buttons Frame
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=0, column=2, rowspan=2, padx=(0, 14), sticky="e")

        if self._model.is_running:
            # Chat button
            ctk.CTkButton(
                actions,
                text="💬 Chat",
                width=68,
                height=28,
                corner_radius=6,
                font=ctk.CTkFont(size=11, weight="bold"),
                fg_color=self.BLUE,
                hover_color="#2563eb",
                command=lambda: self._on_chat and self._on_chat(self._model.name),
            ).pack(side="left", padx=2)

            # Stop button
            ctk.CTkButton(
                actions,
                text="⏹ Stop",
                width=62,
                height=28,
                corner_radius=6,
                font=ctk.CTkFont(size=11),
                fg_color="#334155",
                hover_color=self.AMBER,
                command=lambda: self._on_stop and self._on_stop(self._model.name),
            ).pack(side="left", padx=2)
        else:
            # Launch button
            ctk.CTkButton(
                actions,
                text="▶ Launch",
                width=74,
                height=28,
                corner_radius=6,
                font=ctk.CTkFont(size=11, weight="bold"),
                fg_color=self.BLUE,
                hover_color="#2563eb",
                command=lambda: self._on_launch and self._on_launch(self._model),
            ).pack(side="left", padx=2)

        # Details button
        ctk.CTkButton(
            actions,
            text="Details",
            width=62,
            height=28,
            corner_radius=6,
            font=ctk.CTkFont(size=11),
            fg_color="#1e293b",
            hover_color="#334155",
            command=lambda: self._on_details and self._on_details(self._model.name),
        ).pack(side="left", padx=2)

        # Delete button
        ctk.CTkButton(
            actions,
            text="Delete",
            width=58,
            height=28,
            corner_radius=6,
            font=ctk.CTkFont(size=11),
            fg_color="#1e293b",
            hover_color=self.RED,
            command=lambda: self._on_delete and self._on_delete(self._model.name),
        ).pack(side="left", padx=2)

    def _add_badge(self, parent, text: str, bg: str, fg: str) -> None:
        f = ctk.CTkFrame(parent, fg_color=bg, corner_radius=4)
        f.pack(side="left", padx=(0, 6))
        ctk.CTkLabel(
            f,
            text=text,
            font=ctk.CTkFont(size=10),
            text_color=fg,
        ).pack(padx=6, pady=1)
