"""Single model row/card used in the models list view with launch, nickname, effort, and fork actions."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import format_ctx_short, format_relative_time, truncate
from ollama_gui.views.components.tooltip import ToolTip


def _get_model_icon(model: LocalModel) -> tuple[str, str, str]:
    """Return (icon_symbol, bg_color, text_color) based on family/name/capabilities."""
    name_lower = model.name.lower()
    fam_lower = model.family.lower()
    caps = [c.lower() for c in model.capabilities]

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
        return "👁", "#3b1e54", "#c084fc"
    return "🤖", "#1e293b", "#94a3b8"


class ModelCard(ctk.CTkFrame):
    """A rich card representing one local model with launch controls, badges, and nickname."""

    BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    GREEN = theme.GREEN
    RED = theme.RED
    BLUE = theme.BLUE
    AMBER = theme.AMBER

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
        on_fork: Callable[[LocalModel], None] | None = None,
        on_toggle_favorite: Callable[[str], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            master,
            fg_color=self.BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
            height=88,
            **kwargs,
        )
        self._model = model
        self._on_launch = on_launch
        self._on_chat = on_chat
        self._on_details = on_details
        self._on_delete = on_delete
        self._on_stop = on_stop
        self._on_edit_nickname = on_edit_nickname
        self._on_fork = on_fork
        self._on_toggle_favorite = on_toggle_favorite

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
        avatar.grid(row=0, column=0, rowspan=2, padx=(14, 12), pady=12)
        avatar.pack_propagate(False)

        icon_lbl = ctk.CTkLabel(
            avatar,
            text=icon_sym,
            font=theme.font(22),
            text_color=icon_fg,
            width=46,
            height=46,
            anchor="center",
        )
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        # 2. Main Center Info Frame
        center = ctk.CTkFrame(self, fg_color="transparent")
        center.grid(row=0, column=1, rowspan=2, sticky="nsew", pady=12)
        center.grid_columnconfigure(0, weight=1)

        # Row 1: Nickname / Name + Edit Nickname + Copy buttons
        top_row = ctk.CTkFrame(center, fg_color="transparent")
        top_row.pack(fill="x", anchor="w")

        short_name = truncate(self._model.name, 64)
        is_truncated = short_name != self._model.name

        clickable_widgets: list = [self, avatar, icon_lbl, center, top_row]

        fav_icon = icons.get_icon(
            "star_filled" if self._model.is_favorite else "star",
            size=15,
            tone="amber" if self._model.is_favorite else "dim",
        )
        fav_btn = ctk.CTkButton(
            top_row,
            text="",
            image=fav_icon,
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda: self._on_toggle_favorite and self._on_toggle_favorite(self._model.name),
        )
        fav_btn.pack(side="left", padx=(0, 4))
        ToolTip(fav_btn, "Remove from favorites" if self._model.is_favorite else "Add to favorites")

        if self._model.nickname:
            nick_lbl = ctk.CTkLabel(
                top_row,
                text=self._model.nickname,
                font=theme.font(theme.FONT_BODY_LG, "bold"),
                text_color=self.TEXT,
                anchor="w",
            )
            nick_lbl.pack(side="left")
            clickable_widgets.append(nick_lbl)

            tag_lbl = ctk.CTkLabel(
                top_row,
                text=f"({short_name})",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                anchor="w",
            )
            tag_lbl.pack(side="left", padx=(6, 0))
            clickable_widgets.append(tag_lbl)
            if is_truncated:
                ToolTip(tag_lbl, self._model.name)
        else:
            name_lbl = ctk.CTkLabel(
                top_row,
                text=short_name,
                font=theme.font(theme.FONT_BODY_LG, "bold"),
                text_color=self.TEXT,
                anchor="w",
            )
            name_lbl.pack(side="left")
            clickable_widgets.append(name_lbl)
            if is_truncated:
                ToolTip(name_lbl, self._model.name)

        edit_nick_btn = ctk.CTkButton(
            top_row,
            text="",
            image=icons.get_icon("edit", size=14, tone="dim"),
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda: self._on_edit_nickname and self._on_edit_nickname(self._model.name),
        )
        edit_nick_btn.pack(side="left", padx=(6, 0))
        ToolTip(edit_nick_btn, "Edit nickname")

        self._copy_icon = icons.get_icon("copy", size=14, tone="dim")
        self._check_icon = icons.get_icon("check", size=14, tone="green")
        self._copy_btn = ctk.CTkButton(
            top_row,
            text="",
            image=self._copy_icon,
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=self._copy_model_name,
        )
        self._copy_btn.pack(side="left", padx=(4, 0))
        ToolTip(self._copy_btn, "Copy full model name")

        # Row 2: Badges
        badge_row = ctk.CTkFrame(center, fg_color="transparent")
        badge_row.pack(fill="x", anchor="w", pady=(6, 0))
        clickable_widgets.append(badge_row)

        if self._model.is_running:
            run_pill = ctk.CTkFrame(badge_row, fg_color=theme.GREEN_PILL_BG, corner_radius=4)
            run_pill.pack(side="left", padx=(0, 6))

            ctx_display = ""
            if self._model.active_context_length:
                ctx_k = format_ctx_short(self._model.active_context_length)
                ctx_display = f" · {ctx_k} ctx ({self._model.active_context_length:,} tokens)"

            run_lbl = ctk.CTkLabel(
                run_pill,
                text=f"Running{ctx_display}",
                font=theme.font(theme.FONT_MICRO, "bold"),
                text_color=theme.GREEN_PILL_FG,
            )
            run_lbl.pack(padx=8, pady=2)
            clickable_widgets.extend([run_pill, run_lbl])
        else:
            used_text = (
                f"Used {format_relative_time(self._model.last_used_at)}"
                if self._model.last_used_at
                else "Never used"
            )
            mod_lbl = ctk.CTkLabel(
                badge_row,
                text=used_text,
                font=theme.font(theme.FONT_MICRO),
                text_color=self.TEXT_DIM,
            )
            mod_lbl.pack(side="left", padx=(0, 8))
            ToolTip(mod_lbl, f"Downloaded/modified {format_relative_time(self._model.modified_at)}")
            clickable_widgets.append(mod_lbl)

        size_lbl = ctk.CTkLabel(
            badge_row,
            text=self._model.size_display,
            font=theme.font(theme.FONT_MICRO),
            text_color=self.TEXT_DIM,
        )
        size_lbl.pack(side="left", padx=(0, 8))
        clickable_widgets.append(size_lbl)

        if self._model.parameter_size and self._model.parameter_size != "?":
            clickable_widgets.extend(self._add_badge(badge_row, self._model.parameter_size, theme.SURFACE, self.TEXT_DIM))

        if self._model.quantization and self._model.quantization not in ("?", "unknown"):
            clickable_widgets.extend(self._add_badge(badge_row, self._model.quantization, theme.SURFACE, self.TEXT_DIM))

        if self._model.max_context_length:
            ctx_k = format_ctx_short(self._model.max_context_length)
            clickable_widgets.extend(self._add_badge(badge_row, f"{ctx_k} max ctx", theme.SURFACE, self.BLUE))

        # Configured default effort pill
        saved_cfg = config.get_model_config(self._model.name)
        think_val = saved_cfg.get("think")
        if think_val is not None and think_val != "":
            if isinstance(think_val, bool):
                eff_label = "On" if think_val else "Off"
            else:
                eff_label = str(think_val).capitalize()
            clickable_widgets.extend(self._add_badge(badge_row, f"Effort: {eff_label}", theme.SURFACE, theme.AMBER))

        for cap in self._model.capabilities:
            if cap in ("vision", "tools", "thinking"):
                clickable_widgets.extend(self._add_badge(badge_row, cap.capitalize(), theme.SURFACE, theme.PURPLE))

        # Bind click-to-details on card body
        if self._on_details:
            for w in clickable_widgets:
                try:
                    w.configure(cursor="hand2")
                except Exception:
                    pass
                w.bind("<Button-1>", lambda _e: self._on_details(self._model.name))

        # 3. Action Buttons Frame
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=0, column=2, rowspan=2, padx=(0, 14), pady=12, sticky="e")

        if self._model.is_running:
            ctk.CTkButton(
                actions,
                text="Chat",
                image=icons.get_icon("chat", size=16, tone="on_accent"),
                compound="left",
                width=82,
                height=32,
                corner_radius=6,
                font=theme.font(theme.FONT_CAPTION, "bold"),
                fg_color=theme.GREEN_BTN,
                hover_color=theme.GREEN_BTN_HOVER,
                text_color="#ffffff",
                command=lambda: self._on_chat and self._on_chat(self._model.name),
            ).pack(side="left", padx=2)

            ctk.CTkButton(
                actions,
                text="Stop",
                image=icons.get_icon("stop", size=16, tone="default"),
                compound="left",
                width=74,
                height=32,
                corner_radius=6,
                font=theme.font(theme.FONT_CAPTION),
                fg_color=theme.SURFACE,
                hover_color=self.AMBER,
                text_color=self.TEXT,
                command=lambda: self._on_stop and self._on_stop(self._model.name),
            ).pack(side="left", padx=2)
        else:
            ctk.CTkButton(
                actions,
                text="Launch",
                image=icons.get_icon("play", size=16, tone="on_accent"),
                compound="left",
                width=88,
                height=32,
                corner_radius=6,
                font=theme.font(theme.FONT_CAPTION, "bold"),
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
                text_color="#ffffff",
                command=lambda: self._on_launch and self._on_launch(self._model),
            ).pack(side="left", padx=2)

        if self._on_fork:
            fork_btn = ctk.CTkButton(
                actions,
                text="Variant",
                image=icons.get_icon("variant", size=16, tone="default"),
                compound="left",
                width=84,
                height=32,
                corner_radius=6,
                font=theme.font(theme.FONT_CAPTION),
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT,
                command=lambda: self._on_fork and self._on_fork(self._model),
            )
            fork_btn.pack(side="left", padx=2)
            ToolTip(fork_btn, "Create custom variant")

        ctk.CTkButton(
            actions,
            text="Details",
            image=icons.get_icon("eye", size=16, tone="default"),
            compound="left",
            width=82,
            height=32,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._on_details and self._on_details(self._model.name),
        ).pack(side="left", padx=2)

        ctk.CTkButton(
            actions,
            text="Delete",
            image=icons.get_icon("trash", size=16, tone="on_accent"),
            compound="left",
            width=82,
            height=32,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION),
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
            text_color="#ffffff",
            command=lambda: self._on_delete and self._on_delete(self._model.name),
        ).pack(side="left", padx=2)

    def _add_badge(self, parent, text: str, bg, fg) -> list:
        f = ctk.CTkFrame(parent, fg_color=bg, corner_radius=4)
        f.pack(side="left", padx=(0, 6))
        lbl = ctk.CTkLabel(
            f,
            text=text,
            font=theme.font(theme.FONT_MICRO),
            text_color=fg,
        )
        lbl.pack(padx=6, pady=2)
        return [f, lbl]

    def _copy_model_name(self) -> None:
        """Copy model's full name to clipboard with brief visual confirmation."""
        try:
            self.clipboard_clear()
            self.clipboard_append(self._model.name)
            self.update()
        except Exception:
            pass
        self._copy_btn.configure(image=self._check_icon)
        self.after(
            1500,
            lambda: self.winfo_exists() and self._copy_btn.configure(image=self._copy_icon),
        )
