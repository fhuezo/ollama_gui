"""Models list view — list, search, sort, launch, fork variants, pull, and delete."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.confirmation_dialog import ConfirmationDialog
from ollama_gui.views.components.launch_dialog import LaunchDialog
from ollama_gui.views.components.model_card import ModelCard
from ollama_gui.views.components.nickname_dialog import NicknameDialog
from ollama_gui.views.components.tooltip import ToolTip
from ollama_gui.views.pull_dialog import PullDialog

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class ModelsView(ctk.CTkFrame):
    """Primary model management screen with search, sort, variant builder, launch, and pull."""

    BG = theme.BG
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE

    SORT_OPTIONS = [
        "Running First",
        "Favorites First",
        "Last Used (Recent)",
        "Least Used (Stale)",
        "Name",
        "Size (Largest)",
        "Modified (Newest)",
    ]

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._models: list[LocalModel] = []
        self._filter_text = ""
        self._favorites_only = False
        self._load_error: str | None = None
        self._loading = False
        self._build()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Top bar: title + search + clear + sort + refresh + create variant + pull
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 8))
        top.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            top,
            text="Models",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w")

        search_wrap = ctk.CTkFrame(top, fg_color="transparent")
        search_wrap.grid(row=0, column=1, padx=12, sticky="ew")
        search_wrap.grid_columnconfigure(0, weight=1)

        self._search_var = ctk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._on_filter_changed())
        search = ctk.CTkEntry(
            search_wrap,
            placeholder_text="Filter by name or nickname...",
            textvariable=self._search_var,
            height=36,
            corner_radius=8,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            placeholder_text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_BODY),
        )
        search.grid(row=0, column=0, sticky="ew")

        self._clear_search_btn = ctk.CTkButton(
            search_wrap,
            text="",
            image=icons.get_icon("close", size=14, tone="dim"),
            width=30,
            height=30,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda: self._search_var.set(""),
        )
        ToolTip(self._clear_search_btn, "Clear search filter")

        right_ctrls = ctk.CTkFrame(top, fg_color="transparent")
        right_ctrls.grid(row=0, column=2, sticky="e")

        self._star_off_icon = icons.get_icon("star", size=15, tone="dim")
        self._star_on_icon = icons.get_icon("star_filled", size=15, tone="amber")
        self._fav_filter_btn = ctk.CTkButton(
            right_ctrls,
            text="Favorites",
            image=self._star_off_icon,
            compound="left",
            width=106,
            height=36,
            corner_radius=8,
            fg_color=theme.CARD_BG,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
            command=self._toggle_favorites_filter,
        )
        self._fav_filter_btn.pack(side="left", padx=(0, 6))
        ToolTip(self._fav_filter_btn, "Show starred favorites only")

        saved_sort = config.get("models_sort_order")
        initial_sort = saved_sort if saved_sort in self.SORT_OPTIONS else "Running First"
        self._sort_var = ctk.StringVar(value=initial_sort)
        ctk.CTkOptionMenu(
            right_ctrls,
            variable=self._sort_var,
            values=self.SORT_OPTIONS,
            width=165,
            height=36,
            corner_radius=8,
            fg_color=theme.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_sort_changed,
        ).pack(side="left", padx=(0, 6))

        refresh_btn = ctk.CTkButton(
            right_ctrls,
            text="",
            image=icons.get_icon("refresh", size=16, tone="default"),
            width=36,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self.refresh,
        )
        refresh_btn.pack(side="left", padx=(0, 6))
        ToolTip(refresh_btn, "Refresh model list")

        ctk.CTkButton(
            right_ctrls,
            text="Create Variant",
            image=icons.get_icon("variant", size=16, tone="default"),
            compound="left",
            width=136,
            height=36,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: self._app.open_create_model_dialog(),
        ).pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            right_ctrls,
            text="Pull Model",
            image=icons.get_icon("download", size=16, tone="on_accent"),
            compound="left",
            width=120,
            height=36,
            corner_radius=8,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            command=self._open_pull_dialog,
        ).pack(side="left")

        # Inline error banner (hidden by default)
        self._error_banner = ctk.CTkFrame(self, fg_color=theme.SURFACE, corner_radius=8, border_width=1, border_color=theme.RED)
        self._error_banner_lbl = ctk.CTkLabel(
            self._error_banner,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.RED,
        )
        self._error_banner_lbl.pack(side="left", padx=12, pady=6)
        ctk.CTkButton(
            self._error_banner,
            text="Dismiss",
            width=70,
            height=24,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda: self._error_banner.grid_forget(),
        ).pack(side="right", padx=8, pady=6)

        # Scrollable model list
        self._scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent",
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._scroll.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self._scroll.grid_columnconfigure(0, weight=1)

    def _show_action_error(self, msg: str) -> None:
        self._error_banner_lbl.configure(text=msg)
        self._error_banner.grid(row=1, column=0, sticky="ew", padx=24, pady=(0, 8))

    def _on_filter_changed(self) -> None:
        if self._search_var.get():
            self._clear_search_btn.grid(row=0, column=1, padx=(4, 0))
        else:
            self._clear_search_btn.grid_forget()
        self._apply_filter()

    def refresh(self) -> None:
        """Reload the model list from Ollama."""
        self._loading = True
        self._load_error = None
        if not self._models:
            self._apply_filter()

        def _fetch():
            return self._manager.refresh_models()

        def _on_done(models):
            if self.winfo_exists():
                self.after(0, lambda: self._set_models(models))

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._set_error(str(exc)))

        run_in_thread(_fetch, on_success=_on_done, on_error=_on_error)

    def _set_models(self, models: list[LocalModel]) -> None:
        self._loading = False
        self._load_error = None
        self._models = models
        self._apply_filter()

    def _set_error(self, error_msg: str) -> None:
        self._loading = False
        self._load_error = error_msg
        self._models = []
        self._apply_filter()

    def _on_sort_changed(self, value: str) -> None:
        config.save({"models_sort_order": value})
        self._apply_filter()

    def _toggle_favorites_filter(self) -> None:
        self._favorites_only = not self._favorites_only
        if self._favorites_only:
            self._fav_filter_btn.configure(
                image=self._star_on_icon,
                fg_color=theme.SURFACE,
                border_color=theme.AMBER,
                text_color=theme.AMBER,
            )
        else:
            self._fav_filter_btn.configure(
                image=self._star_off_icon,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                text_color=self.TEXT_DIM,
            )
        self._apply_filter()

    def _toggle_favorite(self, name: str) -> None:
        new_state = config.toggle_favorite(name)
        for m in self._models:
            if m.name == name:
                m.is_favorite = new_state
        self._apply_filter()

    def _sort_models(self, items: list[LocalModel]) -> list[LocalModel]:
        mode = self._sort_var.get()
        if mode == "Favorites First":
            return sorted(items, key=lambda m: (not m.is_favorite, not m.is_running, (m.nickname or m.name).lower()))
        if mode == "Last Used (Recent)":
            by_name = sorted(items, key=lambda m: (m.nickname or m.name).lower())
            return sorted(by_name, key=lambda m: (bool(m.last_used_at), m.last_used_at or ""), reverse=True)
        if mode == "Least Used (Stale)":
            return sorted(items, key=lambda m: (bool(m.last_used_at), m.last_used_at or "", (m.nickname or m.name).lower()))
        if mode == "Name":
            return sorted(items, key=lambda m: (m.nickname or m.name).lower())
        if mode == "Size (Largest)":
            return sorted(items, key=lambda m: m.size, reverse=True)
        if mode == "Modified (Newest)":
            return sorted(items, key=lambda m: m.modified_at or "", reverse=True)
        # Running First
        return sorted(items, key=lambda m: (not m.is_running, not m.is_favorite, (m.nickname or m.name).lower()))

    def _apply_filter(self) -> None:
        self._filter_text = self._search_var.get().lower().strip()

        for w in self._scroll.winfo_children():
            w.destroy()

        if self._loading and not self._models:
            ctk.CTkLabel(
                self._scroll,
                text="Loading models from Ollama...",
                font=theme.font(theme.FONT_BODY_LG),
                text_color=self.TEXT_DIM,
            ).pack(pady=40)
            return

        if self._load_error:
            err_box = ctk.CTkFrame(self._scroll, fg_color=theme.CARD_BG, corner_radius=10, border_width=1, border_color=theme.BORDER)
            err_box.pack(pady=30, padx=24)
            ctk.CTkLabel(
                err_box,
                text="Could not connect to Ollama",
                font=theme.font(theme.FONT_SUBHEAD, "bold"),
                text_color=theme.RED,
            ).pack(padx=24, pady=(18, 6))
            ctk.CTkLabel(
                err_box,
                text=self._load_error,
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                wraplength=460,
            ).pack(padx=24, pady=(0, 12))
            ctk.CTkButton(
                err_box,
                text="Retry",
                image=icons.get_icon("refresh", size=16, tone="on_accent"),
                compound="left",
                width=110,
                height=34,
                font=theme.font(theme.FONT_CAPTION, "bold"),
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
                text_color="#ffffff",
                command=self.refresh,
            ).pack(pady=(0, 18))
            return

        filtered = (
            [
                m
                for m in self._models
                if (
                    self._filter_text in m.name.lower()
                    or (m.nickname and self._filter_text in m.nickname.lower())
                )
            ]
            if self._filter_text
            else list(self._models)
        )
        if self._favorites_only:
            filtered = [m for m in filtered if m.is_favorite]
        filtered = self._sort_models(filtered)

        if not filtered:
            if self._favorites_only:
                msg = (
                    "No matching favorite models found."
                    if self._filter_text
                    else "No favorite models yet. Star any model to pin it here!"
                )
            elif self._filter_text:
                msg = "No matching models found."
            else:
                msg = "No models installed. Pull one to get started!"
            ctk.CTkLabel(
                self._scroll,
                text=msg,
                font=theme.font(theme.FONT_BODY_LG),
                text_color=self.TEXT_DIM,
            ).pack(pady=40)
            return

        for model in filtered:
            card = ModelCard(
                self._scroll,
                model=model,
                on_launch=self._open_launch_dialog,
                on_chat=self._open_chat,
                on_details=self._show_details,
                on_delete=self._confirm_delete,
                on_stop=self._stop_model,
                on_edit_nickname=self._open_nickname_dialog,
                on_fork=self._open_fork_dialog,
                on_toggle_favorite=self._toggle_favorite,
            )
            card.pack(fill="x", pady=4, padx=4)

    def _open_launch_dialog(self, model: LocalModel) -> None:
        LaunchDialog(
            self,
            model_name=model.name,
            manager=self._manager,
            nickname=model.nickname,
            max_context=model.max_context_length,
            model_size=model.size,
            parameter_size=model.parameter_size,
            on_launched=self._on_model_launched,
        )

    def _open_fork_dialog(self, model: LocalModel) -> None:
        self._app.open_create_model_dialog(base_model=model.name)

    def _on_model_launched(self, model_name: str, open_chat: bool) -> None:
        self.refresh()
        self._app.refresh_status()
        if open_chat:
            self._open_chat(model_name)

    def _open_chat(self, name: str) -> None:
        self._app.navigate("Chat")
        chat_view = self._app._views.get("Chat")
        if chat_view and hasattr(chat_view, "select_model"):
            chat_view.select_model(name)

    def _open_nickname_dialog(self, name: str) -> None:
        model = next((m for m in self._models if m.name == name), None)
        current_nick = model.nickname if model else ""
        NicknameDialog(
            self,
            model_name=name,
            current_nickname=current_nick,
            on_saved=lambda *_: self.refresh(),
        )

    def _show_details(self, name: str) -> None:
        self._app.show_model_detail(name)

    def _confirm_delete(self, name: str) -> None:
        ConfirmationDialog(
            self,
            title="Delete Model",
            message=f"Are you sure you want to delete '{name}'?\n\nThis action cannot be undone.",
            confirm_text="Delete",
            on_confirm=lambda: self._do_delete(name),
            danger=True,
        )

    def _do_delete(self, name: str) -> None:
        def _delete():
            self._manager.delete_model(name)

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, self.refresh)
                self.after(0, self._app.refresh_status)

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._show_action_error(f"Delete failed: {exc}"))

        run_in_thread(_delete, on_success=_on_done, on_error=_on_error)

    def _stop_model(self, name: str) -> None:
        def _stop():
            self._manager.stop_model(name)

        def _on_done(_):
            if self.winfo_exists():
                self.after(0, self.refresh)
                self.after(0, self._app.refresh_status)

        def _on_error(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._show_action_error(f"Stop failed: {exc}"))

        run_in_thread(_stop, on_success=_on_done, on_error=_on_error)

    def _open_pull_dialog(self) -> None:
        PullDialog(
            self,
            self._manager,
            on_complete=lambda: (self.refresh(), self._app.refresh_status()),
        )
