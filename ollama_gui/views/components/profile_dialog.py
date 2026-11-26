"""Modal dialog to create, edit, delete, and activate named Workspace Profiles."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.utils import config, theme
from ollama_gui.utils.threading_utils import run_in_thread


class ProfileDialog(ctk.CTkToplevel):
    """Manage named workspace preload profiles (model + num_ctx + keep_alive + effort)."""

    CTX_CHOICES = ["2048", "4096", "8192", "16384", "32768", "65536", "131072"]
    KA_CHOICES = ["5m", "30m", "1h", "4h", "24h", "-1"]
    EFFORT_CHOICES = ["Auto", "Off", "On", "Low", "Medium", "High"]

    def __init__(
        self,
        master,
        manager: ModelManager,
        available_models: list[LocalModel],
        on_profiles_changed: Callable[[], None] | None = None,
        on_activated: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Workspace Profiles")
        self.resizable(False, False)
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: not self._activating and self.destroy())

        self._manager = manager
        self._available_models = available_models or []
        self._on_profiles_changed = on_profiles_changed
        self._on_activated = on_activated
        self._activating = False
        self._row_vars: dict[str, dict[str, ctk.Variable]] = {}

        self._build()
        theme.center_window(self, master, 660, 580)
        self._refresh_profile_list()

    def _build(self) -> None:
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=20, pady=(16, 8))

        ctk.CTkLabel(
            hdr,
            text="🚀  Workspace Profiles",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            hdr,
            text="Save model combinations with exact context windows & keep-alive durations for one-click loading.",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        # Saved profiles selector bar
        bar = ctk.CTkFrame(self, fg_color=theme.CARD_BG, corner_radius=8, border_width=1, border_color=theme.BORDER)
        bar.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(
            bar,
            text="Saved:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).pack(side="left", padx=(12, 8), pady=10)

        self._profile_select_var = ctk.StringVar(value="(New Profile)")
        self._profile_menu = ctk.CTkOptionMenu(
            bar,
            variable=self._profile_select_var,
            values=["(New Profile)"],
            width=210,
            height=30,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self._on_select_profile,
        )
        self._profile_menu.pack(side="left", pady=10)

        ctk.CTkButton(
            bar,
            text="+ New",
            width=65,
            height=30,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self._new_profile,
        ).pack(side="left", padx=6, pady=10)

        self._del_btn = ctk.CTkButton(
            bar,
            text="🗑 Delete",
            width=75,
            height=30,
            fg_color=theme.SURFACE,
            hover_color=theme.RED,
            text_color=theme.TEXT,
            command=self._delete_profile,
        )
        self._del_btn.pack(side="right", padx=12, pady=10)

        # Profile Editor Card
        editor = ctk.CTkFrame(self, fg_color=theme.CARD_BG, corner_radius=10, border_width=1, border_color=theme.BORDER)
        editor.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        name_row = ctk.CTkFrame(editor, fg_color="transparent")
        name_row.pack(fill="x", padx=14, pady=(12, 6))

        ctk.CTkLabel(
            name_row,
            text="Profile Name:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=theme.TEXT,
        ).pack(side="left", padx=(0, 8))

        self._name_var = ctk.StringVar(value="VSCode Daily")
        ctk.CTkEntry(
            name_row,
            textvariable=self._name_var,
            placeholder_text="e.g. VSCode Daily, Deep Reasoning...",
            height=32,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
        ).pack(side="left", fill="x", expand=True)

        opts_row = ctk.CTkFrame(editor, fg_color="transparent")
        opts_row.pack(fill="x", padx=14, pady=(2, 8))

        self._unload_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            opts_row,
            text="Unload other running models first",
            variable=self._unload_var,
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            height=20,
        ).pack(side="left", padx=(0, 16))

        self._startup_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            opts_row,
            text="Auto-preload on startup",
            variable=self._startup_var,
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            height=20,
        ).pack(side="left")

        # Model checklist
        ctk.CTkLabel(
            editor,
            text="Models in this profile:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=theme.TEXT_DIM,
        ).pack(anchor="w", padx=14, pady=(4, 4))

        self._models_scroll = ctk.CTkScrollableFrame(editor, fg_color=theme.INPUT_BG, corner_radius=8)
        self._models_scroll.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        if not self._available_models:
            ctk.CTkLabel(
                self._models_scroll,
                text="No installed models found. Pull a model or connect to Ollama first.",
                text_color=theme.TEXT_DIM,
            ).pack(pady=30)
        else:
            for m in self._available_models:
                self._add_model_row(m)

        # Status & Buttons
        self._status_lbl = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=theme.TEXT_DIM,
        )
        self._status_lbl.pack(pady=(0, 2))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=20, pady=(4, 16))

        ctk.CTkButton(
            footer,
            text="Close",
            width=85,
            height=36,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=lambda: not self._activating and self.destroy(),
        ).pack(side="left")

        self._activate_btn = ctk.CTkButton(
            footer,
            text="⚡ Save & Activate Now",
            width=165,
            height=36,
            corner_radius=8,
            fg_color=theme.GREEN,
            hover_color=theme.GREEN_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_and_activate,
        )
        self._activate_btn.pack(side="right", padx=(8, 0))

        self._save_btn = ctk.CTkButton(
            footer,
            text="💾 Save Profile",
            width=120,
            height=36,
            corner_radius=8,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._save_only,
        )
        self._save_btn.pack(side="right")

    def _add_model_row(self, model: LocalModel) -> None:
        row = ctk.CTkFrame(self._models_scroll, fg_color=theme.SURFACE, corner_radius=6)
        row.pack(fill="x", padx=4, pady=3)

        saved_cfg = config.get_model_config(model.name)
        enabled_var = ctk.BooleanVar(value=False)
        ctx_var = ctk.StringVar(value=str(saved_cfg.get("num_ctx") or 8192))
        ka_var = ctk.StringVar(value=str(saved_cfg.get("keep_alive") or "1h"))

        saved_think = saved_cfg.get("think")
        init_eff = "Auto"
        if isinstance(saved_think, bool):
            init_eff = "On" if saved_think else "Off"
        elif isinstance(saved_think, str) and saved_think.capitalize() in self.EFFORT_CHOICES:
            init_eff = saved_think.capitalize()
        eff_var = ctk.StringVar(value=init_eff)

        self._row_vars[model.name] = {
            "enabled": enabled_var,
            "num_ctx": ctx_var,
            "keep_alive": ka_var,
            "think": eff_var,
        }

        disp = f"{model.nickname} ({model.name})" if model.nickname else model.name
        if len(disp) > 34:
            disp = disp[:33] + "…"

        ctk.CTkCheckBox(
            row,
            text=disp,
            variable=enabled_var,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=theme.TEXT,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            width=210,
            height=22,
        ).pack(side="left", padx=(8, 6), pady=6)

        ctk.CTkOptionMenu(
            row,
            variable=eff_var,
            values=self.EFFORT_CHOICES,
            width=82,
            height=26,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=10),
        ).pack(side="right", padx=(4, 8), pady=6)

        ctk.CTkOptionMenu(
            row,
            variable=ka_var,
            values=self.KA_CHOICES,
            width=66,
            height=26,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=10),
        ).pack(side="right", padx=4, pady=6)

        ctk.CTkComboBox(
            row,
            variable=ctx_var,
            values=self.CTX_CHOICES,
            width=86,
            height=26,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=ctk.CTkFont(size=10),
        ).pack(side="right", padx=4, pady=6)

    def _refresh_profile_list(self, select_name: str | None = None) -> None:
        profiles = config.get_profiles()
        names = list(profiles.keys())
        values = names + ["(New Profile)"]
        self._profile_menu.configure(values=values)
        if select_name and select_name in profiles:
            self._profile_select_var.set(select_name)
            self._load_profile(select_name)
        elif names:
            self._profile_select_var.set(names[0])
            self._load_profile(names[0])
        else:
            self._profile_select_var.set("(New Profile)")
            self._new_profile()

    def _on_select_profile(self, choice: str) -> None:
        if choice == "(New Profile)":
            self._new_profile()
        else:
            self._load_profile(choice)

    def _new_profile(self) -> None:
        self._name_var.set("")
        self._unload_var.set(True)
        self._startup_var.set(False)
        for vars_dict in self._row_vars.values():
            vars_dict["enabled"].set(False)

    def _load_profile(self, name: str) -> None:
        profiles = config.get_profiles()
        prof = profiles.get(name)
        if not prof:
            return
        self._name_var.set(name)
        self._unload_var.set(bool(prof.get("unload_others", False)))
        self._startup_var.set(config.get("startup_profile") == name)

        entry_map = {e.get("name"): e for e in (prof.get("models") or []) if isinstance(e, dict)}
        for mname, vars_dict in self._row_vars.items():
            entry = entry_map.get(mname)
            if entry:
                vars_dict["enabled"].set(True)
                if entry.get("num_ctx"):
                    vars_dict["num_ctx"].set(str(entry["num_ctx"]))
                if entry.get("keep_alive") is not None:
                    vars_dict["keep_alive"].set(str(entry["keep_alive"]))
                think = entry.get("think")
                if isinstance(think, str) and think.capitalize() in self.EFFORT_CHOICES:
                    vars_dict["think"].set(think.capitalize())
                else:
                    vars_dict["think"].set("Auto")
            else:
                vars_dict["enabled"].set(False)

    def _collect_profile_data(self) -> tuple[str, dict[str, Any]]:
        name = self._name_var.get().strip()
        if not name:
            raise ValueError("Please enter a profile name.")
        entries: list[dict[str, Any]] = []
        for mname, vars_dict in self._row_vars.items():
            if not vars_dict["enabled"].get():
                continue
            try:
                num_ctx = int(str(vars_dict["num_ctx"].get()).strip().split()[0])
            except ValueError:
                num_ctx = 8192
            ka_raw = str(vars_dict["keep_alive"].get()).strip()
            ka: str | int = -1 if ka_raw == "-1" else ka_raw
            eff = str(vars_dict["think"].get()).lower()
            entry: dict[str, Any] = {"name": mname, "num_ctx": num_ctx, "keep_alive": ka}
            if eff != "auto":
                entry["think"] = eff
            entries.append(entry)

        if not entries:
            raise ValueError("Select at least one model for this profile.")

        return name, {
            "models": entries,
            "unload_others": bool(self._unload_var.get()),
        }

    def _save_profile_to_config(self) -> str | None:
        try:
            name, data = self._collect_profile_data()
        except ValueError as exc:
            self._status_lbl.configure(text=f"⚠ {exc}", text_color=theme.AMBER)
            return None

        config.save_profile(name, data)
        if self._startup_var.get():
            config.save({"startup_profile": name})
        elif config.get("startup_profile") == name:
            config.save({"startup_profile": ""})

        self._refresh_profile_list(select_name=name)
        if self._on_profiles_changed:
            self._on_profiles_changed()
        return name

    def _save_only(self) -> None:
        name = self._save_profile_to_config()
        if name:
            self._status_lbl.configure(text=f"✅ Saved profile '{name}'.", text_color=theme.GREEN)

    def _delete_profile(self) -> None:
        choice = self._profile_select_var.get()
        if not choice or choice == "(New Profile)":
            return
        config.delete_profile(choice)
        self._refresh_profile_list()
        if self._on_profiles_changed:
            self._on_profiles_changed()
        self._status_lbl.configure(text=f"Deleted profile '{choice}'.", text_color=theme.TEXT_DIM)

    def _save_and_activate(self) -> None:
        if self._activating:
            return
        name = self._save_profile_to_config()
        if not name:
            return

        self._activating = True
        self._activate_btn.configure(state="disabled", text="Activating...")
        self._save_btn.configure(state="disabled")
        self._status_lbl.configure(text=f"⚡ Applying profile '{name}'...", text_color=theme.BLUE)

        def _prog(msg: str) -> None:
            if self.winfo_exists():
                self.after(0, lambda: self.winfo_exists() and self._status_lbl.configure(text=msg, text_color=theme.BLUE))

        def _work():
            self._manager.apply_profile(name, progress_callback=_prog)

        def _done(_):
            if self.winfo_exists():
                self.after(0, lambda: self._on_activate_done(name))

        def _err(exc):
            if self.winfo_exists():
                self.after(0, lambda: self._on_activate_err(str(exc)))

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _on_activate_done(self, name: str) -> None:
        if not self.winfo_exists():
            return
        self._activating = False
        self._activate_btn.configure(state="normal", text="⚡ Save & Activate Now")
        self._save_btn.configure(state="normal")
        self._status_lbl.configure(text=f"✅ Profile '{name}' activated!", text_color=theme.GREEN)
        if self._on_activated:
            self._on_activated(name)

    def _on_activate_err(self, msg: str) -> None:
        if not self.winfo_exists():
            return
        self._activating = False
        self._activate_btn.configure(state="normal", text="⚡ Save & Activate Now")
        self._save_btn.configure(state="normal")
        self._status_lbl.configure(text=f"❌ {msg}", text_color=theme.RED)
