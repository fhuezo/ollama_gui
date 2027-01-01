"""Remote / VM API Gateway view — authenticated reverse proxy and client setup snippets."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import customtkinter as ctk

from ollama_gui.services.api_proxy import ProxyLogEntry, get_local_ip_addresses
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.threading_utils import run_in_thread

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class RemoteView(ctk.CTkFrame):
    """Manage the built-in authenticated API Gateway for VM and LAN clients."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    BORDER = theme.BORDER
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    RED = theme.RED
    AMBER = theme.AMBER

    _MAX_LOG_LINES = 200

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._key_visible = False
        self._display_to_model: dict[str, str] = {}
        self._bind_label_to_ip: dict[str, str] = {}
        self._ip_to_bind_label: dict[str, str] = {}
        self._snippet_label_to_ip: dict[str, str] = {}
        self._snippet_boxes: dict[str, ctk.CTkTextbox] = {}
        self._snippet_copy_btns: dict[str, ctk.CTkButton] = {}
        self._log_lines = 0
        self._updating_ui = False

        self._api_key = config.get_or_create_proxy_api_key()
        self._build()
        self._refresh_ips()
        self._update_snippets()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header bar
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 10))
        hdr.grid_columnconfigure(0, weight=1)

        title_col = ctk.CTkFrame(hdr, fg_color="transparent")
        title_col.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_col,
            text="  API Gateway & Remote / VM Access",
            image=icons.get_icon("remote", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=self.TEXT,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text="Expose local Ollama models safely to virtual machines or LAN devices with Bearer API key authentication.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        ctrl_col = ctk.CTkFrame(hdr, fg_color="transparent")
        ctrl_col.grid(row=0, column=1, sticky="e")

        self._status_pill = ctk.CTkFrame(
            ctrl_col,
            fg_color=theme.SURFACE,
            corner_radius=14,
            border_width=1,
            border_color=self.BORDER,
        )
        self._status_pill.pack(side="left", padx=(0, 10))

        self._status_lbl = ctk.CTkLabel(
            self._status_pill,
            text="●  Stopped",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT_DIM,
        )
        self._status_lbl.pack(padx=12, pady=5)

        self._toggle_btn = ctk.CTkButton(
            ctrl_col,
            text="Start Gateway",
            image=icons.get_icon("play", size=15, tone="on_accent"),
            compound="left",
            width=155,
            height=34,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_BODY, "bold"),
            command=self._toggle_gateway,
        )
        self._toggle_btn.pack(side="left")

        # Main scrollable body
        body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 16))
        body.grid_columnconfigure(0, weight=1)

        self._build_config_card(body)
        self._build_snippets_card(body)
        self._build_log_card(body)

    def _build_config_card(self, parent: ctk.CTkScrollableFrame) -> None:
        card = ctk.CTkFrame(
            parent,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 14))
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card,
            text="Gateway Configuration",
            font=theme.font(theme.FONT_SUBHEAD, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=18, pady=(14, 10))

        # Row 1: Bind address & Port
        ctk.CTkLabel(card, text="Bind Interface:", text_color=self.TEXT_DIM, font=theme.font(theme.FONT_CAPTION)).grid(
            row=1, column=0, sticky="w", padx=(18, 10), pady=6
        )

        bind_row = ctk.CTkFrame(card, fg_color="transparent")
        bind_row.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(0, 18), pady=6)

        self._bind_var = ctk.StringVar(value="0.0.0.0 (All Interfaces)")
        self._bind_menu = ctk.CTkOptionMenu(
            bind_row,
            variable=self._bind_var,
            values=["0.0.0.0 (All Interfaces)"],
            width=260,
            fg_color=theme.SURFACE,
            button_color=theme.BORDER_STRONG,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._on_setting_changed(),
        )
        self._bind_menu.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            bind_row,
            text="",
            image=icons.get_icon("refresh", size=15, tone="default"),
            width=34,
            height=28,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._refresh_ips,
        ).pack(side="left", padx=(0, 18))

        ctk.CTkLabel(bind_row, text="Port:", text_color=self.TEXT_DIM, font=theme.font(theme.FONT_CAPTION)).pack(
            side="left", padx=(0, 8)
        )

        self._port_var = ctk.StringVar(value=str(config.get("proxy_port") or 11435))
        self._port_entry = ctk.CTkEntry(
            bind_row,
            textvariable=self._port_var,
            width=90,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._port_entry.pack(side="left", padx=(0, 18))
        self._port_entry.bind("<FocusOut>", lambda _: self._on_setting_changed())
        self._port_entry.bind("<Return>", lambda _: self._on_setting_changed())

        self._require_auth_var = ctk.BooleanVar(value=bool(config.get("proxy_require_auth")))
        ctk.CTkSwitch(
            bind_row,
            text="Require API Key",
            variable=self._require_auth_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            command=self._on_auth_toggle,
        ).pack(side="left", padx=(0, 16))

        self._auto_start_var = ctk.BooleanVar(value=bool(config.get("proxy_auto_start")))
        ctk.CTkSwitch(
            bind_row,
            text="Auto-start on launch",
            variable=self._auto_start_var,
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            command=self._on_setting_changed,
        ).pack(side="left")

        # Row 2: API Key
        ctk.CTkLabel(card, text="Bearer API Key:", text_color=self.TEXT_DIM, font=theme.font(theme.FONT_CAPTION)).grid(
            row=2, column=0, sticky="w", padx=(18, 10), pady=6
        )

        key_row = ctk.CTkFrame(card, fg_color="transparent")
        key_row.grid(row=2, column=1, columnspan=3, sticky="ew", padx=(0, 18), pady=6)
        key_row.grid_columnconfigure(0, weight=1)

        self._key_var = ctk.StringVar(value=self._api_key)
        self._key_entry = ctk.CTkEntry(
            key_row,
            textvariable=self._key_var,
            show="•",
            state="readonly",
            font=theme.font(theme.FONT_CAPTION, mono=True),
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
        )
        self._key_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self._eye_btn = ctk.CTkButton(
            key_row,
            text="Show",
            image=icons.get_icon("eye", size=15, tone="default"),
            compound="left",
            width=86,
            height=28,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._toggle_key_visibility,
        )
        self._eye_btn.grid(row=0, column=1, padx=(0, 6))

        self._copy_key_btn = ctk.CTkButton(
            key_row,
            text="Copy Key",
            image=icons.get_icon("copy", size=15, tone="on_accent"),
            compound="left",
            width=112,
            height=28,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._copy_api_key,
        )
        self._copy_key_btn.grid(row=0, column=2, padx=(0, 6))

        ctk.CTkButton(
            key_row,
            text="Regenerate",
            image=icons.get_icon("refresh", size=15, tone="default"),
            compound="left",
            width=116,
            height=28,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._regenerate_key,
        ).grid(row=0, column=3)

        # Row 3: Host IP for VM snippets & feedback banner
        ctk.CTkLabel(card, text="VM Target Host IP:", text_color=self.TEXT_DIM, font=theme.font(theme.FONT_CAPTION)).grid(
            row=3, column=0, sticky="w", padx=(18, 10), pady=(6, 14)
        )

        host_row = ctk.CTkFrame(card, fg_color="transparent")
        host_row.grid(row=3, column=1, columnspan=3, sticky="ew", padx=(0, 18), pady=(6, 14))

        self._snippet_host_var = ctk.StringVar(value="127.0.0.1")
        self._snippet_host_menu = ctk.CTkOptionMenu(
            host_row,
            variable=self._snippet_host_var,
            values=["127.0.0.1"],
            width=260,
            fg_color=theme.SURFACE,
            button_color=theme.BORDER_STRONG,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._update_snippets(),
        )
        self._snippet_host_menu.pack(side="left", padx=(0, 14))

        self._error_lbl = ctk.CTkLabel(
            host_row,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.AMBER,
            anchor="w",
        )
        self._error_lbl.pack(side="left", fill="x", expand=True)

    def _build_snippets_card(self, parent: ctk.CTkScrollableFrame) -> None:
        card = ctk.CTkFrame(
            parent,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.grid(row=1, column=0, sticky="ew", padx=4, pady=(0, 14))
        card.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
        top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            top,
            text="VM & Remote Client Snippets",
            font=theme.font(theme.FONT_SUBHEAD, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=0, sticky="w")

        model_pick = ctk.CTkFrame(top, fg_color="transparent")
        model_pick.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(model_pick, text="Model:", text_color=self.TEXT_DIM, font=theme.font(theme.FONT_CAPTION)).pack(
            side="left", padx=(0, 8)
        )
        self._model_var = ctk.StringVar(value="work_horse:dev")
        self._model_menu = ctk.CTkOptionMenu(
            model_pick,
            variable=self._model_var,
            values=["work_horse:dev"],
            width=260,
            fg_color=theme.SURFACE,
            button_color=theme.BORDER_STRONG,
            font=theme.font(theme.FONT_CAPTION),
            command=lambda _: self._update_snippets(),
        )
        self._model_menu.pack(side="left")

        tabs = ctk.CTkTabview(
            card,
            height=225,
            fg_color=theme.SURFACE,
            corner_radius=8,
            segmented_button_fg_color=self.CARD_BG,
            segmented_button_selected_color=self.BLUE,
            segmented_button_unselected_color=self.CARD_BG,
        )
        tabs.grid(row=1, column=0, sticky="ew", padx=18, pady=(4, 16))

        tab_specs = [
            ("OpenAI SDK (Python)", "openai_sdk"),
            ("cURL", "curl"),
            ("Continue / Cline", "ide"),
            ("Firewall & SSH", "firewall"),
        ]
        for label, key in tab_specs:
            tab = tabs.add(label)
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)

            box = ctk.CTkTextbox(
                tab,
                height=145,
                font=theme.font(theme.FONT_CAPTION, mono=True),
                fg_color=theme.INPUT_BG,
                text_color=theme.CODE_TEXT,
                border_width=1,
                border_color=self.BORDER,
                wrap="none",
            )
            box.grid(row=0, column=0, sticky="nsew", padx=8, pady=(8, 6))

            btn = ctk.CTkButton(
                tab,
                text="Copy Snippet",
                image=icons.get_icon("copy", size=15, tone="on_accent"),
                compound="left",
                width=140,
                height=28,
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
                text_color="#ffffff",
                font=theme.font(theme.FONT_CAPTION, "bold"),
                command=lambda k=key: self._copy_snippet(k),
            )
            btn.grid(row=1, column=0, sticky="e", padx=8, pady=(0, 6))

            self._snippet_boxes[key] = box
            self._snippet_copy_btns[key] = btn

    def _build_log_card(self, parent: ctk.CTkScrollableFrame) -> None:
        card = ctk.CTkFrame(
            parent,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=self.BORDER,
        )
        card.grid(row=2, column=0, sticky="ew", padx=4, pady=(0, 8))
        card.grid_columnconfigure(0, weight=1)

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=18, pady=(12, 6))
        top.grid_columnconfigure(0, weight=1)

        self._log_title_lbl = ctk.CTkLabel(
            top,
            text="Live Request Log (0 requests)",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=self.TEXT,
        )
        self._log_title_lbl.grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            top,
            text="Clear",
            width=72,
            height=26,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
            command=self._clear_log,
        ).grid(row=0, column=1, sticky="e")

        self._log_box = ctk.CTkTextbox(
            card,
            height=135,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            fg_color=theme.INPUT_BG,
            text_color=self.TEXT_DIM,
            border_width=1,
            border_color=self.BORDER,
            state="disabled",
            wrap="none",
        )
        self._log_box.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 14))

    # ------------------------------------------------------------------
    # IP, Model & Settings Helpers
    # ------------------------------------------------------------------

    def _refresh_ips(self) -> None:
        ips = get_local_ip_addresses()

        bind_labels = ["0.0.0.0 (All Interfaces)"]
        self._bind_label_to_ip = {"0.0.0.0 (All Interfaces)": "0.0.0.0"}
        self._ip_to_bind_label = {"0.0.0.0": "0.0.0.0 (All Interfaces)"}

        snippet_labels: list[str] = []
        self._snippet_label_to_ip = {}

        for desc, ip in ips:
            lbl = f"{ip} ({desc})"
            bind_labels.append(lbl)
            self._bind_label_to_ip[lbl] = ip
            self._ip_to_bind_label[ip] = lbl
            snippet_labels.append(lbl)
            self._snippet_label_to_ip[lbl] = ip

        self._bind_menu.configure(values=bind_labels)
        saved_bind = str(config.get("proxy_host") or "0.0.0.0")
        self._bind_var.set(self._ip_to_bind_label.get(saved_bind, "0.0.0.0 (All Interfaces)"))

        if not snippet_labels:
            snippet_labels = ["127.0.0.1 (Localhost)"]
            self._snippet_label_to_ip = {"127.0.0.1 (Localhost)": "127.0.0.1"}

        self._snippet_host_menu.configure(values=snippet_labels)
        current_snip = self._snippet_host_var.get()
        if current_snip not in self._snippet_label_to_ip:
            non_loopback = next((lbl for lbl in snippet_labels if self._snippet_label_to_ip[lbl] != "127.0.0.1"), snippet_labels[0])
            self._snippet_host_var.set(non_loopback)

        self._update_snippets()

    def refresh_models(self) -> None:
        """Sync available models into the snippet selector dropdown."""
        status = getattr(self._app.monitor, "last_status", None)
        models = status.all_models if (status and status.all_models) else []
        if not models:
            return

        display_list: list[str] = []
        self._display_to_model.clear()
        for m in models:
            lbl = f"{m.nickname}  ({m.name})" if m.nickname else m.name
            display_list.append(lbl)
            self._display_to_model[lbl] = m.name

        current = self._model_var.get()
        self._model_menu.configure(values=display_list)
        if current not in self._display_to_model:
            self._model_var.set(display_list[0])
        self._update_snippets()

    def _validated_port(self) -> int | None:
        raw = self._port_var.get().strip()
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                self._error_lbl.configure(text="")
                return port
        except ValueError:
            pass
        self._error_lbl.configure(text="⚠ Port must be between 1 and 65535.", text_color=self.AMBER)
        return None

    def _selected_bind_host(self) -> str:
        return self._bind_label_to_ip.get(self._bind_var.get(), "0.0.0.0")

    def _selected_snippet_ip(self) -> str:
        return self._snippet_label_to_ip.get(self._snippet_host_var.get(), "127.0.0.1")

    def _selected_model_name(self) -> str:
        disp = self._model_var.get()
        return self._display_to_model.get(disp, disp or "llama3.2")

    def _on_setting_changed(self) -> None:
        port = self._validated_port()
        updates: dict[str, object] = {
            "proxy_host": self._selected_bind_host(),
            "proxy_auto_start": bool(self._auto_start_var.get()),
        }
        if port is not None:
            updates["proxy_port"] = port
        config.save(updates)
        self._update_snippets()

    def _on_auth_toggle(self) -> None:
        req = bool(self._require_auth_var.get())
        config.save({"proxy_require_auth": req})
        self._app.api_proxy.update_auth(req, self._api_key)
        self._update_snippets()

    def _toggle_key_visibility(self) -> None:
        self._key_visible = not self._key_visible
        self._key_entry.configure(show="" if self._key_visible else "•")
        self._eye_btn.configure(text="Hide" if self._key_visible else "Show")

    def _copy_to_clipboard(self, text: str) -> None:
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.update()
        except Exception:
            pass

    def _copy_api_key(self) -> None:
        self._copy_to_clipboard(self._api_key)
        self._copy_key_btn.configure(
            text="Copied!",
            image=icons.get_icon("check", size=15, tone="on_accent"),
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
        )
        self.after(
            1500,
            lambda: self.winfo_exists()
            and self._copy_key_btn.configure(
                text="Copy Key",
                image=icons.get_icon("copy", size=15, tone="on_accent"),
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
            ),
        )

    def _regenerate_key(self) -> None:
        self._api_key = config.generate_api_key()
        config.save({"proxy_api_key": self._api_key})
        self._key_var.set(self._api_key)
        self._app.api_proxy.update_auth(bool(self._require_auth_var.get()), self._api_key)
        self._update_snippets()

    def _copy_snippet(self, key: str) -> None:
        box = self._snippet_boxes.get(key)
        btn = self._snippet_copy_btns.get(key)
        if not box or not btn:
            return
        self._copy_to_clipboard(box.get("1.0", "end").strip())
        btn.configure(
            text="Copied!",
            image=icons.get_icon("check", size=15, tone="on_accent"),
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
        )
        self.after(
            1500,
            lambda b=btn: b.winfo_exists()
            and b.configure(
                text="Copy Snippet",
                image=icons.get_icon("copy", size=15, tone="on_accent"),
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
            ),
        )

    def _update_snippets(self) -> None:
        ip = self._selected_snippet_ip()
        port = self._validated_port() or int(config.get("proxy_port") or 11435)
        model = self._selected_model_name()
        require_auth = bool(self._require_auth_var.get())
        key_val = self._api_key if require_auth else "ollama"
        base_url = f"http://{ip}:{port}"

        openai_code = (
            "from openai import OpenAI\n\n"
            "client = OpenAI(\n"
            f'    base_url="{base_url}/v1",\n'
            f'    api_key="{key_val}",\n'
            ")\n\n"
            "resp = client.chat.completions.create(\n"
            f'    model="{model}",\n'
            '    messages=[{"role": "user", "content": "Hello from VM!"}],\n'
            ")\n"
            "print(resp.choices[0].message.content)"
        )

        auth_flag = f'  -H "Authorization: Bearer {key_val}" \\\n' if require_auth else ""
        inline_auth = f'-H "Authorization: Bearer {key_val}" ' if require_auth else ""
        payload_json = json.dumps({"model": model, "messages": [{"role": "user", "content": "Ping"}]})
        curl_code = (
            "# 1. Verify connectivity\n"
            f"curl {inline_auth}{base_url}/api/tags\n\n"
            "# 2. OpenAI-compatible chat request\n"
            f"curl {base_url}/v1/chat/completions \\\n"
            f"{auth_flag}"
            '  -H "Content-Type: application/json" \\\n'
            f"  -d '{payload_json}'"
        )

        continue_yaml = (
            "# Continue (~/.continue/config.yaml)\n"
            "models:\n"
            f"  - name: {json.dumps(model)}\n"
            "    provider: openai\n"
            f"    model: {json.dumps(model)}\n"
            f"    apiBase: {json.dumps(base_url + '/v1')}\n"
            f"    apiKey: {json.dumps(key_val)}\n\n"
            "# Cline / OpenAI-Compatible:\n"
            f"#   Base URL: {base_url}/v1\n"
            f"#   API Key:  {key_val}\n"
            f"#   Model ID: {model}"
        )

        fw_code = (
            "# Allow VM/LAN inbound traffic on Windows host (run in Admin PowerShell):\n"
            f'New-NetFirewallRule -DisplayName "Ollama GUI API Gateway" -Direction Inbound -Protocol TCP -LocalPort {port} -Profile Private -Action Allow\n\n'
            "# Remove the rule later:\n"
            'Remove-NetFirewallRule -DisplayName "Ollama GUI API Gateway"\n\n'
            "# Or tunnel securely to a remote/cloud VM over SSH (run on Windows host, no firewall rule needed):\n"
            f"ssh -N -R {port}:127.0.0.1:{port} user@<REMOTE_VM_IP>"
        )

        contents = {
            "openai_sdk": openai_code,
            "curl": curl_code,
            "ide": continue_yaml,
            "firewall": fw_code,
        }
        for k, txt in contents.items():
            box = self._snippet_boxes.get(k)
            if box is None:
                continue
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", txt)
            box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Gateway Lifecycle & Live Callbacks
    # ------------------------------------------------------------------

    def _toggle_gateway(self) -> None:
        proxy = self._app.api_proxy
        if proxy.is_running:
            self._toggle_btn.configure(state="disabled", text="Stopping...", image=None)
            run_in_thread(proxy.stop)
            return

        port = self._validated_port()
        if port is None:
            return
        host = self._selected_bind_host()
        req_auth = bool(self._require_auth_var.get())
        config.save({
            "proxy_host": host,
            "proxy_port": port,
            "proxy_require_auth": req_auth,
            "proxy_auto_start": bool(self._auto_start_var.get()),
        })

        self._error_lbl.configure(text="")
        self._toggle_btn.configure(state="disabled", text="Starting...", image=None)
        run_in_thread(
            lambda: proxy.start(host=host, port=port, require_auth=req_auth, api_key=self._api_key),
            on_error=lambda exc: self.winfo_exists() and self.on_proxy_state(False, str(exc)),
        )

    def on_proxy_state(self, running: bool, error: str = "") -> None:
        """Update gateway status UI on the main thread."""
        self._toggle_btn.configure(state="normal")
        if running:
            proxy = self._app.api_proxy
            self._status_lbl.configure(text=f"●  Running ({proxy.host}:{proxy.port})", text_color=self.GREEN)
            self._toggle_btn.configure(
                text="Stop Gateway",
                image=icons.get_icon("stop", size=15, tone="on_accent"),
                fg_color=theme.RED_BTN,
                hover_color=theme.RED_BTN_HOVER,
            )
            self._error_lbl.configure(text="")
        else:
            self._status_lbl.configure(text="●  Stopped", text_color=self.TEXT_DIM)
            self._toggle_btn.configure(
                text="Start Gateway",
                image=icons.get_icon("play", size=15, tone="on_accent"),
                fg_color=theme.GREEN_BTN,
                hover_color=theme.GREEN_BTN_HOVER,
            )
            if error:
                self._error_lbl.configure(text=f"⚠ Failed to bind: {error}", text_color=self.RED)

    def on_proxy_log(self, entry: ProxyLogEntry) -> None:
        """Append a handled request entry to the live log viewer."""
        count = self._app.api_proxy.request_count
        self._log_title_lbl.configure(text=f"Live Request Log ({count} request{'s' if count != 1 else ''})")

        note_suffix = f" ({entry.note})" if entry.note else ""
        line = f"[{entry.timestamp}] {entry.client_ip}  {entry.method:<6} {entry.path}  ->  {entry.status}  ({entry.duration_ms:.0f} ms){note_suffix}\n"

        self._log_box.configure(state="normal")
        self._log_box.insert("end", line)
        self._log_lines += 1
        if self._log_lines > self._MAX_LOG_LINES:
            self._log_box.delete("1.0", "2.0")
            self._log_lines -= 1
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.configure(state="disabled")
        self._log_lines = 0
