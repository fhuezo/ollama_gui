"""Side-by-side A/B benchmark view — compare models, variants, or effort levels sequentially."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.tooltip import ToolTip

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


class BenchmarkView(ctk.CTkFrame):
    """Sequential A/B prompt runner comparing TTFT, speed, tokens, and output side-by-side."""

    CTX_CHOICES = ["Active / Saved", "2048", "4096", "8192", "16384", "32768", "65536"]
    EFFORT_CHOICES = ["Auto", "Off", "On", "Low", "Medium", "High"]

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=theme.BG, **kwargs)
        self._app = app
        self._running = False
        self._stop_event = threading.Event()
        self._display_to_model: dict[str, str] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._build()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Header
        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", padx=24, pady=(24, 10))
        hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hdr,
            text="  A/B Model & Effort Benchmark",
            image=icons.get_icon("benchmark", size=22, tone="blue"),
            compound="left",
            font=theme.font(theme.FONT_PAGE, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            hdr,
            text="Runs Model A then Model B sequentially (zero VRAM contention) and compares TTFT, tok/s, and output.",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        # Prompt Card
        prompt_card = ctk.CTkFrame(self, fg_color=theme.CARD_BG, corner_radius=10, border_width=1, border_color=theme.BORDER)
        prompt_card.grid(row=1, column=0, columnspan=2, sticky="ew", padx=24, pady=(0, 12))
        prompt_card.grid_columnconfigure(0, weight=1)

        self._prompt_box = ctk.CTkTextbox(
            prompt_card,
            height=64,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_BODY),
            wrap="word",
        )
        self._prompt_box.grid(row=0, column=0, padx=(12, 8), pady=10, sticky="ew")
        self._prompt_box.insert(
            "1.0",
            "Write a thread-safe Python LRU cache class with O(1) get and put methods, plus type annotations.",
        )

        self._play_icon = icons.get_icon("play", size=16, tone="on_accent")
        self._stop_icon = icons.get_icon("stop", size=16, tone="on_accent")
        self._run_btn = ctk.CTkButton(
            prompt_card,
            text="Run A/B Benchmark",
            image=self._play_icon,
            compound="left",
            width=182,
            height=40,
            corner_radius=8,
            font=theme.font(theme.FONT_BODY, "bold"),
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            command=self._on_run_or_stop,
        )
        self._run_btn.grid(row=0, column=1, padx=(4, 12), pady=10)

        # Side A & Side B Panes
        self._panes: dict[str, dict[str, Any]] = {}
        self._panes["A"] = self._build_pane("A", col=0)
        self._panes["B"] = self._build_pane("B", col=1)
        self.apply_theme_tags()

    def _build_pane(self, side: str, col: int) -> dict[str, Any]:
        pad = (24, 6) if col == 0 else (6, 24)
        card = ctk.CTkFrame(self, fg_color=theme.CARD_BG, corner_radius=10, border_width=1, border_color=theme.BORDER)
        card.grid(row=2, column=col, sticky="nsew", padx=pad, pady=(0, 20))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)

        ctrl = ctk.CTkFrame(card, fg_color=theme.SURFACE, corner_radius=8)
        ctrl.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        ctrl.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            ctrl,
            text=f"Model {side}:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.BLUE if side == "A" else theme.PURPLE,
        ).grid(row=0, column=0, padx=(10, 6), pady=(8, 4), sticky="w")

        model_var = ctk.StringVar(value="Loading...")
        model_menu = ctk.CTkOptionMenu(
            ctrl,
            variable=model_var,
            values=["Loading..."],
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        model_menu.grid(row=0, column=1, padx=(0, 10), pady=(8, 4), sticky="ew")
        ToolTip(model_menu, f"Select the model to benchmark on Side {side}")

        row1 = ctk.CTkFrame(ctrl, fg_color="transparent")
        row1.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(2, 8))

        ctx_var = ctk.StringVar(value="Active / Saved")
        ctx_menu = ctk.CTkOptionMenu(
            row1,
            variable=ctx_var,
            values=self.CTX_CHOICES,
            width=126,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        ctx_menu.pack(side="left", padx=(0, 10))
        ToolTip(ctx_menu, "Context window (num_ctx) override for this benchmark side")

        temp_lbl = ctk.CTkLabel(
            row1,
            text="Temp:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
        )
        temp_lbl.pack(side="left", padx=(0, 4))
        ToolTip(temp_lbl, "Sampling temperature (0.0 = deterministic, 1.0+ = creative)")

        temp_var = ctk.StringVar(value="0.2")
        temp_entry = ctk.CTkEntry(
            row1,
            textvariable=temp_var,
            width=54,
            height=30,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER_STRONG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        temp_entry.pack(side="left", padx=(0, 10))
        ToolTip(temp_entry, "Sampling temperature (0.0 = deterministic, 1.0+ = creative)")

        effort_var = ctk.StringVar(value="Off" if side == "A" else "High")
        effort_menu = ctk.CTkOptionMenu(
            row1,
            variable=effort_var,
            values=self.EFFORT_CHOICES,
            width=96,
            height=30,
            fg_color=theme.INPUT_BG,
            button_color=theme.CARD_BG,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        effort_menu.pack(side="right")
        ToolTip(effort_menu, "Reasoning / thinking effort level for this side")

        effort_lbl = ctk.CTkLabel(
            row1,
            text="Effort:",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
        )
        effort_lbl.pack(side="right", padx=(0, 4))
        ToolTip(effort_lbl, "Reasoning / thinking effort level for this side")

        metrics_lbl = ctk.CTkLabel(
            card,
            text="Ready",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        metrics_lbl.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 4))

        output_box = ctk.CTkTextbox(
            card,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
            state="disabled",
        )
        output_box.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

        return {
            "model_var": model_var,
            "model_menu": model_menu,
            "ctx_var": ctx_var,
            "temp_var": temp_var,
            "effort_var": effort_var,
            "metrics_lbl": metrics_lbl,
            "output_box": output_box,
        }

    def apply_theme_tags(self) -> None:
        for pane in self._panes.values():
            tb = pane["output_box"]._textbox
            tb.tag_configure(
                "thinking",
                foreground=theme.get_tk_color(theme.THINK_TEXT),
                font=theme.tk_font(theme.FONT_CAPTION, mono=True, widget=tb),
            )
            tb.tag_configure(
                "thinking_hdr",
                foreground=theme.get_tk_color(theme.AMBER),
                font=theme.tk_font(theme.FONT_CAPTION, "bold", widget=tb),
            )
            tb.tag_configure(
                "answer_hdr",
                foreground=theme.get_tk_color(theme.GREEN),
                font=theme.tk_font(theme.FONT_CAPTION, "bold", widget=tb),
            )

    def refresh_models(self) -> None:
        def _fetch():
            return self._app.model_manager.refresh_models()

        def _done(models):
            if self.winfo_exists():
                self.after(0, lambda: self._populate_models(models))

        run_in_thread(_fetch, on_success=_done)

    def _populate_models(self, models) -> None:
        self._display_to_model.clear()
        displays = []
        for m in models:
            disp = f"{m.nickname} ({m.name})" if m.nickname else m.name
            self._display_to_model[disp] = m.name
            displays.append(disp)

        if not displays:
            displays = ["No models available"]

        for idx, side in enumerate(("A", "B")):
            pane = self._panes[side]
            pane["model_menu"].configure(values=displays)
            curr = pane["model_var"].get()
            if curr not in displays:
                pick = displays[min(idx, len(displays) - 1)]
                pane["model_var"].set(pick)

    def _on_run_or_stop(self) -> None:
        if self._running:
            self._stop_event.set()
            self._run_btn.configure(state="disabled", text="Stopping...", image=None)
            return

        prompt = self._prompt_box.get("1.0", "end").strip()
        if not prompt:
            return

        specs: list[tuple[str, str, dict[str, Any], bool | str | None]] = []
        for side in ("A", "B"):
            pane = self._panes[side]
            disp = pane["model_var"].get()
            model_name = self._display_to_model.get(disp, disp)
            if model_name in ("Loading...", "No models available", ""):
                return

            opts: dict[str, Any] = {}
            ctx_sel = pane["ctx_var"].get()
            if ctx_sel != "Active / Saved":
                try:
                    opts["num_ctx"] = int(ctx_sel)
                except ValueError:
                    pass
            try:
                opts["temperature"] = float(pane["temp_var"].get().strip())
            except ValueError:
                opts["temperature"] = 0.2

            eff_sel = pane["effort_var"].get()
            think: bool | str | None = None
            if eff_sel == "On":
                think = True
            elif eff_sel == "Off":
                think = False
            elif eff_sel != "Auto":
                think = eff_sel.lower()

            pane["metrics_lbl"].configure(text="Queued...", text_color=theme.TEXT_DIM)
            box = pane["output_box"]
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.configure(state="disabled")
            specs.append((side, model_name, opts, think))

        self._running = True
        self._results.clear()
        self._stop_event.clear()
        self._run_btn.configure(
            text="Stop Benchmark",
            image=self._stop_icon,
            fg_color=theme.RED_BTN,
            hover_color=theme.RED_BTN_HOVER,
        )

        def _worker():
            for side, model_name, opts, think in specs:
                if self._stop_event.is_set():
                    break
                self._run_single_side(side, model_name, prompt, opts, think)

        def _done(_):
            if self.winfo_exists():
                self.after(0, self._finish_benchmark)

        run_in_thread(_worker, on_success=_done, on_error=_done)

    def _run_single_side(
        self,
        side: str,
        model_name: str,
        prompt: str,
        opts: dict[str, Any],
        think: bool | str | None,
    ) -> None:
        if self.winfo_exists():
            self.after(
                0,
                lambda: self.winfo_exists()
                and self._panes[side]["metrics_lbl"].configure(text=f"Running {model_name}...", text_color=theme.BLUE),
            )

        t0 = time.perf_counter()
        first_token_at: float | None = None
        in_thinking = False

        def _on_chunk(content: str, thinking: str, _done: bool, _meta: dict | None) -> None:
            nonlocal first_token_at, in_thinking
            if (content or thinking) and first_token_at is None:
                first_token_at = time.perf_counter()

            if not self.winfo_exists():
                return

            def _append():
                if not self.winfo_exists():
                    return
                box: ctk.CTkTextbox = self._panes[side]["output_box"]
                box.configure(state="normal")
                nonlocal in_thinking
                if thinking:
                    if not in_thinking:
                        in_thinking = True
                        box.insert("end", "Thinking:\n", "thinking_hdr")
                    box.insert("end", thinking, "thinking")
                if content:
                    if in_thinking:
                        in_thinking = False
                        box.insert("end", "\n\nAnswer:\n", "answer_hdr")
                    box.insert("end", content)
                box.see("end")
                box.configure(state="disabled")

            self.after(0, _append)

        try:
            config.record_model_used(model_name, min_interval_seconds=30)
            res = self._app.client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options=opts,
                think=think,
                callback=_on_chunk,
                stop_event=self._stop_event,
            )
            elapsed = time.perf_counter() - t0
            ttft = (first_token_at - t0) if first_token_at else elapsed
            meta = res.get("meta") or {}
            eval_tokens = meta.get("eval_count", 0)
            prompt_tokens = meta.get("prompt_eval_count", 0)
            eval_dur = meta.get("eval_duration", 0)
            tps = (eval_tokens / (eval_dur / 1e9)) if eval_dur > 0 else 0.0
            self._results[side] = {
                "ttft": ttft,
                "tps": tps,
                "eval_tokens": eval_tokens,
                "prompt_tokens": prompt_tokens,
                "elapsed": elapsed,
                "aborted": res.get("aborted", False),
            }
            if self.winfo_exists():
                self.after(0, lambda: self._render_side_metrics(side))
        except Exception as exc:
            err_msg = str(exc)
            if self.winfo_exists():
                self.after(
                    0,
                    lambda msg=err_msg: self.winfo_exists()
                    and self._panes[side]["metrics_lbl"].configure(text=f"Error: {msg}", text_color=theme.RED),
                )

    def _render_side_metrics(self, side: str) -> None:
        r = self._results.get(side)
        if not r:
            return
        lbl: ctk.CTkLabel = self._panes[side]["metrics_lbl"]
        if r.get("aborted"):
            lbl.configure(text=f"Stopped after {r['elapsed']:.1f}s", text_color=theme.AMBER)
            return
        lbl.configure(
            text=(
                f"TTFT: {r['ttft']:.2f}s  ·  {r['tps']:.1f} tok/s  ·  "
                f"{r['eval_tokens']} out / {r['prompt_tokens']} prompt  ·  {r['elapsed']:.1f}s"
            ),
            text_color=theme.TEXT,
        )

    def _finish_benchmark(self) -> None:
        self._running = False
        self._run_btn.configure(
            state="normal",
            text="Run A/B Benchmark",
            image=self._play_icon,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
        )
        a = self._results.get("A")
        b = self._results.get("B")
        if a and b and not a.get("aborted") and not b.get("aborted"):
            if a["tps"] > b["tps"]:
                self._panes["A"]["metrics_lbl"].configure(text_color=theme.GREEN)
            elif b["tps"] > a["tps"]:
                self._panes["B"]["metrics_lbl"].configure(text_color=theme.GREEN)
