"""ToolTip component for CustomTkinter widgets."""

from __future__ import annotations

import tkinter as tk
import customtkinter as ctk

from ollama_gui.utils import theme

class ToolTip:
    """A beautiful, premium hover tooltip for CustomTkinter widgets."""
    
    def __init__(self, widget: ctk.CTkBaseClass | tk.Widget, text: str, delay: int = 350):
        self.widget = widget
        self.text = text.strip()
        self.delay = delay  # in milliseconds
        self.tip_window: tk.Toplevel | None = None
        self.id: str | None = None
        
        # Bind hover and click events
        self.widget.bind("<Enter>", self._on_enter)
        self.widget.bind("<Leave>", self._on_leave)
        self.widget.bind("<ButtonPress>", self._on_leave)
        
    def _on_enter(self, event=None) -> None:
        self._schedule()
        
    def _on_leave(self, event=None) -> None:
        self._unschedule()
        self._hide()
        
    def _schedule(self) -> None:
        self._unschedule()
        self.id = self.widget.after(self.delay, self._show)
        
    def _unschedule(self) -> None:
        if self.id:
            self.widget.after_cancel(self.id)
            self.id = None
            
    def _show(self) -> None:
        if self.tip_window or not self.text:
            return
            
        # Create toplevel window
        self.tip_window = tw = tk.Toplevel(self.widget)
        # Remove window borders/decorations
        tw.wm_overrideredirect(True)
        # Keep on top
        tw.attributes("-topmost", True)
        
        # Theme-aware styling
        bg_color = theme.get_tk_color(theme.SURFACE)
        border_color = theme.get_tk_color(theme.BORDER_STRONG)
        fg_color = theme.get_tk_color(theme.TEXT)
        
        # Tooltip frame for border styling
        frame = tk.Frame(
            tw,
            background=bg_color,
            highlightbackground=border_color,
            highlightthickness=1
        )
        frame.pack(fill="both", expand=True)
        
        scale = theme.get_effective_text_scale(tw)
        label = tk.Label(
            frame,
            text=self.text,
            justify="left",
            background=bg_color,
            foreground=fg_color,
            font=theme.tk_font(12, widget=tw),
            padx=10,
            pady=8,
            wraplength=max(200, round(320 * scale)),
        )
        label.pack()
        
        # Calculate size and position
        tw.update_idletasks()
        width = tw.winfo_width()
        height = tw.winfo_height()
        
        # Center horizontally below the parent widget
        widget_x = self.widget.winfo_rootx()
        widget_y = self.widget.winfo_rooty()
        widget_width = self.widget.winfo_width()
        widget_height = self.widget.winfo_height()
        
        x = widget_x + (widget_width // 2) - (width // 2)
        y = widget_y + widget_height + 6
        
        # Bounds check: fit inside the monitor containing the widget
        mon_left, mon_top, mon_right, mon_bottom = theme.get_monitor_work_area(
            tw,
            widget_x + (widget_width // 2),
            widget_y + (widget_height // 2),
        )

        x = max(mon_left + 10, min(x, max(mon_left + 10, mon_right - width - 10)))

        if y + height > mon_bottom - 10:
            # Show above the widget if space below is limited on this monitor
            y = widget_y - height - 6
        y = max(mon_top + 10, y)

        tw.wm_geometry(f"+{x}+{y}")
        
        # Smooth fade-in animation
        tw.attributes("-alpha", 0.0)
        self._fade_in(0.0)
        
    def _fade_in(self, alpha: float) -> None:
        if self.tip_window and self.tip_window.winfo_exists():
            if alpha < 0.95:
                alpha += 0.15
                self.tip_window.attributes("-alpha", alpha)
                self.widget.after(15, self._fade_in, alpha)
            else:
                self.tip_window.attributes("-alpha", 0.95)
                
    def _hide(self) -> None:
        tw = self.tip_window
        self.tip_window = None
        if tw:
            try:
                tw.destroy()
            except Exception:
                pass


SETTING_TOOLTIPS: dict[str, str] = {
    "num_ctx": (
        "Context Window Size (num_ctx)\n\n"
        "Maximum number of tokens the model can hold in memory at once "
        "(system prompt + conversation + codebase context).\n"
        "• Higher values remember longer inputs/files, but use more VRAM for the KV cache.\n"
        "• Typical values: 8192 (light chat), 16384–32768 (IDE coding), 65536–131072 (large repos)."
    ),
    "think": (
        "Reasoning / Thinking Effort\n\n"
        "Controls how much chain-of-thought reasoning the model performs before answering.\n"
        "• Off / On: Binary toggle for models like Qwen3 and DeepSeek-R1.\n"
        "• Low / Medium / High: Variable depth for models like GPT-OSS.\n"
        "• Auto / Inherit: Uses the model's built-in default."
    ),
    "bake_effort": (
        "Bake Effort into Variant\n\n"
        "Writes effort directives into the variant's prompt template (e.g. Reasoning: high) "
        "or system prompt (e.g. /no_think) so external IDE extensions (VSCode, Continue, Cline) "
        "inherit that reasoning level automatically."
    ),
    "keep_alive": (
        "Keep-Alive Duration\n\n"
        "How long Ollama keeps the model weights loaded in VRAM after each request.\n"
        "• Longer durations (1h–24h) prevent cold-start reload delays.\n"
        "• -1 keeps the model loaded indefinitely until manually stopped."
    ),
    "temperature": (
        "Temperature (0.0 – 2.0)\n\n"
        "Controls randomness and creativity in token selection.\n"
        "• 0.0 – 0.3: Deterministic, precise, and consistent (best for coding & math).\n"
        "• 0.6 – 0.8: Balanced (general chat & reasoning).\n"
        "• 1.0+: More diverse and creative (brainstorming & writing)."
    ),
    "top_p": (
        "Top P / Nucleus Sampling (0.0 – 1.0)\n\n"
        "Limits next-token candidates to the smallest set whose cumulative probability reaches top_p.\n"
        "• Lower (0.8 – 0.9): More focused and predictable.\n"
        "• 0.95 – 1.0: Allows broader vocabulary choices. Default is typically 0.9."
    ),
    "top_k": (
        "Top K Sampling\n\n"
        "Restricts the model to picking from only the top K most likely next tokens.\n"
        "• Lower (10 – 20): Stricter, less off-topic drift.\n"
        "• Higher (40 – 100): More varied phrasing. Default is typically 40."
    ),
    "min_p": (
        "Min P Sampling (0.0 – 1.0)\n\n"
        "Dynamic probability cutoff: filters out tokens whose probability is below "
        "min_p × P(most likely token).\n"
        "• Modern alternative to top_k/top_p that adapts to model confidence.\n"
        "• Typical range: 0.02 – 0.10 (e.g. 0.05). 0 disables it."
    ),
    "repeat_penalty": (
        "Repeat Penalty\n\n"
        "Penalizes repeating tokens that recently appeared in the output.\n"
        "• 1.0: Disabled.\n"
        "• 1.05 – 1.15: Reduces repetitive loops while preserving code syntax.\n"
        "• > 1.25: Can harm formatting or variable reuse in code."
    ),
    "num_predict": (
        "Max Output Tokens (num_predict)\n\n"
        "Maximum number of tokens the model can generate in a single response.\n"
        "• Leave blank or set -1 for unlimited output (stops at natural end-of-turn).\n"
        "• Note: For thinking models, this budget covers both thinking and final answer tokens."
    ),
    "num_gpu": (
        "GPU Layers (num_gpu)\n\n"
        "Number of model layers to offload onto GPU VRAM.\n"
        "• Leave blank for Ollama auto-detection.\n"
        "• 0 forces 100% CPU execution; 99 (or higher than layer count) offloads all layers to GPU."
    ),
    "stop": (
        "Stop Sequences\n\n"
        "Comma-separated strings that immediately halt generation if emitted by the model.\n"
        "• Useful for custom chat/template boundaries (e.g. <|im_end|>, USER:)."
    ),
    "system": (
        "System Prompt\n\n"
        "Persistent instructions prepended before conversations to define persona, coding "
        "standards, response format, or constraints."
    ),
    "template": (
        "Prompt Template (Advanced)\n\n"
        "Go template controlling how system, user, assistant, and tool messages are formatted "
        "for this model architecture. Leave unchanged unless customizing special tokens or reasoning tags."
    ),
}


def create_help_icon(parent, tooltip_text: str, font_size: int = 13) -> ctk.CTkLabel:
    """Create an inline ⓘ help icon with an attached hover ToolTip."""
    lbl = ctk.CTkLabel(
        parent,
        text="ⓘ",
        font=theme.font(font_size),
        text_color=theme.BLUE,
        cursor="hand2",
    )
    ToolTip(lbl, tooltip_text)
    return lbl
