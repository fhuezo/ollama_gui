"""ToolTip component for CustomTkinter widgets."""

from __future__ import annotations

import tkinter as tk
import customtkinter as ctk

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
        if self.tip_window:
            return
            
        # Create toplevel window
        self.tip_window = tw = tk.Toplevel(self.widget)
        # Remove window borders/decorations
        tw.wm_overrideredirect(True)
        # Keep on top
        tw.attributes("-topmost", True)
        
        # Slate theme styling matching the app's dark theme
        bg_color = "#1e293b"      # Dark slate blue
        border_color = "#334155"  # Slate border
        fg_color = "#f1f5f9"      # Cool white text
        
        # Tooltip frame for border styling
        frame = tk.Frame(
            tw,
            background=bg_color,
            highlightbackground=border_color,
            highlightthickness=1
        )
        frame.pack(fill="both", expand=True)
        
        label = tk.Label(
            frame,
            text=self.text,
            justify="left",
            background=bg_color,
            foreground=fg_color,
            font=("Segoe UI", 9),
            padx=10,
            pady=8,
            wraplength=280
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
        
        # Bounds check: fit inside the screen area
        screen_width = tw.winfo_screenwidth()
        screen_height = tw.winfo_screenheight()
        
        if x < 10:
            x = 10
        elif x + width > screen_width - 10:
            x = screen_width - width - 10
            
        if y + height > screen_height - 10:
            # Show above the widget if space below is limited
            y = widget_y - height - 6
            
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
