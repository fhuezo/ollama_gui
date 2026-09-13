"""Script to capture clean desktop screenshots for Ollama GUI documentation.

Uses Tkinter's native mainloop with sequential app.after() callbacks to ensure
background worker threads and UI animations render with pixel-perfect fidelity.
"""

import ctypes
from ctypes import windll, wintypes, byref
import os
import struct
import sys
import time
from PIL import Image

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ollama_gui.app import OllamaGUI
from ollama_gui.views.components.launch_dialog import LaunchDialog
from ollama_gui.views.components.vscode_dialog import VSCodeDialog

SCREENSHOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "screenshots")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)


def capture_window(hwnd, filename: str) -> None:
    rect = wintypes.RECT()
    windll.user32.GetWindowRect(hwnd, byref(rect))
    width = rect.right - rect.left
    height = rect.bottom - rect.top

    hdc_window = windll.user32.GetWindowDC(hwnd)
    hdc_mem = windll.gdi32.CreateCompatibleDC(hdc_window)
    bmp = windll.gdi32.CreateCompatibleBitmap(hdc_window, width, height)
    windll.gdi32.SelectObject(hdc_mem, bmp)

    windll.user32.PrintWindow(hwnd, hdc_mem, 2)  # PW_RENDERFULLCONTENT

    bmi = bytearray(40)
    struct.pack_into('<IiiHHIIIIII', bmi, 0, 40, width, -height, 1, 32, 0, width * height * 4, 0, 0, 0, 0)
    buf = bytearray(width * height * 4)
    c_buf = (ctypes.c_char * len(buf)).from_buffer(buf)

    windll.gdi32.GetDIBits(hdc_mem, bmp, 0, height, c_buf, (ctypes.c_char * 40).from_buffer(bmi), 0)

    img = Image.frombuffer('RGBA', (width, height), bytes(buf), 'raw', 'BGRA', 0, 1)
    filepath = os.path.join(SCREENSHOTS_DIR, filename)
    img.convert('RGB').save(filepath)
    print(f"Captured: {filename} ({width}x{height})")

    windll.gdi32.DeleteObject(bmp)
    windll.gdi32.DeleteDC(hdc_mem)
    windll.user32.ReleaseDC(hwnd, hdc_window)


class ScreenshotOrchestrator:
    def __init__(self, app: OllamaGUI):
        self.app = app
        self.root_hwnd = windll.user32.GetAncestor(app.winfo_id(), 2)

    def start(self):
        print("Polling status monitor for live running model state...")
        self.app.monitor._poll()
        self.app.after(1000, self.step_dashboard)

    def step_dashboard(self):
        print("Step 1: Capturing Dashboard...")
        self.app.navigate("Dashboard")
        if self.app.monitor.last_status:
            self.app._apply_status(self.app.monitor.last_status)
        capture_window(self.root_hwnd, "01_dashboard.png")
        self.app.after(300, self.step_models_prep)

    def step_models_prep(self):
        print("Step 2: Preparing Models View...")
        self.app.navigate("Models")
        self.app.after(1800, self.step_models_capture)

    def step_models_capture(self):
        print("Capturing Models View...")
        capture_window(self.root_hwnd, "02_models_library.png")
        self.app.after(300, self.step_running)

    def step_running(self):
        print("Step 3: Capturing Running Models View...")
        self.app.navigate("Running")
        # Ensure latest status with running model is pushed
        if self.app.monitor.last_status:
            self.app._views["Running"].update_status(self.app.monitor.last_status)
        self.app.after(1000, self.step_running_capture)

    def step_running_capture(self):
        print("Capturing Running View...")
        capture_window(self.root_hwnd, "03_running_monitor.png")
        self.app.after(300, self.step_chat)

    def step_chat(self):
        print("Step 4: Preparing Chat View...")
        self.app.navigate("Chat")
        chat_view = self.app._views["Chat"]
        chat_view.refresh_models()
        self.app.after(1200, self.step_chat_populate)

    def step_chat_populate(self):
        chat_view = self.app._views["Chat"]
        models = self.app.model_manager.refresh_models()
        if models:
            chat_view.select_model(models[0].name)

        # Populate a sample conversation with token metrics
        chat_view._append_text("You:\n", "user")
        chat_view._append_text("Write a Python decorator that measures function execution time and logs memory usage.\n\n")

        assistant_response = (
            "Here is a clean, production-ready decorator using `time.perf_counter` and `tracemalloc`:\n\n"
            "```python\n"
            "import functools\n"
            "import time\n"
            "import tracemalloc\n\n"
            "def profile_performance(func):\n"
            "    @functools.wraps(func)\n"
            "    def wrapper(*args, **kwargs):\n"
            "        tracemalloc.start()\n"
            "        start_time = time.perf_counter()\n"
            "        result = func(*args, **kwargs)\n"
            "        duration = time.perf_counter() - start_time\n"
            "        current, peak = tracemalloc.get_traced_memory()\n"
            "        tracemalloc.stop()\n"
            "        print(f'[{func.__name__}] Time: {duration:.4f}s | Peak RAM: {peak / 1024:.2f} KB')\n"
            "        return result\n"
            "    return wrapper\n"
            "```\n\n"
        )
        chat_view._append_text("Work Horse:\n", "assistant")
        chat_view._append_text(assistant_response)
        chat_view._append_text("📊 Context: 48 prompt + 186 generated = 234 / 65,536 tokens (0.4% used) · 42.8 tok/s\n\n", "dim")

        self.app.after(600, self.step_chat_capture)

    def step_chat_capture(self):
        print("Capturing Chat View...")
        capture_window(self.root_hwnd, "04_chat_playground.png")
        self.app.after(300, self.step_model_detail)

    def step_model_detail(self):
        print("Step 5: Preparing Model Detail View...")
        models = self.app.model_manager.refresh_models()
        if models:
            target_model = models[0]
            self.app.show_model_detail(target_model.name)
            self.app.after(1200, self.step_model_detail_capture)
        else:
            self.app.after(200, self.step_dialogs)

    def step_model_detail_capture(self):
        print("Capturing Model Detail View...")
        capture_window(self.root_hwnd, "05_model_details.png")
        self.app.after(300, self.step_dialogs)

    def step_dialogs(self):
        print("Step 6: Capturing Launch Dialog...")
        models = self.app.model_manager.refresh_models()
        if models:
            target_model = models[0]
            dialog = LaunchDialog(
                self.app,
                model_name=target_model.name,
                manager=self.app.model_manager,
                nickname=target_model.nickname,
                max_context=target_model.max_context_length,
            )
            dialog.update()
            dialog_hwnd = windll.user32.GetAncestor(dialog.winfo_id(), 2)
            self.app.after(600, lambda: self._capture_launch_dialog(dialog, dialog_hwnd, target_model))
        else:
            self.app.after(200, self.step_finish)

    def _capture_launch_dialog(self, dialog, dialog_hwnd, target_model):
        capture_window(dialog_hwnd, "06_launch_dialog.png")
        dialog.destroy()
        self.app.after(300, lambda: self.step_vscode_dialog(target_model))

    def step_vscode_dialog(self, target_model):
        print("Step 7: Capturing VSCode Dialog...")
        dialog = VSCodeDialog(
            self.app,
            model_name=target_model.name,
            nickname=target_model.nickname,
            context_length=65536,
        )
        dialog.update()
        dialog_hwnd = windll.user32.GetAncestor(dialog.winfo_id(), 2)
        self.app.after(600, lambda: self._capture_vscode_dialog(dialog, dialog_hwnd))

    def _capture_vscode_dialog(self, dialog, dialog_hwnd):
        capture_window(dialog_hwnd, "07_vscode_dialog.png")
        dialog.destroy()
        self.app.after(400, self.step_finish)

    def step_finish(self):
        print("All screenshots generated successfully!")
        self.app.destroy()


def main():
    print("Launching OllamaGUI in screenshot capture mode...")
    app = OllamaGUI()
    orchestrator = ScreenshotOrchestrator(app)
    app.after(200, orchestrator.start)
    app.mainloop()


if __name__ == "__main__":
    main()
