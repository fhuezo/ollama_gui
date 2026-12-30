"""Headless CustomTkinter tests for BrainstormSettingsDialog."""

from __future__ import annotations

import unittest
from typing import Any

import customtkinter as ctk

from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog


def _sample_state(*, kokoro_ready: bool = True) -> dict[str, Any]:
    return {
        "hands_free": True,
        "speak": True,
        "voice_sync": False,
        "barge_in": True,
        "chimes": False,
        "mic": "USB Mic (Default)",
        "mic_values": ["System Default", "USB Mic (Default)", "Headset Mic"],
        "spk": "Studio Headphones",
        "spk_values": ["System Default", "Studio Headphones", "Speakers"],
        "voice": "af_heart",
        "voice_values": ["af_heart", "af_bella", "am_adam", "bf_emma"],
        "speed": "1.1x",
        "speed_values": ["0.9x", "1.0x", "1.1x", "1.2x", "1.4x"],
        "whisper": "small.en",
        "whisper_values": ["base.en", "small.en", "medium.en"],
        "pause": "0.9s",
        "pause_values": ["0.6s", "0.9s", "1.2s", "1.6s"],
        "hotkey": "Ctrl+Alt+Space",
        "hotkey_values": ["Ctrl+Alt+Space", "Ctrl+Shift+Space", "Disabled"],
        "hotkey_status": "● Active",
        "mute_hotkey": "Ctrl+Alt+M",
        "mute_hotkey_values": ["Ctrl+Alt+M", "Ctrl+Shift+M", "Disabled"],
        "mute_hotkey_status": "● Active",
        "vad_prob": 0.45,
        "tools": True,
        "effort": "Off",
        "effort_values": ["Off", "Auto", "Low", "Medium", "High"],
        "planner": "Same as Active",
        "planner_values": ["Same as Active", "qwen3:32b", "gemma3:27b"],
        "kokoro_ready": kokoro_ready,
    }


class TestBrainstormSettingsDialog(unittest.TestCase):
    """Real CustomTkinter lifecycle, tab, callback, and modal-teardown tests."""

    def setUp(self) -> None:
        self.root = ctk.CTk()
        self.root.withdraw()

    def tearDown(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass

    def test_mount_and_switch_all_tabs(self) -> None:
        dlg = BrainstormSettingsDialog(self.root, state=_sample_state(), callbacks={})
        self.root.update()

        self.assertTrue(dlg.winfo_exists())
        self.assertEqual(dlg._vad_lbl.cget("text"), "VAD 0.45")
        self.assertIn("kokoro_ready_badge", dlg._widgets)

        for tab_name in ("Voice & Audio", "Agent & Models", "Actions & Export"):
            dlg._tabview.set(tab_name)
            self.root.update()
            self.assertEqual(dlg._tabview.get(), tab_name)

        dlg._close()
        self.root.update()
        self.assertFalse(dlg.winfo_exists())

    def test_toggles_menus_and_slider_invoke_callbacks(self) -> None:
        events: list[tuple[str, Any]] = []
        callbacks = {
            name: (lambda val, n=name: events.append((n, val)))
            for name in (
                "on_hands_free",
                "on_speak",
                "on_voice_sync",
                "on_barge_in",
                "on_chimes",
                "on_mic",
                "on_spk",
                "on_voice",
                "on_speed",
                "on_whisper",
                "on_vad",
                "on_pause",
                "on_hotkey",
                "on_mute_hotkey",
                "on_tools",
                "on_effort",
                "on_planner",
            )
        }

        dlg = BrainstormSettingsDialog(self.root, state=_sample_state(), callbacks=callbacks)
        self.root.update()

        # Toggle switches
        dlg._widgets["hands_free"].toggle()   # True -> False
        dlg._widgets["speak"].toggle()        # True -> False
        dlg._widgets["voice_sync"].toggle()   # False -> True
        dlg._widgets["barge_in"].toggle()     # True -> False
        dlg._widgets["chimes"].toggle()       # False -> True
        dlg._widgets["tools"].toggle()        # True -> False

        # Trigger OptionMenus via their internal command / set
        menu_expectations = [
            ("mic", "on_mic", "Headset Mic"),
            ("spk", "on_spk", "Speakers"),
            ("voice", "on_voice", "bf_emma"),
            ("speed", "on_speed", "1.2x"),
            ("whisper", "on_whisper", "medium.en"),
            ("pause", "on_pause", "1.2s"),
            ("hotkey", "on_hotkey", "Ctrl+Shift+Space"),
            ("mute_hotkey", "on_mute_hotkey", "Ctrl+Shift+M"),
            ("effort", "on_effort", "High"),
            ("planner", "on_planner", "qwen3:32b"),
        ]
        for state_key, _, new_val in menu_expectations:
            menu = dlg._widgets[state_key]
            menu.set(new_val)
            cmd = menu.cget("command")
            if cmd:
                cmd(new_val)

        # Trigger VAD slider
        dlg._vad_slider.set(0.65)
        dlg._on_vad_changed(0.65)
        self.root.update()

        self.assertEqual(dlg._vad_lbl.cget("text"), "VAD 0.65")

        recorded = dict(events)
        self.assertEqual(recorded["on_hands_free"], False)
        self.assertEqual(recorded["on_speak"], False)
        self.assertEqual(recorded["on_voice_sync"], True)
        self.assertEqual(recorded["on_barge_in"], False)
        self.assertEqual(recorded["on_chimes"], True)
        self.assertEqual(recorded["on_tools"], False)
        for _, cb_key, new_val in menu_expectations:
            self.assertEqual(recorded[cb_key], new_val)
        self.assertEqual(recorded["on_vad"], 0.65)

        dlg._close()
        self.root.update()
        self.assertFalse(dlg.winfo_exists())

    def test_action_callbacks_destroy_dialog_before_invoking(self) -> None:
        action_keys = (
            "on_open_skills",
            "on_open_mcp",
            "on_open_memory",
            "on_generate_spec",
            "on_copy_notes",
            "on_export_notes",
            "on_clear_thread",
            "on_download_models",
        )
        for key in action_keys:
            with self.subTest(action=key):
                observed: list[tuple[str, bool]] = []
                dlg_holder: list[BrainstormSettingsDialog] = []

                def _cb(k: str = key) -> None:
                    observed.append((k, bool(dlg_holder[0].winfo_exists())))

                dlg = BrainstormSettingsDialog(
                    self.root,
                    state=_sample_state(kokoro_ready=False),
                    callbacks={key: _cb},
                )
                dlg_holder.append(dlg)
                self.root.update()

                btn = dlg._widgets[key]
                btn.invoke()
                self.root.update()

                self.assertEqual(observed, [(key, False)])
                self.assertFalse(dlg.winfo_exists())


if __name__ == "__main__":
    unittest.main()
