"""Unit tests for UI/UX foundation: config, theme, icons, and path formatting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import customtkinter as ctk

from ollama_gui.utils import config, formatting, icons, theme


class TestConfigFoundation(unittest.TestCase):
    """Verify new UI/Brainstorm config defaults, clamping, and validation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dir = config._CONFIG_DIR
        self._orig_file = config._CONFIG_FILE
        self._orig_cache = config._config
        config._CONFIG_DIR = Path(self._tmp.name)
        config._CONFIG_FILE = Path(self._tmp.name) / "config.json"
        config._config = None

    def tearDown(self) -> None:
        config._CONFIG_DIR = self._orig_dir
        config._CONFIG_FILE = self._orig_file
        config._config = self._orig_cache
        self._tmp.cleanup()

    def test_new_defaults_and_single_arg_get(self) -> None:
        cfg = config.load()
        self.assertEqual(cfg["window_width"], 1280)
        self.assertEqual(cfg["window_height"], 800)
        self.assertEqual(cfg["ui_scale"], 1.0)
        self.assertEqual(cfg["brainstorm_nav_width"], 260)
        self.assertEqual(cfg["brainstorm_drawer_width"], 380)
        self.assertFalse(cfg["sidebar_collapsed"])
        self.assertEqual(cfg["brainstorm_tts_engine"], "kokoro")
        self.assertEqual(cfg["brainstorm_pocket_voice"], "alba")
        self.assertEqual(cfg["brainstorm_pocket_clone_wav"], "")
        self.assertTrue(cfg["brainstorm_expressive_voice"])
        self.assertTrue(cfg["brainstorm_barge_in"])

        self.assertEqual(config.get("ui_scale"), 1.0)
        self.assertEqual(config.get("brainstorm_tts_engine"), "kokoro")

    def test_load_clamps_and_validates_corrupt_values(self) -> None:
        payload = {
            "ui_scale": 3.5,
            "brainstorm_nav_width": 50,
            "brainstorm_drawer_width": 9999,
            "sidebar_collapsed": "yes",
            "brainstorm_tts_engine": "UNKNOWN_TTS",
            "brainstorm_pocket_voice": "invalid_voice",
            "brainstorm_pocket_clone_wav": 12345,
            "brainstorm_expressive_voice": "nope",
            "brainstorm_barge_in": "bad",
        }
        config._CONFIG_FILE.write_text(json.dumps(payload), encoding="utf-8")
        config._config = None

        cfg = config.load()
        self.assertEqual(cfg["ui_scale"], 1.6)
        self.assertEqual(cfg["brainstorm_nav_width"], 200)
        self.assertEqual(cfg["brainstorm_drawer_width"], 620)
        self.assertIs(cfg["sidebar_collapsed"], False)
        self.assertEqual(cfg["brainstorm_tts_engine"], "kokoro")
        self.assertEqual(cfg["brainstorm_pocket_voice"], "alba")
        self.assertEqual(cfg["brainstorm_pocket_clone_wav"], "")
        self.assertIs(cfg["brainstorm_expressive_voice"], True)
        self.assertIs(cfg["brainstorm_barge_in"], True)

    def test_load_clamps_lower_bounds_and_accepts_valid_variants(self) -> None:
        payload = {
            "ui_scale": 0.2,
            "brainstorm_nav_width": 999,
            "brainstorm_drawer_width": 100,
            "sidebar_collapsed": True,
            "brainstorm_tts_engine": "POCKET",
            "brainstorm_pocket_voice": "Cosette",
            "brainstorm_pocket_clone_wav": "C:/voices/sample.wav",
            "brainstorm_expressive_voice": False,
        }
        config._CONFIG_FILE.write_text(json.dumps(payload), encoding="utf-8")
        config._config = None

        cfg = config.load()
        self.assertEqual(cfg["ui_scale"], 0.85)
        self.assertEqual(cfg["brainstorm_nav_width"], 560)
        self.assertEqual(cfg["brainstorm_drawer_width"], 280)
        self.assertIs(cfg["sidebar_collapsed"], True)
        self.assertEqual(cfg["brainstorm_tts_engine"], "pocket")
        self.assertEqual(cfg["brainstorm_pocket_voice"], "cosette")
        self.assertEqual(cfg["brainstorm_pocket_clone_wav"], "C:/voices/sample.wav")
        self.assertIs(cfg["brainstorm_expressive_voice"], False)


class TestTruncatePathSmart(unittest.TestCase):
    """Tests for formatting.truncate_path_smart."""

    def test_short_path_and_backslash_normalization(self) -> None:
        self.assertEqual(formatting.truncate_path_smart(r"ollama_gui\app.py", 40), "ollama_gui/app.py")
        self.assertEqual(formatting.truncate_path_smart("", 20), "")
        self.assertEqual(formatting.truncate_path_smart("a/b.py", 0), "")

    def test_preserves_full_filename_in_nested_paths(self) -> None:
        path = r"g:\DevProjects\ollama_gui\ollama_gui\views\brainstorm_view.py"
        out = formatting.truncate_path_smart(path, 38)
        self.assertLessEqual(len(out), 38)
        self.assertTrue(out.endswith("brainstorm_view.py"))
        self.assertIn("…", out)

    def test_long_root_falls_back_to_ellipsis_parent(self) -> None:
        path = "extremely_long_root_workspace_name/views/components/dialog.py"
        out = formatting.truncate_path_smart(path, 24)
        self.assertLessEqual(len(out), 24)
        self.assertTrue(out.endswith("components/dialog.py"))
        self.assertTrue(out.startswith("…/"))

    def test_ultra_long_filename_middle_truncates(self) -> None:
        path = "src/very_long_component_implementation_filename.py"
        out = formatting.truncate_path_smart(path, 18)
        self.assertLessEqual(len(out), 18)
        self.assertIn("…", out)
        self.assertTrue(out.endswith(".py"))


class TestIconsEngine(unittest.TestCase):
    """Verify all icons render cleanly via Pillow and cache properly."""

    def setUp(self) -> None:
        icons.clear_cache()

    def tearDown(self) -> None:
        icons.clear_cache()

    def test_all_expected_icons_render_with_valid_pil_masters(self) -> None:
        expected = {
            "dashboard", "models", "running", "chat", "brainstorm", "mcp",
            "automations", "benchmark", "remote", "settings", "panel_left",
            "panel_right", "folder", "folder_open", "file", "image", "pin",
            "pin_filled", "eye", "search", "plus", "refresh", "close",
            "chevron_up", "chevron_down", "chevron_left", "chevron_right",
            "play", "stop", "send", "mic", "mic_off", "phone", "camera",
            "paperclip", "copy", "check", "edit", "trash", "undo",
            "compress", "download", "variant", "star", "star_filled",
            "shield", "lock", "code", "speaker",
        }
        self.assertEqual(set(icons.ICON_NAMES), expected)

        for name in icons.ICON_NAMES:
            img = icons.get_icon(name, size=18, tone="default")
            self.assertIsInstance(img, ctk.CTkImage)
            self.assertEqual(img.cget("size"), (18, 18))
            self.assertEqual(img.cget("light_image").size, (64, 64))
            self.assertEqual(img.cget("dark_image").size, (64, 64))

    def test_tones_caching_and_clear_cache(self) -> None:
        a = icons.get_icon("pin", size=16, tone="blue")
        b = icons.get_icon("pin", size=16, tone="blue")
        c = icons.get_icon("pin", size=16, tone="on_accent")
        self.assertIs(a, b)
        self.assertIsNot(a, c)

        icons.clear_cache()
        d = icons.get_icon("pin", size=16, tone="blue")
        self.assertIsNot(a, d)

    def test_unknown_icon_or_tone_raises(self) -> None:
        with self.assertRaises(ValueError):
            icons.get_icon("does_not_exist")
        with self.assertRaises(ValueError):
            icons.get_icon("chat", tone="neon_pink")


class TestThemeTypographyAndCentering(unittest.TestCase):
    """Tests for theme tokens, tk_font negative pixel sizing, and scaled center_window."""

    def test_new_tokens_and_amber_light_contrast(self) -> None:
        self.assertEqual(theme.AMBER, ("#b45309", "#f59e0b"))
        self.assertEqual(theme.BLUE_BTN, ("#2563eb", "#2563eb"))
        self.assertEqual(theme.GREEN_BTN, ("#047857", "#059669"))
        self.assertEqual(theme.RED_BTN, ("#dc2626", "#dc2626"))
        self.assertEqual(theme.SASH_IDLE, ("#cbd5e1", "#1f2937"))
        self.assertEqual(theme.SASH_HOVER, ("#2563eb", "#3b82f6"))

    def test_tk_font_negative_pixels_and_scaling(self) -> None:
        fake_tracker = SimpleNamespace(
            widget_scaling=1.25,
            window_dpi_scaling_dict={"root": 1.2},
            get_widget_scaling=lambda _w: 1.5,
        )
        with patch.object(theme.ctk, "ScalingTracker", fake_tracker):
            f1 = theme.tk_font(12, widget=object())
            self.assertEqual(f1[1], -18)
            self.assertEqual(len(f1), 2)

            f2 = theme.tk_font(14, "bold", mono=True, slant="italic")
            self.assertEqual(f2[0], theme.MONO_FAMILY)
            self.assertEqual(f2[1], -round(14 * 1.5))
            self.assertEqual(f2[2], "bold italic")

            f_min = theme.tk_font(4, widget=object())
            self.assertEqual(f_min[1], -9)

    def test_get_effective_text_scale_headless_fallback(self) -> None:
        broken_tracker = SimpleNamespace(
            widget_scaling=0,
            window_dpi_scaling_dict={},
            get_widget_scaling=lambda _w: (_ for _ in ()).throw(KeyError("missing")),
        )
        with patch.object(theme.ctk, "ScalingTracker", broken_tracker):
            self.assertEqual(theme.get_effective_text_scale(SimpleNamespace(master=None)), 1.0)

    def test_center_window_uses_scaled_dimensions(self) -> None:
        recorded: list[str] = []

        class FakeDialog:
            def update_idletasks(self) -> None:
                pass

            def _apply_window_scaling(self, val: int) -> float:
                return val * 1.25

            def winfo_screenwidth(self) -> int:
                return 2560

            def winfo_screenheight(self) -> int:
                return 1440

            def geometry(self, geom: str) -> None:
                recorded.append(geom)

        class FakeParent:
            def winfo_toplevel(self):
                return self

            def winfo_exists(self) -> bool:
                return True

            def update_idletasks(self) -> None:
                pass

            def winfo_rootx(self) -> int:
                return 100

            def winfo_rooty(self) -> int:
                return 100

            def winfo_width(self) -> int:
                return 1000

            def winfo_height(self) -> int:
                return 800

        with patch.object(theme, "get_monitor_work_area", return_value=(0, 0, 2560, 1440)):
            theme.center_window(FakeDialog(), FakeParent(), 400, 200)  # type: ignore[arg-type]

        # scaled_w = 500, scaled_h = 250 -> x = 100 + (1000 - 500)//2 = 350, y = 100 + (800 - 250)//2 = 375
        self.assertEqual(recorded, ["400x200+350+375"])


if __name__ == "__main__":
    unittest.main()
