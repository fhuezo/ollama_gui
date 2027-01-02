"""Unit tests for brainstorm presets, config extensions, and MCP media/scoping."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ollama_gui.services.brainstorm_presets import (
    BUILTIN_PRESETS,
    TaskPreset,
    get_all_presets,
    get_preset,
    preset_to_chat_options,
    resolve_effort_label_for_ui,
    resolve_thinking_for_model,
)
from ollama_gui.services.mcp_manager import (
    MCPHttpClient,
    MCPManager,
    MCPServerConfig,
    MCPStdioClient,
    _format_tool_result,
    _format_tool_result_with_media,
)
from ollama_gui.utils import config


class _IsolatedConfigMixin:
    """Isolate ``config`` file I/O and in-memory cache per test."""

    def _setup_isolated_config(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dir = config._CONFIG_DIR
        self._orig_file = config._CONFIG_FILE
        self._orig_cache = config._config
        config._CONFIG_DIR = Path(self._tmp.name)
        config._CONFIG_FILE = Path(self._tmp.name) / "config.json"
        config._config = None

    def _teardown_isolated_config(self) -> None:
        config._CONFIG_DIR = self._orig_dir
        config._CONFIG_FILE = self._orig_file
        config._config = self._orig_cache
        self._tmp.cleanup()


class TestBrainstormPresets(_IsolatedConfigMixin, unittest.TestCase):
    """Tests for TaskPreset, BUILTIN_PRESETS, overrides, and thinking resolution."""

    def setUp(self) -> None:
        self._setup_isolated_config()

    def tearDown(self) -> None:
        self._teardown_isolated_config()

    def test_builtin_presets_order_and_fields(self) -> None:
        self.assertEqual(
            list(BUILTIN_PRESETS.keys()),
            [
                "auto",
                "tool_use",
                "coding",
                "visual_artist",
                "creative",
                "architect",
                "fast_voice",
            ],
        )
        self.assertEqual(BUILTIN_PRESETS["auto"].label, "Auto")
        self.assertEqual(BUILTIN_PRESETS["auto"].thinking, "auto")
        self.assertIsNone(BUILTIN_PRESETS["auto"].temperature)
        self.assertIsNone(BUILTIN_PRESETS["auto"].top_p)
        self.assertIsNone(BUILTIN_PRESETS["auto"].repeat_penalty)

        self.assertEqual(BUILTIN_PRESETS["tool_use"].label, "Tool / MCP")
        self.assertEqual(BUILTIN_PRESETS["tool_use"].thinking, "medium")
        self.assertEqual(BUILTIN_PRESETS["tool_use"].temperature, 0.2)
        self.assertEqual(BUILTIN_PRESETS["tool_use"].top_p, 0.85)
        self.assertEqual(BUILTIN_PRESETS["tool_use"].repeat_penalty, 1.02)

        self.assertEqual(BUILTIN_PRESETS["coding"].thinking, "high")
        self.assertEqual(BUILTIN_PRESETS["coding"].temperature, 0.2)
        self.assertEqual(BUILTIN_PRESETS["coding"].top_p, 0.90)
        self.assertEqual(BUILTIN_PRESETS["coding"].repeat_penalty, 1.05)

        self.assertEqual(BUILTIN_PRESETS["visual_artist"].thinking, "medium")
        self.assertTrue(BUILTIN_PRESETS["visual_artist"].allow_vision_in_subagent)
        self.assertFalse(BUILTIN_PRESETS["coding"].allow_vision_in_subagent)

        self.assertEqual(BUILTIN_PRESETS["creative"].thinking, "low")
        self.assertEqual(BUILTIN_PRESETS["creative"].temperature, 0.95)
        self.assertEqual(BUILTIN_PRESETS["creative"].repeat_penalty, 1.08)

        self.assertEqual(BUILTIN_PRESETS["architect"].thinking, "xhigh")
        self.assertEqual(BUILTIN_PRESETS["architect"].temperature, 0.3)

        self.assertEqual(BUILTIN_PRESETS["fast_voice"].label, "Quick Voice")
        self.assertEqual(BUILTIN_PRESETS["fast_voice"].thinking, "off")
        self.assertEqual(BUILTIN_PRESETS["fast_voice"].temperature, 0.6)

    def test_from_dict_clamping_and_round_trip(self) -> None:
        preset = TaskPreset.from_dict(
            "custom_tight",
            {
                "label": "Tight",
                "thinking": "HIGH",
                "temperature": 5.0,
                "top_p": 0.01,
                "repeat_penalty": 0.2,
                "system_guidance": "Stay crisp.",
                "allow_vision_in_subagent": True,
                "description": "Custom tight preset",
            },
            builtin=False,
        )
        self.assertEqual(preset.thinking, "high")
        self.assertEqual(preset.temperature, 2.0)
        self.assertEqual(preset.top_p, 0.05)
        self.assertEqual(preset.repeat_penalty, 0.8)
        self.assertTrue(preset.allow_vision_in_subagent)
        self.assertFalse(preset.builtin)

        low_temp = TaskPreset.from_dict(
            "neg",
            {
                "temperature": -1.5,
                "top_p": 2.5,
                "repeat_penalty": 3.0,
            },
        )
        self.assertEqual(low_temp.temperature, 0.0)
        self.assertEqual(low_temp.top_p, 1.0)
        self.assertEqual(low_temp.repeat_penalty, 2.0)

        invalid = TaskPreset.from_dict(
            "bad_nums",
            {
                "thinking": "bogus",
                "temperature": "not-a-num",
                "top_p": True,
                "repeat_penalty": float("nan"),
            },
        )
        self.assertEqual(invalid.thinking, "auto")
        self.assertIsNone(invalid.temperature)
        self.assertIsNone(invalid.top_p)
        self.assertIsNone(invalid.repeat_penalty)

        as_dict = preset.to_dict()
        restored = TaskPreset.from_dict(as_dict["id"], as_dict, builtin=as_dict["builtin"])
        self.assertEqual(restored, preset)

    def test_custom_presets_and_builtin_override(self) -> None:
        config.save_custom_preset(
            "coding",
            {"temperature": 0.1, "system_guidance": "Override coding guidance"},
        )
        config.save_custom_preset(
            "shader_lab",
            {
                "label": "Shader Lab",
                "thinking": "high",
                "temperature": 0.4,
                "top_p": 0.9,
                "repeat_penalty": 1.0,
                "allow_vision_in_subagent": True,
            },
        )

        all_presets = get_all_presets()
        ids = [p.id for p in all_presets]
        self.assertEqual(ids[:7], list(BUILTIN_PRESETS.keys()))
        self.assertEqual(ids[7:], ["shader_lab"])

        coding = get_preset("coding")
        self.assertIsNotNone(coding)
        self.assertTrue(coding.builtin)
        self.assertEqual(coding.temperature, 0.1)
        self.assertEqual(coding.system_guidance, "Override coding guidance")

        # Case-insensitive by id and label
        by_label = get_preset("shader lab")
        self.assertIsNotNone(by_label)
        self.assertEqual(by_label.id, "shader_lab")
        self.assertFalse(by_label.builtin)
        self.assertIsNone(get_preset("missing_preset"))

    def test_resolve_thinking_for_model(self) -> None:
        # Auto / empty / non-thinking models
        self.assertIsNone(resolve_thinking_for_model("auto", ["off", "on"]))
        self.assertIsNone(resolve_thinking_for_model("", ["low", "medium", "high"]))
        self.assertIsNone(resolve_thinking_for_model("high", None))
        self.assertIsNone(resolve_thinking_for_model("high", []))

        # Binary models (off/on)
        self.assertIs(resolve_thinking_for_model("off", ["off", "on"]), False)
        for target in ("low", "medium", "high", "xhigh", "on"):
            self.assertIs(resolve_thinking_for_model(target, ["off", "on"]), True)

        # Multi-level with xhigh
        full_levels = ["low", "medium", "high", "xhigh"]
        self.assertEqual(resolve_thinking_for_model("off", full_levels), "low")
        self.assertEqual(resolve_thinking_for_model("low", full_levels), "low")
        self.assertEqual(resolve_thinking_for_model("medium", full_levels), "medium")
        self.assertEqual(resolve_thinking_for_model("high", full_levels), "high")
        self.assertEqual(resolve_thinking_for_model("xhigh", full_levels), "xhigh")
        self.assertEqual(resolve_thinking_for_model("on", full_levels), "medium")

        # Multi-level with off and without xhigh (e.g. gpt-oss)
        oss_levels = ["off", "low", "medium", "high"]
        self.assertIs(resolve_thinking_for_model("off", oss_levels), False)
        self.assertEqual(resolve_thinking_for_model("xhigh", oss_levels), "high")
        self.assertEqual(resolve_thinking_for_model("high", oss_levels), "high")

        # Missing intermediate level fallback
        self.assertEqual(resolve_thinking_for_model("on", ["low", "high"]), "high")
        self.assertEqual(resolve_thinking_for_model("medium", ["low", "high"]), "high")

    def test_resolve_effort_label_for_ui_and_chat_options(self) -> None:
        binary_ui = ["Auto", "Off", "On"]
        self.assertEqual(resolve_effort_label_for_ui("auto", binary_ui), "Auto")
        self.assertEqual(resolve_effort_label_for_ui("off", binary_ui), "Off")
        self.assertEqual(resolve_effort_label_for_ui("high", binary_ui), "On")
        self.assertEqual(resolve_effort_label_for_ui("xhigh", binary_ui), "On")

        no_off_ui = ["Auto", "Low", "Medium", "High"]
        self.assertEqual(resolve_effort_label_for_ui("off", no_off_ui), "Low")
        self.assertEqual(resolve_effort_label_for_ui("xhigh", no_off_ui), "High")
        self.assertEqual(resolve_effort_label_for_ui("on", no_off_ui), "Medium")

        base = {"num_ctx": 32768, "temperature": 0.9}
        merged_auto = preset_to_chat_options(BUILTIN_PRESETS["auto"], base)
        self.assertEqual(merged_auto, {"num_ctx": 32768, "temperature": 0.9})
        self.assertIsNot(merged_auto, base)

        merged_coding = preset_to_chat_options(BUILTIN_PRESETS["coding"], base)
        self.assertEqual(
            merged_coding,
            {
                "num_ctx": 32768,
                "temperature": 0.2,
                "top_p": 0.90,
                "repeat_penalty": 1.05,
            },
        )
        # base remains untouched
        self.assertEqual(base["temperature"], 0.9)


class TestConfigBrainstormExtensions(_IsolatedConfigMixin, unittest.TestCase):
    """Tests for Brainstorm v2.3.0 config defaults, validation, and CRUD helpers."""

    def setUp(self) -> None:
        self._setup_isolated_config()

    def tearDown(self) -> None:
        self._teardown_isolated_config()

    def test_defaults_and_validation(self) -> None:
        self.assertIs(config.get("brainstorm_barge_in"), True)
        self.assertEqual(config.get("brainstorm_preset"), "auto")
        self.assertEqual(config.get("brainstorm_custom_presets"), {})
        self.assertIs(config.get("brainstorm_allow_agent_preset_switch"), True)
        self.assertIs(config.get("brainstorm_allow_agent_mcp_connect"), True)
        self.assertEqual(config.get("brainstorm_project_settings"), {})
        self.assertEqual(config.get("brainstorm_auto_compact_pct"), 75)
        self.assertEqual(config.get("brainstorm_prompt_snippets"), {})

        # Clamping and invalid coercion on load()
        cases = [
            (0, 0),
            (30, 50),
            (99, 95),
            (82, 82),
            (True, 75),
            ("invalid", 75),
        ]
        for raw_pct, expected_pct in cases:
            config._CONFIG_FILE.write_text(
                json.dumps(
                    {
                        "brainstorm_auto_compact_pct": raw_pct,
                        "brainstorm_preset": "",
                        "brainstorm_custom_presets": ["bad"],
                        "brainstorm_project_settings": "bad",
                        "brainstorm_prompt_snippets": 123,
                        "brainstorm_allow_agent_preset_switch": 0,
                        "brainstorm_allow_agent_mcp_connect": False,
                    }
                ),
                encoding="utf-8",
            )
            config._config = None
            loaded = config.load()
            self.assertEqual(loaded["brainstorm_auto_compact_pct"], expected_pct)
            self.assertEqual(loaded["brainstorm_preset"], "auto")
            self.assertEqual(loaded["brainstorm_custom_presets"], {})
            self.assertEqual(loaded["brainstorm_project_settings"], {})
            self.assertEqual(loaded["brainstorm_prompt_snippets"], {})
            self.assertIs(loaded["brainstorm_allow_agent_preset_switch"], False)
            self.assertIs(loaded["brainstorm_allow_agent_mcp_connect"], False)

    def test_project_settings_crud(self) -> None:
        proj_dir = Path(self._tmp.name) / "MyProject"
        proj_dir.mkdir()

        self.assertEqual(config.get_project_brainstorm_settings(str(proj_dir)), {})

        updated = config.update_project_brainstorm_settings(
            str(proj_dir),
            {"preset": "visual_artist", "mcp_servers": ["blender", "gimp"]},
        )
        self.assertEqual(updated["preset"], "visual_artist")
        self.assertEqual(updated["mcp_servers"], ["blender", "gimp"])

        # Empty list is preserved; None removes the key
        updated_empty = config.update_project_brainstorm_settings(
            str(proj_dir),
            {"mcp_servers": []},
        )
        self.assertEqual(updated_empty["mcp_servers"], [])

        updated_removed = config.update_project_brainstorm_settings(
            str(proj_dir),
            {"mcp_servers": None},
        )
        self.assertNotIn("mcp_servers", updated_removed)
        self.assertEqual(updated_removed["preset"], "visual_artist")

        # Empty project path maps to __general__
        config.update_project_brainstorm_settings("", {"preset": "coding"})
        self.assertEqual(config.get_project_brainstorm_settings("")["preset"], "coding")

    def test_custom_presets_and_snippets_crud(self) -> None:
        config.save_custom_preset("my_preset", {"label": "Mine", "temperature": 0.4})
        self.assertIn("my_preset", config.get_custom_presets())
        self.assertTrue(config.delete_custom_preset("my_preset"))
        self.assertFalse(config.delete_custom_preset("my_preset"))

        config.save_prompt_snippet("Review", "Review for edge cases.")
        self.assertEqual(
            config.get_prompt_snippets(),
            {"Review": "Review for edge cases."},
        )
        self.assertTrue(config.delete_prompt_snippet("Review"))
        self.assertFalse(config.delete_prompt_snippet("Review"))
        self.assertEqual(config.get_prompt_snippets(), {})


class TestMCPScopingAndMedia(unittest.TestCase):
    """Tests for MCPManager server scoping and image media extraction."""

    def test_format_tool_result_with_media_and_backwards_compat(self) -> None:
        payload = {
            "isError": False,
            "content": [
                {"type": "text", "text": "Rendered frame 1"},
                {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="},
                {"type": "image", "mimeType": "image/jpeg", "data": ""},
            ],
        }
        ok, text, images = _format_tool_result_with_media(payload)
        self.assertTrue(ok)
        self.assertIn("Rendered frame 1", text)
        self.assertIn("[image: image/png, 12 chars base64]", text)
        self.assertEqual(
            images,
            [{"mime_type": "image/png", "data": "iVBORw0KGgo="}],
        )

        # Existing 2-tuple formatter stays identical
        ok2, text2 = _format_tool_result(payload)
        self.assertEqual((ok2, text2), (ok, text))

    def test_get_ollama_tools_allowed_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = MCPManager(config_path=Path(tmpdir) / "mcp.json")
            mgr.add_server("blender", command="uvx", args=["blender-mcp"])
            mgr.add_server("godot", command="npx", args=["godot-mcp"])

            fake_blender = MagicMock()
            fake_blender.is_connected = True
            fake_godot = MagicMock()
            fake_godot.is_connected = True

            mgr._clients["blender"] = fake_blender
            mgr._clients["godot"] = fake_godot
            mgr._tools_by_server["blender"] = [
                {"name": "render_viewport", "description": "Render", "inputSchema": {"type": "object"}}
            ]
            mgr._tools_by_server["godot"] = [
                {"name": "run_project", "description": "Run", "inputSchema": {"type": "object"}}
            ]

            all_tools = mgr.get_ollama_tools()
            self.assertEqual(
                {t["function"]["name"] for t in all_tools},
                {"mcp__blender__render_viewport", "mcp__godot__run_project"},
            )

            blender_only = mgr.get_ollama_tools(allowed_servers=["blender"])
            self.assertEqual(
                [t["function"]["name"] for t in blender_only],
                ["mcp__blender__render_viewport"],
            )

            none_allowed = mgr.get_ollama_tools(allowed_servers=[])
            self.assertEqual(none_allowed, [])

    def test_call_tool_with_media_on_clients_and_manager(self) -> None:
        cfg_stdio = MCPServerConfig(name="blender", transport="stdio", command="uvx")
        stdio_client = MCPStdioClient(cfg_stdio)
        with patch.object(
            stdio_client,
            "_request",
            return_value={
                "isError": False,
                "content": [
                    {"type": "text", "text": "Viewport captured"},
                    {"type": "image", "mimeType": "image/png", "data": "QUJD"},
                ],
            },
        ):
            ok, text, imgs = stdio_client.call_tool_with_media("screenshot", {})
            self.assertTrue(ok)
            self.assertIn("Viewport captured", text)
            self.assertEqual(imgs, [{"mime_type": "image/png", "data": "QUJD"}])

        cfg_http = MCPServerConfig(name="comfy", transport="http", url="http://127.0.0.1:8188/mcp")
        http_client = MCPHttpClient(cfg_http)
        with patch.object(
            http_client,
            "_request",
            side_effect=RuntimeError("conn refused"),
        ):
            ok, text, imgs = http_client.call_tool_with_media("gen", {})
            self.assertFalse(ok)
            self.assertIn("conn refused", text)
            self.assertEqual(imgs, [])

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = MCPManager(config_path=Path(tmpdir) / "mcp.json")
            mgr.add_server("blender", command="uvx", args=["blender-mcp"])
            fake_client = MagicMock()
            fake_client.is_connected = True
            fake_client.call_tool_with_media.return_value = (
                True,
                "Captured",
                [{"mime_type": "image/png", "data": "XYZ"}],
            )
            mgr._clients["blender"] = fake_client
            mgr._tools_by_server["blender"] = [{"name": "snap", "inputSchema": {"type": "object"}}]
            mgr._rebuild_tool_map()

            ok, text, imgs = mgr.call_tool_with_media("mcp__blender__snap", {"cam": "main"})
            self.assertTrue(ok)
            self.assertEqual(text, "Captured")
            self.assertEqual(imgs, [{"mime_type": "image/png", "data": "XYZ"}])

            ok_miss, text_miss, imgs_miss = mgr.call_tool_with_media("mcp__unknown__tool", {})
            self.assertFalse(ok_miss)
            self.assertIn("Unknown MCP tool", text_miss)
            self.assertEqual(imgs_miss, [])


if __name__ == "__main__":
    unittest.main()
