"""Unit tests for new chimes, ScratchOffloader, brainstorm_guide, memory MCP preset, and context-engineering skill."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from ollama_gui.services import audio_chimes
from ollama_gui.services.brainstorm_guide import GUIDE_TOPICS, get_guide_section
from ollama_gui.services.context_offload import ScratchOffloader
from ollama_gui.services.mcp_manager import MCP_PRESETS, MCPServerConfig
from ollama_gui.services.skills_manager import STARTER_SKILLS

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


class TestCallChimes(unittest.TestCase):
    """Tests for call_start and call_end earcons."""

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_call_start_and_call_end_chimes(self) -> None:
        for kind in ("call_start", "call_end"):
            with self.subTest(kind=kind):
                arr = audio_chimes.generate_chime(kind)
                self.assertIsNotNone(arr)
                self.assertEqual(arr.ndim, 1)
                self.assertEqual(arr.dtype, np.float32)
                self.assertGreater(arr.size, 0)
                peak = float(np.max(np.abs(arr)))
                self.assertGreater(peak, 0.0)
                self.assertLessEqual(peak, 0.14)


class TestScratchOffloader(unittest.TestCase):
    """Tests for ScratchOffloader disk offloading, inspection, pruning, and cleanup."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.scratch_dir = Path(self._tmp.name) / "scratch"
        self.offloader = ScratchOffloader(
            base_dir=self.scratch_dir,
            threshold_chars=100,
            preview_chars=40,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_passthrough_below_threshold_does_not_create_dir(self) -> None:
        short = "short output"
        out, scratch_id = self.offloader.maybe_offload("run_command", short)
        self.assertEqual(out, short)
        self.assertIsNone(scratch_id)
        self.assertFalse(self.scratch_dir.exists())

    def test_offload_read_and_search(self) -> None:
        lines = [f"line {i}: alpha beta gamma" if i != 42 else "line 42: NEEDLE_TOKEN here" for i in range(1, 80)]
        payload = "\n".join(lines)
        out, scratch_id = self.offloader.maybe_offload("grep_search", payload)

        self.assertIsNotNone(scratch_id)
        assert scratch_id is not None
        self.assertTrue(self.scratch_dir.is_dir())
        self.assertTrue((self.scratch_dir / f"{scratch_id}.txt").is_file())
        self.assertIn(f"scratch_id={scratch_id}", out)
        self.assertIn(f"total_chars={len(payload)}", out)
        self.assertIn(f"total_lines={len(lines)}", out)
        self.assertIn("read_scratch(", out)
        self.assertIn("search_scratch(", out)

        ok_read, slice_text = self.offloader.read_scratch(scratch_id, start_line=40, end_line=44)
        self.assertTrue(ok_read)
        self.assertIn("42: line 42: NEEDLE_TOKEN here", slice_text)
        self.assertNotIn("39: line 39:", slice_text)

        ok_search, search_text = self.offloader.search_scratch(scratch_id, "needle_token")
        self.assertTrue(ok_search)
        self.assertIn("42: line 42: NEEDLE_TOKEN here", search_text)

    def test_rejects_traversal_scratch_ids(self) -> None:
        bad_ids = [
            "../secret",
            "..\\secret",
            "a/b",
            "a\\b",
            "foo.txt",
            "..",
            "",
            "id\n",
            "bad id",
        ]
        for bad in bad_ids:
            with self.subTest(bad=bad):
                ok_r, msg_r = self.offloader.read_scratch(bad)
                self.assertFalse(ok_r)
                self.assertIn("Invalid scratch_id", msg_r)

                ok_s, msg_s = self.offloader.search_scratch(bad, "test")
                self.assertFalse(ok_s)
                self.assertIn("Invalid scratch_id", msg_s)

    def test_prune_old_tool_messages_preserves_recent_and_scratch_id(self) -> None:
        msgs = [
            {"role": "user", "content": "start"},
            {
                "role": "tool",
                "name": "read_file",
                "content": (
                    "[Output offloaded to scratch: scratch_id=read_file_1 | total_chars=9000 | total_lines=200]\n"
                    + ("A" * 800)
                ),
            },
            {"role": "tool", "name": "short_tool", "content": "ok"},
            {"role": "tool", "name": "recent_1", "content": "R1_" + ("B" * 800)},
            {"role": "tool", "name": "recent_2", "content": "R2_" + ("C" * 800)},
            {"role": "tool", "name": "recent_3", "content": "R3_" + ("D" * 800)},
        ]
        orig_old_content = msgs[1]["content"]

        pruned = self.offloader.prune_old_tool_messages(
            msgs, keep_recent_tool_msgs=3, max_old_chars=600
        )

        # Does not mutate input
        self.assertEqual(msgs[1]["content"], orig_old_content)
        self.assertEqual(len(pruned), len(msgs))
        # Old oversized tool message is compacted and keeps scratch_id
        self.assertIn("scratch_id=read_file_1", pruned[1]["content"])
        self.assertIn("Earlier tool output compacted", pruned[1]["content"])
        self.assertLess(len(pruned[1]["content"]), len(orig_old_content))
        # Short old tool message untouched
        self.assertEqual(pruned[2]["content"], "ok")
        # Last 3 tool messages preserved untouched
        self.assertEqual(pruned[3]["content"], msgs[3]["content"])
        self.assertEqual(pruned[4]["content"], msgs[4]["content"])
        self.assertEqual(pruned[5]["content"], msgs[5]["content"])

    def test_prune_old_tool_messages_strips_older_tool_images_only(self) -> None:
        msgs = [
            {"role": "user", "content": "User uploaded mockup", "images": ["user_img_b64"]},
            {
                "role": "user",
                "content": "[Visual inspection image(s) loaded by tool: img_1]",
                "images": ["tool_img_1"],
            },
            {
                "role": "user",
                "content": "[Visual inspection image(s) loaded by tool: img_2]",
                "images": ["tool_img_2"],
            },
            {
                "role": "user",
                "content": "[Visual inspection image(s) loaded by tool: img_3]",
                "images": ["tool_img_3"],
            },
        ]

        pruned = self.offloader.prune_old_tool_messages(
            msgs, keep_recent_tool_msgs=3, keep_recent_tool_images=2
        )

        # Input list untouched
        self.assertEqual(msgs[1]["images"], ["tool_img_1"])
        # User's own image is never stripped
        self.assertEqual(pruned[0]["images"], ["user_img_b64"])
        # Oldest tool-injected image message has images stripped and note replaced
        self.assertNotIn("images", pruned[1])
        self.assertIn("pruned from older step", pruned[1]["content"])
        self.assertIn("view_image", pruned[1]["content"])
        # Most recent 2 tool-injected image messages preserved
        self.assertEqual(pruned[2]["images"], ["tool_img_2"])
        self.assertEqual(pruned[3]["images"], ["tool_img_3"])

    def test_cleanup_old_files(self) -> None:
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        old_file = self.scratch_dir / "old_1.txt"
        fresh_file = self.scratch_dir / "fresh_1.txt"
        keep_non_txt = self.scratch_dir / "notes.md"
        old_file.write_text("old", encoding="utf-8")
        fresh_file.write_text("fresh", encoding="utf-8")
        keep_non_txt.write_text("keep", encoding="utf-8")

        old_mtime = time.time() - (80 * 3600)
        os.utime(old_file, (old_mtime, old_mtime))
        os.utime(keep_non_txt, (old_mtime, old_mtime))

        deleted = self.offloader.cleanup_old_files(max_age_hours=72)
        self.assertEqual(deleted, 1)
        self.assertFalse(old_file.exists())
        self.assertTrue(fresh_file.exists())
        self.assertTrue(keep_non_txt.exists())


class TestBrainstormGuideAndPresets(unittest.TestCase):
    """Tests for brainstorm_guide, memory MCP preset, and context-engineering skill."""

    def test_guide_topics_and_fallback(self) -> None:
        expected_topics = {
            "noise",
            "mic",
            "voice",
            "barge_in",
            "permissions",
            "context",
            "hotkeys",
            "call_mode",
        }
        self.assertTrue(expected_topics.issubset(set(GUIDE_TOPICS.keys())))

        all_text = get_guide_section("all")
        for topic in expected_topics:
            sec = get_guide_section(topic)
            self.assertTrue(sec.strip())
            self.assertIn(sec, all_text)

        unknown = get_guide_section("nonexistent_topic")
        self.assertIn("Unknown guide topic", unknown)
        for topic in expected_topics:
            self.assertIn(topic, unknown)

    def test_memory_mcp_preset(self) -> None:
        self.assertIn("memory", MCP_PRESETS)
        preset = MCP_PRESETS["memory"]
        self.assertEqual(preset["command"], "npx")
        self.assertEqual(preset["args"], ["-y", "@modelcontextprotocol/server-memory"])
        self.assertIn("Knowledge Graph", preset.get("description", ""))
        cfg = MCPServerConfig.from_dict("memory", preset)
        self.assertEqual(cfg.transport, "stdio")
        self.assertEqual(cfg.command, "npx")

    def test_context_engineering_starter_skill(self) -> None:
        self.assertIn("context-engineering", STARTER_SKILLS)
        skill = STARTER_SKILLS["context-engineering"]
        self.assertIn("read_file", skill)
        self.assertIn("read_scratch", skill)
        self.assertIn("search_scratch", skill)
        self.assertIn("remember_decision", skill)
        self.assertIn("run_subagent", skill)


if __name__ == "__main__":
    unittest.main()
