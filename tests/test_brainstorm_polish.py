"""Tests for audio_chimes and brainstorm_memory services."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ollama_gui.services import audio_chimes, brainstorm_memory

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


class TestAudioChimes(unittest.TestCase):
    """Test synthesized earcons and safe playback guards."""

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_generate_chime_all_kinds(self) -> None:
        for kind in ("listen", "barge_in", "tool_start", "tool_done"):
            with self.subTest(kind=kind):
                arr = audio_chimes.generate_chime(kind)
                self.assertIsNotNone(arr)
                self.assertEqual(arr.ndim, 1)
                self.assertEqual(arr.dtype, np.float32)
                self.assertGreater(arr.size, 0)
                peak = float(np.max(np.abs(arr)))
                self.assertLessEqual(peak, 0.2)
                self.assertGreater(peak, 0.0)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_generate_chime_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            audio_chimes.generate_chime("unknown_kind")

    def test_play_chime_disabled_is_immediate_noop(self) -> None:
        with patch("ollama_gui.services.audio_chimes.threading.Thread") as mock_thread:
            audio_chimes.play_chime("listen", enabled=False)
            mock_thread.assert_not_called()


class TestBrainstormMemory(unittest.TestCase):
    """Test project memory persistence and thread compaction helpers."""

    def test_memory_file_path_project_and_general(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            expected_project = Path(tmpdir) / "BRAINSTORM_MEMORY.md"
            self.assertEqual(brainstorm_memory.memory_file_path(tmpdir), expected_project)

        fake_home = Path("C:/mock_home") if Path("C:/").exists() else Path("/mock_home")
        with patch("ollama_gui.services.brainstorm_memory.Path.home", return_value=fake_home):
            expected_general = fake_home / ".ollama_gui" / "brainstorm" / "general_memory.md"
            self.assertEqual(brainstorm_memory.memory_file_path(""), expected_general)
            self.assertEqual(
                brainstorm_memory.memory_file_path(str(fake_home / "nonexistent_dir_xyz")),
                expected_general,
            )

    def test_save_load_and_tail_truncation_in_project_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(brainstorm_memory.load_project_memory(tmpdir), "")

            saved_path = brainstorm_memory.save_project_memory(tmpdir, "HEAD_OLD_" + "x" * 50 + "_TAIL_NEW")
            self.assertTrue(saved_path.is_file())

            loaded = brainstorm_memory.load_project_memory(tmpdir, max_chars=20)
            self.assertEqual(len(loaded), 20)
            self.assertTrue(loaded.endswith("_TAIL_NEW"))
            self.assertNotIn("HEAD_OLD_", loaded)

    def test_append_project_memory_project_and_mocked_general(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            project_dir = Path(tmpdir) / "proj"
            project_dir.mkdir()
            p1 = brainstorm_memory.append_project_memory(str(project_dir), "Use Hann window for chimes")
            p2 = brainstorm_memory.append_project_memory(str(project_dir), "Keep compaction threshold at 60%")
            self.assertEqual(p1, p2)
            text = p1.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("# Brainstorm Memory\n\n"))
            self.assertIn("Use Hann window for chimes", text)
            self.assertIn("Keep compaction threshold at 60%", text)

        with tempfile.TemporaryDirectory() as tmp_home:
            with patch(
                "ollama_gui.services.brainstorm_memory.Path.home",
                return_value=Path(tmp_home),
            ):
                gen_path = brainstorm_memory.append_project_memory("", "General note")
                self.assertEqual(
                    gen_path,
                    Path(tmp_home) / ".ollama_gui" / "brainstorm" / "general_memory.md",
                )
                self.assertIn("General note", brainstorm_memory.load_project_memory(""))

    def test_estimate_messages_tokens(self) -> None:
        msgs = [
            {"role": "user", "content": "a" * 40, "thinking": "b" * 20},
            {"role": "assistant", "content": "c" * 20},
        ]
        self.assertEqual(brainstorm_memory.estimate_messages_tokens(msgs), 20)
        self.assertEqual(brainstorm_memory.estimate_messages_tokens([]), 0)

    def test_should_compact_thread(self) -> None:
        short_msgs = [{"role": "user", "content": "x" * 400} for _ in range(5)]
        self.assertFalse(brainstorm_memory.should_compact_thread(short_msgs, num_ctx=1000))

        long_msgs = [{"role": "user", "content": "x" * 240} for _ in range(10)]
        # 10 * 240 = 2400 chars -> 600 tokens == int(1000 * 0.60)
        self.assertTrue(brainstorm_memory.should_compact_thread(long_msgs, num_ctx=1000))
        self.assertFalse(brainstorm_memory.should_compact_thread(long_msgs, num_ctx=0))
        self.assertFalse(brainstorm_memory.should_compact_thread(long_msgs, num_ctx=2000))

    def test_build_compaction_prompt(self) -> None:
        old_msgs = [
            {"role": "user", "content": "Let's refactor audio_chimes.py"},
            {"role": "assistant", "content": "Agreed, keeping zero new deps."},
        ]
        prompt = brainstorm_memory.build_compaction_prompt(old_msgs)
        self.assertEqual(len(prompt), 2)
        self.assertEqual(prompt[0]["role"], "system")
        self.assertEqual(prompt[1]["role"], "user")
        self.assertIn("audio_chimes.py", prompt[1]["content"])
        self.assertIn("decisions", prompt[1]["content"].lower())

    def test_apply_compaction(self) -> None:
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"} for i in range(10)]
        compacted = brainstorm_memory.apply_compaction(msgs, "  Summary bullets here.  ", keep_recent=4)
        self.assertEqual(len(compacted), 6)
        self.assertEqual(compacted[0], {"role": "user", "content": "[Earlier conversation summary]"})
        self.assertEqual(compacted[1], {"role": "assistant", "content": "Summary bullets here."})
        self.assertEqual([m["content"] for m in compacted[2:]], ["msg-6", "msg-7", "msg-8", "msg-9"])

        unchanged = brainstorm_memory.apply_compaction(msgs[:4], "Summary", keep_recent=6)
        self.assertEqual(unchanged, msgs[:4])
        self.assertIsNot(unchanged, msgs[:4])


if __name__ == "__main__":
    unittest.main()
