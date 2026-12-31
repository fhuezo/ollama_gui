"""Tests for audio_chimes and brainstorm_memory services."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_play_chime_uses_output_stream_serialized_under_lock(self) -> None:
        mock_stream = MagicMock()
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = mock_stream
        mock_ctx.__exit__.return_value = False
        mock_sd = SimpleNamespace(OutputStream=MagicMock(return_value=mock_ctx))

        class _InlineThread:
            def __init__(self, target=None, **_kwargs) -> None:
                self._target = target

            def start(self) -> None:
                if self._target:
                    self._target()

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch("ollama_gui.services.audio_chimes.threading.Thread", side_effect=_InlineThread),
        ):
            audio_chimes.play_chime("listen", output_device_index=2, enabled=True)

        mock_sd.OutputStream.assert_called_once()
        mock_stream.write.assert_called_once()


class TestVoiceEngineFixes(unittest.TestCase):
    """Focused regression tests for VoiceEngine locking, callbacks, and error cleanup."""

    def test_start_recording_failure_resets_rec_active(self) -> None:
        from ollama_gui.services.voice_engine import VoiceEngine

        eng = VoiceEngine()
        mock_sd = SimpleNamespace(InputStream=MagicMock(side_effect=RuntimeError("mic busy")))
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            with self.assertRaises(RuntimeError):
                eng.start_recording()
        self.assertFalse(eng.is_recording)
        self.assertIsNone(eng._rec_stream)

    def test_stop_speaking_prevents_stale_on_session_done(self) -> None:
        from ollama_gui.services.voice_engine import VoiceEngine

        eng = VoiceEngine()
        done_calls: list[str] = []
        eng.begin_speech_session(on_session_done=lambda: done_calls.append("done"))
        eng.stop_speaking()
        self.assertEqual(done_calls, [])
        self.assertFalse(eng.is_speech_session_active)

    def test_synthesize_sentence_serializes_kokoro_create(self) -> None:
        from ollama_gui.services.voice_engine import VoiceEngine

        eng = VoiceEngine()
        in_flight = 0
        overlap = False
        counter_lock = threading.Lock()

        def _fake_create(text, voice=None, speed=None, lang=None):
            nonlocal in_flight, overlap
            with counter_lock:
                in_flight += 1
                if in_flight > 1:
                    overlap = True
            import time

            time.sleep(0.05)
            with counter_lock:
                in_flight -= 1
            return ([0.1, 0.2], 24000)

        eng._tts_model = SimpleNamespace(create=_fake_create)
        threads = [
            threading.Thread(target=eng.synthesize_sentence, args=(f"hello {i}",))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)
        self.assertFalse(overlap)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_hands_free_on_speech_cancelled_and_mic_switch_isolation(self) -> None:
        from ollama_gui.services.voice_engine import VoiceEngine

        eng = VoiceEngine()
        cancelled_ev = threading.Event()
        cancelled_count = 0

        def _on_cancelled() -> None:
            nonlocal cancelled_count
            cancelled_count += 1
            cancelled_ev.set()

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )

        # Force AdaptiveVAD fallback and capture callback
        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch("ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session", side_effect=RuntimeError("no silero")),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.02,
                silence_getter=lambda: 0.5,
                on_level=None,
                on_speech_start=None,
                on_utterance_audio=lambda _a: None,
                on_speech_cancelled=_on_cancelled,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]
            first_stop = eng._hf_stop

            # Trigger empty force_send -> must fire on_speech_cancelled
            eng.force_send_hands_free()
            cb(np.zeros((512, 1), dtype=np.float32), 512, None, None)
            self.assertTrue(cancelled_ev.wait(timeout=2.0))
            self.assertGreaterEqual(cancelled_count, 1)

            # Simulate mic switch -> old stop event stays set while new session runs
            eng.start_hands_free(
                device_index=1,
                threshold_getter=lambda: 0.02,
                silence_getter=lambda: 0.5,
                on_level=None,
                on_speech_start=None,
                on_utterance_audio=lambda _a: None,
            )
            self.assertTrue(first_stop.is_set())
            self.assertFalse(eng._hf_stop.is_set())
            eng.stop_hands_free()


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


class TestFormatToolLogLine(unittest.TestCase):
    """Tests for format_tool_log_line argument preview helper."""

    def test_known_tools_preview_and_fallback(self) -> None:
        from ollama_gui.views.brainstorm_view import format_tool_log_line

        self.assertEqual(
            format_tool_log_line("web_search", {"query": "Juxtappose app"}, "1 web result(s) via Bing"),
            '🔧 web_search("Juxtappose app") → 1 web result(s) via Bing\n',
        )
        self.assertEqual(
            format_tool_log_line("read_file", {"path": "ollama_gui/app.py"}, "Read 120 lines"),
            '🔧 read_file("ollama_gui/app.py") → Read 120 lines\n',
        )
        self.assertEqual(
            format_tool_log_line("run_command", {"command": "pytest   tests/\n  -v"}, "Exit 0"),
            '🔧 run_command("pytest tests/ -v") → Exit 0\n',
        )

    def test_truncation_and_empty_args(self) -> None:
        from ollama_gui.views.brainstorm_view import format_tool_log_line

        long_q = "a" * 60
        out = format_tool_log_line("web_search", {"query": long_q}, "0 results")
        self.assertEqual(out, f'🔧 web_search("{"a" * 47}…") → 0 results\n')

        self.assertEqual(
            format_tool_log_line("web_search", {}, "Empty query"),
            "🔧 web_search → Empty query\n",
        )
        self.assertEqual(
            format_tool_log_line("web_search", None, "Empty query"),
            "🔧 web_search → Empty query\n",
        )
        self.assertEqual(
            format_tool_log_line("list_ollama_models", {"ignored": "x"}, "3 model(s)"),
            "🔧 list_ollama_models → 3 model(s)\n",
        )


if __name__ == "__main__":
    unittest.main()
