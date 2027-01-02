"""Tests for audio_chimes and brainstorm_memory services."""

from __future__ import annotations

import base64
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import customtkinter as ctk

from ollama_gui.services import audio_chimes, brainstorm_memory
from ollama_gui.utils import config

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


class TestBrainstormAttachments(unittest.TestCase):
    """Tests for universal file & image attachment loaders, formatters, and BrainstormView chips."""

    def test_load_attachment_file_text_code_and_repo_doc(self) -> None:
        from ollama_gui.views.brainstorm_view import load_attachment_file

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            md_path = root / "notes.md"
            md_path.write_text("# Title\n\nSome notes.", encoding="utf-8")
            py_path = root / "script.py"
            py_path.write_text("print('hi')\n", encoding="utf-8")
            json_path = root / "data.json"
            json_path.write_text('{"ok": true}\n', encoding="utf-8")

            res_md = load_attachment_file(md_path)
            self.assertEqual(res_md["kind"], "file")
            self.assertEqual(res_md["name"], "notes.md")
            self.assertEqual(res_md["content"], "# Title\n\nSome notes.")
            self.assertEqual(res_md["chars"], len("# Title\n\nSome notes."))
            self.assertFalse(res_md["truncated"])

            res_py = load_attachment_file(py_path)
            self.assertEqual(res_py["kind"], "file")
            self.assertIn("print('hi')", res_py["content"])

            res_json = load_attachment_file(json_path)
            self.assertEqual(res_json["kind"], "file")
            self.assertIn('"ok": true', res_json["content"])

        repo_doc = Path(__file__).resolve().parent.parent / "docs" / "BLENDER_MCP_SETUP.md"
        if repo_doc.is_file():
            doc_res = load_attachment_file(repo_doc)
            self.assertEqual(doc_res["kind"], "file")
            self.assertEqual(doc_res["name"], "BLENDER_MCP_SETUP.md")
            self.assertGreater(doc_res["chars"], 0)

    def test_load_attachment_file_truncation(self) -> None:
        from ollama_gui.views.brainstorm_view import load_attachment_file

        with tempfile.TemporaryDirectory() as tmpdir:
            big_path = Path(tmpdir) / "big.txt"
            big_path.write_text("A" * 200, encoding="utf-8")
            res = load_attachment_file(big_path, max_chars=50)
            self.assertTrue(res["truncated"])
            self.assertEqual(res["chars"], 200)
            self.assertEqual(res["content"], ("A" * 50) + "\n\n[... truncated ...]")

    def test_load_attachment_file_image_png(self) -> None:
        from PIL import Image

        from ollama_gui.views.brainstorm_view import load_attachment_file

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "sample.png"
            Image.new("RGB", (32, 24), color=(10, 120, 240)).save(img_path, format="PNG")
            res = load_attachment_file(img_path)
            self.assertEqual(res["kind"], "image")
            self.assertEqual(res["name"], "sample.png")
            raw = base64.b64decode(res["b64"])
            self.assertTrue(raw.startswith(b"\x89PNG"))

    def test_load_attachment_file_docx(self) -> None:
        from ollama_gui.views.brainstorm_view import load_attachment_file

        xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>First paragraph.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Second </w:t></w:r><w:r><w:t>line.</w:t></w:r></w:p>"
            "</w:body>"
            "</w:document>"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = Path(tmpdir) / "sample.docx"
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr("word/document.xml", xml.encode("utf-8"))
            res = load_attachment_file(docx_path)
            self.assertEqual(res["kind"], "file")
            self.assertEqual(res["name"], "sample.docx")
            self.assertEqual(res["content"], "First paragraph.\nSecond line.")
            self.assertFalse(res["truncated"])

    def test_load_attachment_file_rejects_binary_and_missing(self) -> None:
        from ollama_gui.views.brainstorm_view import load_attachment_file

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "blob.bin"
            bin_path.write_bytes(b"ELF\x00\x01\x02\x03")
            with self.assertRaises(ValueError):
                load_attachment_file(bin_path)
            with self.assertRaises(FileNotFoundError):
                load_attachment_file(Path(tmpdir) / "does_not_exist.txt")

    def test_format_attached_file_label(self) -> None:
        from ollama_gui.views.brainstorm_view import format_attached_file_label

        self.assertEqual(
            format_attached_file_label({"name": "notes.txt", "chars": 512, "truncated": False}),
            "notes.txt (512 B)",
        )
        self.assertEqual(
            format_attached_file_label({"name": "BLENDER_MCP_SETUP.md", "chars": 4301, "truncated": False}),
            "BLENDER_MCP_SETUP.md (4.2 KB)",
        )
        self.assertEqual(
            format_attached_file_label({"name": "huge.log", "chars": 10240, "truncated": True}),
            "huge.log (10.0 KB, truncated)",
        )

    def test_format_attached_files_for_prompt(self) -> None:
        from ollama_gui.views.brainstorm_view import format_attached_files_for_prompt

        self.assertEqual(format_attached_files_for_prompt("Hello", []), "Hello")

        files = [{"name": "BLENDER_MCP_SETUP.md", "content": "# Setup\nRun blender."}]
        out = format_attached_files_for_prompt("Summarize this", files)
        self.assertIn("Summarize this", out)
        self.assertIn('<attached_file name="BLENDER_MCP_SETUP.md">\n# Setup\nRun blender.\n</attached_file>', out)

        out_empty = format_attached_files_for_prompt("   ", files)
        self.assertTrue(out_empty.startswith("Please review the attached file(s).\n\n"))
        self.assertIn('<attached_file name="BLENDER_MCP_SETUP.md">', out_empty)

    def test_brainstorm_view_attachment_chips_and_transcript_rendering(self) -> None:
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                store = BrainstormStore(store_file=tmp_path / "threads.json")

                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    root.update()

                f1 = {
                    "kind": "file",
                    "name": "notes.txt",
                    "path": str(tmp_path / "notes.txt"),
                    "content": "SECRET_FILE_BODY_LINE",
                    "chars": 21,
                    "truncated": False,
                }
                view._add_pending_files([f1])
                root.update()

                self.assertEqual(len(view._pending_files), 1)
                self.assertEqual(view._file_badge.cget("text"), "📄 notes.txt ✕")
                self.assertEqual(view._attach_chip_frame.winfo_manager(), "grid")
                self.assertEqual(view._file_badge.winfo_manager(), "pack")
                self.assertEqual(view._shot_badge.winfo_manager(), "")

                # Coexist with image attachment
                view._add_pending_images(["ZmFrZV9iNjQ="])
                root.update()
                self.assertEqual(view._shot_badge.winfo_manager(), "pack")
                self.assertEqual(view._file_badge.winfo_manager(), "pack")

                # Clearing files preserves pending images
                view._clear_pending_files()
                root.update()
                self.assertEqual(view._pending_files, [])
                self.assertEqual(view._pending_images, ["ZmFrZV9iNjQ="])
                self.assertEqual(view._file_badge.winfo_manager(), "")
                self.assertEqual(view._shot_badge.winfo_manager(), "pack")
                self.assertEqual(view._attach_chip_frame.winfo_manager(), "grid")

                # Clearing images hides the strip completely
                view._clear_pending_screenshot()
                root.update()
                self.assertEqual(view._pending_images, [])
                self.assertEqual(view._attach_chip_frame.winfo_manager(), "")

                # Verify _send_text_input allows sending with empty text when files are pending
                view._add_pending_files([f1])
                view._input_box.delete("1.0", "end")
                with patch.object(view, "_start_turn") as mock_start:
                    view._send_text_input()
                mock_start.assert_called_once_with("Please review the attached file(s).")
                view._clear_pending_files()

                # Verify _start_turn + _finish_turn saves full <attached_file> in m["content"]
                # while keeping display_text + attached_files compact in transcript
                view._display_to_model = {"Gemma 4": "gemma4"}
                view._model_to_display = {"gemma4": "Gemma 4"}
                view._model_var.set("Gemma 4")
                thread = store.create_thread(project_path="", model="gemma4")
                view._active_thread = thread
                view._add_pending_files([f1])
                with (
                    patch.object(
                        fake_app.client,
                        "chat",
                        return_value={"content": "Looks good!", "thinking": "", "tool_calls": [], "meta": {}},
                    ),
                    patch(
                        "ollama_gui.views.brainstorm_view.run_in_thread",
                        side_effect=lambda fn, on_success=None, on_error=None: on_success(fn()) if on_success else fn(),
                    ),
                ):
                    view._start_turn("Check this file")
                    root.update()

                saved_user = view._active_thread.messages[0]
                self.assertIn('<attached_file name="notes.txt">', saved_user["content"])
                self.assertIn("SECRET_FILE_BODY_LINE", saved_user["content"])
                self.assertEqual(saved_user["display_text"], "Check this file")
                self.assertEqual(saved_user["attached_files"], ["notes.txt (21 B)"])

                # Follow-up API messages include full attached content from thread history
                followup_msgs = view._build_api_messages("And what about line 1?")
                self.assertTrue(
                    any("SECRET_FILE_BODY_LINE" in m.get("content", "") for m in followup_msgs if m.get("role") == "user")
                )

                # Re-rendering thread shows compact chip + display_text without dumping raw XML
                view._render_active_thread()
                root.update()
                transcript_text = view._transcript._textbox.get("1.0", "end")
                self.assertIn("📄 [Attached: notes.txt (21 B)]", transcript_text)
                self.assertIn("Check this file", transcript_text)
                self.assertNotIn("SECRET_FILE_BODY_LINE", transcript_text)
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


class TestBrainstormModelAwareEffortAndTemp(unittest.TestCase):
    """Tests for v1.9.5 model-aware reasoning effort and temperature helpers & sync."""

    def test_build_effort_options(self) -> None:
        from ollama_gui.views.brainstorm_view import build_effort_options

        self.assertEqual(
            build_effort_options(["low", "medium", "high", "xhigh"]),
            ["Auto", "Low", "Medium", "High", "XHigh"],
        )
        self.assertEqual(
            build_effort_options(["off", "on"]),
            ["Auto", "Off", "On"],
        )
        self.assertEqual(
            build_effort_options(["off", "ON", "off", "auto"]),
            ["Auto", "Off", "On"],
        )
        self.assertEqual(
            build_effort_options([]),
            ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"],
        )
        self.assertEqual(
            build_effort_options(None),
            ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"],
        )

    def test_snap_effort_choice(self) -> None:
        from ollama_gui.views.brainstorm_view import snap_effort_choice

        muse_opts = ["Auto", "Low", "Medium", "High", "XHigh"]
        qwen_opts = ["Auto", "Off", "On"]

        self.assertEqual(snap_effort_choice("Off", muse_opts), "Low")
        self.assertEqual(snap_effort_choice("XHigh", muse_opts), "XHigh")
        self.assertEqual(snap_effort_choice("Auto", muse_opts), "Auto")
        self.assertEqual(snap_effort_choice("Medium", qwen_opts), "On")
        self.assertEqual(snap_effort_choice("XHigh", qwen_opts), "On")
        self.assertEqual(snap_effort_choice("Unknown", qwen_opts), "Auto")

    def test_resolve_think_param_for_model(self) -> None:
        from ollama_gui.views.brainstorm_view import resolve_think_param_for_model

        muse_levels = ["low", "medium", "high", "xhigh"]
        self.assertEqual(resolve_think_param_for_model("Off", muse_levels), "low")
        self.assertEqual(resolve_think_param_for_model("XHigh", muse_levels), "xhigh")
        self.assertEqual(resolve_think_param_for_model("Low", muse_levels), "low")

        qwen_levels = ["off", "on"]
        self.assertIs(resolve_think_param_for_model("Off", qwen_levels), False)
        self.assertIs(resolve_think_param_for_model("On", qwen_levels), True)
        self.assertIs(resolve_think_param_for_model("Medium", qwen_levels), True)

        # Auto inherits saved_model_think
        self.assertIsNone(resolve_think_param_for_model("Auto", muse_levels, None))
        self.assertIsNone(resolve_think_param_for_model("Auto", muse_levels, ""))
        self.assertIs(resolve_think_param_for_model("Auto", muse_levels, True), True)
        self.assertIs(resolve_think_param_for_model("Auto", muse_levels, False), False)
        self.assertIs(resolve_think_param_for_model("Auto", qwen_levels, "on"), True)
        self.assertIs(resolve_think_param_for_model("Auto", qwen_levels, "off"), False)
        self.assertEqual(resolve_think_param_for_model("Auto", muse_levels, "high"), "high")

    def test_parse_temp_selection(self) -> None:
        from ollama_gui.views.brainstorm_view import parse_temp_selection

        self.assertIsNone(parse_temp_selection("🌡 Auto"))
        self.assertIsNone(parse_temp_selection("auto"))
        self.assertIsNone(parse_temp_selection(""))
        self.assertIsNone(parse_temp_selection("not-a-number"))
        self.assertAlmostEqual(parse_temp_selection("🌡 0.4") or 0.0, 0.4)
        self.assertAlmostEqual(parse_temp_selection("0.6") or 0.0, 0.6)
        self.assertEqual(parse_temp_selection("-1.5"), 0.0)
        self.assertEqual(parse_temp_selection("9.9"), 2.0)

    def test_brainstorm_view_top_bar_effort_temp_sync_and_turn_options(self) -> None:
        from ollama_gui.models.data_models import LocalModel, ModelDetails
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            config.save({"brainstorm_effort": "Off", "brainstorm_temperature": "0.4"})

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                muse_model = LocalModel(
                    name="muse-glimmer:latest",
                    size=1000,
                    size_display="1.0 KB",
                    digest="sha256:muse",
                    modified_at="2026-01-01T00:00:00Z",
                )
                qwen_model = LocalModel(
                    name="qwen4:latest",
                    size=1000,
                    size_display="1.0 KB",
                    digest="sha256:qwen4",
                    modified_at="2026-01-01T00:00:00Z",
                )
                fake_app.model_manager.refresh_models.return_value = [muse_model, qwen_model]

                def _fake_details(name: str) -> ModelDetails:
                    if name == "muse-glimmer:latest":
                        return ModelDetails(
                            name=name,
                            family="qwen3",
                            parameter_size="35B",
                            quantization="Q4_K_M",
                            thinking_levels=["low", "medium", "high", "xhigh"],
                        )
                    return ModelDetails(
                        name=name,
                        family="qwen3",
                        parameter_size="35B",
                        quantization="Q4_K_M",
                        thinking_levels=["off", "on"],
                    )

                fake_app.model_manager.get_model_details.side_effect = _fake_details
                store = BrainstormStore(store_file=tmp_path / "threads.json")

                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                    patch(
                        "ollama_gui.views.brainstorm_view.run_in_thread",
                        side_effect=lambda fn, on_success=None, on_error=None: (
                            on_success(fn()) if on_success else fn()
                        ),
                    ),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    root.update()

                    self.assertEqual(view._temp_var.get(), "🌡 0.4")

                    # Refresh models -> picks muse-glimmer:latest, snaps Off -> Low without clobbering saved config
                    view.refresh_models()
                    root.update()
                    self.assertEqual(view._active_model_name, "muse-glimmer:latest")
                    self.assertEqual(view._effort_values, ["Auto", "Low", "Medium", "High", "XHigh"])
                    self.assertEqual(view._effort_var.get(), "Low")
                    self.assertEqual(config.get("brainstorm_effort"), "Off")
                    self.assertEqual(view._resolve_think_param(), "low")

                    # Switch to qwen4 -> snaps Low -> On
                    view._on_model_changed("qwen4:latest")
                    root.update()
                    self.assertEqual(view._effort_values, ["Auto", "Off", "On"])
                    self.assertEqual(view._effort_var.get(), "On")
                    self.assertIs(view._resolve_think_param(), True)

                    # Switch back to muse-glimmer from cache & choose XHigh + temp 0.2
                    view._on_model_changed("muse-glimmer:latest")
                    root.update()
                    self.assertEqual(fake_app.model_manager.get_model_details.call_count, 2)
                    view._on_effort_changed("XHigh")
                    view._on_temp_changed("🌡 0.2")
                    self.assertEqual(config.get("brainstorm_effort"), "XHigh")
                    self.assertEqual(config.get("brainstorm_temperature"), "0.2")

                    # Start turn passes temperature override and model-resolved think
                    thread = store.create_thread(project_path="", model="muse-glimmer:latest")
                    view._active_thread = thread
                    fake_app.client.chat.return_value = {
                        "content": "Done",
                        "thinking": "",
                        "tool_calls": [],
                        "meta": {},
                    }
                    view._start_turn("Test prompt")
                    root.update()
                    chat_kwargs = fake_app.client.chat.call_args.kwargs
                    self.assertEqual(chat_kwargs["think"], "xhigh")
                    self.assertEqual(chat_kwargs["options"]["temperature"], 0.2)
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


class TestBrainstormSecurityAndAgentLoopFixes(unittest.TestCase):
    """Regression tests for decompression/zip-bomb guards, LoopGuard+image merge, non-vision guard, and v2.1.2."""

    def test_version_is_2_3_1(self) -> None:
        import ollama_gui

        self.assertEqual(ollama_gui.__version__, "2.3.1")

    def test_load_attachment_file_image_size_and_pixel_guards_and_draft(self) -> None:
        from PIL import Image

        from ollama_gui.views.brainstorm_view import (
            _MAX_ATTACHED_IMAGE_BYTES,
            _MAX_ATTACHED_IMAGE_PIXELS,
            load_attachment_file,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_path = root / "sample.jpg"
            Image.new("RGB", (64, 48), color=(30, 90, 180)).save(img_path, format="JPEG")

            # Draft hint is called when supported
            from PIL import JpegImagePlugin

            draft_calls: list[tuple[str, tuple[int, int]]] = []
            orig_draft = JpegImagePlugin.JpegImageFile.draft

            def _spy_draft(self_im, mode, size):
                draft_calls.append((mode, size))
                return orig_draft(self_im, mode, size)

            with patch.object(JpegImagePlugin.JpegImageFile, "draft", new=_spy_draft):
                res = load_attachment_file(img_path)
            self.assertEqual(res["kind"], "image")
            self.assertIn(("RGB", (1280, 1280)), draft_calls)

            # Reject oversized image file (> 25 MB) before opening
            import stat

            fake_stat = SimpleNamespace(st_size=_MAX_ATTACHED_IMAGE_BYTES + 1, st_mode=stat.S_IFREG | 0o644)
            with (
                patch("pathlib.Path.stat", return_value=fake_stat),
                patch("PIL.Image.open") as mock_open,
            ):
                with self.assertRaisesRegex(ValueError, "25 MB"):
                    load_attachment_file(img_path)
                mock_open.assert_not_called()

            # Reject > 40 MP image before decoding/copying
            fake_im = MagicMock()
            fake_im.__enter__.return_value = fake_im
            fake_im.__exit__.return_value = False
            fake_im.size = (8000, 6000)  # 48 MP > 40 MP
            self.assertGreater(8000 * 6000, _MAX_ATTACHED_IMAGE_PIXELS)
            with patch("PIL.Image.open", return_value=fake_im):
                with self.assertRaisesRegex(ValueError, "40 MP"):
                    load_attachment_file(img_path)
                fake_im.copy.assert_not_called()

    def test_extract_docx_text_zip_bomb_guards(self) -> None:
        from ollama_gui.views.brainstorm_view import (
            _MAX_ATTACHED_RAW_BYTES,
            _extract_docx_text,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = Path(tmpdir) / "bomb.docx"
            with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", b"<w:document/>")

            # Guard 1: raw .docx stat size > limit
            with patch("pathlib.Path.stat", return_value=SimpleNamespace(st_size=_MAX_ATTACHED_RAW_BYTES + 1)):
                with self.assertRaisesRegex(ValueError, "attachment limit"):
                    _extract_docx_text(docx_path)

            # Guard 2: uncompressed XML zip entry size > limit
            fake_info = SimpleNamespace(file_size=_MAX_ATTACHED_RAW_BYTES + 10)
            with patch("zipfile.ZipFile.getinfo", return_value=fake_info):
                with self.assertRaisesRegex(ValueError, "uncompressed XML"):
                    _extract_docx_text(docx_path)

    def test_merge_step_followup_user_message_combines_images_and_guard(self) -> None:
        from ollama_gui.views.brainstorm_view import _merge_step_followup_user_message

        merged = _merge_step_followup_user_message(
            ["img_b64_1"],
            ["screen.png (100x80)"],
            "Do not repeat the same read_file call.",
        )
        self.assertIsNotNone(merged)
        assert merged is not None
        self.assertEqual(merged["role"], "user")
        self.assertEqual(merged["images"], ["img_b64_1"])
        self.assertIn("screen.png (100x80)", merged["content"])
        self.assertIn("[System note: Do not repeat the same read_file call.]", merged["content"])

        self.assertIsNone(_merge_step_followup_user_message([], [], None))

    def test_non_vision_model_guard_and_loop_guard_merge_in_turn(self) -> None:
        from ollama_gui.models.data_models import LocalModel, ModelDetails
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            config.save({"brainstorm_tools_enabled": True})

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                text_only = LocalModel(
                    name="text-only:latest",
                    size=1000,
                    size_display="1.0 KB",
                    digest="sha256:txt",
                    modified_at="2026-01-01T00:00:00Z",
                    capabilities=["completion", "tools"],
                )
                vision_model = LocalModel(
                    name="vision-ok:latest",
                    size=1000,
                    size_display="1.0 KB",
                    digest="sha256:vis",
                    modified_at="2026-01-01T00:00:00Z",
                    capabilities=["completion", "tools", "vision"],
                )
                fake_app.model_manager.refresh_models.return_value = [text_only, vision_model]
                fake_app.model_manager.get_model_details.return_value = ModelDetails(
                    name="text-only:latest",
                    family="llama",
                    parameter_size="8B",
                    quantization="Q4_K_M",
                    capabilities=["completion", "tools"],
                )
                store = BrainstormStore(store_file=tmp_path / "threads.json")

                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                    patch(
                        "ollama_gui.views.brainstorm_view.run_in_thread",
                        side_effect=lambda fn, on_success=None, on_error=None: (
                            on_success(fn()) if on_success else fn()
                        ),
                    ),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    view.refresh_models()
                    root.update()

                    # Non-vision model strips images and warns
                    view._on_model_changed("text-only:latest")
                    view._active_thread = store.create_thread(project_path="", model="text-only:latest")
                    view._add_pending_images(["ZmFrZUltZw=="], [{"name": "ui.png", "source": "attach"}])
                    captured: list[list[dict]] = []
                    fake_app.client.chat.side_effect = lambda **kw: (
                        captured.append(kw["messages"])
                        or {"content": "Text only reply.", "thinking": "", "tool_calls": [], "meta": {}}
                    )
                    view._start_turn("Look at this")
                    root.update()

                    sent_user = captured[0][-1]
                    self.assertNotIn("images", sent_user)
                    self.assertIn("does not support vision", sent_user["content"])
                    self.assertIn("skipping image payload", view._transcript._textbox.get("1.0", "end"))

                    # Unknown capabilities preserve existing image behavior
                    view._display_to_model["unknown-caps:latest"] = "unknown-caps:latest"
                    view._model_to_display["unknown-caps:latest"] = "unknown-caps:latest"
                    view._model_var.set("unknown-caps:latest")
                    view._active_model_name = "unknown-caps:latest"
                    view._add_pending_images(["ZmFrZUltZzI="], [{"name": "ui2.png", "source": "attach"}])
                    captured.clear()
                    view._start_turn("Check this too")
                    root.update()
                    self.assertEqual(captured[0][-1].get("images"), ["ZmFrZUltZzI="])
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_settings_dialog_updates_hotkey_status_dynamically_and_allows_none(self) -> None:
        from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog

        root = ctk.CTk()
        root.withdraw()
        try:
            state = {
                "hotkey": "Ctrl+Alt+Space",
                "hotkey_values": ["Ctrl+Alt+Space", "Ctrl+Shift+Space", "Disabled"],
                "hotkey_status": "● Active",
                "mute_hotkey": "Ctrl+Alt+M",
                "mute_hotkey_values": ["Ctrl+Alt+M", "Ctrl+Shift+M", "Disabled"],
                "mute_hotkey_status": "● Active",
            }
            dlg = BrainstormSettingsDialog(
                root,
                state=state,
                callbacks={
                    "on_hotkey": lambda _v: "Conflict: already bound",
                    "on_mute_hotkey": lambda _v: None,
                },
            )
            root.update()

            hk_menu = dlg._widgets["hotkey"]
            hk_menu.cget("command")("Ctrl+Shift+Space")
            mute_menu = dlg._widgets["mute_hotkey"]
            mute_menu.cget("command")("Ctrl+Shift+M")
            root.update()

            self.assertEqual(dlg._widgets["hotkey_status"].cget("text"), "Conflict: already bound")
            # Callback returning None leaves existing status intact (backwards-compatible)
            self.assertEqual(dlg._widgets["mute_hotkey_status"].cget("text"), "● Active")
            dlg._close()
            root.update()
        finally:
            try:
                root.destroy()
            except Exception:
                pass


class TestBrainstormResizableUIAndVoiceWiring(unittest.TestCase):
    """v2.2.0 regression tests for SplitSash, 5-column layout, reflow, prosody stripping, and Pocket TTS."""

    def test_split_sash_drag_scaling_and_reset(self) -> None:
        from ollama_gui.views.components.split_sash import SplitSash

        root = ctk.CTk()
        root.withdraw()
        try:
            starts: list[bool] = []
            deltas: list[float] = []
            ends: list[bool] = []
            resets: list[bool] = []

            sash = SplitSash(
                root,
                on_drag_start=lambda: starts.append(True),
                on_drag=lambda d: deltas.append(d),
                on_drag_end=lambda: ends.append(True),
                on_reset=lambda: resets.append(True),
            )
            sash.pack()
            root.update()

            with patch.object(sash, "_get_widget_scaling", return_value=1.25):
                sash._handle_press(SimpleNamespace(x_root=500))
                sash._handle_motion(SimpleNamespace(x_root=625))
                sash._handle_release(SimpleNamespace())
                sash._handle_double_click(SimpleNamespace())

            self.assertEqual(starts, [True])
            self.assertEqual(len(deltas), 1)
            self.assertAlmostEqual(deltas[0], 100.0, places=3)
            self.assertEqual(ends, [True])
            self.assertEqual(resets, [True])
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    def test_brainstorm_view_5col_resize_clamping_reflow_and_persistence(self) -> None:
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            proj_dir = tmp_path / "sample_proj"
            (proj_dir / "src" / "very_long_nested_subsystem").mkdir(parents=True)
            long_rel = "src/very_long_nested_subsystem/controller_manager_impl.py"
            (proj_dir / long_rel).write_text("print('ok')\n", encoding="utf-8")

            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            config.save(
                {
                    "brainstorm_nav_width": 260,
                    "brainstorm_drawer_width": 380,
                    "brainstorm_active_project": str(proj_dir),
                }
            )

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                store = BrainstormStore(store_file=tmp_path / "threads.json")

                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    view.pack(fill="both", expand=True)
                    root.update()

                    # Verify 5-column layout & initial widths
                    self.assertEqual(view._nav_width, 260)
                    self.assertEqual(view._drawer_width, 380)
                    self.assertEqual(view._nav_panel.grid_info()["column"], 0)
                    self.assertEqual(view._nav_sash.grid_info()["column"], 1)
                    self.assertEqual(view._main.grid_info()["column"], 2)

                    # Switch to Files tab and confirm truncate_path_smart fits initial budget, then expands on drag
                    view._set_nav_tab("Files")
                    root.update()
                    file_refs = [w for w, kind, _ in view._nav_label_refs if kind == "file"]
                    self.assertTrue(file_refs)
                    initial_cb = file_refs[0]
                    initial_text = initial_cb.cget("text")
                    self.assertLessEqual(len(initial_text), view._nav_char_budget())
                    self.assertTrue(initial_text.endswith(".py"))
                    self.assertLess(view._nav_char_budget(), 30)

                    # Drag nav sash wider with 900px logical container -> protected MIN_MAIN=420 caps nav at 474
                    with (
                        patch.object(view, "winfo_width", return_value=900),
                        patch.object(view, "_get_widget_scaling", return_value=1.0),
                    ):
                        view._on_nav_sash_start()
                        view._on_nav_sash_drag(400.0)
                        self.assertEqual(view._nav_width, 474)
                        view._on_nav_sash_end()

                    # Same widget instance updated in-place (not destroyed/rebuilt) and reveals full filename
                    self.assertTrue(initial_cb.winfo_exists())
                    self.assertEqual(config.get("brainstorm_nav_width"), 474)
                    self.assertGreater(view._nav_char_budget(), 50)
                    self.assertIn("controller_manager_impl.py", initial_cb.cget("text"))

                    # Double-click reset restores default 260
                    with (
                        patch.object(view, "winfo_width", return_value=1280),
                        patch.object(view, "_get_widget_scaling", return_value=1.0),
                    ):
                        view._on_nav_sash_reset()
                    self.assertEqual(view._nav_width, 260)
                    self.assertEqual(config.get("brainstorm_nav_width"), 260)

                    # Opening drawer at logical width 1000 (< 1080) auto-collapses nav
                    with (
                        patch.object(view, "winfo_width", return_value=1000),
                        patch.object(view, "_get_widget_scaling", return_value=1.0),
                    ):
                        view._show_artifact_drawer("Plan")
                        root.update()
                        self.assertFalse(view._nav_visible)
                        self.assertTrue(view._drawer_visible)
                        self.assertEqual(view._drawer_sash.grid_info()["column"], 3)
                        self.assertEqual(view._artifact_drawer.grid_info()["column"], 4)

                        # Drag drawer sash left (-300 delta) -> clamped by MIN_MAIN=420 (1000 - 420 - 6 = 574)
                        view._on_drawer_sash_start()
                        view._on_drawer_sash_drag(-300.0)
                        self.assertEqual(view._drawer_width, 574)
                        view._on_drawer_sash_end()
                        self.assertEqual(config.get("brainstorm_drawer_width"), 574)
                        self.assertEqual(view._artifact_drawer._drawer_width, 574)

                        view._on_drawer_sash_reset()
                        self.assertEqual(view._drawer_width, 380)
                        self.assertEqual(config.get("brainstorm_drawer_width"), 380)
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_voice_wiring_prosody_tag_stripping_and_settings_state(self) -> None:
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView
        from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            config.save(
                {
                    "brainstorm_tts_engine": "pocket",
                    "brainstorm_pocket_voice": "cosette",
                    "brainstorm_pocket_clone_wav": str(tmp_path / "ref.wav"),
                    "brainstorm_expressive_voice": True,
                }
            )

            root = ctk.CTk()
            root.withdraw()
            view = None
            try:
                fake_app = MagicMock()
                fake_app.mcp_manager = MagicMock()
                fake_app.mcp_manager.list_servers.return_value = []
                store = BrainstormStore(store_file=tmp_path / "threads.json")

                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    view._deps_ok = True
                    view._in_call = True
                    view._display_to_model = {"Gemma 4": "gemma4"}
                    view._model_to_display = {"gemma4": "Gemma 4"}
                    view._model_var.set("Gemma 4")
                    view._active_model_name = "gemma4"
                    view._active_thread = store.create_thread(project_path="", model="gemma4")
                    root.update()

                    # Prewarm receives tts_engine="pocket"
                    with patch.object(view._voice, "prewarm_models") as mock_prewarm:
                        view.on_activated()
                        mock_prewarm.assert_called_once()
                        self.assertEqual(mock_prewarm.call_args.kwargs["tts_engine"], "pocket")

                    # Streaming [tone:warm] tag split across chunks is stripped from transcript/saved history
                    # while begin_speech_session receives engine/pocket_voice/clone_wav/expressive
                    def _fake_chat(**kwargs):
                        cb = kwargs["callback"]
                        cb("[tone:w", "", False, None)
                        cb("arm] Hello there! ", "", False, None)
                        cb("[tone:curious] How does this look?", "", True, {"eval_count": 5, "eval_duration": 1000})
                        return {
                            "content": "[tone:warm] Hello there! [tone:curious] How does this look?",
                            "thinking": "",
                            "tool_calls": [],
                            "meta": {"eval_count": 5, "eval_duration": 1000},
                        }

                    fake_app.client.chat.side_effect = _fake_chat
                    with (
                        patch.object(view._voice, "is_pocket_ready", return_value=True),
                        patch.object(view._voice, "is_kokoro_ready", return_value=True),
                        patch.object(view._voice, "begin_speech_session") as mock_begin,
                        patch.object(view._voice, "enqueue_sentence"),
                        patch.object(view._voice, "finish_speech_session"),
                        patch(
                            "ollama_gui.views.brainstorm_view.run_in_thread",
                            side_effect=lambda fn, on_success=None, on_error=None: (
                                on_success(fn()) if on_success else fn()
                            ),
                        ),
                    ):
                        view._start_turn("Test expressive voice")
                        root.update()

                        mock_begin.assert_called_once()
                        kw = mock_begin.call_args.kwargs
                        self.assertEqual(kw["engine"], "pocket")
                        self.assertEqual(kw["pocket_voice"], "cosette")
                        self.assertEqual(kw["clone_wav"], str(tmp_path / "ref.wav"))
                        self.assertTrue(kw["expressive"])

                    transcript_text = view._transcript._textbox.get("1.0", "end")
                    self.assertIn("Hello there!", transcript_text)
                    self.assertIn("How does this look?", transcript_text)
                    self.assertNotIn("[tone:", transcript_text)

                    saved_asst = view._active_thread.messages[-1]["content"]
                    self.assertEqual(saved_asst, "Hello there! How does this look?")
                    self.assertNotIn("[tone:", saved_asst)

                # BrainstormSettingsDialog accepts new state keys & invokes new callbacks
                events: list[tuple[str, Any]] = []
                dlg = BrainstormSettingsDialog(
                    root,
                    state={
                        "tts_engine": "pocket",
                        "pocket_voice": "cosette",
                        "pocket_voice_values": ["alba", "cosette", "javert", "male1", "custom"],
                        "pocket_clone_wav": str(tmp_path / "ref.wav"),
                        "expressive_voice": True,
                        "pocket_ready": False,
                    },
                    callbacks={
                        "on_tts_engine_change": lambda v: events.append(("engine", v)),
                        "on_pocket_voice_change": lambda v: events.append(("pv", v)),
                        "on_pocket_clone_wav_change": lambda v: events.append(("wav", v)),
                        "on_expressive_voice_change": lambda v: events.append(("expr", v)),
                        "on_download_pocket": lambda: events.append(("dl", True)),
                    },
                )
                root.update()
                self.assertEqual(dlg._vars["tts_engine"].get(), "Pocket TTS (Expressive)")
                dlg._widgets["tts_engine"].cget("command")("Kokoro (Fast)")
                dlg._widgets["pocket_voice"].cget("command")("javert")
                dlg._widgets["expressive_voice"].toggle()
                dlg._widgets["pocket_clone_wav_clear"].invoke()
                dlg._widgets["on_download_pocket"].invoke()
                root.update()

                recorded = dict(events)
                self.assertEqual(recorded["engine"], "kokoro")
                self.assertEqual(recorded["pv"], "javert")
                self.assertEqual(recorded["expr"], False)
                self.assertEqual(recorded["wav"], "")
                self.assertEqual(recorded["dl"], True)
                dlg._close()
                root.update()
            finally:
                if view is not None:
                    try:
                        view.shutdown()
                    except Exception:
                        pass
                try:
                    root.destroy()
                except Exception:
                    pass
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


class TestBrainstormV230Polish(unittest.TestCase):
    """v2.3.0 regression tests for presets, slash palette, time-travel, MCP refresh, and settings."""

    def _make_view(self, tmp_path: Path, **extra_cfg: Any):
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        config._CONFIG_DIR = tmp_path
        config._CONFIG_FILE = tmp_path / "config.json"
        config._config = None
        if extra_cfg:
            config.save(extra_cfg)

        root = ctk.CTk()
        root.withdraw()
        fake_app = MagicMock()
        fake_app.mcp_manager = MagicMock()
        fake_app.mcp_manager.list_servers.return_value = [SimpleNamespace(name="blender")]
        store = BrainstormStore(store_file=tmp_path / "threads.json")

        with (
            patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
            patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
            patch.object(BrainstormView, "_refresh_audio_devices"),
        ):
            mock_hk.return_value.start.return_value = (False, "disabled")
            view = BrainstormView(root, app=fake_app)
            view.pack(fill="both", expand=True)
            root.update()
        return root, view, fake_app, store

    def test_preset_dropdown_override_project_restore_and_agent_switch_cb(self) -> None:
        from ollama_gui.services.brainstorm_presets import get_preset

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            proj_a = tmp_path / "proj_a"
            proj_b = tmp_path / "proj_b"
            proj_a.mkdir()
            proj_b.mkdir()

            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, fake_app, store = self._make_view(
                    tmp_path,
                    brainstorm_active_project=str(proj_a),
                    brainstorm_allow_agent_preset_switch=True,
                )
                view._display_to_model = {"Gemma 4": "gemma4"}
                view._model_to_display = {"gemma4": "Gemma 4"}
                view._model_var.set("Gemma 4")
                view._active_model_name = "gemma4"

                # Select Coding preset -> updates global & per-project config and UI vars
                view._on_preset_selected("Coding")
                self.assertEqual(view._active_preset_id, "coding")
                self.assertEqual(view._preset_var.get(), "Coding")
                self.assertEqual(view._effort_var.get(), "High")
                self.assertEqual(view._temp_var.get(), "🌡 0.2")
                self.assertEqual(config.get("brainstorm_preset"), "coding")
                self.assertEqual(
                    config.get_project_brainstorm_settings(str(proj_a)).get("preset"),
                    "coding",
                )

                # System guidance + preset sampling options injected in _start_turn
                captured: list[dict[str, Any]] = []
                fake_app.client.chat.side_effect = lambda **kw: (
                    captured.append(kw)
                    or {"content": "Done", "thinking": "", "tool_calls": [], "meta": {}}
                )
                with patch(
                    "ollama_gui.views.brainstorm_view.run_in_thread",
                    side_effect=lambda fn, on_success=None, on_error=None: (
                        on_success(fn()) if on_success else fn()
                    ),
                ):
                    view._start_turn("Refactor helper")
                    root.update()

                self.assertAlmostEqual(captured[0]["options"]["top_p"], 0.90)
                self.assertAlmostEqual(captured[0]["options"]["repeat_penalty"], 1.05)
                self.assertAlmostEqual(captured[0]["options"]["temperature"], 0.2)
                self.assertIn("minimal, surgical diffs", captured[0]["messages"][0]["content"])

                # Manual Effort override flips dropdown to Custom without mutating Coding preset
                view._on_effort_changed("Low")
                self.assertEqual(view._active_preset_id, "custom")
                self.assertEqual(view._preset_var.get(), "Custom")
                self.assertEqual(get_preset("coding").thinking, "high")  # type: ignore[union-attr]

                # Save project B preset as visual_artist, switch to B, then back to A
                config.update_project_brainstorm_settings(str(proj_b), {"preset": "visual_artist"})
                view._select_project(str(proj_b))
                self.assertEqual(view._active_preset_id, "visual_artist")
                self.assertEqual(view._preset_var.get(), "Visual Artist")

                view._select_project(str(proj_a))
                self.assertEqual(view._active_preset_id, "coding")
                self.assertEqual(view._preset_var.get(), "Coding")

                # Agent switch_preset tool fires preset_changed_cb -> marshals UI update & dimmed log line
                res = view._tools.execute("switch_preset", {"preset": "tool_use", "reason": "Blender MCP"})
                root.update()
                self.assertTrue(res.ok)
                self.assertEqual(view._active_preset_id, "tool_use")
                self.assertEqual(view._preset_var.get(), "Tool / MCP")
                self.assertIn("Switched preset → Tool / MCP (Blender MCP)", view._transcript._textbox.get("1.0", "end"))
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_mid_turn_mcp_refresh_tool_records_and_inline_images(self) -> None:
        from PIL import Image

        from ollama_gui.services.brainstorm_tools import ToolResult

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, fake_app, store = self._make_view(tmp_path, brainstorm_tools_enabled=True)
                view._display_to_model = {"Vision": "vision:latest"}
                view._model_to_display = {"vision:latest": "Vision"}
                view._model_var.set("Vision")
                view._active_model_name = "vision:latest"
                view._active_thread = store.create_thread(project_path="", model="vision:latest")

                buf = __import__("io").BytesIO()
                Image.new("RGB", (64, 48), color=(40, 180, 90)).save(buf, format="PNG")
                img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

                base_tool = {"type": "function", "function": {"name": "connect_mcp_server", "parameters": {}}}
                new_mcp_tool = {"type": "function", "function": {"name": "mcp__blender__get_scene", "parameters": {}}}
                connected = {"flag": False}
                seen_tools_per_step: list[list[str]] = []

                def _fake_get_tools(plan_mode: bool = False):
                    tools = [base_tool]
                    if connected["flag"]:
                        tools.append(new_mcp_tool)
                    return tools

                def _fake_execute(name: str, args: dict[str, Any]):
                    if name == "connect_mcp_server":
                        connected["flag"] = True
                        return ToolResult(
                            ok=True,
                            summary="Connected blender",
                            output="Connected",
                            images=[img_b64],
                        )
                    return ToolResult(ok=True, summary="ok", output="done")

                call_num = {"n": 0}

                def _fake_chat(**kw):
                    seen_tools_per_step.append(
                        [t["function"]["name"] for t in (kw.get("tools") or [])]
                    )
                    call_num["n"] += 1
                    if call_num["n"] == 1:
                        return {
                            "content": "",
                            "thinking": "",
                            "tool_calls": [
                                {"function": {"name": "connect_mcp_server", "arguments": {"server": "blender"}}}
                            ],
                            "meta": {},
                        }
                    return {"content": "Scene ready.", "thinking": "", "tool_calls": [], "meta": {}}

                fake_app.client.chat.side_effect = _fake_chat
                with (
                    patch.object(view._tools, "get_ollama_tools", side_effect=_fake_get_tools),
                    patch.object(view._tools, "execute", side_effect=_fake_execute),
                    patch(
                        "ollama_gui.views.brainstorm_view.run_in_thread",
                        side_effect=lambda fn, on_success=None, on_error=None: (
                            on_success(fn()) if on_success else fn()
                        ),
                    ),
                ):
                    view._start_turn("Connect blender")
                    root.update()

                # Step 2 immediately saw mcp__blender__get_scene in tools!
                self.assertEqual(seen_tools_per_step[0], ["connect_mcp_server"])
                self.assertEqual(seen_tools_per_step[1], ["connect_mcp_server", "mcp__blender__get_scene"])

                # Tool call record stored & inline thumbnail ref retained
                self.assertEqual(len(view._tool_call_records), 1)
                rec = view._tool_call_records[0]
                self.assertEqual(rec["name"], "connect_mcp_server")
                self.assertTrue(rec["ok"])
                self.assertEqual(rec["output"], "Connected")
                self.assertGreaterEqual(rec["elapsed_s"], 0.0)
                self.assertEqual(len(view._inline_transcript_images), 1)

                # Clear session clears both records and inline image refs
                view._clear_session()
                self.assertEqual(view._tool_call_records, [])
                self.assertEqual(view._inline_transcript_images, [])
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_edit_rewind_fork_branch_and_slash_palette(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                config._CONFIG_DIR = tmp_path
                config._CONFIG_FILE = tmp_path / "config.json"
                config._config = None
                config.save_prompt_snippet("review", "Review this diff carefully.")

                root, view, _fake_app, store = self._make_view(tmp_path)
                thread = store.create_thread(project_path="", title="Main Thread", model="gemma4")
                store.update_thread(
                    thread.id,
                    messages=[
                        {"role": "user", "content": "First prompt", "display_text": "First prompt"},
                        {"role": "assistant", "content": "First reply"},
                        {"role": "user", "content": "Second prompt", "display_text": "Second prompt"},
                        {"role": "assistant", "content": "Second reply"},
                    ],
                )
                view._select_thread(thread.id)
                root.update()

                transcript_text = view._transcript._textbox.get("1.0", "end")
                self.assertIn("[Edit]", transcript_text)
                self.assertIn("[Fork]", transcript_text)

                # Fork at msg_idx=1 (First user+assistant pair) -> creates new branch
                view._fork_at_message(1)
                root.update()
                self.assertNotEqual(view._active_thread.id, thread.id)
                self.assertTrue(view._active_thread.title.endswith("(branch)"))
                self.assertEqual(len(view._active_thread.messages), 2)
                self.assertEqual(config.get("brainstorm_active_thread_id"), view._active_thread.id)

                # Switch back to original thread & Edit msg_idx=2 -> rewinds & populates input box
                view._select_thread(thread.id)
                view._edit_message_at(2)
                root.update()
                self.assertEqual(len(view._active_thread.messages), 2)
                self.assertEqual(view._input_box.get("1.0", "end-1c"), "Second prompt")

                # Slash palette show/hide + commands
                view._input_box.delete("1.0", "end")
                view._input_box.insert("1.0", "/preset")
                view._on_input_key_release(SimpleNamespace(keysym="t"))
                root.update()
                self.assertTrue(view._slash_palette.is_visible())
                self.assertEqual(view._on_input_nav_key("escape"), "break")
                self.assertFalse(view._slash_palette.is_visible())

                view._on_slash_command_selected("/preset creative")
                self.assertEqual(view._active_preset_id, "creative")
                self.assertEqual(view._input_box.get("1.0", "end-1c"), "")

                view._on_slash_command_selected("/mcp blender")
                self.assertEqual(
                    config.get_project_brainstorm_settings("").get("mcp_servers"),
                    ["blender"],
                )
                view._on_slash_command_selected("/mcp all")
                self.assertIsNone(
                    config.get_project_brainstorm_settings("").get("mcp_servers")
                )

                view._on_slash_command_selected("/review")
                self.assertEqual(view._input_box.get("1.0", "end-1c"), "Review this diff carefully.")

                pre_fork_id = view._active_thread.id
                view._on_slash_command_selected("/fork")
                self.assertNotEqual(view._active_thread.id, pre_fork_id)
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_auto_compact_pct_and_settings_dialog_v230_keys(self) -> None:
        from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, fake_app, store = self._make_view(
                    tmp_path, brainstorm_auto_compact_pct=0
                )
                view._display_to_model = {"Gemma 4": "gemma4"}
                view._model_to_display = {"gemma4": "Gemma 4"}
                view._model_var.set("Gemma 4")
                view._active_model_name = "gemma4"
                config.set_model_config("gemma4", {"num_ctx": 1000})
                long_msgs = [
                    {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 300}
                    for i in range(10)
                ]
                thread = store.create_thread(project_path="", model="gemma4")
                store.update_thread(thread.id, messages=long_msgs)
                view._select_thread(thread.id)

                # With auto-compact 0 (Off), _start_turn must not compact even with high usage
                fake_app.client.chat.return_value = {
                    "content": "Reply",
                    "thinking": "",
                    "tool_calls": [],
                    "meta": {},
                }
                with patch(
                    "ollama_gui.views.brainstorm_view.run_in_thread",
                    side_effect=lambda fn, on_success=None, on_error=None: (
                        on_success(fn()) if on_success else fn()
                    ),
                ):
                    view._start_turn("Hello")
                    root.update()
                # Only 1 chat call (the turn itself, no compaction call)
                self.assertEqual(fake_app.client.chat.call_count, 1)

                # Context meter highlights AMBER when usage > max(50, pct - 5)
                config.save({"brainstorm_auto_compact_pct": 75})
                # 10*300 = 3000 chars -> 750 tokens on 1000 ctx = 75% > 70%
                store.update_thread(thread.id, messages=long_msgs)
                view._active_thread = store.get_thread(thread.id)
                view._update_context_meter()
                self.assertEqual(view._ctx_meter_lbl.cget("text_color"), view.AMBER)

                # Settings dialog accepts new v2.3.0 state keys safely
                events: list[tuple[str, Any]] = []
                dlg = BrainstormSettingsDialog(
                    root,
                    state={
                        "brainstorm_allow_agent_preset_switch": False,
                        "brainstorm_allow_agent_mcp_connect": True,
                        "brainstorm_auto_compact_pct": 85,
                        "mcp_servers": ["blender", "filesystem"],
                        "project_mcp_servers": ["blender"],
                        "custom_presets": {},
                        "prompt_snippets": {},
                    },
                    callbacks={
                        "on_allow_agent_preset_switch": lambda v: events.append(("preset_sw", v)),
                        "on_allow_agent_mcp_connect": lambda v: events.append(("mcp_conn", v)),
                        "on_auto_compact_pct": lambda v: events.append(("compact", v)),
                        "on_project_mcp_scope": lambda v: events.append(("scope", v)),
                    },
                )
                root.update()
                self.assertFalse(dlg._vars["brainstorm_allow_agent_preset_switch"].get())
                self.assertEqual(dlg._vars["brainstorm_auto_compact_pct"].get(), "85%")
                dlg._widgets["brainstorm_auto_compact_pct"].cget("command")("65%")
                dlg._widgets["mcp_scope_all_btn"].invoke()
                root.update()
                self.assertIn(("compact", 65), events)
                self.assertIn(("scope", None), events)
                dlg._close()
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


class TestBrainstormV231PatienceAndFiles(unittest.TestCase):
    """v2.3.1 regression tests for Smart Turn Patience, extended Pause, and Files panel actions."""

    def _make_view(self, tmp_path: Path, **extra_cfg: Any):
        from ollama_gui.services.brainstorm_store import BrainstormStore
        from ollama_gui.views.brainstorm_view import BrainstormView

        config._CONFIG_DIR = tmp_path
        config._CONFIG_FILE = tmp_path / "config.json"
        config._config = None
        if extra_cfg:
            config.save(extra_cfg)

        root = ctk.CTk()
        root.withdraw()
        fake_app = MagicMock()
        fake_app.mcp_manager = MagicMock()
        fake_app.mcp_manager.list_servers.return_value = []
        store = BrainstormStore(store_file=tmp_path / "threads.json")

        with (
            patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
            patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
            patch.object(BrainstormView, "_refresh_audio_devices"),
        ):
            mock_hk.return_value.start.return_value = (False, "disabled")
            view = BrainstormView(root, app=fake_app)
            view.pack(fill="both", expand=True)
            root.update()
        return root, view, fake_app, store

    def test_smart_turn_patience_wiring_and_settings_dialog(self) -> None:
        from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, _fake_app, _store = self._make_view(
                    tmp_path,
                    brainstorm_smart_turn_patience="patient",
                    brainstorm_silence_sec=2.0,
                )
                self.assertEqual(view._smart_turn_patience, "patient")
                self.assertEqual(view._pause_var.get(), "2.0s")

                # Callback updates live state and persists config
                view._on_smart_turn_patience_changed("Snappy")
                self.assertEqual(view._smart_turn_patience, "snappy")
                self.assertEqual(config.get("brainstorm_smart_turn_patience"), "snappy")

                # start_hands_free receives smart_turn_patience_getter returning live patience
                with patch.object(view._voice, "start_hands_free") as mock_hf:
                    view._start_hands_free()
                    mock_hf.assert_called_once()
                    getter = mock_hf.call_args.kwargs.get("smart_turn_patience_getter")
                    self.assertIsNotNone(getter)
                    self.assertEqual(getter(), "snappy")
                    view._on_smart_turn_patience_changed("balanced")
                    self.assertEqual(getter(), "balanced")

                # BrainstormSettingsDialog exposes Smart Turn Patience + extended Pause values
                events: list[tuple[str, Any]] = []
                dlg = BrainstormSettingsDialog(
                    root,
                    state={
                        "smart_turn": True,
                        "smart_turn_patience": "balanced",
                        "pause": "2.0s",
                        "pause_values": ["0.6s", "0.9s", "1.2s", "1.5s", "2.0s"],
                    },
                    callbacks={
                        "on_smart_turn_patience": lambda v: events.append(("patience", v)),
                        "on_pause": lambda v: events.append(("pause", v)),
                    },
                )
                root.update()
                pause_menu = dlg._widgets["pause"]
                self.assertEqual(
                    list(pause_menu.cget("values")),
                    ["0.6s", "0.9s", "1.2s", "1.5s", "2.0s"],
                )
                self.assertEqual(dlg._vars["pause"].get(), "2.0s")

                pat_menu = dlg._widgets["smart_turn_patience"]
                self.assertEqual(list(pat_menu.cget("values")), ["Snappy", "Balanced", "Patient"])
                self.assertEqual(dlg._vars["smart_turn_patience"].get(), "Balanced")
                pat_menu.cget("command")("Patient")
                pause_menu.cget("command")("1.5s")
                root.update()
                self.assertIn(("patience", "patient"), events)
                self.assertIn(("pause", "1.5s"), events)
                dlg._close()
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_files_multiselect_pin_button_and_batch_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            proj_dir = tmp_path / "proj"
            proj_dir.mkdir()
            (proj_dir / "alpha.py").write_text("a = 1\n", encoding="utf-8")
            (proj_dir / "beta.py").write_text("b = 2\n", encoding="utf-8")

            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, _fake_app, store = self._make_view(
                    tmp_path, brainstorm_active_project=str(proj_dir)
                )
                thread = store.create_thread(project_path=str(proj_dir), model="gemma4", pinned_files=[])
                view._select_thread(thread.id)
                view._set_nav_tab("Files")
                root.update()

                self.assertIsNotNone(view._files_actions_var)
                self.assertEqual(view._files_actions_var.get(), "Actions")

                # Multi-select checkboxes toggle _selected_files & update Actions (N) without pinning
                cb_alpha, pin_alpha = view._file_row_widgets["alpha.py"]
                cb_beta, _pin_beta = view._file_row_widgets["beta.py"]
                cb_alpha.toggle()
                root.update()
                self.assertEqual(view._selected_files, {"alpha.py"})
                self.assertEqual(view._files_actions_var.get(), "Actions (1)")
                self.assertEqual(view._active_thread.pinned_files, [])

                cb_beta.toggle()
                root.update()
                self.assertEqual(view._selected_files, {"alpha.py", "beta.py"})
                self.assertEqual(view._files_actions_var.get(), "Actions (2)")
                self.assertEqual(view._active_thread.pinned_files, [])

                # Row Pin button toggles pin in 1 click without clearing selection
                pin_alpha.invoke()
                root.update()
                self.assertEqual(view._active_thread.pinned_files, ["alpha.py"])
                self.assertEqual(cb_alpha.cget("text_color"), view.TEXT)
                pin_alpha.invoke()
                root.update()
                self.assertEqual(view._active_thread.pinned_files, [])
                self.assertEqual(cb_alpha.cget("text_color"), view.TEXT_DIM)

                # Batch Add to Context (Pin) & Remove from Context (Unpin) + label reset
                view._on_files_action_selected("Add to Context (Pin)")
                root.update()
                self.assertEqual(set(view._active_thread.pinned_files), {"alpha.py", "beta.py"})
                self.assertEqual(view._files_actions_var.get(), "Actions (2)")

                view._on_files_action_selected("Remove from Context (Unpin)")
                root.update()
                self.assertEqual(view._active_thread.pinned_files, [])
                self.assertEqual(view._files_actions_var.get(), "Actions (2)")

                # Clear Selection resets set and Actions label
                view._on_files_action_selected("Clear Selection")
                root.update()
                self.assertEqual(view._selected_files, set())
                self.assertEqual(view._files_actions_var.get(), "Actions")

                # Switching project clears _selected_files
                view._selected_files.add("alpha.py")
                view._select_project("")
                self.assertEqual(view._selected_files, set())
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache

    def test_files_action_rename_and_delete(self) -> None:
        from ollama_gui.views.brainstorm_view import _RenameFileDialog

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            proj_dir = tmp_path / "proj"
            proj_dir.mkdir()
            (proj_dir / "old_name.py").write_text("x = 1\n", encoding="utf-8")
            (proj_dir / "remove_me.py").write_text("y = 2\n", encoding="utf-8")
            ext_file = tmp_path / "outside.md"
            ext_file.write_text("# Outside\n", encoding="utf-8")

            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            root = None
            view = None
            try:
                root, view, _fake_app, store = self._make_view(
                    tmp_path, brainstorm_active_project=str(proj_dir)
                )
                thread = store.create_thread(
                    project_path=str(proj_dir),
                    model="gemma4",
                    pinned_files=["old_name.py", "remove_me.py", str(ext_file)],
                )
                view._select_thread(thread.id)
                view._set_nav_tab("Files")
                root.update()

                # External file rename is rejected with notice
                view._files_action_rename(str(ext_file))
                self.assertIn("Cannot rename external file", view._transcript._textbox.get("1.0", "end"))

                # _RenameFileDialog pre-fills name and submits on _confirm
                submitted: list[str] = []
                dlg = _RenameFileDialog(
                    root,
                    rel_path="old_name.py",
                    current_name="old_name.py",
                    on_submit=submitted.append,
                )
                root.update()
                self.assertEqual(dlg._name_var.get(), "old_name.py")
                dlg._name_var.set("renamed.py")
                dlg._confirm()
                self.assertEqual(submitted, ["renamed.py"])

                # _files_action_rename updates pinned_files & _selected_files
                view._selected_files = {"old_name.py", "remove_me.py"}
                with patch(
                    "ollama_gui.views.brainstorm_view._RenameFileDialog",
                    side_effect=lambda _master, rel_path, current_name, on_submit=None: on_submit("renamed.py"),
                ):
                    view._files_action_rename("old_name.py")
                root.update()
                self.assertFalse((proj_dir / "old_name.py").exists())
                self.assertTrue((proj_dir / "renamed.py").is_file())
                self.assertIn("renamed.py", view._active_thread.pinned_files)
                self.assertNotIn("old_name.py", view._active_thread.pinned_files)
                self.assertIn("renamed.py", view._selected_files)
                self.assertNotIn("old_name.py", view._selected_files)

                # _files_action_delete skips external files, calls delete_project_files, updates pinned & selected
                view._selected_files.add(str(ext_file))
                view._selected_files.add("remove_me.py")
                with (
                    patch("ollama_gui.views.brainstorm_view.ConfirmationDialog") as mock_confirm,
                    patch(
                        "ollama_gui.views.brainstorm_view.delete_project_files",
                        return_value=(["remove_me.py"], []),
                    ) as mock_del,
                ):
                    view._files_action_delete([str(ext_file), "remove_me.py"])
                    mock_confirm.assert_called_once()
                    confirm_kw = mock_confirm.call_args.kwargs
                    self.assertIn("remove_me.py", confirm_kw["message"])
                    if sys.platform == "win32":
                        self.assertIn("Windows Recycle Bin", confirm_kw["message"])
                    confirm_kw["on_confirm"]()

                mock_del.assert_called_once_with(str(proj_dir), ["remove_me.py"])
                self.assertNotIn("remove_me.py", view._active_thread.pinned_files)
                self.assertNotIn("remove_me.py", view._selected_files)
                self.assertIn(str(ext_file), view._active_thread.pinned_files)
                self.assertTrue(ext_file.is_file())

                # Right-click context menu omits Rename/Delete for external files, includes for project files
                ext_menu = view._build_file_context_menu(str(ext_file), "outside.md", ext_file)
                ext_labels = [ext_menu.entrycget(i, "label") for i in range(ext_menu.index("end") + 1) if ext_menu.type(i) == "command"]
                self.assertIn("Unpin from Context", ext_labels)
                self.assertIn("Preview", ext_labels)
                self.assertNotIn("Rename…", ext_labels)
                self.assertNotIn("Delete…", ext_labels)

                proj_menu = view._build_file_context_menu("renamed.py", "renamed.py", proj_dir / "renamed.py")
                proj_labels = [proj_menu.entrycget(i, "label") for i in range(proj_menu.index("end") + 1) if proj_menu.type(i) == "command"]
                self.assertIn("Rename…", proj_labels)
                self.assertIn("Delete…", proj_labels)
            finally:
                if view is not None:
                    view.shutdown()
                if root is not None:
                    root.destroy()
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


if __name__ == "__main__":
    unittest.main()
