"""Tests for voice sync, mute engine, hallucination filter, prewarming, and hotkeys."""

from __future__ import annotations

import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ollama_gui.services.voice_engine import (
    TEXT_MODE_SYSTEM_PREFIX,
    VOICE_MODE_SYSTEM_PREFIX,
    VoiceEngine,
    filter_whisper_hallucination,
    truncate_text_by_fraction,
)
from ollama_gui.utils.hotkeys import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    GlobalHotkeyManager,
    parse_hotkey,
)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


class TestSystemPromptPrefixes(unittest.TestCase):
    """Verify voice and text mode system prompt prefixes."""

    def test_prefixes_present_and_well_formed(self) -> None:
        self.assertTrue(VOICE_MODE_SYSTEM_PREFIX.startswith("[LIVE VOICE MODE]"))
        self.assertIn("Whisper", VOICE_MODE_SYSTEM_PREFIX)
        self.assertIn("TTS", VOICE_MODE_SYSTEM_PREFIX)
        self.assertIn(
            "[Interrupted aloud here — remaining response was not heard by the user.]",
            VOICE_MODE_SYSTEM_PREFIX,
        )

        self.assertTrue(TEXT_MODE_SYSTEM_PREFIX.startswith("[TEXT MODE]"))
        self.assertIn("Markdown", TEXT_MODE_SYSTEM_PREFIX)


class TestWhisperHallucinationFilter(unittest.TestCase):
    """Test filter_whisper_hallucination across silence phantoms and real speech."""

    def test_short_or_quiet_hallucinations_dropped(self) -> None:
        for phrase in (
            "Thank you.",
            "thank you!",
            "Thanks for watching.",
            "Thank you for watching",
            "You",
            "bye...",
            "Goodbye!",
            "blank audio",
            "music",
            ".",
            "...",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(filter_whisper_hallucination(phrase, raw_rms=0.02, dur_sec=1.0), "")
                self.assertEqual(filter_whisper_hallucination(phrase, raw_rms=0.002, dur_sec=3.0), "")

    def test_long_loud_conditional_phrase_preserved(self) -> None:
        self.assertEqual(
            filter_whisper_hallucination("Thank you.", raw_rms=0.02, dur_sec=3.0),
            "Thank you.",
        )

    def test_real_speech_preserved_even_when_short_or_quiet(self) -> None:
        self.assertEqual(
            filter_whisper_hallucination("Check the voice engine.", raw_rms=0.002, dur_sec=1.1),
            "Check the voice engine.",
        )

    def test_unambiguous_markers_always_dropped(self) -> None:
        for marker in (
            "[BLANK_AUDIO]",
            "(blank audio)",
            "[silence]",
            "(SILENCE)",
            "[Music]",
            "(music)",
            "Subtitles by the Amara.org community",
            "Transcribed by someone",
            "amara.org",
        ):
            with self.subTest(marker=marker):
                self.assertEqual(filter_whisper_hallucination(marker, raw_rms=0.1, dur_sec=5.0), "")

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_transcribe_audio_applies_filter(self) -> None:
        eng = VoiceEngine()
        fake_stt = SimpleNamespace(
            transcribe=MagicMock(return_value=([SimpleNamespace(text=" Thank you. ")], None))
        )
        eng._stt_model = fake_stt
        eng._stt_model_name = "small.en"
        audio = np.ones(16000, dtype=np.float32) * 0.001
        text, _elapsed = eng.transcribe_audio(audio, model_size="small.en")
        self.assertEqual(text, "")


class TestTruncateTextByFraction(unittest.TestCase):
    """Test word-boundary splitting proportional to played fraction."""

    def test_edge_fractions_and_empty(self) -> None:
        self.assertEqual(truncate_text_by_fraction("", 0.5), ("", ""))
        self.assertEqual(truncate_text_by_fraction("   ", 0.5), ("", ""))
        self.assertEqual(truncate_text_by_fraction("  one two three  ", 0.0), ("", "one two three"))
        self.assertEqual(truncate_text_by_fraction("  one two three  ", -0.5), ("", "one two three"))
        self.assertEqual(truncate_text_by_fraction("  one two three  ", 1.0), ("one two three", ""))
        self.assertEqual(truncate_text_by_fraction("  one two three  ", 1.5), ("one two three", ""))

    def test_midpoint_splits_on_word_boundary(self) -> None:
        spoken, rem = truncate_text_by_fraction("one two three four", 0.5)
        self.assertEqual(spoken, "one two")
        self.assertEqual(rem, "three four")

        # Never splits inside a word
        text = "alpha beta gamma delta epsilon"
        for frac in (0.2, 0.4, 0.6, 0.8):
            s, r = truncate_text_by_fraction(text, frac)
            joined = " ".join(part for part in (s, r) if part)
            self.assertEqual(joined, text)


class TestMicMute(unittest.TestCase):
    """Test instant mute state and capture callbacks."""

    def test_set_and_is_muted(self) -> None:
        eng = VoiceEngine()
        self.assertFalse(eng.is_muted)
        eng.set_muted(True)
        self.assertTrue(eng.is_muted)
        eng.set_muted(False)
        self.assertFalse(eng.is_muted)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_start_recording_muted_skips_frames_and_emits_zero(self) -> None:
        eng = VoiceEngine()
        eng.set_muted(True)
        levels: list[float] = []
        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(InputStream=MagicMock(return_value=mock_stream))

        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            eng.start_recording(on_level=levels.append)
            cb = mock_sd.InputStream.call_args.kwargs["callback"]
            cb(np.ones((1024, 1), dtype=np.float32) * 0.5, 1024, None, None)
            audio = eng.stop_recording()

        self.assertEqual(levels, [0.0])
        self.assertEqual(len(audio), 0)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_hands_free_muted_flushes_active_utterance_when_long_enough(self) -> None:
        eng = VoiceEngine()
        levels: list[float] = []
        speech_started = threading.Event()
        cancelled_ev = threading.Event()
        utterance_ev = threading.Event()
        utterances: list[object] = []

        def _on_utt(audio) -> None:
            utterances.append(audio)
            utterance_ev.set()

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch(
                "ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session",
                side_effect=RuntimeError("no silero"),
            ),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.01,
                silence_getter=lambda: 1.0,
                on_level=levels.append,
                on_speech_start=speech_started.set,
                on_utterance_audio=_on_utt,
                on_speech_cancelled=cancelled_ev.set,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]

            # Feed >= 0.25s of speech (10 frames * 32ms = 0.32s)
            loud = np.ones((512, 1), dtype=np.float32) * 0.25
            for _ in range(10):
                cb(loud, 512, None, None)
            self.assertTrue(speech_started.wait(timeout=2.0))
            time.sleep(0.05)

            # Mute mid-utterance: callback emits 0.0 and worker flushes buffered speech to STT
            eng.set_muted(True)
            time.sleep(0.08)
            cb(loud, 512, None, None)

            self.assertTrue(utterance_ev.wait(timeout=2.0))
            self.assertEqual(levels[-1], 0.0)
            self.assertEqual(len(utterances), 1)
            self.assertGreaterEqual(len(utterances[0]), int(16000 * 0.25))  # type: ignore[arg-type]
            self.assertFalse(cancelled_ev.is_set())
            eng.stop_hands_free()

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_hands_free_muted_emits_zero_and_cancels_short_blip(self) -> None:
        eng = VoiceEngine()
        levels: list[float] = []
        speech_started = threading.Event()
        cancelled_ev = threading.Event()
        utterances: list[object] = []

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch(
                "ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session",
                side_effect=RuntimeError("no silero"),
            ),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.01,
                silence_getter=lambda: 1.0,
                on_level=levels.append,
                on_speech_start=speech_started.set,
                on_utterance_audio=utterances.append,
                on_speech_cancelled=cancelled_ev.set,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]

            # Feed < 0.25s speech blip (6 frames * 32ms = 0.192s)
            loud = np.ones((512, 1), dtype=np.float32) * 0.25
            for _ in range(6):
                cb(loud, 512, None, None)
            self.assertTrue(speech_started.wait(timeout=2.0))
            time.sleep(0.05)

            # Mute mid-blip: callback must emit 0.0 and worker must cancel cleanly without dispatching
            eng.set_muted(True)
            time.sleep(0.08)
            cb(loud, 512, None, None)

            self.assertTrue(cancelled_ev.wait(timeout=2.0))
            self.assertEqual(levels[-1], 0.0)
            self.assertEqual(utterances, [])
            eng.stop_hands_free()


class TestSpeechSessionSentenceEvents(unittest.TestCase):
    """Test begin_speech_session sentence start/done/interrupted events."""

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_sentence_events_full_playback(self) -> None:
        eng = VoiceEngine()
        events: list[tuple[str, str, float]] = []
        done_ev = threading.Event()

        mock_out = MagicMock()
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = mock_out
        mock_ctx.__exit__.return_value = False
        mock_sd = SimpleNamespace(OutputStream=MagicMock(return_value=mock_ctx))

        samples = np.ones(4800, dtype=np.float32) * 0.1
        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch.object(eng, "synthesize_sentence", return_value=(samples, 24000)),
        ):
            eng.begin_speech_session(
                on_session_done=done_ev.set,
                on_sentence_event=lambda kind, text, frac: events.append((kind, text, frac)),
            )
            eng.enqueue_sentence("First sentence.")
            eng.finish_speech_session()
            self.assertTrue(done_ev.wait(timeout=2.0))

        self.assertEqual(
            events,
            [
                ("start", "First sentence.", 0.0),
                ("done", "First sentence.", 1.0),
            ],
        )

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_sentence_events_mid_sentence_interrupt(self) -> None:
        eng = VoiceEngine()
        events: list[tuple[str, str, float]] = []
        started_writing = threading.Event()
        chunks_written = 0

        class _SlowOutputStream:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def write(self, _chunk) -> None:
                nonlocal chunks_written
                chunks_written += 1
                if chunks_written == 1:
                    started_writing.set()
                time.sleep(0.03)

        mock_sd = SimpleNamespace(OutputStream=MagicMock(return_value=_SlowOutputStream()))
        # 24000 samples @ 24kHz -> ~12 chunks of 1920 samples (~80ms each)
        samples = np.ones(24000, dtype=np.float32) * 0.1
        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch.object(eng, "synthesize_sentence", return_value=(samples, 24000)),
        ):
            eng.begin_speech_session(
                on_sentence_event=lambda kind, text, frac: events.append((kind, text, frac)),
            )
            eng.enqueue_sentence("Long sentence that gets interrupted.")
            self.assertTrue(started_writing.wait(timeout=2.0))
            eng.stop_speaking()

        self.assertEqual(events[0], ("start", "Long sentence that gets interrupted.", 0.0))
        self.assertEqual(len(events), 2)
        kind, text, frac = events[1]
        self.assertEqual(kind, "interrupted")
        self.assertEqual(text, "Long sentence that gets interrupted.")
        self.assertGreater(frac, 0.0)
        self.assertLess(frac, 1.0)


class TestPrewarmModels(unittest.TestCase):
    """Test prewarm_models deduplication per model size."""

    def test_prewarm_only_spawns_once_per_model_size(self) -> None:
        eng = VoiceEngine()
        stt_calls: list[str] = []
        tts_calls: list[str] = []
        done_small = threading.Event()
        done_medium = threading.Event()

        def _fake_stt(name: str):
            stt_calls.append(name)
            if name == "small.en":
                done_small.set()
            elif name == "medium.en":
                done_medium.set()
            return object()

        def _fake_tts():
            tts_calls.append("tts")
            return object()

        with (
            patch.object(eng, "load_stt", side_effect=_fake_stt),
            patch.object(eng, "is_kokoro_ready", return_value=True),
            patch.object(eng, "load_tts", side_effect=_fake_tts),
        ):
            eng.prewarm_models("small.en")
            eng.prewarm_models("small.en")
            eng.prewarm_models("small.en")
            self.assertTrue(done_small.wait(timeout=2.0))
            time.sleep(0.05)
            self.assertEqual(stt_calls, ["small.en"])
            self.assertEqual(len(tts_calls), 1)

            eng.prewarm_models("medium.en")
            self.assertTrue(done_medium.wait(timeout=2.0))
            time.sleep(0.05)
            self.assertEqual(stt_calls, ["small.en", "medium.en"])


class TestHotkeys(unittest.TestCase):
    """Verify hotkey parsing and independent GlobalHotkeyManager instances."""

    def test_parse_mute_and_ptt_hotkeys(self) -> None:
        self.assertEqual(
            parse_hotkey("Ctrl+Shift+M"),
            (MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, ord("M")),
        )
        self.assertEqual(
            parse_hotkey("Alt+M"),
            (MOD_ALT | MOD_NOREPEAT, ord("M")),
        )

    def test_multiple_independent_hotkey_managers(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Win32 only")
        m1 = GlobalHotkeyManager()
        m2 = GlobalHotkeyManager()
        try:
            ok1, _msg1 = m1.start("Ctrl+Alt+Shift+F11", lambda: None)
            ok2, _msg2 = m2.start("Ctrl+Alt+Shift+F12", lambda: None)
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertEqual(m1.active_spec, "Ctrl+Alt+Shift+F11")
            self.assertEqual(m2.active_spec, "Ctrl+Alt+Shift+F12")
        finally:
            m1.stop()
            m2.stop()
        self.assertEqual(m1.active_spec, "")
        self.assertEqual(m2.active_spec, "")


if __name__ == "__main__":
    unittest.main()
