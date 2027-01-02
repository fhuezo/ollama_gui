"""Unit tests for Smart Turn v3.2 feature extraction, ONNX inference, and VAD gating."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import customtkinter as ctk

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services.brainstorm_store import BrainstormStore
from ollama_gui.services.smart_turn import (
    SMART_TURN_CHUNK_SECONDS,
    SMART_TURN_SAMPLE_RATE,
    SmartTurnDetector,
    compute_whisper_log_mel_features,
    truncate_audio_to_last_n_seconds,
)
from ollama_gui.services.voice_engine import VoiceEngine
from ollama_gui.utils import config

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


@unittest.skipIf(np is None, "numpy is not installed")
class TestTruncateAudio(unittest.TestCase):
    """Verify audio truncation and left zero-padding to 8 seconds @ 16 kHz."""

    def test_short_audio_left_zero_padded(self) -> None:
        short = np.arange(1, 1001, dtype=np.float32)
        out = truncate_audio_to_last_n_seconds(short, n_seconds=8, sample_rate=16000)
        self.assertEqual(out.shape, (128000,))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(out[: 128000 - 1000] == 0.0))
        self.assertTrue(np.array_equal(out[-1000:], short))

    def test_long_audio_keeps_trailing_8_seconds(self) -> None:
        long_audio = np.arange(200000, dtype=np.float32)
        out = truncate_audio_to_last_n_seconds(
            long_audio,
            n_seconds=SMART_TURN_CHUNK_SECONDS,
            sample_rate=SMART_TURN_SAMPLE_RATE,
        )
        self.assertEqual(out.shape, (128000,))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.array_equal(out, long_audio[-128000:]))

    def test_nan_inf_sanitized_and_stereo_downmixed(self) -> None:
        # (N, 2) channels-last stereo with NaN/Inf
        stereo_nc = np.zeros((1000, 2), dtype=np.float32)
        stereo_nc[:, 0] = 0.4
        stereo_nc[:, 1] = 0.8
        stereo_nc[0, 0] = np.nan
        stereo_nc[1, 1] = np.inf
        stereo_nc[2, 0] = -np.inf
        out_nc = truncate_audio_to_last_n_seconds(stereo_nc, n_seconds=1, sample_rate=1000)
        self.assertEqual(out_nc.shape, (1000,))
        self.assertTrue(np.all(np.isfinite(out_nc)))
        self.assertAlmostEqual(float(out_nc[10]), 0.6, places=5)

        # (2, N) channels-first stereo
        stereo_cn = np.vstack([
            np.full(1000, 0.2, dtype=np.float32),
            np.full(1000, 0.6, dtype=np.float32),
        ])
        out_cn = truncate_audio_to_last_n_seconds(stereo_cn, n_seconds=1, sample_rate=1000)
        self.assertEqual(out_cn.shape, (1000,))
        self.assertTrue(np.allclose(out_cn, 0.4, atol=1e-5))


@unittest.skipIf(np is None, "numpy is not installed")
class TestWhisperLogMelFeatures(unittest.TestCase):
    """Verify pure-NumPy Whisper log-mel spectrogram shape, stability, and invariance."""

    def test_shape_dtype_finite_and_deterministic(self) -> None:
        t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
        sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        feat1 = compute_whisper_log_mel_features(sine)
        feat2 = compute_whisper_log_mel_features(sine)

        self.assertEqual(feat1.shape, (80, 800))
        self.assertEqual(feat1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feat1)))
        self.assertTrue(np.array_equal(feat1, feat2))

        silence_feat = compute_whisper_log_mel_features(np.zeros(16000, dtype=np.float32))
        self.assertEqual(silence_feat.shape, (80, 800))
        self.assertEqual(silence_feat.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(silence_feat)))

    def test_normalization_invariance(self) -> None:
        t = np.linspace(0.0, 8.0, 128000, endpoint=False, dtype=np.float32)
        base = (0.25 * np.sin(2.0 * np.pi * 300.0 * t) + 0.1 * np.cos(2.0 * np.pi * 1200.0 * t)).astype(
            np.float32
        )
        quiet = (base * 0.1).astype(np.float32)
        loud = (base * 3.0).astype(np.float32)

        feat_quiet = compute_whisper_log_mel_features(quiet, do_normalize=True)
        feat_loud = compute_whisper_log_mel_features(loud, do_normalize=True)
        self.assertTrue(np.allclose(feat_quiet, feat_loud, atol=1e-4))

        raw_quiet = compute_whisper_log_mel_features(quiet, do_normalize=False)
        raw_loud = compute_whisper_log_mel_features(loud, do_normalize=False)
        self.assertFalse(np.allclose(raw_quiet, raw_loud, atol=1e-2))

    def test_log_mel_sanitizes_nan_inf_and_stereo(self) -> None:
        stereo = np.ones((16000, 2), dtype=np.float32) * 0.25
        stereo[10, 0] = np.nan
        stereo[20, 1] = np.inf
        stereo[30, 0] = -np.inf
        feat = compute_whisper_log_mel_features(stereo)
        self.assertEqual(feat.shape, (80, 800))
        self.assertEqual(feat.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feat)))


@unittest.skipIf(np is None, "numpy is not installed")
class TestSmartTurnDetector(unittest.TestCase):
    """Verify SmartTurnDetector inference wiring with a mocked ONNX session."""

    def test_predict_endpoint_input_shape_and_threshold(self) -> None:
        captured: dict[str, object] = {}

        class _FakeSession:
            def __init__(self, prob: float) -> None:
                self.prob = prob

            def run(self, output_names, inputs):
                captured["output_names"] = output_names
                captured["inputs"] = inputs
                return [np.array([[self.prob]], dtype=np.float32)]

        audio = np.sin(np.linspace(0.0, 40.0, 16000, dtype=np.float32)).astype(np.float32)

        det_complete = SmartTurnDetector(model_path=Path("nonexistent.onnx"), session=_FakeSession(0.88))
        self.assertTrue(det_complete.is_ready())
        complete, prob = det_complete.predict_endpoint(audio)
        self.assertTrue(complete)
        self.assertAlmostEqual(prob, 0.88, places=5)

        inputs = captured["inputs"]
        assert isinstance(inputs, dict)
        self.assertEqual(list(inputs.keys()), ["input_features"])
        arr = inputs["input_features"]
        self.assertEqual(arr.shape, (1, 80, 800))
        self.assertEqual(arr.dtype, np.float32)

        det_incomplete = SmartTurnDetector(model_path=Path("nonexistent.onnx"), session=_FakeSession(0.18))
        complete2, prob2 = det_incomplete.predict_endpoint(audio)
        self.assertFalse(complete2)
        self.assertAlmostEqual(prob2, 0.18, places=5)

        det_boundary = SmartTurnDetector(model_path=Path("nonexistent.onnx"), session=_FakeSession(0.50))
        complete3, prob3 = det_boundary.predict_endpoint(audio, threshold=0.50)
        self.assertTrue(complete3)
        self.assertAlmostEqual(prob3, 0.50, places=5)

    def test_predict_endpoint_handles_non_finite_prob_and_single_truncation(self) -> None:
        class _NanSession:
            def run(self, _output_names, _inputs):
                return [np.array([[np.nan]], dtype=np.float32)]

        det = SmartTurnDetector(model_path=Path("nonexistent.onnx"), session=_NanSession())
        audio = np.ones(16000, dtype=np.float32) * 0.1
        with patch(
            "ollama_gui.services.smart_turn.truncate_audio_to_last_n_seconds",
            wraps=truncate_audio_to_last_n_seconds,
        ) as wrap_trunc:
            complete, prob = det.predict_endpoint(audio)
        self.assertFalse(complete)
        self.assertEqual(prob, 0.0)
        self.assertEqual(wrap_trunc.call_count, 1)

    def test_download_model_truncation_deletes_part_and_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "smart-turn.onnx"
            part = dest.with_suffix(dest.suffix + ".part")

            fake_resp = MagicMock()
            fake_resp.headers = {"Content-Length": "1000"}
            fake_resp.iter_content.return_value = [b"x" * 200]
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.__exit__.return_value = False

            det = SmartTurnDetector(model_path=dest)
            with patch("ollama_gui.services.smart_turn.requests.get", return_value=fake_resp):
                with self.assertRaises(RuntimeError):
                    det.download_model()

            self.assertFalse(dest.exists())
            self.assertFalse(part.exists())


@unittest.skipIf(np is None, "numpy is not installed")
class TestSmartTurnHandsFreeIntegration(unittest.TestCase):
    """Verify two-stage Smart Turn pause gate inside VoiceEngine.start_hands_free."""

    def test_complete_intonation_ends_turn_early_at_quick_stage(self) -> None:
        eng = VoiceEngine()
        utterances: list[np.ndarray] = []
        done_ev = threading.Event()
        speech_started = threading.Event()

        def _on_utt(audio) -> None:
            utterances.append(audio)
            done_ev.set()

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )

        eng._smart_turn.is_ready = MagicMock(return_value=True)
        eng._smart_turn.predict_endpoint = MagicMock(return_value=(True, 0.88))

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch(
                "ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session",
                side_effect=RuntimeError("use adaptive"),
            ),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.01,
                silence_getter=lambda: 1.2,
                on_level=None,
                on_speech_start=speech_started.set,
                on_utterance_audio=_on_utt,
                smart_turn_getter=lambda: True,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]

            loud = np.ones((512, 1), dtype=np.float32) * 0.25
            silent = np.zeros((512, 1), dtype=np.float32)

            # 18 frames * 32 ms = 0.576 s (>= 0.35 s buffered speech)
            for _ in range(18):
                cb(loud, 512, None, None)
            self.assertTrue(speech_started.wait(timeout=2.0))

            # 25 silent frames * 32 ms = 0.800 s (hits >= 0.78 s balanced quick check, well before 1.2 s)
            for _ in range(25):
                cb(silent, 512, None, None)

            self.assertTrue(done_ev.wait(timeout=2.0))
            eng.stop_hands_free()

        self.assertEqual(len(utterances), 1)
        eng._smart_turn.predict_endpoint.assert_called_once()
        self.assertAlmostEqual(
            eng._smart_turn.predict_endpoint.call_args.kwargs["threshold"],
            0.85,
            places=5,
        )

    def test_incomplete_intonation_holds_past_pause_and_merges_resumed_speech(self) -> None:
        eng = VoiceEngine()
        utterances: list[np.ndarray] = []
        done_ev = threading.Event()
        speech_started = threading.Event()
        check_probs = [0.18, 0.18, 0.91]
        check_idx = 0
        checks_done = 0
        two_checks_ev = threading.Event()

        def _fake_predict(_audio, threshold=0.50):
            nonlocal check_idx, checks_done
            prob = check_probs[min(check_idx, len(check_probs) - 1)]
            check_idx += 1
            checks_done += 1
            if checks_done >= 2:
                two_checks_ev.set()
            return (prob >= threshold, prob)

        def _on_utt(audio) -> None:
            utterances.append(audio)
            done_ev.set()

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )

        eng._smart_turn.is_ready = MagicMock(return_value=True)
        eng._smart_turn.predict_endpoint = MagicMock(side_effect=_fake_predict)

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch(
                "ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session",
                side_effect=RuntimeError("use adaptive"),
            ),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.01,
                silence_getter=lambda: 1.2,
                on_level=None,
                on_speech_start=speech_started.set,
                on_utterance_audio=_on_utt,
                smart_turn_getter=lambda: True,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]

            loud = np.ones((512, 1), dtype=np.float32) * 0.25
            silent = np.zeros((512, 1), dtype=np.float32)

            # Segment 1: 18 loud frames (0.576 s)
            for _ in range(18):
                cb(loud, 512, None, None)
            self.assertTrue(speech_started.wait(timeout=2.0))

            # Pause: 40 silent frames (1.28 s > 0.38 s AND > 1.2 s) -> both quick & mid checks return 0.18
            for _ in range(40):
                cb(silent, 512, None, None)
            self.assertTrue(two_checks_ev.wait(timeout=2.0))
            time.sleep(0.05)
            self.assertEqual(utterances, [])

            # Resumed speech: 10 loud frames (0.32 s), resets Smart Turn gates
            for _ in range(10):
                cb(loud, 512, None, None)

            # Final pause: 25 silent frames (0.800 s >= 0.78 s balanced quick_delay) -> quick check gets 0.91 and finishes
            for _ in range(25):
                cb(silent, 512, None, None)

            self.assertTrue(done_ev.wait(timeout=2.0))
            eng.stop_hands_free()

        self.assertEqual(len(utterances), 1)
        self.assertGreaterEqual(len(utterances[0]), (18 + 40 + 10) * 512)
        self.assertEqual(checks_done, 3)

    def _run_patience_probe(
        self,
        *,
        patience: str,
        prob: float,
        feed_fn,
        sil_limit: float = 1.2,
    ) -> tuple[list[np.ndarray], list[float]]:
        """Run a mocked hands-free Smart Turn session and invoke *feed_fn* with frames."""
        eng = VoiceEngine()
        utterances: list[np.ndarray] = []
        done_ev = threading.Event()
        speech_started = threading.Event()
        checked_ev = threading.Event()
        thresholds: list[float] = []

        def _fake_predict(_audio, threshold=0.50):
            thresholds.append(float(threshold))
            checked_ev.set()
            return (prob >= float(threshold), prob)

        mock_stream = MagicMock()
        mock_sd = SimpleNamespace(
            InputStream=MagicMock(return_value=mock_stream),
            query_devices=MagicMock(return_value={"name": "Fake Mic"}),
        )
        eng._smart_turn.is_ready = MagicMock(return_value=True)
        eng._smart_turn.predict_endpoint = MagicMock(side_effect=_fake_predict)

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch(
                "ollama_gui.services.voice_engine.SileroStreamVAD.ensure_session",
                side_effect=RuntimeError("use adaptive"),
            ),
        ):
            eng.start_hands_free(
                device_index=None,
                threshold_getter=lambda: 0.01,
                silence_getter=lambda: sil_limit,
                on_level=None,
                on_speech_start=speech_started.set,
                on_utterance_audio=lambda a: (utterances.append(a), done_ev.set()),
                smart_turn_getter=lambda: True,
                smart_turn_patience_getter=lambda: patience,
            )
            cb = mock_sd.InputStream.call_args.kwargs["callback"]
            loud = np.ones((512, 1), dtype=np.float32) * 0.25
            silent = np.zeros((512, 1), dtype=np.float32)
            for _ in range(18):
                cb(loud, 512, None, None)
            self.assertTrue(speech_started.wait(timeout=2.0))
            feed_fn(cb, silent, loud, checked_ev, done_ev, thresholds, utterances)
            eng.stop_hands_free()

        return utterances, thresholds

    def test_balanced_pause_gates_and_borderline_vs_confident(self) -> None:
        # Part 1: 0.40s pause does NOT trigger quick check; borderline 0.65 holds at 0.78s, ends at mid_delay
        def _feed_borderline(cb, silent, _loud, checked_ev, done_ev, thresholds, utterances) -> None:
            # 13 silent frames (~0.416s): must NOT trigger quick check under balanced (quick_delay=0.78s)
            for _ in range(13):
                cb(silent, 512, None, None)
            time.sleep(0.05)
            self.assertEqual(thresholds, [])
            self.assertEqual(utterances, [])

            # +12 silent frames (25 total = 0.800s >= 0.78s): quick check runs at thresh=0.85; 0.65 holds
            for _ in range(12):
                cb(silent, 512, None, None)
            self.assertTrue(checked_ev.wait(timeout=2.0))
            time.sleep(0.05)
            self.assertEqual(len(thresholds), 1)
            self.assertAlmostEqual(thresholds[0], 0.85, places=5)
            self.assertEqual(utterances, [])

            # +13 silent frames (38 total = 1.216s >= 1.20s mid_delay): mid check runs at thresh=0.55; 0.65 ends
            for _ in range(13):
                cb(silent, 512, None, None)
            self.assertTrue(done_ev.wait(timeout=2.0))

        utterances, thresholds = self._run_patience_probe(
            patience="balanced",
            prob=0.65,
            feed_fn=_feed_borderline,
        )
        self.assertEqual(len(utterances), 1)
        self.assertEqual(len(thresholds), 2)
        self.assertAlmostEqual(thresholds[1], 0.55, places=5)

        # Part 2: 0.90 at 0.78s DOES end early under balanced
        def _feed_confident(cb, silent, _loud, _checked_ev, done_ev, _thresholds, _utterances) -> None:
            for _ in range(25):
                cb(silent, 512, None, None)
            self.assertTrue(done_ev.wait(timeout=2.0))

        utterances2, thresholds2 = self._run_patience_probe(
            patience="balanced",
            prob=0.90,
            feed_fn=_feed_confident,
        )
        self.assertEqual(len(utterances2), 1)
        self.assertEqual(len(thresholds2), 1)
        self.assertAlmostEqual(thresholds2[0], 0.85, places=5)

    def test_patient_profile_holds_085_at_096s_and_ends_on_095(self) -> None:
        for prob, expect_early_end in ((0.85, False), (0.95, True)):
            def _feed_patient(
                cb,
                silent,
                _loud,
                checked_ev,
                done_ev,
                _thresholds,
                utterances,
                expect_end=expect_early_end,
            ) -> None:
                # 30 silent frames * 32 ms = 0.960 s (>= max(0.85, 1.2 * 0.80) = 0.96 s)
                for _ in range(30):
                    cb(silent, 512, None, None)
                self.assertTrue(checked_ev.wait(timeout=2.0))
                if expect_end:
                    self.assertTrue(done_ev.wait(timeout=2.0))
                    self.assertEqual(len(utterances), 1)
                else:
                    time.sleep(0.05)
                    self.assertEqual(utterances, [])

            _utterances, thresholds = self._run_patience_probe(
                patience="patient",
                prob=prob,
                feed_fn=_feed_patient,
            )
            self.assertEqual(len(thresholds), 1)
            self.assertAlmostEqual(thresholds[0], 0.92, places=5)


class TestSmartTurnPatienceConfig(unittest.TestCase):
    """Verify brainstorm_smart_turn_patience config defaults, normalization, and validation."""

    def test_patience_config_validation_and_silence_no_clamp(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            orig_dir, orig_file, orig_cache = config._CONFIG_DIR, config._CONFIG_FILE, config._config
            config._CONFIG_DIR = tmp_path
            config._CONFIG_FILE = tmp_path / "config.json"
            config._config = None
            try:
                loaded = config.load()
                self.assertEqual(loaded["brainstorm_smart_turn_patience"], "balanced")
                self.assertIs(loaded["brainstorm_barge_in"], True)
                self.assertEqual(config.get("brainstorm_smart_turn_patience"), "balanced")

                for raw_val, expected in (
                    ("snappy", "snappy"),
                    ("SNAPPY", "snappy"),
                    ("balanced", "balanced"),
                    ("  Patient  ", "patient"),
                    ("invalid_mode", "balanced"),
                    ("", "balanced"),
                    (None, "balanced"),
                    (123, "balanced"),
                ):
                    config._config = None
                    config._CONFIG_FILE.write_text(
                        json.dumps({
                            "brainstorm_smart_turn_patience": raw_val,
                            "brainstorm_silence_sec": 2.5,
                        }),
                        encoding="utf-8",
                    )
                    cfg = config.load()
                    self.assertEqual(cfg["brainstorm_smart_turn_patience"], expected)
                    self.assertEqual(cfg["brainstorm_silence_sec"], 2.5)
            finally:
                config._CONFIG_DIR = orig_dir
                config._CONFIG_FILE = orig_file
                config._config = orig_cache


@unittest.skipIf(np is None, "numpy is not installed")
class TestBrainstormViewMuteFlushAndSmartTurnWiring(unittest.TestCase):
    """Headless BrainstormView tests for mute-flush safety and Smart Turn UI wiring."""

    def test_muted_view_still_transcribes_and_sends_flushed_utterance(self) -> None:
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
                fake_app.model_manager.refresh_models.return_value = [
                    LocalModel(
                        name="gemma4:latest",
                        size=1000,
                        size_display="1.0 KB",
                        digest="sha256:gemma4",
                        modified_at="2026-01-01T00:00:00Z",
                    )
                ]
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
                    view._deps_ok = True
                    view._in_call = True
                    turn_id_before_mute = view._turn_id

                    # Mute mid-session: must NOT increment _turn_id
                    view._toggle_mic_mute()
                    self.assertTrue(view._muted)
                    self.assertTrue(view._voice.is_muted)
                    self.assertEqual(view._turn_id, turn_id_before_mute)

                    audio = np.ones(8000, dtype=np.float32) * 0.2
                    with (
                        patch.object(
                            view._voice,
                            "transcribe_audio",
                            return_value=("hello while muting", 0.14),
                        ) as mock_stt,
                        patch.object(view, "_start_turn") as mock_start_turn,
                    ):
                        view._on_hands_free_utterance(audio)
                        root.update()

                        mock_stt.assert_called_once()
                        mock_start_turn.assert_called_once_with("hello while muting")
                        self.assertTrue(view._muted)
                        self.assertTrue(view._voice.is_muted)

                    # Smart Turn toggle persists and triggers download + load when not ready
                    with (
                        patch.object(view._voice, "is_smart_turn_ready", side_effect=[False, True, True]),
                        patch.object(view._voice, "download_smart_turn") as mock_dl,
                        patch.object(view._voice, "load_smart_turn") as mock_load,
                    ):
                        view._on_smart_turn_toggled(False)
                        self.assertFalse(view._smart_turn_var.get())
                        self.assertIs(config.get("brainstorm_smart_turn"), False)

                        view._on_smart_turn_toggled(True)
                        self.assertTrue(view._smart_turn_var.get())
                        self.assertIs(config.get("brainstorm_smart_turn"), True)
                        mock_dl.assert_called_once()
                        mock_load.assert_called_once()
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


class TestBrainstormVoiceSyncInterruptAndStaleSession(unittest.TestCase):
    """Regression tests for Wave 2 interrupt persistence, stale transcript guard, and Voice Sync."""

    def _run_with_view(self, test_fn):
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
                fake_app.model_manager.refresh_models.return_value = [
                    LocalModel(
                        name="gemma4:latest",
                        size=1000,
                        size_display="1.0 KB",
                        digest="sha256:gemma4",
                        modified_at="2026-01-01T00:00:00Z",
                    )
                ]
                store = BrainstormStore(store_file=tmp_path / "threads.json")
                with (
                    patch("ollama_gui.views.brainstorm_view.BrainstormStore", return_value=store),
                    patch("ollama_gui.views.brainstorm_view.GlobalHotkeyManager") as mock_hk,
                    patch.object(BrainstormView, "_refresh_audio_devices"),
                ):
                    mock_hk.return_value.start.return_value = (False, "disabled")
                    view = BrainstormView(root, app=fake_app)
                    view._deps_ok = True
                    view._display_to_model = {"Gemma 4": "gemma4:latest"}
                    view._model_to_display = {"gemma4:latest": "Gemma 4"}
                    view._model_var.set("Gemma 4")
                    view._active_model_name = "gemma4:latest"
                    view._active_thread = store.create_thread(project_path="", model="gemma4:latest")
                    root.update()
                    test_fn(root, view, store)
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

    def test_interrupt_all_persists_partial_turn_before_turn_id_bump(self) -> None:
        def _body(root, view, store) -> None:
            view._turn_id = 3
            view._sync_turn_id = 3
            view._sync_saved_turn_id = 0
            view._generating = True
            view._sync_turn_user_text = "First question"
            view._sync_turn_display_text = "First question"
            view._sync_full_content = "Partial answer streamed"

            view._interrupt_all()
            self.assertEqual(view._turn_id, 4)
            self.assertFalse(view._generating)

            reloaded = store.get_thread(view._active_thread.id)
            assert reloaded is not None
            self.assertEqual(len(reloaded.messages), 2)
            self.assertEqual(reloaded.messages[0]["content"], "First question")
            self.assertIn("Partial answer streamed", reloaded.messages[1]["content"])

        self._run_with_view(_body)

    def test_stale_transcript_discarded_after_end_voice_call_and_busy_released(self) -> None:
        def _body(root, view, _store) -> None:
            view._in_call = True
            audio = np.ones(8000, dtype=np.float32) * 0.2

            def _slow_stt(_audio, model_size="small.en"):
                # Simulate user clicking End Call while Whisper is still transcribing
                view._end_voice_call()
                return ("stale phrase", 0.22)

            with (
                patch.object(view._voice, "transcribe_audio", side_effect=_slow_stt),
                patch.object(view, "_start_turn") as mock_start,
            ):
                view._on_hands_free_utterance(audio)
                root.update()

            mock_start.assert_not_called()
            self.assertFalse(view._transcribing)
            self.assertFalse(view._voice._hf_busy)

        self._run_with_view(_body)

    def test_end_voice_call_clears_sync_active_and_flushes_pending_render(self) -> None:
        def _body(root, view, _store) -> None:
            view._in_call = True
            view._sync_active = True
            view._sync_turn_id = 1
            view._sync_pending_mark = "asst_1"
            view._sync_pending_content = "Full Markdown **reply**."
            view._sync_pending_meta_line = "📊 TTFT 0.10s\n\n"
            view._mark_assistant_segment_start("asst_1")

            view._end_voice_call()
            root.update()

            self.assertFalse(view._sync_active)
            self.assertEqual(view._sync_pending_mark, "")
            txt = view._transcript._textbox.get("1.0", "end")
            self.assertIn("Full Markdown reply.", txt)

        self._run_with_view(_body)

    def test_start_voice_call_prewarms_smart_turn_and_live_settings_and_muted_ptt(self) -> None:
        def _body(root, view, _store) -> None:
            view._hands_free_var.set(False)
            view._smart_turn_enabled = True
            view._smart_turn_var.set(True)
            with patch.object(view._voice, "prewarm_models") as mock_prewarm:
                view._start_voice_call()
                mock_prewarm.assert_called_once_with(
                    view._whisper_model_name,
                    smart_turn=True,
                    tts_engine=view._tts_engine,
                )

            # Muted PTT warns instead of recording empty frames
            view._muted = True
            with patch.object(view._voice, "start_recording") as mock_rec:
                view._start_ptt_recording()
                mock_rec.assert_not_called()
            self.assertIn("muted", view._transcript._textbox.get("1.0", "end").lower())

            # Live settings toggles hands_free handler and prewarms new whisper model
            view._hands_free_var.set(False)
            with (
                patch.object(view, "_on_hands_free_toggled") as mock_hf_toggle,
                patch.object(view._voice, "prewarm_models") as mock_prewarm2,
            ):
                view._apply_live_brainstorm_settings(
                    {"brainstorm_hands_free": True, "brainstorm_whisper_model": "base.en"}
                )
                root.update()
                mock_hf_toggle.assert_called_once()
                mock_prewarm2.assert_called_once_with("base.en", smart_turn=True)

            # _continue_interrupted sets _sync_pending_mark/_sync_pending_content under voice_sync
            view._in_call = True
            view._speak_var.set(True)
            view._voice_sync_enabled = True
            view._interrupted_remaining = "Remaining sentence here.\n```python\nx = 1\n```"
            with (
                patch.object(view._voice, "is_kokoro_ready", return_value=True),
                patch.object(view._voice, "begin_speech_session"),
                patch.object(view._voice, "enqueue_sentence"),
                patch.object(view._voice, "finish_speech_session"),
            ):
                view._continue_interrupted()
            self.assertTrue(view._sync_pending_mark.startswith("asst_"))
            self.assertEqual(
                view._sync_pending_content,
                "Remaining sentence here.\n```python\nx = 1\n```",
            )
            view._on_speech_session_done()
            root.update()
            self.assertEqual(view._sync_pending_mark, "")

        self._run_with_view(_body)


if __name__ == "__main__":
    unittest.main()
