"""Tests for expressive Kokoro prosody/blending and Kyutai Pocket TTS CPU ONNX backend."""

from __future__ import annotations

import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ollama_gui.services import pocket_tts as pocket_tts_mod
from ollama_gui.services.pocket_tts import (
    POCKET_VOICES,
    SP_TYPE_BYTE,
    SP_TYPE_CONTROL,
    SP_TYPE_NORMAL,
    SP_TYPE_UNKNOWN,
    SP_TYPE_USER_DEFINED,
    PocketTTSEngine,
    SentencePieceTokenizer,
    compute_pocket_temperature,
    read_wav_audio,
    resample_audio,
)
from ollama_gui.services.voice_engine import (
    BRAINSTORM_SYSTEM_PROMPT,
    KOKORO_BLENDED_VOICES,
    KOKORO_VOICES,
    TTS_ENGINES,
    VOICE_MODE_SYSTEM_PREFIX,
    VoiceEngine,
    compute_prosody_params,
    resolve_kokoro_voice,
    strip_prosody_tags,
)

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Helpers to build synthetic protobuf ModelProto and WAV files
# ---------------------------------------------------------------------------


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    v = int(value)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_len_field(field_num: int, payload: bytes) -> bytes:
    tag = (field_num << 3) | 2
    return _encode_varint(tag) + _encode_varint(len(payload)) + payload


def _encode_piece(piece: str, score: float, piece_type: int = SP_TYPE_NORMAL) -> bytes:
    parts = [
        _encode_len_field(1, piece.encode("utf-8")),
        _encode_varint((2 << 3) | 5) + struct.pack("<f", float(score)),
        _encode_varint((3 << 3) | 0) + _encode_varint(piece_type),
    ]
    return b"".join(parts)


def _build_synthetic_sp_model(
    pieces: list[tuple[str, float, int]],
    *,
    add_dummy_prefix: bool = True,
) -> bytes:
    parts = [_encode_len_field(1, _encode_piece(p, s, t)) for p, s, t in pieces]
    norm = _encode_varint((3 << 3) | 0) + _encode_varint(1 if add_dummy_prefix else 0)
    parts.append(_encode_len_field(4, norm))
    return b"".join(parts)


def _write_pcm_wav(
    path: Path,
    samples_i32: list[int],
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
) -> None:
    raw = bytearray()
    for val in samples_i32:
        if sampwidth == 2:
            raw.extend(struct.pack("<h", max(-32768, min(32767, val))))
        elif sampwidth == 3:
            clamped = max(-8388608, min(8388607, val))
            if clamped < 0:
                clamped += 1 << 24
            raw.extend(bytes((clamped & 0xFF, (clamped >> 8) & 0xFF, (clamped >> 16) & 0xFF)))
        else:
            raise ValueError(f"Unsupported width {sampwidth}")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(raw))


def _write_float32_wav(path: Path, values: list[float], sample_rate: int = 24000) -> None:
    data = struct.pack(f"<{len(values)}f", *values)
    fmt = struct.pack("<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    payload = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    payload += b"fmt " + struct.pack("<I", len(fmt)) + fmt
    payload += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(payload)


# ---------------------------------------------------------------------------
# Tier 1: Expressive Prompts, Prosody Parsing, and Kokoro Voice Blending
# ---------------------------------------------------------------------------


class TestProsodyAndPrompts(unittest.TestCase):
    """Test spoken-cadence prompts, strip_prosody_tags, and compute_prosody_params."""

    def test_constants_and_prompts_backwards_compatible(self) -> None:
        self.assertEqual(TTS_ENGINES, ("kokoro", "pocket"))
        self.assertEqual(POCKET_VOICES, ("alba", "cosette", "javert", "male1"))
        for orig in (
            "af_heart",
            "af_bella",
            "af_sarah",
            "af_nicole",
            "am_adam",
            "am_michael",
            "bf_emma",
            "bm_george",
        ):
            self.assertIn(orig, KOKORO_VOICES)
        for blended in KOKORO_BLENDED_VOICES:
            self.assertIn(blended, KOKORO_VOICES)

        self.assertIn("[tone:warm]", BRAINSTORM_SYSTEM_PROMPT)
        self.assertIn("[tone:curious]", VOICE_MODE_SYSTEM_PREFIX)

    def test_strip_prosody_tags_preserves_newlines_and_markdown(self) -> None:
        self.assertEqual(strip_prosody_tags("[tone:warm] Hello there!"), "Hello there!")
        self.assertEqual(
            strip_prosody_tags("Hey [tone:excited] look at that!"),
            "Hey look at that!",
        )
        src = (
            "[tone:thoughtful] Let's check the cache.\n"
            "[tone:curious] Does it flush?\n\n"
            "```python\n"
            "    x = 1\n"
            "```"
        )
        expected = (
            "Let's check the cache.\n"
            "Does it flush?\n\n"
            "```python\n"
            "    x = 1\n"
            "```"
        )
        self.assertEqual(strip_prosody_tags(src), expected)

    def test_compute_prosody_params_expressive_false(self) -> None:
        clean, spd, sp, cp, tone = compute_prosody_params(
            "[tone:excited] This is awesome!", 1.15, expressive=False
        )
        self.assertEqual(clean, "This is awesome!")
        self.assertEqual(spd, 1.15)
        self.assertEqual(sp, 0.25)
        self.assertEqual(cp, 0.10)
        self.assertEqual(tone, "excited")

    def test_compute_prosody_params_all_tones_and_clamping(self) -> None:
        base = 1.0
        for tone_name in ("warm", "curious", "excited", "thoughtful", "calm"):
            clean, spd, sp, cp, detected = compute_prosody_params(
                f"[tone:{tone_name}] Hello world.", base, expressive=True
            )
            self.assertEqual(clean, "Hello world.")
            self.assertEqual(detected, tone_name)
            self.assertGreaterEqual(spd, base * 0.94)
            self.assertLessEqual(spd, base * 1.06)
            self.assertGreater(sp, 0.0)
            self.assertGreater(cp, 0.0)

        # Compound excited + exclamation must still clamp within +6%
        _c, spd_hi, sp_hi, _cp_hi, _t = compute_prosody_params(
            "[tone:excited] That worked!", 1.0, expressive=True
        )
        self.assertLessEqual(spd_hi, 1.06)
        self.assertEqual(sp_hi, 0.22)

        # Compound calm + ellipsis must still clamp within -6% and raise clause pause
        _c2, spd_lo, sp_lo, cp_lo, _t2 = compute_prosody_params(
            "[tone:calm] Wait a second...", 1.0, expressive=True
        )
        self.assertGreaterEqual(spd_lo, 0.94)
        self.assertEqual(sp_lo, 0.28)
        self.assertGreaterEqual(cp_lo, 0.14)

        # Punctuation-only question without tag
        clean_q, spd_q, _sp_q, _cp_q, tone_q = compute_prosody_params(
            "Should we refactor that?", 1.0, expressive=True
        )
        self.assertEqual(clean_q, "Should we refactor that?")
        self.assertIsNone(tone_q)
        self.assertAlmostEqual(spd_q, 0.98, places=4)


@unittest.skipIf(np is None, "numpy is not installed")
class TestKokoroVoiceBlending(unittest.TestCase):
    """Test resolve_kokoro_voice single, blended, weighted, cached, and fallback paths."""

    def _make_fake_kokoro(self, voices: dict[str, np.ndarray]):
        calls: list[str] = []

        def _get_voice_style(name: str) -> np.ndarray:
            calls.append(name)
            if name not in voices:
                raise KeyError(name)
            return voices[name]

        return SimpleNamespace(get_voice_style=_get_voice_style, calls=calls)

    def test_single_voice_and_gb_lang(self) -> None:
        fake = self._make_fake_kokoro(
            {
                "af_heart": np.ones(4, dtype=np.float32),
                "bm_george": np.ones(4, dtype=np.float32) * 2.0,
            }
        )
        v_us, lang_us = resolve_kokoro_voice(fake, "af_heart")
        self.assertEqual((v_us, lang_us), ("af_heart", "en-us"))

        v_gb, lang_gb = resolve_kokoro_voice(fake, "bm_george")
        self.assertEqual((v_gb, lang_gb), ("bm_george", "en-gb"))

    def test_curated_preset_weights_and_cache_reuse(self) -> None:
        v_heart = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v_bella = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        fake = self._make_fake_kokoro({"af_heart": v_heart, "af_bella": v_bella})
        cache: dict[str, object] = {}

        blended1, lang1 = resolve_kokoro_voice(fake, "af_heart+af_bella", cache=cache)
        self.assertEqual(lang1, "en-us")
        np.testing.assert_allclose(blended1, np.array([0.6, 0.4, 0.0, 0.0], dtype=np.float32))
        self.assertEqual(fake.calls, ["af_heart", "af_bella"])

        # Second call hits cache without calling get_voice_style again
        blended2, lang2 = resolve_kokoro_voice(fake, "af_heart+af_bella", cache=cache)
        self.assertIs(blended1, blended2)
        self.assertEqual(lang2, "en-us")
        self.assertEqual(fake.calls, ["af_heart", "af_bella"])

    def test_explicit_weighted_and_equal_blends_and_dominant_gb(self) -> None:
        v_a = np.array([2.0, 0.0], dtype=np.float32)
        v_b = np.array([0.0, 2.0], dtype=np.float32)
        fake = self._make_fake_kokoro({"af_heart": v_a, "bf_emma": v_b})

        eq_vec, eq_lang = resolve_kokoro_voice(fake, "af_heart+bf_emma")
        self.assertEqual(eq_lang, "en-us")
        np.testing.assert_allclose(eq_vec, np.array([1.0, 1.0], dtype=np.float32))

        w_vec, w_lang = resolve_kokoro_voice(fake, "af_heart:0.25+bf_emma:0.75")
        self.assertEqual(w_lang, "en-gb")
        np.testing.assert_allclose(w_vec, np.array([0.5, 1.5], dtype=np.float32))

    def test_missing_voice_fallback(self) -> None:
        v_heart = np.array([1.0, 2.0], dtype=np.float32)
        fake = self._make_fake_kokoro({"af_heart": v_heart})

        # Missing single voice falls back to af_heart
        v_fb, lang_fb = resolve_kokoro_voice(fake, "xx_nonexistent")
        self.assertEqual((v_fb, lang_fb), ("af_heart", "en-us"))

        # Blend where one constituent is missing keeps the surviving one
        v_partial, lang_p = resolve_kokoro_voice(fake, "af_heart+xx_missing")
        self.assertEqual(lang_p, "en-us")
        np.testing.assert_allclose(v_partial, v_heart)

        # Blend where all constituents fail falls back to af_heart
        v_none, lang_n = resolve_kokoro_voice(fake, "xx_one+xx_two")
        self.assertEqual((v_none, lang_n), ("af_heart", "en-us"))


# ---------------------------------------------------------------------------
# Tier 2: Pure-Python SentencePiece, WAV reader, Download Guard, VoiceEngine
# ---------------------------------------------------------------------------


class TestSentencePieceTokenizer(unittest.TestCase):
    """Test pure-Python protobuf parser and Viterbi Unigram encoder/decoder."""

    def test_viterbi_unigram_and_byte_fallback(self) -> None:
        pieces: list[tuple[str, float, int]] = [
            ("<unk>", 0.0, SP_TYPE_UNKNOWN),
            ("<s>", 0.0, SP_TYPE_CONTROL),
            ("</s>", 0.0, SP_TYPE_CONTROL),
            ("\u2581", -2.0, SP_TYPE_NORMAL),
            ("\u2581hello", -0.5, SP_TYPE_NORMAL),
            ("\u2581world", -0.5, SP_TYPE_NORMAL),
            ("h", -4.0, SP_TYPE_NORMAL),
            ("e", -4.0, SP_TYPE_NORMAL),
            ("l", -4.0, SP_TYPE_NORMAL),
            ("o", -4.0, SP_TYPE_NORMAL),
            ("!", -1.0, SP_TYPE_USER_DEFINED),
        ]
        # Add byte fallback tokens for UTF-8 'Z' (0x5A) and 'é' (0xC3 0xA9)
        for byte_val in (0x5A, 0xC3, 0xA9):
            pieces.append((f"<0x{byte_val:02X}>", 0.0, SP_TYPE_BYTE))

        proto = _build_synthetic_sp_model(pieces, add_dummy_prefix=True)
        tok = SentencePieceTokenizer(proto)
        self.assertEqual(tok.vocab_size, len(pieces))
        self.assertEqual(tok.piece_to_id("\u2581hello"), 4)

        ids = tok.encode("hello world!")
        self.assertEqual(ids, [4, 5, 10])
        self.assertEqual(tok.decode(ids), "hello world!")

        # Byte fallback for unseen characters 'Z' and multi-byte UTF-8 'é'
        ids_fb = tok.encode("Zé")
        # ▁ (3), <0x5A> (11), <0xC3> (12), <0xA9> (13)
        self.assertEqual(ids_fb, [3, 11, 12, 13])
        self.assertEqual(tok.decode(ids_fb), "Zé")


@unittest.skipIf(np is None, "numpy is not installed")
class TestPocketWavAndDownload(unittest.TestCase):
    """Test stdlib WAV reader (16/24-bit PCM, float32, stereo), resampling, and download guard."""

    def test_read_wav_16bit_stereo_24bit_mono_and_float32(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 16-bit stereo: L=+16384 (~0.5), R=0 -> mono mean ~0.25
            p16 = tmp / "stereo16.wav"
            _write_pcm_wav(p16, [16384, 0, -16384, 0], sample_rate=16000, channels=2, sampwidth=2)
            s16, sr16 = read_wav_audio(p16)
            self.assertEqual(sr16, 16000)
            self.assertEqual(s16.dtype, np.float32)
            np.testing.assert_allclose(s16, np.array([0.25, -0.25], dtype=np.float32), atol=1e-4)

            # 24-bit mono: +4194304 (+0.5) and -4194304 (-0.5)
            p24 = tmp / "mono24.wav"
            _write_pcm_wav(
                p24, [4194304, -4194304], sample_rate=48000, channels=1, sampwidth=3
            )
            s24, sr24 = read_wav_audio(p24)
            self.assertEqual(sr24, 48000)
            np.testing.assert_allclose(s24, np.array([0.5, -0.5], dtype=np.float32), atol=1e-5)

            # 32-bit IEEE float WAV
            pf32 = tmp / "float32.wav"
            _write_float32_wav(pf32, [0.25, -0.75, 0.5], sample_rate=24000)
            sf32, srf32 = read_wav_audio(pf32)
            self.assertEqual(srf32, 24000)
            np.testing.assert_allclose(
                sf32, np.array([0.25, -0.75, 0.5], dtype=np.float32), atol=1e-6
            )

    def test_resample_audio_linear(self) -> None:
        src = np.linspace(0.0, 1.0, 1600, dtype=np.float32)
        out = resample_audio(src, 16000, 24000)
        self.assertEqual(len(out), 2400)
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0]), 0.0, places=4)
        self.assertAlmostEqual(float(out[-1]), 1.0, places=4)

    def test_pocket_temperature_modulation(self) -> None:
        self.assertAlmostEqual(compute_pocket_temperature(0.7, "excited", True), 0.78)
        self.assertAlmostEqual(compute_pocket_temperature(0.7, "calm", True), 0.62)
        self.assertAlmostEqual(compute_pocket_temperature(0.7, "excited", False), 0.70)
        self.assertEqual(compute_pocket_temperature(1.5, "excited", True), 0.95)
        self.assertEqual(compute_pocket_temperature(0.1, "calm", True), 0.45)

    def test_download_pocket_truncation_cleans_part_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "pocket-tts-english.onnx"
            part_path = model_path.with_suffix(".onnx.part")
            engine = PocketTTSEngine(model_path=model_path)

            fake_resp = MagicMock()
            fake_resp.headers = {"Content-Length": "500000"}
            fake_resp.iter_content.return_value = [b"x" * 1024]
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.__exit__.return_value = False

            with patch("ollama_gui.services.pocket_tts.requests.get", return_value=fake_resp) as m:
                with self.assertRaises(RuntimeError):
                    engine.download_model()
                # Primary + fallback mirror both tried
                self.assertEqual(m.call_count, 2)

            self.assertFalse(model_path.exists())
            self.assertFalse(part_path.exists())

    def test_download_pocket_uses_class_level_lock(self) -> None:
        e1 = PocketTTSEngine()
        e2 = PocketTTSEngine()
        self.assertIs(e1._download_lock, e2._download_lock)
        self.assertIs(e1._download_lock, pocket_tts_mod.PocketTTSEngine._download_lock)


@unittest.skipIf(np is None, "numpy is not installed")
class TestVoiceEnginePocketIntegration(unittest.TestCase):
    """Test VoiceEngine Pocket fallback to Kokoro, Kokoro pause kwargs, and streaming abort."""

    def test_synthesize_sentence_pocket_falls_back_to_kokoro_when_missing(self) -> None:
        eng = VoiceEngine()
        received_kwargs: dict[str, object] = {}

        class _FakeKokoro:
            def get_voice_style(self, name: str):
                return np.ones(4, dtype=np.float32)

            def create(
                self,
                text: str,
                voice: object,
                speed: float = 1.0,
                lang: str = "en-us",
                sentence_pause: float = 0.25,
                clause_pause: float = 0.10,
            ):
                received_kwargs.update(
                    {
                        "text": text,
                        "voice": voice,
                        "speed": speed,
                        "lang": lang,
                        "sentence_pause": sentence_pause,
                        "clause_pause": clause_pause,
                    }
                )
                return (np.ones(1200, dtype=np.float32) * 0.1, 24000)

        with (
            patch.object(eng, "is_pocket_ready", return_value=False),
            patch.object(eng, "load_tts", return_value=_FakeKokoro()),
        ):
            samples, sr = eng.synthesize_sentence(
                "[tone:thoughtful] Let's think...",
                voice="af_heart",
                speed=1.0,
                engine="pocket",
                expressive=True,
            )

        self.assertEqual(sr, 24000)
        self.assertEqual(len(samples), 1200)
        self.assertEqual(received_kwargs["text"], "Let's think...")
        self.assertEqual(received_kwargs["clause_pause"], 0.14)
        self.assertLess(float(received_kwargs["speed"]), 1.0)  # type: ignore[arg-type]

    def test_synthesize_sentence_kokoro_old_signature_without_pause_kwargs(self) -> None:
        eng = VoiceEngine()

        class _LegacyKokoro:
            def create(self, text: str, voice: object, speed: float = 1.0, lang: str = "en-us"):
                return (np.ones(800, dtype=np.float32), 24000)

        with patch.object(eng, "load_tts", return_value=_LegacyKokoro()):
            samples, sr = eng.synthesize_sentence("[tone:warm] Hi there.", voice="af_heart")
        self.assertEqual(sr, 24000)
        self.assertEqual(len(samples), 800)

    def test_pocket_streaming_aborts_cleanly_on_stop_speaking(self) -> None:
        eng = VoiceEngine()
        stream_started = threading.Event()
        chunks_yielded = 0
        events: list[tuple[str, str, float]] = []

        def _slow_pocket_stream(text, **_kwargs):
            nonlocal chunks_yielded
            stop_ev = _kwargs.get("stop_event")
            for i in range(50):
                if stop_ev is not None and stop_ev.is_set():
                    return
                chunks_yielded += 1
                if i == 0:
                    stream_started.set()
                yield np.ones(1920, dtype=np.float32) * 0.1
                time.sleep(0.02)

        mock_out = MagicMock()
        mock_ctx = MagicMock()
        mock_ctx.__enter__.return_value = mock_out
        mock_ctx.__exit__.return_value = False
        mock_sd = SimpleNamespace(OutputStream=MagicMock(return_value=mock_ctx))

        with (
            patch.dict(sys.modules, {"sounddevice": mock_sd}),
            patch.object(eng, "is_pocket_ready", return_value=True),
            patch.object(eng._pocket_tts, "stream", side_effect=_slow_pocket_stream),
        ):
            eng.begin_speech_session(
                engine="pocket",
                pocket_voice="alba",
                on_sentence_event=lambda k, t, f: events.append((k, t, f)),
            )
            eng.enqueue_sentence("[tone:calm] Streaming sentence that should abort.")
            self.assertTrue(stream_started.wait(timeout=2.0))
            eng.stop_speaking()
            time.sleep(0.06)

        # Must abort well before all 50 frames and never enqueue audio into playback
        self.assertLess(chunks_yielded, 15)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
