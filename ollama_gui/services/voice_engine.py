"""CPU-only local voice pipeline: sounddevice + faster-whisper (int8) + kokoro-onnx.

All heavy audio/ML libraries are lazily imported inside methods so headless CI
and non-voice installations continue to work without optional dependencies.
"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

VOICE_MODELS_DIR = Path.home() / ".ollama_gui" / "voice_models"
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

KOKORO_VOICES = [
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_nicole",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
]

WHISPER_MODELS = [
    "base.en",
    "small.en",
    "medium.en",
    "distil-large-v3",
]

BRAINSTORM_SYSTEM_PROMPT = (
    "You are a sharp, collaborative software architect and coding partner having a real-time "
    "spoken brainstorming session with a developer who is actively building in another window. "
    "Speak naturally and concisely in plain prose (typically 2-4 crisp sentences per turn unless "
    "asked to go deep). Avoid markdown tables, heavy bullet walls, or reading punctuation/symbols "
    "aloud. Only put code snippets inside fenced code blocks when strictly helpful — the app "
    "automatically displays code blocks in the transcript while skipping them during speech."
)

_IGNORED_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".godot",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
}

_PRIORITY_DOCS = [
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "ARCHITECTURE.md",
    "DESIGN.md",
    "pyproject.toml",
    "package.json",
    "project.godot",
    "Cargo.toml",
]

_COMMON_FILE_EXTS = {
    "py", "js", "ts", "tsx", "jsx", "gd", "cs", "cpp", "h", "hpp", "rs", "go",
    "json", "toml", "yaml", "yml", "md", "txt", "gguf", "onnx", "bin", "exe",
    "ps1", "sh", "bat", "html", "css", "sql", "xml", "cfg", "ini", "lock",
}

_SENTENCE_END_RE = re.compile(r"([.!?]+)(?=\s|\n|$)")
_CLAUSE_SPLIT_RE = re.compile(r"([,;:])\s+")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+", re.MULTILINE)
_MD_EMPH_RE = re.compile(r"(\*\*\*|\*\*|__|[*_])")
_URL_RE = re.compile(r"https?://\S+")


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown formatting and visual artifacts so TTS sounds natural."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n")
    s = _LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub("link", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _MD_EMPH_RE.sub("", s)
    s = s.replace("`", "").replace("~", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


class SentenceSplitter:
    """Streaming sentence splitter that filters out fenced code blocks for TTS."""

    def __init__(self, max_clause_chars: int = 220) -> None:
        self._buf = ""
        self._bt_pending = ""
        self._in_code_block = False
        self._max_clause_chars = max_clause_chars

    def reset(self) -> None:
        self._buf = ""
        self._bt_pending = ""
        self._in_code_block = False

    def _strip_code_fences(self, incoming: str) -> str:
        """Append incoming text, dropping content enclosed inside ```...``` fences."""
        data = incoming
        out_parts: list[str] = []
        while data:
            fence_idx = data.find("```")
            if fence_idx == -1:
                if not self._in_code_block:
                    out_parts.append(data)
                break
            if not self._in_code_block:
                out_parts.append(data[:fence_idx])
                self._in_code_block = True
            else:
                # Skip closing fence and any trailing language tag up to newline? Closing has no tag.
                self._in_code_block = False
            data = data[fence_idx + 3 :]
        return "".join(out_parts)

    def _is_real_sentence_end(self, buf: str, end_pos: int, match_start: int) -> bool:
        """Filter out decimals (3.14) and file extensions (app.py, model.gguf)."""
        punct = buf[match_start:end_pos]
        if "." not in punct or "!" in punct or "?" in punct:
            return True
        if len(punct) > 1:
            return True

        # Check character immediately before '.'
        if match_start > 0 and buf[match_start - 1].isdigit():
            if end_pos < len(buf) and buf[end_pos].isdigit():
                return False

        # Check if this dot is inside a filename or extension token (e.g. "app.py " or "config.json.")
        token_start = match_start - 1
        while token_start >= 0 and (buf[token_start].isalnum() or buf[token_start] in "_-/"):
            token_start -= 1
        prev_word = buf[token_start + 1 : match_start].lower()
        if prev_word in ("e.g", "i.e", "dr", "mr", "ms", "vs", "etc", "fig", "no"):
            return False

        # Look ahead for a bare filename extension immediately after the dot
        if end_pos < len(buf) and buf[end_pos].isalnum():
            ext_end = end_pos
            while ext_end < len(buf) and buf[ext_end].isalnum():
                ext_end += 1
            ext = buf[end_pos:ext_end].lower()
            if ext in _COMMON_FILE_EXTS:
                return False
        return True

    def feed(self, chunk: str) -> list[str]:
        """Feed a streaming text chunk and return any complete speech-ready sentences."""
        if not chunk:
            return []

        # Hold back partial ``` fence markers split across chunk boundaries
        raw_in = self._bt_pending + chunk
        self._bt_pending = ""
        if raw_in.endswith("``") and not raw_in.endswith("```"):
            self._bt_pending = "``"
            raw_in = raw_in[:-2]
        elif raw_in.endswith("`") and not raw_in.endswith("```"):
            self._bt_pending = "`"
            raw_in = raw_in[:-1]

        filtered = self._strip_code_fences(raw_in)
        self._buf += filtered

        emitted: list[str] = []

        while True:
            # 1. Paragraph break
            para_idx = self._buf.find("\n\n")
            if para_idx != -1:
                head = self._buf[:para_idx]
                # Only split on paragraph break if no earlier sentence boundary exists
                sent_cut = self._find_sentence_cut(head)
                if sent_cut != -1:
                    raw = self._buf[:sent_cut]
                    self._buf = self._buf[sent_cut:].lstrip()
                else:
                    raw = head
                    self._buf = self._buf[para_idx + 2 :].lstrip()
                cleaned = clean_text_for_speech(raw)
                if cleaned:
                    emitted.append(cleaned)
                continue

            # 2. Normal sentence boundary
            cut = self._find_sentence_cut(self._buf)
            if cut != -1:
                raw = self._buf[:cut]
                self._buf = self._buf[cut:].lstrip()
                cleaned = clean_text_for_speech(raw)
                if cleaned:
                    emitted.append(cleaned)
                continue

            # 3. Very long clause fallback so TTS doesn't stall on run-on replies
            if len(self._buf) >= self._max_clause_chars:
                clause_cut = -1
                for m in _CLAUSE_SPLIT_RE.finditer(self._buf[: self._max_clause_chars + 40]):
                    if m.end() >= 80:
                        clause_cut = m.end()
                if clause_cut != -1:
                    raw = self._buf[:clause_cut]
                    self._buf = self._buf[clause_cut:].lstrip()
                    cleaned = clean_text_for_speech(raw)
                    if cleaned:
                        emitted.append(cleaned)
                    continue
            break

        return emitted

    def _find_sentence_cut(self, text: str) -> int:
        for m in _SENTENCE_END_RE.finditer(text):
            start, end = m.start(), m.end()
            # Wait until whitespace actually follows the punctuation (so streaming "3." + "14" works)
            if end >= len(text):
                continue
            if self._is_real_sentence_end(text, end, start):
                return end
        return -1

    def flush(self) -> list[str]:
        """Emit any remaining buffered non-code text at the end of a response."""
        if self._bt_pending:
            self._buf += self._strip_code_fences(self._bt_pending)
            self._bt_pending = ""
        remaining = self._buf
        self._buf = ""
        self._in_code_block = False
        cleaned = clean_text_for_speech(remaining)
        return [cleaned] if cleaned else []


def load_project_context(
    folder_path: str,
    extra_files: list[str] | None = None,
    max_chars: int = 24000,
) -> tuple[str, list[str]]:
    """Build a compact Markdown project context snapshot for the Brainstorm system prompt."""
    sections: list[str] = []
    included: list[str] = []
    used_chars = 0

    def _append_section(label: str, body: str) -> bool:
        nonlocal used_chars
        if not body or used_chars >= max_chars:
            return False
        budget = max_chars - used_chars
        block = f"### {label}\n{body.strip()}\n"
        if len(block) > budget:
            if budget < 200:
                return False
            trimmed = body.strip()[: budget - len(f"### {label}\n\n... (truncated)")]
            block = f"### {label}\n{trimmed}\n... (truncated)\n"
        sections.append(block)
        included.append(label)
        used_chars += len(block)
        return True

    root_str = (folder_path or "").strip()
    if root_str:
        root = Path(root_str)
        if root.exists() and root.is_dir():
            tree_lines: list[str] = []
            try:
                entries = sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                for entry in entries[:60]:
                    if entry.name in _IGNORED_DIRS:
                        continue
                    if entry.is_dir():
                        tree_lines.append(f"- {entry.name}/")
                        try:
                            sub_entries = sorted(
                                entry.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
                            )
                            for sub in sub_entries[:25]:
                                if sub.name in _IGNORED_DIRS:
                                    continue
                                suffix = "/" if sub.is_dir() else ""
                                tree_lines.append(f"  - {sub.name}{suffix}")
                        except OSError:
                            pass
                    else:
                        tree_lines.append(f"- {entry.name}")
            except OSError:
                pass
            if tree_lines:
                _append_section(f"Project Tree ({root.name})", "\n".join(tree_lines))

            for doc_name in _PRIORITY_DOCS:
                doc_path = root / doc_name
                if doc_path.exists() and doc_path.is_file():
                    try:
                        text = doc_path.read_text(encoding="utf-8", errors="ignore")
                        _append_section(doc_name, text)
                    except OSError:
                        pass

    for fp in extra_files or []:
        p = Path(fp)
        if not p.exists() or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
            _append_section(p.name, text)
        except OSError:
            pass

    return ("\n".join(sections).strip(), included)


class AdaptiveVAD:
    """Energy-based Voice Activity Detector with adaptive ambient noise floor."""

    def __init__(self, initial_noise_floor: float = 0.005, max_utterance_sec: float = 25.0) -> None:
        self.noise_floor: float = max(0.001, min(0.08, float(initial_noise_floor)))
        self.max_utterance_sec: float = float(max_utterance_sec)
        self.in_speech: bool = False
        self.above_sec: float = 0.0
        self.silence_sec: float = 0.0
        self.speech_sec: float = 0.0

    def reset(self) -> None:
        """Reset current utterance tracking while keeping the learned noise floor."""
        self.in_speech = False
        self.above_sec = 0.0
        self.silence_sec = 0.0
        self.speech_sec = 0.0

    def process_rms(
        self,
        rms: float,
        frame_dur: float,
        user_threshold: float,
        silence_limit: float,
    ) -> str:
        """Feed one frame's RMS amplitude.

        Returns one of ``'none'``, ``'speech_start'``, ``'speaking'``, or ``'speech_end'``.
        """
        u_thresh = max(0.004, float(user_threshold))
        sil_limit = max(0.4, float(silence_limit))
        speech_thresh = max(u_thresh, self.noise_floor * 2.4)
        silence_thresh = max(u_thresh * 0.85, self.noise_floor * 1.5)

        if not self.in_speech:
            # Slowly adapt ambient noise floor when quiet or steady room noise
            if rms < speech_thresh:
                alpha = 0.06 if rms > self.noise_floor else 0.12
                self.noise_floor = max(0.001, min(0.08, (1.0 - alpha) * self.noise_floor + alpha * rms))
                self.above_sec = 0.0
                return "none"
            self.above_sec += frame_dur
            if self.above_sec >= 0.12:
                self.in_speech = True
                self.silence_sec = 0.0
                self.speech_sec = self.above_sec
                return "speech_start"
            return "none"

        self.speech_sec += frame_dur
        if self.speech_sec >= self.max_utterance_sec:
            self.reset()
            return "speech_end"
        if rms < silence_thresh:
            self.silence_sec += frame_dur
            if self.silence_sec >= sil_limit:
                self.reset()
                return "speech_end"
            return "speaking"
        self.silence_sec = 0.0
        return "speaking"


class VoiceEngine:
    """Thread-safe CPU-only STT (faster-whisper) and streaming TTS (kokoro-onnx) engine."""

    def __init__(self) -> None:
        self._stt_model: Any = None
        self._stt_model_name: str = ""
        self._tts_model: Any = None
        self._model_lock = threading.Lock()

        # Push-to-talk recording state
        self._rec_stream: Any = None
        self._rec_frames: list[Any] = []
        self._rec_active = False

        # Hands-free VAD state
        self._hf_stream: Any = None
        self._hf_active = False
        self._hf_busy = False
        self._hf_force_send = threading.Event()

        # Streaming TTS state
        self._speech_stop = threading.Event()
        self._tts_queue: queue.Queue[str | None] = queue.Queue()
        self._audio_queue: queue.Queue[tuple[Any, int] | None] = queue.Queue()
        self._tts_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None
        self._is_speaking = False
        self._speech_session_active = False
        self._speech_session_id = 0
        self._cooldown_until: float = 0.0
        self._speaking_cb: Callable[[bool], None] | None = None
        self._session_done_cb: Callable[[], None] | None = None
        self._speech_voice = "af_heart"
        self._speech_speed = 1.1
        self._speech_out_dev: int | None = None

    @property
    def is_recording(self) -> bool:
        return self._rec_active

    @property
    def is_hands_free(self) -> bool:
        return self._hf_active

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def is_speech_session_active(self) -> bool:
        return self._speech_session_active

    def set_busy(self, busy: bool) -> None:
        """Pause hands-free VAD capture while transcribing/generating/speaking."""
        self._hf_busy = busy

    @staticmethod
    def check_dependencies() -> tuple[bool, list[str]]:
        """Check whether optional voice packages are importable."""
        missing: list[str] = []
        for pkg in ("sounddevice", "numpy", "faster_whisper", "kokoro_onnx"):
            try:
                __import__(pkg)
            except Exception:
                missing.append(pkg)
        return (len(missing) == 0, missing)

    @staticmethod
    def list_audio_devices() -> tuple[list[tuple[int | None, str]], list[tuple[int | None, str]]]:
        """Return ``(inputs, outputs)`` as ``[(device_index_or_None, label), ...]``."""
        inputs: list[tuple[int | None, str]] = [(None, "System Default")]
        outputs: list[tuple[int | None, str]] = [(None, "System Default")]
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            seen_in: set[str] = set()
            seen_out: set[str] = set()
            for idx, dev in enumerate(devices):
                name = str(dev.get("name", f"Device {idx}")).strip()
                if dev.get("max_input_channels", 0) > 0 and name not in seen_in:
                    seen_in.add(name)
                    inputs.append((idx, name))
                if dev.get("max_output_channels", 0) > 0 and name not in seen_out:
                    seen_out.add(name)
                    outputs.append((idx, name))
        except Exception:
            pass
        return (inputs, outputs)

    @staticmethod
    def kokoro_paths() -> tuple[Path, Path]:
        return (
            VOICE_MODELS_DIR / KOKORO_MODEL_FILE,
            VOICE_MODELS_DIR / KOKORO_VOICES_FILE,
        )

    @classmethod
    def is_kokoro_ready(cls) -> bool:
        model_path, voices_path = cls.kokoro_paths()
        return (
            model_path.exists()
            and model_path.stat().st_size > 10_000_000
            and voices_path.exists()
            and voices_path.stat().st_size > 1_000_000
        )

    @classmethod
    def download_kokoro(
        cls,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> None:
        """Download Kokoro ONNX v1.0 model + voices bundle atomically."""
        VOICE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path, voices_path = cls.kokoro_paths()
        targets = [
            (KOKORO_MODEL_URL, model_path),
            (KOKORO_VOICES_URL, voices_path),
        ]
        for url, dest in targets:
            if dest.exists() and dest.stat().st_size > 1_000_000:
                if progress_cb:
                    sz = dest.stat().st_size
                    progress_cb(dest.name, sz, sz)
                continue
            part = dest.with_suffix(dest.suffix + ".part")
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0) or 0)
                downloaded = 0
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(dest.name, downloaded, total)
            part.replace(dest)

    def load_stt(self, model_size: str = "small.en") -> Any:
        """Load and cache faster-whisper model on CPU int8."""
        with self._model_lock:
            if self._stt_model is not None and self._stt_model_name == model_size:
                return self._stt_model
            from faster_whisper import WhisperModel

            whisper_dir = VOICE_MODELS_DIR / "whisper"
            whisper_dir.mkdir(parents=True, exist_ok=True)
            model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                download_root=str(whisper_dir),
            )
            self._stt_model = model
            self._stt_model_name = model_size
            return model

    def load_tts(self) -> Any:
        """Load and cache Kokoro ONNX model strictly on CPUExecutionProvider."""
        with self._model_lock:
            if self._tts_model is not None:
                return self._tts_model
            model_path, voices_path = self.kokoro_paths()
            if not model_path.exists() or not voices_path.exists():
                raise FileNotFoundError("Kokoro voice model files not downloaded yet.")
            os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
            from kokoro_onnx import Kokoro

            self._tts_model = Kokoro(str(model_path), str(voices_path))
            return self._tts_model

    def synthesize_sentence(
        self,
        text: str,
        voice: str = "af_heart",
        speed: float = 1.1,
    ) -> tuple[Any, int]:
        """Synthesize a single cleaned sentence on CPU and return ``(samples, sample_rate)``."""
        kokoro = self.load_tts()
        lang = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
        samples, sr = kokoro.create(text, voice=voice, speed=float(speed), lang=lang)
        return (samples, int(sr))

    def transcribe_audio(self, audio_np: Any, model_size: str = "small.en") -> tuple[str, float]:
        """Transcribe a 16 kHz mono float32 numpy array using faster-whisper CPU int8."""
        import numpy as np

        if audio_np is None or len(audio_np) < 1600:
            return ("", 0.0)
        audio = np.asarray(audio_np, dtype=np.float32).reshape(-1)
        t0 = time.perf_counter()
        stt = self.load_stt(model_size)
        language = "en" if model_size.endswith(".en") else None
        segments, _info = stt.transcribe(
            audio,
            beam_size=1,
            vad_filter=True,
            language=language,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        elapsed = time.perf_counter() - t0
        return (text, elapsed)

    # ------------------------------------------------------------------
    # Push-to-Talk / Toggle Recording
    # ------------------------------------------------------------------

    def start_recording(
        self,
        device_index: int | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """Start capturing 16 kHz mono audio into memory."""
        if self._rec_active:
            return
        import numpy as np
        import sounddevice as sd

        self._rec_frames = []
        self._rec_active = True

        def _callback(indata, frames, time_info, status) -> None:
            if not self._rec_active:
                return
            frame = indata[:, 0].copy()
            self._rec_frames.append(frame)
            if on_level:
                rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                on_level(min(1.0, rms * 8.0))

        self._rec_stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=1024,
            device=device_index,
            callback=_callback,
        )
        self._rec_stream.start()

    def stop_recording(self) -> Any:
        """Stop push-to-talk capture and return the recorded float32 mono waveform."""
        import numpy as np

        self._rec_active = False
        stream = self._rec_stream
        self._rec_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        if not self._rec_frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self._rec_frames, axis=0)
        self._rec_frames = []
        return audio

    def stop_recording_and_transcribe(self, model_size: str = "small.en") -> tuple[str, float]:
        """Stop recording and run Whisper CPU int8 STT."""
        audio = self.stop_recording()
        return self.transcribe_audio(audio, model_size=model_size)

    # ------------------------------------------------------------------
    # Hands-Free Auto-VAD Loop
    # ------------------------------------------------------------------

    def force_send_hands_free(self) -> None:
        """Immediately flush the currently buffered hands-free utterance without waiting for silence."""
        self._hf_force_send.set()

    def start_hands_free(
        self,
        device_index: int | None,
        threshold_getter: Callable[[], float],
        silence_getter: Callable[[], float],
        on_level: Callable[[float], None] | None,
        on_speech_start: Callable[[], None] | None,
        on_utterance_audio: Callable[[Any], None],
    ) -> None:
        """Start continuous low-overhead adaptive RMS VAD mic monitoring."""
        self.stop_hands_free()
        import numpy as np
        import sounddevice as sd

        self._hf_active = True
        self._hf_force_send.clear()
        vad = AdaptiveVAD()
        state: dict[str, Any] = {
            "speech_frames": [],
            "preroll": [],
            "last_level_ts": 0.0,
        }
        sr = 16000
        block = 1024
        frame_dur = block / sr

        def _callback(indata, frames, time_info, status) -> None:
            if not self._hf_active:
                return
            try:
                frame = indata[:, 0].copy()
                rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                now = time.monotonic()
                if on_level and (now - state["last_level_ts"]) >= 0.065:
                    state["last_level_ts"] = now
                    on_level(min(1.0, rms * 8.0))

                # Ignore mic input while TTS is speaking/draining, app is busy, or during echo tail
                if (
                    self._hf_busy
                    or self._is_speaking
                    or self._speech_session_active
                    or self._rec_active
                    or (now < self._cooldown_until)
                ):
                    vad.reset()
                    state["speech_frames"] = []
                    state["preroll"] = []
                    self._hf_force_send.clear()
                    return

                if self._hf_force_send.is_set():
                    self._hf_force_send.clear()
                    if state["speech_frames"]:
                        audio = np.concatenate(state["speech_frames"], axis=0)
                        vad.reset()
                        state["speech_frames"] = []
                        state["preroll"] = []
                        if len(audio) >= int(sr * 0.25):
                            threading.Thread(
                                target=on_utterance_audio,
                                args=(audio,),
                                daemon=True,
                            ).start()
                    return

                thresh = float(threshold_getter())
                sil_limit = float(silence_getter())
                event = vad.process_rms(rms, frame_dur, thresh, sil_limit)

                if event == "none":
                    preroll: list[Any] = state["preroll"]
                    preroll.append(frame)
                    if len(preroll) > 8:
                        preroll.pop(0)
                elif event == "speech_start":
                    state["speech_frames"] = list(state["preroll"])
                    state["speech_frames"].append(frame)
                    state["preroll"] = []
                    if on_speech_start:
                        on_speech_start()
                elif event == "speaking":
                    state["speech_frames"].append(frame)
                elif event == "speech_end":
                    state["speech_frames"].append(frame)
                    audio = np.concatenate(state["speech_frames"], axis=0)
                    state["speech_frames"] = []
                    state["preroll"] = []
                    if len(audio) >= int(sr * 0.30):
                        threading.Thread(
                            target=on_utterance_audio,
                            args=(audio,),
                            daemon=True,
                        ).start()
            except Exception:
                # Never allow a callback exception to silently stall PortAudio
                return

        self._hf_stream = sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            blocksize=block,
            device=device_index,
            callback=_callback,
        )
        self._hf_stream.start()

    def stop_hands_free(self) -> None:
        self._hf_active = False
        stream = self._hf_stream
        self._hf_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Streaming Kokoro TTS + Interruptible Playback
    # ------------------------------------------------------------------

    def _set_speaking(self, speaking: bool) -> None:
        if self._is_speaking != speaking:
            self._is_speaking = speaking
            if self._speaking_cb:
                try:
                    self._speaking_cb(speaking)
                except Exception:
                    pass

    def _drain_queue(self, q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def begin_speech_session(
        self,
        voice: str = "af_heart",
        speed: float = 1.1,
        output_device_index: int | None = None,
        on_speaking_change: Callable[[bool], None] | None = None,
        on_session_done: Callable[[], None] | None = None,
    ) -> None:
        """Start background TTS synthesis + interruptible audio playback workers."""
        self.stop_speaking()
        self._speech_stop.clear()
        self._drain_queue(self._tts_queue)
        self._drain_queue(self._audio_queue)
        self._speech_session_id += 1
        sid = self._speech_session_id
        self._speech_session_active = True
        self._speech_voice = voice
        self._speech_speed = float(speed)
        self._speech_out_dev = output_device_index
        self._speaking_cb = on_speaking_change
        self._session_done_cb = on_session_done

        self._tts_thread = threading.Thread(target=self._tts_worker, args=(sid,), daemon=True, name="kokoro-tts")
        self._play_thread = threading.Thread(target=self._play_worker, args=(sid, on_session_done), daemon=True, name="kokoro-play")
        self._tts_thread.start()
        self._play_thread.start()

    def enqueue_sentence(self, sentence: str) -> None:
        if self._speech_stop.is_set():
            return
        cleaned = (sentence or "").strip()
        if cleaned:
            self._tts_queue.put(cleaned)

    def finish_speech_session(self) -> None:
        """Signal no more sentences will be enqueued; workers drain and stop cleanly."""
        self._tts_queue.put(None)

    def stop_speaking(self) -> None:
        """Immediately halt TTS synthesis and cut speaker playback (<100 ms)."""
        self._session_done_cb = None
        self._speech_stop.set()
        self._drain_queue(self._tts_queue)
        self._drain_queue(self._audio_queue)
        self._tts_queue.put(None)
        self._audio_queue.put(None)
        t_play = self._play_thread
        if t_play and t_play.is_alive() and threading.current_thread() is not t_play:
            t_play.join(timeout=0.5)
        self._speech_session_active = False
        self._cooldown_until = 0.0
        self._set_speaking(False)

    def _tts_worker(self, session_id: int) -> None:
        try:
            while not self._speech_stop.is_set() and session_id == self._speech_session_id:
                try:
                    sentence = self._tts_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if sentence is None or self._speech_stop.is_set() or session_id != self._speech_session_id:
                    break
                try:
                    samples, sr = self.synthesize_sentence(
                        sentence,
                        voice=self._speech_voice,
                        speed=self._speech_speed,
                    )
                    if (
                        not self._speech_stop.is_set()
                        and session_id == self._speech_session_id
                        and samples is not None
                        and len(samples) > 0
                    ):
                        self._audio_queue.put((samples, sr))
                except Exception:
                    continue
        finally:
            if session_id == self._speech_session_id:
                self._audio_queue.put(None)

    def _play_worker(self, session_id: int, done_cb: Callable[[], None] | None) -> None:
        had_audio = False
        try:
            while not self._speech_stop.is_set() and session_id == self._speech_session_id:
                try:
                    item = self._audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None or self._speech_stop.is_set() or session_id != self._speech_session_id:
                    break
                import numpy as np
                import sounddevice as sd

                samples, sr = item
                audio = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
                had_audio = True
                self._set_speaking(True)
                chunk_size = max(512, int(sr * 0.08))  # ~80 ms frames for crisp interrupt
                try:
                    with sd.OutputStream(
                        samplerate=sr,
                        channels=1,
                        dtype="float32",
                        device=self._speech_out_dev,
                    ) as out:
                        for offset in range(0, len(audio), chunk_size):
                            if self._speech_stop.is_set() or session_id != self._speech_session_id:
                                break
                            out.write(audio[offset : offset + chunk_size])
                except Exception:
                    continue
        finally:
            if session_id == self._speech_session_id:
                if had_audio:
                    self._cooldown_until = time.monotonic() + 0.30
                self._speech_session_active = False
                self._set_speaking(False)
                cb = done_cb or self._session_done_cb
                self._session_done_cb = None
                if cb:
                    try:
                        cb()
                    except Exception:
                        pass

    def shutdown(self) -> None:
        """Cleanly release all audio streams and worker threads."""
        self.stop_hands_free()
        if self._rec_active:
            try:
                self.stop_recording()
            except Exception:
                pass
        self.stop_speaking()
