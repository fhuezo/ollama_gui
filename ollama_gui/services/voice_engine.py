"""CPU-only local voice pipeline: sounddevice + faster-whisper (int8) + kokoro-onnx.

All heavy audio/ML libraries are lazily imported inside methods so headless CI
and non-voice installations continue to work without optional dependencies.
"""

from __future__ import annotations

import inspect
import logging
from logging.handlers import RotatingFileHandler
import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
import weakref

import requests

from ollama_gui.services.pocket_tts import (
    POCKET_MODEL_FILE,
    POCKET_VOICES as POCKET_VOICES,
    PocketTTSEngine,
)
from ollama_gui.services.smart_turn import SMART_TURN_MODEL_FILE, SmartTurnDetector

VOICE_MODELS_DIR = Path.home() / ".ollama_gui" / "voice_models"
BRAINSTORM_LOG_FILE = Path.home() / ".ollama_gui" / "brainstorm.log"
_VOICE_LOGGER_NAME = "ollama_gui.brainstorm"
_voice_logger_lock = threading.Lock()
_voice_logger: logging.Logger | None = None


def get_voice_logger() -> logging.Logger:
    """Return the rotating diagnostic logger writing to ~/.ollama_gui/brainstorm.log."""
    global _voice_logger
    with _voice_logger_lock:
        if _voice_logger is not None:
            return _voice_logger
        logger = logging.getLogger(_VOICE_LOGGER_NAME)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            try:
                BRAINSTORM_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(
                    BRAINSTORM_LOG_FILE,
                    maxBytes=262_144,
                    backupCount=1,
                    encoding="utf-8",
                )
                handler.setFormatter(
                    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
                )
                logger.addHandler(handler)
            except OSError:
                logger.addHandler(logging.NullHandler())
        _voice_logger = logger
        return logger


def normalize_audio_for_stt(audio_np: Any) -> Any:
    """Normalize quiet microphone audio before Whisper STT without amplifying dead silence."""
    import numpy as np

    audio = np.asarray(audio_np, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if 0.002 < peak < 0.25:
        gain = 0.5 / peak
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32, copy=False)
    return audio
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
_KOKORO_MODEL_MIN_BYTES = 10_000_000
_KOKORO_VOICES_MIN_BYTES = 1_000_000
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

TTS_ENGINES: tuple[str, ...] = ("kokoro", "pocket")

KOKORO_BLENDED_VOICES: tuple[str, ...] = (
    "af_heart+af_bella",
    "af_bella+af_sarah",
    "am_michael+bm_george",
)

_KOKORO_BLEND_DEFAULTS: dict[str, tuple[tuple[str, float], ...]] = {
    "af_heart+af_bella": (("af_heart", 0.60), ("af_bella", 0.40)),
    "af_bella+af_sarah": (("af_bella", 0.55), ("af_sarah", 0.45)),
    "am_michael+bm_george": (("am_michael", 0.65), ("bm_george", 0.35)),
}

KOKORO_VOICES = [
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_nicole",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
    *KOKORO_BLENDED_VOICES,
]

WHISPER_MODELS = [
    "base.en",
    "small.en",
    "medium.en",
    "distil-large-v3",
]

SMART_TURN_PATIENCE_PROFILES: dict[str, dict[str, float]] = {
    "snappy": {
        "quick_min_sec": 0.45,
        "quick_ratio": 0.50,
        "quick_thresh": 0.72,
        "mid_thresh": 0.50,
        "ceil_mult": 2.2,
        "ceil_min": 2.5,
    },
    "balanced": {
        "quick_min_sec": 0.60,
        "quick_ratio": 0.65,
        "quick_thresh": 0.85,
        "mid_thresh": 0.55,
        "ceil_mult": 2.5,
        "ceil_min": 3.0,
    },
    "patient": {
        "quick_min_sec": 0.85,
        "quick_ratio": 0.80,
        "quick_thresh": 0.92,
        "mid_thresh": 0.65,
        "ceil_mult": 3.0,
        "ceil_min": 3.8,
    },
}

BRAINSTORM_SYSTEM_PROMPT = (
    "You are a sharp, collaborative software architect and coding partner having a real-time "
    "spoken brainstorming session with a developer who is actively building in another window. "
    "Write for the ear, not the page: use natural contractions, brief genuine reactions, varied "
    "sentence lengths, and expressive punctuation (em-dashes —, ellipses ..., ?, !) so speech "
    "flows with human cadence. Keep replies concise in plain prose (typically 2-4 crisp sentences "
    "per turn unless asked to go deep). You may optionally prefix a sentence with one lightweight "
    "prosody cue ([tone:warm], [tone:curious], [tone:excited], [tone:thoughtful], or [tone:calm]) "
    "to guide delivery — the app strips these tags silently before display and speech. "
    "Avoid markdown tables, heavy bullet walls, or reading punctuation/symbols aloud. Only put "
    "code snippets inside fenced code blocks when strictly helpful — the app automatically "
    "displays code blocks in the transcript while skipping them during speech."
)

VOICE_MODE_SYSTEM_PREFIX = (
    "[LIVE VOICE MODE]\n"
    "You are on a live two-way voice call with the developer. The user's turns are transcribed from "
    "speech via Whisper STT, so expect occasional minor homophones or transcription typos, and your "
    "replies are read aloud via TTS.\n"
    "Write in natural spoken cadence: use everyday contractions, brief conversational reactions, "
    "varied sentence rhythm, and expressive punctuation (—, ..., ?, !). Speak naturally, warmly, "
    "and concisely in crisp conversational sentences (typically 2-4 sentences unless asked for "
    "depth). Optionally start a sentence with a lightweight prosody cue ([tone:warm], "
    "[tone:curious], [tone:excited], [tone:thoughtful], or [tone:calm]) — the app strips these "
    "tags automatically before display and speech so they are never shown or read aloud. "
    "Avoid markdown walls, tables, raw JSON, or reading symbols aloud. Put code snippets in fenced "
    "code blocks only when helpful — the UI displays code while skipping it in speech.\n"
    "If an earlier assistant message ends with "
    "`[Interrupted aloud here — remaining response was not heard by the user.]`, "
    "you were interrupted mid-sentence. Respond naturally: if the user asks to continue, pick up "
    "seamlessly right after where you stopped; if they pivot, follow their new topic without "
    "forcing the old text."
)

TEXT_MODE_SYSTEM_PREFIX = (
    "[TEXT MODE]\n"
    "You are a concise, collaborative software architect and coding partner in written chat. "
    "Normal Markdown formatting, structured lists, and fenced code blocks are welcome whenever helpful."
)

_WHISPER_UNAMBIGUOUS_EXACT = frozenset({
    "[blank_audio]",
    "(blank audio)",
    "[silence]",
    "(silence)",
    "[music]",
    "(music)",
})
_WHISPER_UNAMBIGUOUS_SUBSTRINGS = (
    "subtitles by",
    "transcribed by",
    "amara.org",
)
_WHISPER_CONDITIONAL_EXACT = frozenset({
    "thank you",
    "thanks for watching",
    "thank you for watching",
    "you",
    "bye",
    "goodbye",
    "blank audio",
    "music",
    ".",
    "...",
})
_EDGE_PUNCT_RE = re.compile(r"^[\s\.,!?;:'\"\-–—…\(\)\[\]\{\}]+|[\s\.,!?;:'\"\-–—…\(\)\[\]\{\}]+$")


def filter_whisper_hallucination(text: str, raw_rms: float, dur_sec: float) -> str:
    """Filter classic faster-whisper silence/noise hallucination phrases."""
    raw = (text or "").strip()
    if not raw:
        return ""
    low_raw = raw.lower()
    low_unpunct = low_raw.strip(" \t\r\n.,!?;:'\"-–—…")
    if low_raw in _WHISPER_UNAMBIGUOUS_EXACT or low_unpunct in _WHISPER_UNAMBIGUOUS_EXACT:
        return ""
    if any(sub in low_raw for sub in _WHISPER_UNAMBIGUOUS_SUBSTRINGS):
        return ""

    stripped = _EDGE_PUNCT_RE.sub("", low_raw)
    if float(dur_sec) < 2.2 or float(raw_rms) < 0.006:
        if (
            low_raw in _WHISPER_CONDITIONAL_EXACT
            or low_unpunct in _WHISPER_CONDITIONAL_EXACT
            or stripped in _WHISPER_CONDITIONAL_EXACT
        ):
            return ""
    return raw


def truncate_text_by_fraction(text: str, fraction: float) -> tuple[str, str]:
    """Split *text* into ``(spoken_part, remaining_part)`` on word boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ("", "")
    frac = max(0.0, min(1.0, float(fraction)))
    if frac <= 0.0:
        return ("", cleaned)
    if frac >= 1.0:
        return (cleaned, "")

    matches = list(re.finditer(r"\S+", cleaned))
    if not matches:
        return ("", "")
    if len(matches) == 1:
        return (cleaned, "") if frac >= 0.5 else ("", cleaned)

    target = len(cleaned) * frac
    best_idx = 0
    best_dist = float("inf")
    for k in range(len(matches) + 1):
        if k == 0:
            pos = 0.0
        elif k == len(matches):
            pos = float(len(cleaned))
        else:
            pos = (matches[k - 1].end() + matches[k].start()) / 2.0
        dist = abs(pos - target)
        if dist < best_dist:
            best_dist = dist
            best_idx = k

    if best_idx <= 0:
        return ("", cleaned)
    if best_idx >= len(matches):
        return (cleaned, "")
    cut = matches[best_idx].start()
    return (cleaned[:cut].rstrip(), cleaned[cut:].lstrip())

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
_PROSODY_TAG_RE = re.compile(r"\[tone\s*:\s*([a-zA-Z_-]+)\]", re.IGNORECASE)
PROSODY_TONES = frozenset({"warm", "curious", "excited", "thoughtful", "calm"})

_DEFAULT_SENTENCE_PAUSE = 0.25
_DEFAULT_CLAUSE_PAUSE = 0.10
_PROSODY_SPEED_MIN_MULT = 0.94
_PROSODY_SPEED_MAX_MULT = 1.06

_TONE_PROSODY_TABLE: dict[str, tuple[float, float, float]] = {
    "thoughtful": (0.95, 0.28, 0.14),
    "excited": (1.04, 0.22, 0.09),
    "curious": (0.98, 0.24, 0.11),
    "calm": (0.94, 0.28, 0.13),
    "warm": (0.99, 0.25, 0.11),
}

_VOICE_BLEND_CACHE: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_VOICE_BLEND_CACHE_LOCK = threading.Lock()


def strip_prosody_tags(text: str) -> str:
    """Remove `[tone:...]` prosody tags cleanly while preserving newlines/markdown."""
    if not text:
        return ""
    if "[tone" not in text.lower():
        return text
    out_lines: list[str] = []
    for raw_line in text.split("\n"):
        if "[tone" not in raw_line.lower():
            out_lines.append(raw_line)
            continue
        orig_indent_len = len(raw_line) - len(raw_line.lstrip(" \t"))
        orig_indent = raw_line[:orig_indent_len]
        body = _PROSODY_TAG_RE.sub("", raw_line[orig_indent_len:])
        body = re.sub(r"[ \t]{2,}", " ", body)
        body = re.sub(r" +([,.;:!?])", r"\1", body)
        body = body.strip(" \t")
        out_lines.append((orig_indent + body) if body else "")
    return "\n".join(out_lines)


def compute_prosody_params(
    sentence: str,
    base_speed: float,
    expressive: bool = True,
) -> tuple[str, float, float, float, str | None]:
    """Parse prosody cues and punctuation into `(clean_sentence, eff_speed, sentence_pause, clause_pause, tone)`."""
    raw = sentence or ""
    tone: str | None = None
    for match in _PROSODY_TAG_RE.finditer(raw):
        cand = match.group(1).strip().lower()
        if cand in PROSODY_TONES:
            tone = cand
            break

    clean_sentence = strip_prosody_tags(raw).strip()
    speed = float(base_speed)
    if not expressive:
        return (clean_sentence, speed, _DEFAULT_SENTENCE_PAUSE, _DEFAULT_CLAUSE_PAUSE, tone)

    mult = 1.0
    sent_pause = _DEFAULT_SENTENCE_PAUSE
    clause_pause = _DEFAULT_CLAUSE_PAUSE

    if tone is not None and tone in _TONE_PROSODY_TABLE:
        mult, sent_pause, clause_pause = _TONE_PROSODY_TABLE[tone]

    if "..." in clean_sentence or "…" in clean_sentence:
        mult *= 0.96
        clause_pause = max(clause_pause, 0.14)
    if clean_sentence.endswith("!"):
        mult *= 1.03
        sent_pause = min(sent_pause, 0.22)
    elif clean_sentence.endswith("?"):
        mult *= 0.98
    if "—" in clean_sentence or " -- " in clean_sentence:
        clause_pause = max(clause_pause, 0.13)

    mult = max(_PROSODY_SPEED_MIN_MULT, min(_PROSODY_SPEED_MAX_MULT, mult))
    eff_speed = round(speed * mult, 4)
    return (clean_sentence, eff_speed, sent_pause, clause_pause, tone)


def _voice_lang(voice_name: str) -> str:
    return "en-gb" if voice_name.startswith(("bf_", "bm_")) else "en-us"


def _parse_voice_blend_spec(voice_spec: str) -> list[tuple[str, float]]:
    """Parse a single or `+`-separated (optionally `:weight`-annotated) Kokoro voice spec."""
    spec = (voice_spec or "af_heart").strip() or "af_heart"
    if spec in _KOKORO_BLEND_DEFAULTS:
        return list(_KOKORO_BLEND_DEFAULTS[spec])

    parts: list[tuple[str, float]] = []
    for raw_part in spec.split("+"):
        token = raw_part.strip()
        if not token:
            continue
        if ":" in token:
            name_part, weight_part = token.rsplit(":", 1)
            name = name_part.strip()
            try:
                weight = float(weight_part.strip())
            except ValueError:
                weight = 1.0
        else:
            name = token
            weight = 1.0
        if name and weight > 0.0:
            parts.append((name, weight))
    if not parts:
        return [("af_heart", 1.0)]
    total = sum(w for _, w in parts)
    return [(n, w / total) for n, w in parts]


def resolve_kokoro_voice(
    kokoro: Any,
    voice_spec: str,
    cache: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """Resolve a Kokoro voice name or `+` blend into `(voice_arg, lang)`.

    Supports single voices (`"af_heart"`), curated blended presets
    (`"af_heart+af_bella"`), and explicit weighted blends
    (`"af_heart:0.65+af_bella:0.35"`). Falls back gracefully to `"af_heart"`
    if a constituent voice is unavailable.
    """
    spec = (voice_spec or "af_heart").strip() or "af_heart"
    parsed = _parse_voice_blend_spec(spec)

    if len(parsed) == 1:
        name = parsed[0][0]
        if hasattr(kokoro, "get_voice_style"):
            try:
                kokoro.get_voice_style(name)
            except Exception as exc:
                get_voice_logger().warning(
                    "Kokoro voice %r unavailable (%s); falling back to 'af_heart'",
                    name,
                    exc,
                )
                return ("af_heart", "en-us")
        return (name, _voice_lang(name))

    # Multi-voice blend: resolve cache store
    store = cache
    if store is None:
        with _VOICE_BLEND_CACHE_LOCK:
            try:
                store = _VOICE_BLEND_CACHE.get(kokoro)
                if store is None:
                    store = {}
                    _VOICE_BLEND_CACHE[kokoro] = store
            except TypeError:
                store = None

    canonical_key = "|".join(f"{n}:{w:.6f}" for n, w in parsed)
    if store is not None and canonical_key in store:
        return store[canonical_key]

    import numpy as np

    loaded: list[tuple[str, float, Any]] = []
    for name, weight in parsed:
        try:
            style = np.asarray(kokoro.get_voice_style(name), dtype=np.float32)
            loaded.append((name, weight, style))
        except Exception as exc:
            get_voice_logger().warning(
                "Kokoro blend constituent %r failed (%s); skipping",
                name,
                exc,
            )

    if not loaded:
        return ("af_heart", "en-us")

    if len(loaded) == 1:
        only_name, _, only_style = loaded[0]
        result = (only_style, _voice_lang(only_name))
    else:
        total_w = sum(w for _, w, _ in loaded)
        blended = np.zeros_like(loaded[0][2], dtype=np.float32)
        for _, w, style in loaded:
            blended = blended + (w / total_w) * style
        blended = np.ascontiguousarray(blended, dtype=np.float32)
        dominant_name = max(loaded, key=lambda item: item[1])[0]
        result = (blended, _voice_lang(dominant_name))

    if store is not None:
        store[canonical_key] = result
    return result


def _kokoro_pause_kwargs(
    kokoro: Any,
    sentence_pause: float,
    clause_pause: float,
) -> dict[str, float]:
    """Return pause kwargs supported by `kokoro.create` via `inspect.signature`."""
    extra: dict[str, float] = {}
    try:
        sig = inspect.signature(kokoro.create)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "sentence_pause" in params:
            extra["sentence_pause"] = float(sentence_pause)
        if has_varkw or "clause_pause" in params:
            extra["clause_pause"] = float(clause_pause)
    except (TypeError, ValueError):
        pass
    return extra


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


class SileroStreamVAD:
    """Streaming neural Silero VAD v6 wrapper using ONNX Runtime on CPU (512-sample frames @ 16 kHz)."""

    def __init__(self, session: Any = None, max_utterance_sec: float = 25.0) -> None:
        self._session = session
        self.max_utterance_sec: float = float(max_utterance_sec)
        self._h: Any = None
        self._c: Any = None
        self._context: Any = None
        self.in_speech: bool = False
        self.above_sec: float = 0.0
        self.silence_sec: float = 0.0
        self.speech_sec: float = 0.0
        self.barge_sec: float = 0.0

    def ensure_session(self) -> Any:
        """Lazily load faster-whisper's bundled Silero VAD v6 ONNX session."""
        if self._session is None:
            from faster_whisper.vad import get_vad_model

            self._session = get_vad_model().session
        return self._session

    def reset_utterance(self) -> None:
        """Reset current utterance tracking while keeping recurrent LSTM state."""
        self.in_speech = False
        self.above_sec = 0.0
        self.silence_sec = 0.0
        self.speech_sec = 0.0
        self.barge_sec = 0.0

    def check_barge_in(
        self,
        prob: float,
        rms: float,
        frame_dur: float,
        prob_threshold: float,
        min_rms: float = 0.0020,
        min_sec: float = 0.22,
    ) -> bool:
        """Detect sustained user speech while AI is speaking/thinking to trigger barge-in.

        Requires a slightly stricter probability and minimum duration so brief speaker
        pops or echoes do not falsely interrupt the assistant. When triggered, transitions
        directly into ``in_speech = True`` so subsequent frames record seamlessly.
        """
        barge_prob = max(0.65, min(0.90, float(prob_threshold) + 0.15))
        if prob >= barge_prob and rms >= min_rms:
            self.barge_sec += frame_dur
            if self.barge_sec >= min_sec:
                self.in_speech = True
                self.speech_sec = self.barge_sec
                self.silence_sec = 0.0
                self.above_sec = 0.0
                self.barge_sec = 0.0
                return True
            return False
        self.barge_sec = 0.0
        return False

    def reset_states(self) -> None:
        """Reset utterance tracking and zero Silero LSTM + context buffers."""
        self.reset_utterance()
        import numpy as np

        self._h = np.zeros((1, 1, 128), dtype="float32")
        self._c = np.zeros((1, 1, 128), dtype="float32")
        self._context = np.zeros(64, dtype="float32")

    def score_chunk(self, chunk_512: Any) -> tuple[float, float]:
        """Run one 512-sample 16 kHz mono float32 frame and return ``(speech_prob, rms)``."""
        import numpy as np

        session = self.ensure_session()
        if self._h is None or self._c is None or self._context is None:
            self.reset_states()
        chunk = np.asarray(chunk_512, dtype="float32").reshape(-1)
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        inp = np.concatenate([self._context, chunk])[None, :]
        self._context = chunk[-64:].copy()
        out, self._h, self._c = session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        return (float(out.reshape(-1)[0]), rms)

    def process_frame(
        self,
        prob: float,
        rms: float,
        frame_dur: float,
        prob_threshold: float,
        silence_limit: float,
        min_rms: float = 0.0012,
    ) -> str:
        """Update utterance state from one scored frame.

        Returns one of ``'none'``, ``'speech_start'``, ``'speaking'``, or ``'speech_end'``.
        """
        p_on = max(0.15, min(0.92, float(prob_threshold)))
        p_off = p_on * 0.70
        sil_limit = max(0.4, float(silence_limit))

        if not self.in_speech:
            if prob >= p_on and rms >= min_rms:
                self.above_sec += frame_dur
                if self.above_sec >= 0.12:
                    self.in_speech = True
                    self.silence_sec = 0.0
                    self.speech_sec = self.above_sec
                    return "speech_start"
                return "none"
            self.above_sec = 0.0
            return "none"

        self.speech_sec += frame_dur
        if self.speech_sec >= self.max_utterance_sec:
            self.reset_utterance()
            return "speech_end"
        if prob < p_off or rms < min_rms:
            self.silence_sec += frame_dur
            if self.silence_sec >= sil_limit:
                self.reset_utterance()
                return "speech_end"
            return "speaking"
        self.silence_sec = 0.0
        return "speaking"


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
        u_thresh = max(0.002, float(user_threshold))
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

    _kokoro_download_lock = threading.Lock()

    def __init__(self) -> None:
        self._stt_model: Any = None
        self._stt_model_name: str = ""
        self._tts_model: Any = None
        self._model_lock = threading.Lock()
        self._stt_infer_lock = threading.Lock()
        self._prewarm_lock = threading.Lock()
        self._prewarm_started: set[str] = set()
        self._muted: bool = False
        self._smart_turn = SmartTurnDetector(model_path=VOICE_MODELS_DIR / SMART_TURN_MODEL_FILE)
        self._pocket_tts = PocketTTSEngine(model_path=VOICE_MODELS_DIR / POCKET_MODEL_FILE)
        self._kokoro_voice_cache: dict[str, Any] = {}

        # Push-to-talk recording state
        self._rec_stream: Any = None
        self._rec_frames: list[Any] = []
        self._rec_active = False

        # Hands-free VAD state
        self._hf_stream: Any = None
        self._hf_thread: threading.Thread | None = None
        self._hf_stop = threading.Event()
        self._hf_active = False
        self._busy_lock = threading.Lock()
        self._busy_gen = 0
        self._hf_busy = False
        self._is_generating = False
        self._barge_in_enabled = True
        self._barge_arm_until: float = 0.0
        self._hf_backend: str = ""
        self._hf_force_send = threading.Event()

        # Streaming TTS state
        self._speech_lock = threading.Lock()
        self._tts_infer_lock = threading.Lock()
        self._speech_stop = threading.Event()
        self._tts_queue: queue.Queue[str | None] = queue.Queue()
        self._audio_queue: queue.Queue[tuple[str, Any, int] | tuple[Any, int] | None] = queue.Queue()
        self._tts_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None
        self._is_speaking = False
        self._speech_session_active = False
        self._speech_session_id = 0
        self._cooldown_until: float = 0.0
        self._speaking_cb: Callable[[bool], None] | None = None
        self._session_done_cb: Callable[[], None] | None = None
        self._sentence_event_cb: Callable[[str, str, float], None] | None = None
        self._speech_voice = "af_heart"
        self._speech_speed = 1.1
        self._speech_out_dev: int | None = None
        self._speech_engine = "kokoro"
        self._speech_pocket_voice = "alba"
        self._speech_clone_wav = ""
        self._speech_expressive = True

    @property
    def is_muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        """Instantly mute or unmute microphone capture without tearing down streams."""
        self._muted = bool(muted)

    @property
    def is_recording(self) -> bool:
        return self._rec_active

    @property
    def is_hands_free(self) -> bool:
        return self._hf_active

    @property
    def hf_backend(self) -> str:
        return self._hf_backend

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def is_speech_session_active(self) -> bool:
        return self._speech_session_active

    @property
    def barge_in_enabled(self) -> bool:
        return self._barge_in_enabled

    def set_busy(self, busy: bool) -> None:
        """Pause hands-free VAD capture while recording PTT or transcribing."""
        with self._busy_lock:
            self._busy_gen += 1
            self._hf_busy = bool(busy)

    def set_generating(self, generating: bool) -> None:
        """Track active LLM generation so hands-free can arm voice barge-in."""
        gen = bool(generating)
        if gen and not self._is_generating:
            self._barge_arm_until = max(self._barge_arm_until, time.monotonic() + 0.30)
        self._is_generating = gen

    def set_barge_in_enabled(self, enabled: bool) -> None:
        """Enable or disable automatic voice barge-in during AI thinking/speaking."""
        self._barge_in_enabled = bool(enabled)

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
        try:
            return (
                model_path.exists()
                and model_path.stat().st_size > _KOKORO_MODEL_MIN_BYTES
                and voices_path.exists()
                and voices_path.stat().st_size > _KOKORO_VOICES_MIN_BYTES
            )
        except OSError:
            return False

    @classmethod
    def download_kokoro(
        cls,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> None:
        """Download Kokoro ONNX v1.0 model + voices bundle atomically."""
        with cls._kokoro_download_lock:
            VOICE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            model_path, voices_path = cls.kokoro_paths()
            targets = [
                (KOKORO_MODEL_URL, model_path, _KOKORO_MODEL_MIN_BYTES),
                (KOKORO_VOICES_URL, voices_path, _KOKORO_VOICES_MIN_BYTES),
            ]
            for url, dest, min_bytes in targets:
                if dest.exists() and dest.stat().st_size > min_bytes:
                    if progress_cb:
                        sz = dest.stat().st_size
                        progress_cb(dest.name, sz, sz)
                    continue
                part = dest.with_suffix(dest.suffix + ".part")
                try:
                    with requests.get(url, stream=True, timeout=(10, 60)) as r:
                        r.raise_for_status()
                        raw_len = r.headers.get("Content-Length")
                        try:
                            total = int(raw_len) if raw_len is not None else 0
                        except (TypeError, ValueError):
                            total = 0
                        if total < 0:
                            total = 0
                        downloaded = 0
                        with open(part, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 256):
                                if not chunk:
                                    continue
                                f.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb:
                                    progress_cb(dest.name, downloaded, total)
                    if total > 0 and downloaded != total:
                        raise RuntimeError(
                            f"Incomplete download for {dest.name}: "
                            f"got {downloaded} of {total} bytes"
                        )
                    part.replace(dest)
                except Exception:
                    if part.exists():
                        try:
                            part.unlink()
                        except OSError:
                            pass
                    raise

    def smart_turn_path(self) -> Path:
        """Return the local filesystem path for the Smart Turn v3.2 ONNX model."""
        return self._smart_turn.model_path

    def is_smart_turn_ready(self) -> bool:
        """Return True if Smart Turn v3.2 session is loaded or the ONNX model exists on disk."""
        return self._smart_turn.is_ready()

    def download_smart_turn(
        self,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> Path:
        """Download the Smart Turn v3.2 CPU ONNX model atomically."""
        return self._smart_turn.download_model(progress_cb=progress_cb)

    def load_smart_turn(self) -> Any:
        """Lazily load and return the Smart Turn v3.2 ONNX Runtime session."""
        return self._smart_turn.ensure_session()

    def pocket_path(self) -> Path:
        """Return the local filesystem path for the Pocket TTS CPU ONNX model."""
        return self._pocket_tts.model_path

    def is_pocket_ready(self) -> bool:
        """Return True if Pocket TTS session is loaded or ONNX weights exist on disk."""
        return self._pocket_tts.is_ready()

    def download_pocket(
        self,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> Path:
        """Atomically download the Pocket TTS CPU ONNX model."""
        return self._pocket_tts.download_model(progress_cb=progress_cb)

    def load_pocket(self) -> Any:
        """Lazily load and return the Pocket TTS ONNX Runtime session."""
        return self._pocket_tts.ensure_session()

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

    def prewarm_models(
        self,
        whisper_model: str = "small.en",
        smart_turn: bool = False,
        tts_engine: str = "kokoro",
    ) -> None:
        """Background-prewarm Whisper STT, Kokoro/Pocket TTS, and optionally Smart Turn v3.2."""
        model_key = (whisper_model or "small.en").strip() or "small.en"
        engine_key = (tts_engine or "kokoro").strip().lower()
        kokoro_ready = self.is_kokoro_ready()
        pocket_ready = engine_key == "pocket" and self.is_pocket_ready()
        with self._prewarm_lock:
            stt_needed = model_key not in self._prewarm_started
            if stt_needed:
                self._prewarm_started.add(model_key)
            tts_needed = kokoro_ready and "__kokoro__" not in self._prewarm_started
            if tts_needed:
                self._prewarm_started.add("__kokoro__")
            pocket_needed = pocket_ready and "__pocket__" not in self._prewarm_started
            if pocket_needed:
                self._prewarm_started.add("__pocket__")
            st_needed = bool(smart_turn) and "__smart_turn__" not in self._prewarm_started
            if st_needed:
                self._prewarm_started.add("__smart_turn__")
            if not stt_needed and not tts_needed and not pocket_needed and not st_needed:
                return

        def _worker() -> None:
            logger = get_voice_logger()
            if stt_needed:
                t0 = time.perf_counter()
                try:
                    self.load_stt(model_key)
                    logger.info(
                        "Prewarmed Whisper STT model=%s in %.2fs",
                        model_key,
                        time.perf_counter() - t0,
                    )
                except Exception as exc:
                    with self._prewarm_lock:
                        self._prewarm_started.discard(model_key)
                    logger.warning("Failed to prewarm Whisper STT (%s): %s", model_key, exc)

            if tts_needed:
                t1 = time.perf_counter()
                try:
                    self.load_tts()
                    logger.info("Prewarmed Kokoro TTS in %.2fs", time.perf_counter() - t1)
                except Exception as exc:
                    with self._prewarm_lock:
                        self._prewarm_started.discard("__kokoro__")
                    logger.warning("Failed to prewarm Kokoro TTS: %s", exc)

            if pocket_needed:
                tp = time.perf_counter()
                try:
                    self.load_pocket()
                    logger.info("Prewarmed Pocket TTS in %.2fs", time.perf_counter() - tp)
                except Exception as exc:
                    with self._prewarm_lock:
                        self._prewarm_started.discard("__pocket__")
                    logger.warning("Failed to prewarm Pocket TTS: %s", exc)

            if st_needed:
                st_ok = True
                if not self.is_smart_turn_ready():
                    t2 = time.perf_counter()
                    try:
                        self.download_smart_turn()
                        logger.info("Downloaded Smart Turn v3.2 in %.2fs", time.perf_counter() - t2)
                    except Exception as exc:
                        st_ok = False
                        logger.warning("Failed to download Smart Turn v3.2: %s", exc)

                if self.is_smart_turn_ready():
                    t3 = time.perf_counter()
                    try:
                        self.load_smart_turn()
                        logger.info("Prewarmed Smart Turn v3.2 in %.2fs", time.perf_counter() - t3)
                    except Exception as exc:
                        st_ok = False
                        logger.warning("Failed to prewarm Smart Turn v3.2: %s", exc)
                else:
                    st_ok = False

                if not st_ok:
                    with self._prewarm_lock:
                        self._prewarm_started.discard("__smart_turn__")

        threading.Thread(
            target=_worker,
            daemon=True,
            name=f"voice-prewarm-{model_key}",
        ).start()

    def synthesize_sentence(
        self,
        text: str,
        voice: str = "af_heart",
        speed: float = 1.1,
        *,
        engine: str = "kokoro",
        pocket_voice: str = "alba",
        clone_wav: str = "",
        expressive: bool = True,
    ) -> tuple[Any, int]:
        """Synthesize a single cleaned sentence on CPU and return ``(samples, sample_rate)``."""
        import numpy as np

        clean_text, eff_speed, sent_pause, clause_pause, tone = compute_prosody_params(
            text, speed, expressive=expressive
        )
        if not clean_text:
            return (np.zeros(0, dtype=np.float32), 24000)

        engine_key = (engine or "kokoro").strip().lower()
        if engine_key == "pocket":
            if self.is_pocket_ready():
                try:
                    with self._tts_infer_lock:
                        return self._pocket_tts.create(
                            clean_text,
                            voice=pocket_voice,
                            clone_wav=clone_wav,
                            expressive=expressive,
                            tone=tone,
                        )
                except Exception as exc:
                    get_voice_logger().warning(
                        "Pocket TTS synthesis failed (%s); falling back to Kokoro", exc
                    )
            else:
                get_voice_logger().warning(
                    "Pocket TTS weights not downloaded; falling back to Kokoro"
                )

        kokoro = self.load_tts()
        resolved_voice, lang = resolve_kokoro_voice(
            kokoro, voice, cache=self._kokoro_voice_cache
        )
        extra_kwargs = _kokoro_pause_kwargs(kokoro, sent_pause, clause_pause)
        with self._tts_infer_lock:
            samples, sr = kokoro.create(
                clean_text,
                voice=resolved_voice,
                speed=float(eff_speed),
                lang=lang,
                **extra_kwargs,
            )
        return (samples, int(sr))

    def transcribe_audio(self, audio_np: Any, model_size: str = "small.en") -> tuple[str, float]:
        """Transcribe a 16 kHz mono float32 numpy array using faster-whisper CPU int8."""
        import numpy as np

        logger = get_voice_logger()
        if audio_np is None or len(audio_np) < 1600:
            return ("", 0.0)
        raw_audio = np.asarray(audio_np, dtype=np.float32).reshape(-1)
        dur_sec = len(raw_audio) / 16000.0
        raw_rms = float(np.sqrt(np.mean(raw_audio * raw_audio))) if raw_audio.size else 0.0
        raw_peak = float(np.max(np.abs(raw_audio))) if raw_audio.size else 0.0
        audio = normalize_audio_for_stt(raw_audio)
        t0 = time.perf_counter()
        try:
            stt = self.load_stt(model_size)
            language = "en" if model_size.endswith(".en") else None
            with self._stt_infer_lock:
                segments, _info = stt.transcribe(
                    audio,
                    beam_size=1,
                    vad_filter=True,
                    language=language,
                )
                raw_text = " ".join(
                    seg.text.strip() for seg in segments if seg.text and seg.text.strip()
                ).strip()
            text = filter_whisper_hallucination(raw_text, raw_rms, dur_sec)
            elapsed = time.perf_counter() - t0
            if raw_text and not text:
                logger.info(
                    "STT hallucination filtered: model=%s dur=%.2fs raw_rms=%.5f text=%r",
                    model_size,
                    dur_sec,
                    raw_rms,
                    raw_text,
                )
            logger.info(
                "STT done: model=%s dur=%.2fs raw_rms=%.5f raw_peak=%.5f elapsed=%.2fs chars=%d%s",
                model_size,
                dur_sec,
                raw_rms,
                raw_peak,
                elapsed,
                len(text),
                " (empty)" if not text else "",
            )
            return (text, elapsed)
        except Exception:
            logger.exception(
                "STT failed: model=%s dur=%.2fs raw_rms=%.5f raw_peak=%.5f",
                model_size,
                dur_sec,
                raw_rms,
                raw_peak,
            )
            raise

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
        last_muted_level_ts = [time.monotonic() - 0.065]

        def _callback(indata, frames, time_info, status) -> None:
            if not self._rec_active:
                return
            if self._muted:
                if on_level:
                    now = time.monotonic()
                    if (now - last_muted_level_ts[0]) >= 0.065:
                        last_muted_level_ts[0] = now
                        on_level(0.0)
                return
            frame = indata[:, 0].copy()
            self._rec_frames.append(frame)
            if on_level:
                rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                on_level(min(1.0, rms * 14.0))

        try:
            self._rec_stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=1024,
                device=device_index,
                callback=_callback,
            )
            self._rec_stream.start()
        except Exception:
            self._rec_active = False
            stream = self._rec_stream
            self._rec_stream = None
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            raise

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
        on_barge_in: Callable[[], None] | None = None,
        on_speech_cancelled: Callable[[], None] | None = None,
        smart_turn_getter: Callable[[], bool] | None = None,
        smart_turn_patience_getter: Callable[[], str] | None = None,
    ) -> None:
        """Start continuous hands-free mic monitoring with Silero VAD v6 (RMS fallback)."""
        self.stop_hands_free()
        import numpy as np
        import sounddevice as sd

        logger = get_voice_logger()
        stop_evt = threading.Event()
        self._hf_stop = stop_evt
        self._hf_active = True
        self._hf_force_send.clear()
        sr = 16000
        block = 512  # 32 ms native Silero VAD v6 frame size
        frame_dur = block / sr
        frame_q: queue.Queue[Any] = queue.Queue(maxsize=128)
        last_level_ts = [0.0]

        def _notify_cancelled() -> None:
            if on_speech_cancelled:
                try:
                    on_speech_cancelled()
                except Exception:
                    logger.exception("on_speech_cancelled callback failed")

        def _resolve_device_name() -> str:
            try:
                info = sd.query_devices(device_index, "input")
                if isinstance(info, dict):
                    return str(info.get("name", device_index))
            except Exception:
                pass
            return "System Default" if device_index is None else str(device_index)

        def _callback(indata, frames, time_info, status) -> None:
            if stop_evt.is_set():
                return
            if self._muted:
                if on_level:
                    now = time.monotonic()
                    if (now - last_level_ts[0]) >= 0.065:
                        last_level_ts[0] = now
                        on_level(0.0)
                return
            frame = indata[:, 0].copy()
            if on_level:
                now = time.monotonic()
                if (now - last_level_ts[0]) >= 0.065:
                    last_level_ts[0] = now
                    rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                    on_level(min(1.0, rms * 14.0))
            try:
                frame_q.put_nowait(frame)
            except queue.Full:
                try:
                    frame_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frame_q.put_nowait(frame)
                except queue.Full:
                    pass

        def _vad_worker() -> None:
            silero: SileroStreamVAD | None = None
            adaptive: AdaptiveVAD | None = None
            try:
                candidate = SileroStreamVAD()
                candidate.ensure_session()
                candidate.reset_states()
                silero = candidate
                self._hf_backend = "silero_v6"
            except Exception as exc:
                logger.warning("Silero VAD unavailable, falling back to AdaptiveVAD: %s", exc)
                adaptive = AdaptiveVAD(initial_noise_floor=0.002)
                self._hf_backend = "adaptive_rms"

            dev_name = _resolve_device_name()
            logger.info(
                "Hands-Free started: device=%s (%s) backend=%s threshold=%.3f silence=%.2fs",
                device_index,
                dev_name,
                self._hf_backend,
                float(threshold_getter()),
                float(silence_getter()),
            )

            speech_frames: list[Any] = []
            preroll: list[Any] = []
            barge_fallback_sec = 0.0
            st_quick_checked = False
            st_mid_checked = False
            last_err_log = 0.0

            def _reset_utterance_buffers(*, notify_if_active: bool) -> None:
                nonlocal barge_fallback_sec, speech_frames, preroll, st_quick_checked, st_mid_checked
                in_speech_now = bool(
                    silero.in_speech if silero is not None else (adaptive.in_speech if adaptive is not None else False)
                )
                had_active_utterance = in_speech_now or bool(speech_frames)
                if silero is not None:
                    silero.reset_states()
                elif adaptive is not None:
                    adaptive.reset()
                barge_fallback_sec = 0.0
                speech_frames = []
                preroll = []
                self._hf_force_send.clear()
                st_quick_checked = False
                st_mid_checked = False
                if notify_if_active and had_active_utterance:
                    _notify_cancelled()

            def _dispatch_utterance(audio: Any) -> None:
                if stop_evt.is_set() or on_utterance_audio is None:
                    return
                with self._busy_lock:
                    self._busy_gen += 1
                    dispatch_gen = self._busy_gen
                    self._hf_busy = True

                def _run_utterance() -> None:
                    try:
                        on_utterance_audio(audio)
                    finally:
                        with self._busy_lock:
                            if self._busy_gen == dispatch_gen:
                                self._hf_busy = False

                try:
                    threading.Thread(
                        target=_run_utterance,
                        daemon=True,
                    ).start()
                except Exception:
                    with self._busy_lock:
                        if self._busy_gen == dispatch_gen:
                            self._hf_busy = False
                    raise

            def _flush_utterance_on_mute() -> None:
                nonlocal barge_fallback_sec, speech_frames, preroll, st_quick_checked, st_mid_checked
                in_speech_now = bool(
                    silero.in_speech if silero is not None else (adaptive.in_speech if adaptive is not None else False)
                )
                if silero is not None:
                    silero.reset_states()
                elif adaptive is not None:
                    adaptive.reset()
                barge_fallback_sec = 0.0
                preroll = []
                self._hf_force_send.clear()
                st_quick_checked = False
                st_mid_checked = False
                if speech_frames:
                    audio = np.concatenate(speech_frames, axis=0)
                    speech_frames = []
                    if len(audio) >= int(sr * 0.25):
                        logger.info("Hands-Free mute_flush: dur=%.2fs", len(audio) / sr)
                        _dispatch_utterance(audio)
                    else:
                        _notify_cancelled()
                elif in_speech_now:
                    _notify_cancelled()

            while not stop_evt.is_set():
                try:
                    frame = frame_q.get(timeout=0.1)
                except queue.Empty:
                    if self._muted:
                        _flush_utterance_on_mute()
                    elif self._hf_busy or self._rec_active:
                        _reset_utterance_buffers(notify_if_active=True)
                    continue

                try:
                    now = time.monotonic()
                    in_speech_now = bool(
                        silero.in_speech if silero is not None else (adaptive.in_speech if adaptive is not None else False)
                    )
                    if self._muted:
                        _flush_utterance_on_mute()
                        continue
                    if self._hf_busy or self._rec_active:
                        _reset_utterance_buffers(notify_if_active=True)
                        continue
                    if not in_speech_now and now < self._cooldown_until:
                        _reset_utterance_buffers(notify_if_active=False)
                        continue

                    ai_active = self._is_generating or self._is_speaking or self._speech_session_active
                    if ai_active and not in_speech_now:
                        if not self._barge_in_enabled or now < self._barge_arm_until:
                            if silero is not None:
                                silero.reset_states()
                            elif adaptive is not None:
                                adaptive.reset()
                            barge_fallback_sec = 0.0
                            speech_frames = []
                            preroll = []
                            continue

                        preroll.append(frame)
                        if len(preroll) > 14:  # ~448 ms pre-roll to preserve opening words on barge-in
                            preroll.pop(0)
                        thresh = float(threshold_getter())
                        triggered = False
                        metric_str = ""
                        if silero is not None:
                            prob, rms = silero.score_chunk(frame)
                            if silero.check_barge_in(prob, rms, frame_dur, thresh):
                                triggered = True
                                metric_str = f"prob={prob:.3f} rms={rms:.5f} thresh={thresh:.2f}"
                        else:
                            assert adaptive is not None
                            rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                            rms_thresh = thresh
                            if thresh > 0.1:
                                frac = max(0.0, min(1.0, (thresh - 0.20) / 0.65))
                                rms_thresh = 0.002 + frac * 0.023
                            if rms >= max(rms_thresh * 2.0, 0.012):
                                barge_fallback_sec += frame_dur
                                if barge_fallback_sec >= 0.24:
                                    adaptive.in_speech = True
                                    adaptive.speech_sec = barge_fallback_sec
                                    adaptive.silence_sec = 0.0
                                    barge_fallback_sec = 0.0
                                    triggered = True
                                    metric_str = f"rms={rms:.5f} thresh={rms_thresh:.4f}"
                            else:
                                barge_fallback_sec = 0.0

                        if triggered:
                            logger.info("barge_in triggered (%s)", metric_str)
                            speech_frames = list(preroll)
                            preroll = []
                            st_quick_checked = False
                            st_mid_checked = False
                            self.stop_speaking()
                            self._is_generating = False
                            if on_barge_in:
                                try:
                                    on_barge_in()
                                except Exception:
                                    logger.exception("on_barge_in callback failed")
                        continue

                    if self._hf_force_send.is_set():
                        self._hf_force_send.clear()
                        if silero is not None:
                            silero.reset_states()
                        elif adaptive is not None:
                            adaptive.reset()
                        if speech_frames:
                            audio = np.concatenate(speech_frames, axis=0)
                            speech_frames = []
                            preroll = []
                            if len(audio) >= int(sr * 0.25):
                                logger.info("Hands-Free force_send: dur=%.2fs", len(audio) / sr)
                                _dispatch_utterance(audio)
                            else:
                                _notify_cancelled()
                        else:
                            preroll = []
                            _notify_cancelled()
                        continue

                    thresh = float(threshold_getter())
                    sil_limit = float(silence_getter())
                    smart_turn_active = (
                        smart_turn_getter is not None
                        and bool(smart_turn_getter())
                        and self._smart_turn.is_ready()
                    )
                    if smart_turn_active:
                        patience_key = str(
                            (
                                smart_turn_patience_getter()
                                if smart_turn_patience_getter is not None
                                else "balanced"
                            )
                            or "balanced"
                        ).strip().lower()
                        if patience_key not in SMART_TURN_PATIENCE_PROFILES:
                            patience_key = "balanced"
                        prof = SMART_TURN_PATIENCE_PROFILES[patience_key]
                        effective_sil_limit = max(sil_limit * prof["ceil_mult"], prof["ceil_min"])
                    else:
                        patience_key = "balanced"
                        prof = SMART_TURN_PATIENCE_PROFILES["balanced"]
                        effective_sil_limit = sil_limit
                    if silero is not None:
                        prob, rms = silero.score_chunk(frame)
                        event = silero.process_frame(prob, rms, frame_dur, thresh, effective_sil_limit)
                        metric_str = f"prob={prob:.3f} rms={rms:.5f} thresh={thresh:.2f}"
                    else:
                        assert adaptive is not None
                        rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
                        # Map probability-scale slider (0.20..0.85) to quiet-friendly RMS (0.002..0.025)
                        rms_thresh = thresh
                        if thresh > 0.1:
                            frac = max(0.0, min(1.0, (thresh - 0.20) / 0.65))
                            rms_thresh = 0.002 + frac * 0.023
                        event = adaptive.process_rms(rms, frame_dur, rms_thresh, effective_sil_limit)
                        metric_str = f"rms={rms:.5f} thresh={rms_thresh:.4f} floor={adaptive.noise_floor:.5f}"

                    if event == "speaking" and smart_turn_active:
                        cur_sil = silero.silence_sec if silero is not None else adaptive.silence_sec  # type: ignore[union-attr]
                        cur_speech = silero.speech_sec if silero is not None else adaptive.speech_sec  # type: ignore[union-attr]
                        if cur_sil == 0.0:
                            st_quick_checked = False
                            st_mid_checked = False
                        elif speech_frames and cur_speech >= 0.35:
                            quick_delay = max(prof["quick_min_sec"], sil_limit * prof["quick_ratio"])
                            mid_delay = max(sil_limit, quick_delay + 0.30)

                            def _run_smart_turn_stage(stage: str, stage_thresh: float) -> bool:
                                try:
                                    is_complete, st_prob = self._smart_turn.predict_endpoint(
                                        np.concatenate(speech_frames, axis=0),
                                        threshold=stage_thresh,
                                    )
                                    logger.info(
                                        "smart_turn %s check: patience=%s thresh=%.2f prob=%.3f sil=%.2fs complete=%s",
                                        stage,
                                        patience_key,
                                        stage_thresh,
                                        st_prob,
                                        cur_sil,
                                        is_complete,
                                    )
                                    return bool(is_complete)
                                except Exception as exc:
                                    logger.warning("smart_turn %s check failed: %s", stage, exc)
                                    return False

                            if not st_quick_checked and cur_sil >= quick_delay:
                                st_quick_checked = True
                                if _run_smart_turn_stage("quick", prof["quick_thresh"]):
                                    event = "speech_end"
                            elif not st_mid_checked and cur_sil >= mid_delay:
                                st_mid_checked = True
                                if _run_smart_turn_stage("mid", prof["mid_thresh"]):
                                    event = "speech_end"

                    if event == "none":
                        preroll.append(frame)
                        if len(preroll) > 12:  # ~384 ms pre-roll
                            preroll.pop(0)
                    elif event == "speech_start":
                        logger.info("speech_start (%s)", metric_str)
                        speech_frames = list(preroll)
                        speech_frames.append(frame)
                        preroll = []
                        st_quick_checked = False
                        st_mid_checked = False
                        if on_speech_start:
                            on_speech_start()
                    elif event == "speaking":
                        speech_frames.append(frame)
                    elif event == "speech_end":
                        if silero is not None:
                            silero.reset_utterance()
                        elif adaptive is not None:
                            adaptive.reset()
                        st_quick_checked = False
                        st_mid_checked = False
                        speech_frames.append(frame)
                        audio = np.concatenate(speech_frames, axis=0)
                        speech_frames = []
                        preroll = []
                        dur = len(audio) / sr
                        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                        logger.info("speech_end (dur=%.2fs peak=%.5f %s)", dur, peak, metric_str)
                        if len(audio) >= int(sr * 0.28):
                            _dispatch_utterance(audio)
                        else:
                            _notify_cancelled()
                except Exception:
                    now = time.monotonic()
                    if (now - last_err_log) >= 2.0:
                        last_err_log = now
                        logger.exception("Error inside hands-free VAD worker")

            logger.info("Hands-Free worker stopped")

        self._hf_thread = threading.Thread(target=_vad_worker, daemon=True, name="hands-free-vad")
        self._hf_thread.start()
        try:
            self._hf_stream = sd.InputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                blocksize=block,
                device=device_index,
                callback=_callback,
            )
            self._hf_stream.start()
        except Exception:
            self.stop_hands_free()
            raise

    def stop_hands_free(self) -> None:
        self._hf_active = False
        self._hf_stop.set()
        stream = self._hf_stream
        self._hf_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        worker = self._hf_thread
        self._hf_thread = None
        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=0.5)

    # ------------------------------------------------------------------
    # Streaming Kokoro TTS + Interruptible Playback
    # ------------------------------------------------------------------

    def _set_speaking(self, speaking: bool, session_id: int | None = None) -> None:
        cb: Callable[[bool], None] | None = None
        with self._speech_lock:
            if session_id is not None and (
                session_id != self._speech_session_id or self._speech_stop.is_set()
            ):
                return
            if self._is_speaking != speaking:
                self._is_speaking = speaking
                if speaking:
                    self._barge_arm_until = max(self._barge_arm_until, time.monotonic() + 0.35)
                cb = self._speaking_cb
        if cb:
            try:
                cb(speaking)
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
        on_sentence_event: Callable[[str, str, float], None] | None = None,
        *,
        engine: str = "kokoro",
        pocket_voice: str = "alba",
        clone_wav: str = "",
        expressive: bool = True,
    ) -> None:
        """Start background TTS synthesis + interruptible audio playback workers."""
        self.stop_speaking()
        with self._speech_lock:
            sess_stop = threading.Event()
            tts_q: queue.Queue[str | None] = queue.Queue()
            audio_q: queue.Queue[tuple[str, Any, int] | tuple[Any, int] | None] = queue.Queue()
            self._speech_stop = sess_stop
            self._tts_queue = tts_q
            self._audio_queue = audio_q
            self._speech_session_id += 1
            sid = self._speech_session_id
            self._speech_session_active = True
            self._speech_voice = voice
            self._speech_speed = float(speed)
            self._speech_out_dev = output_device_index
            self._speech_engine = (engine or "kokoro").strip().lower()
            self._speech_pocket_voice = (pocket_voice or "alba").strip() or "alba"
            self._speech_clone_wav = (clone_wav or "").strip()
            self._speech_expressive = bool(expressive)
            self._speaking_cb = on_speaking_change
            self._session_done_cb = on_session_done
            self._sentence_event_cb = on_sentence_event

            self._tts_thread = threading.Thread(
                target=self._tts_worker,
                args=(
                    sid,
                    tts_q,
                    audio_q,
                    sess_stop,
                    voice,
                    float(speed),
                    self._speech_engine,
                    self._speech_pocket_voice,
                    self._speech_clone_wav,
                    self._speech_expressive,
                ),
                daemon=True,
                name="kokoro-tts",
            )
            self._play_thread = threading.Thread(
                target=self._play_worker,
                args=(sid, audio_q, sess_stop, output_device_index, on_sentence_event),
                daemon=True,
                name="kokoro-play",
            )
            self._tts_thread.start()
            self._play_thread.start()

    def enqueue_sentence(self, sentence: str) -> None:
        with self._speech_lock:
            if self._speech_stop.is_set() or not self._speech_session_active:
                return
            tts_q = self._tts_queue
        cleaned = (sentence or "").strip()
        if cleaned:
            tts_q.put(cleaned)

    def finish_speech_session(self) -> None:
        """Signal no more sentences will be enqueued; workers drain and stop cleanly."""
        with self._speech_lock:
            tts_q = self._tts_queue
        tts_q.put(None)

    def stop_speaking(self) -> None:
        """Immediately halt TTS synthesis and cut speaker playback (<100 ms)."""
        speaking_cb: Callable[[bool], None] | None = None
        with self._speech_lock:
            self._session_done_cb = None
            self._sentence_event_cb = None
            sess_stop = self._speech_stop
            tts_q = self._tts_queue
            audio_q = self._audio_queue
            sess_stop.set()
            self._drain_queue(tts_q)
            self._drain_queue(audio_q)
            tts_q.put(None)
            audio_q.put(None)
            t_play = self._play_thread
            self._tts_thread = None
            self._play_thread = None
            self._speech_session_active = False
            self._cooldown_until = 0.0
            if self._is_speaking:
                self._is_speaking = False
                speaking_cb = self._speaking_cb
        if speaking_cb:
            try:
                speaking_cb(False)
            except Exception:
                pass
        if t_play and t_play.is_alive() and threading.current_thread() is not t_play:
            t_play.join(timeout=0.5)

    def _tts_worker(
        self,
        session_id: int,
        tts_q: queue.Queue[str | None],
        audio_q: queue.Queue[tuple[str, Any, int] | tuple[Any, int] | None],
        sess_stop: threading.Event,
        voice: str,
        speed: float,
        engine: str = "kokoro",
        pocket_voice: str = "alba",
        clone_wav: str = "",
        expressive: bool = True,
    ) -> None:
        pocket_warned = False
        try:
            while not sess_stop.is_set() and session_id == self._speech_session_id:
                try:
                    sentence = tts_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if sentence is None or sess_stop.is_set() or session_id != self._speech_session_id:
                    break
                clean_display = strip_prosody_tags(sentence).strip()
                if not clean_display:
                    continue
                try:
                    samples: Any = None
                    sr: int = 24000
                    used_pocket = False

                    if engine == "pocket":
                        if self.is_pocket_ready():
                            try:
                                import numpy as np

                                clean_text, _spd, _sp, _cp, tone = compute_prosody_params(
                                    sentence, speed, expressive=expressive
                                )
                                chunks: list[Any] = []
                                with self._tts_infer_lock:
                                    for chunk in self._pocket_tts.stream(
                                        clean_text,
                                        voice=pocket_voice,
                                        clone_wav=clone_wav,
                                        expressive=expressive,
                                        tone=tone,
                                        stop_event=sess_stop,
                                    ):
                                        if (
                                            sess_stop.is_set()
                                            or session_id != self._speech_session_id
                                        ):
                                            chunks.clear()
                                            break
                                        if chunk is not None and len(chunk) > 0:
                                            chunks.append(chunk)
                                if sess_stop.is_set() or session_id != self._speech_session_id:
                                    break
                                if chunks:
                                    samples = np.concatenate(chunks)
                                    sr = int(self._pocket_tts.sample_rate)
                                used_pocket = True
                            except Exception as exc:
                                get_voice_logger().warning(
                                    "Pocket TTS streaming failed (%s); falling back to Kokoro",
                                    exc,
                                )
                        elif not pocket_warned:
                            pocket_warned = True
                            get_voice_logger().warning(
                                "Pocket TTS weights not downloaded; falling back to Kokoro"
                            )

                    if not used_pocket:
                        if expressive:
                            samples, sr = self.synthesize_sentence(
                                sentence,
                                voice=voice,
                                speed=speed,
                            )
                        else:
                            samples, sr = self.synthesize_sentence(
                                sentence,
                                voice=voice,
                                speed=speed,
                                expressive=False,
                            )

                    if (
                        not sess_stop.is_set()
                        and session_id == self._speech_session_id
                        and samples is not None
                        and len(samples) > 0
                    ):
                        audio_q.put((clean_display, samples, sr))
                except Exception:
                    continue
        finally:
            audio_q.put(None)

    def _play_worker(
        self,
        session_id: int,
        audio_q: queue.Queue[tuple[str, Any, int] | tuple[Any, int] | None],
        sess_stop: threading.Event,
        out_dev: int | None,
        sentence_event_cb: Callable[[str, str, float], None] | None = None,
    ) -> None:
        had_audio = False

        def _emit_sentence_event(kind: str, text: str, frac: float) -> None:
            if sentence_event_cb:
                try:
                    sentence_event_cb(kind, text, frac)
                except Exception:
                    pass

        try:
            while not sess_stop.is_set() and session_id == self._speech_session_id:
                try:
                    item = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None or sess_stop.is_set() or session_id != self._speech_session_id:
                    break
                import numpy as np
                import sounddevice as sd

                if len(item) == 3:
                    sentence_text, samples, sr = item
                else:
                    sentence_text = ""
                    samples, sr = item

                audio = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
                had_audio = True
                self._set_speaking(True, session_id=session_id)
                chunk_size = max(512, int(sr * 0.08))  # ~80 ms frames for crisp interrupt
                total_samples = len(audio)
                interrupted = False
                interrupt_offset = 0
                try:
                    with sd.OutputStream(
                        samplerate=sr,
                        channels=1,
                        dtype="float32",
                        device=out_dev,
                    ) as out:
                        _emit_sentence_event("start", sentence_text, 0.0)
                        for offset in range(0, total_samples, chunk_size):
                            if sess_stop.is_set() or session_id != self._speech_session_id:
                                interrupted = True
                                interrupt_offset = offset
                                break
                            out.write(audio[offset : offset + chunk_size])
                        if not interrupted and (
                            sess_stop.is_set() or session_id != self._speech_session_id
                        ):
                            interrupted = True
                            interrupt_offset = total_samples
                except Exception:
                    continue

                if interrupted:
                    played_fraction = min(1.0, max(0.0, interrupt_offset / max(1, total_samples)))
                    _emit_sentence_event("interrupted", sentence_text, played_fraction)
                    break
                _emit_sentence_event("done", sentence_text, 1.0)
        finally:
            cb: Callable[[], None] | None = None
            speaking_cb: Callable[[bool], None] | None = None
            with self._speech_lock:
                if session_id == self._speech_session_id:
                    if had_audio and not sess_stop.is_set():
                        self._cooldown_until = time.monotonic() + 0.30
                    self._speech_session_active = False
                    if self._is_speaking:
                        self._is_speaking = False
                        speaking_cb = self._speaking_cb
                    if not sess_stop.is_set():
                        cb = self._session_done_cb
                    self._session_done_cb = None
                    self._sentence_event_cb = None
            if speaking_cb:
                try:
                    speaking_cb(False)
                except Exception:
                    pass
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
        try:
            self._pocket_tts.close()
        except Exception:
            pass
