"""Kyutai Pocket TTS CPU ONNX streaming backend (zero PyTorch / zero sentencepiece).

Attribution & Licensing:
- Model architecture and weights: Kyutai Labs (`kyutai/pocket-tts`), licensed
  under Creative Commons Attribution 4.0 International (CC-BY-4.0).
- Single-file ONNX graph export, streaming cache protocol, and browser
  SentencePiece unigram specification: `thewh1teagle/pocket-tts-onnx`
  (https://github.com/thewh1teagle/pocket-tts-onnx).

All heavy ML libraries (`numpy`, `onnxruntime`) are lazily imported inside
methods so importing this module succeeds in minimal or headless environments.
Inference runs strictly on `CPUExecutionProvider` (0 MB VRAM).
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass, fields
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import threading
from typing import Any, Callable
import wave

import requests

logger = logging.getLogger("ollama_gui.brainstorm")

POCKET_MODEL_FILE = "pocket-tts-english.onnx"
POCKET_MODEL_URL = (
    "https://github.com/thewh1teagle/pocket-tts-onnx/releases/download/"
    "models-v1.0/pocket-tts-english.onnx"
)
POCKET_MODEL_FALLBACK_URL = (
    "https://huggingface.co/thewh1teagle/pocket-tts-onnx/resolve/main/"
    "pocket-tts-english.onnx"
)
POCKET_MODEL_MIN_BYTES = 100_000_000
POCKET_VOICES: tuple[str, ...] = ("alba", "cosette", "javert", "male1")
DEFAULT_VOICE_MODELS_DIR = Path.home() / ".ollama_gui" / "voice_models"

# ---------------------------------------------------------------------------
# Pure-Python SentencePiece Unigram Tokenizer (protobuf ModelProto + Viterbi)
# ---------------------------------------------------------------------------

_SP_SPACE = "\u2581"  # LOWER ONE EIGHTH BLOCK '▁'
_SP_UNK_PENALTY = 10.0

# Piece types from sentencepiece_model.proto
SP_TYPE_NORMAL = 1
SP_TYPE_UNKNOWN = 2
SP_TYPE_CONTROL = 3
SP_TYPE_USER_DEFINED = 4
SP_TYPE_UNUSED = 5
SP_TYPE_BYTE = 6


@dataclass(frozen=True)
class SentencePieceItem:
    piece: str
    score: float
    type: int = SP_TYPE_NORMAL


class _ProtoReader:
    """Minimal protobuf wire-format reader sufficient for SentencePiece ModelProto."""

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self._buf = memoryview(data)
        self._offset = 0
        self._end = len(self._buf)

    @property
    def done(self) -> bool:
        return self._offset >= self._end

    def varint(self) -> int:
        result = 0
        shift = 0
        while self._offset < self._end:
            b = self._buf[self._offset]
            self._offset += 1
            result |= (b & 0x7F) << shift
            if not (b & 0x80):
                return result
            shift += 7
            if shift > 70:
                raise ValueError("Malformed protobuf varint")
        raise ValueError("Unexpected EOF while reading protobuf varint")

    def bytes_field(self) -> bytes:
        length = self.varint()
        end = self._offset + length
        if end > self._end:
            raise ValueError("Unexpected EOF while reading protobuf length-delimited field")
        out = bytes(self._buf[self._offset : end])
        self._offset = end
        return out

    def float32(self) -> float:
        end = self._offset + 4
        if end > self._end:
            raise ValueError("Unexpected EOF while reading protobuf float32")
        val = struct.unpack_from("<f", self._buf, self._offset)[0]
        self._offset = end
        return float(val)

    def skip(self, wire_type: int) -> None:
        if wire_type == 0:
            self.varint()
        elif wire_type == 1:
            self._offset += 8
            if self._offset > self._end:
                raise ValueError("Unexpected EOF skipping 64-bit field")
        elif wire_type == 2:
            self.bytes_field()
        elif wire_type == 5:
            self._offset += 4
            if self._offset > self._end:
                raise ValueError("Unexpected EOF skipping 32-bit field")
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_sp_piece(data: bytes) -> SentencePieceItem:
    reader = _ProtoReader(data)
    piece = ""
    score = 0.0
    piece_type = SP_TYPE_NORMAL
    while not reader.done:
        tag = reader.varint()
        field = tag >> 3
        wire = tag & 7
        if field == 1 and wire == 2:
            piece = reader.bytes_field().decode("utf-8", errors="replace")
        elif field == 2 and wire == 5:
            score = reader.float32()
        elif field == 3 and wire == 0:
            piece_type = reader.varint()
        else:
            reader.skip(wire)
    return SentencePieceItem(piece=piece, score=score, type=piece_type)


def _parse_sp_normalizer(data: bytes) -> bool:
    reader = _ProtoReader(data)
    add_dummy_prefix = True
    while not reader.done:
        tag = reader.varint()
        field = tag >> 3
        wire = tag & 7
        if field == 3 and wire == 0:
            add_dummy_prefix = reader.varint() != 0
        else:
            reader.skip(wire)
    return add_dummy_prefix


def _parse_sp_model(data: bytes) -> tuple[list[SentencePieceItem], bool]:
    reader = _ProtoReader(data)
    pieces: list[SentencePieceItem] = []
    add_dummy_prefix = True
    while not reader.done:
        tag = reader.varint()
        field = tag >> 3
        wire = tag & 7
        if field == 1 and wire == 2:
            pieces.append(_parse_sp_piece(reader.bytes_field()))
        elif field == 4 and wire == 2:
            add_dummy_prefix = _parse_sp_normalizer(reader.bytes_field())
        else:
            reader.skip(wire)
    return (pieces, add_dummy_prefix)


class SentencePieceTokenizer:
    """Pure-Python SentencePiece Unigram tokenizer matching Pocket TTS ONNX."""

    def __init__(self, model_proto: bytes) -> None:
        self.pieces, self.add_dummy_prefix = _parse_sp_model(model_proto)
        self.unk_id: int = 0
        self._ids: dict[str, int] = {}
        self._byte_ids: dict[int, int] = {}

        min_score = math.inf
        longest = 1
        for idx, item in enumerate(self.pieces):
            if item.type in (SP_TYPE_NORMAL, SP_TYPE_USER_DEFINED):
                self._ids[item.piece] = idx
                if len(item.piece) > longest:
                    longest = len(item.piece)
                if item.score < min_score:
                    min_score = item.score
            elif item.type == SP_TYPE_BYTE:
                if len(item.piece) >= 5 and item.piece.startswith("<0x") and item.piece.endswith(">"):
                    try:
                        byte_val = int(item.piece[3:5], 16)
                        self._byte_ids[byte_val] = idx
                    except ValueError:
                        pass
            elif item.type == SP_TYPE_UNKNOWN:
                self.unk_id = idx
                self._ids.pop(item.piece, None)

        self._max_piece_length = longest
        self._unk_score = (min_score if math.isfinite(min_score) else 0.0) - _SP_UNK_PENALTY

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def piece_to_id(self, piece: str) -> int:
        return self._ids.get(piece, self.unk_id)

    def encode(self, text: str, out_type: Any = int) -> list[int]:
        """Encode *text* to Unigram token IDs via Viterbi DP with byte fallback."""
        if not text:
            return []
        normalized = text.replace(" ", _SP_SPACE)
        if self.add_dummy_prefix:
            normalized = _SP_SPACE + normalized

        n = len(normalized)
        neg_inf = -math.inf
        best = [neg_inf] * (n + 1)
        back = [-1] * (n + 1)
        best[0] = 0.0

        ids = self._ids
        pieces = self.pieces
        max_len = self._max_piece_length
        unk_score = self._unk_score

        for end in range(1, n + 1):
            earliest = max(0, end - max_len)
            best_end = neg_inf
            best_start = -1
            for start in range(earliest, end):
                prev = best[start]
                if prev == neg_inf:
                    continue
                tok_id = ids.get(normalized[start:end])
                if tok_id is None:
                    continue
                score = prev + pieces[tok_id].score
                if score > best_end:
                    best_end = score
                    best_start = start
            if best_start == -1:
                start = end - 1
                if best[start] != neg_inf:
                    best_end = best[start] + unk_score
                    best_start = start
            best[end] = best_end
            back[end] = best_start

        spans: list[tuple[int, int]] = []
        end = n
        while end > 0:
            start = back[end]
            if start < 0:
                break
            spans.append((start, end))
            end = start
        spans.reverse()

        out: list[int] = []
        for start, end in spans:
            sub = normalized[start:end]
            tok_id = ids.get(sub)
            if tok_id is not None:
                out.append(tok_id)
                continue
            raw_bytes = sub.encode("utf-8")
            if self._byte_ids and all(b in self._byte_ids for b in raw_bytes):
                for b in raw_bytes:
                    out.append(self._byte_ids[b])
            else:
                out.append(self.unk_id)
        return out

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back to text, assembling UTF-8 byte-fallback runs."""
        parts: list[str] = []
        pending_bytes = bytearray()

        def _flush_bytes() -> None:
            if pending_bytes:
                parts.append(pending_bytes.decode("utf-8", errors="replace"))
                pending_bytes.clear()

        n_pieces = len(self.pieces)
        for tid in token_ids:
            if not (0 <= tid < n_pieces):
                continue
            item = self.pieces[tid]
            if item.type == SP_TYPE_BYTE:
                if len(item.piece) >= 5 and item.piece.startswith("<0x"):
                    try:
                        pending_bytes.append(int(item.piece[3:5], 16))
                        continue
                    except ValueError:
                        pass
            _flush_bytes()
            if item.type in (SP_TYPE_NORMAL, SP_TYPE_USER_DEFINED):
                parts.append(item.piece)
        _flush_bytes()
        text = "".join(parts).replace(_SP_SPACE, " ")
        if self.add_dummy_prefix and text.startswith(" "):
            text = text[1:]
        return text


# ---------------------------------------------------------------------------
# Text preparation & chunking (matching pocket_tts_onnx.text)
# ---------------------------------------------------------------------------

_PARAGRAPH_RE = re.compile(
    r"([^\s\"'\u201d\u2019)\]])([\"'\u201d\u2019)\]]*)[ \t]*\n[ \t]*\n\s*"
)


def break_paragraphs(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        last, closers = match.group(1), match.group(2)
        return f"{last}{closers}. " if last.isalnum() else f"{last}{closers} "

    return _PARAGRAPH_RE.sub(_repl, text)


def prepare_text_prompt(
    text: str,
    pad_with_spaces_for_short_inputs: bool,
    remove_semicolons: bool,
) -> tuple[str, int]:
    """Normalize a text chunk and estimate trailing frames past EOS."""
    cleaned = break_paragraphs(text.strip())
    if not cleaned:
        raise ValueError("Text prompt cannot be empty")
    cleaned = cleaned.replace("\n", " ").replace("\r", " ")
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    if remove_semicolons:
        cleaned = cleaned.replace(";", ",")
    frames_after_eos_guess = 3 if len(cleaned.split()) <= 4 else 1

    if not cleaned[0].isupper():
        cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned[-1].isalnum():
        cleaned = cleaned + "."
    if pad_with_spaces_for_short_inputs and len(cleaned.split()) < 5:
        cleaned = " " * 8 + cleaned
    return (cleaned, frames_after_eos_guess)


def _is_decimal_period_boundary(
    tokens: list[int],
    start: int,
    sp: SentencePieceTokenizer,
) -> bool:
    prefix = sp.decode(tokens[:start])
    suffix = sp.decode(tokens[start:])
    return (
        len(prefix) >= 2
        and prefix[-1] == "."
        and prefix[-2].isdigit()
        and bool(suffix)
        and suffix[0].isdigit()
    )


def _boundary_indices(
    tokens: list[int],
    boundary_tokens: list[int],
    sp: SentencePieceTokenizer | None = None,
    skip_decimal_periods: bool = False,
) -> list[int]:
    boundary_set = set(boundary_tokens)
    indices = [0]
    previous_was_boundary = False
    for idx, tok in enumerate(tokens):
        if tok in boundary_set:
            previous_was_boundary = True
            continue
        if previous_was_boundary:
            if (
                skip_decimal_periods
                and sp is not None
                and _is_decimal_period_boundary(tokens, idx, sp)
            ):
                previous_was_boundary = False
                continue
            indices.append(idx)
        previous_was_boundary = False
    indices.append(len(tokens))
    return indices


def _segments(
    tokens: list[int],
    boundaries: list[int],
    sp: SentencePieceTokenizer,
) -> list[tuple[int, str]]:
    return [
        (end - start, sp.decode(tokens[start:end]))
        for start, end in zip(boundaries, boundaries[1:])
    ]


def split_into_best_sentences(
    sp: SentencePieceTokenizer,
    text: str,
    max_tokens: int,
    pad_with_spaces_for_short_inputs: bool,
    remove_semicolons: bool,
) -> list[str]:
    prepared, _ = prepare_text_prompt(text, pad_with_spaces_for_short_inputs, remove_semicolons)
    tokens = sp.encode(prepared.strip())

    sent_enc = sp.encode(".!...?")
    sentence_ends = sent_enc[1:] if len(sent_enc) > 1 else sent_enc
    boundaries = _boundary_indices(tokens, sentence_ends, sp, skip_decimal_periods=True)
    sentences = _segments(tokens, boundaries, sp)

    fb_enc = sp.encode(",;:")
    fallback = fb_enc[1:] if len(fb_enc) > 1 else fb_enc
    refined: list[tuple[int, str]] = []
    for count, sentence in sentences:
        if count <= max_tokens:
            refined.append((count, sentence))
            continue
        sub_tokens = sp.encode(sentence.strip())
        sub = _segments(sub_tokens, _boundary_indices(sub_tokens, fallback), sp)
        refined.extend(sub if len(sub) > 1 else [(count, sentence)])

    chunks: list[str] = []
    current = ""
    current_count = 0
    for count, sentence in refined:
        if not current:
            current, current_count = sentence, count
        elif current_count + count > max_tokens:
            chunks.append(current.strip())
            current, current_count = sentence, count
        else:
            current += " " + sentence
            current_count += count
    if current:
        chunks.append(current.strip())
    return chunks


# ---------------------------------------------------------------------------
# Pure stdlib + numpy WAV reader & linear resampler (no scipy/soundfile)
# ---------------------------------------------------------------------------


def _read_ieee_float_wav(path: Path) -> tuple[Any, int]:
    """Read a 32-bit IEEE float WAV (format tag 3) using stdlib struct + numpy."""
    import numpy as np

    raw = path.read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")

    pos = 12
    fmt_tag = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_bytes: bytes | None = None

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = chunk_start + chunk_size
        if chunk_end > len(raw):
            chunk_end = len(raw)
        if chunk_id == b"fmt " and chunk_size >= 16:
            fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", raw, chunk_start)
            )
            if fmt_tag == 0xFFFE and chunk_size >= 40:
                # WAVE_FORMAT_EXTENSIBLE subformat GUID first 2 bytes
                sub_fmt = struct.unpack_from("<H", raw, chunk_start + 24)[0]
                fmt_tag = sub_fmt
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
        pos = chunk_start + chunk_size + (chunk_size & 1)

    if data_bytes is None or channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Incomplete WAV headers in {path}")
    if fmt_tag == 3 and bits_per_sample == 32:
        samples = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32, copy=False)
    elif fmt_tag == 1:
        samples = _decode_pcm_bytes(data_bytes, bits_per_sample // 8)
    else:
        raise ValueError(
            f"Unsupported WAV format tag={fmt_tag} bits={bits_per_sample} in {path}"
        )

    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    return (np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate))


def _decode_pcm_bytes(raw: bytes, sampwidth: int) -> Any:
    """Decode little-endian 8/16/24/32-bit PCM bytes to float32 in [-1.0, 1.0]."""
    import numpy as np

    if sampwidth == 1:
        # 8-bit WAV PCM is unsigned [0..255]
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (arr - 128.0) / 128.0
    if sampwidth == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sampwidth == 3:
        n_samples = len(raw) // 3
        if n_samples == 0:
            return np.zeros(0, dtype=np.float32)
        b = np.frombuffer(raw[: n_samples * 3], dtype=np.uint8).reshape(n_samples, 3)
        # Sign-extend 24-bit signed little-endian to int32
        i32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
        return i32.astype(np.float32) / 8388608.0
    if sampwidth == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"Unsupported PCM sample width: {sampwidth} bytes")


def read_wav_audio(path: str | Path) -> tuple[Any, int]:
    """Read a WAV file (8/16/24/32-bit PCM or 32-bit IEEE float) to mono float32."""
    import numpy as np

    wav_path = Path(path)
    try:
        with wave.open(str(wav_path), "rb") as handle:
            channels = handle.getnchannels()
            sampwidth = handle.getsampwidth()
            sample_rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
        samples = _decode_pcm_bytes(raw, sampwidth)
        if channels > 1:
            usable = (len(samples) // channels) * channels
            samples = samples[:usable].reshape(-1, channels).mean(axis=1)
        return (np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate))
    except wave.Error:
        return _read_ieee_float_wav(wav_path)


def resample_audio(samples: Any, from_rate: int, to_rate: int) -> Any:
    """Resample 1-D float32 audio using pure-NumPy linear interpolation."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if from_rate == to_rate or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    target_len = max(1, int(round(arr.size * (float(to_rate) / float(from_rate)))))
    if arr.size == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float32)
    old_x = np.linspace(0.0, float(arr.size - 1), num=arr.size, dtype=np.float64)
    new_x = np.linspace(0.0, float(arr.size - 1), num=target_len, dtype=np.float64)
    resampled = np.interp(new_x, old_x, arr.astype(np.float64, copy=False))
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pad_to_frames(samples: Any, frame_size: int) -> Any:
    """Zero-pad *samples* so its length is a multiple of *frame_size*."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    remainder = len(arr) % int(frame_size)
    if remainder:
        arr = np.pad(arr, (0, int(frame_size) - remainder))
    return np.ascontiguousarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# ONNX streaming configuration & KV cache
# ---------------------------------------------------------------------------


@dataclass
class _PocketConfig:
    sample_rate: int
    frame_size: int
    frame_rate: float
    latent_dim: int
    model_dim: int
    flow_layers: int
    flow_heads: int
    flow_head_dim: int
    mimi_layers: int
    mimi_heads: int
    mimi_head_dim: int
    mimi_kv_len: int
    mimi_steps_per_latent: int
    conv_state_size: int
    sampler_decode_steps: int
    temperature: float
    noise_clamp: float | None
    eos_threshold: float
    max_tokens_per_chunk: int
    pad_with_spaces_for_short_inputs: bool
    remove_semicolons: bool
    frames_after_eos: int | None
    tokens_per_second_estimate: float
    gen_seconds_padding: float
    language: str | None
    voices: dict[str, Any]
    voice_languages: dict[str, Any] | None = None
    lora: dict[str, Any] | None = None
    max_decode_steps: int = 1
    quantized: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _PocketConfig:
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


class _KVCache:
    """Grow-once numpy ring/tail buffer handed to the ONNX graph as KV history."""

    def __init__(self, shape: tuple[int, ...], capacity: int) -> None:
        import numpy as np

        self.buffer = np.zeros((capacity, *shape), dtype=np.float32)
        self.shape = shape
        self.length = 0

    def reserve(self, extra: int) -> None:
        import numpy as np

        needed = self.length + extra
        if needed > len(self.buffer):
            grown = np.zeros(
                (max(needed, 2 * len(self.buffer)), *self.shape), dtype=np.float32
            )
            grown[: self.length] = self.buffer[: self.length]
            self.buffer = grown

    def append(self, values: Any) -> None:
        self.reserve(len(values))
        self.buffer[self.length : self.length + len(values)] = values
        self.length += len(values)

    def window(self, size: int | None = None) -> Any:
        import numpy as np

        if size is None:
            return self.buffer[: self.length]
        start = self.length - size
        if start >= 0:
            return self.buffer[start : self.length]
        padded = np.zeros((size, *self.shape), dtype=np.float32)
        if self.length:
            padded[size - self.length :] = self.buffer[: self.length]
        return padded

    def truncate(self, length: int) -> None:
        self.length = length


# ---------------------------------------------------------------------------
# Expressive temperature modulation
# ---------------------------------------------------------------------------

_TONE_TEMP_DELTAS: dict[str, float] = {
    "excited": 0.08,
    "curious": 0.05,
    "warm": 0.02,
    "thoughtful": -0.04,
    "calm": -0.08,
}


def compute_pocket_temperature(
    base_temp: float,
    tone: str | None = None,
    expressive: bool = True,
) -> float:
    """Subtly modulate Pocket TTS sampling temperature for expressive tone cues."""
    base = float(base_temp)
    if not expressive or not tone:
        return max(0.45, min(0.95, base))
    delta = _TONE_TEMP_DELTAS.get(tone.lower().strip(), 0.0)
    return max(0.45, min(0.95, base + delta))


# ---------------------------------------------------------------------------
# PocketTTSEngine
# ---------------------------------------------------------------------------


class PocketTTSEngine:
    """Thread-safe CPU-only Kyutai Pocket TTS ONNX streaming engine."""

    _download_lock = threading.Lock()

    def __init__(
        self,
        model_path: Path | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.model_path: Path = (
            Path(model_path)
            if model_path is not None
            else (DEFAULT_VOICE_MODELS_DIR / POCKET_MODEL_FILE)
        )
        self.num_threads: int = (
            int(num_threads) if num_threads is not None else min(os.cpu_count() or 4, 4)
        )
        self._lock = threading.Lock()
        self._session: Any = None
        self._encoder: Any = None
        self._encoder_blob: str | None = None
        self._session_options: Any = None
        self._output_names: list[str] = []
        self._input_names: set[str] = set()
        self._config: _PocketConfig | None = None
        self._voice_blobs: dict[str, str] = {}
        self._tokenizer: SentencePieceTokenizer | None = None
        self._voice_cache: dict[tuple[str, float], tuple[Any, int]] = {}
        self._clone_cache: dict[tuple[str, int, int], Any] = {}

    @property
    def sample_rate(self) -> int:
        return self._config.sample_rate if self._config is not None else 24000

    def is_ready(self) -> bool:
        """Return True if the session is loaded or the ONNX model exists on disk."""
        if self._session is not None:
            return True
        try:
            return (
                self.model_path.exists()
                and self.model_path.stat().st_size > POCKET_MODEL_MIN_BYTES
            )
        except OSError:
            return False

    def download_model(
        self,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> Path:
        """Atomically download `pocket-tts-english.onnx` with mirror fallback."""
        with self._download_lock:
            if (
                self.model_path.exists()
                and self.model_path.stat().st_size > POCKET_MODEL_MIN_BYTES
            ):
                if progress_cb:
                    sz = self.model_path.stat().st_size
                    progress_cb(self.model_path.name, sz, sz)
                return self.model_path

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            part = self.model_path.with_suffix(self.model_path.suffix + ".part")
            urls = (POCKET_MODEL_URL, POCKET_MODEL_FALLBACK_URL)
            last_err: Exception | None = None

            for idx, url in enumerate(urls):
                try:
                    with requests.get(url, stream=True, timeout=(10, 60)) as resp:
                        resp.raise_for_status()
                        raw_len = resp.headers.get("Content-Length")
                        try:
                            total = int(raw_len) if raw_len is not None else 0
                        except (TypeError, ValueError):
                            total = 0
                        if total < 0:
                            total = 0
                        downloaded = 0
                        with open(part, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=1024 * 256):
                                if not chunk:
                                    continue
                                f.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb:
                                    progress_cb(self.model_path.name, downloaded, total)
                    if total > 0 and downloaded != total:
                        raise RuntimeError(
                            f"Incomplete download for {self.model_path.name}: "
                            f"got {downloaded} of {total} bytes"
                        )
                    part.replace(self.model_path)
                    return self.model_path
                except Exception as exc:
                    last_err = exc
                    if part.exists():
                        try:
                            part.unlink()
                        except OSError:
                            pass
                    if idx + 1 < len(urls):
                        logger.warning(
                            "Pocket TTS download failed from %s (%s); trying fallback mirror",
                            url,
                            exc,
                        )
            assert last_err is not None
            raise last_err

    def ensure_session(self) -> Any:
        """Lazily load the Pocket TTS ONNX session strictly on CPUExecutionProvider."""
        with self._lock:
            if self._session is not None:
                return self._session
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Pocket TTS model not downloaded yet: {self.model_path}"
                )
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.num_threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(self.model_path),
                options,
                providers=["CPUExecutionProvider"],
            )
            metadata = session.get_modelmeta().custom_metadata_map
            config = _PocketConfig.from_dict(json.loads(metadata["pocket_tts_config"]))
            voice_blobs = {
                key.removeprefix("pocket_tts_voice/"): value
                for key, value in metadata.items()
                if key.startswith("pocket_tts_voice/")
            }
            tokenizer = SentencePieceTokenizer(
                base64.b64decode(metadata["pocket_tts_tokenizer"])
            )

            self._session_options = options
            self._output_names = [o.name for o in session.get_outputs()]
            self._input_names = {i.name for i in session.get_inputs()}
            self._config = config
            self._voice_blobs = voice_blobs
            self._tokenizer = tokenizer
            self._encoder_blob = metadata.get("pocket_tts_encoder")
            self._encoder = None
            self._voice_cache.clear()
            self._clone_cache.clear()
            self._session = session
            return self._session

    def close(self) -> None:
        """Release ONNX sessions and voice caches safely."""
        with self._lock:
            self._session = None
            self._encoder = None
            self._voice_cache.clear()
            self._clone_cache.clear()

    def voices(self) -> list[str]:
        """Return available built-in voice names."""
        if self._voice_blobs:
            return sorted(self._voice_blobs)
        return list(POCKET_VOICES)

    def voice_conditioning(self, voice: str | Any) -> Any:
        """Return voice conditioning tensor of shape ``[1, T, model_dim]``."""
        import numpy as np

        self.ensure_session()
        assert self._config is not None
        if isinstance(voice, np.ndarray):
            arr = voice
        else:
            name = (voice or "alba").strip() or "alba"
            if name not in self._voice_blobs:
                fallback = "alba" if "alba" in self._voice_blobs else next(iter(self._voice_blobs))
                logger.warning("Unknown Pocket TTS voice %r; falling back to %r", name, fallback)
                name = fallback
            shape = self._config.voices[name]
            arr = np.frombuffer(
                base64.b64decode(self._voice_blobs[name]), dtype=np.float16
            ).reshape(shape)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr[None] if arr.ndim == 2 else arr

    def clone_voice(self, wav_path: str | Path, max_seconds: float = 20.0) -> Any:
        """Encode a 5-20s reference WAV file into cached conditioning tensor."""
        import onnxruntime as ort

        self.ensure_session()
        assert self._config is not None
        if self._encoder_blob is None:
            raise RuntimeError(
                f"{self.model_path.name} carries no embedded voice encoder for cloning."
            )
        resolved = Path(wav_path).resolve()
        st = resolved.stat()
        cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
        cached = self._clone_cache.get(cache_key)
        if cached is not None:
            return cached

        samples, rate = read_wav_audio(resolved)
        samples = resample_audio(samples, rate, self._config.sample_rate)
        limit = int(max_seconds * self._config.sample_rate)
        if len(samples) > limit:
            samples = samples[:limit]
        samples = pad_to_frames(samples, self._config.frame_size)

        if self._encoder is None:
            self._encoder = ort.InferenceSession(
                base64.b64decode(self._encoder_blob),
                self._session_options,
                providers=["CPUExecutionProvider"],
            )
        (cond,) = self._encoder.run(None, {"audio": samples[None, None]})
        self._clone_cache[cache_key] = cond
        return cond

    def stream(
        self,
        text: str,
        voice: str | Any = "alba",
        *,
        clone_wav: str = "",
        temperature: float | None = None,
        expressive: bool = True,
        tone: str | None = None,
        stop_event: threading.Event | None = None,
        seed: int | None = None,
    ) -> Iterator[Any]:
        """Yield 80 ms mono float32 audio frames as they are decoded on CPU."""
        import numpy as np

        self.ensure_session()
        assert self._config is not None
        assert self._tokenizer is not None
        config = self._config
        tokenizer = self._tokenizer

        if not (text or "").strip():
            return

        gate_text = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        gate_latent = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        eff_temp = (
            float(temperature)
            if temperature is not None
            else compute_pocket_temperature(config.temperature, tone=tone, expressive=expressive)
        )
        steps = float(config.sampler_decode_steps)
        rng = np.random.default_rng(seed)

        effective_voice: str | Any = voice
        wav_clean = (clone_wav or "").strip()
        if wav_clean:
            try:
                effective_voice = self.clone_voice(wav_clean)
            except Exception as exc:
                logger.warning(
                    "Pocket TTS voice clone failed for %r (%s); falling back to %r",
                    wav_clean,
                    exc,
                    voice,
                )
                effective_voice = voice

        flow_kv, voice_length = self._prefilled_voice(effective_voice, 0.0)
        chunks = split_into_best_sentences(
            tokenizer,
            text,
            config.max_tokens_per_chunk,
            config.pad_with_spaces_for_short_inputs,
            config.remove_semicolons,
        )

        for chunk in chunks:
            if stop_event is not None and stop_event.is_set():
                return
            prompt, guess = prepare_text_prompt(
                chunk,
                config.pad_with_spaces_for_short_inputs,
                config.remove_semicolons,
            )
            frames_after_eos = (
                config.frames_after_eos if config.frames_after_eos is not None else (guess + 2)
            )
            tokens = np.asarray([tokenizer.encode(prompt)], dtype=np.int64)
            max_frames = self._max_frames(tokens.shape[1])

            flow_kv.truncate(voice_length)
            flow_kv.reserve(tokens.shape[1] + max_frames)
            mimi_kv = _KVCache(
                (config.mimi_layers, 2, 1, config.mimi_heads, config.mimi_head_dim),
                config.mimi_kv_len + max_frames * config.mimi_steps_per_latent,
            )
            mimi_conv = np.zeros(config.conv_state_size, dtype=np.float32)
            mimi_offset = np.zeros((), dtype=np.int64)

            outputs = self._run(
                tokens=tokens,
                gates=gate_text,
                seq=tokens.shape[1],
                noise=np.zeros((1, config.latent_dim), dtype=np.float32),
                flow_kv=flow_kv,
                mimi_kv=mimi_kv,
                mimi_offset=mimi_offset,
                mimi_conv=mimi_conv,
                decode_steps=steps,
                lora=0.0,
            )
            flow_kv.append(outputs["flow_kv_new"])

            latent = np.zeros((1, 1, config.latent_dim), dtype=np.float32)
            is_bos = np.ones((1, 1, 1), dtype=np.float32)
            eos_frame: int | None = None
            for frame in range(max_frames):
                if stop_event is not None and stop_event.is_set():
                    return
                noise = self._noise(rng, eff_temp)
                outputs = self._run(
                    latent=latent,
                    is_bos=is_bos,
                    gates=gate_latent,
                    seq=1,
                    noise=noise,
                    flow_kv=flow_kv,
                    mimi_kv=mimi_kv,
                    mimi_offset=mimi_offset,
                    mimi_conv=mimi_conv,
                    decode_steps=steps,
                    lora=0.0,
                )
                flow_kv.append(outputs["flow_kv_new"])
                mimi_kv.append(outputs["mimi_kv_new"])
                mimi_conv = outputs["mimi_conv_out"]
                mimi_offset = outputs["mimi_offset_out"]
                latent = outputs["next_latent"]
                is_bos = np.zeros((1, 1, 1), dtype=np.float32)

                if eos_frame is None and outputs["eos_logit"].item() > config.eos_threshold:
                    eos_frame = frame
                if eos_frame is not None and frame >= eos_frame + frames_after_eos:
                    break
                yield np.ascontiguousarray(outputs["audio"][0, 0], dtype=np.float32)

    def create(
        self,
        text: str,
        voice: str | Any = "alba",
        *,
        clone_wav: str = "",
        temperature: float | None = None,
        expressive: bool = True,
        tone: str | None = None,
        stop_event: threading.Event | None = None,
        seed: int | None = None,
    ) -> tuple[Any, int]:
        """Synthesize *text* and return ``(samples, sample_rate)``."""
        import numpy as np

        chunks = list(
            self.stream(
                text,
                voice=voice,
                clone_wav=clone_wav,
                temperature=temperature,
                expressive=expressive,
                tone=tone,
                stop_event=stop_event,
                seed=seed,
            )
        )
        if not chunks:
            return (np.zeros(0, dtype=np.float32), self.sample_rate)
        return (np.concatenate(chunks), self.sample_rate)

    # ------------------------------------------------------------------ internals

    def _noise(self, rng: Any, temperature: float) -> Any:
        import numpy as np

        assert self._config is not None
        std = math.sqrt(max(1e-6, temperature))
        noise = rng.standard_normal((1, self._config.latent_dim)) * std
        if self._config.noise_clamp is not None:
            clamp = self._config.noise_clamp
            while True:
                outside = np.abs(noise) > clamp
                if not outside.any():
                    break
                noise[outside] = rng.standard_normal(int(outside.sum())) * std
        return noise.astype(np.float32)

    def _max_frames(self, token_count: int) -> int:
        assert self._config is not None
        seconds = (
            token_count / self._config.tokens_per_second_estimate
            + self._config.gen_seconds_padding
        )
        return math.ceil(seconds * self._config.frame_rate)

    def _empty_flow_cache(self, capacity: int) -> _KVCache:
        assert self._config is not None
        c = self._config
        return _KVCache((c.flow_layers, 2, 1, c.flow_heads, c.flow_head_dim), capacity)

    def _prefilled_voice(self, voice: str | Any, gate: float) -> tuple[_KVCache, int]:
        import numpy as np

        assert self._config is not None
        if voice is None:
            return (self._empty_flow_cache(256), 0)
        key = (voice, gate) if isinstance(voice, str) else None
        if key is not None and key in self._voice_cache:
            values, length = self._voice_cache[key]
        else:
            cond = self.voice_conditioning(voice)
            cache = self._empty_flow_cache(cond.shape[1] + 1)
            gate_cond = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            outputs = self._run(
                cond=cond,
                gates=gate_cond,
                seq=cond.shape[1],
                noise=np.zeros((1, self._config.latent_dim), dtype=np.float32),
                flow_kv=cache,
                mimi_kv=_KVCache(
                    (
                        self._config.mimi_layers,
                        2,
                        1,
                        self._config.mimi_heads,
                        self._config.mimi_head_dim,
                    ),
                    self._config.mimi_kv_len,
                ),
                mimi_offset=np.zeros((), dtype=np.int64),
                mimi_conv=np.zeros(self._config.conv_state_size, dtype=np.float32),
                lora=gate,
            )
            values, length = outputs["flow_kv_new"], cond.shape[1]
            if key is not None:
                self._voice_cache[key] = (values, length)
        cache = self._empty_flow_cache(length + 256)
        cache.append(values)
        return (cache, length)

    def _run(
        self,
        *,
        gates: Any,
        seq: int,
        noise: Any,
        flow_kv: _KVCache,
        mimi_kv: _KVCache,
        mimi_offset: Any,
        mimi_conv: Any,
        tokens: Any = None,
        latent: Any = None,
        is_bos: Any = None,
        cond: Any = None,
        decode_steps: float = 1.0,
        lora: float = 0.0,
    ) -> dict[str, Any]:
        import numpy as np

        assert self._config is not None
        assert self._session is not None
        c = self._config
        feeds = {
            "tokens": tokens if tokens is not None else np.zeros((1, seq), dtype=np.int64),
            "latent": (
                latent
                if latent is not None
                else np.zeros((1, seq, c.latent_dim), dtype=np.float32)
            ),
            "is_bos": (
                is_bos
                if is_bos is not None
                else np.zeros((1, seq, 1), dtype=np.float32)
            ),
            "cond": (
                cond
                if cond is not None
                else np.zeros((1, seq, c.model_dim), dtype=np.float32)
            ),
            "gates": gates,
            "noise": noise,
            "flow_kv": flow_kv.window(),
            "flow_offset": np.asarray(flow_kv.length, dtype=np.int64),
            "mimi_kv": mimi_kv.window(c.mimi_kv_len),
            "mimi_offset": mimi_offset,
            "mimi_conv": mimi_conv,
            "decode_steps": np.asarray(decode_steps, dtype=np.float32),
            "lora": np.asarray(lora, dtype=np.float32),
        }
        feeds = {name: val for name, val in feeds.items() if name in self._input_names}
        return dict(zip(self._output_names, self._session.run(None, feeds)))
