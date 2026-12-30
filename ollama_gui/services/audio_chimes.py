"""Low-volume synthesized audio earcons for voice and brainstorm interactions."""

from __future__ import annotations

import threading
from typing import Any

_DEFAULT_SAMPLE_RATE = 24000
_MAX_PEAK_AMPLITUDE = 0.14
_chime_lock = threading.Lock()


def _hann_sine(
    freq_hz: float,
    duration_s: float,
    sample_rate: int,
    amplitude: float,
    np: Any,
) -> Any:
    """Generate a single Hann-enveloped mono float32 sine tone."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / np.float32(sample_rate)
    wave = np.sin(np.float32(2.0 * np.pi * freq_hz) * t)
    window = np.hanning(n_samples).astype(np.float32)
    return (wave * window * np.float32(amplitude)).astype(np.float32)


def generate_chime(kind: str, sample_rate: int = _DEFAULT_SAMPLE_RATE) -> Any:
    """Generate a smooth Hann-enveloped low-volume float32 mono sine earcon.

    Supported kinds:
    - ``"listen"``: soft rising 2-note chime (520 Hz -> 690 Hz, ~0.13s).
    - ``"barge_in"``: crisp low-high tap (380 Hz -> 560 Hz, ~0.10s).
    - ``"tool_start"``: muted double-pip (640 Hz, two 0.04s pips).
    - ``"tool_done"``: warm resolve 2-note chord (523 Hz + 659 Hz, ~0.16s).
    - ``"call_start"``: warm ascending 3-note connect chime (440 Hz -> 554 Hz -> 659 Hz, ~0.22s).
    - ``"call_end"``: soft descending 2-note hang-up chime (554 Hz -> 392 Hz, ~0.18s).

    Raises ``ValueError`` for unknown chime kinds. Returns ``None`` if
    ``numpy`` is unavailable in the current environment.
    """
    try:
        import numpy as np
    except ImportError:
        return None

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")

    if kind == "listen":
        note1 = _hann_sine(520.0, 0.065, sr, 0.11, np)
        note2 = _hann_sine(690.0, 0.065, sr, 0.11, np)
        audio = np.concatenate([note1, note2])
    elif kind == "barge_in":
        note1 = _hann_sine(380.0, 0.045, sr, 0.11, np)
        note2 = _hann_sine(560.0, 0.055, sr, 0.11, np)
        audio = np.concatenate([note1, note2])
    elif kind == "tool_start":
        pip = _hann_sine(640.0, 0.040, sr, 0.09, np)
        gap = np.zeros(max(1, int(round(0.025 * sr))), dtype=np.float32)
        audio = np.concatenate([pip, gap, pip])
    elif kind == "tool_done":
        root = _hann_sine(523.0, 0.160, sr, 0.06, np)
        third = _hann_sine(659.0, 0.160, sr, 0.06, np)
        audio = (root + third).astype(np.float32)
    elif kind == "call_start":
        note1 = _hann_sine(440.0, 0.070, sr, 0.10, np)
        note2 = _hann_sine(554.0, 0.070, sr, 0.11, np)
        note3 = _hann_sine(659.0, 0.080, sr, 0.12, np)
        audio = np.concatenate([note1, note2, note3])
    elif kind == "call_end":
        note1 = _hann_sine(554.0, 0.085, sr, 0.11, np)
        note2 = _hann_sine(392.0, 0.095, sr, 0.10, np)
        audio = np.concatenate([note1, note2])
    else:
        raise ValueError(f"Unknown chime kind: {kind!r}")

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > _MAX_PEAK_AMPLITUDE:
        audio = (audio * np.float32(_MAX_PEAK_AMPLITUDE / peak)).astype(np.float32)

    return audio.astype(np.float32, copy=False)


def play_chime(
    kind: str,
    output_device_index: int | None = None,
    enabled: bool = True,
) -> None:
    """Play an audio earcon asynchronously on a daemon thread.

    Returns immediately when ``enabled`` is False or if ``sounddevice`` /
    ``numpy`` are unavailable. All playback errors are suppressed silently so
    audio glitches never disrupt the UI or voice pipeline.
    """
    if not enabled:
        return

    def _worker() -> None:
        try:
            import numpy as np
            import sounddevice as sd

            audio = generate_chime(kind, sample_rate=_DEFAULT_SAMPLE_RATE)
            if audio is None:
                return
            samples = np.asarray(audio, dtype=np.float32).reshape(-1, 1)
            with _chime_lock:
                with sd.OutputStream(
                    samplerate=_DEFAULT_SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    device=output_device_index,
                ) as stream:
                    stream.write(samples)
        except Exception:
            pass

    thread = threading.Thread(target=_worker, daemon=True, name=f"chime-{kind}")
    thread.start()
