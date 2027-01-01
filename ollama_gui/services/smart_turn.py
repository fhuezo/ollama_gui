"""Smart Turn v3.2 CPU ONNX intonation-aware end-of-turn detector.

Implements a BSD-2-Clause compatible pure-NumPy Whisper log-mel feature extractor
and an ``onnxruntime`` CPU inference wrapper matching Pipecat's
``LocalSmartTurnAnalyzerV3``. Heavy ML dependencies (``numpy``, ``onnxruntime``)
are imported lazily so importing this module succeeds in minimal environments.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import requests

SMART_TURN_MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
SMART_TURN_MODEL_URL = (
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
)
SMART_TURN_SAMPLE_RATE = 16000
SMART_TURN_CHUNK_SECONDS = 8
SMART_TURN_THRESHOLD = 0.50
DEFAULT_VOICE_MODELS_DIR = Path.home() / ".ollama_gui" / "voice_models"

_N_FFT = 400
_HOP_LENGTH = 160
_N_MELS = 80
_N_FRAMES = 800

_CACHE_LOCK = threading.Lock()
_MEL_FILTERBANK: Any = None
_HANN_WINDOW: Any = None


def _hz_to_mel_slaney(freq: Any) -> Any:
    import numpy as np

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq_arr = np.asarray(freq, dtype=np.float64)
    return np.where(
        freq_arr < min_log_hertz,
        freq_arr / (200.0 / 3.0),
        min_log_mel + np.log(np.maximum(freq_arr, min_log_hertz) / min_log_hertz) / logstep,
    )


def _mel_to_hz_slaney(mel: Any) -> Any:
    import numpy as np

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    mel_arr = np.asarray(mel, dtype=np.float64)
    return np.where(
        mel_arr < min_log_mel,
        (200.0 / 3.0) * mel_arr,
        min_log_hertz * np.exp(logstep * (mel_arr - min_log_mel)),
    )


def _build_slaney_mel_filterbank(
    sample_rate: int = SMART_TURN_SAMPLE_RATE,
    n_fft: int = _N_FFT,
    n_mels: int = _N_MELS,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> Any:
    """Construct a Slaney-normalized triangular mel filterbank of shape ``(n_mels, n_fft // 2 + 1)``."""
    import numpy as np

    if f_max is None:
        f_max = sample_rate / 2.0

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    mel_min = float(_hz_to_mel_slaney(f_min))
    mel_max = float(_hz_to_mel_slaney(f_max))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz_slaney(mel_pts)

    f_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    mel_filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters.T.astype(np.float32, copy=False)


def _get_mel_and_window() -> tuple[Any, Any]:
    """Lazily compute and cache the 80-mel filterbank and periodic Hann window."""
    global _MEL_FILTERBANK, _HANN_WINDOW
    with _CACHE_LOCK:
        if _MEL_FILTERBANK is None or _HANN_WINDOW is None:
            import numpy as np

            _MEL_FILTERBANK = _build_slaney_mel_filterbank(
                sample_rate=SMART_TURN_SAMPLE_RATE,
                n_fft=_N_FFT,
                n_mels=_N_MELS,
            )
            _HANN_WINDOW = np.hanning(_N_FFT + 1)[:-1].astype(np.float32, copy=False)
        return (_MEL_FILTERBANK, _HANN_WINDOW)


def _prepare_mono_audio(audio: Any) -> Any:
    """Convert audio-like input to a finite 1-D float32 mono waveform."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        if 0 < arr.shape[1] <= 8:
            arr = arr.mean(axis=-1, dtype=np.float32)
        elif 0 < arr.shape[0] <= 8:
            arr = arr.mean(axis=0, dtype=np.float32)
        else:
            arr = arr.reshape(-1)
    else:
        arr = arr.reshape(-1)
    if arr.size > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return arr


def truncate_audio_to_last_n_seconds(
    audio: Any,
    n_seconds: int = SMART_TURN_CHUNK_SECONDS,
    sample_rate: int = SMART_TURN_SAMPLE_RATE,
) -> Any:
    """Return a finite 1-D float32 waveform truncated or left-zero-padded to ``n_seconds``."""
    import numpy as np

    samples = _prepare_mono_audio(audio)
    max_samples = max(0, int(n_seconds) * int(sample_rate))
    if max_samples == 0:
        return np.zeros(0, dtype=np.float32)
    if samples.size > max_samples:
        return np.ascontiguousarray(samples[-max_samples:], dtype=np.float32)
    if samples.size < max_samples:
        padding = max_samples - samples.size
        return np.pad(samples, (padding, 0), mode="constant").astype(np.float32, copy=False)
    return np.ascontiguousarray(samples, dtype=np.float32)


def compute_whisper_log_mel_features(
    audio: Any,
    *,
    do_normalize: bool = True,
) -> Any:
    """Compute ``(80, 800)`` float32 Whisper log-mel spectrogram features for Smart Turn v3.2."""
    import numpy as np

    waveform = truncate_audio_to_last_n_seconds(
        audio,
        n_seconds=SMART_TURN_CHUNK_SECONDS,
        sample_rate=SMART_TURN_SAMPLE_RATE,
    )

    if do_normalize and waveform.size > 0:
        mean = float(np.mean(waveform, dtype=np.float64))
        var = float(np.var(waveform, dtype=np.float64))
        waveform = ((waveform - mean) / np.sqrt(var + 1e-7)).astype(np.float32, copy=False)

    mel_filters, window = _get_mel_and_window()
    pad = _N_FFT // 2
    padded = np.pad(waveform, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT)[::_HOP_LENGTH]
    stft = np.fft.rfft(frames * window, axis=-1)
    magnitudes = (stft.real * stft.real + stft.imag * stft.imag).T

    mel_spec = mel_filters @ magnitudes
    log_spec = np.log10(np.maximum(1e-10, mel_spec))
    log_spec = log_spec[:, :-1]
    if log_spec.shape[1] != _N_FRAMES:
        if log_spec.shape[1] > _N_FRAMES:
            log_spec = log_spec[:, :_N_FRAMES]
        else:
            log_spec = np.pad(log_spec, ((0, 0), (0, _N_FRAMES - log_spec.shape[1])), mode="edge")

    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec, dtype=np.float32)


class SmartTurnDetector:
    """Thread-safe CPU ONNX Smart Turn v3.2 end-of-turn detector."""

    def __init__(self, model_path: Path | None = None, session: Any = None) -> None:
        self.model_path: Path = (
            Path(model_path)
            if model_path is not None
            else (DEFAULT_VOICE_MODELS_DIR / SMART_TURN_MODEL_FILE)
        )
        self.session: Any = session
        self._lock = threading.Lock()
        self._download_lock = threading.Lock()

    def is_ready(self) -> bool:
        """Return True if an inference session is loaded or the ONNX file exists on disk."""
        if self.session is not None:
            return True
        try:
            return self.model_path.exists() and self.model_path.stat().st_size > 1_000_000
        except OSError:
            return False

    def download_model(
        self,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> Path:
        """Atomically download the Smart Turn v3.2 CPU ONNX model into ``self.model_path``."""
        with self._download_lock:
            if self.model_path.exists() and self.model_path.stat().st_size > 1_000_000:
                if progress_cb:
                    sz = self.model_path.stat().st_size
                    progress_cb(self.model_path.name, sz, sz)
                return self.model_path

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            part = self.model_path.with_suffix(self.model_path.suffix + ".part")
            try:
                with requests.get(SMART_TURN_MODEL_URL, stream=True, timeout=(10, 60)) as resp:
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
            except Exception:
                if part.exists():
                    try:
                        part.unlink()
                    except OSError:
                        pass
                raise
            return self.model_path

    def ensure_session(self) -> Any:
        """Lazily initialize and return the CPU ONNX Runtime session."""
        with self._lock:
            if self.session is not None:
                return self.session
            if not self.model_path.exists():
                raise FileNotFoundError(f"Smart Turn ONNX model not found: {self.model_path}")
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = 2
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            return self.session

    def predict_endpoint(
        self,
        audio_16k: Any,
        threshold: float = SMART_TURN_THRESHOLD,
    ) -> tuple[bool, float]:
        """Predict whether the trailing 8 seconds of 16 kHz audio form a complete turn.

        Returns ``(is_complete, probability)``.
        """
        import numpy as np

        session = self.ensure_session()
        mel = compute_whisper_log_mel_features(audio_16k)
        features = np.expand_dims(mel, axis=0).astype(np.float32, copy=False)
        with self._lock:
            outputs = session.run(None, {"input_features": features})
        prob = float(np.asarray(outputs[0]).reshape(-1)[0])
        if not np.isfinite(prob):
            prob = 0.0
        return (prob >= float(threshold), prob)
