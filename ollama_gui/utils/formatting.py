"""Formatting utilities for display values."""

from __future__ import annotations

import math
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from typing import Any


def format_bytes(num_bytes: int) -> str:
    """Convert a byte count to a human-readable string.

    Examples:
        format_bytes(0)          -> "0 B"
        format_bytes(1024)       -> "1.0 KB"
        format_bytes(4_300_000_000) -> "4.0 GB"
    """
    if num_bytes == 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if abs(size) < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


def format_relative_time(iso_str: str) -> str:
    """Convert an ISO 8601 timestamp to a relative time string.

    Examples:
        "2 minutes ago", "3 hours ago", "5 days ago"
    """
    if not iso_str:
        return "unknown"
    try:
        # Handle various ISO formats from Ollama
        dt_str = iso_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        delta = now - dt
        seconds = int(delta.total_seconds())

        if seconds < 0:
            return "just now"
        if seconds < 60:
            return "just now"
        if seconds < 3600:
            minutes = seconds // 60
            return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
        if seconds < 86400:
            hours = seconds // 3600
            return f"{hours} hour{'s' if hours != 1 else ''} ago"
        if seconds < 2_592_000:  # 30 days
            days = seconds // 86400
            return f"{days} day{'s' if days != 1 else ''} ago"
        if seconds < 31_536_000:  # 365 days
            months = seconds // 2_592_000
            return f"{months} month{'s' if months != 1 else ''} ago"
        years = seconds // 31_536_000
        return f"{years} year{'s' if years != 1 else ''} ago"
    except (ValueError, TypeError):
        return "unknown"


def truncate(text: str, max_len: int = 80) -> str:
    """Truncate text with an ellipsis if it exceeds max_len."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def truncate_path_smart(path: str, max_chars: int) -> str:
    """Normalize separators and truncate *path* while preserving the filename whenever possible."""
    if max_chars <= 0:
        return ""
    if not path:
        return ""

    norm = path.replace("\\", "/")
    if len(norm) <= max_chars:
        return norm

    if "/" not in norm:
        filename = norm
        parent = ""
    else:
        parent, filename = norm.rsplit("/", 1)
        if not filename:
            filename = norm
            parent = ""

    if parent and len(filename) + 4 <= max_chars:
        leading_slash = "/" if norm.startswith("/") else ""
        dir_parts = [p for p in parent.split("/") if p]
        if dir_parts:
            first_seg = f"{leading_slash}{dir_parts[0]}"
            tail_dirs = dir_parts[1:]
            # Try keeping leading segment + "/…/" + trailing segments + filename
            tail = filename
            for seg in reversed(tail_dirs):
                candidate_tail = f"{seg}/{tail}"
                if len(first_seg) + 3 + len(candidate_tail) <= max_chars:
                    tail = candidate_tail
                else:
                    break
            candidate = f"{first_seg}/…/{tail}"
            if len(candidate) <= max_chars:
                return candidate

            # Leading segment is too long; fall back to "…/" + trailing segments + filename
            tail = filename
            for seg in reversed(dir_parts):
                candidate_tail = f"{seg}/{tail}"
                if 2 + len(candidate_tail) <= max_chars:
                    tail = candidate_tail
                else:
                    break
            return f"…/{tail}"

    if parent and len(filename) + 2 <= max_chars:
        return f"…/{filename}"

    if len(filename) <= max_chars:
        return filename

    if max_chars == 1:
        return "…"

    keep = max_chars - 1
    head_len = max(1, keep // 2)
    tail_len = keep - head_len
    if tail_len > 0:
        return f"{filename[:head_len]}…{filename[-tail_len:]}"
    return f"{filename[:head_len]}…"


def format_ctx_short(tokens: int | None) -> str:
    """Format a token count compactly (e.g. 8192 -> '8k', 6000 -> '5.9k')."""
    if not tokens or tokens <= 0:
        return ""
    if tokens < 1024:
        return str(tokens)
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return f"{tokens / 1024:.1f}k"


def format_time_until(iso_str: str | None) -> str:
    """Format an ISO 8601 expiration timestamp as a countdown string."""
    if not iso_str:
        return "—"
    try:
        dt_str = iso_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str)
        if dt.year >= 2300 or dt.year <= 1:
            return "Indefinite"
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        seconds = int((dt - now).total_seconds())
        if seconds <= 0:
            return "Expiring..."
        if seconds < 60:
            return "in <1m"
        if seconds < 3600:
            return f"in {seconds // 60}m"
        if seconds < 86400:
            hours = seconds // 3600
            mins = (seconds % 3600) // 60
            return f"in {hours}h {mins}m" if mins else f"in {hours}h"
        days = seconds // 86400
        return f"in {days}d"
    except (ValueError, TypeError):
        return "—"


def _parse_param_billions(parameter_size: str) -> float:
    """Extract parameter count in billions from strings like '26.9B' or '500M'."""
    if not parameter_size:
        return 0.0
    m = re.search(r"([\d.]+)\s*([bmBM])", parameter_size)
    if not m:
        return 0.0
    try:
        val = float(m.group(1))
    except ValueError:
        return 0.0
    unit = m.group(2).upper()
    return val if unit == "B" else val / 1000.0


def compute_kv_bytes_per_token(
    model_info: dict[str, Any],
    bytes_per_elem: float = 2.0,
) -> int | None:
    """Compute exact KV cache bytes per token from GGUF model_info metadata.

    Supports both standard GQA models (scalar ``*.attention.head_count_kv``)
    and hybrid attention models (per-layer list or ``*.full_attention_interval``).
    Returns ``None`` if required metadata keys are missing.
    """
    if not model_info or not isinstance(model_info, dict):
        return None

    def _find_suffix(suffix: str) -> Any:
        for k, v in model_info.items():
            if k.endswith(suffix):
                return v
        return None

    block_count = _find_suffix(".block_count")
    head_count_kv = _find_suffix(".attention.head_count_kv")
    if not block_count or head_count_kv is None:
        return None

    key_len = _find_suffix(".attention.key_length")
    val_len = _find_suffix(".attention.value_length")
    if key_len is None or val_len is None:
        emb_len = _find_suffix(".embedding_length")
        head_count = _find_suffix(".attention.head_count")
        if emb_len and head_count:
            head_dim = int(emb_len) // int(head_count)
            key_len = key_len or head_dim
            val_len = val_len or head_dim
        else:
            return None

    try:
        blocks = int(block_count)
        k_dim = int(key_len)
        v_dim = int(val_len)
    except (TypeError, ValueError):
        return None

    if blocks <= 0 or (k_dim + v_dim) <= 0:
        return None

    if isinstance(head_count_kv, list):
        total_kv_heads = sum(int(h) for h in head_count_kv if h is not None)
    else:
        try:
            kv_heads_scalar = int(head_count_kv)
        except (TypeError, ValueError):
            return None
        full_interval = _find_suffix(".full_attention_interval")
        if full_interval:
            try:
                interval = int(full_interval)
                attn_layers = max(1, blocks // interval) if interval > 1 else blocks
            except (TypeError, ValueError):
                attn_layers = blocks
        else:
            attn_layers = blocks
        total_kv_heads = attn_layers * kv_heads_scalar

    if total_kv_heads <= 0:
        return None
    return int(total_kv_heads * (k_dim + v_dim) * bytes_per_elem)


GGML_BYTES_PER_ELEMENT: dict[str, float] = {
    "F32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "Q8_0": 34.0 / 32.0,
    "Q8_1": 36.0 / 32.0,
    "Q8_K": 292.0 / 256.0,
    "Q6_K": 210.0 / 256.0,
    "Q5_K": 176.0 / 256.0,
    "Q5_0": 22.0 / 32.0,
    "Q5_1": 24.0 / 32.0,
    "Q4_K": 144.0 / 256.0,
    "Q4_0": 18.0 / 32.0,
    "Q4_1": 20.0 / 32.0,
    "Q3_K": 110.0 / 256.0,
    "Q2_K": 84.0 / 256.0,
    "IQ4_XS": 136.0 / 256.0,
    "IQ4_NL": 18.0 / 32.0,
    "IQ3_S": 110.0 / 256.0,
    "IQ3_XXS": 98.0 / 256.0,
    "IQ2_S": 82.0 / 256.0,
    "IQ2_XS": 74.0 / 256.0,
    "IQ2_XXS": 66.0 / 256.0,
    "IQ1_S": 50.0 / 256.0,
    "IQ1_M": 56.0 / 256.0,
    "MXFP4": 17.0 / 32.0,
}


def get_kv_cache_bytes_per_elem(kv_cache_type: str | None = None) -> float:
    """Return KV cache bytes per element for ``OLLAMA_KV_CACHE_TYPE`` (defaults to FP16)."""
    raw = kv_cache_type
    if raw is None:
        raw = os.environ.get("OLLAMA_KV_CACHE_TYPE", "")
        if not raw and sys.platform == "win32":
            try:
                import winreg

                for hive, subkey in (
                    (winreg.HKEY_CURRENT_USER, r"Environment"),
                    (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                ):
                    try:
                        with winreg.OpenKey(hive, subkey) as key:
                            val, _ = winreg.QueryValueEx(key, "OLLAMA_KV_CACHE_TYPE")
                            if val:
                                raw = str(val)
                                break
                    except OSError:
                        continue
            except Exception:
                pass
    norm = (raw or "").strip().lower()
    if norm == "q8_0":
        return 34.0 / 32.0
    if norm == "q4_0":
        return 18.0 / 32.0
    if norm == "f32":
        return 4.0
    return 2.0


def compute_kv_cache_profile(
    model_info: dict[str, Any],
    bytes_per_elem: float | None = None,
) -> dict[str, int] | None:
    """Compute full-attention and sliding-window KV bytes per token from GGUF metadata."""
    if not model_info or not isinstance(model_info, dict):
        return None

    bpe = get_kv_cache_bytes_per_elem() if bytes_per_elem is None else float(bytes_per_elem)

    def _find_suffix(suffix: str) -> Any:
        for k, v in model_info.items():
            if k.endswith(suffix):
                return v
        return None

    block_count = _find_suffix(".block_count")
    head_count_kv = _find_suffix(".attention.head_count_kv")
    if not block_count or head_count_kv is None:
        return None

    key_len = _find_suffix(".attention.key_length")
    val_len = _find_suffix(".attention.value_length")
    if key_len is None or val_len is None:
        emb_len = _find_suffix(".embedding_length")
        head_count = _find_suffix(".attention.head_count")
        if emb_len and head_count:
            hc = head_count[0] if isinstance(head_count, list) and head_count else head_count
            head_dim = int(emb_len) // int(hc)
            key_len = key_len or head_dim
            val_len = val_len or head_dim
        else:
            return None

    try:
        blocks = int(block_count)
        k_dim = int(key_len)
        v_dim = int(val_len)
    except (TypeError, ValueError):
        return None

    if blocks <= 0 or (k_dim + v_dim) <= 0:
        return None

    key_len_swa = _find_suffix(".attention.key_length_swa")
    val_len_swa = _find_suffix(".attention.value_length_swa")
    try:
        k_swa = int(key_len_swa) if key_len_swa is not None else k_dim
        v_swa = int(val_len_swa) if val_len_swa is not None else v_dim
    except (TypeError, ValueError):
        k_swa, v_swa = k_dim, v_dim

    sliding_window_raw = _find_suffix(".attention.sliding_window")
    try:
        sliding_window = max(0, int(sliding_window_raw or 0))
    except (TypeError, ValueError):
        sliding_window = 0

    swa_pattern = _find_suffix(".attention.sliding_window_pattern")
    full_interval = _find_suffix(".full_attention_interval")

    full_bpt = 0.0
    swa_bpt = 0.0

    is_kv_list = isinstance(head_count_kv, list)
    if not is_kv_list:
        try:
            kv_heads_scalar = int(head_count_kv)
        except (TypeError, ValueError):
            return None
    else:
        kv_heads_scalar = 0

    if sliding_window > 0 and isinstance(swa_pattern, list) and len(swa_pattern) >= blocks:
        for i in range(blocks):
            kv_h = int(head_count_kv[i] or 0) if (is_kv_list and i < len(head_count_kv)) else kv_heads_scalar
            if kv_h <= 0:
                continue
            if bool(swa_pattern[i]):
                swa_bpt += kv_h * (k_swa + v_swa) * bpe
            else:
                full_bpt += kv_h * (k_dim + v_dim) * bpe
    elif sliding_window > 0 and not isinstance(swa_pattern, list):
        for i in range(blocks):
            kv_h = int(head_count_kv[i] or 0) if (is_kv_list and i < len(head_count_kv)) else kv_heads_scalar
            if kv_h <= 0:
                continue
            swa_bpt += kv_h * (k_swa + v_swa) * bpe
    elif is_kv_list:
        total_kv_heads = sum(int(h) for h in head_count_kv if h is not None)
        full_bpt = total_kv_heads * (k_dim + v_dim) * bpe
    else:
        if full_interval:
            try:
                interval = int(full_interval)
                attn_layers = max(1, blocks // interval) if interval > 1 else blocks
            except (TypeError, ValueError):
                attn_layers = blocks
        else:
            attn_layers = blocks
        full_bpt = attn_layers * kv_heads_scalar * (k_dim + v_dim) * bpe

    if full_bpt + swa_bpt <= 0:
        return None
    return {
        "full_bytes_per_token": int(round(full_bpt)),
        "swa_bytes_per_token": int(round(swa_bpt)),
        "sliding_window": sliding_window,
    }


def has_cpu_resident_embeddings(model_info: dict[str, Any] | None) -> bool:
    """Return True if *model_info* indicates large CPU-resident PLE/n-gram embeddings."""
    if not model_info or not isinstance(model_info, dict):
        return False
    for k, v in model_info.items():
        if not isinstance(k, str):
            continue
        if k.endswith(".embedding_length_per_layer_input"):
            try:
                if float(v) > 0:
                    return True
            except (TypeError, ValueError):
                continue
        elif k.endswith(".ple.head_vocab_sizes"):
            if isinstance(v, (list, tuple)) and len(v) > 0:
                return True
    return False


def compute_cpu_resident_bytes(tensors: list[dict[str, Any]] | None) -> int:
    """Compute total byte size of CPU-resident per-layer embedding tensors."""
    if not tensors or not isinstance(tensors, list):
        return 0
    total = 0
    for tensor in tensors:
        if not isinstance(tensor, dict):
            continue
        name = str(tensor.get("name", "")).lower()
        if "per_layer_token_embd" not in name:
            continue
        shape = tensor.get("shape")
        dtype = str(tensor.get("type", "")).upper()
        bpe = GGML_BYTES_PER_ELEMENT.get(dtype)
        if not bpe or not isinstance(shape, (list, tuple)) or not shape:
            continue
        try:
            dims = [int(d) for d in shape]
            if any(d <= 0 for d in dims):
                continue
            elems = math.prod(dims)
        except (TypeError, ValueError):
            continue
        total += int(elems * bpe)
    return total


def estimate_vram_bytes(
    model_size_bytes: int,
    num_ctx: int,
    parameter_size: str = "",
    kv_bytes_per_token: int | None = None,
    cpu_resident_bytes: int = 0,
    kv_cache_profile: dict[str, int] | None = None,
) -> int:
    """Estimate total VRAM (GPU weights + KV cache + runtime buffer) in bytes."""
    base = max(0, int(model_size_bytes or 0))
    cpu_bytes = max(0, int(cpu_resident_bytes or 0))
    gpu_base = max(0, base - cpu_bytes)
    ctx = max(0, int(num_ctx or 0))
    if kv_cache_profile is not None:
        full_bpt = max(0, int(kv_cache_profile.get("full_bytes_per_token", 0)))
        swa_bpt = max(0, int(kv_cache_profile.get("swa_bytes_per_token", 0)))
        swa_win = max(0, int(kv_cache_profile.get("sliding_window", 0)))
        swa_ctx = min(ctx, swa_win) if swa_win > 0 else ctx
        kv_bytes = int(full_bpt * ctx + swa_bpt * swa_ctx)
    elif kv_bytes_per_token is not None and kv_bytes_per_token > 0:
        kv_bytes = int(kv_bytes_per_token * ctx)
    else:
        params_b = _parse_param_billions(parameter_size)
        if params_b > 0:
            kv_bytes = int((params_b ** 0.5) * 18_000 * ctx)
        else:
            kv_bytes = int(max(gpu_base, 1_000_000_000) * 0.012 * (ctx / 8192))
    buffer_bytes = 400 * 1024 * 1024 if gpu_base > 0 else 0
    return gpu_base + kv_bytes + buffer_bytes


def _coerce_param_value(raw_val: str) -> Any:
    """Strip surrounding quotes and coerce basic scalar types for Modelfile parameters."""
    val = raw_val.strip()
    if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def parse_modelfile_parameters(raw_params: str) -> dict[str, Any]:
    """Parse Ollama /api/show multiline parameter text into a typed dict."""
    result: dict[str, Any] = {}
    if not raw_params:
        return result
    for line in raw_params.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            tokens = shlex.split(stripped)
        except ValueError:
            tokens = stripped.split(None, 1)
        if len(tokens) < 2:
            continue
        key = tokens[0].strip()
        if key.lower() == "parameter" and len(tokens) >= 3:
            key = tokens[1].strip()
            val_raw = " ".join(tokens[2:])
        else:
            val_raw = " ".join(tokens[1:])
        val = _coerce_param_value(val_raw)
        if key == "stop":
            existing = result.get("stop")
            if isinstance(existing, list):
                existing.append(str(val))
            elif existing is not None:
                result["stop"] = [str(existing), str(val)]
            else:
                result["stop"] = [str(val)]
        else:
            result[key] = val
    return result
