"""Application configuration — load/save from ~/.ollama_gui/config.json."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

_CONFIG_DIR = Path.home() / ".ollama_gui"
_CONFIG_FILE = _CONFIG_DIR / "config.json"

_DEFAULTS: dict[str, Any] = {
    "server_url": "http://localhost:11434",
    "theme": "dark",
    "refresh_interval": 5,  # seconds
    "connect_timeout": 5,  # seconds
    "read_timeout": 30,  # seconds
    "window_width": 1100,
    "window_height": 700,
    "model_nicknames": {},        # model_name -> short nickname
    "model_context_windows": {},  # model_name -> preferred num_ctx
}

_lock = threading.Lock()
_config: dict[str, Any] | None = None


def _ensure_dir() -> None:
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def load() -> dict[str, Any]:
    """Load configuration from disk, falling back to defaults."""
    global _config
    with _lock:
        if _config is not None:
            return _config.copy()
        _ensure_dir()
        if _CONFIG_FILE.exists():
            try:
                with open(_CONFIG_FILE, "r", encoding="utf-8") as f:
                    disk = json.load(f)
            except (json.JSONDecodeError, OSError):
                disk = {}
        else:
            disk = {}
        # Merge defaults with saved values
        _config = {**_DEFAULTS, **disk}
        if "model_nicknames" not in _config or not isinstance(_config["model_nicknames"], dict):
            _config["model_nicknames"] = {}
        if "model_context_windows" not in _config or not isinstance(_config["model_context_windows"], dict):
            _config["model_context_windows"] = {}
        return _config.copy()


def save(updates: dict[str, Any] | None = None) -> None:
    """Persist configuration to disk. Optionally merge *updates* first."""
    global _config
    with _lock:
        if _config is None:
            _config = {**_DEFAULTS}
        if updates:
            _config.update(updates)
        _ensure_dir()
        with open(_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(_config, f, indent=2)


def get(key: str) -> Any:
    """Get a single config value (loads lazily)."""
    cfg = load()
    return cfg.get(key, _DEFAULTS.get(key))


def get_all_nicknames() -> dict[str, str]:
    """Return a mapping of all model names to their persistent nicknames."""
    return get("model_nicknames") or {}


def get_nickname(model_name: str) -> str:
    """Return the nickname for a model, or empty string if not set."""
    nicknames = get_all_nicknames()
    return nicknames.get(model_name, "")


def set_nickname(model_name: str, nickname: str) -> None:
    """Save or update the persistent nickname for a model."""
    nicknames = dict(get_all_nicknames())
    clean_nick = nickname.strip()
    if clean_nick:
        nicknames[model_name] = clean_nick
    else:
        nicknames.pop(model_name, None)
    save({"model_nicknames": nicknames})


def get_all_context_windows() -> dict[str, int]:
    """Return a mapping of model names to their configured default num_ctx."""
    return get("model_context_windows") or {}


def get_model_context(model_name: str, default: int = 8192) -> int:
    """Return the saved preferred context window for a model, or *default*."""
    ctx_map = get_all_context_windows()
    return int(ctx_map.get(model_name, default))


def set_model_context(model_name: str, num_ctx: int) -> None:
    """Save the preferred context window for a model."""
    ctx_map = dict(get_all_context_windows())
    if num_ctx > 0:
        ctx_map[model_name] = int(num_ctx)
    else:
        ctx_map.pop(model_name, None)
    save({"model_context_windows": ctx_map})


def reset() -> None:
    """Reset configuration to defaults and save."""
    global _config
    with _lock:
        _config = {**_DEFAULTS}
    save()
