"""Application configuration — load/save from ~/.ollama_gui/config.json."""

from __future__ import annotations

import json
import secrets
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
    "model_configs": {},          # model_name -> dict of default runtime/sampling settings
    "profiles": {},               # profile_name -> workspace profile dict
    "startup_profile": "",        # profile_name to preload on startup
    "proxy_host": "0.0.0.0",      # bind interface for the built-in API gateway
    "proxy_port": 11435,          # listen port for the built-in API gateway
    "proxy_require_auth": True,   # require Bearer / X-API-Key header on proxy requests
    "proxy_api_key": "",          # persistent Bearer token (ogui_...)
    "proxy_auto_start": False,    # start API gateway automatically when app launches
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
        if "model_configs" not in _config or not isinstance(_config["model_configs"], dict):
            _config["model_configs"] = {}
        if "profiles" not in _config or not isinstance(_config["profiles"], dict):
            _config["profiles"] = {}
        if not isinstance(_config.get("startup_profile"), str):
            _config["startup_profile"] = ""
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
    updates: dict[str, Any] = {"model_context_windows": ctx_map}
    all_cfgs = dict(get_all_model_configs())
    if model_name in all_cfgs and isinstance(all_cfgs[model_name], dict):
        entry = dict(all_cfgs[model_name])
        if num_ctx > 0:
            entry["num_ctx"] = int(num_ctx)
        else:
            entry.pop("num_ctx", None)
        all_cfgs[model_name] = entry
        updates["model_configs"] = all_cfgs
    save(updates)


def get_all_model_configs() -> dict[str, dict[str, Any]]:
    """Return mapping of model names to their saved default configurations."""
    return get("model_configs") or {}


def get_model_config(model_name: str) -> dict[str, Any]:
    """Return a copy of the saved configuration dict for *model_name*."""
    all_cfgs = get_all_model_configs()
    entry = all_cfgs.get(model_name)
    cfg = dict(entry) if isinstance(entry, dict) else {}
    if "num_ctx" not in cfg:
        ctx_map = get_all_context_windows()
        if model_name in ctx_map:
            cfg["num_ctx"] = int(ctx_map[model_name])
    return cfg


def set_model_config(model_name: str, cfg: dict[str, Any]) -> None:
    """Persist the complete configuration dict for *model_name*."""
    cleaned = {k: v for k, v in cfg.items() if v is not None and v != ""}
    all_cfgs = dict(get_all_model_configs())
    if cleaned:
        all_cfgs[model_name] = cleaned
    else:
        all_cfgs.pop(model_name, None)

    ctx_map = dict(get_all_context_windows())
    if "num_ctx" in cleaned:
        try:
            ctx_val = int(cleaned["num_ctx"])
            if ctx_val > 0:
                ctx_map[model_name] = ctx_val
        except (TypeError, ValueError):
            pass
    save({"model_configs": all_cfgs, "model_context_windows": ctx_map})


def update_model_config(model_name: str, partial: dict[str, Any]) -> None:
    """Merge *partial* keys into the existing config for *model_name*."""
    current = get_model_config(model_name)
    for k, v in partial.items():
        if v is None or v == "":
            current.pop(k, None)
        else:
            current[k] = v
    set_model_config(model_name, current)


def get_profiles() -> dict[str, dict[str, Any]]:
    """Return all saved workspace profiles."""
    raw = get("profiles") or {}
    return {k: dict(v) for k, v in raw.items() if isinstance(v, dict)}


def save_profile(name: str, profile: dict[str, Any]) -> None:
    """Create or update a named workspace profile."""
    clean_name = name.strip()
    if not clean_name:
        return
    profiles = get_profiles()
    profiles[clean_name] = dict(profile)
    save({"profiles": profiles})


def delete_profile(name: str) -> None:
    """Delete a saved workspace profile (and clear startup_profile if it matched)."""
    profiles = get_profiles()
    profiles.pop(name, None)
    updates: dict[str, Any] = {"profiles": profiles}
    if get("startup_profile") == name:
        updates["startup_profile"] = ""
    save(updates)


def generate_api_key() -> str:
    """Return a newly generated Bearer token for the API gateway."""
    return f"ogui_{secrets.token_urlsafe(32)}"


def get_or_create_proxy_api_key() -> str:
    """Return the persisted proxy API key, generating and saving one if empty."""
    existing = str(get("proxy_api_key") or "").strip()
    if existing:
        return existing
    new_key = generate_api_key()
    save({"proxy_api_key": new_key})
    return new_key


def reset() -> None:
    """Reset configuration to defaults and save."""
    global _config
    with _lock:
        _config = {**_DEFAULTS}
    save()
