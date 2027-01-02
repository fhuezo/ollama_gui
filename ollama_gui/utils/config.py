"""Application configuration — load/save from ~/.ollama_gui/config.json."""

from __future__ import annotations

import copy
import json
import math
import os
import secrets
import sys
import threading
from datetime import datetime, timezone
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
    "window_width": 1280,
    "window_height": 800,
    "ui_scale": 1.0,
    "sidebar_collapsed": False,
    "brainstorm_nav_width": 260,
    "brainstorm_drawer_width": 380,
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
    "model_favorites": [],        # ordered list of favorited model names
    "model_last_used": {},        # model_name -> ISO 8601 UTC timestamp string
    "models_sort_order": "Running First",  # last selected sort option in ModelsView
    "brainstorm_model": "",
    "brainstorm_planner_model": "",
    "brainstorm_whisper_model": "small.en",
    "brainstorm_kokoro_voice": "af_heart",
    "brainstorm_tts_engine": "kokoro",
    "brainstorm_pocket_voice": "alba",
    "brainstorm_pocket_clone_wav": "",
    "brainstorm_expressive_voice": True,
    "brainstorm_speed": 1.1,
    "brainstorm_hotkey": "Ctrl+Alt+Space",
    "brainstorm_vad_threshold": 0.006,
    "brainstorm_vad_prob": 0.45,
    "brainstorm_silence_sec": 0.9,
    "brainstorm_input_device": "",
    "brainstorm_output_device": "",
    "brainstorm_project_dir": "",
    "brainstorm_effort": "Off",
    "brainstorm_temperature": "",
    "brainstorm_workspace_roots": [],
    "brainstorm_pinned_projects": [],
    "brainstorm_active_project": "",
    "brainstorm_active_thread_id": "",
    "brainstorm_roots_initialized": False,
    "brainstorm_hands_free": True,
    "brainstorm_barge_in": True,
    "brainstorm_tools_enabled": True,
    "brainstorm_chimes": True,
    "brainstorm_voice_sync": True,
    "brainstorm_smart_turn": True,
    "brainstorm_smart_turn_patience": "balanced",
    "brainstorm_mute_hotkey": "Ctrl+Shift+M",
    "brainstorm_persona": "Collaborative Partner",
    "brainstorm_active_skills": [],
    "brainstorm_cmd_policy": "auto_readonly",
    "local_permissions": "auto",
    "brainstorm_plan_mode": False,
    "brainstorm_preset": "auto",
    "brainstorm_custom_presets": {},
    "brainstorm_allow_agent_preset_switch": True,
    "brainstorm_allow_agent_mcp_connect": True,
    "brainstorm_project_settings": {},
    "brainstorm_auto_compact_pct": 75,
    "brainstorm_prompt_snippets": {},
    "minimize_to_tray": True,
    "web_search_provider": "Auto (Free)",
    "web_search_api_key": "",
    "disable_mmap": sys.platform == "win32",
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
        if "model_favorites" not in _config or not isinstance(_config["model_favorites"], list):
            _config["model_favorites"] = []
        else:
            _config["model_favorites"] = [str(x) for x in _config["model_favorites"] if x]
        if "model_last_used" not in _config or not isinstance(_config["model_last_used"], dict):
            _config["model_last_used"] = {}
        else:
            _config["model_last_used"] = {
                str(k): str(v) for k, v in _config["model_last_used"].items() if k and v
            }
        if not isinstance(_config.get("models_sort_order"), str) or not _config["models_sort_order"]:
            _config["models_sort_order"] = "Running First"
        if "brainstorm_workspace_roots" not in _config or not isinstance(_config["brainstorm_workspace_roots"], list):
            _config["brainstorm_workspace_roots"] = []
        else:
            _config["brainstorm_workspace_roots"] = [str(x) for x in _config["brainstorm_workspace_roots"] if x]
        if "brainstorm_pinned_projects" not in _config or not isinstance(_config["brainstorm_pinned_projects"], list):
            _config["brainstorm_pinned_projects"] = []
        else:
            _config["brainstorm_pinned_projects"] = [str(x) for x in _config["brainstorm_pinned_projects"] if x]
        if not isinstance(_config.get("brainstorm_active_project"), str):
            _config["brainstorm_active_project"] = ""
        if not isinstance(_config.get("brainstorm_active_thread_id"), str):
            _config["brainstorm_active_thread_id"] = ""
        _config["brainstorm_roots_initialized"] = bool(_config.get("brainstorm_roots_initialized", False))
        if "brainstorm_active_skills" not in _config or not isinstance(_config["brainstorm_active_skills"], list):
            _config["brainstorm_active_skills"] = []
        else:
            _config["brainstorm_active_skills"] = [str(x) for x in _config["brainstorm_active_skills"] if x]
        if not isinstance(_config.get("web_search_provider"), str) or not _config["web_search_provider"].strip():
            _config["web_search_provider"] = "Auto (Free)"
        if not isinstance(_config.get("web_search_api_key"), str):
            _config["web_search_api_key"] = ""
        raw_temp = _config.get("brainstorm_temperature")
        if isinstance(raw_temp, str):
            _config["brainstorm_temperature"] = raw_temp.strip()
        elif isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool):
            _config["brainstorm_temperature"] = str(raw_temp)
        else:
            _config["brainstorm_temperature"] = ""
        if not isinstance(_config.get("disable_mmap"), bool):
            _config["disable_mmap"] = sys.platform == "win32"
        raw_smart_turn = _config.get("brainstorm_smart_turn", True)
        _config["brainstorm_smart_turn"] = raw_smart_turn if isinstance(raw_smart_turn, bool) else True
        raw_patience = _config.get("brainstorm_smart_turn_patience")
        patience_norm = raw_patience.strip().lower() if isinstance(raw_patience, str) else ""
        _config["brainstorm_smart_turn_patience"] = (
            patience_norm if patience_norm in ("snappy", "balanced", "patient") else "balanced"
        )
        raw_barge_in = _config.get("brainstorm_barge_in", True)
        _config["brainstorm_barge_in"] = raw_barge_in if isinstance(raw_barge_in, bool) else True

        _config["ui_scale"] = _clamp_float(_config.get("ui_scale"), 0.85, 1.6, 1.0)
        _config["brainstorm_nav_width"] = _clamp_int(_config.get("brainstorm_nav_width"), 200, 560, 260)
        _config["brainstorm_drawer_width"] = _clamp_int(_config.get("brainstorm_drawer_width"), 280, 620, 380)
        _config["window_width"] = _clamp_int(_config.get("window_width"), 400, 10000, 1280)
        _config["window_height"] = _clamp_int(_config.get("window_height"), 300, 10000, 800)

        raw_sc = _config.get("sidebar_collapsed", False)
        _config["sidebar_collapsed"] = raw_sc if isinstance(raw_sc, bool) else False

        raw_ev = _config.get("brainstorm_expressive_voice", True)
        _config["brainstorm_expressive_voice"] = raw_ev if isinstance(raw_ev, bool) else True

        raw_tts = _config.get("brainstorm_tts_engine")
        tts_norm = raw_tts.strip().lower() if isinstance(raw_tts, str) else ""
        _config["brainstorm_tts_engine"] = tts_norm if tts_norm in ("kokoro", "pocket") else "kokoro"

        raw_pv = _config.get("brainstorm_pocket_voice")
        pv_norm = raw_pv.strip().lower() if isinstance(raw_pv, str) else ""
        _config["brainstorm_pocket_voice"] = (
            pv_norm if pv_norm in ("alba", "cosette", "javert", "male1", "custom") else "alba"
        )

        raw_cw = _config.get("brainstorm_pocket_clone_wav")
        _config["brainstorm_pocket_clone_wav"] = raw_cw if isinstance(raw_cw, str) else ""

        raw_preset = _config.get("brainstorm_preset")
        _config["brainstorm_preset"] = (
            raw_preset.strip()
            if isinstance(raw_preset, str) and raw_preset.strip()
            else "auto"
        )

        if not isinstance(_config.get("brainstorm_custom_presets"), dict):
            _config["brainstorm_custom_presets"] = {}
        else:
            _config["brainstorm_custom_presets"] = {
                str(k): dict(v)
                for k, v in _config["brainstorm_custom_presets"].items()
                if k and isinstance(v, dict)
            }

        if not isinstance(_config.get("brainstorm_project_settings"), dict):
            _config["brainstorm_project_settings"] = {}
        else:
            _config["brainstorm_project_settings"] = {
                str(k): dict(v)
                for k, v in _config["brainstorm_project_settings"].items()
                if k and isinstance(v, dict)
            }

        if not isinstance(_config.get("brainstorm_prompt_snippets"), dict):
            _config["brainstorm_prompt_snippets"] = {}
        else:
            _config["brainstorm_prompt_snippets"] = {
                str(k): str(v)
                for k, v in _config["brainstorm_prompt_snippets"].items()
                if k and isinstance(v, str)
            }

        raw_allow_preset = _config.get("brainstorm_allow_agent_preset_switch", True)
        _config["brainstorm_allow_agent_preset_switch"] = (
            True if raw_allow_preset is None else bool(raw_allow_preset)
        )
        raw_allow_mcp = _config.get("brainstorm_allow_agent_mcp_connect", True)
        _config["brainstorm_allow_agent_mcp_connect"] = (
            True if raw_allow_mcp is None else bool(raw_allow_mcp)
        )

        _config["brainstorm_auto_compact_pct"] = _normalize_auto_compact_pct(
            _config.get("brainstorm_auto_compact_pct")
        )

        return _config.copy()


def _normalize_auto_compact_pct(value: Any) -> int:
    """Coerce auto-compact threshold to 0 (disabled) or an int in [50, 95]."""
    if isinstance(value, bool):
        return 75
    try:
        if isinstance(value, float):
            if not math.isfinite(value):
                return 75
            num = int(round(value))
        else:
            num = int(value)
    except (TypeError, ValueError):
        return 75
    if num == 0:
        return 0
    return max(50, min(95, num))


def _clamp_float(value: Any, lo: float, hi: float, default: float) -> float:
    """Coerce *value* to float and clamp to [lo, hi], falling back to *default*."""
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


def _clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    """Coerce *value* to int and clamp to [lo, hi], falling back to *default*."""
    if isinstance(value, bool):
        return default
    try:
        if isinstance(value, float):
            if not math.isfinite(value):
                return default
            num = int(round(value))
        else:
            num = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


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


def get_favorites() -> list[str]:
    """Return the list of favorited model names."""
    raw = get("model_favorites") or []
    return [str(x) for x in raw if x] if isinstance(raw, list) else []


def is_favorite(model_name: str) -> bool:
    """Return True if *model_name* is marked as a favorite."""
    return model_name in get_favorites()


def toggle_favorite(model_name: str) -> bool:
    """Toggle *model_name* in persistent favorites and return its new state."""
    favs = get_favorites()
    if model_name in favs:
        favs = [f for f in favs if f != model_name]
        state = False
    else:
        favs.append(model_name)
        state = True
    save({"model_favorites": favs})
    return state


def get_all_last_used() -> dict[str, str]:
    """Return a mapping of model names to their last-used ISO 8601 timestamps."""
    raw = get("model_last_used") or {}
    return {str(k): str(v) for k, v in raw.items() if k and v} if isinstance(raw, dict) else {}


def get_model_last_used(model_name: str) -> str:
    """Return the last-used ISO timestamp for *model_name*, or empty string."""
    return get_all_last_used().get(model_name, "")


def _parse_iso_utc(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def record_models_used(model_names: list[str], min_interval_seconds: int = 60) -> None:
    """Update last-used timestamps for *model_names*, throttling frequent writes."""
    clean_names = [n.strip() for n in model_names if n and n.strip()]
    if not clean_names:
        return
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    last_used = dict(get_all_last_used())
    changed = False
    for name in clean_names:
        prev_dt = _parse_iso_utc(last_used.get(name, ""))
        if prev_dt is not None and min_interval_seconds > 0:
            if (now - prev_dt).total_seconds() < min_interval_seconds:
                continue
        last_used[name] = now_iso
        changed = True
    if changed:
        save({"model_last_used": last_used})


def record_model_used(model_name: str, min_interval_seconds: int = 0) -> str:
    """Record *model_name* as used now and return its stored ISO timestamp."""
    record_models_used([model_name], min_interval_seconds=min_interval_seconds)
    return get_model_last_used(model_name)


def cleanup_deleted_model(model_name: str) -> None:
    """Remove favorites and last-used metadata for a deleted model."""
    updates: dict[str, Any] = {}
    favs = get_favorites()
    if model_name in favs:
        updates["model_favorites"] = [f for f in favs if f != model_name]
    last_used = dict(get_all_last_used())
    if model_name in last_used:
        last_used.pop(model_name, None)
        updates["model_last_used"] = last_used
    if updates:
        save(updates)


def reset() -> None:
    """Reset configuration to defaults and save."""
    global _config
    with _lock:
        _config = {**_DEFAULTS}
    save()


def _norm_project_key(project_path: str) -> str:
    """Normalize a project directory path into a stable config dictionary key."""
    clean = str(project_path or "").strip()
    if not clean:
        return "__general__"
    try:
        resolved = str(Path(clean).expanduser().resolve())
    except (OSError, RuntimeError, ValueError):
        resolved = clean
    return os.path.normcase(resolved)


def get_project_brainstorm_settings(project_path: str) -> dict[str, Any]:
    """Return a copy of the saved Brainstorm settings dict for *project_path*."""
    all_settings = get("brainstorm_project_settings") or {}
    if not isinstance(all_settings, dict):
        return {}
    key = _norm_project_key(project_path)
    entry = all_settings.get(key)
    return copy.deepcopy(entry) if isinstance(entry, dict) else {}


def update_project_brainstorm_settings(
    project_path: str, partial: dict[str, Any]
) -> dict[str, Any]:
    """Merge *partial* into per-project Brainstorm settings (``None`` removes a key)."""
    raw_all = get("brainstorm_project_settings") or {}
    all_settings: dict[str, dict[str, Any]] = (
        {
            str(k): copy.deepcopy(v)
            for k, v in raw_all.items()
            if k and isinstance(v, dict)
        }
        if isinstance(raw_all, dict)
        else {}
    )
    key = _norm_project_key(project_path)
    entry = dict(all_settings.get(key) or {})
    for k, v in (partial or {}).items():
        if v is None:
            entry.pop(k, None)
        else:
            entry[k] = copy.deepcopy(v)
    if entry:
        all_settings[key] = entry
    else:
        all_settings.pop(key, None)
    save({"brainstorm_project_settings": all_settings})
    return copy.deepcopy(entry)


def get_custom_presets() -> dict[str, dict[str, Any]]:
    """Return all saved custom Brainstorm presets."""
    raw = get("brainstorm_custom_presets") or {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): copy.deepcopy(v)
        for k, v in raw.items()
        if k and isinstance(v, dict)
    }


def save_custom_preset(preset_id: str, data: dict[str, Any]) -> None:
    """Create or update a custom Brainstorm preset."""
    clean_id = str(preset_id or "").strip()
    if not clean_id:
        return
    presets = get_custom_presets()
    presets[clean_id] = copy.deepcopy(dict(data or {}))
    save({"brainstorm_custom_presets": presets})


def delete_custom_preset(preset_id: str) -> bool:
    """Delete a custom Brainstorm preset by ID, returning True if removed."""
    clean_id = str(preset_id or "").strip()
    if not clean_id:
        return False
    presets = get_custom_presets()
    if clean_id not in presets:
        return False
    presets.pop(clean_id, None)
    save({"brainstorm_custom_presets": presets})
    return True


def get_prompt_snippets() -> dict[str, str]:
    """Return saved reusable prompt snippets mapped by name."""
    raw = get("brainstorm_prompt_snippets") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if k and isinstance(v, str)}


def save_prompt_snippet(name: str, prompt: str) -> None:
    """Save or overwrite a named prompt snippet."""
    clean_name = str(name or "").strip()
    if not clean_name:
        return
    snippets = get_prompt_snippets()
    snippets[clean_name] = str(prompt)
    save({"brainstorm_prompt_snippets": snippets})


def delete_prompt_snippet(name: str) -> bool:
    """Delete a saved prompt snippet by name, returning True if removed."""
    clean_name = str(name or "").strip()
    if not clean_name:
        return False
    snippets = get_prompt_snippets()
    if clean_name not in snippets:
        return False
    snippets.pop(clean_name, None)
    save({"brainstorm_prompt_snippets": snippets})
    return True
