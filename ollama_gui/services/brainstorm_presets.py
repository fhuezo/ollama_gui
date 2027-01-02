"""Task presets, thinking-level resolution, and chat-option helpers for Brainstorm."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ollama_gui.utils import config

_VALID_THINKING_TARGETS = frozenset(
    {"auto", "off", "on", "low", "medium", "high", "xhigh"}
)
_EFFORT_ORDER = ("low", "medium", "high", "xhigh")
_UI_LABEL_MAP = {
    "auto": "Auto",
    "off": "Off",
    "on": "On",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
}


def _clamp_optional_float(value: Any, lo: float, hi: float) -> float | None:
    """Coerce *value* to a finite float clamped to ``[lo, hi]``, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(lo, min(hi, num))


def _normalize_thinking_target(value: Any) -> str:
    """Normalize a preset thinking target string."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str):
        return "auto"
    norm = value.strip().lower()
    if norm in _VALID_THINKING_TARGETS:
        return norm
    return "auto"


@dataclass
class TaskPreset:
    """Task-oriented tuning preset for Brainstorm sessions."""

    id: str
    label: str
    thinking: str = "auto"
    temperature: float | None = None
    top_p: float | None = None
    repeat_penalty: float | None = None
    system_guidance: str = ""
    allow_vision_in_subagent: bool = False
    builtin: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize preset fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "label": self.label,
            "thinking": self.thinking,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repeat_penalty": self.repeat_penalty,
            "system_guidance": self.system_guidance,
            "allow_vision_in_subagent": bool(self.allow_vision_in_subagent),
            "builtin": bool(self.builtin),
            "description": self.description,
        }

    @classmethod
    def from_dict(
        cls,
        preset_id: str,
        data: dict[str, Any],
        *,
        builtin: bool = False,
    ) -> TaskPreset:
        """Build a ``TaskPreset`` from raw data with safe numeric clamping."""
        raw = data if isinstance(data, dict) else {}
        clean_id = str(preset_id or raw.get("id") or "").strip()
        label = str(raw.get("label") or clean_id).strip() or clean_id
        return cls(
            id=clean_id,
            label=label,
            thinking=_normalize_thinking_target(raw.get("thinking", "auto")),
            temperature=_clamp_optional_float(raw.get("temperature"), 0.0, 2.0),
            top_p=_clamp_optional_float(raw.get("top_p"), 0.05, 1.0),
            repeat_penalty=_clamp_optional_float(raw.get("repeat_penalty"), 0.8, 2.0),
            system_guidance=str(raw.get("system_guidance") or ""),
            allow_vision_in_subagent=bool(raw.get("allow_vision_in_subagent", False)),
            builtin=bool(builtin),
            description=str(raw.get("description") or ""),
        )


BUILTIN_PRESETS: dict[str, TaskPreset] = {
    "auto": TaskPreset(
        id="auto",
        label="Auto",
        thinking="auto",
        temperature=None,
        top_p=None,
        repeat_penalty=None,
        system_guidance="",
        allow_vision_in_subagent=False,
        builtin=True,
        description="Inherit per-model defaults.",
    ),
    "tool_use": TaskPreset(
        id="tool_use",
        label="Tool / MCP",
        thinking="medium",
        temperature=0.2,
        top_p=0.85,
        repeat_penalty=1.02,
        system_guidance=(
            "Prioritize strict tool-schema adherence and decisive execution. "
            "Verify exact parameter names, types, and paths before invoking Blender, "
            "Godot, GIMP, ComfyUI, or shell tools; execute directly rather than narrating "
            "hypothetical calls, and inspect tool results before moving to the next step."
        ),
        allow_vision_in_subagent=False,
        builtin=True,
        description="Deterministic tool schemas & decisive MCP/shell execution.",
    ),
    "coding": TaskPreset(
        id="coding",
        label="Coding",
        thinking="high",
        temperature=0.2,
        top_p=0.90,
        repeat_penalty=1.05,
        system_guidance=(
            "Write minimal, surgical diffs using exact symbol names, imports, and file paths "
            "observed in the workspace. Read relevant code before editing, run targeted tests "
            "or linters to verify changes, and only report observed results."
        ),
        allow_vision_in_subagent=False,
        builtin=True,
        description="High-precision code edits, minimal diffs, and verified tests.",
    ),
    "visual_artist": TaskPreset(
        id="visual_artist",
        label="Visual Artist",
        thinking="medium",
        temperature=0.75,
        top_p=0.95,
        repeat_penalty=1.02,
        system_guidance=(
            "Reason deliberately about silhouette, framing, composition, lighting contrast, "
            "color harmony, and physically based materials (albedo, roughness, metallic, "
            "normal/bump). When rendering or generating visuals, use view_image for visual "
            "self-critique and refine geometry, lighting, or shaders until clean."
        ),
        allow_vision_in_subagent=True,
        builtin=True,
        description="3D/2D composition, lighting, PBR materials, and view_image self-critique.",
    ),
    "creative": TaskPreset(
        id="creative",
        label="Creative",
        thinking="low",
        temperature=0.95,
        top_p=0.95,
        repeat_penalty=1.08,
        system_guidance=(
            "Explore vivid narrative, worldbuilding, lore, and divergent concepts freely "
            "without over-analyzing. Favor evocative imagery, distinct character voice, and "
            "unexpected connections."
        ),
        allow_vision_in_subagent=False,
        builtin=True,
        description="Rich narrative, lore, and divergent brainstorming.",
    ),
    "architect": TaskPreset(
        id="architect",
        label="Architect",
        thinking="xhigh",
        temperature=0.3,
        top_p=0.90,
        repeat_penalty=1.03,
        system_guidance=(
            "Think deeply before acting: map system boundaries, interfaces, failure modes, "
            "edge cases, performance/VRAM trade-offs, and security implications. Present clear "
            "specifications and migration paths before proposing implementation."
        ),
        allow_vision_in_subagent=False,
        builtin=True,
        description="Deep architectural specs, trade-offs, edge cases, and security review.",
    ),
    "fast_voice": TaskPreset(
        id="fast_voice",
        label="Quick Voice",
        thinking="off",
        temperature=0.6,
        top_p=0.90,
        repeat_penalty=1.02,
        system_guidance=(
            "Respond concisely in 2-3 natural, spoken sentences optimized for low-latency "
            "voice playback. Avoid markdown tables, heavy formatting, or long preambles."
        ),
        allow_vision_in_subagent=False,
        builtin=True,
        description="Snappy 2-3 sentence low-latency spoken replies.",
    ),
}


def get_all_presets() -> list[TaskPreset]:
    """Return built-in presets (with any custom overrides) followed by custom presets."""
    custom_map = config.get_custom_presets()
    result: list[TaskPreset] = []

    for pid, base in BUILTIN_PRESETS.items():
        override = custom_map.get(pid)
        if isinstance(override, dict):
            merged = {**base.to_dict(), **override}
            result.append(TaskPreset.from_dict(pid, merged, builtin=True))
        else:
            result.append(base)

    for pid, data in custom_map.items():
        if pid in BUILTIN_PRESETS or not isinstance(data, dict):
            continue
        result.append(TaskPreset.from_dict(pid, data, builtin=False))

    return result


def get_preset(preset_id: str) -> TaskPreset | None:
    """Case-insensitive lookup of a preset by ``id`` or ``label``."""
    needle = str(preset_id or "").strip().lower()
    if not needle:
        return None
    presets = get_all_presets()
    for preset in presets:
        if preset.id.lower() == needle:
            return preset
    for preset in presets:
        if preset.label.lower() == needle:
            return preset
    return None


def resolve_thinking_for_model(
    target: str,
    model_thinking_levels: list[str] | tuple[str, ...] | None,
) -> bool | str | None:
    """Map a preset thinking target onto a model's advertised ``thinking_levels``."""
    t = _normalize_thinking_target(target)
    if t == "auto":
        return None

    levels = [str(lv).strip().lower() for lv in (model_thinking_levels or []) if str(lv).strip()]
    if not levels:
        return None

    level_set = set(levels)

    # Binary thinking models ("off" and "on")
    if "off" in level_set and "on" in level_set:
        if t == "off":
            return False
        return True

    # Multi-level named thinking models
    if t == "off":
        if "off" in level_set:
            return False
        for candidate in _EFFORT_ORDER:
            if candidate in level_set:
                return candidate
        return levels[0]

    if t == "on":
        if "medium" in level_set:
            return "medium"
        non_off = [lv for lv in levels if lv != "off"]
        return non_off[-1] if non_off else levels[-1]

    if t in level_set:
        return t

    if t == "xhigh":
        for candidate in ("high", "medium", "low"):
            if candidate in level_set:
                return candidate

    fallback_order: dict[str, tuple[str, ...]] = {
        "high": ("medium", "xhigh", "low"),
        "medium": ("high", "low", "xhigh"),
        "low": ("medium", "high", "xhigh"),
    }
    for candidate in fallback_order.get(t, ()):
        if candidate in level_set:
            return candidate

    non_off = [lv for lv in levels if lv != "off"]
    return non_off[-1] if non_off else levels[-1]


def resolve_effort_label_for_ui(
    target: str,
    available_ui_values: list[str],
) -> str:
    """Map a preset thinking target to the closest available Brainstorm effort UI label."""
    avail = [str(v) for v in (available_ui_values or []) if str(v).strip()]
    if not avail:
        avail = ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"]

    avail_by_low = {v.lower(): v for v in avail}
    t = _normalize_thinking_target(target)

    desired = _UI_LABEL_MAP.get(t, "Auto")
    if desired.lower() in avail_by_low:
        return avail_by_low[desired.lower()]

    fallback_candidates: dict[str, tuple[str, ...]] = {
        "off": ("low", "auto"),
        "on": ("medium", "high", "low", "xhigh", "auto"),
        "xhigh": ("high", "on", "medium", "low", "auto"),
        "high": ("on", "medium", "xhigh", "low", "auto"),
        "medium": ("on", "high", "low", "xhigh", "auto"),
        "low": ("on", "medium", "high", "xhigh", "auto"),
    }
    for cand in fallback_candidates.get(t, ("auto",)):
        if cand in avail_by_low:
            return avail_by_low[cand]

    return avail_by_low.get("auto", avail[0])


def preset_to_chat_options(
    preset: TaskPreset,
    base_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a new chat options dict with preset sampling parameters merged in."""
    merged = dict(base_options) if isinstance(base_options, dict) else {}
    if preset.temperature is not None:
        merged["temperature"] = preset.temperature
    if preset.top_p is not None:
        merged["top_p"] = preset.top_p
    if preset.repeat_penalty is not None:
        merged["repeat_penalty"] = preset.repeat_penalty
    return merged
