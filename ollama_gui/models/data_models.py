"""Data models for Ollama GUI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LocalModel:
    """Represents a model stored locally by Ollama."""

    name: str
    size: int  # bytes
    size_display: str  # "4.1 GB"
    digest: str
    modified_at: str
    is_running: bool = False
    vram_size: int | None = None
    ram_size: int | None = None
    expires_at: str | None = None
    processor: str | None = None  # "GPU", "CPU", etc.
    nickname: str = ""
    active_context_length: int | None = None  # Context window currently allocated in memory
    max_context_length: int | None = None     # Maximum architecture context capacity
    parameter_size: str = ""                  # e.g. "26.9B", "9.0B"
    quantization: str = ""                    # e.g. "Q4_K_M"
    family: str = ""                          # e.g. "qwen35", "llama"
    capabilities: list[str] = field(default_factory=list)
    is_favorite: bool = False
    last_used_at: str = ""


@dataclass
class ModelDetails:
    """Full details for a single model (from /api/show)."""

    name: str
    family: str  # e.g. "llama"
    parameter_size: str  # e.g. "8B"
    quantization: str  # e.g. "Q4_0"
    template: str = ""
    system_prompt: str = ""
    license: str = ""
    modelfile: str = ""
    format: str = ""
    parent_model: str = ""
    context_length: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)
    thinking_levels: list[str] = field(default_factory=list)
    default_thinking: str | bool | None = None
    kv_bytes_per_token: int | None = None
    cpu_resident_bytes: int = 0
    kv_cache_profile: dict[str, int] | None = None


@dataclass
class PullProgress:
    """Progress state for a model pull/download operation."""

    status: str  # "pulling manifest", "pulling abc123..."
    completed: int = 0  # bytes downloaded so far
    total: int = 0  # total bytes
    percent: float = 0.0  # 0.0 - 100.0


@dataclass
class ServerStatus:
    """Overall Ollama server health snapshot."""

    is_online: bool
    version: str | None = None
    model_count: int = 0
    running_count: int = 0
    total_disk_usage: str = "0 B"
    running_models: list[LocalModel] = field(default_factory=list)
    all_models: list[LocalModel] = field(default_factory=list)
    gpu_info: list[Any] = field(default_factory=list)


@dataclass
class ChatMessage:
    """Single message in a multi-turn conversation."""

    role: str
    content: str
    thinking: str = ""
    meta: dict[str, Any] | None = None
