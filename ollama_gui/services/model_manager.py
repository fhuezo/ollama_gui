"""Higher-level business logic for model operations."""

from __future__ import annotations

from typing import Any, Callable

from ollama_gui.models.data_models import LocalModel, ModelDetails, PullProgress
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.utils import config
from ollama_gui.utils.formatting import format_bytes


class ModelManager:
    """Orchestrates model CRUD operations on top of :class:`OllamaClient`."""

    def __init__(self, client: OllamaClient | None = None) -> None:
        self.client = client or OllamaClient()

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def refresh_models(self) -> list[LocalModel]:
        """Fetch the full model list, enriching each entry with running state and metadata."""
        raw_models = self.client.list_models()
        try:
            running_raw = self.client.list_running()
        except Exception:
            running_raw = []

        nicknames = config.get_all_nicknames()

        # Build a map of running models for O(1) lookup
        running_map: dict[str, dict[str, Any]] = {}
        for rm in running_raw:
            running_map[rm.get("name", "")] = rm

        models: list[LocalModel] = []
        for m in raw_models:
            name = m.get("name", m.get("model", ""))
            size = m.get("size", 0)
            running_info = running_map.get(name)

            details = m.get("details") or {}
            family = details.get("family", "")
            param_size = details.get("parameter_size", "")
            quant = details.get("quantization_level", "")
            max_ctx = details.get("context_length")
            caps = m.get("capabilities") or []

            processor = None
            active_ctx = None
            if running_info:
                active_ctx = running_info.get("context_length")
                vram = running_info.get("size_vram", 0)
                model_size = running_info.get("size", size)
                if model_size > 0:
                    gpu_pct = int((vram / model_size) * 100)
                    gpu_pct = min(100, max(0, gpu_pct))
                    cpu_pct = 100 - gpu_pct
                    if gpu_pct == 100:
                        processor = "100% GPU"
                    elif gpu_pct == 0:
                        processor = "100% CPU"
                    else:
                        processor = f"{gpu_pct}% GPU / {cpu_pct}% CPU"
                else:
                    processor = "100% GPU" if vram > 0 else "100% CPU"

            models.append(
                LocalModel(
                    name=name,
                    size=size,
                    size_display=format_bytes(size),
                    digest=m.get("digest", "")[:12],
                    modified_at=m.get("modified_at", ""),
                    is_running=name in running_map,
                    vram_size=running_info.get("size_vram") if running_info else None,
                    expires_at=running_info.get("expires_at") if running_info else None,
                    processor=processor,
                    nickname=nicknames.get(name, ""),
                    active_context_length=active_ctx,
                    max_context_length=max_ctx,
                    parameter_size=param_size,
                    quantization=quant,
                    family=family,
                    capabilities=caps,
                )
            )
        return models

    # ------------------------------------------------------------------
    # Details
    # ------------------------------------------------------------------

    def get_model_details(self, name: str) -> ModelDetails:
        """Fetch and parse full model info into a :class:`ModelDetails`."""
        raw = self.client.show_model(name)
        details = raw.get("details") or {}
        model_info = raw.get("model_info") or {}

        # Look for context length in model_info if not in details
        ctx_len = details.get("context_length")
        if not ctx_len:
            for k, v in model_info.items():
                if k.endswith(".context_length"):
                    ctx_len = v
                    break

        return ModelDetails(
            name=name,
            family=details.get("family", "unknown"),
            parameter_size=details.get("parameter_size", "?"),
            quantization=details.get("quantization_level", "?"),
            template=raw.get("template", ""),
            system_prompt=raw.get("system", ""),
            license=raw.get("license", ""),
            modelfile=raw.get("modelfile", ""),
            format=details.get("format", ""),
            parent_model=details.get("parent_model", ""),
            context_length=ctx_len,
        )

    # ------------------------------------------------------------------
    # Launch / Preload
    # ------------------------------------------------------------------

    def launch_model(
        self,
        name: str,
        num_ctx: int | None = None,
        keep_alive: str | int = "1h",
    ) -> dict[str, Any]:
        """Launch/preload a model into memory with the specified context window and keep-alive."""
        return self.client.load_model(name=name, num_ctx=num_ctx, keep_alive=keep_alive)

    # ------------------------------------------------------------------
    # Pull with progress
    # ------------------------------------------------------------------

    def pull_with_progress(
        self,
        name: str,
        progress_callback: Callable[[PullProgress], None] | None = None,
    ) -> None:
        """Download a model, reporting progress via *progress_callback*."""

        def _on_progress(status: str, completed: int, total: int) -> None:
            pct = (completed / total * 100) if total > 0 else 0.0
            if progress_callback:
                progress_callback(
                    PullProgress(
                        status=status,
                        completed=completed,
                        total=total,
                        percent=pct,
                    )
                )

        self.client.pull_model(name, callback=_on_progress)

    # ------------------------------------------------------------------
    # Delete / Copy / Stop
    # ------------------------------------------------------------------

    def delete_model(self, name: str) -> None:
        """Delete a model from local storage."""
        self.client.delete_model(name)

    def copy_model(self, source: str, destination: str) -> None:
        """Duplicate a model under a new name."""
        self.client.copy_model(source, destination)

    def stop_model(self, name: str) -> None:
        """Unload a model from memory."""
        self.client.stop_model(name)

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    def get_disk_usage(self, models: list[LocalModel] | None = None) -> str:
        """Return total disk usage across all local models as a display string."""
        if models is not None:
            total = sum(m.size for m in models)
        else:
            raw_models = self.client.list_models()
            total = sum(m.get("size", 0) for m in raw_models)
        return format_bytes(total)
