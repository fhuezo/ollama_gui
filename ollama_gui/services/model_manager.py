"""Higher-level business logic for model operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ollama_gui.models.data_models import LocalModel, ModelDetails, PullProgress
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.utils import config
from ollama_gui.utils.formatting import (
    compute_cpu_resident_bytes,
    compute_kv_bytes_per_token,
    compute_kv_cache_profile,
    format_bytes,
    get_kv_cache_bytes_per_elem,
    has_cpu_resident_embeddings,
    parse_modelfile_parameters,
)


def prepare_effort_overrides(
    base_details: ModelDetails | None,
    effort: str | None,
    system: str | None,
    template: str | None,
) -> tuple[str | None, str | None]:
    """Bake reasoning/thinking effort into system prompt or template when creating a variant.

    Returns ``(new_system, new_template)`` without mutating Modelfile parameters.
    """
    if not effort or effort.lower() in ("auto", "inherit", ""):
        return system, template

    norm_effort = effort.lower().strip()
    base_template = template if template is not None else (base_details.template if base_details else "")
    base_family = (base_details.family if base_details else "").lower()
    base_name = (base_details.name if base_details else "").lower()

    new_system = system
    new_template = template

    # 1. GPT-OSS / Reasoning: <level> template directive
    if base_template and "Reasoning:" in base_template:
        import re

        target_level = "low" if norm_effort == "off" else norm_effort
        if norm_effort in ("off", "low", "medium", "high"):
            updated_tpl = re.sub(
                r"(Reasoning:\s*)([^\n\r]+)",
                rf"\g<1>{target_level}",
                base_template,
                count=1,
            )
            if updated_tpl != base_template:
                new_template = updated_tpl
                return new_system, new_template

    # 2. Qwen3 / /no_think template support
    is_qwen3 = "qwen3" in base_family or "qwen3" in base_name or (base_template and "/no_think" in base_template)
    if is_qwen3 and norm_effort == "off":
        sys_txt = (new_system or (base_details.system_prompt if base_details else "") or "").strip()
        if not sys_txt.startswith("/no_think"):
            new_system = f"/no_think\n{sys_txt}".strip() if sys_txt else "/no_think"
        return new_system, new_template

    # 3. General reasoning models without explicit template slot: add subtle system hint when disabling or setting level
    sys_txt = (new_system if new_system is not None else (base_details.system_prompt if base_details else "") or "").strip()
    directive = ""
    if norm_effort == "off":
        directive = "Respond directly and concisely without outputting lengthy step-by-step thinking."
    elif norm_effort in ("low", "medium", "high"):
        directive = f"Use {norm_effort} reasoning effort before answering."

    if directive and directive not in sys_txt:
        new_system = f"{directive}\n\n{sys_txt}".strip() if sys_txt else directive

    return new_system, new_template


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

        if running_map:
            config.record_models_used(list(running_map.keys()), min_interval_seconds=60)

        favorites = set(config.get_favorites())
        last_used_map = config.get_all_last_used()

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
            ram_spill: int | None = None
            if running_info:
                active_ctx = running_info.get("context_length")
                vram = int(running_info.get("size_vram") or 0)
                loaded_total = int(running_info.get("size") or 0)
                ram_spill = max(0, loaded_total - vram) if loaded_total > 0 else 0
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
                    ram_size=ram_spill if running_info else None,
                    expires_at=running_info.get("expires_at") if running_info else None,
                    processor=processor,
                    nickname=nicknames.get(name, ""),
                    active_context_length=active_ctx,
                    max_context_length=max_ctx,
                    parameter_size=param_size,
                    quantization=quant,
                    family=family,
                    capabilities=caps,
                    is_favorite=name in favorites,
                    last_used_at=last_used_map.get(name, ""),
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

        family = details.get("family", "unknown")
        parameters = parse_modelfile_parameters(raw.get("parameters", ""))
        capabilities = [str(c) for c in (raw.get("capabilities") or [])]

        thinking_levels: list[str] = []
        default_thinking: str | bool | None = None
        thinking_meta = raw.get("thinking")
        if isinstance(thinking_meta, dict):
            raw_vals = thinking_meta.get("values") or thinking_meta.get("levels") or []
            if isinstance(raw_vals, list):
                for v in raw_vals:
                    if isinstance(v, bool):
                        label = "on" if v else "off"
                    else:
                        label = str(v).lower()
                    if label not in thinking_levels:
                        thinking_levels.append(label)
            if "default" in thinking_meta:
                default_thinking = thinking_meta["default"]
        else:
            name_low = name.lower()
            fam_low = family.lower()
            if "gpt-oss" in name_low or "gpt-oss" in fam_low:
                thinking_levels = ["off", "low", "medium", "high"]
            elif (
                "thinking" in [c.lower() for c in capabilities]
                or "deepseek-r1" in name_low
                or "qwen3" in name_low
                or "qwen3" in fam_low
                or "qwq" in name_low
            ):
                thinking_levels = ["off", "on"]

        tensors = raw.get("tensors")
        if not tensors and has_cpu_resident_embeddings(model_info):
            try:
                verbose_raw = self.client.show_model(name, verbose=True)
                tensors = verbose_raw.get("tensors")
            except Exception:
                tensors = None

        base_url_low = (getattr(self.client, "base_url", "") or "").lower()
        is_local = any(h in base_url_low for h in ("localhost", "127.0.0.1", "::1"))
        kv_bpe = get_kv_cache_bytes_per_elem() if is_local else 2.0

        return ModelDetails(
            name=name,
            family=family,
            parameter_size=details.get("parameter_size", "?"),
            quantization=details.get("quantization_level", "?"),
            template=raw.get("template", ""),
            system_prompt=raw.get("system", ""),
            license=raw.get("license", ""),
            modelfile=raw.get("modelfile", ""),
            format=details.get("format", ""),
            parent_model=details.get("parent_model", ""),
            context_length=ctx_len,
            parameters=parameters,
            capabilities=capabilities,
            thinking_levels=thinking_levels,
            default_thinking=default_thinking,
            kv_bytes_per_token=compute_kv_bytes_per_token(model_info, bytes_per_elem=kv_bpe),
            cpu_resident_bytes=compute_cpu_resident_bytes(tensors),
            kv_cache_profile=compute_kv_cache_profile(model_info, bytes_per_elem=kv_bpe),
        )

    # ------------------------------------------------------------------
    # Launch / Preload
    # ------------------------------------------------------------------

    def launch_model(
        self,
        name: str,
        num_ctx: int | None = None,
        keep_alive: str | int = "1h",
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Launch/preload a model into memory with the specified context window and keep-alive."""
        res = self.client.load_model(name=name, num_ctx=num_ctx, keep_alive=keep_alive, options=options)
        config.record_model_used(name)
        return res

    # ------------------------------------------------------------------
    # Custom Model Creation & Profiles
    # ------------------------------------------------------------------

    def create_custom_model(
        self,
        name: str,
        *,
        from_model: str | None = None,
        gguf_path: str | None = None,
        system: str | None = None,
        template: str | None = None,
        parameters: dict[str, Any] | None = None,
        license: str | list[str] | None = None,
        raw_modelfile: str | None = None,
        default_effort: str | None = None,
        bake_effort: bool = True,
        nickname: str = "",
        keep_alive: str | int | None = None,
        base_details: ModelDetails | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> None:
        """Create a custom model variant or import a local GGUF, then persist app metadata."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Model name is required.")

        files: dict[str, str] | None = None
        if gguf_path:
            def _blob_cb(status: str, done: int, total: int) -> None:
                if progress_callback:
                    pct = (done / total * 75.0) if total > 0 else 0.0
                    progress_callback(status, pct)

            digest = self.client.upload_blob(gguf_path, callback=_blob_cb)
            files = {Path(gguf_path).name: digest}

        final_system = system
        final_template = template
        if raw_modelfile is None and bake_effort and default_effort and default_effort.lower() not in ("auto", "inherit", ""):
            if base_details is None and from_model:
                try:
                    base_details = self.get_model_details(from_model)
                except Exception:
                    base_details = None
            final_system, final_template = prepare_effort_overrides(
                base_details, default_effort, system, template
            )

        def _create_cb(status: str) -> None:
            if progress_callback:
                pct = 90.0 if "success" not in status.lower() else 100.0
                progress_callback(status or "Creating model...", pct)

        if raw_modelfile:
            self.client.create_model(clean_name, modelfile=raw_modelfile, callback=_create_cb)
        else:
            self.client.create_model(
                clean_name,
                from_model=from_model,
                files=files,
                system=final_system,
                template=final_template,
                parameters=parameters,
                license=license,
                callback=_create_cb,
            )

        if nickname and nickname.strip():
            config.set_nickname(clean_name, nickname.strip())

        cfg_updates: dict[str, Any] = {}
        if parameters:
            for k in ("num_ctx", "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "num_predict"):
                if k in parameters and parameters[k] is not None:
                    cfg_updates[k] = parameters[k]
        if keep_alive is not None and keep_alive != "":
            cfg_updates["keep_alive"] = keep_alive
        if default_effort and default_effort.lower() not in ("auto", "inherit", ""):
            cfg_updates["think"] = default_effort.lower()
        if final_system:
            cfg_updates["system"] = final_system
        if cfg_updates:
            config.set_model_config(clean_name, cfg_updates)

        if progress_callback:
            progress_callback("success", 100.0)

    def apply_profile(
        self,
        profile_name: str,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        """Activate a saved workspace profile (optionally unloading other models and preloading target models)."""
        profiles = config.get_profiles()
        profile = profiles.get(profile_name)
        if not profile:
            raise ValueError(f"Profile '{profile_name}' not found.")

        entries = profile.get("models") or []
        unload_others = bool(profile.get("unload_others", False))
        target_names = {e.get("name") for e in entries if e.get("name")}

        if unload_others:
            try:
                running = self.client.list_running()
            except Exception:
                running = []
            for rm in running:
                rname = rm.get("name", "")
                if rname and rname not in target_names:
                    if progress_callback:
                        progress_callback(f"Stopping {rname}...")
                    self.stop_model(rname)

        for entry in entries:
            mname = entry.get("name")
            if not mname:
                continue
            num_ctx = entry.get("num_ctx")
            keep_alive = entry.get("keep_alive", "1h")
            think = entry.get("think")
            if progress_callback:
                progress_callback(f"Loading {mname}...")
            self.launch_model(name=mname, num_ctx=num_ctx, keep_alive=keep_alive)
            partial: dict[str, Any] = {}
            if num_ctx:
                partial["num_ctx"] = int(num_ctx)
            if keep_alive is not None:
                partial["keep_alive"] = keep_alive
            if think is not None:
                partial["think"] = think
            if partial:
                config.update_model_config(mname, partial)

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
        config.cleanup_deleted_model(name)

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
