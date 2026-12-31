"""Persistent Project Brain store for multimodal assets, files, and model artifacts."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from ollama_gui.utils.formatting import format_bytes

_INDEX_VERSION = 1
_GITIGNORE_CONTENT = "*\n"
_CAPTION_MAX_LEN = 200


def brain_dir_for_project(project_path: str | None) -> Path:
    """Return the Project Brain directory for *project_path* or General mode."""
    raw = (project_path or "").strip()
    if raw:
        try:
            candidate = Path(raw).expanduser()
            if candidate.is_dir():
                return candidate / ".ollama_brain"
        except OSError:
            pass
    return Path.home() / ".ollama_gui" / "brain" / "general"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_asset_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def _sanitize_caption(caption: str) -> str:
    single_line = " ".join((caption or "").split())
    return single_line[:_CAPTION_MAX_LEN]


def _normalize_tags(tags: list[str] | str | None) -> list[str]:
    if tags is None:
        return []
    raw_items = tags.split(",") if isinstance(tags, str) else tags
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        val = str(item or "").strip()
        if val and val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned


def _sanitize_filename(name: str, default_stem: str = "file") -> str:
    """Sanitize a user-supplied filename, stripping path components while keeping extension."""
    raw = (name or "").replace("\\", "/").strip()
    base = PurePosixPath(raw).name if raw else ""
    if not base or base in (".", ".."):
        return f"{default_stem}.txt"

    suffix = PurePosixPath(base).suffix
    stem = PurePosixPath(base).stem if suffix else base
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("._-")[:60]
    if not safe_stem:
        safe_stem = default_stem

    safe_ext = re.sub(r"[^A-Za-z0-9.]+", "", suffix)[:16]
    if safe_ext == ".":
        safe_ext = ""
    elif safe_ext and not safe_ext.startswith("."):
        safe_ext = f".{safe_ext}"
    return f"{safe_stem}{safe_ext}"


def _slugify_title(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", (title or "").strip().lower()).strip("-")[:60]
    return slug or "artifact"


def _read_png_dimensions(raw_bytes: bytes) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return 0, 0


@dataclass
class BrainAsset:
    """Indexed image, attached file, or model-authored artifact stored in Project Brain."""

    id: str
    kind: str
    name: str
    rel_path: str
    abs_path: str
    thread_id: str = ""
    created_at: str = ""
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    sha256: str = ""
    source: str = ""
    caption: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "rel_path": self.rel_path,
            "abs_path": self.abs_path,
            "thread_id": self.thread_id,
            "created_at": self.created_at,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "sha256": self.sha256,
            "source": self.source,
            "caption": self.caption,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path) -> BrainAsset:
        rel_path = str(data.get("rel_path") or "").strip().replace("\\", "/")
        abs_path = (
            str((base_dir / rel_path).resolve())
            if rel_path
            else str(data.get("abs_path") or "")
        )
        return cls(
            id=str(data.get("id") or ""),
            kind=str(data.get("kind") or ""),
            name=str(data.get("name") or ""),
            rel_path=rel_path,
            abs_path=abs_path,
            thread_id=str(data.get("thread_id") or ""),
            created_at=str(data.get("created_at") or ""),
            size_bytes=int(data.get("size_bytes") or 0),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            sha256=str(data.get("sha256") or ""),
            source=str(data.get("source") or ""),
            caption=_sanitize_caption(str(data.get("caption") or "")),
            tags=_normalize_tags(data.get("tags")),
        )


class ProjectBrain:
    """Thread-safe persistent asset store scoped to a project or General workspace."""

    def __init__(
        self,
        project_path: str | None = "",
        base_dir: Path | None = None,
    ) -> None:
        self.project_path: str = (project_path or "").strip()
        self.base_dir: Path = (
            Path(base_dir) if base_dir is not None else brain_dir_for_project(project_path)
        )
        self._lock = threading.RLock()

    @property
    def index_path(self) -> Path:
        return self.base_dir / "index.json"

    def _ensure_layout(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("media", "files", "artifacts"):
            (self.base_dir / sub).mkdir(parents=True, exist_ok=True)
        gitignore = self.base_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(_GITIGNORE_CONTENT, encoding="utf-8")

    def _resolve_inside_base(self, rel_path: str) -> Path | None:
        if not rel_path:
            return None
        try:
            base_resolved = self.base_dir.resolve()
            candidate = (base_resolved / rel_path).resolve()
            candidate.relative_to(base_resolved)
            return candidate
        except (OSError, ValueError):
            return None

    def _asset_exists_on_disk(self, asset: BrainAsset) -> bool:
        target = self._resolve_inside_base(asset.rel_path)
        return target is not None and target.is_file()

    def _load_index_locked(self) -> list[BrainAsset]:
        path = self.index_path
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, dict):
            return []
        raw_assets = raw.get("assets")
        if not isinstance(raw_assets, list):
            return []
        assets: list[BrainAsset] = []
        for item in raw_assets:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            assets.append(BrainAsset.from_dict(item, self.base_dir))
        return assets

    def _save_index_locked(self, assets: list[BrainAsset]) -> None:
        self._ensure_layout()
        payload = {
            "version": _INDEX_VERSION,
            "assets": [a.to_dict() for a in assets],
        }
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.base_dir,
                prefix=".index_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                json.dump(payload, tmp, indent=2, ensure_ascii=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.index_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def save_image_b64(
        self,
        b64_png: str,
        name: str = "pasted_image.png",
        source: str = "paste",
        thread_id: str = "",
        caption: str = "",
        tags: list[str] | None = None,
    ) -> BrainAsset:
        """Decode base64 PNG bytes, deduplicate by sha256, persist to media/, and index."""
        raw_b64 = (b64_png or "").strip()
        if raw_b64.startswith("data:") and "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1].strip()
        if not raw_b64:
            raise ValueError("Image base64 payload must not be empty.")
        try:
            raw_bytes = base64.b64decode("".join(raw_b64.split()), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid base64 image payload.") from exc

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        width, height = _read_png_dimensions(raw_bytes)
        clean_caption = _sanitize_caption(caption)
        clean_thread = (thread_id or "").strip()
        clean_tags = _normalize_tags(tags)
        clean_name = _sanitize_filename(name, default_stem="pasted_image")
        if not clean_name.lower().endswith(".png"):
            clean_name = f"{PurePosixPath(clean_name).stem or 'pasted_image'}.png"

        with self._lock:
            assets = self._load_index_locked()
            for existing in assets:
                if (
                    existing.kind == "image"
                    and existing.sha256 == sha256
                    and self._asset_exists_on_disk(existing)
                ):
                    updated = False
                    if not existing.caption and clean_caption:
                        existing.caption = clean_caption
                        updated = True
                    if not existing.thread_id and clean_thread:
                        existing.thread_id = clean_thread
                        updated = True
                    if updated:
                        self._save_index_locked(assets)
                    return existing

            self._ensure_layout()
            asset_id = _new_asset_id("img")
            rel_path = f"media/{asset_id}.png"
            target = self.base_dir / rel_path
            target.write_bytes(raw_bytes)

            asset = BrainAsset(
                id=asset_id,
                kind="image",
                name=clean_name,
                rel_path=rel_path,
                abs_path=str(target.resolve()),
                thread_id=clean_thread,
                created_at=_now_iso(),
                size_bytes=len(raw_bytes),
                width=width,
                height=height,
                sha256=sha256,
                source=(source or "paste").strip() or "paste",
                caption=clean_caption,
                tags=clean_tags,
            )
            assets.append(asset)
            self._save_index_locked(assets)
            return asset

    def save_file_content(
        self,
        name: str,
        content: str,
        source: str = "attach",
        thread_id: str = "",
        caption: str = "",
        tags: list[str] | None = None,
    ) -> BrainAsset:
        """Persist UTF-8 file content to files/, deduplicate by sha256, and index."""
        text = content if isinstance(content, str) else str(content)
        raw_bytes = text.encode("utf-8")
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        clean_caption = _sanitize_caption(caption)
        clean_thread = (thread_id or "").strip()
        clean_tags = _normalize_tags(tags)
        safe_name = _sanitize_filename(name, default_stem="attached_file")

        with self._lock:
            assets = self._load_index_locked()
            for existing in assets:
                if (
                    existing.kind == "file"
                    and existing.sha256 == sha256
                    and self._asset_exists_on_disk(existing)
                ):
                    updated = False
                    if not existing.caption and clean_caption:
                        existing.caption = clean_caption
                        updated = True
                    if not existing.thread_id and clean_thread:
                        existing.thread_id = clean_thread
                        updated = True
                    if updated:
                        self._save_index_locked(assets)
                    return existing

            self._ensure_layout()
            asset_id = _new_asset_id("file")
            rel_path = f"files/{asset_id}_{safe_name}"
            target = self.base_dir / rel_path
            target.write_bytes(raw_bytes)

            asset = BrainAsset(
                id=asset_id,
                kind="file",
                name=safe_name,
                rel_path=rel_path,
                abs_path=str(target.resolve()),
                thread_id=clean_thread,
                created_at=_now_iso(),
                size_bytes=len(raw_bytes),
                sha256=sha256,
                source=(source or "attach").strip() or "attach",
                caption=clean_caption,
                tags=clean_tags,
            )
            assets.append(asset)
            self._save_index_locked(assets)
            return asset

    def save_artifact(
        self,
        title: str,
        content: str,
        thread_id: str = "",
        tags: list[str] | None = None,
    ) -> BrainAsset:
        """Save a Markdown artifact to artifacts/ and index it."""
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("Artifact title must not be empty.")
        text = content if isinstance(content, str) else str(content)
        raw_bytes = text.encode("utf-8")
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        slug = _slugify_title(clean_title)
        clean_tags = _normalize_tags(tags)
        clean_thread = (thread_id or "").strip()

        with self._lock:
            self._ensure_layout()
            assets = self._load_index_locked()
            asset_id = _new_asset_id("art")
            rel_path = f"artifacts/{asset_id}_{slug}.md"
            target = self.base_dir / rel_path
            target.write_bytes(raw_bytes)

            asset = BrainAsset(
                id=asset_id,
                kind="artifact",
                name=f"{slug}.md",
                rel_path=rel_path,
                abs_path=str(target.resolve()),
                thread_id=clean_thread,
                created_at=_now_iso(),
                size_bytes=len(raw_bytes),
                sha256=sha256,
                source="model_artifact",
                caption=_sanitize_caption(clean_title),
                tags=clean_tags,
            )
            assets.append(asset)
            self._save_index_locked(assets)
            return asset

    def list_assets(
        self,
        kind: str = "all",
        query: str = "",
        thread_id: str = "",
        limit: int = 30,
    ) -> list[BrainAsset]:
        """List valid assets filtered by kind/query/thread_id, pruning missing files."""
        with self._lock:
            loaded = self._load_index_locked()
            valid = [a for a in loaded if self._asset_exists_on_disk(a)]
            if len(valid) != len(loaded) and self.index_path.is_file():
                self._save_index_locked(valid)

        clean_kind = (kind or "all").strip().lower()
        clean_query = (query or "").strip().lower()
        clean_thread = (thread_id or "").strip()
        cap = max(0, int(limit))
        if cap == 0:
            return []

        filtered: list[tuple[int, BrainAsset]] = []
        for idx, asset in enumerate(valid):
            if clean_kind != "all" and asset.kind.lower() != clean_kind:
                continue
            if clean_thread and asset.thread_id != clean_thread:
                continue
            if clean_query:
                haystack = [
                    asset.id.lower(),
                    asset.name.lower(),
                    asset.caption.lower(),
                    *(t.lower() for t in asset.tags),
                ]
                if not any(clean_query in part for part in haystack):
                    continue
            filtered.append((idx, asset))

        filtered.sort(key=lambda pair: (pair[1].created_at, pair[0]), reverse=True)
        return [pair[1] for pair in filtered[:cap]]

    def get_asset(self, asset_id: str) -> BrainAsset | None:
        """Return the indexed asset for *asset_id* if its file exists on disk."""
        clean_id = (asset_id or "").strip()
        if not clean_id:
            return None
        with self._lock:
            for asset in self._load_index_locked():
                if asset.id == clean_id and self._asset_exists_on_disk(asset):
                    return asset
        return None

    def delete_asset(self, asset_id: str) -> bool:
        """Delete the asset file (if safely inside base_dir) and remove its index entry."""
        clean_id = (asset_id or "").strip()
        if not clean_id:
            return False
        with self._lock:
            assets = self._load_index_locked()
            target_asset: BrainAsset | None = None
            remaining: list[BrainAsset] = []
            for asset in assets:
                if asset.id == clean_id and target_asset is None:
                    target_asset = asset
                else:
                    remaining.append(asset)

            if target_asset is None:
                return False

            resolved = self._resolve_inside_base(target_asset.rel_path)
            if resolved is None:
                return False
            try:
                if resolved.is_file():
                    resolved.unlink()
            except OSError:
                return False

            self._save_index_locked(remaining)
            return True

    def build_context_summary(self, max_items: int = 12) -> str:
        """Build a compact prompt-ready summary of Project Brain assets, or '' if empty."""
        assets = self.list_assets(kind="all", limit=max_items)
        if not assets:
            return ""

        lines: list[str] = []
        for asset in assets:
            caption_part = f' — "{asset.caption}"' if asset.caption else ""
            if asset.kind == "image":
                dims_part = (
                    f" | {asset.width}x{asset.height}"
                    if asset.width > 0 and asset.height > 0
                    else ""
                )
                lines.append(
                    f"- [id={asset.id} | image{dims_part}] {asset.name}"
                    f"{caption_part} (path: {asset.abs_path})"
                )
            else:
                size_str = format_bytes(asset.size_bytes)
                lines.append(
                    f"- [id={asset.id} | {asset.kind} | {size_str}] {asset.name}"
                    f"{caption_part} (path: {asset.abs_path})"
                )

        lines.append(
            "Use view_image(target) to visually re-inspect any image (by id or project path), "
            "read_brain_asset(asset_id) to read stored files/artifacts, "
            "or pass path directly to MCP tools (GIMP/Blender/ComfyUI)."
        )
        return "\n".join(lines)
