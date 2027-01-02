"""Brainstorm view — Codex-style local voice studio with Projects, Threads, Files & CPU STT/TTS."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog
from typing import TYPE_CHECKING, Any, Callable

import customtkinter as ctk

from ollama_gui.models.data_models import ServerStatus
from ollama_gui.services.agent_loop import (
    ACT_DONT_ANNOUNCE_INSTRUCTION,
    DEFAULT_MAX_AGENT_STEPS,
    MAX_AUTO_NUDGES,
    LoopGuard,
    TaskChecklist,
    TaskItem,
    is_deferred_action_promise,
)
from ollama_gui.services.audio_chimes import play_chime
from ollama_gui.services.brainstorm_memory import (
    apply_compaction,
    build_compaction_prompt,
    estimate_messages_tokens,
    load_project_memory,
    memory_file_path,
    save_project_memory,
    should_compact_thread,
)
from ollama_gui.services.brainstorm_presets import (
    get_all_presets,
    get_preset,
    preset_to_chat_options,
    resolve_effort_label_for_ui,
)
from ollama_gui.services.brainstorm_store import (
    IMAGE_EXTS,
    BrainstormStore,
    BrainstormThread,
    ProjectEntry,
    build_context_from_project,
    default_pinned_files,
    delete_project_files,
    discover_default_workspace_roots,
    list_project_files,
    list_projects,
    rename_project_file,
)
from ollama_gui.services.brainstorm_tools import WEB_SEARCH_PROVIDERS, BrainstormToolRegistry
from ollama_gui.services.mcp_manager import MCPManager
from ollama_gui.services.model_manager import ModelManager
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.plan_tracker import (
    PlanState,
    build_plan_mode_instruction,
    parse_plan_from_markdown,
)
from ollama_gui.services.project_brain import BrainAsset, ProjectBrain
from ollama_gui.services.skills_manager import SkillsManager
from ollama_gui.services.terminal_runner import (
    TerminalRunner,
    get_git_status_map,
    normalize_permission_mode,
)
from ollama_gui.services.voice_engine import (
    KOKORO_VOICES,
    POCKET_VOICES,
    SMART_TURN_PATIENCE_PROFILES,
    TEXT_MODE_SYSTEM_PREFIX,
    TTS_ENGINES,
    VOICE_MODE_SYSTEM_PREFIX,
    WHISPER_MODELS,
    SentenceSplitter,
    VoiceEngine,
    get_voice_logger,
    strip_prosody_tags,
    truncate_text_by_fraction,
)
from ollama_gui.utils import config, icons, theme
from ollama_gui.utils.formatting import format_ctx_short, format_relative_time, truncate, truncate_path_smart
from ollama_gui.utils.hotkeys import GlobalHotkeyManager
from ollama_gui.utils.threading_utils import run_in_thread
from ollama_gui.views.components.artifact_drawer import ArtifactDrawer
from ollama_gui.views.components.brainstorm_settings_dialog import BrainstormSettingsDialog
from ollama_gui.views.components.confirmation_dialog import ConfirmationDialog
from ollama_gui.views.components.markdown_transcript import MarkdownTranscriptHelper
from ollama_gui.views.components.mcp_dialog import MCPManagerDialog
from ollama_gui.views.components.permissions_popover import (
    LocalPermissionsPopover,
    format_permission_pill,
)
from ollama_gui.views.components.skills_dialog import SkillsManagerDialog
from ollama_gui.views.components.slash_palette import SlashPalette
from ollama_gui.views.components.split_sash import SplitSash
from ollama_gui.views.components.tooltip import ToolTip

if TYPE_CHECKING:
    from ollama_gui.app import OllamaGUI


_INTERRUPTED_MARKER = "[Interrupted aloud here — remaining response was not heard by the user.]"

_IMAGE_EXTENSIONS = IMAGE_EXTS
_MAX_ATTACHED_FILE_CHARS = 60_000
_MAX_ATTACHED_RAW_BYTES = 5 * 1024 * 1024
_MAX_ATTACHED_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_ATTACHED_IMAGE_PIXELS = 40_000_000
_MAX_IMAGE_DIM = 1280


def _encode_pil_image(img: Any) -> str:
    """Resize image (max 1280px), normalize mode safely, and return PNG base64."""
    work = img.copy()
    work.thumbnail((_MAX_IMAGE_DIM, _MAX_IMAGE_DIM))
    if work.mode not in ("RGB", "RGBA"):
        has_alpha = "A" in work.mode or "transparency" in getattr(work, "info", {})
        work = work.convert("RGBA" if has_alpha else "RGB")
    buf = io.BytesIO()
    work.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_docx_text(file_path: Path) -> str:
    """Extract plain paragraph text from a .docx archive's word/document.xml."""
    try:
        file_size = file_path.stat().st_size
    except OSError as exc:
        raise ValueError(f"'{file_path.name}' is not a valid DOCX document.") from exc
    if file_size > _MAX_ATTACHED_RAW_BYTES:
        raise ValueError(
            f"'{file_path.name}' exceeds the {_MAX_ATTACHED_RAW_BYTES // (1024 * 1024)} MB attachment limit."
        )
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            info = zf.getinfo("word/document.xml")
            if info.file_size > _MAX_ATTACHED_RAW_BYTES:
                raise ValueError(
                    f"'{file_path.name}' uncompressed XML exceeds the "
                    f"{_MAX_ATTACHED_RAW_BYTES // (1024 * 1024)} MB limit."
                )
            with zf.open(info, "r") as doc_stream:
                xml_bytes = doc_stream.read(_MAX_ATTACHED_RAW_BYTES + 1)
            if len(xml_bytes) > _MAX_ATTACHED_RAW_BYTES:
                raise ValueError(
                    f"'{file_path.name}' uncompressed XML exceeds the "
                    f"{_MAX_ATTACHED_RAW_BYTES // (1024 * 1024)} MB limit."
                )
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError(f"'{file_path.name}' is not a valid DOCX document.") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"'{file_path.name}' contains malformed DOCX XML.") from exc

    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag in ("w:p", "p"):
            parts: list[str] = []
            for child in elem.iter():
                if (child.tag.endswith("}t") or child.tag in ("w:t", "t")) and child.text:
                    parts.append(child.text)
            if parts:
                paragraphs.append("".join(parts))
    return "\n".join(paragraphs)


def load_attachment_file(file_path: str | Path, max_chars: int = _MAX_ATTACHED_FILE_CHARS) -> dict[str, Any]:
    """Load an image, DOCX, or UTF-8 text/code file into a normalized Brainstorm attachment dict."""
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")

    ext = p.suffix.lower()
    if ext in _IMAGE_EXTENSIONS:
        size = p.stat().st_size
        if size > _MAX_ATTACHED_IMAGE_BYTES:
            raise ValueError(
                f"'{p.name}' exceeds the {_MAX_ATTACHED_IMAGE_BYTES // (1024 * 1024)} MB image limit."
            )
        from PIL import Image

        with Image.open(p) as im:
            w, h = im.size
            if (w * h) > _MAX_ATTACHED_IMAGE_PIXELS:
                raise ValueError(
                    f"'{p.name}' ({w}x{h}) exceeds the {_MAX_ATTACHED_IMAGE_PIXELS // 1_000_000} MP image limit."
                )
            try:
                im.draft("RGB", (_MAX_IMAGE_DIM, _MAX_IMAGE_DIM))
            except Exception:
                pass
            b64 = _encode_pil_image(im)
        return {"kind": "image", "name": p.name, "path": str(p), "b64": b64}

    if ext == ".docx":
        full_text = _extract_docx_text(p)
    else:
        size = p.stat().st_size
        if size > _MAX_ATTACHED_RAW_BYTES:
            raise ValueError(
                f"'{p.name}' exceeds the {_MAX_ATTACHED_RAW_BYTES // (1024 * 1024)} MB attachment limit."
            )
        raw = p.read_bytes()
        if b"\x00" in raw[:4096]:
            raise ValueError(
                f"'{p.name}' appears to be a binary file and cannot be attached as text or image."
            )
        full_text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")

    truncated = len(full_text) > max_chars
    text = (full_text[:max_chars] + "\n\n[... truncated ...]") if truncated else full_text
    return {
        "kind": "file",
        "name": p.name,
        "path": str(p),
        "content": text,
        "chars": len(full_text),
        "truncated": truncated,
    }


def format_attached_file_label(file_info: dict[str, Any]) -> str:
    """Format a compact display label for an attached file (e.g. 'BLENDER_MCP_SETUP.md (4.2 KB)')."""
    name = str(file_info.get("name") or "file")
    raw_chars = file_info.get("chars")
    if isinstance(raw_chars, (int, float)) and raw_chars >= 0:
        chars = int(raw_chars)
    else:
        chars = len(str(file_info.get("content") or ""))
    if chars < 1024:
        size_str = f"{chars} B"
    elif chars < 1024 * 1024:
        size_str = f"{chars / 1024:.1f} KB"
    else:
        size_str = f"{chars / (1024 * 1024):.1f} MB"
    if file_info.get("truncated"):
        return f"{name} ({size_str}, truncated)"
    return f"{name} ({size_str})"


def format_attached_files_for_prompt(user_text: str, attached_files: list[dict[str, Any]]) -> str:
    """Wrap attached file contents in <attached_file> XML blocks appended to user_text."""
    if not attached_files:
        return user_text
    blocks: list[str] = []
    for item in attached_files:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "file")
        content = str(item.get("content") or "")
        blocks.append(f'<attached_file name="{name}">\n{content}\n</attached_file>')
    if not blocks:
        return user_text
    prompt_head = user_text.strip() or "Please review the attached file(s)."
    return f"{prompt_head}\n\n" + "\n\n".join(blocks)

_TOOL_PREVIEW_KEYS: dict[str, tuple[str, ...]] = {
    "web_search": ("query",),
    "fetch_webpage": ("url",),
    "research_web": ("query",),
    "read_file": ("path",),
    "create_file": ("path",),
    "edit_file": ("path",),
    "list_files": ("path",),
    "list_project_files": ("pattern", "path"),
    "search_files": ("pattern", "query"),
    "search_in_files": ("query", "glob"),
    "run_command": ("command",),
    "read_scratch": ("query", "scratch_id"),
    "search_scratch": ("query", "scratch_id"),
    "get_brainstorm_guide": ("topic",),
    "delegate_to_model": ("model", "task"),
    "run_subagent": ("model", "task"),
    "view_image": ("target",),
    "read_brain_asset": ("asset_id",),
    "save_brain_artifact": ("title",),
    "list_brain_assets": ("query", "kind"),
}


def format_tool_log_line(t_name: str, t_args: dict[str, Any] | None, summary: str) -> str:
    """Format a compact tool execution log line with an optional primary argument preview."""
    preview = ""
    if isinstance(t_args, dict):
        for key in _TOOL_PREVIEW_KEYS.get(t_name, ()):
            raw = t_args.get(key)
            if isinstance(raw, str):
                collapsed = " ".join(raw.split())
                if collapsed:
                    preview = truncate(collapsed, 48)
                    break
    if preview:
        return f'🔧 {t_name}("{preview}") → {summary}\n'
    return f"🔧 {t_name} → {summary}\n"


def _merge_step_followup_user_message(
    tool_images: list[str],
    tool_image_notes: list[str],
    guard_msg: str | None,
) -> dict[str, Any] | None:
    """Build one follow-up user message merging tool images and any LoopGuard hint."""
    parts: list[str] = []
    if tool_images:
        parts.append(
            "[Visual inspection image(s) loaded by tool: "
            f"{', '.join(tool_image_notes)}]"
        )
    elif tool_image_notes:
        parts.extend(tool_image_notes)
    if guard_msg:
        parts.append(f"[System note: {guard_msg}]")
    if not parts:
        return None
    msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    if tool_images:
        msg["images"] = list(tool_images)
    return msg


_EFFORT_LABEL_MAP: dict[str, str] = {
    "off": "Off",
    "on": "On",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
}


def build_effort_options(thinking_levels: list[str] | None) -> list[str]:
    """Build deduplicated effort dropdown choices for a model's advertised thinking levels."""
    cleaned = [
        _EFFORT_LABEL_MAP.get(str(lv).strip().lower(), str(lv).strip().capitalize())
        for lv in (thinking_levels or [])
        if str(lv).strip()
    ]
    if cleaned:
        seen: set[str] = {"Auto"}
        opts = ["Auto"]
        for item in cleaned:
            if item not in seen:
                seen.add(item)
                opts.append(item)
        return opts
    return ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"]


def snap_effort_choice(current: str, available_options: list[str]) -> str:
    """Snap a selected effort label to the closest supported choice in *available_options*."""
    if current in available_options:
        return current
    if current == "Off" and "Low" in available_options:
        return "Low"
    if current in ("Low", "Medium", "High", "XHigh") and "On" in available_options:
        return "On"
    return "Auto"


def resolve_think_param_for_model(
    effort_choice: str,
    thinking_levels: list[str] | None = None,
    saved_model_think: Any = None,
) -> bool | str | None:
    """Map an effort choice + model thinking_levels + saved config into Ollama's `think` value."""
    choice = (effort_choice or "Auto").strip()
    if choice == "Auto":
        if saved_model_think is None or saved_model_think == "":
            return None
        if isinstance(saved_model_think, bool):
            return saved_model_think
        low_s = str(saved_model_think).strip().lower()
        if not low_s:
            return None
        if low_s == "on":
            return True
        if low_s == "off":
            return False
        return low_s

    low_c = choice.lower()
    levels = [str(x).strip().lower() for x in (thinking_levels or []) if str(x).strip()]
    if levels:
        if low_c in levels:
            if low_c == "on":
                return True
            if low_c == "off":
                return False
            return low_c
        if set(levels) == {"off", "on"}:
            return False if low_c == "off" else True
        if low_c == "off" and "low" in levels:
            return "low"

    if low_c == "on":
        return True
    if low_c == "off":
        return False
    return low_c


def parse_temp_selection(label: str) -> float | None:
    """Parse a temperature label like '🌡 0.4' or '0.6' into a clamped [0.0, 2.0] float, or None."""
    clean = str(label or "").replace("🌡", "").strip()
    if not clean or clean.lower() == "auto":
        return None
    try:
        val = float(clean)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return max(0.0, min(2.0, val))


class _FilePreviewDialog(ctk.CTkToplevel):
    """Read-only modal file viewer for inspecting project files inside Brainstorm."""

    def __init__(self, master, title: str, file_path: Path) -> None:
        super().__init__(master)
        self.title(f"Preview — {title}")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.bind("<Escape>", lambda _: self.destroy())

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(14, 8))
        is_img = file_path.suffix.lower() in IMAGE_EXTS
        ctk.CTkLabel(
            hdr,
            text=f"{'🖼' if is_img else '📄'} {title}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(side="left")
        ctk.CTkButton(
            hdr,
            text="Close",
            width=72,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="right")

        self._preview_img = None
        if is_img:
            img_frame = ctk.CTkFrame(
                self,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                corner_radius=8,
            )
            img_frame.pack(fill="both", expand=True, padx=16, pady=(0, 14))
            try:
                if file_path.stat().st_size > _MAX_ATTACHED_IMAGE_BYTES:
                    raise ValueError("Image exceeds 25 MB preview limit.")
                from PIL import Image

                with Image.open(file_path) as im:
                    w, h = im.size
                    if (w * h) > _MAX_ATTACHED_IMAGE_PIXELS:
                        raise ValueError("Image exceeds 40 MP preview limit.")
                    try:
                        im.draft("RGB", (680, 460))
                    except Exception:
                        pass
                    work = im.copy()
                    work.thumbnail((680, 460))
                    if work.mode not in ("RGB", "RGBA"):
                        work = work.convert("RGBA" if "A" in work.mode else "RGB")
                    self._preview_img = ctk.CTkImage(
                        light_image=work, dark_image=work, size=work.size
                    )
                ctk.CTkLabel(
                    img_frame,
                    text="",
                    image=self._preview_img,
                ).pack(expand=True, pady=(12, 4))
                ctk.CTkLabel(
                    img_frame,
                    text=f"{w} × {h} px",
                    font=ctk.CTkFont(size=11),
                    text_color=theme.TEXT_DIM,
                ).pack(pady=(0, 10))
                theme.center_window(self, master, 760, 560)
                return
            except Exception as exc:
                img_frame.destroy()
                err_note = f"Could not preview image: {exc}"
                box = ctk.CTkTextbox(
                    self,
                    fg_color=theme.CARD_BG,
                    border_color=theme.BORDER,
                    border_width=1,
                    corner_radius=8,
                    text_color=theme.TEXT,
                    font=ctk.CTkFont(family="Consolas", size=12),
                )
                box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
                box.insert("1.0", err_note)
                box.configure(state="disabled")
                theme.center_window(self, master, 760, 560)
                return

        box = ctk.CTkTextbox(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="none",
        )
        box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if len(content) > 200_000:
                content = content[:200_000] + "\n\n... (preview truncated at 200k chars)"
        except OSError as exc:
            content = f"Could not read file: {exc}"
        box.insert("1.0", content)
        box.configure(state="disabled")

        theme.center_window(self, master, 760, 560)


class _RenameFileDialog(ctk.CTkToplevel):
    """Modal prompt for renaming a file inside the active project."""

    def __init__(
        self,
        master,
        rel_path: str,
        current_name: str,
        on_submit: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("Rename File")
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self._on_submit = on_submit

        ctk.CTkLabel(
            self,
            text=f"Rename '{truncate_path_smart(rel_path, 42)}'",
            font=theme.font(theme.FONT_BODY, "bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(fill="x", padx=20, pady=(18, 4))

        ctk.CTkLabel(
            self,
            text="Enter a new filename (or relative path within the project):",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", padx=20, pady=(0, 8))

        self._name_var = ctk.StringVar(value=current_name)
        self._entry = ctk.CTkEntry(
            self,
            textvariable=self._name_var,
            height=34,
            corner_radius=7,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_BODY),
        )
        self._entry.pack(fill="x", padx=20, pady=(0, 16))
        self._entry.bind("<Return>", lambda _: self._confirm())
        self.bind("<Return>", lambda _: self._confirm())

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(pady=(0, 16))

        ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=100,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self._cancel,
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            btn_row,
            text="Rename",
            width=100,
            height=34,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_BODY, "bold"),
            command=self._confirm,
        ).pack(side="left", padx=8)

        theme.center_window(self, master, 430, 195)
        self.after(20, self._focus_entry)

    def _focus_entry(self) -> None:
        try:
            if not self.winfo_exists() or not self._entry.winfo_exists():
                return
            self._entry.focus_set()
            val = self._name_var.get()
            dot = val.rfind(".")
            end_idx = dot if dot > 0 else len(val)
            self._entry.select_range(0, end_idx)
            self._entry.icursor(end_idx)
        except Exception:
            pass

    def _cancel(self) -> None:
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            if self.winfo_exists():
                self.destroy()
        except Exception:
            pass

    def _confirm(self) -> None:
        new_name = str(self._name_var.get() or "").strip()
        if not new_name:
            return
        cb = self._on_submit
        self._cancel()
        if cb:
            cb(new_name)


class _MemoryEditorDialog(ctk.CTkToplevel):
    """Modal editor for viewing and updating persistent project memory (BRAINSTORM_MEMORY.md)."""

    def __init__(self, master, project_path: str) -> None:
        super().__init__(master)
        self._project_path = project_path
        mem_path = memory_file_path(project_path)
        self.title("Project Memory — Brainstorm")
        self.configure(fg_color=theme.BG)
        self.transient(master)
        self.grab_set()
        self.focus_force()
        self.bind("<Escape>", lambda _: self.destroy())

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(14, 6))
        ctk.CTkLabel(
            hdr,
            text="🧠 Persistent Project Memory",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=theme.TEXT,
            anchor="w",
        ).pack(side="left")

        ctk.CTkLabel(
            self,
            text=str(mem_path),
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", padx=16, pady=(0, 8))

        self._box = ctk.CTkTextbox(
            self,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=ctk.CTkFont(family="Consolas", size=12),
            wrap="word",
        )
        self._box.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        existing = load_project_memory(project_path, max_chars=200_000)
        if existing:
            self._box.insert("1.0", existing)

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            footer,
            text="Cancel",
            width=80,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            command=self.destroy,
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            footer,
            text="Save Memory",
            width=104,
            height=28,
            corner_radius=6,
            fg_color=theme.BLUE,
            hover_color=theme.BLUE_HOVER,
            text_color="#ffffff",
            command=self._save,
        ).pack(side="right")

        theme.center_window(self, master, 700, 520)

    def _save(self) -> None:
        content = self._box.get("1.0", "end-1c")
        save_project_memory(self._project_path, content)
        self.destroy()


class BrainstormView(ctk.CTkFrame):
    """Codex-inspired workspace navigator + real-time CPU voice brainstorming studio."""

    BG = theme.BG
    CARD_BG = theme.CARD_BG
    TEXT = theme.TEXT
    TEXT_DIM = theme.TEXT_DIM
    BLUE = theme.BLUE
    GREEN = theme.GREEN
    AMBER = theme.AMBER
    RED = theme.RED

    EFFORT_VALUES = ["Auto", "Off", "On", "Low", "Medium", "High", "XHigh"]
    TEMP_VALUES = ["🌡 Auto", "🌡 0.2", "🌡 0.4", "🌡 0.6", "🌡 0.8", "🌡 1.0"]
    SPEED_VALUES = ["0.9x", "1.0x", "1.1x", "1.2x", "1.3x", "1.4x"]
    HOTKEY_VALUES = ["Ctrl+Alt+Space", "Ctrl+Shift+Space", "Alt+F9", "Ctrl+Alt+B", "Disabled"]
    MAX_CONTEXT_CHARS = 24000
    MIN_NAV = 200
    MAX_NAV = 560
    DEFAULT_NAV = 260
    MIN_DRAWER = 280
    MAX_DRAWER = 620
    DEFAULT_DRAWER = 380
    MIN_MAIN = 420

    def __init__(self, master, app: "OllamaGUI", **kwargs) -> None:
        super().__init__(master, fg_color=self.BG, **kwargs)
        self._app = app
        self._closing = False
        self._voice = VoiceEngine()
        self._hotkey = GlobalHotkeyManager()
        self._mute_hotkey = GlobalHotkeyManager()
        self._store = BrainstormStore()
        self._splitter = SentenceSplitter()

        self._in_call: bool = False
        self._muted: bool = False
        self._voice_sync_var = ctk.BooleanVar(value=bool(config.get("brainstorm_voice_sync")))
        self._voice_sync_enabled: bool = bool(self._voice_sync_var.get())
        self._mute_hotkey_var = ctk.StringVar(
            value=str(config.get("brainstorm_mute_hotkey") or "Ctrl+Shift+M")
        )
        self._hk_status: str = ""
        self._mute_hk_status: str = ""
        self._planner_values: list[str] = ["Same as Active"]
        self._effort_values: list[str] = list(self.EFFORT_VALUES)
        self._model_thinking_cache: dict[str, tuple[list[str], Any]] = {}
        self._model_capabilities_cache: dict[str, list[str]] = {}
        self._active_model_thinking_levels: list[str] = []
        self._active_model_default_think: Any = None

        self._generating = False
        self._transcribing = False
        self._transcribe_lock = threading.Lock()
        self._voice_session_gen: int = 0
        self._interrupt_lock = threading.Lock()
        self._pending_interrupt_info: tuple[int, str, float] | None = None
        self._sync_suppress_interrupt_id: int = 0
        self._files_refresh_queued: bool = False
        self._downloading_models = False
        self._downloading_pocket = False
        self._stop_event = threading.Event()
        self._first_token_at: float | None = None
        self._turn_t0: float = 0.0
        self._last_stt_sec: float = 0.0
        self._last_meta: dict[str, Any] | None = None
        self._in_thinking_block = False
        self._assistant_mark: str = ""

        # Spoken-synced reveal & interruption tracking
        self._sync_active: bool = False
        self._sync_spoken_parts: list[str] = []
        self._sync_current_sentence: str = ""
        self._sync_current_frac: float = 0.0
        self._sync_full_content: str = ""
        self._sync_interrupted: bool = False
        self._sync_thread_msg_index: int | None = None
        self._sync_turn_id: int = 0
        self._sync_raw_buf: str = ""
        self._sync_in_code: bool = False
        self._sync_queued_sentences: list[str] = []
        self._sync_pending_mark: str = ""
        self._sync_pending_content: str = ""
        self._sync_pending_meta_line: str = ""
        self._sync_pending_plan_user: str = ""
        self._sync_heard_text: str = ""
        self._sync_heard_prefix: str = ""
        self._sync_saved_turn_id: int = 0
        self._sync_turn_user_text: str = ""
        self._sync_turn_display_text: str = ""
        self._sync_turn_attached_files: list[str] = []
        self._sync_turn_attached_assets: list[dict[str, str]] = []
        self._sync_turn_model_label: str = ""
        self._sync_turn_thread_model: str = ""
        self._turn_user_ts: str = ""
        self._interrupted_remaining: str = ""

        # Plain floats/strings read by audio/VAD/tool worker threads (never touch Tk widgets off main thread)
        self._vad_prob: float = max(0.20, min(0.85, float(config.get("brainstorm_vad_prob") or 0.45)))
        self._silence_sec: float = float(config.get("brainstorm_silence_sec") or 0.9)
        saved_stt = str(config.get("brainstorm_whisper_model") or "small.en")
        self._whisper_model_name: str = saved_stt if saved_stt in WHISPER_MODELS else "small.en"
        raw_tts = str(config.get("brainstorm_tts_engine") or "kokoro").strip().lower()
        self._tts_engine: str = raw_tts if raw_tts in TTS_ENGINES else "kokoro"
        raw_pv = str(config.get("brainstorm_pocket_voice") or "alba").strip().lower()
        self._pocket_voice: str = raw_pv if raw_pv in (*POCKET_VOICES, "custom") else "alba"
        self._pocket_clone_wav: str = str(config.get("brainstorm_pocket_clone_wav") or "")
        raw_expr = config.get("brainstorm_expressive_voice")
        self._expressive_voice: bool = True if raw_expr is None else bool(raw_expr)
        self._active_model_name: str = ""
        self._turn_id: int = 0
        self._hf_hearing_speech: bool = False
        self._chimes_enabled: bool = bool(config.get("brainstorm_chimes"))
        self._out_dev_idx: int | None = None
        self._voice.set_barge_in_enabled(bool(config.get("brainstorm_barge_in")))

        self._display_to_model: dict[str, str] = {}
        self._model_to_display: dict[str, str] = {}
        self._input_dev_map: dict[str, int | None] = {"System Default": None}
        self._output_dev_map: dict[str, int | None] = {"System Default": None}

        # Navigator & resizable split-pane state
        self._nav_width: int = max(
            self.MIN_NAV,
            min(self.MAX_NAV, int(config.get("brainstorm_nav_width") or self.DEFAULT_NAV)),
        )
        self._drawer_width: int = max(
            self.MIN_DRAWER,
            min(self.MAX_DRAWER, int(config.get("brainstorm_drawer_width") or self.DEFAULT_DRAWER)),
        )
        self._drag_start_nav_w: int = self._nav_width
        self._drag_start_drawer_w: int = self._drawer_width
        self._nav_label_refs: list[tuple[Any, str, str]] = []
        self._file_row_widgets: dict[str, tuple[Any, Any]] = {}
        self._selected_files: set[str] = set()
        self._files_actions_var: ctk.StringVar | None = None
        self._files_actions_menu: ctk.CTkOptionMenu | None = None
        self._nav_visible = True
        self._nav_tab = "Projects"  # "Projects" | "Files"
        self._projects: list[ProjectEntry] = []
        self._project_files: list[str] = []
        self._active_project_path: str = str(config.get("brainstorm_active_project") or "")
        self._active_thread: BrainstormThread | None = None
        self._project_context_md: str = ""
        self._project_labels: list[str] = []
        self._pending_images: list[str] = []
        self._pending_image_b64: str | None = None
        self._pending_image_meta: list[dict[str, str]] = []
        self._pending_files: list[dict[str, Any]] = []
        self._search_matches: list[tuple[str, str]] = []
        self._search_idx: int = 0
        self._compacting: bool = False
        self._inline_transcript_images: list[Any] = []
        self._inline_img_seq: int = 0
        self._tool_call_records: list[dict[str, Any]] = []
        self._tool_rec_seq: int = 0
        raw_preset_id = str(config.get("brainstorm_preset") or "auto").strip() or "auto"
        init_preset = get_preset(raw_preset_id)
        self._active_preset_id: str = init_preset.id if init_preset is not None else "auto"

        self._skills = SkillsManager()
        try:
            self._skills.ensure_starter_skills()
        except Exception:
            pass
        self._persona_name: str = str(config.get("brainstorm_persona") or "Collaborative Partner")
        self._active_skills: list[str] = list(config.get("brainstorm_active_skills") or [])
        self._plan_mode_enabled: bool = bool(config.get("brainstorm_plan_mode"))
        self._plan_state: PlanState | None = PlanState()
        self._drawer_visible: bool = False
        self._git_status_map: dict[str, str] = {}

        self._permission_mode: str = normalize_permission_mode(
            str(config.get("local_permissions") or config.get("brainstorm_cmd_policy") or "auto")
        )
        self._perm_popover: LocalPermissionsPopover | None = None
        self._perm_popover_closed_at: float = 0.0
        self._active_approvals: list[tuple[ctk.CTkToplevel, Any]] = []
        self._approval_lock = threading.Lock()
        self._pending_approval_events: set[threading.Event] = set()
        self._terminal = TerminalRunner(
            policy=self._permission_mode,
            approval_cb=self._approve_command,
        )

        shared_mcp = getattr(app, "mcp_manager", None)
        self._owns_mcp = shared_mcp is None
        self._mcp = shared_mcp if shared_mcp is not None else MCPManager()
        self._tools = BrainstormToolRegistry(
            lambda: self._active_project_path,
            app=self._app,
            mcp_manager=self._mcp,
            terminal_runner=self._terminal,
            stop_event_getter=lambda: self._stop_event,
            active_model_getter=lambda: self._active_model_name,
            permission_mode_getter=lambda: self._permission_mode,
            tool_approval_cb=self._approve_tool_action,
            brainstorm_settings_cb=self._apply_live_brainstorm_settings,
            on_tasks_updated=lambda items: self._post_ui(lambda it=list(items): self._update_task_strip(it)),
            brain_getter=self._get_project_brain,
            on_brain_updated=lambda: self._post_ui(self._refresh_brain_drawer),
            thread_id_getter=lambda: (self._active_thread.id if self._active_thread else ""),
            preset_changed_cb=self._on_agent_preset_changed,
            allowed_mcp_servers_getter=self._get_allowed_mcp_servers,
            model_thinking_levels_getter=self._get_model_thinking_levels,
            model_supports_vision_getter=self._model_supports_vision,
        )

        self._deps_ok, self._missing_deps = self._voice.check_dependencies()
        self._init_workspace_roots()
        try:
            tk_root = self._root()
            if getattr(tk_root, "_ogui_icon_cache_bound", False) is not True:
                icons.clear_cache()
                setattr(tk_root, "_ogui_icon_cache_bound", True)
        except Exception:
            pass
        self._build()
        self.apply_theme_tags()
        self._reload_projects_and_thread()
        self._refresh_audio_devices()
        self._update_setup_banner()
        self._register_hotkey()
        self._register_mute_hotkey()

    def _post_ui(self, fn) -> bool:
        if getattr(self, "_closing", False) is True:
            return False
        try:
            if not self.winfo_exists():
                return False
            self.after(0, lambda: (getattr(self, "_closing", False) is not True) and self.winfo_exists() and fn())
            return True
        except (RuntimeError, tk.TclError):
            return False

    def destroy(self) -> None:
        self._closing = True
        if hasattr(self, "_inline_transcript_images"):
            self._inline_transcript_images.clear()
        super().destroy()

    @property
    def _manager(self) -> ModelManager:
        return self._app.model_manager

    @property
    def _client(self) -> OllamaClient:
        return self._app.client

    def _init_workspace_roots(self) -> None:
        if not config.get("brainstorm_roots_initialized"):
            existing_dir = str(config.get("brainstorm_project_dir") or "")
            roots = discover_default_workspace_roots(existing_dir)
            config.save({
                "brainstorm_workspace_roots": roots,
                "brainstorm_roots_initialized": True,
            })

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=0)
        self.grid_columnconfigure(2, weight=1)
        self.grid_columnconfigure(3, weight=0)
        self.grid_columnconfigure(4, weight=0)
        self.grid_rowconfigure(0, weight=1)

        self._build_navigator()
        self._nav_sash = SplitSash(
            self,
            on_drag_start=self._on_nav_sash_start,
            on_drag=self._on_nav_sash_drag,
            on_drag_end=self._on_nav_sash_end,
            on_reset=self._on_nav_sash_reset,
        )
        self._nav_sash.grid(row=0, column=1, sticky="nsew")

        self._build_main_studio()

        self._drawer_sash = SplitSash(
            self,
            on_drag_start=self._on_drawer_sash_start,
            on_drag=self._on_drawer_sash_drag,
            on_drag_end=self._on_drawer_sash_end,
            on_reset=self._on_drawer_sash_reset,
        )

        self._artifact_drawer = ArtifactDrawer(
            self,
            width=self._drawer_width,
            on_proceed=self._proceed_from_plan,
            on_undo=self._undo_by_id,
            on_close=self._toggle_artifact_drawer,
            on_open_brain_folder=self._open_brain_folder,
            on_delete_brain_asset=self._delete_brain_asset,
        )
        self._artifact_drawer.set_drawer_width(self._drawer_width)
        self._refresh_brain_drawer()

    def _logical_width(self) -> float:
        try:
            w = self.winfo_width()
        except Exception:
            return 0.0
        if w <= 100:
            return 0.0
        try:
            scaling = float(self._get_widget_scaling())
        except Exception:
            scaling = 1.0
        return w / max(0.4, scaling)

    def _clamp_nav_width(self, target: float) -> int:
        w = max(self.MIN_NAV, min(self.MAX_NAV, int(round(target))))
        avail = self._logical_width()
        if avail >= self.MIN_MAIN:
            sash_w = (6 if self._nav_visible else 0) + (6 if self._drawer_visible else 0)
            right_w = self._drawer_width if self._drawer_visible else 0
            max_for_main = int(avail - self.MIN_MAIN - right_w - sash_w)
            w = min(w, max(self.MIN_NAV, min(self.MAX_NAV, max_for_main)))
        return w

    def _clamp_drawer_width(self, target: float) -> int:
        w = max(self.MIN_DRAWER, min(self.MAX_DRAWER, int(round(target))))
        avail = self._logical_width()
        if avail >= self.MIN_MAIN:
            sash_w = (6 if self._nav_visible else 0) + (6 if self._drawer_visible else 0)
            left_w = self._nav_width if self._nav_visible else 0
            max_for_main = int(avail - self.MIN_MAIN - left_w - sash_w)
            w = min(w, max(self.MIN_DRAWER, min(self.MAX_DRAWER, max_for_main)))
        return w

    def _on_nav_sash_start(self) -> None:
        self._drag_start_nav_w = self._nav_width

    def _on_nav_sash_drag(self, delta: float) -> None:
        new_w = self._clamp_nav_width(self._drag_start_nav_w + delta)
        if new_w != self._nav_width:
            self._nav_width = new_w
            self._nav_panel.configure(width=new_w)

    def _on_nav_sash_end(self) -> None:
        config.save({"brainstorm_nav_width": self._nav_width})
        self._reflow_nav_labels()

    def _on_nav_sash_reset(self) -> None:
        self._nav_width = self._clamp_nav_width(self.DEFAULT_NAV)
        self._nav_panel.configure(width=self._nav_width)
        config.save({"brainstorm_nav_width": self._nav_width})
        self._reflow_nav_labels()

    def _on_drawer_sash_start(self) -> None:
        self._drag_start_drawer_w = self._drawer_width

    def _on_drawer_sash_drag(self, delta: float) -> None:
        new_w = self._clamp_drawer_width(self._drag_start_drawer_w - delta)
        if new_w != self._drawer_width:
            self._drawer_width = new_w
            self._artifact_drawer.configure(width=new_w)

    def _on_drawer_sash_end(self) -> None:
        config.save({"brainstorm_drawer_width": self._drawer_width})
        self._artifact_drawer.set_drawer_width(self._drawer_width)

    def _on_drawer_sash_reset(self) -> None:
        self._drawer_width = self._clamp_drawer_width(self.DEFAULT_DRAWER)
        self._artifact_drawer.configure(width=self._drawer_width)
        config.save({"brainstorm_drawer_width": self._drawer_width})
        self._artifact_drawer.set_drawer_width(self._drawer_width)

    def _build_navigator(self) -> None:
        self._nav_panel = ctk.CTkFrame(
            self,
            width=self._nav_width,
            corner_radius=0,
            fg_color=theme.SIDEBAR_BG,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._nav_panel.grid(row=0, column=0, sticky="nsew")
        self._nav_panel.grid_propagate(False)
        self._nav_panel.grid_columnconfigure(0, weight=1)
        self._nav_panel.grid_rowconfigure(3, weight=1)

        # Search bar
        self._nav_search_var = ctk.StringVar()
        self._nav_search_var.trace_add("write", lambda *_: self._render_nav_content())
        search_entry = ctk.CTkEntry(
            self._nav_panel,
            textvariable=self._nav_search_var,
            placeholder_text="Search projects, threads, files...",
            height=32,
            corner_radius=7,
            fg_color=theme.INPUT_BG,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            placeholder_text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION),
        )
        search_entry.grid(row=0, column=0, sticky="ew", padx=10, pady=(12, 6))
        ToolTip(
            search_entry,
            "Filter Projects, Threads & Files\n\n"
            "Type to match project names, thread titles/messages,\n"
            "or relative file paths in the active project.",
        )

        # Tab switcher: Projects | Files
        tab_bar = ctk.CTkFrame(self._nav_panel, fg_color=theme.CARD_BG, corner_radius=8)
        tab_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 6))
        tab_bar.grid_columnconfigure((0, 1), weight=1)

        self._tab_projects_btn = ctk.CTkButton(
            tab_bar,
            text="Projects",
            image=icons.get_icon("folder", 14, "on_accent"),
            compound="left",
            height=30,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._set_nav_tab("Projects"),
        )
        self._tab_projects_btn.grid(row=0, column=0, padx=3, pady=3, sticky="ew")
        ToolTip(
            self._tab_projects_btn,
            "Projects & Threads Navigator\n\n"
            "Browse local project folders and switch between\n"
            "persistent brainstorming conversations per project.",
        )

        self._tab_files_btn = ctk.CTkButton(
            tab_bar,
            text="Files",
            image=icons.get_icon("file", 14, "dim"),
            compound="left",
            height=30,
            corner_radius=6,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: self._set_nav_tab("Files"),
        )
        self._tab_files_btn.grid(row=0, column=1, padx=3, pady=3, sticky="ew")
        ToolTip(
            self._tab_files_btn,
            "Project Files & Context Picker\n\n"
            "Check files to pin into the model's context for this\n"
            "thread, or click the eye icon to preview any file right here.",
        )

        # Dynamic sub-toolbar (Projects vs Files actions)
        self._nav_toolbar = ctk.CTkFrame(self._nav_panel, fg_color="transparent")
        self._nav_toolbar.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))

        # Scrollable list area
        self._nav_scroll = ctk.CTkScrollableFrame(
            self._nav_panel,
            fg_color="transparent",
            scrollbar_button_color=theme.SURFACE,
            scrollbar_button_hover_color=theme.SURFACE_HOVER,
        )
        self._nav_scroll.grid(row=3, column=0, sticky="nsew", padx=4, pady=(0, 4))
        self._nav_scroll.grid_columnconfigure(0, weight=1)

        # Footer budget label
        self._nav_footer_lbl = ctk.CTkLabel(
            self._nav_panel,
            text="",
            font=theme.font(theme.FONT_MICRO),
            text_color=self.TEXT_DIM,
            anchor="w",
        )
        self._nav_footer_lbl.grid(row=4, column=0, sticky="ew", padx=12, pady=(2, 8))
        ToolTip(
            self._nav_footer_lbl,
            "Context Budget\n\n"
            "Shows how many pinned files and characters are sent\n"
            "alongside the compact project directory tree (max 24k chars).",
        )

    def _build_main_studio(self) -> None:
        self._main = ctk.CTkFrame(self, fg_color=self.BG, corner_radius=0)
        self._main.grid(row=0, column=2, sticky="nsew")
        self._main.grid_columnconfigure(0, weight=1)
        self._main.grid_rowconfigure(5, weight=1)

        # Hidden/moved state vars bound by BrainstormSettingsDialog & runtime helpers
        self._tools_var = ctk.BooleanVar(value=bool(config.get("brainstorm_tools_enabled")))
        self._hands_free_var = ctk.BooleanVar(value=bool(config.get("brainstorm_hands_free")))
        self._smart_turn_enabled: bool = bool(config.get("brainstorm_smart_turn"))
        self._smart_turn_var = ctk.BooleanVar(value=self._smart_turn_enabled)
        raw_patience = str(config.get("brainstorm_smart_turn_patience") or "balanced").strip().lower()
        self._smart_turn_patience: str = (
            raw_patience if raw_patience in SMART_TURN_PATIENCE_PROFILES else "balanced"
        )
        self._speak_var = ctk.BooleanVar(value=True)
        self._barge_in_var = ctk.BooleanVar(value=bool(config.get("brainstorm_barge_in")))
        self._chimes_var = ctk.BooleanVar(value=self._chimes_enabled)

        saved_eff = str(config.get("brainstorm_effort") or "Auto")
        if saved_eff not in self.EFFORT_VALUES:
            saved_eff = "Auto"
        self._effort_var = ctk.StringVar(value=saved_eff)
        saved_temp = str(config.get("brainstorm_temperature") or "").strip()
        parsed_temp = parse_temp_selection(saved_temp)
        temp_label = f"🌡 {parsed_temp:.1f}" if parsed_temp is not None else "🌡 Auto"
        if temp_label not in self.TEMP_VALUES:
            temp_label = "🌡 Auto"
        self._temp_var = ctk.StringVar(value=temp_label)
        self._planner_var = ctk.StringVar(value="Same as Active")

        saved_stt = str(config.get("brainstorm_whisper_model") or "small.en")
        if saved_stt not in WHISPER_MODELS:
            saved_stt = "small.en"
        self._whisper_model_name = saved_stt
        self._whisper_var = ctk.StringVar(value=saved_stt)

        saved_voice = str(config.get("brainstorm_kokoro_voice") or "af_heart")
        if saved_voice not in KOKORO_VOICES:
            saved_voice = "af_heart"
        self._voice_var = ctk.StringVar(value=saved_voice)

        saved_speed = float(config.get("brainstorm_speed") or 1.1)
        speed_label = f"{saved_speed:.1f}x"
        if speed_label not in self.SPEED_VALUES:
            speed_label = "1.1x"
        self._speed_var = ctk.StringVar(value=speed_label)

        saved_hk = str(config.get("brainstorm_hotkey") or "Ctrl+Alt+Space")
        if saved_hk not in self.HOTKEY_VALUES:
            saved_hk = "Ctrl+Alt+Space"
        self._hotkey_var = ctk.StringVar(value=saved_hk)

        pause_values = ["0.6s", "0.9s", "1.2s", "1.5s", "2.0s"]
        pause_label = f"{self._silence_sec:.1f}s"
        if pause_label not in pause_values:
            pause_label = "0.9s"
        self._pause_var = ctk.StringVar(value=pause_label)

        self._mic_var = ctk.StringVar(value="System Default")
        self._spk_var = ctk.StringVar(value="System Default")
        self._skills_btn = None
        self._mcp_btn = None
        self._mem_btn = None
        self._spec_btn = None

        # Row 0: Clean Top Header Bar
        top = ctk.CTkFrame(self._main, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=10, pady=(12, 6))
        top.grid_columnconfigure(6, weight=1)

        self._nav_toggle_btn = ctk.CTkButton(
            top,
            text="",
            image=icons.get_icon("panel_left", 16, "default"),
            width=32,
            height=32,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._toggle_nav_panel,
        )
        self._nav_toggle_btn.grid(row=0, column=0, padx=(0, 6), sticky="w")
        ToolTip(
            self._nav_toggle_btn,
            "Toggle Navigator Panel\n\n"
            "Show or hide the Projects, Threads & Files sidebar\n"
            "for more transcript space.",
        )

        ctk.CTkLabel(
            top,
            text="Brainstorm",
            font=theme.font(theme.FONT_SUBHEAD, "bold"),
            text_color=self.TEXT,
        ).grid(row=0, column=1, sticky="w", padx=(0, 4))

        self._model_var = ctk.StringVar(value="Select a model...")
        self._model_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._model_var,
            values=["Loading..."],
            width=185,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            dynamic_resizing=False,
            command=self._on_model_changed,
        )
        self._model_dropdown.grid(row=0, column=2, padx=(4, 4), sticky="w")
        ToolTip(
            self._model_dropdown,
            "Brainstorm Model\n\n"
            "Select which local Ollama model powers this session.\n"
            "Auto-prefers your saved brainstorm model, running model, or gemma-4.",
        )

        init_preset_obj = get_preset(self._active_preset_id) or get_preset("auto")
        init_preset_label = init_preset_obj.label if init_preset_obj is not None else "Auto"
        self._preset_var = ctk.StringVar(value=init_preset_label)
        self._preset_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._preset_var,
            values=self._preset_dropdown_values(include_custom=False),
            width=118,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            dynamic_resizing=False,
            command=self._on_preset_selected,
        )
        self._preset_dropdown.grid(row=0, column=3, padx=(0, 4), sticky="w")
        ToolTip(
            self._preset_dropdown,
            "Task Preset\n\n"
            "Tunes reasoning effort, sampling temperature, top-p, repeat penalty,\n"
            "and task guidance without reloading the model.",
        )

        self._effort_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._effort_var,
            values=self._effort_values,
            width=94,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            dynamic_resizing=False,
            command=self._on_effort_changed,
        )
        self._effort_dropdown.grid(row=0, column=4, padx=(0, 4), sticky="w")
        self._effort_tooltip = ToolTip(
            self._effort_dropdown,
            "Reasoning Effort\n\n"
            "Options adapt automatically to the selected model's\n"
            "supported thinking levels. 'Auto' inherits model config.",
        )

        self._temp_dropdown = ctk.CTkOptionMenu(
            top,
            variable=self._temp_var,
            values=self.TEMP_VALUES,
            width=86,
            height=32,
            corner_radius=8,
            fg_color=self.CARD_BG,
            button_color=theme.SURFACE,
            button_hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            dynamic_resizing=False,
            command=self._on_temp_changed,
        )
        self._temp_dropdown.grid(row=0, column=5, padx=(0, 4), sticky="w")
        ToolTip(
            self._temp_dropdown,
            "Sampling Temperature\n\n"
            "• Auto: Inherit per-model config or Ollama default.\n"
            "• 0.2–0.6: Improves deterministic tool calling.\n"
            "• 0.8–1.0: More creative, varied responses.",
        )

        self._active_ctx_badge = ctk.CTkLabel(
            top,
            text="",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.BLUE,
            anchor="w",
        )
        self._active_ctx_badge.grid(row=0, column=6, padx=4, sticky="w")
        ToolTip(
            self._active_ctx_badge,
            "Model Warm Status & Context Window\n\n"
            "Green means the model is already loaded in VRAM with that\n"
            "context window; 'Cold' means Ollama will load it on first send.",
        )

        actions = ctk.CTkFrame(top, fg_color="transparent")
        actions.grid(row=0, column=7, sticky="e")

        self._settings_btn = ctk.CTkButton(
            actions,
            text="Settings",
            image=icons.get_icon("settings", 16, "default"),
            compound="left",
            width=96,
            height=32,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._open_studio_settings,
        )
        self._settings_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            self._settings_btn,
            "Studio Settings\n\n"
            "Configure voice pipeline, audio devices, hotkeys,\n"
            "reasoning effort, Skills, MCP servers, Memory & Export.",
        )

        self._panel_btn = ctk.CTkButton(
            actions,
            text="Inspector",
            image=icons.get_icon("panel_right", 16, "default"),
            compound="left",
            width=102,
            height=32,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._toggle_artifact_drawer,
        )
        self._panel_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            self._panel_btn,
            "Toggle Inspector Panel\n\n"
            "Show or hide the right-hand Plan, Diffs, Artifacts & Brain drawer.",
        )

        self._search_btn = ctk.CTkButton(
            actions,
            text="",
            image=icons.get_icon("search", 16, "default"),
            width=32,
            height=32,
            corner_radius=7,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._toggle_search_bar,
        )
        self._search_btn.pack(side="left")
        ToolTip(self._search_btn, "Search Transcript (Ctrl+F)\n\nFind text across the active brainstorm conversation.")

        # Row 1: Single Slim Voice & Call Strip
        voice_card = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=theme.BORDER,
        )
        voice_card.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 6))
        voice_card.grid_columnconfigure(0, weight=1)

        # Optional Setup Banner (hidden once Kokoro weights are ready)
        self._setup_banner = ctk.CTkFrame(voice_card, fg_color=theme.SURFACE, corner_radius=8)
        self._setup_lbl = ctk.CTkLabel(
            self._setup_banner,
            text="",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            anchor="w",
        )
        self._setup_lbl.pack(side="left", padx=10, pady=6)

        self._setup_btn = ctk.CTkButton(
            self._setup_banner,
            text="Setup Voice Models (~340 MB)",
            image=icons.get_icon("download", 15, "on_accent"),
            compound="left",
            width=230,
            height=28,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._download_voice_models,
        )
        self._setup_btn.pack(side="right", padx=8, pady=6)
        ToolTip(
            self._setup_btn,
            "Download Local Voice Weights\n\n"
            "Downloads Kokoro ONNX v1.0 (~337 MB) for CPU TTS into\n"
            "~/.ollama_gui/voice_models/. Whisper downloads on first use.",
        )

        self._setup_progress = ctk.CTkProgressBar(self._setup_banner, width=120, height=8, progress_color=self.GREEN)
        self._setup_progress.set(0)

        voice_strip = ctk.CTkFrame(voice_card, fg_color="transparent")
        voice_strip.grid(row=1, column=0, sticky="ew", padx=10, pady=7)
        voice_strip.grid_columnconfigure(4, weight=1)

        self._call_btn = ctk.CTkButton(
            voice_strip,
            text="Start Call",
            image=icons.get_icon("phone", 16, "on_accent"),
            compound="left",
            width=116,
            height=34,
            corner_radius=8,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._toggle_voice_call,
        )
        self._call_btn.grid(row=0, column=0, padx=(0, 6))
        ToolTip(
            self._call_btn,
            "Start / End Voice Call\n\n"
            "Starts Hands-Free or Push-to-Talk voice mode and enables spoken replies.\n"
            "Click End Call to return cleanly to Text Mode.",
        )

        self._mute_btn = ctk.CTkButton(
            voice_strip,
            text="Mic On",
            image=icons.get_icon("mic", 16, "dim"),
            compound="left",
            width=98,
            height=34,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT_DIM,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            state="disabled",
            command=self._toggle_mic_mute,
        )
        self._mute_btn.grid(row=0, column=1, padx=(0, 6))
        ToolTip(
            self._mute_btn,
            "Mute / Unmute Microphone (Ctrl+M)\n\n"
            "Instantly mutes live audio capture without tearing down the call.\n"
            "Also supports your configurable global mute hotkey.",
        )

        self._talk_btn = ctk.CTkButton(
            voice_strip,
            text="Talk",
            image=icons.get_icon("mic", 16, "on_accent"),
            compound="left",
            width=96,
            height=34,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._on_talk_clicked,
        )
        self._talk_btn.grid(row=0, column=2, padx=(0, 6))
        ToolTip(
            self._talk_btn,
            "Talk / Stop / Send\n\n"
            "• Idle: Start Push-to-Talk recording.\n"
            "• Hearing Speech: Force-send current phrase immediately.\n"
            "• Thinking / Speaking: Immediately stop and interrupt.",
        )

        self._state_pill = ctk.CTkLabel(
            voice_strip,
            text="● Text Mode",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT_DIM,
            fg_color=theme.SURFACE,
            corner_radius=6,
            width=138,
            height=28,
        )
        self._state_pill.grid(row=0, column=3, padx=(0, 8))
        ToolTip(
            self._state_pill,
            "Voice & Call Pipeline Status\n\n"
            "Shows Text Mode, Ready (In Call), Muted, Hearing you...,\n"
            "Transcribing..., Thinking..., or Speaking...",
        )

        level_wrap = ctk.CTkFrame(voice_strip, fg_color="transparent")
        level_wrap.grid(row=0, column=4, sticky="ew")
        level_wrap.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(level_wrap, text="Mic", font=theme.font(theme.FONT_CAPTION), text_color=self.TEXT_DIM).grid(
            row=0, column=0, padx=(0, 6)
        )
        self._level_bar = ctk.CTkProgressBar(
            level_wrap,
            height=9,
            corner_radius=5,
            fg_color=theme.SURFACE,
            progress_color=self.GREEN,
        )
        self._level_bar.set(0.0)
        self._level_bar.grid(row=0, column=1, sticky="ew")
        ToolTip(
            self._level_bar,
            "Live Microphone Input Level\n\n"
            "Moves when your mic picks up audio during a voice call\n"
            "or Push-to-Talk. Turns amber when speech is detected.",
        )

        # Row 2: Compact Context Strip (single clean line)
        strip = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=9,
            border_width=1,
            border_color=theme.BORDER,
        )
        strip.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 6))
        strip.grid_columnconfigure(1, weight=1)

        self._active_proj_badge = ctk.CTkLabel(
            strip,
            text="💡 General",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.BLUE,
            fg_color=theme.SURFACE,
            corner_radius=6,
        )
        self._active_proj_badge.grid(row=0, column=0, padx=(8, 6), pady=5)
        ToolTip(
            self._active_proj_badge,
            "Active Project Scope\n\n"
            "Displays the selected project folder (and Git branch if available).\n"
            "Switch projects in the left navigator.",
        )

        self._active_thread_lbl = ctk.CTkLabel(
            strip,
            text="New Brainstorm",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT,
            anchor="w",
        )
        self._active_thread_lbl.grid(row=0, column=1, sticky="ew", pady=5)
        ToolTip(
            self._active_thread_lbl,
            "Active Conversation Thread\n\nAuto-titled from your first message; rename anytime in the sidebar.",
        )

        self._ctx_summary_lbl = ctk.CTkLabel(
            strip,
            text="No files pinned",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
        )
        self._ctx_summary_lbl.grid(row=0, column=2, padx=(4, 6), pady=5)
        ToolTip(
            self._ctx_summary_lbl,
            "Pinned Context Summary\n\n"
            "Number of project files and total characters injected into\n"
            "the system prompt for this thread.",
        )

        ctx_actions = ctk.CTkFrame(strip, fg_color="transparent")
        ctx_actions.grid(row=0, column=3, padx=(0, 8), pady=4, sticky="e")

        self._plan_mode_var = ctk.BooleanVar(value=self._plan_mode_enabled)
        self._plan_sw = ctk.CTkSwitch(
            ctx_actions,
            text="Plan",
            variable=self._plan_mode_var,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.TEXT,
            progress_color=self.BLUE,
            width=66,
            switch_width=30,
            switch_height=18,
            command=self._on_plan_mode_toggled,
        )
        self._plan_sw.pack(side="left", padx=(0, 8))
        ToolTip(
            self._plan_sw,
            "Plan Mode (Read-Only)\n\n"
            "Restricts tools to read-only research and asks the model for\n"
            "a step-by-step plan in the Inspector before making changes.",
        )

        self._ctx_meter_lbl = ctk.CTkLabel(
            ctx_actions,
            text="~0 / 8k · 0%",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=self.GREEN,
        )
        self._ctx_meter_lbl.pack(side="left", padx=(0, 6))
        ToolTip(
            self._ctx_meter_lbl,
            "Estimated Context Window Usage\n\n"
            "Approximate tokens in the active thread vs. the active model's\n"
            "configured num_ctx (Green < 55%, Amber 55–80%, Red > 80%).",
        )

        self._compact_btn = ctk.CTkButton(
            ctx_actions,
            text="",
            image=icons.get_icon("compress", 15, "default"),
            width=30,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._compact_now,
        )
        self._compact_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            self._compact_btn,
            "Compact Thread Now\n\n"
            "Summarizes older turns into a concise handoff while keeping\n"
            "the most recent 6 messages intact.",
        )

        self._undo_btn = ctk.CTkButton(
            ctx_actions,
            text="Undo",
            image=icons.get_icon("undo", 15, "default"),
            compound="left",
            width=72,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            state="disabled",
            command=self._on_undo_clicked,
        )
        self._undo_btn.pack(side="left")
        ToolTip(
            self._undo_btn,
            "Undo Last File Change\n\n"
            "Reverts the most recent file creation or edit made by Brainstorm tools.",
        )

        self._continue_btn = ctk.CTkButton(
            ctx_actions,
            text="Continue",
            image=icons.get_icon("play", 14, "on_accent"),
            compound="left",
            width=96,
            height=28,
            corner_radius=6,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._continue_interrupted,
        )
        ToolTip(
            self._continue_btn,
            "Continue Interrupted Reply\n\n"
            "Resumes delivering the remaining unspoken part of the last\n"
            "interrupted response without making another LLM call.",
        )

        # Row 3: Inline Search Bar (hidden until Ctrl+F / Search)
        self._search_bar = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=8,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._search_var = ctk.StringVar()
        self._search_entry = ctk.CTkEntry(
            self._search_bar,
            textvariable=self._search_var,
            placeholder_text="Search transcript...",
            height=28,
            fg_color=theme.SURFACE,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
        )
        self._search_entry.pack(side="left", fill="x", expand=True, padx=(8, 6), pady=4)
        self._search_entry.bind("<Return>", lambda _e: self._search_next())
        self._search_entry.bind("<Shift-Return>", lambda _e: self._search_prev())
        self._search_entry.bind("<Escape>", lambda _e: self._close_search_bar())

        self._search_count_lbl = ctk.CTkLabel(
            self._search_bar,
            text="0/0",
            font=theme.font(theme.FONT_CAPTION),
            text_color=self.TEXT_DIM,
            width=48,
        )
        self._search_count_lbl.pack(side="left", padx=(0, 4))
        self._search_var.trace_add(
            "write",
            lambda *_: hasattr(self, "_search_count_lbl") and self.winfo_exists() and self._run_search(),
        )

        ctk.CTkButton(
            self._search_bar,
            text="",
            image=icons.get_icon("chevron_up", 14, "default"),
            width=28,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._search_prev,
        ).pack(side="left", padx=(0, 3))

        ctk.CTkButton(
            self._search_bar,
            text="",
            image=icons.get_icon("chevron_down", 14, "default"),
            width=28,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._search_next,
        ).pack(side="left", padx=(0, 3))

        ctk.CTkButton(
            self._search_bar,
            text="",
            image=icons.get_icon("close", 14, "dim"),
            width=28,
            height=26,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._close_search_bar,
        ).pack(side="left", padx=(0, 8))

        # Row 4: Compact Live Task Checklist Strip (hidden when empty)
        self._task_strip_frame = ctk.CTkFrame(
            self._main,
            fg_color=self.CARD_BG,
            corner_radius=8,
            border_width=1,
            border_color=theme.BORDER,
        )
        self._task_strip_frame.grid_columnconfigure(0, weight=1)

        self._task_strip_lbl = ctk.CTkLabel(
            self._task_strip_frame,
            text="",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.BLUE,
            anchor="w",
        )
        self._task_strip_lbl.grid(row=0, column=0, sticky="ew", padx=(10, 6), pady=4)
        self._task_strip_tooltip = ToolTip(self._task_strip_lbl, "Live Task Checklist")

        self._task_strip_clear_btn = ctk.CTkButton(
            self._task_strip_frame,
            text="",
            image=icons.get_icon("close", 13, "dim"),
            width=24,
            height=24,
            corner_radius=5,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            command=self._clear_task_checklist,
        )
        self._task_strip_clear_btn.grid(row=0, column=1, padx=(0, 6), pady=4)
        ToolTip(self._task_strip_clear_btn, "Clear Task Checklist")

        # Row 5: Transcript Box
        self._transcript = ctk.CTkTextbox(
            self._main,
            fg_color=self.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=10,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_BODY_LG),
            wrap="word",
            state="disabled",
        )
        self._transcript.grid(row=5, column=0, sticky="nsew", padx=14, pady=(0, 6))

        # Row 6: Hybrid Text & Image Composer
        input_row = ctk.CTkFrame(self._main, fg_color="transparent")
        input_row.grid(row=6, column=0, sticky="ew", padx=14, pady=(0, 12))
        input_row.grid_columnconfigure(0, weight=1)
        self._input_row = input_row

        # Attachment chip strip (shown above input when _pending_images or _pending_files is non-empty)
        self._attach_chip_frame = ctk.CTkFrame(input_row, fg_color="transparent")
        self._shot_badge = ctk.CTkButton(
            self._attach_chip_frame,
            text="🖼 1 image ✕",
            width=104,
            height=24,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_MICRO, "bold"),
            command=self._clear_pending_screenshot,
        )
        ToolTip(self._shot_badge, "Pending Image Attachments\n\nClick to remove all attached images before sending.")

        self._file_badge = ctk.CTkButton(
            self._attach_chip_frame,
            text="📄 1 file ✕",
            width=116,
            height=24,
            corner_radius=6,
            fg_color=theme.GREEN_BTN,
            hover_color=theme.GREEN_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_MICRO, "bold"),
            command=self._clear_pending_files,
        )
        ToolTip(
            self._file_badge,
            "Pending File Attachments\n\nClick to remove attached text/code/doc files before sending.",
        )

        self._input_box = ctk.CTkTextbox(
            input_row,
            height=56,
            corner_radius=8,
            fg_color=self.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_BODY),
            wrap="word",
        )
        self._input_box.grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self._input_box.bind("<Return>", self._on_enter_pressed)
        self._input_box.bind("<KeyRelease>", self._on_input_key_release)
        self._input_box.bind("<Up>", lambda e: self._on_input_nav_key("up"))
        self._input_box.bind("<Down>", lambda e: self._on_input_nav_key("down"))
        self._input_box.bind("<Tab>", lambda e: self._on_input_nav_key("tab"))
        self._input_box.bind("<Escape>", lambda e: self._on_input_nav_key("escape"))
        self._input_box.bind("<Control-v>", self._on_paste_clipboard)
        self._input_box.bind("<Control-V>", self._on_paste_clipboard)
        self._input_box._textbox.bind("<Control-v>", self._on_paste_clipboard)
        self._input_box._textbox.bind("<Control-V>", self._on_paste_clipboard)
        self._slash_palette = SlashPalette(
            self._main,
            on_select=self._on_slash_command_selected,
            max_visible=8,
        )
        self._slash_palette.set_anchor(self._input_row)
        ToolTip(
            self._input_box,
            "Hybrid Text, File & Image Composer\n\n"
            "Type prompts or paste screenshots/files directly with Ctrl+V.\n"
            "Press Enter to send, Shift+Enter for a newline.",
        )

        self._screen_btn = ctk.CTkButton(
            input_row,
            text="",
            image=icons.get_icon("camera", 18, "default"),
            width=42,
            height=56,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            command=self._capture_screenshot,
        )
        self._screen_btn.grid(row=1, column=1, padx=(0, 4))
        ToolTip(
            self._screen_btn,
            "Attach Screen Snapshot (Vision)\n\n"
            "Captures your screen (max 1280px PNG) and attaches it to\n"
            "your next turn for vision-capable models like Gemma 4.",
        )

        self._attach_btn = ctk.CTkButton(
            input_row,
            text="",
            image=icons.get_icon("paperclip", 18, "default"),
            width=42,
            height=56,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER,
            text_color=self.TEXT,
            command=self._attach_files,
        )
        self._attach_btn.grid(row=1, column=2, padx=(0, 4))
        ToolTip(
            self._attach_btn,
            "Attach File(s) or Image(s)\n\n"
            "Attach Markdown, text, code, JSON, CSV, DOCX, or image files\n"
            "to your next turn.",
        )

        perm_label, perm_color = format_permission_pill(self._permission_mode)
        self._perm_btn = ctk.CTkButton(
            input_row,
            text=perm_label,
            width=112,
            height=56,
            corner_radius=8,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            border_width=1,
            border_color=theme.BORDER,
            text_color=perm_color,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=self._open_permissions_popover,
        )
        self._perm_btn.grid(row=1, column=3, padx=(0, 6))
        ToolTip(
            self._perm_btn,
            "Local Permissions (session override)\n\n"
            "• Request Review: Ask before commands, edits, or MCP tools.\n"
            "• Auto: Auto-allow read-only commands & reversible file edits.\n"
            "• Turbo: Run all commands and tools without prompting.",
        )

        self._send_btn = ctk.CTkButton(
            input_row,
            text="Send",
            image=icons.get_icon("send", 16, "on_accent"),
            compound="right",
            width=92,
            height=56,
            corner_radius=8,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_BODY, "bold"),
            command=self._send_text_input,
        )
        self._send_btn.grid(row=1, column=4)
        ToolTip(self._send_btn, "Send Text Message\n\nSends your typed prompt using the active project context and thread.")

        for w in (
            self,
            self._nav_panel,
            voice_card,
            self._search_entry,
            self._transcript,
            self._transcript._textbox,
            self._input_box,
            self._input_box._textbox,
        ):
            w.bind("<Control-f>", lambda _e: self._open_search_bar())
            w.bind("<Control-m>", self._on_mute_key)
            w.bind("<Control-M>", self._on_mute_key)
        top_win = self.winfo_toplevel()
        if top_win is not None:
            top_win.bind(
                "<Control-f>",
                lambda _e: self._open_search_bar() if self.winfo_exists() and self.winfo_ismapped() else None,
                add="+",
            )
            top_win.bind(
                "<Control-m>",
                lambda e: self._on_mute_key(e) if self.winfo_exists() and self.winfo_ismapped() else None,
                add="+",
            )
            top_win.bind(
                "<Control-M>",
                lambda e: self._on_mute_key(e) if self.winfo_exists() and self.winfo_ismapped() else None,
                add="+",
            )

    def apply_theme_tags(self) -> None:
        tb = self._transcript._textbox
        dark = ctk.get_appearance_mode().lower() == "dark"
        tb.tag_configure(
            "user",
            foreground="#60a5fa" if dark else "#1d4ed8",
            font=theme.tk_font(14, "bold", widget=tb),
        )
        tb.tag_configure(
            "assistant",
            foreground="#34d399" if dark else "#047857",
            font=theme.tk_font(14, "bold", widget=tb),
        )
        tb.tag_configure(
            "thinking",
            foreground="#94a3b8" if dark else "#64748b",
            font=theme.tk_font(13, slant="italic", widget=tb),
        )
        tb.tag_configure(
            "dim",
            foreground="#94a3b8" if dark else "#64748b",
            font=theme.tk_font(12, widget=tb),
        )
        tb.tag_configure(
            "error",
            foreground="#f87171" if dark else "#dc2626",
            font=theme.tk_font(13, "bold", widget=tb),
        )
        tb.tag_configure(
            "code",
            foreground="#e2e8f0" if dark else "#0f172a",
            background="#1e293b" if dark else "#e2e8f0",
            font=theme.tk_font(13, mono=True, widget=tb),
        )
        MarkdownTranscriptHelper.apply_theme_tags(tb, dark)
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.apply_theme_tags()

    # ------------------------------------------------------------------
    # Left Navigator: Projects, Threads & Files
    # ------------------------------------------------------------------

    def _toggle_nav_panel(self) -> None:
        self._nav_visible = not self._nav_visible
        if self._nav_visible:
            self._nav_panel.grid(row=0, column=0, sticky="nsew")
            self._nav_sash.grid(row=0, column=1, sticky="nsew")
        else:
            self._nav_panel.grid_forget()
            self._nav_sash.grid_forget()

    def _set_nav_tab(self, tab: str) -> None:
        self._nav_tab = tab
        if tab == "Projects":
            self._tab_projects_btn.configure(
                fg_color=theme.BLUE_BTN,
                text_color="#ffffff",
                image=icons.get_icon("folder", 14, "on_accent"),
            )
            self._tab_files_btn.configure(
                fg_color="transparent",
                text_color=self.TEXT_DIM,
                image=icons.get_icon("file", 14, "dim"),
            )
        else:
            self._tab_files_btn.configure(
                fg_color=theme.BLUE_BTN,
                text_color="#ffffff",
                image=icons.get_icon("file", 14, "on_accent"),
            )
            self._tab_projects_btn.configure(
                fg_color="transparent",
                text_color=self.TEXT_DIM,
                image=icons.get_icon("folder", 14, "dim"),
            )
        self._render_nav_content()

    def _nav_char_budget(self) -> int:
        return max(16, int((self._nav_width - 100) / 7.2))

    def _reflow_nav_labels(self) -> None:
        budget = self._nav_char_budget()
        for widget, kind, raw_text in list(self._nav_label_refs):
            try:
                if not widget.winfo_exists():
                    continue
            except Exception:
                continue
            if kind == "file":
                widget.configure(text=truncate_path_smart(raw_text, budget))
            else:
                widget.configure(text=truncate(raw_text, max(14, budget)))

    def _open_files_tab(self) -> None:
        if not self._nav_visible:
            self._toggle_nav_panel()
        self._set_nav_tab("Files")

    def _reload_projects_and_thread(self) -> None:
        roots = list(config.get("brainstorm_workspace_roots") or [])
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        self._projects = list_projects(roots, pinned)

        # Validate active project still exists
        if self._active_project_path and not Path(self._active_project_path).is_dir():
            self._active_project_path = ""
            config.save({"brainstorm_active_project": ""})

        # Restore active thread or create/select one for the active project
        saved_tid = str(config.get("brainstorm_active_thread_id") or "")
        thread = self._store.get_thread(saved_tid) if saved_tid else None
        if thread and os.path.normcase(thread.project_path or "") == os.path.normcase(self._active_project_path or ""):
            self._active_thread = thread
        else:
            existing = self._store.list_threads(project_path=self._active_project_path)
            if existing:
                self._active_thread = existing[0]
            else:
                self._active_thread = self._store.create_thread(
                    project_path=self._active_project_path,
                    model=self._display_to_model.get(self._model_var.get(), ""),
                )
            config.save({"brainstorm_active_thread_id": self._active_thread.id})

        self._refresh_project_files()
        self._rebuild_context()
        proj_cfg = config.get_project_brainstorm_settings(self._active_project_path)
        proj_preset = proj_cfg.get("preset")
        if proj_preset and get_preset(str(proj_preset)) is not None:
            self._apply_preset(str(proj_preset), persist_global=False, persist_project=False)
        elif self._active_preset_id != "auto":
            self._apply_preset(self._active_preset_id, persist_global=False, persist_project=False)
        self._render_active_thread()
        self._set_nav_tab(self._nav_tab)

    def _get_project_brain(self) -> ProjectBrain:
        return ProjectBrain(getattr(self, "_active_project_path", ""))

    def _refresh_brain_drawer(self) -> None:
        drawer = getattr(self, "_artifact_drawer", None)
        if drawer is None:
            return
        try:
            if not drawer.winfo_exists():
                return
            assets = self._get_project_brain().list_assets(limit=200)
            drawer.set_brain_assets(assets)
        except Exception:
            pass

    def _open_brain_folder(self) -> None:
        try:
            brain = self._get_project_brain()
            brain.base_dir.mkdir(parents=True, exist_ok=True)
            if not brain.base_dir.is_dir():
                return
            target = str(brain.base_dir)
            if sys.platform == "win32":
                os.startfile(target)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target])
            else:
                subprocess.Popen(["xdg-open", target])
        except Exception:
            pass

    def _delete_brain_asset(self, asset_id: str) -> None:
        try:
            self._get_project_brain().delete_asset(asset_id)
        except Exception:
            pass
        self._refresh_brain_drawer()

    def _refresh_project_files(self) -> None:
        if self._active_project_path and Path(self._active_project_path).is_dir():
            self._project_files = list_project_files(self._active_project_path)
        else:
            self._project_files = []
        self._refresh_brain_drawer()

    def _flush_project_files_refresh(self) -> None:
        self._files_refresh_queued = False
        if not self.winfo_exists():
            return
        self._refresh_project_files()
        self._rebuild_context()
        if getattr(self, "_nav_tab", "") == "Files":
            self._render_nav_content()

    def _render_nav_content(self) -> None:
        self._nav_label_refs.clear()
        self._file_row_widgets.clear()
        self._files_actions_var = None
        self._files_actions_menu = None
        for w in self._nav_toolbar.winfo_children():
            w.destroy()
        for w in self._nav_scroll.winfo_children():
            w.destroy()

        if self._nav_tab == "Projects":
            self._render_projects_tab()
        else:
            self._render_files_tab()
        self._update_context_labels()

    def _render_projects_tab(self) -> None:
        add_proj_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ Project",
            width=82,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._add_single_project,
        )
        add_proj_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            add_proj_btn,
            "Add a Single Project Folder\n\n"
            "Pick a specific game or app repo (e.g. G:\\DevProjects\\my_game) to brainstorm on directly.",
        )

        add_root_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ Workspace",
            width=100,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._add_workspace_root,
        )
        add_root_btn.pack(side="left", padx=(0, 4))
        ToolTip(
            add_root_btn,
            "Add a Workspace Parent Directory\n\n"
            "Pick a folder that contains multiple projects (e.g. G:\\DevProjects) to auto-discover every project inside it.",
        )

        rescan_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="",
            image=icons.get_icon("refresh", 14, "default"),
            width=28,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=self._rescan_projects,
        )
        rescan_btn.pack(side="right")
        ToolTip(rescan_btn, "Rescan Projects\n\nRefresh discovered folders and Git branch names from disk.")

        q = self._nav_search_var.get().strip().lower()
        active_norm = os.path.normcase(self._active_project_path or "")

        # General pseudo-project
        gen_threads = self._store.list_threads(project_path="", query=q)
        if not q or "general" in q or gen_threads:
            self._render_project_group(
                name="General",
                path="",
                icon="💡",
                git_branch="",
                pinned=False,
                is_active=(active_norm == ""),
                threads=gen_threads,
                show_threads=(active_norm == "" or bool(q)),
                is_general=True,
            )

        for proj in self._projects:
            p_norm = os.path.normcase(proj.path)
            is_active = p_norm == active_norm
            threads = self._store.list_threads(project_path=proj.path, query=q)
            if q and q not in proj.name.lower() and not threads:
                continue
            self._render_project_group(
                name=proj.name,
                path=proj.path,
                icon=proj.icon,
                git_branch=proj.git_branch,
                pinned=proj.pinned,
                is_active=is_active,
                threads=threads,
                show_threads=(is_active or bool(q)),
                is_general=False,
            )

    def _render_project_group(
        self,
        *,
        name: str,
        path: str,
        icon: str,
        git_branch: str,
        pinned: bool,
        is_active: bool,
        threads: list[BrainstormThread],
        show_threads: bool,
        is_general: bool,
    ) -> None:
        hdr = ctk.CTkFrame(
            self._nav_scroll,
            fg_color=theme.NAV_ACTIVE_BG if is_active else "transparent",
            corner_radius=7,
            height=34,
        )
        hdr.pack(fill="x", padx=2, pady=(2, 1))
        hdr.pack_propagate(False)

        budget = max(14, self._nav_char_budget())
        raw_proj_label = f"{icon} {name}"
        display = truncate(raw_proj_label, budget)
        title_btn = ctk.CTkButton(
            hdr,
            text=display,
            anchor="w",
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER if not is_active else theme.NAV_ACTIVE_BG,
            text_color=theme.NAV_ACTIVE_TEXT if is_active else self.TEXT,
            font=theme.font(theme.FONT_BODY, "bold" if is_active else "normal"),
            height=30,
            command=lambda p=path: self._select_project(p),
        )
        title_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
        self._nav_label_refs.append((title_btn, "project", raw_proj_label))
        tip_txt = f"{name}\n\nClick to select project and view its threads."
        if path:
            tip_txt += f"\nPath: {path}"
        if git_branch:
            tip_txt += f"\nBranch: {git_branch}"
        ToolTip(title_btn, tip_txt)

        btn_tone = "on_accent" if is_active else "dim"
        if not is_general:
            open_btn = ctk.CTkButton(
                hdr,
                text="",
                image=icons.get_icon("folder_open", 14, btn_tone),
                width=26,
                height=26,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda p=path: self._open_in_explorer(p),
            )
            open_btn.pack(side="right", padx=(0, 2))
            ToolTip(open_btn, "Open in File Explorer")

            pin_btn = ctk.CTkButton(
                hdr,
                text="",
                image=icons.get_icon("pin_filled" if pinned else "pin", 14, "amber" if pinned else btn_tone),
                width=26,
                height=26,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda p=path: self._toggle_pin_project(p),
            )
            pin_btn.pack(side="right", padx=(0, 1))
            ToolTip(pin_btn, "Unpin project" if pinned else "Pin project to top")

        new_btn = ctk.CTkButton(
            hdr,
            text="",
            image=icons.get_icon("plus", 14, btn_tone),
            width=26,
            height=26,
            corner_radius=4,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda p=path: self._create_new_thread(p),
        )
        new_btn.pack(side="right", padx=(0, 1))
        ToolTip(new_btn, f"New Brainstorm thread in {name}")

        if not show_threads:
            return

        if not threads:
            empty_lbl = ctk.CTkLabel(
                self._nav_scroll,
                text="   No threads yet — click +",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                anchor="w",
            )
            empty_lbl.pack(fill="x", padx=12, pady=(0, 4))
            return

        active_tid = self._active_thread.id if self._active_thread else ""
        for t in threads:
            is_cur = t.id == active_tid
            row = ctk.CTkFrame(
                self._nav_scroll,
                fg_color=theme.SURFACE if is_cur else "transparent",
                corner_radius=6,
                height=30,
            )
            row.pack(fill="x", padx=(14, 4), pady=1)
            row.pack_propagate(False)

            prefix = "★ " if t.pinned else "• "
            raw_thread_label = f"{prefix}{t.title}"
            t_btn = ctk.CTkButton(
                row,
                text=truncate(raw_thread_label, budget),
                anchor="w",
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT if is_cur else self.TEXT_DIM,
                font=theme.font(theme.FONT_CAPTION, "bold" if is_cur else "normal"),
                height=26,
                command=lambda tid=t.id: self._select_thread(tid),
            )
            t_btn.pack(side="left", fill="x", expand=True, padx=(2, 0))
            self._nav_label_refs.append((t_btn, "thread", raw_thread_label))
            rel = format_relative_time(t.updated_at or t.created_at)
            ToolTip(t_btn, f"{t.title}\nUpdated {rel} · {len(t.messages)} msgs")

            del_btn = ctk.CTkButton(
                row,
                text="",
                image=icons.get_icon("trash", 13, "dim"),
                width=24,
                height=24,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda tid=t.id, ttl=t.title: self._confirm_delete_thread(tid, ttl),
            )
            del_btn.pack(side="right", padx=(0, 1))
            ToolTip(del_btn, "Delete thread")

            ren_btn = ctk.CTkButton(
                row,
                text="",
                image=icons.get_icon("edit", 13, "dim"),
                width=24,
                height=24,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda tid=t.id, ttl=t.title: self._rename_thread(tid, ttl),
            )
            ren_btn.pack(side="right")
            ToolTip(ren_btn, "Rename thread")

            pin_t_btn = ctk.CTkButton(
                row,
                text="",
                image=icons.get_icon("star_filled" if t.pinned else "star", 13, "amber" if t.pinned else "dim"),
                width=24,
                height=24,
                corner_radius=4,
                fg_color="transparent",
                hover_color=theme.SURFACE_HOVER,
                command=lambda tid=t.id: self._toggle_pin_thread(tid),
            )
            pin_t_btn.pack(side="right")
            ToolTip(pin_t_btn, "Unpin thread" if t.pinned else "Pin thread to top")

    def _files_actions_label(self) -> str:
        n = len(self._selected_files)
        return f"Actions ({n})" if n > 0 else "Actions"

    def _render_files_tab(self) -> None:
        add_file_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="+ File",
            width=52,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._add_external_file,
        )
        add_file_btn.pack(side="left", padx=(0, 3))
        ToolTip(add_file_btn, "Attach External File\n\nPin any file from outside the active project into context.")

        ide_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="IDE",
            image=icons.get_icon("code", 13, "default"),
            compound="left",
            width=52,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._open_active_in_ide,
        )
        ide_btn.pack(side="left", padx=(0, 3))
        ToolTip(ide_btn, "Open in VSCode\n\nLaunches the active project folder in VSCode (or Explorer if code CLI is missing).")

        actions_var = ctk.StringVar(value=self._files_actions_label())
        self._files_actions_var = actions_var
        actions_menu = ctk.CTkOptionMenu(
            self._nav_toolbar,
            variable=actions_var,
            values=[
                "Add to Context (Pin)",
                "Remove from Context (Unpin)",
                "Rename File...",
                "Delete File(s)...",
                "Clear Selection",
            ],
            width=98,
            height=28,
            corner_radius=6,
            dynamic_resizing=False,
            fg_color=theme.SURFACE,
            button_color=theme.SURFACE_HOVER,
            button_hover_color=theme.BLUE,
            text_color=self.TEXT,
            font=theme.font(theme.FONT_CAPTION),
            command=self._on_files_action_selected,
        )
        actions_menu.pack(side="left", padx=(0, 3))
        self._files_actions_menu = actions_menu
        ToolTip(
            actions_menu,
            "Batch File Actions\n\n"
            "Select files with checkboxes, then pin, unpin, rename, or delete them.",
        )

        refresh_btn = ctk.CTkButton(
            self._nav_toolbar,
            text="",
            image=icons.get_icon("refresh", 14, "default"),
            width=26,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=self.TEXT,
            command=lambda: (self._refresh_project_files(), self._rebuild_context(), self._render_nav_content()),
        )
        refresh_btn.pack(side="right")
        ToolTip(refresh_btn, "Refresh File List\n\nRescans the active project directory for newly added files.")

        pinned = list(self._active_thread.pinned_files) if self._active_thread else []
        pinned_set = set(pinned)
        q = self._nav_search_var.get().strip().lower()
        self._git_status_map = get_git_status_map(self._active_project_path) if self._active_project_path else {}

        # External absolute files first
        ext_files = [f for f in pinned if Path(f).is_absolute()]
        rel_files = [f for f in self._project_files if not q or q in f.lower()]

        if not self._active_project_path and not ext_files:
            ctk.CTkLabel(
                self._nav_scroll,
                text="Select a project in the\nProjects tab, or click + File\nto attach context files.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
                justify="center",
            ).pack(pady=30, padx=10)
            return

        shown_count = 0
        for abs_fp in ext_files:
            if q and q not in abs_fp.lower():
                continue
            self._render_file_row(abs_fp, Path(abs_fp).name, True, Path(abs_fp))
            shown_count += 1

        for rel in rel_files[:160]:
            full = Path(self._active_project_path) / rel
            self._render_file_row(rel, rel, rel in pinned_set, full)
            shown_count += 1

        if shown_count == 0:
            ctk.CTkLabel(
                self._nav_scroll,
                text="No matching files found.",
                font=theme.font(theme.FONT_CAPTION),
                text_color=self.TEXT_DIM,
            ).pack(pady=24)

    def _render_file_row(self, key_path: str, display_label: str, is_pinned: bool, full_path: Path) -> None:
        row = ctk.CTkFrame(self._nav_scroll, fg_color="transparent", height=30)
        row.pack(fill="x", padx=4, pady=1)
        row.pack_propagate(False)

        is_image = (
            Path(display_label).suffix.lower() in IMAGE_EXTS
            or full_path.suffix.lower() in IMAGE_EXTS
        )
        budget = self._nav_char_budget()

        eye_btn = ctk.CTkButton(
            row,
            text="",
            image=icons.get_icon("eye", 15, "dim"),
            width=26,
            height=26,
            corner_radius=4,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda fp=full_path, lbl=display_label: self._preview_file(fp, lbl),
        )
        eye_btn.pack(side="right")
        ToolTip(eye_btn, f"Preview {display_label}\n\nOpen a read-only viewer for this file.")

        pin_btn = ctk.CTkButton(
            row,
            text="",
            image=icons.get_icon("pin_filled", 14, "amber") if is_pinned else icons.get_icon("pin", 14, "dim"),
            width=26,
            height=26,
            corner_radius=4,
            fg_color="transparent",
            hover_color=theme.SURFACE_HOVER,
            command=lambda kp=key_path: self._toggle_pinned_file(kp),
        )
        pin_btn.pack(side="right", padx=(0, 1))
        ToolTip(
            pin_btn,
            f"Unpin {display_label} from Context"
            if is_pinned
            else f"Pin {display_label} to Context",
        )

        git_lbl = None
        git_code = self._git_status_map.get(key_path, "")
        if git_code:
            badge_color = self.AMBER
            if git_code in ("A", "?", "??"):
                badge_color = self.GREEN
            elif git_code == "D":
                badge_color = self.RED
            elif git_code == "R":
                badge_color = self.BLUE
            git_lbl = ctk.CTkLabel(
                row,
                text=git_code[:2],
                font=theme.font(theme.FONT_MICRO, "bold", mono=True),
                text_color=badge_color,
                width=20,
            )
            git_lbl.pack(side="right", padx=(0, 2))
            ToolTip(git_lbl, f"Git Status: {git_code}")

        img_badge = None
        if is_image:
            img_badge = ctk.CTkLabel(
                row,
                text="",
                image=icons.get_icon("image", 14, "blue"),
                width=18,
            )
            img_badge.pack(side="left", padx=(0, 3))

        var = ctk.BooleanVar(value=(key_path in self._selected_files))
        cb = ctk.CTkCheckBox(
            row,
            text=truncate_path_smart(display_label, budget),
            variable=var,
            height=26,
            checkbox_width=18,
            checkbox_height=18,
            corner_radius=4,
            font=theme.font(theme.FONT_BODY),
            text_color=self.TEXT if is_pinned else self.TEXT_DIM,
            fg_color=self.BLUE,
            border_color=theme.BORDER_STRONG,
            command=lambda kp=key_path, v=var: self._toggle_file_selection(kp, bool(v.get())),
        )
        cb.pack(side="left", fill="x", expand=True)
        self._nav_label_refs.append((cb, "file", display_label))
        self._file_row_widgets[key_path] = (cb, pin_btn)
        ToolTip(
            cb,
            f"{display_label}\n\nSelect for batch actions, click the pin icon for 1-click context pinning, "
            "or right-click for file options.",
        )

        def _on_rclick(ev: Any, kp=key_path, lbl=display_label, fp=full_path) -> None:
            self._show_file_context_menu(ev, kp, lbl, fp)

        bind_targets: list[Any] = [row, cb, *cb.winfo_children()]
        if img_badge is not None:
            bind_targets.append(img_badge)
        if git_lbl is not None:
            bind_targets.append(git_lbl)
        for target in bind_targets:
            try:
                target.bind("<Button-3>", _on_rclick)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Project / Thread / File Actions
    # ------------------------------------------------------------------

    def _add_workspace_root(self) -> None:
        chosen = filedialog.askdirectory(title="Select Parent Folder Containing Projects (e.g. G:\\DevProjects)")
        if not chosen:
            return
        roots = list(config.get("brainstorm_workspace_roots") or [])
        if chosen not in roots:
            roots.append(chosen)
            config.save({"brainstorm_workspace_roots": roots})
        self._rescan_projects()

    def _add_single_project(self) -> None:
        chosen = filedialog.askdirectory(title="Select Project Folder to Add")
        if not chosen:
            return
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        if chosen not in pinned:
            pinned.append(chosen)
            config.save({"brainstorm_pinned_projects": pinned})
        self._rescan_projects()
        self._select_project(chosen)

    def _rescan_projects(self) -> None:
        roots = list(config.get("brainstorm_workspace_roots") or [])
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        self._projects = list_projects(roots, pinned)
        self._refresh_project_files()
        self._render_nav_content()

    def _toggle_pin_project(self, path: str) -> None:
        pinned = list(config.get("brainstorm_pinned_projects") or [])
        target = os.path.normcase(path)
        existing = [p for p in pinned if os.path.normcase(p) == target]
        if existing:
            pinned = [p for p in pinned if os.path.normcase(p) != target]
        else:
            pinned.append(path)
        config.save({"brainstorm_pinned_projects": pinned})
        self._rescan_projects()

    def _open_in_explorer(self, path: str) -> None:
        if not path or not Path(path).exists():
            return
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    def _open_active_in_ide(self) -> None:
        if not self._active_project_path or not Path(self._active_project_path).exists():
            return
        code_bin = shutil.which("code")
        if code_bin:
            try:
                subprocess.Popen([code_bin, self._active_project_path])
                return
            except Exception:
                pass
        self._open_in_explorer(self._active_project_path)

    def _select_project(self, path: str) -> None:
        self._voice_session_gen += 1
        self._interrupt_all()
        self._plan_state = None
        if hasattr(self, "_selected_files"):
            self._selected_files.clear()
        if hasattr(self, "_tool_call_records"):
            self._tool_call_records.clear()
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.clear()
        self._active_project_path = path
        config.save({"brainstorm_active_project": path})
        existing = self._store.list_threads(project_path=path)
        if existing:
            self._active_thread = existing[0]
        else:
            self._active_thread = self._store.create_thread(
                project_path=path,
                model=self._display_to_model.get(self._model_var.get(), ""),
            )
        config.save({"brainstorm_active_thread_id": self._active_thread.id})
        proj_cfg = config.get_project_brainstorm_settings(path)
        proj_preset = proj_cfg.get("preset")
        if proj_preset and get_preset(str(proj_preset)) is not None:
            self._apply_preset(str(proj_preset), persist_global=True, persist_project=False)
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _create_new_thread(self, project_path: str) -> None:
        self._voice_session_gen += 1
        self._interrupt_all()
        self._plan_state = None
        if hasattr(self, "_tool_call_records"):
            self._tool_call_records.clear()
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.clear()
        self._active_project_path = project_path
        config.save({"brainstorm_active_project": project_path})
        self._active_thread = self._store.create_thread(
            project_path=project_path,
            model=self._display_to_model.get(self._model_var.get(), ""),
            pinned_files=default_pinned_files(project_path),
        )
        config.save({"brainstorm_active_thread_id": self._active_thread.id})
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _select_thread(self, thread_id: str) -> None:
        t = self._store.get_thread(thread_id)
        if not t:
            return
        self._voice_session_gen += 1
        self._interrupt_all()
        self._plan_state = None
        if hasattr(self, "_tool_call_records"):
            self._tool_call_records.clear()
        self._clear_task_checklist()
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.clear()
        if os.path.normcase(t.project_path or "") != os.path.normcase(self._active_project_path or ""):
            if hasattr(self, "_selected_files"):
                self._selected_files.clear()
        self._active_thread = t
        self._active_project_path = t.project_path
        config.save({
            "brainstorm_active_project": t.project_path,
            "brainstorm_active_thread_id": t.id,
        })
        if t.model and t.model in self._model_to_display:
            self._model_var.set(self._model_to_display[t.model])
            self._active_model_name = t.model
        proj_cfg = config.get_project_brainstorm_settings(t.project_path)
        proj_preset = proj_cfg.get("preset")
        if proj_preset and get_preset(str(proj_preset)) is not None:
            self._apply_preset(str(proj_preset), persist_global=True, persist_project=False)
        self._refresh_project_files()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _rename_thread(self, thread_id: str, current_title: str) -> None:
        dlg = ctk.CTkInputDialog(text=f"Rename thread (currently '{current_title}'):", title="Rename Thread")
        new_title = dlg.get_input()
        if not new_title or not new_title.strip():
            return
        updated = self._store.update_thread(thread_id, title=new_title.strip())
        if updated and self._active_thread and self._active_thread.id == thread_id:
            self._active_thread = updated
            self._update_context_labels()
        self._render_nav_content()

    def _toggle_pin_thread(self, thread_id: str) -> None:
        self._store.toggle_pin_thread(thread_id)
        if self._active_thread and self._active_thread.id == thread_id:
            self._active_thread = self._store.get_thread(thread_id)
        self._render_nav_content()

    def _confirm_delete_thread(self, thread_id: str, title: str) -> None:
        ConfirmationDialog(
            self,
            title="Delete Thread",
            message=f"Delete brainstorm thread '{title}'?\n\nThis cannot be undone.",
            confirm_text="Delete",
            on_confirm=lambda: self._do_delete_thread(thread_id),
            danger=True,
        )

    def _do_delete_thread(self, thread_id: str) -> None:
        was_active = self._active_thread is not None and self._active_thread.id == thread_id
        self._store.delete_thread(thread_id)
        if was_active:
            if hasattr(self, "_tool_call_records"):
                self._tool_call_records.clear()
            remaining = self._store.list_threads(project_path=self._active_project_path)
            if remaining:
                self._active_thread = remaining[0]
            else:
                self._active_thread = self._store.create_thread(
                    project_path=self._active_project_path,
                    model=self._display_to_model.get(self._model_var.get(), ""),
                )
            config.save({"brainstorm_active_thread_id": self._active_thread.id})
            self._rebuild_context()
            self._render_active_thread()
        self._render_nav_content()

    def _add_external_file(self) -> None:
        chosen = filedialog.askopenfilename(title="Attach External File to Thread Context")
        if not chosen or not self._active_thread:
            return
        files = list(self._active_thread.pinned_files)
        if chosen not in files:
            files.append(chosen)
            self._active_thread = self._store.update_thread(self._active_thread.id, pinned_files=files)
        self._rebuild_context()
        self._render_nav_content()

    def _ensure_active_thread(self) -> BrainstormThread:
        if self._active_thread is None:
            self._active_thread = self._store.create_thread(
                project_path=self._active_project_path,
                model=self._display_to_model.get(self._model_var.get(), ""),
            )
            config.save({"brainstorm_active_thread_id": self._active_thread.id})
        return self._active_thread

    def _toggle_file_selection(self, key_path: str, selected: bool) -> None:
        if selected:
            self._selected_files.add(key_path)
        else:
            self._selected_files.discard(key_path)
        if self._files_actions_var is not None:
            self._files_actions_var.set(self._files_actions_label())

    def _on_files_action_selected(self, choice: str) -> None:
        try:
            if choice == "Add to Context (Pin)":
                self._files_action_pin(list(self._selected_files))
            elif choice == "Remove from Context (Unpin)":
                self._files_action_unpin(list(self._selected_files))
            elif choice == "Rename File...":
                if not self._selected_files:
                    self._append_text("ℹ Select a file first to rename.\n", "dim")
                elif len(self._selected_files) > 1:
                    self._append_text("ℹ Select a single file to rename.\n", "dim")
                else:
                    self._files_action_rename(next(iter(self._selected_files)))
            elif choice == "Delete File(s)...":
                self._files_action_delete(list(self._selected_files))
            elif choice == "Clear Selection":
                self._selected_files.clear()
                if self._nav_tab == "Files":
                    self._render_nav_content()
        finally:
            if self._files_actions_var is not None:
                self._files_actions_var.set(self._files_actions_label())

    def _files_action_pin(self, paths: list[str]) -> None:
        targets = [p for p in (paths or []) if p]
        if not targets:
            self._append_text("ℹ Select one or more files first.\n", "dim")
            return
        thread = self._ensure_active_thread()
        files = list(thread.pinned_files)
        changed = False
        for kp in targets:
            if kp not in files:
                files.append(kp)
                changed = True
        if changed:
            updated = self._store.update_thread(thread.id, pinned_files=files)
            if updated:
                self._active_thread = updated
        self._rebuild_context()
        if self._nav_tab == "Files":
            self._render_nav_content()
        else:
            self._update_context_labels()

    def _files_action_unpin(self, paths: list[str]) -> None:
        targets = {p for p in (paths or []) if p}
        if not targets:
            self._append_text("ℹ Select one or more files first.\n", "dim")
            return
        thread = self._ensure_active_thread()
        files = [kp for kp in thread.pinned_files if kp not in targets]
        if len(files) != len(thread.pinned_files):
            updated = self._store.update_thread(thread.id, pinned_files=files)
            if updated:
                self._active_thread = updated
        self._rebuild_context()
        if self._nav_tab == "Files":
            self._render_nav_content()
        else:
            self._update_context_labels()

    def _files_action_rename(self, rel_path: str) -> None:
        if not rel_path:
            self._append_text("ℹ Select a file first to rename.\n", "dim")
            return
        if Path(rel_path).is_absolute():
            self._append_text(
                f"⚠ Cannot rename external file '{Path(rel_path).name}' outside the active project.\n\n",
                "error",
            )
            return
        if not self._active_project_path or not Path(self._active_project_path).is_dir():
            self._append_text("⚠ Select an active project before renaming project files.\n\n", "error")
            return
        _RenameFileDialog(
            self,
            rel_path=rel_path,
            current_name=Path(rel_path).name,
            on_submit=lambda new_name, rp=rel_path: self._perform_file_rename(rp, new_name),
        )

    def _perform_file_rename(self, rel_path: str, new_name: str) -> tuple[bool, str, str]:
        ok, new_rel, msg = rename_project_file(self._active_project_path, rel_path, new_name)
        if not ok:
            self._append_text(f"⚠ Rename failed: {msg}\n\n", "error")
            return (False, "", msg)

        if rel_path in self._selected_files:
            self._selected_files.discard(rel_path)
            self._selected_files.add(new_rel)

        if self._active_thread and rel_path in self._active_thread.pinned_files:
            new_pinned: list[str] = []
            for p in self._active_thread.pinned_files:
                candidate = new_rel if p == rel_path else p
                if candidate not in new_pinned:
                    new_pinned.append(candidate)
            updated = self._store.update_thread(self._active_thread.id, pinned_files=new_pinned)
            if updated:
                self._active_thread = updated

        self._refresh_project_files()
        self._rebuild_context()
        if self._nav_tab == "Files":
            self._render_nav_content()
        else:
            self._update_context_labels()
        self._append_text(f"✏ Renamed {rel_path} → {new_rel}\n", "dim")
        return (True, new_rel, msg)

    def _files_action_delete(self, paths: list[str]) -> None:
        targets = [p for p in (paths or []) if p]
        if not targets:
            self._append_text("ℹ Select one or more files first.\n", "dim")
            return
        project_paths = [p for p in targets if not Path(p).is_absolute()]
        external_paths = [p for p in targets if Path(p).is_absolute()]
        if not project_paths:
            self._append_text(
                "⚠ External pinned files outside the active project cannot be deleted from disk "
                "(use Unpin to remove from context).\n\n",
                "error",
            )
            return
        if not self._active_project_path or not Path(self._active_project_path).is_dir():
            self._append_text("⚠ Select an active project before deleting project files.\n\n", "error")
            return

        preview_names = [truncate_path_smart(p, 32) for p in project_paths[:3]]
        listed = ", ".join(preview_names)
        if len(project_paths) > 3:
            listed += f" (+{len(project_paths) - 3} more)"
        recycle_note = (
            "Files will be moved to the Windows Recycle Bin."
            if sys.platform == "win32"
            else "Files will be permanently deleted from disk."
        )
        msg = f"Delete {len(project_paths)} project file(s): {listed}?\n\n{recycle_note}"
        if external_paths:
            msg += f"\n({len(external_paths)} external pinned file(s) will be skipped.)"

        ConfirmationDialog(
            self,
            title="Delete File" if len(project_paths) == 1 else f"Delete {len(project_paths)} Files",
            message=msg,
            confirm_text="Delete",
            on_confirm=lambda pp=list(project_paths), ep=list(external_paths): self._perform_file_delete(pp, ep),
            danger=True,
        )

    def _perform_file_delete(self, project_paths: list[str], external_paths: list[str] | None = None) -> None:
        deleted, failed = delete_project_files(self._active_project_path, project_paths)
        deleted_set = set(deleted)
        if deleted_set:
            self._selected_files.difference_update(deleted_set)
            if self._active_thread:
                new_pinned = [p for p in self._active_thread.pinned_files if p not in deleted_set]
                if len(new_pinned) != len(self._active_thread.pinned_files):
                    updated = self._store.update_thread(self._active_thread.id, pinned_files=new_pinned)
                    if updated:
                        self._active_thread = updated

        if deleted:
            summary = ", ".join(deleted[:5])
            if len(deleted) > 5:
                summary += f" (+{len(deleted) - 5} more)"
            self._append_text(f"🗑 Deleted {len(deleted)} file(s): {summary}\n", "dim")
        if external_paths:
            self._append_text(
                f"ℹ Skipped {len(external_paths)} external file(s) outside the active project.\n",
                "dim",
            )
        for fp, err in failed:
            self._append_text(f"⚠ Failed to delete '{fp}': {err}\n", "error")

        self._refresh_project_files()
        self._rebuild_context()
        if self._nav_tab == "Files":
            self._render_nav_content()
        else:
            self._update_context_labels()

    def _build_file_context_menu(self, key_path: str, display_label: str, full_path: Path) -> tk.Menu:
        menu = tk.Menu(self, tearoff=0)
        currently_pinned = bool(
            self._active_thread and key_path in self._active_thread.pinned_files
        )
        menu.add_command(
            label="Unpin from Context" if currently_pinned else "Pin to Context",
            command=lambda kp=key_path, target=(not currently_pinned): self._toggle_pinned_file(kp, target),
        )
        menu.add_command(
            label="Preview",
            command=lambda fp=full_path, lbl=display_label: self._preview_file(fp, lbl),
        )
        if not Path(key_path).is_absolute():
            menu.add_separator()
            menu.add_command(
                label="Rename…",
                command=lambda kp=key_path: self._files_action_rename(kp),
            )
            menu.add_command(
                label="Delete…",
                command=lambda kp=key_path: self._files_action_delete([kp]),
            )
        return menu

    def _show_file_context_menu(self, event: Any, key_path: str, display_label: str, full_path: Path) -> None:
        menu = self._build_file_context_menu(key_path, display_label, full_path)
        try:
            menu.tk_popup(int(event.x_root), int(event.y_root))
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def _toggle_pinned_file(self, key_path: str, checked: bool | None = None) -> None:
        thread = self._ensure_active_thread()
        files = list(thread.pinned_files)
        currently_pinned = key_path in files
        target_pinned = (not currently_pinned) if checked is None else bool(checked)
        if target_pinned and not currently_pinned:
            files.append(key_path)
        elif not target_pinned and currently_pinned:
            files.remove(key_path)
        self._active_thread = self._store.update_thread(thread.id, pinned_files=files) or self._active_thread
        self._rebuild_context()
        self._update_context_labels()

        if self._nav_tab == "Files":
            if Path(key_path).is_absolute() and not target_pinned:
                self._render_nav_content()
            else:
                pair = self._file_row_widgets.get(key_path)
                if pair is not None:
                    cb_w, pin_w = pair
                    try:
                        if cb_w.winfo_exists() and pin_w.winfo_exists():
                            cb_w.configure(text_color=self.TEXT if target_pinned else self.TEXT_DIM)
                            pin_w.configure(
                                image=(
                                    icons.get_icon("pin_filled", 14, "amber")
                                    if target_pinned
                                    else icons.get_icon("pin", 14, "dim")
                                ),
                            )
                            return
                    except Exception:
                        pass
                self._render_nav_content()

    def _preview_file(self, full_path: Path, title: str) -> None:
        if not full_path.exists():
            return
        _FilePreviewDialog(self, title, full_path)

    def _rebuild_context(self) -> None:
        pinned = self._active_thread.pinned_files if self._active_thread else []
        ctx_md, labels = build_context_from_project(
            self._active_project_path,
            pinned_files=pinned,
            max_chars=self.MAX_CONTEXT_CHARS,
        )
        self._project_context_md = ctx_md
        self._project_labels = labels

    def _update_context_labels(self) -> None:
        if self._active_project_path:
            entry = next(
                (p for p in self._projects if os.path.normcase(p.path) == os.path.normcase(self._active_project_path)),
                None,
            )
            p_icon = entry.icon if entry else "📁"
            p_name = entry.name if entry else Path(self._active_project_path).name
            branch = f" · {entry.git_branch}" if (entry and entry.git_branch) else ""
            self._active_proj_badge.configure(text=f" {p_icon} {truncate(p_name, 18)}{branch} ", text_color=self.GREEN)
        else:
            self._active_proj_badge.configure(text=" 💡 General ", text_color=self.BLUE)

        t_title = self._active_thread.title if self._active_thread else "New Brainstorm"
        self._active_thread_lbl.configure(text=truncate(t_title, 44))

        n_files = len(self._active_thread.pinned_files) if self._active_thread else 0
        k_chars = len(self._project_context_md) / 1000.0
        if n_files > 0 or self._active_project_path:
            self._ctx_summary_lbl.configure(
                text=f"{n_files} file{'s' if n_files != 1 else ''} · {k_chars:.1f}k chars",
                text_color=self.GREEN if n_files > 0 else self.TEXT_DIM,
            )
            self._nav_footer_lbl.configure(
                text=f"Context: {n_files} file{'s' if n_files != 1 else ''} · {k_chars:.1f}k / {self.MAX_CONTEXT_CHARS // 1000}k"
            )
        else:
            self._ctx_summary_lbl.configure(text="No files pinned", text_color=self.TEXT_DIM)
            self._nav_footer_lbl.configure(text="Context: 0 files pinned")
        self._update_context_meter()

    def _update_context_meter(self) -> None:
        if not hasattr(self, "_ctx_meter_lbl"):
            return
        model_name = self._display_to_model.get(self._model_var.get(), "")
        saved_cfg = config.get_model_config(model_name) if model_name else {}
        num_ctx = int(saved_cfg.get("num_ctx") or 8192)
        msgs = list(self._active_thread.messages) if (self._active_thread and self._active_thread.messages) else []
        tokens = estimate_messages_tokens(msgs)
        pct = min(100, int(round((tokens / max(1, num_ctx)) * 100)))
        tokens_str = f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)
        ctx_str = format_ctx_short(num_ctx)
        raw_compact = config.get("brainstorm_auto_compact_pct")
        try:
            compact_pct = 75 if raw_compact is None else int(raw_compact)
        except (TypeError, ValueError):
            compact_pct = 75
        if compact_pct > 0:
            amber_at = max(50, compact_pct - 5)
            red_at = max(85, compact_pct + 5)
            color = self.GREEN if pct <= amber_at else (self.AMBER if pct <= red_at else self.RED)
        else:
            color = self.GREEN if pct < 55 else (self.AMBER if pct <= 80 else self.RED)
        self._ctx_meter_lbl.configure(text=f"~{tokens_str} / {ctx_str} · {pct}%", text_color=color)
        if hasattr(self._app, "update_context_status"):
            self._app.update_context_status(f"📊 Ctx: {tokens_str} / {ctx_str} ({pct}%)", color)

    def _compact_now(self) -> None:
        if self._generating or self._compacting:
            return
        if not self._active_thread or len(self._active_thread.messages) <= 6:
            self._append_text("ℹ Need more than 6 messages before compacting.\n\n", "dim")
            return
        model = self._display_to_model.get(self._model_var.get(), "")
        if not model:
            self._append_text("⚠ Select an Ollama model first.\n\n", "error")
            return

        self._compacting = True
        self._compact_btn.configure(text="...", image=None, state="disabled")
        thread_id = self._active_thread.id
        msgs = list(self._active_thread.messages)

        def _work():
            return self._client.chat(
                model=model,
                messages=build_compaction_prompt(msgs[:-6]),
                think=False,
            )

        def _done(res: dict[str, Any]) -> None:
            def _apply() -> None:
                self._compacting = False
                self._compact_btn.configure(
                    text="",
                    image=icons.get_icon("compress", 15, "default"),
                    state="normal",
                )
                summary_text = str((res or {}).get("content") or "").strip()
                if not summary_text:
                    self._append_text("⚠ Compaction returned an empty summary.\n\n", "error")
                    return
                compacted = apply_compaction(msgs, summary_text, keep_recent=6)
                updated = self._store.update_thread(thread_id, messages=compacted)
                if updated is not None:
                    self._active_thread = updated
                elif self._active_thread and self._active_thread.id == thread_id:
                    self._active_thread.messages = compacted
                self._render_active_thread()
                self._append_text("🗜 Compacted older turns.\n\n", "dim")

            self._post_ui(_apply)

        def _err(exc: Exception) -> None:
            err_msg = str(exc)

            def _apply() -> None:
                self._compacting = False
                self._compact_btn.configure(
                    text="",
                    image=icons.get_icon("compress", 15, "default"),
                    state="normal",
                )
                self._append_text(f"⚠ Compaction failed: {err_msg}\n\n", "error")

            self._post_ui(_apply)

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _update_task_strip(self, items: list[TaskItem]) -> None:
        """Render or hide the compact live task checklist strip in the Brainstorm studio."""
        if not self.winfo_exists() or not hasattr(self, "_task_strip_frame"):
            return
        if not items:
            if self._task_strip_frame.winfo_manager() != "":
                self._task_strip_frame.grid_forget()
            return
        checklist = TaskChecklist()
        checklist.items = list(items)
        summary = checklist.summary_line()
        done_cnt = sum(1 for item in items if item.status == "done")
        color = theme.GREEN if done_cnt == len(items) else theme.BLUE
        self._task_strip_lbl.configure(text=f"📋 {summary}", text_color=color)
        if hasattr(self, "_task_strip_tooltip"):
            self._task_strip_tooltip.text = f"Task Checklist\n\n{checklist.format_markdown()}"
        if self._task_strip_frame.winfo_manager() == "":
            self._task_strip_frame.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 6))

    def _clear_task_checklist(self) -> None:
        """Reset the active task checklist and hide the compact strip."""
        tools_reg = getattr(self, "_tools", None)
        checklist = getattr(tools_reg, "_task_checklist", None)
        if checklist is not None:
            checklist.clear()
        self._update_task_strip([])

    def _open_search_bar(self) -> str:
        if hasattr(self, "_search_bar"):
            self._search_bar.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 6))
            self._search_entry.focus_set()
            self._search_entry.select_range(0, "end")
            self._run_search()
        return "break"

    def _close_search_bar(self) -> None:
        if hasattr(self, "_search_bar"):
            self._search_bar.grid_forget()
        self._search_matches = []
        self._search_idx = 0
        if hasattr(self, "_search_count_lbl"):
            self._search_count_lbl.configure(text="0/0")
        MarkdownTranscriptHelper.clear_search(self._transcript._textbox)

    def _toggle_search_bar(self) -> None:
        if hasattr(self, "_search_bar") and self._search_bar.winfo_ismapped():
            self._close_search_bar()
        else:
            self._open_search_bar()

    def _run_search(self) -> None:
        query = self._search_var.get() if hasattr(self, "_search_var") else ""
        tb = self._transcript._textbox
        self._search_matches = MarkdownTranscriptHelper.search_all(tb, query)
        self._search_idx = 0
        if self._search_matches:
            MarkdownTranscriptHelper.highlight_current(tb, self._search_matches, 0)
            self._search_count_lbl.configure(text=f"1/{len(self._search_matches)}")
        else:
            self._search_count_lbl.configure(text="0/0")

    def _search_next(self) -> str:
        if not self._search_matches:
            self._run_search()
            return "break"
        self._search_idx = (self._search_idx + 1) % len(self._search_matches)
        MarkdownTranscriptHelper.highlight_current(self._transcript._textbox, self._search_matches, self._search_idx)
        self._search_count_lbl.configure(text=f"{self._search_idx + 1}/{len(self._search_matches)}")
        return "break"

    def _search_prev(self) -> str:
        if not self._search_matches:
            self._run_search()
            return "break"
        self._search_idx = (self._search_idx - 1) % len(self._search_matches)
        MarkdownTranscriptHelper.highlight_current(self._transcript._textbox, self._search_matches, self._search_idx)
        self._search_count_lbl.configure(text=f"{self._search_idx + 1}/{len(self._search_matches)}")
        return "break"

    def _sync_search_after_render(self) -> None:
        if hasattr(self, "_search_bar") and self._search_bar.winfo_ismapped():
            self._run_search()
        else:
            self._search_matches = []
            self._search_idx = 0
            if hasattr(self, "_search_count_lbl") and self._search_count_lbl.winfo_exists():
                self._search_count_lbl.configure(text="0/0")

    def _render_active_thread(self) -> None:
        if hasattr(self, "_inline_transcript_images"):
            self._inline_transcript_images.clear()
        self._transcript.configure(state="normal")
        self._transcript._textbox.delete("1.0", "end")
        self._transcript.configure(state="disabled")

        if not self._active_thread or not self._active_thread.messages:
            self._append_text(
                "Ready to brainstorm in Text Mode! Pick a project & pin files on the left, "
                "or click 📞 Start Call to talk hands-free (⚙ Settings for voice & agent config).\n\n",
                "dim",
            )
            self._update_context_labels()
            self._sync_search_after_render()
            return

        for msg_idx, m in enumerate(self._active_thread.messages):
            role = m.get("role", "")
            content = str(m.get("content", ""))
            thinking = str(m.get("thinking", ""))
            ts_val = m.get("ts")
            ts_arg = ts_val if isinstance(ts_val, str) else ""
            if role == "user":
                self._append_speaker_header("You", "user", ts_arg, edit_fork_index=msg_idx)
                attached = m.get("attached_files")
                att_assets = m.get("attached_assets")
                if isinstance(att_assets, list) and att_assets:
                    img_assets = [a for a in att_assets if isinstance(a, dict) and a.get("kind") == "image"]
                    other_assets = [a for a in att_assets if isinstance(a, dict) and a.get("kind") != "image"]
                    if img_assets:
                        if len(img_assets) == 1:
                            a0 = img_assets[0]
                            lbl = str(a0.get("id") or a0.get("name") or "image")
                            nm = str(a0.get("name") or "")
                            detail = f"{lbl} ({nm})" if nm and nm != lbl else lbl
                            self._append_text(f"🖼 [1 image attached · saved as {detail}]\n", "dim")
                        else:
                            ids = ", ".join(str(a.get("id") or a.get("name") or "image") for a in img_assets)
                            self._append_text(
                                f"🖼 [{len(img_assets)} images attached · saved in Project Brain: {ids}]\n",
                                "dim",
                            )
                    if other_assets and not (isinstance(attached, list) and attached):
                        names = ", ".join(str(a.get("name") or a.get("id") or "asset") for a in other_assets)
                        self._append_text(f"📄 [Attached: {names}]\n", "dim")
                if isinstance(attached, list) and attached:
                    joined = ", ".join(str(x) for x in attached)
                    self._append_text(f"📄 [Attached: {joined}]\n", "dim")
                display = m.get("display_text")
                shown_text = str(display) if isinstance(display, str) and display else content
                self._append_text(f"{shown_text}\n\n")
            else:
                model_label = str(m.get("model") or self._model_var.get())
                self._append_speaker_header(model_label, "assistant", ts_arg)
                if thinking:
                    self._append_text(f"💭 {thinking}\n", "thinking")
                self._transcript.configure(state="normal")
                MarkdownTranscriptHelper.insert_markdown(self._transcript._textbox, content)
                self._transcript._textbox.insert("end", "\n\n")
                self._transcript.see("end")
                self._transcript.configure(state="disabled")
        self._update_context_labels()
        self._sync_search_after_render()

    # ------------------------------------------------------------------
    # Setup / Devices / Hotkey
    # ------------------------------------------------------------------

    def _update_setup_banner(self) -> None:
        if not self._deps_ok:
            missing = ", ".join(self._missing_deps)
            self._setup_lbl.configure(text=f"⚠ Optional voice packages missing: {missing}")
            self._setup_btn.configure(state="disabled", text="Install voice extras")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))
            return

        if self._voice.is_kokoro_ready():
            self._setup_banner.grid_forget()
        else:
            self._setup_lbl.configure(
                text="Kokoro CPU TTS voice pack not downloaded yet (Whisper downloads automatically on first use)."
            )
            self._setup_btn.configure(state="normal", text="⬇ Setup Voice Models (~340 MB)")
            self._setup_banner.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))

    def _download_voice_models(self) -> None:
        if self._downloading_models or not self._deps_ok:
            return
        self._downloading_models = True
        self._setup_btn.configure(state="disabled", text="Downloading...")
        self._setup_progress.pack(side="right", padx=(0, 8), pady=6)
        self._setup_progress.set(0)

        def _prog(fname: str, done: int, total: int) -> None:
            pct = (done / total) if total > 0 else 0.0
            mb_done = done / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            txt = f"Downloading {fname}: {mb_done:.1f} / {mb_tot:.1f} MB"
            self._post_ui(
                lambda t=txt, p=pct: (self._setup_lbl.configure(text=t), self._setup_progress.set(p))
            )

        def _work():
            self._voice.download_kokoro(progress_cb=_prog)
            return True

        def _done(_):
            self._downloading_models = False
            self._post_ui(lambda: (self._setup_progress.pack_forget(), self._update_setup_banner()))

        def _err(exc):
            self._downloading_models = False
            err_msg = str(exc)
            self._post_ui(
                lambda msg=err_msg: (
                    self._setup_progress.pack_forget(),
                    self._setup_lbl.configure(text=f"❌ Download failed: {msg}"),
                    self._setup_btn.configure(state="normal", text="Retry Download"),
                )
            )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _refresh_audio_devices(self) -> None:
        inputs, outputs = self._voice.list_audio_devices()
        self._input_dev_map = {label: idx for idx, label in inputs}
        self._output_dev_map = {label: idx for idx, label in outputs}

        if hasattr(self, "_mic_menu"):
            self._mic_menu.configure(values=[label for _, label in inputs])
        if hasattr(self, "_spk_menu"):
            self._spk_menu.configure(values=[label for _, label in outputs])

        saved_in = str(config.get("brainstorm_input_device") or "System Default")
        saved_out = str(config.get("brainstorm_output_device") or "System Default")
        self._mic_var.set(saved_in if saved_in in self._input_dev_map else "System Default")
        self._spk_var.set(saved_out if saved_out in self._output_dev_map else "System Default")
        self._out_dev_idx = self._output_dev_map.get(self._spk_var.get())

    def _on_spk_changed(self, value: str) -> None:
        self._out_dev_idx = self._output_dev_map.get(value)
        config.save({"brainstorm_output_device": value})

    def _on_mic_changed(self, value: str) -> None:
        config.save({"brainstorm_input_device": value})
        if self._in_call and self._hands_free_var.get():
            self._stop_hands_free()
            self._start_hands_free()

    def _on_whisper_changed(self, value: str) -> None:
        self._whisper_model_name = value
        config.save({"brainstorm_whisper_model": value})
        if self._in_call and self._deps_ok:
            self._voice.prewarm_models(
                value,
                smart_turn=bool(self._smart_turn_var.get()),
                tts_engine=self._tts_engine,
            )

    def _on_tts_engine_changed(self, value: str) -> None:
        low = str(value or "kokoro").strip().lower()
        eng = "pocket" if "pocket" in low else "kokoro"
        self._tts_engine = eng
        config.save({"brainstorm_tts_engine": eng})
        if self._in_call and self._deps_ok:
            self._voice.prewarm_models(
                self._whisper_model_name,
                smart_turn=bool(self._smart_turn_var.get()),
                tts_engine=eng,
            )

    def _on_pocket_voice_changed(self, value: str) -> None:
        pv = str(value or "alba").strip().lower()
        if pv not in (*POCKET_VOICES, "custom"):
            pv = "alba"
        self._pocket_voice = pv
        config.save({"brainstorm_pocket_voice": pv})

    def _on_pocket_clone_wav_changed(self, path: str) -> None:
        clean = str(path or "").strip()
        self._pocket_clone_wav = clean
        config.save({"brainstorm_pocket_clone_wav": clean})

    def _on_expressive_voice_changed(self, enabled: bool) -> None:
        val = bool(enabled)
        self._expressive_voice = val
        config.save({"brainstorm_expressive_voice": val})

    def _download_pocket_models(
        self,
        progress_cb=None,
        done_cb=None,
    ) -> None:
        if getattr(self, "_downloading_pocket", False) or not self._deps_ok:
            return
        self._downloading_pocket = True

        def _prog(fname: str, done: int, total: int) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(fname, done, total)
                except Exception:
                    pass

        def _work():
            self._voice.download_pocket(progress_cb=_prog)
            return True

        def _done(_):
            self._downloading_pocket = False
            if self._in_call and self._tts_engine == "pocket" and self._deps_ok:
                self._voice.prewarm_models(
                    self._whisper_model_name,
                    smart_turn=bool(self._smart_turn_var.get()),
                    tts_engine=self._tts_engine,
                )
            if done_cb is not None:
                try:
                    done_cb(True, "")
                except Exception:
                    pass

        def _err(exc):
            self._downloading_pocket = False
            err_msg = str(exc)
            if done_cb is not None:
                try:
                    done_cb(False, err_msg)
                except Exception:
                    pass
            self._post_ui(
                lambda msg=err_msg: self._append_text(
                    f"❌ Pocket TTS download failed: {msg}\n", "error"
                )
            )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def _is_tts_ready(self) -> bool:
        voice = getattr(self, "_voice", None)
        if voice is None:
            return False
        if voice.is_kokoro_ready():
            return True
        return getattr(self, "_tts_engine", "kokoro") == "pocket" and bool(voice.is_pocket_ready())

    def _on_speed_changed(self, value: str) -> None:
        try:
            speed = float(value.rstrip("x"))
        except ValueError:
            speed = 1.1
        config.save({"brainstorm_speed": speed})

    def _on_vad_slider_changed(self, value: float) -> None:
        val = round(max(0.20, min(0.85, float(value))), 2)
        self._vad_prob = val
        if hasattr(self, "_vad_lbl"):
            self._vad_lbl.configure(text=f"VAD {val:.2f}")
        config.save({"brainstorm_vad_prob": val})

    def _on_pause_changed(self, value: str) -> None:
        try:
            sec = round(float(value.rstrip("s")), 2)
        except ValueError:
            sec = 0.9
        self._silence_sec = sec
        config.save({"brainstorm_silence_sec": sec})

    def _on_barge_in_toggled(self) -> None:
        enabled = bool(self._barge_in_var.get())
        self._voice.set_barge_in_enabled(enabled)
        config.save({"brainstorm_barge_in": enabled})

    def _on_speak_toggled(self, enabled: bool) -> None:
        self._speak_var.set(bool(enabled))
        if not enabled:
            self._voice.stop_speaking()

    def _on_voice_sync_toggled(self, enabled: bool) -> None:
        val = bool(enabled)
        self._voice_sync_var.set(val)
        self._voice_sync_enabled = val
        config.save({"brainstorm_voice_sync": val})

    def _on_smart_turn_toggled(self, enabled: bool) -> None:
        val = bool(enabled)
        self._smart_turn_enabled = val
        self._smart_turn_var.set(val)
        config.save({"brainstorm_smart_turn": val})
        if val and self._deps_ok and not self._voice.is_smart_turn_ready():
            def _fetch_smart_turn() -> bool:
                self._voice.download_smart_turn()
                if self._voice.is_smart_turn_ready():
                    self._voice.load_smart_turn()
                return self._voice.is_smart_turn_ready()

            run_in_thread(
                _fetch_smart_turn,
                on_error=lambda exc: get_voice_logger().warning("Smart Turn setup failed: %s", exc),
            )

    def _on_smart_turn_patience_changed(self, value: str) -> None:
        key = str(value or "balanced").strip().lower()
        if key not in SMART_TURN_PATIENCE_PROFILES:
            key = "balanced"
        self._smart_turn_patience = key
        config.save({"brainstorm_smart_turn_patience": key})

    def _on_hotkey_changed(self, value: str) -> str:
        config.save({"brainstorm_hotkey": value})
        self._register_hotkey()
        return self._hk_status or ("Disabled" if value == "Disabled" else "")

    def _register_hotkey(self) -> None:
        spec = self._hotkey_var.get()
        ok, msg = self._hotkey.start(spec, self._on_global_hotkey)
        self._hk_status = "● Active" if ok else (msg if spec != "Disabled" else "")
        if hasattr(self, "_hk_status_lbl"):
            if ok:
                self._hk_status_lbl.configure(text="● Active", text_color=self.GREEN)
            else:
                self._hk_status_lbl.configure(text=self._hk_status, text_color=self.TEXT_DIM)

    def _on_mute_hotkey_changed(self, value: str) -> str:
        config.save({"brainstorm_mute_hotkey": value})
        self._register_mute_hotkey()
        return self._mute_hk_status or ("Disabled" if value == "Disabled" else "")

    def _register_mute_hotkey(self) -> None:
        spec = self._mute_hotkey_var.get()
        ok, msg = self._mute_hotkey.start(spec, self._on_global_mute_hotkey)
        self._mute_hk_status = "● Active" if ok else (msg if spec != "Disabled" else "")

    def _on_global_mute_hotkey(self) -> None:
        self._post_ui(self._toggle_mic_mute)

    def _on_mute_key(self, _event=None) -> str:
        self._toggle_mic_mute()
        return "break"

    def _on_global_hotkey(self) -> None:
        self._post_ui(self._handle_hotkey_on_ui)

    def _handle_hotkey_on_ui(self) -> None:
        if not self.winfo_exists():
            return
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._interrupt_all()
            if not self._hands_free_var.get():
                self._start_ptt_recording()
        elif self._hands_free_var.get() and self._hf_hearing_speech:
            self._voice.force_send_hands_free()
        elif self._voice.is_recording:
            self._stop_ptt_and_send()
        elif not self._transcribing:
            self._start_ptt_recording()

    def _open_studio_settings(self) -> None:
        self._refresh_audio_devices()
        state: dict[str, Any] = {
            "hands_free": bool(self._hands_free_var.get()),
            "smart_turn": bool(self._smart_turn_var.get()),
            "smart_turn_ready": bool(self._voice.is_smart_turn_ready()),
            "smart_turn_patience": self._smart_turn_patience,
            "speak": bool(self._speak_var.get()),
            "voice_sync": bool(self._voice_sync_enabled),
            "barge_in": bool(self._barge_in_var.get()),
            "chimes": bool(self._chimes_enabled),
            "mic": self._mic_var.get(),
            "mic_values": list(self._input_dev_map.keys()),
            "spk": self._spk_var.get(),
            "spk_values": list(self._output_dev_map.keys()),
            "voice": self._voice_var.get(),
            "voice_values": list(KOKORO_VOICES),
            "tts_engine": self._tts_engine,
            "pocket_voice": self._pocket_voice,
            "pocket_voice_values": [*POCKET_VOICES, "custom"],
            "pocket_clone_wav": self._pocket_clone_wav,
            "expressive_voice": bool(self._expressive_voice),
            "pocket_ready": bool(self._voice.is_pocket_ready()),
            "speed": self._speed_var.get(),
            "speed_values": list(self.SPEED_VALUES),
            "whisper": self._whisper_var.get(),
            "whisper_values": list(WHISPER_MODELS),
            "pause": self._pause_var.get(),
            "pause_values": ["0.6s", "0.9s", "1.2s", "1.5s", "2.0s"],
            "vad_prob": float(self._vad_prob),
            "hotkey": self._hotkey_var.get(),
            "hotkey_values": list(self.HOTKEY_VALUES),
            "hotkey_status": self._hk_status,
            "mute_hotkey": self._mute_hotkey_var.get(),
            "mute_hotkey_values": ["Ctrl+Alt+M", "Ctrl+Shift+M", "Alt+F10", "Disabled"],
            "mute_hotkey_status": self._mute_hk_status,
            "tools": bool(self._tools_var.get()),
            "effort": self._effort_var.get(),
            "effort_values": list(self._effort_values),
            "temperature": self._temp_var.get(),
            "temperature_values": list(self.TEMP_VALUES),
            "planner": self._planner_var.get(),
            "planner_values": list(self._planner_values),
            "web_search_provider": str(config.get("web_search_provider") or "Auto (Free)"),
            "web_search_provider_values": list(WEB_SEARCH_PROVIDERS),
            "web_search_api_key": str(config.get("web_search_api_key") or ""),
            "kokoro_ready": bool(self._voice.is_kokoro_ready()),
            "brainstorm_allow_agent_preset_switch": bool(
                config.get("brainstorm_allow_agent_preset_switch")
            ),
            "brainstorm_allow_agent_mcp_connect": bool(
                config.get("brainstorm_allow_agent_mcp_connect")
            ),
            "brainstorm_auto_compact_pct": int(
                75
                if config.get("brainstorm_auto_compact_pct") is None
                else config.get("brainstorm_auto_compact_pct")
            ),
            "mcp_servers": [s.name for s in self._mcp.list_servers()]
            if getattr(self, "_mcp", None) is not None
            else [],
            "project_mcp_servers": self._get_allowed_mcp_servers(),
        }
        if not self._deps_ok:
            state["kokoro_status"] = (
                f"Optional voice packages missing: {', '.join(self._missing_deps)}"
            )
        callbacks: dict[str, Any] = {
            "on_hands_free": lambda val: (self._hands_free_var.set(bool(val)), self._on_hands_free_toggled()),
            "on_smart_turn": self._on_smart_turn_toggled,
            "on_smart_turn_patience": self._on_smart_turn_patience_changed,
            "on_speak": self._on_speak_toggled,
            "on_voice_sync": self._on_voice_sync_toggled,
            "on_barge_in": lambda val: (self._barge_in_var.set(bool(val)), self._on_barge_in_toggled()),
            "on_chimes": lambda val: (self._chimes_var.set(bool(val)), self._on_chimes_toggled()),
            "on_mic": lambda val: (self._mic_var.set(val), self._on_mic_changed(val)),
            "on_spk": lambda val: (self._spk_var.set(val), self._on_spk_changed(val)),
            "on_voice": lambda val: (self._voice_var.set(val), config.save({"brainstorm_kokoro_voice": val})),
            "on_tts_engine_change": self._on_tts_engine_changed,
            "on_pocket_voice_change": self._on_pocket_voice_changed,
            "on_pocket_clone_wav_change": self._on_pocket_clone_wav_changed,
            "on_expressive_voice_change": self._on_expressive_voice_changed,
            "on_download_pocket": self._download_pocket_models,
            "on_speed": lambda val: (self._speed_var.set(val), self._on_speed_changed(val)),
            "on_whisper": lambda val: (self._whisper_var.set(val), self._on_whisper_changed(val)),
            "on_vad": self._on_vad_slider_changed,
            "on_pause": lambda val: (self._pause_var.set(val), self._on_pause_changed(val)),
            "on_hotkey": lambda val: (self._hotkey_var.set(val), self._on_hotkey_changed(val))[1],
            "on_mute_hotkey": lambda val: (self._mute_hotkey_var.set(val), self._on_mute_hotkey_changed(val))[1],
            "on_tools": lambda val: (self._tools_var.set(bool(val)), self._on_tools_toggled()),
            "on_effort": self._on_effort_changed,
            "on_temperature": self._on_temp_changed,
            "on_planner": lambda val: (self._planner_var.set(val), self._on_planner_changed(val)),
            "on_web_search_provider": lambda val: config.save(
                {"web_search_provider": str(val or "Auto (Free)").strip() or "Auto (Free)"}
            ),
            "on_web_search_api_key": lambda val: config.save(
                {"web_search_api_key": str(val or "").strip()}
            ),
            "on_open_skills": self._open_skills_dialog,
            "on_open_mcp": self._open_mcp_dialog,
            "on_open_memory": self._open_memory_dialog,
            "on_generate_spec": self._generate_spec_doc,
            "on_copy_notes": self._copy_notes,
            "on_export_notes": self._export_notes,
            "on_clear_thread": self._clear_session,
            "on_download_models": self._download_voice_models,
            "on_allow_agent_preset_switch": lambda val: config.save(
                {"brainstorm_allow_agent_preset_switch": bool(val)}
            ),
            "on_allow_agent_mcp_connect": lambda val: config.save(
                {"brainstorm_allow_agent_mcp_connect": bool(val)}
            ),
            "on_auto_compact_pct": lambda pct: (
                config.save({"brainstorm_auto_compact_pct": int(pct)}),
                self._update_context_meter(),
            ),
            "on_project_mcp_scope": lambda servers: config.update_project_brainstorm_settings(
                self._active_project_path,
                {"mcp_servers": list(servers) if isinstance(servers, list) else None},
            ),
            "on_presets_changed": self._refresh_preset_dropdown,
        }
        BrainstormSettingsDialog(self, state, callbacks)

    # ------------------------------------------------------------------
    # Model Selection & Status Updates
    # ------------------------------------------------------------------

    def refresh_models(self) -> None:
        def _fetch():
            return self._manager.refresh_models()

        def _done(models):
            self._post_ui(lambda m=models: self._populate_models(m))

        run_in_thread(_fetch, on_success=_done)

    def _populate_models(self, models) -> None:
        if not models:
            self._active_model_name = ""
            self._model_dropdown.configure(values=["No models"])
            self._model_var.set("No models")
            self._refresh_model_thinking_levels("")
            return

        current_model = self._display_to_model.get(self._model_var.get(), "")
        thread_model = self._active_thread.model if self._active_thread else ""
        saved_model = str(config.get("brainstorm_model") or "")

        self._display_to_model.clear()
        self._model_to_display.clear()
        display_list: list[str] = []
        running_pick = ""
        gemma_pick = ""
        fav_pick = ""

        for m in models:
            label = f"{m.nickname} ({m.name.split('/')[-1].split(':')[0]})" if m.nickname else m.name
            if label in self._display_to_model:
                label = m.name
            self._display_to_model[label] = m.name
            self._model_to_display[m.name] = label
            raw_caps = getattr(m, "capabilities", None)
            if isinstance(raw_caps, (list, tuple, set)):
                caps = [str(c).lower() for c in raw_caps if isinstance(c, str) and c.strip()]
                if caps:
                    self._model_capabilities_cache[m.name] = caps
            display_list.append(label)
            if m.is_running and not running_pick:
                running_pick = m.name
            if "gemma-4" in m.name.lower() and not gemma_pick:
                gemma_pick = m.name
            if getattr(m, "is_favorite", False) and not fav_pick:
                fav_pick = m.name

        self._model_dropdown.configure(values=display_list)
        self._planner_values = ["Same as Active", *display_list]
        if hasattr(self, "_planner_menu"):
            self._planner_menu.configure(values=self._planner_values)
        saved_planner = str(config.get("brainstorm_planner_model") or "")
        if saved_planner and saved_planner in self._model_to_display:
            self._planner_var.set(self._model_to_display[saved_planner])
        else:
            self._planner_var.set("Same as Active")

        chosen = ""
        for candidate in (current_model, thread_model, saved_model, running_pick, gemma_pick, fav_pick, models[0].name):
            if candidate and candidate in self._model_to_display:
                chosen = candidate
                break
        if chosen:
            self._model_var.set(self._model_to_display[chosen])
            self._active_model_name = chosen
        else:
            self._active_model_name = ""

        self._update_context_meter()
        last_status = getattr(self._app.monitor, "last_status", None)
        if last_status:
            self.on_status_update(last_status)
        self._refresh_model_thinking_levels(self._active_model_name)

    @staticmethod
    def _preset_dropdown_values(*, include_custom: bool = False) -> list[str]:
        labels = [p.label for p in get_all_presets()]
        if include_custom and "Custom" not in labels:
            labels.append("Custom")
        return labels

    def _refresh_preset_dropdown(self) -> None:
        if not hasattr(self, "_preset_dropdown") or not self._preset_dropdown.winfo_exists():
            return
        is_custom = getattr(self, "_active_preset_id", "auto") == "custom"
        vals = self._preset_dropdown_values(include_custom=is_custom)
        self._preset_dropdown.configure(values=vals)
        if not is_custom:
            preset = get_preset(self._active_preset_id)
            if preset is None:
                self._active_preset_id = "auto"
                preset = get_preset("auto")
            if preset is not None:
                self._preset_var.set(preset.label)

    def _set_preset_custom(self) -> None:
        self._active_preset_id = "custom"
        if hasattr(self, "_preset_dropdown") and self._preset_dropdown.winfo_exists():
            self._preset_dropdown.configure(
                values=self._preset_dropdown_values(include_custom=True)
            )
        if hasattr(self, "_preset_var"):
            self._preset_var.set("Custom")

    def _apply_preset(
        self,
        preset_id: str,
        *,
        persist_global: bool = True,
        persist_project: bool = True,
    ) -> None:
        preset = get_preset(preset_id)
        if preset is None:
            return
        self._active_preset_id = preset.id
        if hasattr(self, "_preset_dropdown") and self._preset_dropdown.winfo_exists():
            self._preset_dropdown.configure(
                values=self._preset_dropdown_values(include_custom=False)
            )
        if hasattr(self, "_preset_var"):
            self._preset_var.set(preset.label)

        effort_lbl = resolve_effort_label_for_ui(
            preset.thinking,
            getattr(self, "_effort_values", self.EFFORT_VALUES),
        )
        if hasattr(self, "_effort_var"):
            self._effort_var.set(effort_lbl)

        if preset.temperature is None:
            temp_lbl = "🌡 Auto"
            temp_cfg = ""
        else:
            temp_lbl = f"🌡 {preset.temperature:g}"
            temp_cfg = f"{preset.temperature:g}"
        if hasattr(self, "_temp_var"):
            self._temp_var.set(temp_lbl)

        if persist_global:
            config.save(
                {
                    "brainstorm_preset": preset.id,
                    "brainstorm_effort": effort_lbl,
                    "brainstorm_temperature": temp_cfg,
                }
            )
        if persist_project:
            config.update_project_brainstorm_settings(
                getattr(self, "_active_project_path", ""),
                {"preset": preset.id},
            )

    def _on_preset_selected(self, label: str) -> None:
        clean = str(label or "").strip()
        if clean.lower() == "custom":
            self._set_preset_custom()
            return
        preset = get_preset(clean)
        if preset is None:
            return
        self._apply_preset(preset.id, persist_global=True, persist_project=True)

    def _on_agent_preset_changed(self, preset_id: str, reason: str = "") -> None:
        def _apply() -> None:
            preset = get_preset(preset_id)
            if preset is None:
                return
            self._apply_preset(preset.id, persist_global=True, persist_project=True)
            suffix = f" ({reason})" if reason else ""
            self._append_text(f"🎛 Switched preset → {preset.label}{suffix}\n", "dim")
            self._mark_assistant_segment_start()

        self._post_ui(_apply)

    def _get_allowed_mcp_servers(self) -> list[str] | None:
        proj_cfg = config.get_project_brainstorm_settings(
            getattr(self, "_active_project_path", "")
        )
        servers = proj_cfg.get("mcp_servers")
        if isinstance(servers, list):
            return [str(s) for s in servers if str(s).strip()]
        return None

    def _get_model_thinking_levels(self, model_name: str) -> list[str] | None:
        cache = getattr(self, "_model_thinking_cache", None)
        if isinstance(cache, dict) and model_name in cache:
            return list(cache[model_name][0])
        return None

    def _on_effort_changed(self, val: str) -> None:
        clean = str(val or "Auto").strip() or "Auto"
        if hasattr(self, "_effort_var") and self._effort_var.get() != clean:
            self._effort_var.set(clean)
        config.save({"brainstorm_effort": clean})
        self._set_preset_custom()

    def _on_temp_changed(self, val: str) -> None:
        parsed = parse_temp_selection(val)
        label = f"🌡 {parsed:.1f}" if parsed is not None else "🌡 Auto"
        if label not in self.TEMP_VALUES:
            label = "🌡 Auto"
        if hasattr(self, "_temp_var") and self._temp_var.get() != label:
            self._temp_var.set(label)
        config.save({"brainstorm_temperature": "" if parsed is None else f"{parsed:.1f}"})
        self._set_preset_custom()

    def _refresh_model_thinking_levels(self, model_name: str) -> None:
        """Fetch and apply per-model thinking_levels asynchronously via run_in_thread()."""
        if not model_name:
            self._apply_model_thinking_levels("", [], None)
            return
        if model_name in self._model_thinking_cache:
            levels, default_think = self._model_thinking_cache[model_name]
            self._apply_model_thinking_levels(model_name, levels, default_think)
            return

        def _fetch(m: str = model_name):
            return self._manager.get_model_details(m)

        def _on_ok(details: Any, m: str = model_name) -> None:
            levels = list(getattr(details, "thinking_levels", None) or [])
            default_think = getattr(details, "default_thinking", None)
            raw_caps = getattr(details, "capabilities", None)
            if isinstance(raw_caps, (list, tuple, set)):
                caps = [str(c).lower() for c in raw_caps if isinstance(c, str) and c.strip()]
                if caps:
                    self._model_capabilities_cache[m] = caps
            self._model_thinking_cache[m] = (levels, default_think)
            self._post_ui(lambda: self._apply_model_thinking_levels(m, levels, default_think))

        def _on_err(_exc: Exception, m: str = model_name) -> None:
            self._model_thinking_cache[m] = ([], None)
            self._post_ui(lambda: self._apply_model_thinking_levels(m, [], None))

        run_in_thread(_fetch, on_success=_on_ok, on_error=_on_err)

    def _get_cached_model_capabilities(self, model_name: str) -> list[str]:
        cache = getattr(self, "_model_capabilities_cache", None)
        if isinstance(cache, dict) and model_name in cache:
            return list(cache[model_name])
        monitor = getattr(getattr(self, "_app", None), "monitor", None)
        last_status = getattr(monitor, "last_status", None)
        all_models = getattr(last_status, "all_models", None)
        if isinstance(all_models, (list, tuple)):
            for m in all_models:
                if getattr(m, "name", "") == model_name:
                    raw_caps = getattr(m, "capabilities", None)
                    if isinstance(raw_caps, (list, tuple, set)):
                        caps = [str(c).lower() for c in raw_caps if isinstance(c, str) and c.strip()]
                        if caps and isinstance(cache, dict):
                            cache[model_name] = caps
                        return caps
        return []

    def _model_supports_vision(self, model_name: str) -> bool:
        caps = self._get_cached_model_capabilities(model_name)
        if not caps:
            return True
        return "vision" in caps

    def _apply_model_thinking_levels(
        self, model_name: str, levels: list[str], default_think: Any
    ) -> None:
        """Update effort dropdown choices to match *model_name* without clobbering saved config."""
        if not self.winfo_exists():
            return
        if model_name != getattr(self, "_active_model_name", ""):
            return
        self._active_model_thinking_levels = list(levels)
        self._active_model_default_think = default_think
        opts = build_effort_options(levels)
        self._effort_values = opts
        if hasattr(self, "_effort_dropdown") and self._effort_dropdown.winfo_exists():
            self._effort_dropdown.configure(values=opts)
        active_pid = getattr(self, "_active_preset_id", "auto")
        active_preset = get_preset(active_pid) if active_pid not in ("auto", "custom", "") else None
        if active_preset is not None:
            resolved = resolve_effort_label_for_ui(active_preset.thinking, opts)
            self._effort_var.set(resolved)
        else:
            snapped = snap_effort_choice(self._effort_var.get(), opts)
            self._effort_var.set(snapped)

    def _on_planner_changed(self, display_val: str) -> None:
        if display_val == "Same as Active":
            config.save({"brainstorm_planner_model": ""})
        else:
            model_name = self._display_to_model.get(display_val, "")
            config.save({"brainstorm_planner_model": model_name})

    def _on_model_changed(self, display_val: str) -> None:
        model_name = self._display_to_model.get(display_val, "")
        self._active_model_name = model_name
        if model_name:
            config.save({"brainstorm_model": model_name})
            if self._active_thread:
                self._active_thread = self._store.update_thread(self._active_thread.id, model=model_name)
        self._update_context_meter()
        last_status = getattr(self._app.monitor, "last_status", None)
        if last_status:
            self.on_status_update(last_status)
        self._refresh_model_thinking_levels(model_name)

    def on_status_update(self, status: ServerStatus) -> None:
        model_name = self._display_to_model.get(self._model_var.get(), "")
        if not model_name or not status.is_online:
            self._active_ctx_badge.configure(text="")
            return
        running = next((m for m in status.running_models if m.name == model_name), None)
        if running and running.active_context_length:
            ctx_k = format_ctx_short(running.active_context_length)
            self._active_ctx_badge.configure(text=f"⚡ {ctx_k} ctx", text_color=self.GREEN)
        elif running:
            self._active_ctx_badge.configure(text="⚡ Loaded", text_color=self.GREEN)
        else:
            self._active_ctx_badge.configure(text="Cold", text_color=self.TEXT_DIM)

    # ------------------------------------------------------------------
    # Voice Recording & Hands-Free Controls
    # ------------------------------------------------------------------

    def _set_state_ui(self, label: str, color: str) -> None:
        if not self.winfo_exists():
            return
        self._state_pill.configure(text=f"● {label}", text_color=color)
        if hasattr(self, "_level_bar"):
            bar_color = self.AMBER if (self._hf_hearing_speech or self._voice.is_recording) else self.GREEN
            self._level_bar.configure(progress_color=bar_color)
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._talk_btn.configure(
                text="Stop",
                image=icons.get_icon("stop", 16, "on_accent"),
                fg_color=theme.RED_BTN,
                hover_color=theme.RED_BTN_HOVER,
            )
        elif self._transcribing:
            self._talk_btn.configure(
                text="STT...",
                image=None,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
            )
        elif self._voice.is_recording:
            self._talk_btn.configure(
                text="Stop",
                image=icons.get_icon("stop", 16, "on_accent"),
                fg_color=self.AMBER,
                hover_color="#d97706",
            )
        elif self._in_call and self._hands_free_var.get() and self._hf_hearing_speech:
            self._talk_btn.configure(
                text="Send",
                image=icons.get_icon("send", 16, "on_accent"),
                fg_color=self.AMBER,
                hover_color="#d97706",
            )
        else:
            self._talk_btn.configure(
                text="Talk",
                image=icons.get_icon("mic", 16, "on_accent"),
                fg_color=theme.BLUE_BTN,
                hover_color=theme.BLUE_BTN_HOVER,
            )

    def _restore_idle_state(self) -> None:
        self._hf_hearing_speech = False
        if not self._in_call:
            self._set_state_ui("Text Mode", self.TEXT_DIM)
        elif self._muted:
            self._set_state_ui("Muted", self.RED)
        elif self._hands_free_var.get():
            self._set_state_ui("Ready (In Call)", self.GREEN)
        else:
            self._set_state_ui("Ready (In Call)", self.BLUE)

    def _toggle_voice_call(self) -> None:
        if self._in_call:
            self._end_voice_call()
        else:
            self._start_voice_call()

    def _start_voice_call(self) -> None:
        if not self._deps_ok:
            missing = ", ".join(self._missing_deps)
            self._append_text(
                f"❌ Voice dependencies missing ({missing}). Install with: pip install sounddevice numpy faster-whisper kokoro-onnx\n",
                "error",
            )
            return
        self._voice_session_gen += 1
        self._in_call = True
        self._muted = False
        self._voice.set_muted(False)
        self._speak_var.set(True)
        smart_turn_on = bool(
            getattr(self, "_smart_turn_enabled", False)
            or (hasattr(self, "_smart_turn_var") and self._smart_turn_var.get())
        )
        self._voice.prewarm_models(
            self._whisper_model_name,
            smart_turn=smart_turn_on,
            tts_engine=self._tts_engine,
        )
        if hasattr(self, "_call_btn") and self._call_btn.winfo_exists():
            self._call_btn.configure(
                text="End Call",
                image=icons.get_icon("phone", 16, "on_accent"),
                fg_color=theme.RED_BTN,
                hover_color=theme.RED_BTN_HOVER,
                text_color="#ffffff",
            )
        if hasattr(self, "_mute_btn") and self._mute_btn.winfo_exists():
            self._mute_btn.configure(
                state="normal",
                text="Mic On",
                image=icons.get_icon("mic", 16, "on_accent"),
                fg_color=theme.GREEN_BTN,
                hover_color=theme.GREEN_BTN_HOVER,
                text_color="#ffffff",
            )
        if self._hands_free_var.get() and not self._voice.is_hands_free and not self._voice.is_recording:
            self._start_hands_free()
        play_chime("call_start", self._out_dev_idx, self._chimes_enabled)
        self._restore_idle_state()

    def _flush_sync_pending_render(self) -> None:
        """Render any deferred Voice Sync Markdown + stats immediately on the main thread."""
        pending_mark = getattr(self, "_sync_pending_mark", "")
        pending_content = getattr(self, "_sync_pending_content", "")
        pending_meta = getattr(self, "_sync_pending_meta_line", "")
        if not pending_mark and not pending_content:
            return
        self._sync_pending_mark = ""
        self._sync_pending_content = ""
        self._sync_pending_meta_line = ""
        tb = getattr(self._transcript, "_textbox", None) if hasattr(self, "_transcript") else None
        replaced = False
        if tb is not None and pending_mark and pending_content:
            try:
                if pending_mark in tb.mark_names():
                    self._transcript.configure(state="normal")
                    try:
                        tb.delete(pending_mark, "end-1c")
                        MarkdownTranscriptHelper.insert_markdown(tb, pending_content)
                        tb.insert("end", "\n")
                        tb.see("end")
                        tb.mark_unset(pending_mark)
                    finally:
                        self._transcript.configure(state="disabled")
                    replaced = True
            except Exception:
                replaced = False
        if not replaced:
            if pending_content:
                self._transcript.configure(state="normal")
                MarkdownTranscriptHelper.insert_markdown(self._transcript._textbox, pending_content)
                self._transcript._textbox.insert("end", "\n")
                self._transcript.see("end")
                self._transcript.configure(state="disabled")
            else:
                self._append_text("\n")
        if pending_meta:
            self._append_text(pending_meta, "dim")

    def _end_voice_call(self) -> None:
        self._voice_session_gen += 1
        self._in_call = False
        was_sync_active = bool(getattr(self, "_sync_active", False))
        self._sync_active = False
        self._sync_raw_buf = ""
        self._sync_in_code = False
        if self._generating or getattr(self, "_sync_pending_mark", ""):
            self._sync_suppress_interrupt_id = getattr(self, "_sync_turn_id", 0)
        self._stop_hands_free()
        if self._voice.is_recording:
            try:
                self._voice.stop_recording()
            except Exception:
                pass
        self._voice.stop_speaking()
        with self._interrupt_lock:
            self._pending_interrupt_info = None
        if getattr(self, "_sync_pending_mark", "") and not getattr(self, "_sync_interrupted", False):
            self._flush_sync_pending_render()
        elif was_sync_active and self._generating and getattr(self, "_sync_full_content", "") and not self._in_thinking_block:
            mark_name = getattr(self, "_assistant_mark", "")
            tb = getattr(self._transcript, "_textbox", None) if hasattr(self, "_transcript") else None
            if tb is not None and mark_name and mark_name in tb.mark_names():
                try:
                    self._transcript.configure(state="normal")
                    try:
                        tb.delete(mark_name, "end-1c")
                        tb.insert("end", self._sync_full_content)
                        tb.see("end")
                    finally:
                        self._transcript.configure(state="disabled")
                except Exception:
                    pass
        self._muted = False
        self._voice.set_muted(False)
        if hasattr(self, "_call_btn") and self._call_btn.winfo_exists():
            self._call_btn.configure(
                text="Start Call",
                image=icons.get_icon("phone", 16, "on_accent"),
                fg_color=theme.GREEN_BTN,
                hover_color=theme.GREEN_BTN_HOVER,
                text_color="#ffffff",
            )
        if hasattr(self, "_mute_btn") and self._mute_btn.winfo_exists():
            self._mute_btn.configure(
                state="disabled",
                text="Mic On",
                image=icons.get_icon("mic", 16, "dim"),
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=self.TEXT_DIM,
            )
        play_chime("call_end", self._out_dev_idx, self._chimes_enabled)
        self._restore_idle_state()

    def _toggle_mic_mute(self) -> None:
        if not self._in_call:
            return
        self._muted = not self._muted
        self._voice.set_muted(self._muted)
        if self._muted:
            self._hf_hearing_speech = False
            if hasattr(self, "_level_bar") and self._level_bar.winfo_exists():
                self._level_bar.set(0.0)
                self._level_bar.configure(progress_color=self.GREEN)
            if hasattr(self, "_mute_btn") and self._mute_btn.winfo_exists():
                self._mute_btn.configure(
                    text="Muted",
                    image=icons.get_icon("mic_off", 16, "on_accent"),
                    fg_color=theme.RED_BTN,
                    hover_color=theme.RED_BTN_HOVER,
                    text_color="#ffffff",
                )
            if (
                not self._generating
                and not self._transcribing
                and not self._voice.is_speaking
                and not self._voice.is_speech_session_active
            ):
                self._set_state_ui("Muted", self.RED)
        else:
            if hasattr(self, "_mute_btn") and self._mute_btn.winfo_exists():
                self._mute_btn.configure(
                    text="Mic On",
                    image=icons.get_icon("mic", 16, "on_accent"),
                    fg_color=theme.GREEN_BTN,
                    hover_color=theme.GREEN_BTN_HOVER,
                    text_color="#ffffff",
                )
            if (
                not self._generating
                and not self._transcribing
                and not self._voice.is_speaking
                and not self._voice.is_speech_session_active
            ):
                self._restore_idle_state()

    def _on_level(self, level: float) -> None:
        self._post_ui(lambda lv=level: self._level_bar.set(lv))

    def _on_talk_clicked(self) -> None:
        if not self._deps_ok:
            self._append_text("❌ Voice dependencies missing. Install with: pip install sounddevice numpy faster-whisper kokoro-onnx\n", "error")
            return
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._interrupt_all()
            return
        if self._transcribing:
            return
        if self._voice.is_recording:
            self._stop_ptt_and_send()
            return
        if self._in_call and self._hands_free_var.get():
            if self._hf_hearing_speech:
                self._voice.force_send_hands_free()
            else:
                self._toggle_mic_mute()
            return
        self._start_ptt_recording()

    def _start_ptt_recording(self) -> None:
        if not self._deps_ok or self._voice.is_recording:
            return
        if self._muted:
            self._append_text("🔇 Microphone is muted — unmute before using Talk.\n", "dim")
            self._set_state_ui("Muted", self.RED)
            return
        dev_idx = self._input_dev_map.get(self._mic_var.get())
        try:
            self._voice.set_busy(True)
            self._voice.start_recording(device_index=dev_idx, on_level=self._on_level)
            self._set_state_ui("Listening...", self.AMBER)
        except Exception as exc:
            self._voice.set_busy(False)
            self._append_text(f"❌ Mic error: {exc}\n", "error")
            self._set_state_ui("Idle", self.TEXT_DIM)

    def _stop_ptt_and_send(self) -> None:
        if not self._voice.is_recording:
            return
        stt_model = self._whisper_model_name
        gen = self._voice_session_gen
        with self._transcribe_lock:
            self._transcribing = True
        self._set_state_ui("Transcribing...", self.BLUE)
        self._level_bar.set(0.0)

        def _work():
            return self._voice.stop_recording_and_transcribe(model_size=stt_model)

        def _done(res):
            text, elapsed = res
            if not self._post_ui(lambda t=text, e=elapsed, g=gen: self._on_transcript_ready(t, e, session_gen=g)):
                with self._transcribe_lock:
                    self._transcribing = False
                self._voice.set_busy(False)

        def _err(exc):
            with self._transcribe_lock:
                self._transcribing = False
            self._voice.set_busy(False)
            err_msg = str(exc)
            self._post_ui(
                lambda msg=err_msg, g=gen: (
                    g == self._voice_session_gen and self._append_text(f"❌ STT error: {msg}\n", "error"),
                    self._restore_idle_state(),
                )
            )

        run_in_thread(_work, on_success=_done, on_error=_err)

    def on_activated(self) -> None:
        """Background-prewarm voice weights on tab open without grabbing the microphone."""
        if self._deps_ok:
            self._voice.prewarm_models(
                self._whisper_model_name,
                smart_turn=bool(self._smart_turn_var.get()),
                tts_engine=self._tts_engine,
            )

    def _on_hands_free_toggled(self) -> None:
        enabled = bool(self._hands_free_var.get())
        config.save({"brainstorm_hands_free": enabled})
        if not self._deps_ok:
            self._hands_free_var.set(False)
            return
        if not self._in_call:
            return
        if enabled:
            self._start_hands_free()
        else:
            self._stop_hands_free()

    def _start_hands_free(self) -> None:
        logger = get_voice_logger()
        dev_idx = self._input_dev_map.get(self._mic_var.get())
        try:
            self._hf_hearing_speech = False
            self._voice.set_busy(self._transcribing)
            self._voice.set_generating(self._generating)
            self._voice.set_barge_in_enabled(bool(self._barge_in_var.get()))

            def _on_speech_start() -> None:
                self._hf_hearing_speech = True
                play_chime("listen", self._out_dev_idx, self._chimes_enabled)
                self._post_ui(lambda: self._set_state_ui("Hearing you...", self.AMBER))

            def _on_speech_cancelled() -> None:
                self._hf_hearing_speech = False
                self._post_ui(self._restore_idle_state)

            def _on_barge_in() -> None:
                self._stop_event.set()
                self._hf_hearing_speech = True
                play_chime("barge_in", self._out_dev_idx, self._chimes_enabled)
                logger.info("UI barge-in: interrupting active turn")
                self._post_ui(self._handle_barge_in_ui)

            self._voice.start_hands_free(
                device_index=dev_idx,
                threshold_getter=lambda: self._vad_prob,
                silence_getter=lambda: self._silence_sec,
                on_level=self._on_level,
                on_speech_start=_on_speech_start,
                on_utterance_audio=self._on_hands_free_utterance,
                on_barge_in=_on_barge_in,
                on_speech_cancelled=_on_speech_cancelled,
                smart_turn_getter=lambda: bool(self._smart_turn_enabled),
                smart_turn_patience_getter=lambda: self._smart_turn_patience,
            )
            logger.info(
                "UI Hands-Free activated: mic=%s prob=%.2f pause=%.2fs barge_in=%s",
                self._mic_var.get(),
                self._vad_prob,
                self._silence_sec,
                bool(self._barge_in_var.get()),
            )
            self._set_state_ui("Ready (In Call)", self.GREEN)
        except Exception as exc:
            logger.exception("UI Hands-Free failed to start")
            self._hands_free_var.set(False)
            self._hf_hearing_speech = False
            self._append_text(f"❌ Hands-free mic error: {exc}\n", "error")
            self._restore_idle_state()

    def _handle_barge_in_ui(self) -> None:
        if not self.winfo_exists():
            return
        self._cancel_active_approvals()
        self._flush_interrupted_turn(was_speech=True)
        self._turn_id += 1
        self._generating = False
        self._voice.set_generating(False)
        self._append_text("\n⏹ Interrupted (barge-in).\n\n", "dim")
        self._set_state_ui("Hearing you...", self.AMBER)

    def _stop_hands_free(self) -> None:
        get_voice_logger().info("UI Hands-Free stopped")
        self._hf_hearing_speech = False
        self._voice.stop_hands_free()
        self._level_bar.set(0.0)
        self._level_bar.configure(progress_color=self.GREEN)
        if not self._generating and not self._transcribing and not self._voice.is_speaking:
            self._restore_idle_state()

    def _on_hands_free_utterance(self, audio_np: Any) -> None:
        logger = get_voice_logger()
        self._hf_hearing_speech = False
        gen = self._voice_session_gen
        with self._transcribe_lock:
            if (
                self._generating
                or self._transcribing
                or self._voice.is_speaking
                or self._voice.is_speech_session_active
            ):
                logger.info("Skipping hands-free utterance because pipeline is busy")
                return
            self._transcribing = True
        self._voice.set_busy(True)
        stt_model = self._whisper_model_name
        logger.info("UI starting hands-free STT: samples=%d model=%s", len(audio_np), stt_model)
        self._post_ui(lambda: self._set_state_ui("Transcribing...", self.BLUE))
        posted = False
        try:
            text, elapsed = self._voice.transcribe_audio(audio_np, model_size=stt_model)
            posted = bool(
                self._post_ui(
                    lambda t=text, e=elapsed, g=gen: self._on_transcript_ready(t, e, session_gen=g)
                )
            )
        except Exception as exc:
            logger.exception("UI hands-free STT error")
            err_msg = str(exc)
            self._post_ui(
                lambda msg=err_msg, g=gen: (
                    g == self._voice_session_gen and self._append_text(f"❌ STT error: {msg}\n", "error"),
                    self._restore_idle_state(),
                )
            )
        finally:
            if not posted:
                with self._transcribe_lock:
                    self._transcribing = False
                self._voice.set_busy(False)

    def _on_transcript_ready(self, text: str, elapsed: float, session_gen: int | None = None) -> None:
        logger = get_voice_logger()
        try:
            with self._transcribe_lock:
                self._transcribing = False
            self._hf_hearing_speech = False
            self._voice.set_busy(False)
            if session_gen is not None and session_gen != self._voice_session_gen:
                logger.info(
                    "Discarding stale transcript (gen=%s != current=%s)",
                    session_gen,
                    self._voice_session_gen,
                )
                self._restore_idle_state()
                return
            clean = (text or "").strip()
            if not clean:
                logger.info("Transcript empty after %.2fs; returning to idle", elapsed)
                self._restore_idle_state()
                return
            logger.info("Transcript ready (%.2fs, %d chars) -> starting turn", elapsed, len(clean))
            self._last_stt_sec = elapsed
            self._start_turn(clean)
        finally:
            with self._transcribe_lock:
                self._transcribing = False
            self._voice.set_busy(False)

    # ------------------------------------------------------------------
    # LLM Streaming + Sentence-by-Sentence Kokoro TTS
    # ------------------------------------------------------------------

    def _on_enter_pressed(self, event):
        if event.state & 0x0001:  # Shift+Enter inserts newline
            return None
        palette = getattr(self, "_slash_palette", None)
        if palette is not None and palette.is_visible():
            palette.confirm_selection()
            return "break"
        self._send_text_input()
        return "break"

    def _on_input_key_release(self, event=None) -> None:
        palette = getattr(self, "_slash_palette", None)
        if palette is None or not hasattr(self, "_input_box"):
            return
        keysym = str(getattr(event, "keysym", "") or "")
        if keysym in ("Up", "Down", "Tab", "Escape", "Return") and palette.is_visible():
            return
        if keysym == "Escape":
            palette.hide()
            return
        raw = self._input_box.get("1.0", "end-1c")
        if "\n" not in raw and raw.startswith("/"):
            if hasattr(self, "_input_row"):
                palette.set_anchor(self._input_row)
            palette.show(self._build_slash_items(), query=raw)
        else:
            palette.hide()

    def _on_input_nav_key(self, key: str) -> str | None:
        palette = getattr(self, "_slash_palette", None)
        if palette is None or not palette.is_visible():
            return None
        if key == "up":
            palette.move_selection(-1)
        elif key == "down":
            palette.move_selection(1)
        elif key == "tab":
            palette.confirm_selection()
        elif key == "escape":
            palette.hide()
        return "break"

    def _build_slash_items(self) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        for p in get_all_presets():
            items.append(
                {
                    "command": f"/preset {p.id}",
                    "label": p.description or p.label,
                    "category": "Preset",
                }
            )
        items.append(
            {
                "command": "/mcp all",
                "label": "Use all connected MCP servers for this project",
                "category": "MCP",
            }
        )
        mcp_mgr = getattr(self, "_mcp", None) or getattr(self, "_mcp_manager", None)
        if mcp_mgr is not None and hasattr(mcp_mgr, "list_servers"):
            try:
                for srv in mcp_mgr.list_servers():
                    srv_name = str(getattr(srv, "name", srv) or "").strip()
                    if srv_name:
                        items.append(
                            {
                                "command": f"/mcp {srv_name}",
                                "label": f"Toggle '{srv_name}' in project MCP scope",
                                "category": "MCP",
                            }
                        )
            except Exception:
                pass
        items.extend(
            [
                {
                    "command": "/compact",
                    "label": "Compact older messages into a summary",
                    "category": "Thread",
                },
                {
                    "command": "/fork",
                    "label": "Branch active thread into a new copy",
                    "category": "Thread",
                },
                {
                    "command": "/clear",
                    "label": "Clear all messages in the active thread",
                    "category": "Thread",
                },
            ]
        )
        for name, prompt_text in config.get_prompt_snippets().items():
            items.append(
                {
                    "command": f"/{name}",
                    "label": truncate(" ".join(prompt_text.split()), 52),
                    "category": "Snippet",
                }
            )
        return items

    def _on_slash_command_selected(self, cmd: str) -> None:
        clean = str(cmd or "").strip()
        if not clean:
            return
        if clean.startswith("/preset "):
            pid = clean[len("/preset ") :].strip()
            preset = get_preset(pid)
            if preset is not None:
                self._apply_preset(preset.id, persist_global=True, persist_project=True)
                self._append_text(f"🎛 Switched preset → {preset.label}\n", "dim")
            self._input_box.delete("1.0", "end")
            self._input_box.focus_set()
            return

        if clean == "/mcp all":
            config.update_project_brainstorm_settings(
                self._active_project_path, {"mcp_servers": None}
            )
            self._append_text(
                "🔌 Project MCP scope cleared (all connected servers allowed).\n", "dim"
            )
            self._input_box.delete("1.0", "end")
            self._input_box.focus_set()
            return

        if clean.startswith("/mcp "):
            srv_name = clean[len("/mcp ") :].strip()
            if srv_name:
                proj_cfg = config.get_project_brainstorm_settings(self._active_project_path)
                cur = proj_cfg.get("mcp_servers")
                if isinstance(cur, list):
                    if srv_name in cur:
                        new_list = [s for s in cur if s != srv_name]
                        action = "removed from"
                    else:
                        new_list = [*cur, srv_name]
                        action = "added to"
                else:
                    new_list = [srv_name]
                    action = "scoped to"
                config.update_project_brainstorm_settings(
                    self._active_project_path, {"mcp_servers": new_list}
                )
                self._append_text(
                    f"🔌 MCP server '{srv_name}' {action} project scope ({len(new_list)} selected).\n",
                    "dim",
                )
            self._input_box.delete("1.0", "end")
            self._input_box.focus_set()
            return

        if clean == "/compact":
            self._input_box.delete("1.0", "end")
            self._compact_now()
            return

        if clean == "/fork":
            self._input_box.delete("1.0", "end")
            self._fork_active_thread()
            return

        if clean == "/clear":
            self._input_box.delete("1.0", "end")
            self._clear_session()
            return

        snip_name = clean.lstrip("/")
        snippets = config.get_prompt_snippets()
        if snip_name in snippets:
            self._input_box.delete("1.0", "end")
            self._input_box.insert("1.0", snippets[snip_name])
            self._input_box.focus_set()

    def _send_text_input(self) -> None:
        palette = getattr(self, "_slash_palette", None)
        if palette is not None and palette.is_visible():
            palette.hide()
        text = self._input_box.get("1.0", "end").strip()
        has_images = bool(getattr(self, "_pending_images", None) or getattr(self, "_pending_image_b64", None))
        has_files = bool(getattr(self, "_pending_files", None))
        if not text:
            if has_files:
                text = "Please review the attached file(s)."
            elif has_images:
                text = "Please inspect the attached image(s)."
            else:
                return
        if self._generating or self._voice.is_speaking or self._voice.is_speech_session_active:
            self._interrupt_all()
        self._input_box.delete("1.0", "end")
        self._last_stt_sec = 0.0
        self._start_turn(text)

    def _resolve_think_param(self, model_name: str | None = None) -> bool | str | None:
        m = (
            model_name
            or getattr(self, "_active_model_name", "")
            or self._display_to_model.get(self._model_var.get(), "")
        )
        saved_think = config.get_model_config(m).get("think") if m else None
        return resolve_think_param_for_model(
            self._effort_var.get(),
            getattr(self, "_active_model_thinking_levels", []),
            saved_think,
        )

    def _on_tools_toggled(self) -> None:
        config.save({"brainstorm_tools_enabled": bool(self._tools_var.get())})

    def _on_plan_mode_toggled(self) -> None:
        enabled = bool(self._plan_mode_var.get())
        self._plan_mode_enabled = enabled
        config.save({"brainstorm_plan_mode": enabled})

    def _open_skills_dialog(self) -> None:
        SkillsManagerDialog(
            self,
            self._skills,
            self._active_project_path,
            self._persona_name,
            list(self._active_skills),
            on_apply=self._on_skills_applied,
        )

    def _on_skills_applied(self, persona: str, active_skills: list[str]) -> None:
        self._persona_name = persona
        self._active_skills = list(active_skills)
        config.save(
            {
                "brainstorm_persona": persona,
                "brainstorm_active_skills": self._active_skills,
            }
        )
        self._append_text(
            f"🎭 Applied persona '{persona}' ({len(self._active_skills)} active skill(s)).\n\n",
            "dim",
        )

    def _open_permissions_popover(self) -> None:
        if self._perm_popover is not None and self._perm_popover.winfo_exists():
            self._perm_popover.destroy()
            self._perm_popover = None
            return
        if (time.monotonic() - self._perm_popover_closed_at) < 0.20:
            return
        settings_default = normalize_permission_mode(str(config.get("local_permissions") or "auto"))
        pop = LocalPermissionsPopover(
            self,
            anchor_widget=self._perm_btn,
            current_mode=self._permission_mode,
            settings_default=settings_default,
            on_select=self._on_permission_mode_selected,
        )
        self._perm_popover = pop

        def _on_pop_destroy(event) -> None:
            if event.widget is pop:
                if getattr(pop, "_closed_by_focus_out", False):
                    self._perm_popover_closed_at = time.monotonic()
                if self._perm_popover is pop:
                    self._perm_popover = None

        pop.bind("<Destroy>", _on_pop_destroy, add="+")

    def _on_permission_mode_selected(self, mode: str) -> None:
        norm = normalize_permission_mode(mode)
        self._permission_mode = norm
        self._terminal.policy = norm
        label, color = format_permission_pill(norm)
        if hasattr(self, "_perm_btn") and self._perm_btn.winfo_exists():
            self._perm_btn.configure(text=label, text_color=color)

    def _apply_live_brainstorm_settings(self, updates: dict[str, Any]) -> None:
        """Apply validated Brainstorm settings updates onto live UI/engine state on the main thread."""
        if not isinstance(updates, dict) or not updates:
            return
        snapshot = dict(updates)

        def _apply() -> None:
            if "brainstorm_vad_prob" in snapshot:
                val = round(max(0.20, min(0.85, float(snapshot["brainstorm_vad_prob"]))), 2)
                self._vad_prob = val
                if hasattr(self, "_vad_lbl") and self._vad_lbl.winfo_exists():
                    self._vad_lbl.configure(text=f"VAD {val:.2f}")
            if "brainstorm_silence_sec" in snapshot:
                sec = round(max(0.6, min(2.0, float(snapshot["brainstorm_silence_sec"]))), 2)
                self._silence_sec = sec
                if hasattr(self, "_pause_var"):
                    self._pause_var.set(f"{sec:.1f}s")
            if "brainstorm_smart_turn_patience" in snapshot:
                p_key = str(snapshot["brainstorm_smart_turn_patience"] or "balanced").strip().lower()
                if p_key in SMART_TURN_PATIENCE_PROFILES:
                    self._smart_turn_patience = p_key
            if "brainstorm_barge_in" in snapshot:
                enabled = bool(snapshot["brainstorm_barge_in"])
                if hasattr(self, "_barge_in_var"):
                    self._barge_in_var.set(enabled)
                if hasattr(self, "_voice"):
                    self._voice.set_barge_in_enabled(enabled)
            if "brainstorm_kokoro_voice" in snapshot:
                voice_val = str(snapshot["brainstorm_kokoro_voice"])
                if voice_val in KOKORO_VOICES and hasattr(self, "_voice_var"):
                    self._voice_var.set(voice_val)
            if "brainstorm_speed" in snapshot:
                spd = round(max(0.8, min(1.5, float(snapshot["brainstorm_speed"]))), 1)
                if hasattr(self, "_speed_var"):
                    self._speed_var.set(f"{spd:.1f}x")
            if "brainstorm_whisper_model" in snapshot:
                w_val = str(snapshot["brainstorm_whisper_model"])
                if w_val in WHISPER_MODELS:
                    changed = w_val != self._whisper_model_name
                    self._whisper_model_name = w_val
                    if hasattr(self, "_whisper_var"):
                        self._whisper_var.set(w_val)
                    if changed and getattr(self, "_in_call", False) and getattr(self, "_deps_ok", False):
                        self._voice.prewarm_models(
                            w_val,
                            smart_turn=bool(getattr(self, "_smart_turn_enabled", False)),
                        )
            if "brainstorm_chimes" in snapshot:
                c_val = bool(snapshot["brainstorm_chimes"])
                self._chimes_enabled = c_val
                if hasattr(self, "_chimes_var"):
                    self._chimes_var.set(c_val)
            if "brainstorm_voice_sync" in snapshot:
                vs_val = bool(snapshot["brainstorm_voice_sync"])
                self._voice_sync_enabled = vs_val
                if hasattr(self, "_voice_sync_var"):
                    self._voice_sync_var.set(vs_val)
            if "brainstorm_hands_free" in snapshot:
                hf_val = bool(snapshot["brainstorm_hands_free"])
                if hasattr(self, "_hands_free_var"):
                    prev_hf = bool(self._hands_free_var.get())
                    self._hands_free_var.set(hf_val)
                    if hf_val != prev_hf or (
                        getattr(self, "_in_call", False) and hf_val != bool(self._voice.is_hands_free)
                    ):
                        self._on_hands_free_toggled()
            if "brainstorm_smart_turn" in snapshot:
                st_val = bool(snapshot["brainstorm_smart_turn"])
                self._smart_turn_enabled = st_val
                if hasattr(self, "_smart_turn_var"):
                    self._smart_turn_var.set(st_val)
                if st_val and getattr(self, "_deps_ok", False) and hasattr(self, "_voice") and not self._voice.is_smart_turn_ready():
                    def _fetch_smart_turn() -> bool:
                        self._voice.download_smart_turn()
                        if self._voice.is_smart_turn_ready():
                            self._voice.load_smart_turn()
                        return self._voice.is_smart_turn_ready()

                    run_in_thread(
                        _fetch_smart_turn,
                        on_error=lambda exc: get_voice_logger().warning("Smart Turn setup failed: %s", exc),
                    )
            if "local_permissions" in snapshot:
                norm = normalize_permission_mode(str(snapshot["local_permissions"]))
                self._permission_mode = norm
                if hasattr(self, "_terminal"):
                    self._terminal.policy = norm
                label, color = format_permission_pill(norm)
                if hasattr(self, "_perm_btn") and self._perm_btn.winfo_exists():
                    self._perm_btn.configure(text=label, text_color=color)

        self._post_ui(_apply)

    def _cancel_active_approvals(self) -> None:
        for dlg, finish_fn in list(getattr(self, "_active_approvals", [])):
            try:
                finish_fn(False)
            except Exception:
                try:
                    if dlg.winfo_exists():
                        dlg.destroy()
                except Exception:
                    pass
        lock = getattr(self, "_approval_lock", None)
        pending = getattr(self, "_pending_approval_events", None)
        if lock is not None and pending is not None:
            with lock:
                events = list(pending)
                pending.clear()
            for evt in events:
                evt.set()

    def _approve_tool_action(self, action_label: str, detail: str) -> bool:
        """Prompt user on the Tk main thread before running a gated tool action."""
        if getattr(self, "_closing", False) is True:
            return False
        if threading.current_thread() is threading.main_thread():
            return False
        req_turn_id = getattr(self, "_turn_id", 0)
        done_evt = threading.Event()
        decision = {"allow": False}

        def _show_modal() -> None:
            if getattr(self, "_closing", False) is True or not self.winfo_exists() or req_turn_id != getattr(self, "_turn_id", 0):
                done_evt.set()
                return
            dlg = ctk.CTkToplevel(self)
            dlg.title("Approve Tool Action")
            dlg.configure(fg_color=theme.BG)
            dlg.transient(self)
            dlg.grab_set()
            dlg.focus_force()

            timeout_id: str | None = None
            entry_pair: tuple[ctk.CTkToplevel, Any] | None = None

            def _finish(allow: bool) -> None:
                if entry_pair is not None and entry_pair in self._active_approvals:
                    self._active_approvals.remove(entry_pair)
                if timeout_id is not None:
                    try:
                        dlg.after_cancel(timeout_id)
                    except Exception:
                        pass
                if not done_evt.is_set():
                    decision["allow"] = allow
                    done_evt.set()
                try:
                    if dlg.winfo_exists():
                        dlg.destroy()
                except Exception:
                    pass

            entry_pair = (dlg, _finish)
            self._active_approvals.append(entry_pair)
            timeout_id = dlg.after(120_000, lambda: _finish(False))

            dlg.protocol("WM_DELETE_WINDOW", lambda: _finish(False))
            dlg.bind("<Escape>", lambda _: _finish(False))

            ctk.CTkLabel(
                dlg,
                text=f"Allow {action_label}?",
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=theme.TEXT,
                anchor="w",
            ).pack(fill="x", padx=16, pady=(14, 6))

            detail_box = ctk.CTkTextbox(
                dlg,
                height=100,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                text_color=theme.TEXT,
                font=ctk.CTkFont(family="Consolas", size=11),
                wrap="word",
            )
            detail_box.pack(fill="both", expand=True, padx=16, pady=(0, 12))
            detail_box.insert("1.0", detail or "(no arguments)")
            detail_box.configure(state="disabled")

            btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
            btn_row.pack(fill="x", padx=16, pady=(0, 14))
            ctk.CTkButton(
                btn_row,
                text="Deny",
                width=84,
                height=30,
                corner_radius=6,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=theme.TEXT,
                command=lambda: _finish(False),
            ).pack(side="right", padx=(8, 0))
            ctk.CTkButton(
                btn_row,
                text="Allow",
                width=84,
                height=30,
                corner_radius=6,
                fg_color=theme.GREEN,
                hover_color=theme.GREEN_HOVER,
                text_color="#ffffff",
                font=ctk.CTkFont(weight="bold"),
                command=lambda: _finish(True),
            ).pack(side="right")

            theme.center_window(dlg, self, 480, 240)

        lock = getattr(self, "_approval_lock", None)
        pending = getattr(self, "_pending_approval_events", None)
        if lock is not None and pending is not None:
            with lock:
                pending.add(done_evt)
        try:
            if self._post_ui(_show_modal) is False:
                return False
            done_evt.wait(timeout=120.0)
            return bool(decision["allow"])
        finally:
            if lock is not None and pending is not None:
                with lock:
                    pending.discard(done_evt)

    def _toggle_artifact_drawer(self) -> None:
        if self._drawer_visible:
            self._drawer_visible = False
            self._drawer_sash.grid_forget()
            self._artifact_drawer.grid_forget()
        else:
            self._show_artifact_drawer()

    def _show_artifact_drawer(self, tab_name: str | None = None) -> None:
        if not self.winfo_exists():
            return
        if not self._drawer_visible:
            avail_w = self._logical_width()
            if self._nav_visible and 0 < avail_w < 1080:
                self._toggle_nav_panel()
            self._drawer_visible = True
            self._drawer_sash.grid(row=0, column=3, sticky="nsew")
            self._artifact_drawer.grid(row=0, column=4, sticky="nsew")
            self._artifact_drawer.grid_propagate(False)
            self._artifact_drawer.configure(width=self._drawer_width)
            self._artifact_drawer.set_drawer_width(self._drawer_width)
        if tab_name:
            self._artifact_drawer.select_tab(tab_name)

    def _approve_command(self, command: str, category: str, reason: str = "") -> bool:
        """Prompt user on the Tk main thread before running a terminal command."""
        if getattr(self, "_closing", False) is True:
            return False
        if threading.current_thread() is threading.main_thread():
            return False
        req_turn_id = getattr(self, "_turn_id", 0)
        done_evt = threading.Event()
        decision = {"allow": False}
        clean_reason = (reason or "").strip()

        def _show_modal() -> None:
            if getattr(self, "_closing", False) is True or not self.winfo_exists() or req_turn_id != getattr(self, "_turn_id", 0):
                done_evt.set()
                return
            dlg = ctk.CTkToplevel(self)
            dlg.title("Approve Terminal Command")
            dlg.configure(fg_color=theme.BG)
            dlg.transient(self)
            dlg.grab_set()
            dlg.focus_force()

            timeout_id: str | None = None
            entry_pair: tuple[ctk.CTkToplevel, Any] | None = None

            def _finish(allow: bool) -> None:
                if entry_pair is not None and entry_pair in self._active_approvals:
                    self._active_approvals.remove(entry_pair)
                if timeout_id is not None:
                    try:
                        dlg.after_cancel(timeout_id)
                    except Exception:
                        pass
                if not done_evt.is_set():
                    decision["allow"] = allow
                    done_evt.set()
                try:
                    if dlg.winfo_exists():
                        dlg.destroy()
                except Exception:
                    pass

            entry_pair = (dlg, _finish)
            self._active_approvals.append(entry_pair)
            timeout_id = dlg.after(120_000, lambda: _finish(False))

            dlg.protocol("WM_DELETE_WINDOW", lambda: _finish(False))
            dlg.bind("<Escape>", lambda _: _finish(False))

            ctk.CTkLabel(
                dlg,
                text=f"Run {category} command?",
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=theme.TEXT,
                anchor="w",
            ).pack(fill="x", padx=16, pady=(14, 6))

            cmd_box = ctk.CTkTextbox(
                dlg,
                height=110 if clean_reason else 82,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                text_color=theme.TEXT,
                font=ctk.CTkFont(family="Consolas", size=11),
                wrap="word",
            )
            cmd_box.pack(fill="both", expand=True, padx=16, pady=(0, 12))
            display_body = (
                f"🛡 Auto-elevated to Request Review\n{clean_reason}\n\nCommand:\n{command}"
                if clean_reason
                else command
            )
            cmd_box.insert("1.0", display_body)
            cmd_box.configure(state="disabled")

            btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
            btn_row.pack(fill="x", padx=16, pady=(0, 14))
            ctk.CTkButton(
                btn_row,
                text="Deny",
                width=84,
                height=30,
                corner_radius=6,
                fg_color=theme.SURFACE,
                hover_color=theme.SURFACE_HOVER,
                text_color=theme.TEXT,
                command=lambda: _finish(False),
            ).pack(side="right", padx=(8, 0))
            ctk.CTkButton(
                btn_row,
                text="Allow",
                width=84,
                height=30,
                corner_radius=6,
                fg_color=theme.GREEN,
                hover_color=theme.GREEN_HOVER,
                text_color="#ffffff",
                font=ctk.CTkFont(weight="bold"),
                command=lambda: _finish(True),
            ).pack(side="right")

            theme.center_window(dlg, self, 480 if clean_reason else 460, 260 if clean_reason else 220)

        lock = getattr(self, "_approval_lock", None)
        pending = getattr(self, "_pending_approval_events", None)
        if lock is not None and pending is not None:
            with lock:
                pending.add(done_evt)
        try:
            if self._post_ui(_show_modal) is False:
                return False
            done_evt.wait(timeout=120.0)
            return bool(decision["allow"])
        finally:
            if lock is not None and pending is not None:
                with lock:
                    pending.discard(done_evt)

    def _proceed_from_plan(self) -> None:
        if self._generating:
            self._append_text("⚠ Wait for the current turn to finish before executing the plan.\n\n", "error")
            return
        self._plan_mode_var.set(False)
        self._plan_mode_enabled = False
        config.save({"brainstorm_plan_mode": False})
        if self._plan_state is None:
            self._plan_state = PlanState()
        self._plan_state.approved = True
        self._start_turn("Proceed with the approved plan and execute each step cleanly, verifying your work.")

    def _undo_by_id(self, undo_id: str) -> None:
        ok, msg = self._tools.undo_manager.undo(undo_id)
        self._append_text(f"↩ {msg}\n\n", "dim" if ok else "error")
        self._refresh_project_files()
        self._rebuild_context()
        self._render_nav_content()
        self._refresh_undo_button()

    def _on_chimes_toggled(self) -> None:
        enabled = bool(self._chimes_var.get())
        self._chimes_enabled = enabled
        config.save({"brainstorm_chimes": enabled})

    def _open_memory_dialog(self) -> None:
        _MemoryEditorDialog(self, self._active_project_path)

    def _open_mcp_dialog(self) -> None:
        MCPManagerDialog(self, self._mcp)

    @staticmethod
    def _encode_image_pil(img: Any) -> str:
        """Resize image (max 1280px), normalize mode safely, and return PNG base64."""
        return _encode_pil_image(img)

    def _refresh_attachment_chips(self) -> None:
        has_imgs = bool(getattr(self, "_pending_images", None))
        has_files = bool(getattr(self, "_pending_files", None))
        shot_badge = getattr(self, "_shot_badge", None)
        file_badge = getattr(self, "_file_badge", None)
        chip_frame = getattr(self, "_attach_chip_frame", None)

        if shot_badge is not None and shot_badge.winfo_exists():
            if has_imgs:
                if shot_badge.winfo_manager() == "":
                    shot_badge.pack(side="left", padx=(0, 6))
            elif shot_badge.winfo_manager() != "":
                shot_badge.pack_forget()

        if file_badge is not None and file_badge.winfo_exists():
            if has_files:
                if file_badge.winfo_manager() == "":
                    file_badge.pack(side="left", padx=(0, 6))
            elif file_badge.winfo_manager() != "":
                file_badge.pack_forget()

        if chip_frame is not None and chip_frame.winfo_exists():
            if has_imgs or has_files:
                chip_frame.grid(row=0, column=0, columnspan=5, sticky="w", pady=(0, 4))
            else:
                chip_frame.grid_forget()

    def _add_pending_images(
        self,
        b64_list: list[str],
        meta_list: list[dict[str, str]] | None = None,
    ) -> None:
        clean: list[str] = []
        clean_meta: list[dict[str, str]] = []
        for idx, b in enumerate(b64_list):
            if not (isinstance(b, str) and b):
                continue
            clean.append(b)
            raw_m = meta_list[idx] if meta_list and idx < len(meta_list) else None
            if isinstance(raw_m, dict):
                clean_meta.append(
                    {
                        "name": str(raw_m.get("name") or "pasted_image.png"),
                        "source": str(raw_m.get("source") or "paste"),
                    }
                )
            else:
                clean_meta.append({"name": "pasted_image.png", "source": "paste"})
        if not clean:
            return
        if not hasattr(self, "_pending_image_meta"):
            self._pending_image_meta = []
        self._pending_images.extend(clean)
        self._pending_image_meta.extend(clean_meta)
        self._pending_image_b64 = self._pending_images[0]
        count = len(self._pending_images)
        label = f"🖼 {count} image{'s' if count != 1 else ''} ✕"
        if hasattr(self, "_shot_badge") and self._shot_badge.winfo_exists():
            self._shot_badge.configure(text=label)
        self._refresh_attachment_chips()

    def _add_pending_files(self, files: list[dict[str, Any]]) -> None:
        clean = [dict(f) for f in files if isinstance(f, dict) and f.get("kind") == "file"]
        if not clean:
            return
        existing_paths = {str(f.get("path") or "") for f in self._pending_files if f.get("path")}
        for item in clean:
            path_key = str(item.get("path") or "")
            if path_key and path_key in existing_paths:
                self._pending_files = [
                    f for f in self._pending_files if str(f.get("path") or "") != path_key
                ]
            if path_key:
                existing_paths.add(path_key)
            self._pending_files.append(item)
        count = len(self._pending_files)
        if count == 1:
            name = truncate(str(self._pending_files[0].get("name") or "file"), 28)
            label = f"📄 {name} ✕"
        else:
            label = f"📄 {count} files ✕"
        if hasattr(self, "_file_badge") and self._file_badge.winfo_exists():
            self._file_badge.configure(text=label)
        self._refresh_attachment_chips()

    def _on_paste_clipboard(self, _event=None) -> str | None:
        try:
            from PIL import Image, ImageGrab
        except Exception:
            return None
        try:
            clip = ImageGrab.grabclipboard()
        except Exception:
            return None
        if isinstance(clip, Image.Image):
            try:
                b64 = self._encode_image_pil(clip)
            except Exception:
                return None
            self._add_pending_images([b64], [{"name": "pasted_image.png", "source": "paste"}])
            self._append_text("🖼 Pasted image from clipboard.\n\n", "dim")
            return "break"
        if isinstance(clip, (list, tuple)):
            encoded_imgs: list[str] = []
            encoded_img_meta: list[dict[str, str]] = []
            loaded_files: list[dict[str, Any]] = []
            skipped_names: list[str] = []
            for item in clip:
                p = Path(str(item))
                if not p.is_file():
                    continue
                try:
                    loaded = load_attachment_file(p)
                except Exception:
                    skipped_names.append(p.name)
                    continue
                if loaded.get("kind") == "image":
                    b64 = loaded.get("b64")
                    if isinstance(b64, str) and b64:
                        encoded_imgs.append(b64)
                        encoded_img_meta.append({"name": p.name, "source": "paste"})
                elif loaded.get("kind") == "file":
                    loaded_files.append(loaded)
            if encoded_imgs:
                self._add_pending_images(encoded_imgs, encoded_img_meta)
                self._append_text(f"🖼 Pasted {len(encoded_imgs)} image(s) from clipboard.\n\n", "dim")
            if loaded_files:
                self._add_pending_files(loaded_files)
                labels = ", ".join(format_attached_file_label(f) for f in loaded_files)
                self._append_text(f"📎 Pasted {labels} from clipboard.\n\n", "dim")
            if encoded_imgs or loaded_files:
                return "break"
            if skipped_names:
                self._append_text(
                    f"⚠ Could not attach clipboard file(s): {', '.join(skipped_names)}\n\n",
                    "error",
                )
                return "break"
        return None

    def _attach_files(self) -> None:
        paths = filedialog.askopenfilenames(
            parent=self,
            title="Attach File(s) or Image(s)",
            filetypes=[
                (
                    "Supported files",
                    "*.md *.txt *.py *.js *.ts *.json *.yaml *.yml *.toml *.csv *.xml *.html *.css *.log *.docx *.png *.jpg *.jpeg *.webp *.bmp *.gif",
                ),
                (
                    "Documents & Code",
                    "*.md *.txt *.py *.js *.ts *.json *.yaml *.yml *.toml *.csv *.xml *.html *.css *.sql *.sh *.ps1 *.gd *.cs *.cpp *.h *.log *.docx",
                ),
                ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp *.gif"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        encoded_imgs: list[str] = []
        encoded_img_meta: list[dict[str, str]] = []
        loaded_files: list[dict[str, Any]] = []
        for fp in paths:
            try:
                item = load_attachment_file(fp)
            except Exception as exc:
                self._append_text(f"⚠ Could not attach '{Path(fp).name}': {exc}\n\n", "error")
                continue
            if item.get("kind") == "image":
                b64 = item.get("b64")
                if isinstance(b64, str) and b64:
                    encoded_imgs.append(b64)
                    encoded_img_meta.append(
                        {"name": str(item.get("name") or Path(fp).name), "source": "attach"}
                    )
            elif item.get("kind") == "file":
                loaded_files.append(item)
        if encoded_imgs:
            self._add_pending_images(encoded_imgs, encoded_img_meta)
            self._append_text(f"📎 Attached {len(encoded_imgs)} image(s) for your next turn.\n\n", "dim")
        if loaded_files:
            self._add_pending_files(loaded_files)
            labels = ", ".join(format_attached_file_label(f) for f in loaded_files)
            self._append_text(f"📎 Attached {labels} for your next turn.\n\n", "dim")

    def _attach_image_file(self) -> None:
        self._attach_files()

    def _capture_screenshot(self) -> None:
        try:
            from PIL import ImageGrab
        except Exception as exc:
            self._append_text(f"⚠ Screenshot unavailable (Pillow missing): {exc}\n\n", "error")
            return
        try:
            img = ImageGrab.grab()
            b64 = self._encode_image_pil(img)
        except Exception as exc:
            self._append_text(f"⚠ Screenshot capture failed: {exc}\n\n", "error")
            return

        self._add_pending_images([b64], [{"name": "screen_snapshot.png", "source": "screenshot"}])
        self._append_text("📷 Attached screen snapshot for your next turn.\n\n", "dim")

    def _clear_pending_screenshot(self) -> None:
        self._pending_images = []
        self._pending_image_b64 = None
        self._pending_image_meta = []
        self._refresh_attachment_chips()

    def _clear_pending_files(self) -> None:
        self._pending_files = []
        self._refresh_attachment_chips()

    def _refresh_undo_button(self) -> None:
        undo_btn = getattr(self, "_undo_btn", None)
        tools_reg = getattr(self, "_tools", None)
        if undo_btn is None or tools_reg is None or not undo_btn.winfo_exists():
            return
        latest = tools_reg.undo_manager.latest_undo_id()
        undo_btn.configure(state="normal" if latest is not None else "disabled")

    def _on_undo_clicked(self) -> None:
        latest = self._tools.undo_manager.latest_undo_id()
        if not latest:
            self._refresh_undo_button()
            return
        ok, msg = self._tools.undo_manager.undo(latest)
        self._append_text(f"↩ {msg}\n\n", "dim" if ok else "error")
        self._refresh_project_files()
        self._rebuild_context()
        self._render_nav_content()
        self._refresh_undo_button()

    def _mark_assistant_segment_start(self, mark_name: str | None = None) -> None:
        name = mark_name or getattr(self, "_assistant_mark", "")
        if not name or not hasattr(self, "_transcript"):
            return
        tb = getattr(self._transcript, "_textbox", None)
        if tb is None:
            return
        try:
            tb.mark_set(name, "end-1c")
            tb.mark_gravity(name, "left")
        except Exception:
            pass

    def _on_tool_executed(
        self,
        log_line: str,
        ok: bool,
        changed_files: list[str],
        undo_id: str | None,
        refresh_files: bool = False,
        tool_record: dict[str, Any] | None = None,
        tool_images: list[str] | None = None,
    ) -> None:
        if not self.winfo_exists():
            return
        if self._in_thinking_block:
            self._in_thinking_block = False
            self._append_text("\n")

        if tool_record is not None:
            if not hasattr(self, "_tool_call_records"):
                self._tool_call_records = []
            self._tool_call_records.append(tool_record)
            if len(self._tool_call_records) > 200:
                self._tool_call_records = self._tool_call_records[-200:]
            self._tool_rec_seq = getattr(self, "_tool_rec_seq", 0) + 1
            rec_tag = f"tool_rec_{self._tool_rec_seq}"
            tb = self._transcript._textbox
            self._transcript.configure(state="normal")
            tb.insert("end", log_line, ("dim" if ok else "error", rec_tag))
            tb.see("end")
            self._transcript.configure(state="disabled")
            try:
                tb.tag_bind(rec_tag, "<Enter>", lambda _e: tb.configure(cursor="hand2"))
                tb.tag_bind(rec_tag, "<Leave>", lambda _e: tb.configure(cursor=""))
                tb.tag_bind(
                    rec_tag,
                    "<Button-1>",
                    lambda _e, r=tool_record: (self._open_tool_inspector(r), "break")[1],
                )
            except Exception:
                pass
        else:
            self._append_text(log_line, "dim" if ok else "error")

        if tool_images:
            self._render_inline_tool_images(tool_images)
            self._refresh_brain_drawer()

        self._mark_assistant_segment_start()
        if changed_files:
            self._refresh_project_files()
            self._rebuild_context()
            self._render_nav_content()
        elif refresh_files and not getattr(self, "_files_refresh_queued", False):
            self._files_refresh_queued = True
            self._post_ui(self._flush_project_files_refresh)
        if undo_id:
            self._refresh_undo_button()

    def _render_inline_tool_images(self, tool_images: list[str]) -> None:
        """Render clickable inline thumbnails in the transcript outside assistant sync marks."""
        if not hasattr(self, "_transcript"):
            return
        tb = getattr(self._transcript, "_textbox", None)
        if tb is None:
            return
        if not hasattr(self, "_inline_transcript_images"):
            self._inline_transcript_images = []

        inserted_any = False
        try:
            from PIL import Image, ImageTk
        except Exception:
            return

        for b64 in tool_images:
            if not isinstance(b64, str) or not b64:
                continue
            try:
                raw = base64.b64decode(b64)
                with Image.open(io.BytesIO(raw)) as im:
                    thumb = im.copy()
                thumb.thumbnail((240, 160))
                if thumb.mode not in ("RGB", "RGBA"):
                    thumb = thumb.convert("RGBA" if "A" in thumb.mode else "RGB")
                tk_photo = ImageTk.PhotoImage(thumb, master=tb)
            except Exception:
                continue

            self._inline_transcript_images.append(tk_photo)
            self._inline_img_seq = getattr(self, "_inline_img_seq", 0) + 1
            img_tag = f"inline_img_{self._inline_img_seq}"

            try:
                self._transcript.configure(state="normal")
                start_idx = tb.index("end-1c")
                tb.image_create("end", image=tk_photo)
                end_idx = tb.index("end-1c")
                tb.tag_add(img_tag, start_idx, end_idx)
                tb.insert("end", "  ")
                tb.see("end")
                self._transcript.configure(state="disabled")
                tb.tag_bind(img_tag, "<Enter>", lambda _e: tb.configure(cursor="hand2"))
                tb.tag_bind(img_tag, "<Leave>", lambda _e: tb.configure(cursor=""))
                tb.tag_bind(
                    img_tag,
                    "<Button-1>",
                    lambda _e, data=b64: (self._open_inline_image_modal(data), "break")[1],
                )
                inserted_any = True
            except Exception:
                try:
                    self._transcript.configure(state="disabled")
                except Exception:
                    pass
                continue

        if inserted_any:
            self._append_text("\n")

    def _open_inline_image_modal(self, img_b64: str) -> None:
        """Open a full-size preview modal (max 960x720) for an inline transcript image."""
        dlg = ctk.CTkToplevel(self)
        dlg.title("Visual Feedback Preview")
        dlg.configure(fg_color=theme.BG)
        dlg.transient(self)
        dlg.grab_set()
        dlg.focus_force()
        dlg.bind("<Escape>", lambda _e: dlg.destroy())

        hdr = ctk.CTkFrame(dlg, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(12, 6))
        ctk.CTkLabel(
            hdr,
            text="Visual Feedback Preview",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        ctk.CTkButton(
            hdr,
            text="Close",
            width=76,
            height=28,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=dlg.destroy,
        ).pack(side="right")

        win_w, win_h = 720, 560
        try:
            from PIL import Image

            raw = base64.b64decode(img_b64)
            with Image.open(io.BytesIO(raw)) as im:
                orig_w, orig_h = im.size
                work = im.copy()
            work.thumbnail((900, 620))
            if work.mode not in ("RGB", "RGBA"):
                work = work.convert("RGBA" if "A" in work.mode else "RGB")
            ctk_img = ctk.CTkImage(light_image=work, dark_image=work, size=work.size)
            dlg._preview_img = ctk_img  # strong reference on dialog
            win_w = min(960, max(440, work.size[0] + 48))
            win_h = min(720, max(340, work.size[1] + 92))
            img_wrap = ctk.CTkFrame(
                dlg,
                fg_color=theme.CARD_BG,
                border_color=theme.BORDER,
                border_width=1,
                corner_radius=8,
            )
            img_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 12))
            ctk.CTkLabel(img_wrap, text="", image=ctk_img).pack(expand=True, pady=(10, 4))
            ctk.CTkLabel(
                img_wrap,
                text=f"{orig_w} × {orig_h} px",
                font=theme.font(theme.FONT_CAPTION),
                text_color=theme.TEXT_DIM,
            ).pack(pady=(0, 8))
        except Exception as exc:
            ctk.CTkLabel(
                dlg,
                text=f"Unable to render image preview: {exc}",
                font=theme.font(theme.FONT_BODY),
                text_color=theme.RED,
            ).pack(expand=True, padx=16, pady=16)

        theme.center_window(dlg, self, win_w, win_h)

    def _open_tool_inspector(self, record: dict[str, Any]) -> None:
        """Open a read-only Tool Call Inspector modal for *record*."""
        dlg = ctk.CTkToplevel(self)
        t_name = str(record.get("name") or "tool")
        ok = bool(record.get("ok", True))
        elapsed_s = float(record.get("elapsed_s") or 0.0)
        args = record.get("args") if isinstance(record.get("args"), dict) else {}
        output = str(record.get("output") or "")
        args_json = json.dumps(args, indent=2, ensure_ascii=False)

        dlg.title(f"Tool Call Inspector — {t_name}")
        dlg.configure(fg_color=theme.BG)
        dlg.transient(self)
        dlg.grab_set()
        dlg.focus_force()
        dlg.bind("<Escape>", lambda _e: dlg.destroy())

        hdr = ctk.CTkFrame(dlg, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(
            hdr,
            text=f"🔧 {t_name}",
            font=theme.font(theme.FONT_BODY_LG, "bold"),
            text_color=theme.TEXT,
        ).pack(side="left")
        ctk.CTkLabel(
            hdr,
            text="OK" if ok else "Failed",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            fg_color=theme.GREEN_PILL_BG if ok else theme.SURFACE,
            text_color=theme.GREEN_PILL_FG if ok else theme.RED,
            corner_radius=6,
            padx=8,
            pady=2,
        ).pack(side="left", padx=(10, 8))
        ctk.CTkLabel(
            hdr,
            text=f"{elapsed_s:.2f}s",
            font=theme.font(theme.FONT_CAPTION),
            text_color=theme.TEXT_DIM,
        ).pack(side="left")

        ctk.CTkLabel(
            dlg,
            text="Arguments",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", padx=16, pady=(2, 2))
        args_box = ctk.CTkTextbox(
            dlg,
            height=140,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
        )
        args_box.pack(fill="x", padx=16, pady=(0, 8))
        args_box.insert("1.0", args_json)
        args_box.configure(state="disabled")

        ctk.CTkLabel(
            dlg,
            text="Output",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).pack(fill="x", padx=16, pady=(2, 2))
        out_box = ctk.CTkTextbox(
            dlg,
            fg_color=theme.CARD_BG,
            border_color=theme.BORDER,
            border_width=1,
            corner_radius=8,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, mono=True),
            wrap="word",
        )
        out_box.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        out_box.insert("1.0", output or "(no output)")
        out_box.configure(state="disabled")

        script_payload = args_json
        for key in ("code", "script", "command"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                script_payload = val
                break

        def _copy(txt: str) -> None:
            self.clipboard_clear()
            self.clipboard_append(txt)

        footer = ctk.CTkFrame(dlg, fg_color="transparent")
        footer.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            footer,
            text="Copy Script / Args",
            image=icons.get_icon("copy", 14, "default"),
            compound="left",
            width=154,
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: _copy(script_payload),
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            footer,
            text="Copy Output",
            image=icons.get_icon("copy", 14, "default"),
            compound="left",
            width=120,
            height=30,
            corner_radius=6,
            fg_color=theme.SURFACE,
            hover_color=theme.SURFACE_HOVER,
            text_color=theme.TEXT,
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=lambda: _copy(output),
        ).pack(side="left")
        ctk.CTkButton(
            footer,
            text="Close",
            width=80,
            height=30,
            corner_radius=6,
            fg_color=theme.BLUE_BTN,
            hover_color=theme.BLUE_BTN_HOVER,
            text_color="#ffffff",
            font=theme.font(theme.FONT_CAPTION, "bold"),
            command=dlg.destroy,
        ).pack(side="right")

        theme.center_window(dlg, self, 740, 580)

    def _edit_message_at(self, msg_idx: int) -> None:
        """Rewind the active thread to *msg_idx* and load that user prompt back into the composer."""
        if getattr(self, "_generating", False) or not self._active_thread:
            return
        msgs = list(self._active_thread.messages)
        if not (0 <= msg_idx < len(msgs)):
            return
        target = msgs[msg_idx]
        prompt_text = str(target.get("display_text") or target.get("content") or "")
        updated = self._store.truncate_thread_messages(self._active_thread.id, msg_idx)
        if updated is not None:
            self._active_thread = updated
        self._input_box.delete("1.0", "end")
        self._input_box.insert("1.0", prompt_text)
        self._render_active_thread()
        if self._nav_tab == "Projects":
            self._render_nav_content()
        self._input_box.focus_set()

    def _fork_at_message(self, msg_idx: int | None) -> None:
        """Fork the active thread up to *msg_idx* (inclusive) and switch to the new branch."""
        if not self._active_thread:
            return
        if getattr(self, "_generating", False):
            self._interrupt_all()
        forked = self._store.fork_thread(self._active_thread.id, up_to_msg_index=msg_idx)
        if forked is None:
            return
        self._active_thread = forked
        config.save({"brainstorm_active_thread_id": forked.id})
        if hasattr(self, "_tool_call_records"):
            self._tool_call_records.clear()
        self._plan_state = None
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.clear()
        self._rebuild_context()
        self._render_active_thread()
        self._render_nav_content()

    def _fork_active_thread(self) -> None:
        self._fork_at_message(None)

    def _generate_spec_doc(self) -> None:
        if self._generating:
            self._append_text("⚠ Wait for the current turn to finish before generating a spec.\n\n", "error")
            return
        if not self._active_thread or not self._active_thread.messages:
            self._append_text("⚠ Start a brainstorm conversation first before generating a spec.\n\n", "error")
            return
        model = self._display_to_model.get(self._model_var.get(), "")
        if not model:
            self._append_text("⚠ Select an Ollama model first.\n\n", "error")
            return

        title = self._active_thread.title or "brainstorm"
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "brainstorm"
        rel_path = f"docs/{slug}_spec.md"

        if self._active_project_path and bool(self._tools_var.get()):
            prompt = (
                f"Distill our brainstorm conversation so far into a clean, structured Markdown "
                f"engineering specification (overview, goals, architecture, components, interfaces, "
                f"edge cases, and next steps) and save it to '{rel_path}' using create_file "
                f"(with overwrite=True). Then give a brief spoken summary of what you wrote."
            )
            self._start_turn(prompt)
            return

        if self._active_project_path:
            target_path = Path(self._active_project_path) / rel_path
        else:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Save Engineering Spec",
                defaultextension=".md",
                filetypes=[("Markdown", "*.md"), ("Text", "*.txt")],
                initialfile=f"{slug}_spec.md",
            )
            if not chosen:
                return
            target_path = Path(chosen)

        self._set_state_ui("Writing spec...", self.BLUE)
        self._append_text(f"📋 Generating engineering spec → {target_path.name}...\n", "dim")
        spec_prompt = (
            "Distill the entire brainstorm conversation above into a clean, structured Markdown "
            "engineering specification with sections for Overview, Goals, Architecture, Components & "
            "Interfaces, Edge Cases, and Next Steps. Output ONLY the Markdown document."
        )
        msgs = self._build_api_messages(spec_prompt, tools_enabled=False)

        def _work() -> str:
            res = self._client.chat(model=model, messages=msgs, think=False)
            return str(res.get("content") or "").strip()

        def _done(md_text: str) -> None:
            if not self.winfo_exists():
                return
            if not md_text:
                self._append_text("⚠ Model returned an empty spec.\n\n", "error")
                self._restore_idle_state()
                return
            try:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(md_text + "\n", encoding="utf-8")
            except OSError as exc:
                self._append_text(f"❌ Failed to save spec: {exc}\n\n", "error")
                self._restore_idle_state()
                return
            self._append_text(f"📋 Saved engineering spec to {target_path}\n\n", "dim")
            if self._active_project_path:
                self._refresh_project_files()
                self._render_nav_content()
            self._restore_idle_state()

        def _err(exc: Exception) -> None:
            err_msg = str(exc)
            self._post_ui(
                lambda msg=err_msg: (
                    self._append_text(f"❌ Spec generation failed: {msg}\n\n", "error"),
                    self._restore_idle_state(),
                )
            )

        run_in_thread(
            _work,
            on_success=lambda md: self._post_ui(lambda m=md: _done(m)),
            on_error=_err,
        )

    def _build_api_messages(
        self,
        user_text: str,
        tools_enabled: bool = False,
        image_b64: str | None = None,
        images: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        in_call = bool(getattr(self, "_in_call", False))
        # Order system prompt parts from most stable to most volatile to maximize Ollama KV-cache reuse.
        sys_parts = [VOICE_MODE_SYSTEM_PREFIX if in_call else TEXT_MODE_SYSTEM_PREFIX]
        if tools_enabled:
            sys_parts.append(
                "\nAgentic Tools Enabled:\n"
                "You can read, search, create, and edit files in the active project, search the web, "
                "call connected MCP tools, and inspect or manage Ollama GUI. Use tools when needed "
                "instead of guessing file contents, and keep spoken replies concise after tool calls."
            )
            sys_parts.append(f"\n{ACT_DONT_ANNOUNCE_INSTRUCTION}")
        proj_path = getattr(self, "_active_project_path", "")
        skills_mgr = getattr(self, "_skills", None)
        if skills_mgr is not None and hasattr(skills_mgr, "build_system_prompt_extras"):
            persona = getattr(self, "_persona_name", "Collaborative Partner")
            active_skills = getattr(self, "_active_skills", [])
            if isinstance(persona, str) and isinstance(active_skills, list):
                extras = skills_mgr.build_system_prompt_extras(
                    proj_path if isinstance(proj_path, str) else "",
                    active_skills,
                    persona,
                )
                if isinstance(extras, str) and extras.strip():
                    sys_parts.append(f"\n{extras.strip()}")
        plan_enabled = getattr(self, "_plan_mode_enabled", False)
        if isinstance(plan_enabled, bool) and plan_enabled:
            sys_parts.append(f"\n{build_plan_mode_instruction()}")
        active_preset_id = getattr(self, "_active_preset_id", "auto")
        if active_preset_id not in ("auto", "custom", ""):
            preset_obj = get_preset(active_preset_id)
            if preset_obj is not None and preset_obj.system_guidance.strip():
                sys_parts.append(f"\nTask Preset ({preset_obj.label}):\n{preset_obj.system_guidance.strip()}")
        if self._project_context_md:
            sys_parts.append(f"\nAttached Project Context:\n\n{self._project_context_md}")
        if isinstance(proj_path, str):
            mem_text = load_project_memory(proj_path).strip()
            if mem_text:
                sys_parts.append(f"\nPersistent Project Memory:\n\n{mem_text}")
        try:
            brain_summary = self._get_project_brain().build_context_summary(max_items=12)
        except Exception:
            brain_summary = ""
        if brain_summary:
            sys_parts.append(f"\nProject Brain Assets (stored in .ollama_brain/):\n{brain_summary}")
        msgs: list[dict[str, Any]] = [{"role": "system", "content": "\n".join(sys_parts)}]
        if self._active_thread:
            for m in self._active_thread.messages:
                msgs.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))})
        user_msg: dict[str, Any] = {"role": "user", "content": user_text}
        all_imgs: list[str] = []
        if isinstance(images, list):
            all_imgs.extend(img for img in images if isinstance(img, str) and img)
        elif isinstance(image_b64, str) and image_b64:
            all_imgs.append(image_b64)
        if all_imgs:
            user_msg["images"] = list(all_imgs)
        msgs.append(user_msg)
        return msgs

    def _show_continue_btn(self) -> None:
        if hasattr(self, "_continue_btn") and self._continue_btn.winfo_exists():
            if self._continue_btn.winfo_manager() == "":
                self._continue_btn.pack(side="left", padx=(4, 0))

    def _hide_continue_btn(self) -> None:
        if hasattr(self, "_continue_btn") and self._continue_btn.winfo_exists():
            if self._continue_btn.winfo_manager() != "":
                self._continue_btn.pack_forget()

    def _extract_code_blocks_from_chunk(self, chunk: str) -> str:
        """Extract only fenced ```...``` blocks while holding back non-code prose for voice sync."""
        if not chunk:
            return ""
        raw = self._sync_raw_buf + chunk
        self._sync_raw_buf = ""
        if raw.endswith("``") and not raw.endswith("```"):
            self._sync_raw_buf = "``"
            raw = raw[:-2]
        elif raw.endswith("`") and not raw.endswith("```"):
            self._sync_raw_buf = "`"
            raw = raw[:-1]

        out: list[str] = []
        while raw:
            idx = raw.find("```")
            if idx == -1:
                if self._sync_in_code:
                    out.append(raw)
                break
            if not self._sync_in_code:
                self._sync_in_code = True
                out.append("\n```")
                raw = raw[idx + 3 :]
            else:
                out.append(raw[:idx])
                out.append("```\n")
                self._sync_in_code = False
                raw = raw[idx + 3 :]
        return "".join(out)

    @staticmethod
    def _align_heard_tail(full_content: str, heard_text: str) -> str:
        """Find the unspoken tail in *full_content* after *heard_text* on word boundaries."""
        full = (full_content or "").strip()
        if not full:
            return ""
        heard_words = re.findall(r"[A-Za-z0-9']+", (heard_text or "").lower())
        if not heard_words:
            return full

        # Collect word token spans outside fenced code blocks
        fence_spans = [m.span() for m in re.finditer(r"```.*?```|```.*$", full, flags=re.DOTALL)]
        tokens: list[tuple[int, int, str]] = []
        pos = 0
        for f_start, f_end in fence_spans:
            if pos < f_start:
                for wm in re.finditer(r"[A-Za-z0-9']+", full[pos:f_start]):
                    tokens.append((pos + wm.start(), pos + wm.end(), wm.group(0).lower()))
            pos = f_end
        if pos < len(full):
            for wm in re.finditer(r"[A-Za-z0-9']+", full[pos:]):
                tokens.append((pos + wm.start(), pos + wm.end(), wm.group(0).lower()))

        if not tokens:
            return ""

        j = 0
        matched = 0
        last_end = 0
        for hw in heard_words:
            if j >= len(tokens):
                break
            if tokens[j][2] == hw:
                last_end = tokens[j][1]
                j += 1
                matched += 1
            else:
                found = -1
                for look in range(j + 1, min(len(tokens), j + 9)):
                    if tokens[look][2] == hw:
                        found = look
                        break
                if found != -1:
                    last_end = tokens[found][1]
                    j = found + 1
                    matched += 1

        if matched < max(1, len(heard_words) // 2):
            return ""
        rem = full[last_end:].lstrip()
        last_ch = heard_text.rstrip()[-1:]
        if rem and last_ch in ",.!?;:" and rem[0] == last_ch:
            rem = rem[1:].lstrip()
        return rem

    def _on_sentence_event(self, turn_id: int, kind: str, sentence_text: str, frac: float) -> None:
        if kind == "start":
            self._post_ui(lambda t=turn_id, s=sentence_text: self._handle_sentence_start(t, s))
        elif kind == "done":
            self._post_ui(lambda t=turn_id, s=sentence_text: self._handle_sentence_done(t, s))
        elif kind == "interrupted":
            with self._interrupt_lock:
                self._pending_interrupt_info = (turn_id, sentence_text, frac)
            heard_piece, rem_piece = truncate_text_by_fraction(sentence_text, frac)
            self._post_ui(
                lambda t=turn_id, s=sentence_text, f=frac, hp=heard_piece, rp=rem_piece: self._finalize_interrupted_speech(
                    t, s, f, hp, rp
                )
            )

    def _handle_sentence_start(self, turn_id: int, sentence_text: str) -> None:
        if not self.winfo_exists() or turn_id != self._sync_turn_id or self._sync_interrupted:
            return
        self._sync_current_sentence = sentence_text
        self._sync_current_frac = 0.0
        if self._sync_active and sentence_text:
            if self._in_thinking_block:
                self._in_thinking_block = False
                self._append_text("\n")
                self._mark_assistant_segment_start()
            self._append_text(sentence_text + " ")

    def _handle_sentence_done(self, turn_id: int, sentence_text: str) -> None:
        if turn_id != self._sync_turn_id or self._sync_interrupted:
            return
        if sentence_text:
            self._sync_spoken_parts.append(sentence_text)
        self._sync_current_sentence = ""
        self._sync_current_frac = 1.0

    def _finalize_interrupted_speech(
        self,
        turn_id: int,
        sentence_text: str,
        played_fraction: float,
        heard_piece: str,
        rem_piece: str,
    ) -> None:
        if turn_id == getattr(self, "_sync_suppress_interrupt_id", 0) and turn_id > 0:
            return
        if turn_id != self._sync_turn_id or self._sync_interrupted:
            return
        with self._interrupt_lock:
            if self._pending_interrupt_info and self._pending_interrupt_info[0] == turn_id:
                self._pending_interrupt_info = None
        self._sync_interrupted = True
        self._sync_current_sentence = sentence_text
        self._sync_current_frac = float(played_fraction)
        self._sync_pending_mark = ""
        self._sync_pending_content = ""
        self._sync_pending_meta_line = ""

        heard_parts = list(self._sync_spoken_parts)
        if heard_piece:
            heard_parts.append(heard_piece)
        heard_local = strip_prosody_tags(
            " ".join(p.strip() for p in heard_parts if p and p.strip()).strip()
        )

        full_heard = strip_prosody_tags(
            f"{self._sync_heard_prefix} {heard_local}".strip()
            if self._sync_heard_prefix
            else heard_local
        )
        self._sync_heard_text = full_heard

        remaining = strip_prosody_tags(self._align_heard_tail(self._sync_full_content, heard_local))
        if not remaining:
            started_count = len(self._sync_spoken_parts) + (1 if sentence_text else 0)
            unspoken_tail = self._sync_queued_sentences[started_count:]
            tail_parts = [p.strip() for p in [rem_piece, *unspoken_tail] if p and p.strip()]
            remaining = strip_prosody_tags(" ".join(tail_parts).strip())

        marked_content = (
            f"{full_heard}\n\n{_INTERRUPTED_MARKER}"
            if full_heard
            else _INTERRUPTED_MARKER
        )
        if self._active_thread is not None:
            msgs = [dict(m) for m in self._active_thread.messages]
            if (
                self._sync_saved_turn_id == turn_id
                and self._sync_thread_msg_index is not None
                and 0 <= self._sync_thread_msg_index < len(msgs)
            ):
                msgs[self._sync_thread_msg_index]["content"] = marked_content
                updated = self._store.update_thread(self._active_thread.id, messages=msgs)
                if updated is not None:
                    self._active_thread = updated
                else:
                    self._active_thread.messages = msgs
                self._update_context_meter()
            elif self._sync_saved_turn_id != turn_id and self._sync_turn_user_text:
                user_ts = getattr(self, "_turn_user_ts", "") or datetime.now(timezone.utc).isoformat()
                asst_ts = datetime.now(timezone.utc).isoformat()
                user_entry: dict[str, Any] = {
                    "role": "user",
                    "content": self._sync_turn_user_text,
                    "ts": user_ts,
                }
                att_labels = getattr(self, "_sync_turn_attached_files", None)
                if isinstance(att_labels, list) and att_labels:
                    disp = getattr(self, "_sync_turn_display_text", "")
                    user_entry["display_text"] = (
                        disp if isinstance(disp, str) and disp else self._sync_turn_user_text
                    )
                    user_entry["attached_files"] = list(att_labels)
                att_assets = getattr(self, "_sync_turn_attached_assets", None)
                if isinstance(att_assets, list) and att_assets:
                    if "display_text" not in user_entry:
                        disp = getattr(self, "_sync_turn_display_text", "")
                        user_entry["display_text"] = (
                            disp if isinstance(disp, str) and disp else self._sync_turn_user_text
                        )
                    user_entry["attached_assets"] = [dict(a) for a in att_assets]
                msgs.append(user_entry)
                msgs.append(
                    {
                        "role": "assistant",
                        "content": marked_content,
                        "thinking": "",
                        "model": self._sync_turn_model_label or self._model_var.get(),
                        "ts": asst_ts,
                    }
                )
                self._sync_thread_msg_index = len(msgs) - 1
                self._sync_saved_turn_id = turn_id
                updated = self._store.update_thread(
                    self._active_thread.id,
                    messages=msgs,
                    model=self._sync_turn_thread_model or None,
                )
                if updated is not None:
                    self._active_thread = updated
                else:
                    self._active_thread.messages = msgs
                self._update_context_meter()

        self._interrupted_remaining = remaining
        if remaining:
            self._show_continue_btn()
        else:
            self._hide_continue_btn()

    def _continue_interrupted(self) -> None:
        rem = strip_prosody_tags(self._interrupted_remaining or "").strip()
        self._interrupted_remaining = ""
        self._hide_continue_btn()
        if not rem:
            return

        base_heard = ""
        msg_idx: int | None = None
        if self._active_thread and self._active_thread.messages:
            msgs = [dict(m) for m in self._active_thread.messages]
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "assistant":
                    cur = str(msgs[i].get("content") or "")
                    base_heard = (
                        cur.replace(f"\n\n{_INTERRUPTED_MARKER}", "")
                        .replace(_INTERRUPTED_MARKER, "")
                        .rstrip()
                    )
                    msgs[i]["content"] = f"{base_heard} {rem}".strip() if base_heard else rem
                    msg_idx = i
                    break
            updated = self._store.update_thread(self._active_thread.id, messages=msgs)
            if updated is not None:
                self._active_thread = updated
            else:
                self._active_thread.messages = msgs
            self._update_context_meter()

        speak_enabled = bool(
            getattr(self, "_in_call", False)
            and self._speak_var.get()
            and self._deps_ok
            and self._is_tts_ready()
        )
        if speak_enabled:
            self._turn_id += 1
            tid = self._turn_id
            self._sync_turn_id = tid
            self._sync_active = bool(self._voice_sync_enabled)
            self._sync_spoken_parts = []
            self._sync_current_sentence = ""
            self._sync_current_frac = 0.0
            self._sync_full_content = rem
            self._sync_heard_prefix = base_heard
            self._sync_heard_text = ""
            self._sync_interrupted = False
            self._sync_thread_msg_index = msg_idx
            self._sync_saved_turn_id = tid
            self._sync_turn_user_text = ""
            self._sync_turn_display_text = ""
            self._sync_turn_attached_files = []
            self._sync_turn_attached_assets = []
            self._sync_turn_model_label = ""
            self._sync_turn_thread_model = ""
            self._sync_pending_mark = ""
            self._sync_pending_content = ""
            self._sync_pending_meta_line = ""
            self._sync_raw_buf = ""
            self._sync_in_code = False

            splitter = SentenceSplitter()
            sents = splitter.feed(rem + "\n") + splitter.flush()
            self._sync_queued_sentences = list(sents)

            self._append_text("▶ Continuing...\n", "dim")
            if not sents:
                self._transcript.configure(state="normal")
                MarkdownTranscriptHelper.insert_markdown(self._transcript._textbox, rem)
                self._transcript._textbox.insert("end", "\n\n")
                self._transcript.see("end")
                self._transcript.configure(state="disabled")
                return

            if self._sync_active:
                mark_name = f"asst_{tid}"
                self._assistant_mark = mark_name
                self._mark_assistant_segment_start(mark_name)
                code_blocks = self._extract_code_blocks_from_chunk(rem)
                if self._sync_in_code:
                    code_blocks += "\n```\n"
                self._sync_raw_buf = ""
                self._sync_in_code = False
                if code_blocks:
                    self._append_text(code_blocks)
                self._sync_pending_mark = mark_name
                self._sync_pending_content = rem
                self._sync_pending_meta_line = "\n"
            else:
                self._transcript.configure(state="normal")
                MarkdownTranscriptHelper.insert_markdown(self._transcript._textbox, rem)
                self._transcript._textbox.insert("end", "\n\n")
                self._transcript.see("end")
                self._transcript.configure(state="disabled")

            try:
                speed = float(self._speed_var.get().rstrip("x"))
            except ValueError:
                speed = 1.1
            self._voice.begin_speech_session(
                voice=self._voice_var.get(),
                speed=speed,
                output_device_index=self._output_dev_map.get(self._spk_var.get()),
                on_speaking_change=self._on_speaking_changed,
                on_session_done=self._on_speech_session_done,
                on_sentence_event=lambda k, s, f, t=tid: self._on_sentence_event(t, k, s, f),
                engine=self._tts_engine,
                pocket_voice=self._pocket_voice,
                clone_wav=self._pocket_clone_wav,
                expressive=self._expressive_voice,
            )
            for s in sents:
                self._voice.enqueue_sentence(s)
            self._voice.finish_speech_session()
        else:
            self._append_text("▶ Continuing...\n", "dim")
            self._transcript.configure(state="normal")
            MarkdownTranscriptHelper.insert_markdown(self._transcript._textbox, rem)
            self._transcript._textbox.insert("end", "\n\n")
            self._transcript.see("end")
            self._transcript.configure(state="disabled")

    def _start_turn(self, user_text: str) -> None:
        executor_model = self._display_to_model.get(self._model_var.get(), "")
        if not executor_model:
            self._append_text("⚠ Select an Ollama model first.\n", "error")
            self._voice.set_busy(False)
            return
        self._active_model_name = executor_model

        plan_mode_active = isinstance(getattr(self, "_plan_mode_enabled", False), bool) and bool(
            self._plan_mode_enabled
        )
        planner_var = getattr(self, "_planner_var", None)
        planner_display = planner_var.get() if planner_var is not None else ""
        use_planner = (
            plan_mode_active
            and isinstance(planner_display, str)
            and planner_display != "Same as Active"
            and planner_display in self._display_to_model
        )
        model = self._display_to_model[planner_display] if use_planner else executor_model

        if not self._active_thread:
            self._active_thread = self._store.create_thread(project_path=self._active_project_path, model=executor_model)
            config.save({"brainstorm_active_thread_id": self._active_thread.id})

        turn_stop = threading.Event()
        self._stop_event = turn_stop
        splitter = SentenceSplitter()
        self._turn_id += 1
        turn_id = self._turn_id
        self._generating = True
        if self._transcribing is not True:
            self._voice.set_busy(False)
        self._voice.set_generating(True)
        self._first_token_at = None
        self._turn_t0 = time.perf_counter()
        self._last_meta = None
        self._in_thinking_block = False

        tools_var = getattr(self, "_tools_var", None)
        tools_reg = getattr(self, "_tools", None)
        tools_enabled = bool(
            tools_var is not None
            and isinstance(tools_var.get(), bool)
            and tools_var.get()
            and tools_reg is not None
        )
        raw_imgs = getattr(self, "_pending_images", None)
        pending_b64 = getattr(self, "_pending_image_b64", None)
        pending_img_meta = list(getattr(self, "_pending_image_meta", []))
        images: list[str] = []
        if isinstance(raw_imgs, list) and raw_imgs:
            images = [img for img in raw_imgs if isinstance(img, str) and img]
        elif isinstance(pending_b64, str) and pending_b64:
            images = [pending_b64]
        if images:
            self._clear_pending_screenshot()

        raw_files = getattr(self, "_pending_files", None)
        pending_files: list[dict[str, Any]] = []
        if isinstance(raw_files, list) and raw_files:
            pending_files = [f for f in raw_files if isinstance(f, dict) and f.get("kind") == "file"]
        if pending_files:
            self._clear_pending_files()

        display_user_text = user_text.strip() or "Please review the attached file(s)." if pending_files else user_text
        effective_user_text = format_attached_files_for_prompt(user_text, pending_files)
        attached_labels = [format_attached_file_label(f) for f in pending_files]

        saved_brain_assets: list[BrainAsset] = []
        if images or pending_files:
            thread_id = str(getattr(self._active_thread, "id", "") or "")
            try:
                brain = self._get_project_brain()
            except Exception as exc:
                get_voice_logger().warning("Project Brain unavailable: %s", exc)
                brain = None
            if brain is not None:
                for idx, img_b64 in enumerate(images):
                    meta = (
                        pending_img_meta[idx]
                        if idx < len(pending_img_meta) and isinstance(pending_img_meta[idx], dict)
                        else {}
                    )
                    img_name = str(meta.get("name") or "pasted_image.png")
                    img_source = str(meta.get("source") or "paste")
                    try:
                        saved_brain_assets.append(
                            brain.save_image_b64(
                                img_b64,
                                name=img_name,
                                source=img_source,
                                thread_id=thread_id,
                                caption=display_user_text[:200],
                            )
                        )
                    except Exception as exc:
                        get_voice_logger().warning("Failed to save image to Project Brain: %s", exc)
                for pf in pending_files:
                    try:
                        saved_brain_assets.append(
                            brain.save_file_content(
                                name=str(pf.get("name") or "attached_file.txt"),
                                content=str(pf.get("content") or ""),
                                source="attach",
                                thread_id=thread_id,
                                caption=display_user_text[:200],
                            )
                        )
                    except Exception as exc:
                        get_voice_logger().warning("Failed to save attached file to Project Brain: %s", exc)

        if saved_brain_assets:
            self._refresh_brain_drawer()
            ref_lines = ["[Project Brain saved references]"]
            for asset in saved_brain_assets:
                ref_lines.append(f"- id={asset.id} ({asset.kind}, {asset.name}) -> {asset.abs_path}")
            ref_block = "\n".join(ref_lines)
            effective_user_text = (
                f"{effective_user_text}\n\n{ref_block}"
                if effective_user_text.strip()
                else ref_block
            )

        self._interrupted_remaining = ""
        self._hide_continue_btn()
        self._sync_suppress_interrupt_id = 0
        with self._interrupt_lock:
            self._pending_interrupt_info = None

        supports_vision = self._model_supports_vision(model)
        send_images: list[str] = list(images)
        if images and not supports_vision:
            send_images = []
            note_non_vision = (
                f"[Note: {len(images)} attached image(s) were omitted because '{model}' "
                "does not support vision.]"
            )
            effective_user_text = (
                f"{effective_user_text}\n\n{note_non_vision}"
                if effective_user_text.strip()
                else note_non_vision
            )

        in_call = getattr(self, "_in_call", False) is True
        raw_tts_engine = getattr(self, "_tts_engine", "kokoro")
        tts_engine = (
            raw_tts_engine
            if isinstance(raw_tts_engine, str) and raw_tts_engine in TTS_ENGINES
            else "kokoro"
        )
        raw_pv = getattr(self, "_pocket_voice", "alba")
        pocket_voice = raw_pv if isinstance(raw_pv, str) and raw_pv else "alba"
        raw_cw = getattr(self, "_pocket_clone_wav", "")
        clone_wav = raw_cw if isinstance(raw_cw, str) else ""
        raw_expr = getattr(self, "_expressive_voice", True)
        expressive_voice = bool(raw_expr) if isinstance(raw_expr, bool) else True
        tts_ready = bool(
            self._voice.is_kokoro_ready()
            or (tts_engine == "pocket" and self._voice.is_pocket_ready())
        )
        speak_enabled = bool(in_call and self._speak_var.get() and self._deps_ok and tts_ready)
        voice_sync_cfg = getattr(self, "_voice_sync_enabled", True) is True
        sync_active = bool(speak_enabled and voice_sync_cfg)

        self._sync_active = sync_active
        self._sync_spoken_parts = []
        self._sync_current_sentence = ""
        self._sync_current_frac = 0.0
        self._sync_full_content = ""
        self._sync_interrupted = False
        self._sync_thread_msg_index = None
        self._sync_turn_id = turn_id
        self._sync_raw_buf = ""
        self._sync_in_code = False
        self._sync_queued_sentences = []
        self._sync_pending_mark = ""
        self._sync_pending_content = ""
        self._sync_pending_meta_line = ""
        self._sync_heard_text = ""
        self._sync_heard_prefix = ""
        self._sync_saved_turn_id = 0
        m_map = getattr(self, "_model_to_display", None)
        self._sync_turn_user_text = effective_user_text
        self._sync_turn_display_text = display_user_text
        self._sync_turn_attached_files = list(attached_labels)
        self._sync_turn_attached_assets = [
            {"id": a.id, "kind": a.kind, "name": a.name} for a in saved_brain_assets
        ]
        self._sync_turn_model_label = (
            m_map.get(model, self._model_var.get()) if isinstance(m_map, dict) else self._model_var.get()
        )
        self._sync_turn_thread_model = executor_model
        self._turn_user_ts = datetime.now(timezone.utc).isoformat()
        user_msg_idx = len(self._active_thread.messages) if self._active_thread else 0

        self._append_speaker_header(
            "You", "user", self._turn_user_ts, edit_fork_index=user_msg_idx
        )
        if images:
            n_img = len(images)
            saved_img_assets = [a for a in saved_brain_assets if a.kind == "image"]
            if n_img == 1 and len(saved_img_assets) == 1:
                self._append_text(
                    f"🖼 [1 image attached · saved as {saved_img_assets[0].id}]\n",
                    "dim",
                )
            elif saved_img_assets:
                self._append_text(
                    f"🖼 [{n_img} image{'s' if n_img != 1 else ''} attached · saved in Project Brain]\n",
                    "dim",
                )
            else:
                self._append_text(f"🖼 [{n_img} image{'s' if n_img != 1 else ''} attached]\n", "dim")
            if not supports_vision:
                self._append_text(
                    f"⚠ '{model}' does not report vision capability — skipping image payload.\n",
                    "dim",
                )
        if attached_labels:
            self._append_text(f"📄 [Attached: {', '.join(attached_labels)}]\n", "dim")
        self._append_text(f"{display_user_text}\n\n")
        nick = planner_display if use_planner else self._model_var.get()
        self._append_speaker_header(nick, "assistant", None)
        mark_name = f"asst_{turn_id}"
        self._assistant_mark = mark_name
        self._mark_assistant_segment_start(mark_name)
        self._set_state_ui("Thinking...", self.BLUE)

        if speak_enabled:
            try:
                speed = float(self._speed_var.get().rstrip("x"))
            except ValueError:
                speed = 1.1
            self._voice.begin_speech_session(
                voice=self._voice_var.get(),
                speed=speed,
                output_device_index=self._output_dev_map.get(self._spk_var.get()),
                on_speaking_change=self._on_speaking_changed,
                on_session_done=self._on_speech_session_done,
                on_sentence_event=lambda k, s, f, t=turn_id: self._on_sentence_event(t, k, s, f),
                engine=tts_engine,
                pocket_voice=pocket_voice,
                clone_wav=clone_wav,
                expressive=expressive_voice,
            )

        api_messages = self._build_api_messages(
            effective_user_text,
            tools_enabled=tools_enabled,
            image_b64=send_images[0] if send_images else None,
            images=send_images or None,
        )
        saved_cfg = config.get_model_config(model)
        options: dict[str, Any] = {}
        if saved_cfg.get("num_ctx"):
            options["num_ctx"] = int(saved_cfg["num_ctx"])
        for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty"):
            if k in saved_cfg:
                options[k] = saved_cfg[k]
        active_preset_id = getattr(self, "_active_preset_id", "auto")
        active_preset = (
            get_preset(active_preset_id)
            if active_preset_id not in ("auto", "custom", "")
            else None
        )
        if active_preset is not None:
            options = preset_to_chat_options(active_preset, options)
        if (temp_override := parse_temp_selection(self._temp_var.get())) is not None:
            options["temperature"] = temp_override

        think_val = self._resolve_think_param(model)
        keep_alive = saved_cfg.get("keep_alive")

        display_tag_buf = ""

        def _drain_display_content(chunk_text: str, *, flush: bool = False) -> str:
            nonlocal display_tag_buf
            data = display_tag_buf + (chunk_text or "")
            display_tag_buf = ""
            if not flush and data:
                last_open = data.rfind("[")
                if last_open != -1 and "]" not in data[last_open:]:
                    tail = data[last_open:].lower()
                    if "[tone:".startswith(tail) or tail.startswith("[tone:"):
                        display_tag_buf = data[last_open:]
                        data = data[:last_open]
            return strip_prosody_tags(data)

        def _on_chunk(content: str, thinking: str, done: bool, meta: dict[str, Any] | None) -> None:
            if turn_id != self._turn_id or turn_stop.is_set():
                return
            if meta:
                self._last_meta = meta
            if self._first_token_at is None and (content or thinking):
                self._first_token_at = time.perf_counter()
            if content and speak_enabled and not turn_stop.is_set():
                for sent in splitter.feed(content):
                    self._sync_queued_sentences.append(strip_prosody_tags(sent))
                    self._voice.enqueue_sentence(sent)
            clean_content = _drain_display_content(content, flush=bool(done)) if (content or done) else ""
            if clean_content:
                self._sync_full_content += clean_content
            if clean_content or thinking:
                sync_now = bool(getattr(self, "_sync_active", False))
                ui_content = self._extract_code_blocks_from_chunk(clean_content) if sync_now else clean_content
                if ui_content or thinking:
                    self._post_ui(
                        lambda c=ui_content, t=thinking, tid=turn_id: tid == self._turn_id
                        and self._append_stream_chunk(c, t)
                    )

        def _work():
            config.record_model_used(model, min_interval_seconds=30)
            work_messages: list[dict[str, Any]] = list(api_messages)
            active_thread = getattr(self, "_active_thread", None)
            thread_msgs = getattr(active_thread, "messages", None)
            num_ctx_val = int(saved_cfg.get("num_ctx") or 8192)
            raw_compact_pct = config.get("brainstorm_auto_compact_pct")
            try:
                compact_pct = 75 if raw_compact_pct is None else int(raw_compact_pct)
            except (TypeError, ValueError):
                compact_pct = 75
            if (
                compact_pct > 0
                and active_thread is not None
                and isinstance(thread_msgs, list)
                and should_compact_thread(thread_msgs, num_ctx_val, ratio=compact_pct / 100.0)
                and len(thread_msgs) > 6
            ):
                comp_res = self._client.chat(
                    model=model,
                    messages=build_compaction_prompt(thread_msgs[:-6]),
                    think=False,
                    stop_event=turn_stop,
                )
                summary_text = str(comp_res.get("content") or "").strip()
                if summary_text and not turn_stop.is_set() and turn_id == self._turn_id:
                    compacted = apply_compaction(thread_msgs, summary_text, keep_recent=6)
                    store = getattr(self, "_store", None)
                    thread_id = getattr(active_thread, "id", None)
                    if store is not None and isinstance(thread_id, str):
                        updated = store.update_thread(thread_id, messages=compacted)
                        if updated is not None:
                            self._active_thread = updated
                        else:
                            active_thread.messages = compacted
                    else:
                        active_thread.messages = compacted
                    work_messages = self._build_api_messages(
                        effective_user_text,
                        tools_enabled=tools_enabled,
                        image_b64=send_images[0] if send_images else None,
                        images=send_images or None,
                    )
                    self._post_ui(
                        lambda tid=turn_id, mn=mark_name: tid == self._turn_id
                        and (
                            self._append_text("🧠 Auto-compacted older turns.\n", "dim"),
                            self._mark_assistant_segment_start(mn),
                        )
                    )

            plan_mode_active = isinstance(getattr(self, "_plan_mode_enabled", False), bool) and bool(
                self._plan_mode_enabled
            )
            ollama_tools: list[dict[str, Any]] | None = None
            if tools_enabled and tools_reg is not None:
                try:
                    raw_tools = tools_reg.get_ollama_tools(plan_mode=plan_mode_active)
                except TypeError:
                    raw_tools = tools_reg.get_ollama_tools()
                if isinstance(raw_tools, list) and raw_tools:
                    ollama_tools = raw_tools

            try:
                if not ollama_tools:
                    return self._client.chat(
                        model=model,
                        messages=work_messages,
                        options=options or None,
                        think=think_val,
                        keep_alive=keep_alive,
                        callback=_on_chunk,
                        stop_event=turn_stop,
                    )

                loop_messages: list[dict[str, Any]] = list(work_messages)
                last_result: dict[str, Any] = {
                    "content": "",
                    "thinking": "",
                    "tool_calls": [],
                    "meta": None,
                    "aborted": False,
                }
                max_steps = DEFAULT_MAX_AGENT_STEPS
                loop_guard = LoopGuard()
                nudge_count = 0
                needs_wrapup = False
                wrapup_reason = ""
                needs_file_refresh = False

                for step in range(max_steps):
                    if turn_stop.is_set() or turn_id != self._turn_id:
                        last_result["aborted"] = True
                        break
                    if step > 0:
                        self._post_ui(
                            lambda s=step + 1, tid=turn_id: tid == self._turn_id
                            and self._set_state_ui(f"Step {s} · Thinking...", self.BLUE)
                        )
                    send_messages = (
                        tools_reg._offloader.prune_old_tool_messages(loop_messages, keep_recent_tool_msgs=3)
                        if step >= 2 and hasattr(tools_reg, "_offloader")
                        else loop_messages
                    )
                    res = self._client.chat(
                        model=model,
                        messages=send_messages,
                        options=options or None,
                        think=think_val,
                        keep_alive=keep_alive,
                        tools=ollama_tools,
                        callback=_on_chunk,
                        stop_event=turn_stop,
                    )
                    last_result = res
                    tool_calls = res.get("tool_calls") or []
                    if res.get("aborted") or turn_stop.is_set() or turn_id != self._turn_id:
                        break

                    if not tool_calls:
                        reply_text = str(res.get("content") or "")
                        checklist = getattr(tools_reg, "_task_checklist", None)
                        has_in_prog = bool(checklist is not None and checklist.has_in_progress())
                        should_nudge = (
                            nudge_count < MAX_AUTO_NUDGES
                            and step < max_steps - 1
                            and (
                                is_deferred_action_promise(reply_text)
                                or (
                                    has_in_prog
                                    and len(reply_text.strip()) < 400
                                    and not reply_text.rstrip().endswith("?")
                                )
                            )
                        )
                        if should_nudge:
                            nudge_count += 1
                            loop_messages.append({"role": "assistant", "content": reply_text})
                            loop_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "[System note: You announced an action or still have an in_progress task "
                                        "without calling a tool. Invoke the required tool now in this turn, or "
                                        "update your tasks and explain why you need user input.]"
                                    ),
                                }
                            )
                            self._post_ui(
                                lambda tid=turn_id: tid == self._turn_id
                                and (
                                    self._append_text("↪ Continuing announced action...\n", "dim"),
                                    self._mark_assistant_segment_start(),
                                )
                            )
                            continue
                        break

                    if speak_enabled and not turn_stop.is_set():
                        for sent in splitter.flush():
                            self._sync_queued_sentences.append(strip_prosody_tags(sent))
                            self._voice.enqueue_sentence(sent)

                    loop_messages.append(
                        {
                            "role": "assistant",
                            "content": res.get("content", ""),
                            "tool_calls": tool_calls,
                        }
                    )

                    step_call_records: list[dict[str, Any]] = []
                    step_results: list[tuple[bool, str]] = []
                    step_tool_images: list[str] = []
                    step_tool_image_notes: list[str] = []

                    for tc in tool_calls:
                        if turn_stop.is_set() or turn_id != self._turn_id:
                            break
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments")
                        if isinstance(raw_args, str):
                            try:
                                t_args = json.loads(raw_args) if raw_args.strip() else {}
                            except json.JSONDecodeError:
                                t_args = {}
                        elif isinstance(raw_args, dict):
                            t_args = raw_args
                        else:
                            t_args = {}

                        self._post_ui(
                            lambda s=step + 1, n=t_name, tid=turn_id: tid == self._turn_id
                            and self._set_state_ui(f"⏳ Step {s} · {truncate(n, 14)}", self.AMBER)
                        )

                        chimes_on = bool(getattr(self, "_chimes_enabled", False))
                        out_dev = getattr(self, "_out_dev_idx", None)
                        play_chime("tool_start", out_dev, chimes_on)
                        t_tool0 = time.perf_counter()
                        tool_res = tools_reg.execute(t_name, t_args)
                        elapsed_s = max(0.0, time.perf_counter() - t_tool0)
                        play_chime("tool_done", out_dev, chimes_on)
                        if (
                            tool_res.ok
                            and t_name
                            in (
                                "connect_mcp_server",
                                "disconnect_mcp_server",
                                "toggle_mcp_server",
                                "add_mcp_server",
                            )
                        ):
                            try:
                                refreshed_mcp = tools_reg.get_ollama_tools(plan_mode=plan_mode_active)
                            except TypeError:
                                refreshed_mcp = tools_reg.get_ollama_tools()
                            if isinstance(refreshed_mcp, list) and refreshed_mcp:
                                ollama_tools = refreshed_mcp
                        is_fs_tool = t_name == "run_command" or t_name.startswith("mcp__")
                        if is_fs_tool:
                            needs_file_refresh = True
                        step_call_records.append({"name": t_name, "args": t_args})
                        step_results.append((bool(tool_res.ok), str(tool_res.summary)))
                        log_line = format_tool_log_line(t_name, t_args, tool_res.summary)
                        tool_imgs_raw = getattr(tool_res, "images", None)
                        tool_imgs_list = (
                            [img for img in tool_imgs_raw if isinstance(img, str) and img]
                            if isinstance(tool_imgs_raw, list)
                            else []
                        )
                        tool_rec: dict[str, Any] = {
                            "id": uuid.uuid4().hex[:8],
                            "name": t_name,
                            "args": copy.deepcopy(t_args) if isinstance(t_args, dict) else {},
                            "output": str(tool_res.output or ""),
                            "elapsed_s": elapsed_s,
                            "ok": bool(tool_res.ok),
                            "summary": str(tool_res.summary or ""),
                        }
                        diff_text = getattr(tool_res, "diff", "")
                        if isinstance(diff_text, str) and diff_text.strip():
                            path_label = str(
                                t_args.get("path")
                                or (tool_res.changed_files[0] if tool_res.changed_files else t_name)
                            )
                            self._post_ui(
                                lambda pl=path_label, dt=diff_text, uid=tool_res.undo_id, tid=turn_id: (
                                    tid == self._turn_id
                                    and hasattr(self, "_artifact_drawer")
                                    and (
                                        self._artifact_drawer.add_diff(pl, dt, undo_id=uid),
                                        self._show_artifact_drawer("Diffs"),
                                    )
                                )
                            )
                        self._post_ui(
                            lambda line=log_line, ok=tool_res.ok, changed=list(tool_res.changed_files), uid=tool_res.undo_id, rf=is_fs_tool, rec=tool_rec, imgs=tool_imgs_list, tid=turn_id: (
                                tid == self._turn_id
                                and self._on_tool_executed(
                                    line,
                                    ok,
                                    changed,
                                    uid,
                                    refresh_files=rf,
                                    tool_record=rec,
                                    tool_images=imgs or None,
                                )
                            )
                        )
                        loop_messages.append({"role": "tool", "tool_name": t_name, "content": tool_res.output})
                        if tool_imgs_list:
                            remaining_slots = 4 - len(step_tool_images)
                            if remaining_slots > 0:
                                added = tool_imgs_list[:remaining_slots]
                                if added:
                                    step_tool_images.extend(added)
                                    step_tool_image_notes.append(str(tool_res.summary or t_name))

                    if step_tool_images and not supports_vision:
                        self._post_ui(
                            lambda m=model, tid=turn_id: tid == self._turn_id
                            and self._append_text(
                                f"⚠ Skipped attaching tool image(s): '{m}' lacks vision capability.\n",
                                "dim",
                            )
                        )
                        step_tool_images = []
                        step_tool_image_notes = [
                            f"[Visual inspection note: image(s) were omitted because '{model}' does not support vision.]"
                        ]

                    guard_msg = loop_guard.record_step(step_call_records, step_results)
                    if guard_msg == "abort_stuck":
                        needs_wrapup = True
                        wrapup_reason = (
                            "Multiple repeated or failing tool calls detected. Stop retrying, "
                            "summarize what worked and what failed, and ask the user how to proceed."
                        )
                        break

                    followup_user_msg = _merge_step_followup_user_message(
                        step_tool_images,
                        step_tool_image_notes,
                        guard_msg,
                    )
                    if followup_user_msg is not None:
                        loop_messages.append(followup_user_msg)

                    if step == max_steps - 1:
                        needs_wrapup = True
                        wrapup_reason = (
                            f"Reached the {max_steps}-step execution limit. "
                            "Summarize everything you completed and list any remaining steps clearly."
                        )

                    try:
                        refreshed = tools_reg.get_ollama_tools(plan_mode=plan_mode_active)
                    except TypeError:
                        refreshed = tools_reg.get_ollama_tools()
                    if isinstance(refreshed, list) and refreshed:
                        ollama_tools = refreshed

                if (
                    needs_wrapup
                    and not last_result.get("aborted")
                    and not turn_stop.is_set()
                    and turn_id == self._turn_id
                ):
                    loop_messages.append({"role": "user", "content": f"[System note: {wrapup_reason}]"})
                    self._post_ui(
                        lambda tid=turn_id: tid == self._turn_id
                        and self._set_state_ui("Wrapping up...", self.BLUE)
                    )
                    send_wrapup = (
                        tools_reg._offloader.prune_old_tool_messages(loop_messages, keep_recent_tool_msgs=3)
                        if hasattr(tools_reg, "_offloader")
                        else loop_messages
                    )
                    wrap_res = self._client.chat(
                        model=model,
                        messages=send_wrapup,
                        options=options or None,
                        think=think_val,
                        keep_alive=keep_alive,
                        tools=None,
                        callback=_on_chunk,
                        stop_event=turn_stop,
                    )
                    last_result = wrap_res

                if needs_file_refresh and turn_id == self._turn_id:
                    self._post_ui(self._flush_project_files_refresh)
                return last_result
            finally:
                if tools_reg is not None and hasattr(tools_reg, "end_turn"):
                    tools_reg.end_turn(turn_id)

        def _done(result: dict[str, Any]):
            if turn_id != self._turn_id:
                return
            if speak_enabled and not result.get("aborted") and not turn_stop.is_set():
                for sent in splitter.flush():
                    self._sync_queued_sentences.append(strip_prosody_tags(sent))
                    self._voice.enqueue_sentence(sent)
                self._voice.finish_speech_session()
            elif speak_enabled:
                self._voice.stop_speaking()
            self._post_ui(
                lambda r=result, tid=turn_id: self._finish_turn(
                    effective_user_text, model, r, speak_enabled, tid, thread_model=executor_model
                )
            )

        def _err(exc):
            if turn_id != self._turn_id:
                return
            if speak_enabled:
                self._voice.stop_speaking()
            err_msg = str(exc)
            self._post_ui(lambda msg=err_msg, tid=turn_id: tid == self._turn_id and self._turn_error(msg))

        if tools_reg is not None and hasattr(tools_reg, "begin_turn"):
            tools_reg.begin_turn(turn_id)
        run_in_thread(_work, on_success=_done, on_error=_err)

    def _append_stream_chunk(self, content: str, thinking: str) -> None:
        if not self.winfo_exists():
            return
        if thinking:
            if not self._in_thinking_block:
                self._in_thinking_block = True
                self._append_text("💭 ", "thinking")
            self._append_text(thinking, "thinking")
        if content:
            if self._in_thinking_block:
                self._in_thinking_block = False
                self._append_text("\n")
                self._mark_assistant_segment_start()
            self._append_text(content)

    def _finish_turn(
        self,
        user_text: str,
        model: str,
        result: dict[str, Any],
        speak_enabled: bool,
        turn_id: int | None = None,
        thread_model: str | None = None,
    ) -> None:
        if turn_id is not None and turn_id != self._turn_id:
            return
        self._generating = False
        self._voice.set_generating(False)
        content = strip_prosody_tags(result.get("content", ""))
        thinking = result.get("thinking", "")
        aborted = bool(result.get("aborted", False))
        if content and not getattr(self, "_sync_full_content", ""):
            self._sync_full_content = content

        defer_sync_render = bool(
            getattr(self, "_sync_active", False) is True
            and speak_enabled
            and not aborted
            and not getattr(self, "_sync_interrupted", False)
            and content
            and (self._voice.is_speech_session_active or self._voice.is_speaking)
        )

        mark_name = f"asst_{turn_id}" if turn_id is not None else getattr(self, "_assistant_mark", "")
        if not defer_sync_render:
            if not aborted and content and hasattr(self, "_transcript"):
                tb = getattr(self._transcript, "_textbox", None)
                replaced = False
                if tb is not None and mark_name:
                    try:
                        if mark_name in tb.mark_names():
                            self._transcript.configure(state="normal")
                            try:
                                tb.delete(mark_name, "end-1c")
                                MarkdownTranscriptHelper.insert_markdown(tb, content)
                                tb.insert("end", "\n")
                                tb.see("end")
                                tb.mark_unset(mark_name)
                            finally:
                                self._transcript.configure(state="disabled")
                            replaced = True
                    except Exception:
                        replaced = False
                if not replaced:
                    self._append_text("\n")
            else:
                self._append_text("\n")

        if (
            (content or thinking or getattr(self, "_sync_interrupted", False))
            and self._active_thread
            and not (turn_id is not None and getattr(self, "_sync_saved_turn_id", 0) == turn_id)
        ):
            msgs = list(self._active_thread.messages)
            user_ts = getattr(self, "_turn_user_ts", "") or datetime.now(timezone.utc).isoformat()
            asst_ts = datetime.now(timezone.utc).isoformat()
            user_entry: dict[str, Any] = {"role": "user", "content": user_text, "ts": user_ts}
            att_labels = getattr(self, "_sync_turn_attached_files", None)
            if (
                turn_id is not None
                and turn_id == getattr(self, "_sync_turn_id", None)
                and isinstance(att_labels, list)
                and att_labels
            ):
                disp = getattr(self, "_sync_turn_display_text", "")
                user_entry["display_text"] = disp if isinstance(disp, str) and disp else user_text
                user_entry["attached_files"] = list(att_labels)
            att_assets = getattr(self, "_sync_turn_attached_assets", None)
            if (
                turn_id is not None
                and turn_id == getattr(self, "_sync_turn_id", None)
                and isinstance(att_assets, list)
                and att_assets
            ):
                if "display_text" not in user_entry:
                    disp = getattr(self, "_sync_turn_display_text", "")
                    user_entry["display_text"] = disp if isinstance(disp, str) and disp else user_text
                user_entry["attached_assets"] = [dict(a) for a in att_assets]
            msgs.append(user_entry)
            m_map = getattr(self, "_model_to_display", None)
            msg_model_label = m_map.get(model, self._model_var.get()) if isinstance(m_map, dict) else self._model_var.get()
            saved_content = content
            if getattr(self, "_sync_interrupted", False) is True and turn_id == getattr(self, "_sync_turn_id", None):
                heard = getattr(self, "_sync_heard_text", "")
                saved_content = f"{heard}\n\n{_INTERRUPTED_MARKER}" if heard else _INTERRUPTED_MARKER
            msgs.append(
                {
                    "role": "assistant",
                    "content": saved_content,
                    "thinking": thinking,
                    "model": msg_model_label,
                    "ts": asst_ts,
                }
            )
            self._sync_thread_msg_index = len(msgs) - 1
            if turn_id is not None:
                self._sync_saved_turn_id = turn_id
            updated = self._store.update_thread(
                self._active_thread.id, messages=msgs, model=thread_model or model
            )
            if updated:
                self._active_thread = updated
            if self._nav_tab == "Projects":
                self._render_nav_content()
            else:
                self._update_context_labels()

        self._update_context_meter()

        if aborted:
            self._append_text("⏹ Interrupted.\n\n", "dim")
        else:
            meta = result.get("meta") or self._last_meta or {}
            eval_tokens = meta.get("eval_count", 0)
            eval_dur = meta.get("eval_duration", 0)
            tps = (eval_tokens / (eval_dur / 1e9)) if eval_dur > 0 else 0.0
            ttft = (self._first_token_at - self._turn_t0) if self._first_token_at else 0.0
            parts = []
            if self._last_stt_sec > 0:
                parts.append(f"STT {self._last_stt_sec:.2f}s")
            parts.append(f"TTFT {ttft:.2f}s")
            if tps > 0:
                parts.append(f"{tps:.1f} tok/s")
            if eval_tokens:
                parts.append(f"{eval_tokens} out")
            meta_line = f"📊 {' · '.join(parts)}\n\n"
            if defer_sync_render:
                self._sync_pending_mark = mark_name
                self._sync_pending_content = content
                self._sync_pending_meta_line = meta_line
            else:
                self._append_text(meta_line, "dim")

            if (
                content
                and isinstance(getattr(self, "_plan_mode_enabled", False), bool)
                and self._plan_mode_enabled
            ):
                steps = parse_plan_from_markdown(content)
                if steps:
                    sync_disp = getattr(self, "_sync_turn_display_text", "")
                    plan_goal = (
                        sync_disp
                        if (
                            turn_id is not None
                            and turn_id == getattr(self, "_sync_turn_id", None)
                            and isinstance(sync_disp, str)
                            and sync_disp
                        )
                        else user_text
                    )
                    self._plan_state = PlanState(goal=plan_goal, steps=steps, raw_markdown=content)
                    if hasattr(self, "_artifact_drawer"):
                        self._artifact_drawer.set_plan(self._plan_state)
                        self._artifact_drawer.add_artifact("Plan", content)
                        self._show_artifact_drawer("Plan")

        if (
            (not speak_enabled or (not self._voice.is_speech_session_active and not self._voice.is_speaking))
            and not self._hf_hearing_speech
            and not self._transcribing
        ):
            self._voice.set_busy(False)
            self._restore_idle_state()

    def _turn_error(self, msg: str) -> None:
        self._generating = False
        self._voice.set_generating(False)
        self._voice.set_busy(False)
        self._append_text(f"\n❌ Error: {msg}\n\n", "error")
        self._restore_idle_state()

    def _on_speaking_changed(self, speaking: bool) -> None:
        def _apply() -> None:
            if speaking:
                if not self._hf_hearing_speech and not self._transcribing:
                    self._set_state_ui("Speaking...", self.GREEN)
            elif (
                not self._generating
                and not self._transcribing
                and not self._voice.is_recording
                and not self._voice.is_speech_session_active
                and not self._hf_hearing_speech
            ):
                self._voice.set_busy(False)
                self._restore_idle_state()

        self._post_ui(_apply)

    def _on_speech_session_done(self) -> None:
        def _apply() -> None:
            if getattr(self, "_sync_pending_mark", "") and not getattr(self, "_sync_interrupted", False):
                self._flush_sync_pending_render()
            if (
                not self._generating
                and not self._transcribing
                and not self._voice.is_recording
                and not self._hf_hearing_speech
            ):
                self._voice.set_busy(False)
                self._restore_idle_state()

        self._post_ui(_apply)

    def _flush_interrupted_turn(self, *, was_speech: bool = False) -> bool:
        """Synchronously persist any in-flight partial turn before bumping _turn_id."""
        tid = getattr(self, "_sync_turn_id", 0)
        if tid <= 0 or tid != self._turn_id:
            return False

        with self._interrupt_lock:
            pending = self._pending_interrupt_info
            if pending is not None and pending[0] == tid:
                self._pending_interrupt_info = None
            else:
                pending = None

        if pending is not None:
            _, s_text, frac = pending
            hp, rp = truncate_text_by_fraction(s_text, frac)
            self._finalize_interrupted_speech(tid, s_text, frac, hp, rp)
            return True

        had_speech = bool(
            was_speech
            or getattr(self, "_sync_spoken_parts", None)
            or getattr(self, "_sync_current_sentence", "")
            or getattr(self, "_sync_active", False)
        )
        if had_speech and (self._generating or getattr(self, "_sync_saved_turn_id", 0) != tid or getattr(self, "_sync_spoken_parts", None)):
            self._finalize_interrupted_speech(tid, "", 0.0, "", "")
            return True

        if (
            self._generating
            and self._active_thread is not None
            and getattr(self, "_sync_saved_turn_id", 0) != tid
            and getattr(self, "_sync_turn_user_text", "")
        ):
            msgs = list(self._active_thread.messages)
            user_ts = getattr(self, "_turn_user_ts", "") or datetime.now(timezone.utc).isoformat()
            asst_ts = datetime.now(timezone.utc).isoformat()
            user_entry: dict[str, Any] = {
                "role": "user",
                "content": self._sync_turn_user_text,
                "ts": user_ts,
            }
            att_labels = getattr(self, "_sync_turn_attached_files", None)
            if isinstance(att_labels, list) and att_labels:
                disp = getattr(self, "_sync_turn_display_text", "")
                user_entry["display_text"] = (
                    disp if isinstance(disp, str) and disp else self._sync_turn_user_text
                )
                user_entry["attached_files"] = list(att_labels)
            att_assets = getattr(self, "_sync_turn_attached_assets", None)
            if isinstance(att_assets, list) and att_assets:
                if "display_text" not in user_entry:
                    disp = getattr(self, "_sync_turn_display_text", "")
                    user_entry["display_text"] = (
                        disp if isinstance(disp, str) and disp else self._sync_turn_user_text
                    )
                user_entry["attached_assets"] = [dict(a) for a in att_assets]
            msgs.append(user_entry)
            partial = strip_prosody_tags(str(getattr(self, "_sync_full_content", "") or "")).strip()
            saved_asst = f"{partial}\n\n[Interrupted]" if partial else "[Interrupted]"
            msgs.append(
                {
                    "role": "assistant",
                    "content": saved_asst,
                    "thinking": "",
                    "model": self._sync_turn_model_label or self._model_var.get(),
                    "ts": asst_ts,
                }
            )
            self._sync_thread_msg_index = len(msgs) - 1
            self._sync_saved_turn_id = tid
            updated = self._store.update_thread(
                self._active_thread.id,
                messages=msgs,
                model=self._sync_turn_thread_model or None,
            )
            if updated is not None:
                self._active_thread = updated
            else:
                self._active_thread.messages = msgs
            self._update_context_meter()
            if self._nav_tab == "Projects":
                self._render_nav_content()
            return True
        return False

    def _interrupt_all(self) -> None:
        was_active = bool(
            self._generating
            or self._voice.is_speaking
            or self._voice.is_speech_session_active
        )
        was_speech = bool(self._voice.is_speaking or self._voice.is_speech_session_active)
        self._stop_event.set()
        self._cancel_active_approvals()
        self._voice.stop_speaking()
        flushed = self._flush_interrupted_turn(was_speech=was_speech) if was_active else False
        self._turn_id += 1
        self._generating = False
        self._voice.set_generating(False)
        self._voice.set_busy(False)
        if flushed:
            self._append_text("\n⏹ Interrupted.\n\n", "dim")
        self._restore_idle_state()

    # ------------------------------------------------------------------
    # Transcript & Notes Export
    # ------------------------------------------------------------------

    @staticmethod
    def _format_msg_timestamp(ts_str: str | None = None) -> str:
        """Format an ISO timestamp (or current local time if None) as e.g. '1:07 PM'."""
        if ts_str == "":
            return ""
        try:
            if ts_str is None:
                dt = datetime.now().astimezone()
            else:
                raw = str(ts_str).strip()
                if not raw:
                    return ""
                if raw.endswith("Z"):
                    raw = raw[:-1] + "+00:00"
                dt = datetime.fromisoformat(raw)
                if dt.tzinfo is not None:
                    dt = dt.astimezone()
            return dt.strftime("%I:%M %p").lstrip("0")
        except (ValueError, TypeError):
            return ""

    def _append_speaker_header(
        self,
        speaker: str,
        tag: str,
        ts_str: str | None = None,
        *,
        edit_fork_index: int | None = None,
    ) -> None:
        """Insert a speaker heading with optional timestamp and inline [Edit]/[Fork] links."""
        self._append_text(speaker, tag)
        ts_label = self._format_msg_timestamp(ts_str)
        if ts_label:
            self._append_text(f"  {ts_label}", "dim")
        if edit_fork_index is not None and hasattr(self, "_transcript"):
            tb = self._transcript._textbox
            edit_tag = f"edit_msg_{edit_fork_index}"
            fork_tag = f"fork_msg_{edit_fork_index}"
            self._transcript.configure(state="normal")
            tb.insert("end", "  ", "dim")
            tb.insert("end", "[Edit]", ("dim", edit_tag))
            tb.insert("end", "  ", "dim")
            tb.insert("end", "[Fork]", ("dim", fork_tag))
            self._transcript.configure(state="disabled")
            try:
                tb.tag_bind(edit_tag, "<Enter>", lambda _e: tb.configure(cursor="hand2"))
                tb.tag_bind(edit_tag, "<Leave>", lambda _e: tb.configure(cursor=""))
                tb.tag_bind(
                    edit_tag,
                    "<Button-1>",
                    lambda _e, idx=edit_fork_index: (self._edit_message_at(idx), "break")[1],
                )
                tb.tag_bind(fork_tag, "<Enter>", lambda _e: tb.configure(cursor="hand2"))
                tb.tag_bind(fork_tag, "<Leave>", lambda _e: tb.configure(cursor=""))
                tb.tag_bind(
                    fork_tag,
                    "<Button-1>",
                    lambda _e, idx=edit_fork_index: (self._fork_at_message(idx), "break")[1],
                )
            except Exception:
                pass
        self._append_text("\n")

    def _append_text(self, text: str, tag: str | None = None) -> None:
        self._transcript.configure(state="normal")
        if tag:
            self._transcript._textbox.insert("end", text, tag)
        else:
            self._transcript._textbox.insert("end", text)
        self._transcript._textbox.see("end")
        self._transcript.configure(state="disabled")

    def _build_notes_markdown(self) -> str:
        title = self._active_thread.title if self._active_thread else "Brainstorm Notes"
        lines = [f"# {title}", ""]
        if self._active_project_path:
            lines.append(f"**Project:** `{self._active_project_path}`")
        if self._project_labels:
            lines.append(f"**Context:** {', '.join(self._project_labels)}")
        if self._active_project_path or self._project_labels:
            lines.append("")
        if self._active_thread:
            for msg in self._active_thread.messages:
                role = "You" if msg.get("role") == "user" else (msg.get("model") or "Assistant")
                lines.append(f"## {role}")
                lines.append(str(msg.get("content", "")).strip())
                lines.append("")
        return "\n".join(lines).strip() + "\n"

    def _copy_notes(self) -> None:
        md = self._build_notes_markdown()
        self.clipboard_clear()
        self.clipboard_append(md)
        if hasattr(self, "_copy_btn") and self._copy_btn.winfo_exists():
            self._copy_btn.configure(text="✓ Copied!")
            self.after(1500, lambda: self.winfo_exists() and self._copy_btn.configure(text="Copy"))
        else:
            self._append_text("📋 Copied brainstorm notes to clipboard.\n\n", "dim")

    def _export_notes(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Brainstorm Notes",
            defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")],
            initialfile="brainstorm_notes.md",
        )
        if not path:
            return
        Path(path).write_text(self._build_notes_markdown(), encoding="utf-8")
        self._append_text(f"💾 Exported notes to {path}\n\n", "dim")

    def _clear_session(self) -> None:
        self._voice_session_gen += 1
        self._interrupt_all()
        self._interrupted_remaining = ""
        self._hide_continue_btn()
        self._plan_state = None
        if hasattr(self, "_inline_transcript_images"):
            self._inline_transcript_images.clear()
        if hasattr(self, "_tool_call_records"):
            self._tool_call_records.clear()
        self._clear_task_checklist()
        if hasattr(self, "_artifact_drawer"):
            self._artifact_drawer.clear()
        if self._active_thread:
            updated = self._store.update_thread(self._active_thread.id, messages=[])
            if updated:
                self._active_thread = updated
        self._render_active_thread()
        if self._nav_tab == "Projects":
            self._render_nav_content()

    def shutdown(self) -> None:
        """Cleanly stop hotkeys, microphone streams, TTS playback, and MCP servers."""
        self._closing = True
        self._cancel_active_approvals()
        self._stop_event.set()
        self._hotkey.stop()
        self._mute_hotkey.stop()
        self._voice.shutdown()
        if getattr(self, "_owns_mcp", False) and getattr(self, "_mcp", None) is not None:
            self._mcp.shutdown_all()
