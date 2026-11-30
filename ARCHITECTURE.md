# Architecture & Technical Design

This document details the internal architecture, threading model, and data flow of **Ollama GUI**. It is intended for contributors, system architects, and AI coding agents extending or maintaining the codebase.

---

## 1. System Overview

Ollama GUI is structured in three decoupled tiers:

```mermaid
graph TD
    subgraph UI Layer [CustomTkinter UI Layer]
        App[OllamaGUI App Shell]
        Nav[Sidebar Navigation]
        Views[Views: Dashboard, Models, ModelDetail, Running, Chat, Benchmark, Settings]
        Dialogs[Dialogs: Launch, CreateModel, Clone, Profile, VSCode, Nickname, Pull]
    end

    subgraph Service Layer [Services & Domain Logic]
        MM[ModelManager]
        Client[OllamaClient]
        Monitor[StatusMonitor Background Worker]
    end

    subgraph Utilities [Theme, Config & Telemetry]
        Config[config.py / ~/.ollama_gui/config.json]
        Theme[theme.py Adaptive Tokens & Assets]
        Hardware[hardware.py / nvidia-smi]
        Formatting[formatting.py KV/VRAM & Units]
    end

    subgraph External [External Processes]
        OllamaServer[Local Ollama Daemon :11434]
        IDE[VSCode / Continue / Cline / CLI]
    end

    App --> Nav
    App --> Views
    Views --> Dialogs
    Views --> MM
    Views --> Config
    Views --> Theme
    MM --> Client
    MM --> Config
    Monitor --> Client
    Monitor --> Hardware
    Monitor --> App
    Client -->|HTTP REST / Stream| OllamaServer
    IDE -->|HTTP REST| OllamaServer
```

---

## 2. Component Responsibilities

### UI Layer (`ollama_gui/app.py` & `ollama_gui/views/`)
- **`ollama_gui/app.py` (`OllamaGUI`)**: Top-level `customtkinter.CTk` window. Manages sidebar navigation, view switching via `.pack(fill="both", expand=True)` / `.pack_forget()`, global status bar updates, optional `startup_profile` preloading, and Windows taskbar `AppUserModelID`.
- **`dashboard_view.py`**: System overview metric cards, workspace profile activation, and quick actions.
- **`models_view.py`**: Local model library with debounced search (by tag or nickname), sort/filter chips, variant creation, and action routing.
- **`model_detail_view.py`**: Full model inspection, **Configuration** tab (persistent per-model defaults, `think` reasoning effort, system prompt, and `ⓘ` tooltips), **Save as New Model Variant**, IDE export, license, and Modelfile view.
- **`running_view.py`**: Real-time process monitor for models active in VRAM. Uses a unified single-frame grid table ensuring headers and data rows stay strictly column-aligned regardless of name length.
- **`chat_view.py`**: Multi-turn testing playground powered by `/api/chat`. Supports collapsible thinking traces, Reasoning Effort override, live Stop generation abort, presets, and realtime `tok/s` / context usage metrics.
- **`benchmark_view.py`**: Sequential A/B comparison runner executing Model A then Model B with zero VRAM contention and reporting TTFT, `tok/s`, and token counts.
- **`settings_view.py`**: Endpoint URL, polling intervals, appearance mode, and startup workspace profile configuration.
- **`components/`**: Reusable widgets and modals (`ModelCard`, `LaunchDialog`, `CreateModelDialog`, `CloneDialog`, `ProfileDialog`, `VSCodeDialog`, `NicknameDialog`, `ToolTip`, `Sidebar`, `StatusBadge`, etc.).

### Service Layer (`ollama_gui/services/`)
- **`ollama_client.py` (`OllamaClient`)**: Pure HTTP REST abstraction layer (`tags`, `ps`, `show`, `generate`, `chat`, `create`, `blobs`, `pull`, `delete`, `copy`) handling NDJSON streaming and generation abort events.
- **`model_manager.py` (`ModelManager`)**: Domain coordinator combining `/api/tags`, `/api/ps`, and persistent `config.py` metadata (`model_nicknames`, `model_configs`, `profiles`), plus custom variant baking (`create_custom_model`, `prepare_effort_overrides`) and multi-model `apply_profile()`.
- **`status_monitor.py` (`StatusMonitor`)**: Daemon timer polling server health, active models, memory allocations, and optional `get_gpu_info()` telemetry every `refresh_interval` seconds.

### Persistence & Utilities (`ollama_gui/utils/`)
- **`config.py`**: Reads and writes `~/.ollama_gui/config.json` (connection endpoints, adaptive `theme`, polling intervals, `model_nicknames`, `model_context_windows`, `model_configs`, `profiles`, and `startup_profile`).
- **`theme.py`**: Centralized adaptive `(light, dark)` color tokens, `get_assets_dir()` (source + PyInstaller `_MEIPASS` safe), `get_monitor_work_area()`, and monitor-clamped `center_window()`.
- **`formatting.py`**: Human-readable byte/duration helpers plus GGUF-aware `compute_kv_bytes_per_token()` and `estimate_vram_bytes()`.
- **`hardware.py`**: Optional local NVIDIA GPU VRAM probing via `nvidia-smi` (non-blocking fallback when absent).

---

## 3. Concurrency & Threading Model

Tkinter's GUI event loop is single-threaded and not thread-safe. Making blocking HTTP requests on the main thread freezes the interface and produces OS "Application Not Responding" warnings.

To ensure silky 60 FPS responsiveness, Ollama GUI enforces strict thread isolation:

```mermaid
sequenceDiagram
    participant User as User / UI
    participant Main as Tkinter Main Thread
    participant Worker as Background Thread (run_in_thread)
    participant Ollama as Ollama REST API

    User->>Main: Click "▶ Launch" (65k context)
    Main->>Main: Show loading spinner / disable button
    Main->>Worker: Dispatch task via run_in_thread(target)
    Worker->>Ollama: POST /api/generate (prompt="", options={num_ctx: 65536})
    Note over Worker,Ollama: Blocks background thread while weights load into VRAM
    Ollama-->>Worker: HTTP 200 OK (Loaded)
    Worker->>Main: widget.after(0, on_success)
    Main->>User: Update UI badge: "⚡ Running (64k ctx)", play visual feedback
```

### Threading Rules for Contributors & Agents
1. **Never call `OllamaClient` or network requests on the main thread.**
2. **Never modify Tkinter widgets from a background worker thread.**
3. **Always marshal UI updates using `widget.after(0, callback)` or the `run_in_thread()` helper:**

```python
from ollama_gui.utils.threading_utils import run_in_thread

def _on_launch_clicked(self, model_name: str, num_ctx: int):
    self._set_loading(True)
    
    def worker():
        return self.model_manager.launch_model(model_name, num_ctx=num_ctx)
        
    def on_success(result):
        self._set_loading(False)
        self._refresh_ui()
        
    def on_error(err):
        self._set_loading(False)
        self._show_error_banner(str(err))
        
    run_in_thread(worker, on_success=on_success, on_error=on_error)
```

---

## 4. Context Window & Preloading Mechanics

### The Context Window Problem
By default, Ollama initializes cold models with a 2,048 token context window (`num_ctx = 2048`). When developer tools like VSCode Continue or Cline send multi-file code context (often 10,000 to 60,000 tokens), Ollama either silently truncates prompts or fails with context length errors, leading to degraded code generation.

Furthermore, cold-loading a 27B parameter model in response to an editor completion takes 5–20 seconds, causing editor timeouts.

### The Ollama GUI Preloading Pipeline

```mermaid
sequenceDiagram
    participant GUI as Ollama GUI
    participant Daemon as Ollama Server
    participant VRAM as GPU VRAM
    participant IDE as VSCode (Continue / Cline)

    GUI->>Daemon: POST /api/generate {model: "qwen2.5-coder", prompt: "", keep_alive: "4h", options: {num_ctx: 65536}}
    Daemon->>VRAM: Allocate weights + KV Cache for 65,536 tokens
    Daemon-->>GUI: 200 OK (Model preloaded)
    GUI->>Daemon: GET /api/ps
    Daemon-->>GUI: {models: [{name: "qwen2.5-coder", context_length: 65536, size_vram: 18454937600}]}
    GUI->>GUI: Display active pill: "⚡ Active: 64k ctx"
    
    Note over IDE,Daemon: Hours later during coding:
    IDE->>Daemon: POST /api/chat {model: "qwen2.5-coder", messages: [45k tokens of code]}
    Daemon-->>IDE: Instant completion (Zero cold-start delay, full 45k context preserved)
```

1. **Preloading with Zero Generation**: Sending `prompt: ""` instructs Ollama to allocate model weights and the KV cache table in VRAM without generating tokens.
2. **Context Allocation**: `options: {"num_ctx": N}` sets the active KV cache capacity.
3. **Keep-Alive**: `keep_alive: "4h"` or `keep_alive: -1` prevents Ollama's idle garbage collector from unloading the model after 5 minutes of inactivity.
4. **Introspection via `/api/ps`**: The running context size is retrieved from the `context_length` field returned by Ollama's process status endpoint.

---

## 5. Model Nickname Architecture

Ollama model tags can be unwieldy:
`hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S`

To provide human ergonomics without breaking backend model references:
1. **Source of Truth**: The full model tag remains the primary key for all Ollama API calls.
2. **Local Storage**: Nicknames are persisted in `~/.ollama_gui/config.json` under `"model_nicknames"`.
3. **Data Model Enrichment**: When `ModelManager.refresh_models()` runs:
   ```python
   nickname = config.get_nickname(model.name)
   model.nickname = nickname
   ```
4. **Search Indexing**: The filter search algorithm checks both `model.name.lower()` and `model.nickname.lower()`.
5. **Display Priority**: If a nickname exists, views display the bold nickname with the real tag displayed as secondary subtitle text.

---

## 6. Design System & Tokens

Ollama GUI uses centralized adaptive `(light, dark)` palette tuples in [`ollama_gui/utils/theme.py`](ollama_gui/utils/theme.py) supporting **Dark**, **Light**, and **System** appearance modes. Dark-mode reference tokens:

| Token | Name in `theme.py` | Dark Hex | Usage |
|---|---|---|---|
| **BG Canvas** | `BG` | `#0b0f19` | Deep slate window background |
| **Card Surface** | `CARD_BG` | `#111827` | Model cards, table container, dialog panels |
| **Border Dark** | `BORDER` | `#1f2937` | Subtle 1px dividers and borders |
| **Border Active** | `BORDER_STRONG` | `#334155` | Hover and active border highlights |
| **Primary Accent** | `BLUE` | `#3b82f6` | Primary action buttons, selection indicators |
| **Primary Hover** | `BLUE_HOVER` | `#2563eb` | Hover state for primary buttons |
| **Success / Warm** | `GREEN` | `#10b981` | Running status pills, warm memory indicators |
| **Warning / Notice** | `AMBER` | `#f59e0b` | High context warnings, reload notices |
| **Danger / Stop** | `RED` | `#ef4444` | Stop model, delete model buttons |
| **Text Primary** | `TEXT` | `#f8fafc` | Headings, model names, values |
| **Text Secondary** | `TEXT_DIM` | `#94a3b8` | Metadata labels, subtitles, tags |

---

## 7. Packaging & Distribution

- **Python Package (`pyproject.toml`)**: Standard PEP 517 metadata (`setuptools.build_meta`) exposing the `ollama-gui` console script and bundling `ollama_gui/assets/*` for cross-platform installation via `pip`, `pipx`, or `uv tool`.
- **Windows Frozen Bundle (`packaging/ollama_gui.spec`)**: PyInstaller `--onedir` spec collecting `customtkinter` assets and application icons (`app_icon.ico`, `app_icon_64.png`). Runtime icon lookups resolve via `theme.get_assets_dir()` (`sys._MEIPASS` when frozen).
- **Windows Installer (`packaging/ollama_gui.iss` & `scripts/build_windows.ps1`)**: Compiles `dist/OllamaGUI/` into `dist/installer/OllamaGUI-Setup-<version>.exe` using Inno Setup 6 (`ISCC.exe`).

---

## 8. Error Handling & Recovery

- **Connection Loss**: If Ollama crashes or stops, `StatusMonitor` catches network errors, updates `ServerStatus.is_online = False`, and marshals the status change to the UI. The header status dot switches to amber `● Offline` without crashing.
- **Auto-Reconnection**: The background monitor continues polling and recovers automatically as soon as Ollama restarts.
- **Non-Fatal Show Failures**: In `ModelManager.refresh_models()`, if `/api/show` fails for a corrupted local model, the model still loads with fallback metadata rather than aborting the entire list refresh.
