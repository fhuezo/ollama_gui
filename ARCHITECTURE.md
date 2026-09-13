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
        Views[Views: Dashboard, Models, Running, Chat, Settings]
        Dialogs[Dialogs: Launch, Nickname, VSCode, Pull]
    end

    subgraph Service Layer [Services & Domain Logic]
        MM[ModelManager]
        Client[OllamaClient]
        Monitor[StatusMonitor Background Worker]
    end

    subgraph Persistence [State & Persistence]
        Config[config.py / ~/.ollama_gui/config.json]
    end

    subgraph External [External Processes]
        OllamaServer[Local Ollama Daemon :11434]
        VSCode[VSCode / Continue / Cline]
    end

    App --> Nav
    App --> Views
    Views --> Dialogs
    Views --> MM
    Views --> Config
    MM --> Client
    MM --> Config
    Monitor --> Client
    Monitor --> App
    Client -->|HTTP REST / Stream| OllamaServer
    VSCode -->|HTTP REST| OllamaServer
```

---

## 2. Component Responsibilities

### UI Layer (`ollama_gui/views/`)
- **`app.py` (`OllamaGUI`)**: Top-level `customtkinter.CTk` window. Manages sidebar navigation, view switching via `.pack(fill="both", expand=True)` / `.pack_forget()`, global status bar polling updates, and Windows OS integration (`AppUserModelID`).
- **`models_view.py`**: Local model library. Implements instant debounced search (by model tag or custom nickname), model cards container, filter chips, and action routing (Launch, Details, Nickname, Delete).
- **`running_view.py`**: Real-time process monitor for models active in VRAM. Uses a unified single-frame grid table ensuring headers and data rows stay strictly column-aligned regardless of name length.
- **`chat_view.py`**: Quick testing playground. Executes streaming completions and calculates realtime speed (`tok/s`), prompt eval metrics, and percentage of active context consumed.
- **`components/`**: Reusable widgets (`ModelCard`, `LaunchDialog`, `NicknameDialog`, `VSCodeDialog`, etc.).

### Service Layer (`ollama_gui/services/`)
- **`ollama_client.py` (`OllamaClient`)**: Pure HTTP REST abstraction layer. Communicates with the Ollama server (`http://localhost:11434`) using `requests`. Implements endpoints for `tags`, `ps`, `show`, `generate`, `pull`, `delete`, and `copy`. Handles streaming JSON chunks for downloads and completions.
- **`model_manager.py` (`ModelManager`)**: Domain coordinator. Combines raw catalog data from `/api/tags` with live process data from `/api/ps` and persistent nicknames/context window defaults from `config.py` into enriched `LocalModel` objects.
- **`status_monitor.py` (`StatusMonitor`)**: Daemon thread polling server availability, active models, and memory allocations every `refresh_interval` seconds.

### Persistence Layer (`ollama_gui/utils/config.py`)
- Reads and writes application state to `~/.ollama_gui/config.json`.
- Safely manages server connection endpoints, UI theme selection, polling frequency, persistent model nicknames, and custom context window assignments.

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

Ollama GUI adheres to a dark developer aesthetic inspired by modern IDE interfaces:

| Token | Hex Value | Usage |
|---|---|---|
| **BG Canvas** | `#0b0f19` | Deep slate window background |
| **Card Surface** | `#111827` | Model cards, table container, dialog panels |
| **Border Dark** | `#1f2937` | Subtle 1px dividers and borders |
| **Border Active** | `#374151` | Hover and active border highlights |
| **Primary Accent** | `#3b82f6` | Primary action buttons, selection indicators |
| **Primary Hover** | `#2563eb` | Hover state for primary buttons |
| **Success / Warm** | `#10b981` | Running status pills, warm memory indicators |
| **Warning / Notice** | `#f59e0b` | High context warnings, reload notices |
| **Danger / Stop** | `#ef4444` | Stop model, delete model buttons |
| **Text Primary** | `#f8fafc` | Headings, model names, values |
| **Text Secondary** | `#94a3b8` | Metadata labels, subtitles, tags |
| **Text Muted** | `#64748b` | Timestamps, digest hashes |

---

## 7. Error Handling & Recovery

- **Connection Loss**: If Ollama crashes or stops, `StatusMonitor` catches network errors, updates `ServerStatus.is_online = False`, and marshals the status change to the UI. The header status dot switches to amber `● Offline` without crashing.
- **Auto-Reconnection**: The background monitor continues polling and recovers automatically as soon as Ollama restarts.
- **Non-Fatal Show Failures**: In `ModelManager.refresh_models()`, if `/api/show` fails for a corrupted local model, the model still loads with fallback metadata rather than aborting the entire list refresh.
