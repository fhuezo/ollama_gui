# Developer & AI Agent Guide (`AGENTS.md`)

This document provides architectural context, implementation patterns, design constraints, and recipes for AI coding agents and human contributors working on the **Ollama GUI** codebase.

---

## 1. Project Overview & Philosophy

**Ollama GUI** is a desktop studio built with Python and [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) for managing local Ollama instances.
Its primary target audience is developers using local LLMs for coding (particularly inside **VSCode** via extensions like [Continue](https://continue.dev/) and [Cline](https://github.com/cline/cline)).

### Key Problems Solved
1. **Cold-Start Elimination**: Models are preloaded into VRAM with user-configured `num_ctx` and `keep_alive` so IDE autocompletions and chat have zero cold-start lag.
2. **Context Window Control**: Gives explicit control over `num_ctx` and displays live active memory allocations vs. max architecture limits.
3. **Model Nicknaming**: Maps unwieldy GGUF / HuggingFace model tags to persistent friendly names.
4. **Zero-Friction IDE Integration**: Generates ready-to-paste configurations for Continue and Cline.

---

## 2. Architecture & File Structure

```
ollama_gui/
├── app.py                   # Main window application shell (OllamaGUI) & entry point
├── assets/                  # App icon assets (.ico and multi-res .png files)
│   ├── app_icon.ico         # Multi-res Windows icon (16x16 up to 256x256)
│   ├── app_icon.png         # High-res master icon (512x512)
│   ├── app_icon_64.png      # 64x64 icon used in the sidebar
│   └── app_icon_32.png      # 32x32 icon
├── models/
│   ├── __init__.py
│   └── data_models.py       # Dataclasses: LocalModel, ModelDetails, ServerStatus, PullProgress, ChatMessage
├── services/
│   ├── __init__.py
│   ├── ollama_client.py     # Low-level HTTP client mapping 1-to-1 to Ollama REST endpoints
│   ├── model_manager.py     # Domain logic: metadata, preloading, variants, profiles, CRUD
│   └── status_monitor.py    # Background threaded polling service for health & GPU info
├── utils/
│   ├── __init__.py
│   ├── config.py            # Local JSON config, nicknames, model_configs & profiles
│   ├── formatting.py        # Byte, time, Modelfile, and GGUF KV/VRAM estimation helpers
│   ├── hardware.py          # Optional local NVIDIA GPU telemetry via nvidia-smi
│   ├── theme.py             # Adaptive Dark/Light tokens, asset path lookup & dialog centering
│   └── threading_utils.py   # Background thread helper (run_in_thread)
└── views/
    ├── __init__.py
    ├── dashboard_view.py    # System overview cards, profiles, and quick actions
    ├── models_view.py       # Primary model library, search, variant creation, launch & delete
    ├── model_detail_view.py # Metadata inspection, per-model config/effort tab, modelfile, license
    ├── running_view.py      # Unified live memory & active context window monitor
    ├── chat_view.py         # Multi-turn chat playground with thinking traces, abort & analytics
    ├── benchmark_view.py    # Sequential side-by-side A/B model & effort benchmark
    ├── settings_view.py     # Settings view (server URL, polling, startup profile, theme)
    ├── pull_dialog.py       # Model download modal with byte-level progress bar
    └── components/          # Reusable UI widgets
        ├── __init__.py
        ├── clone_dialog.py        # Model clone / tag duplication modal
        ├── confirmation_dialog.py # Danger confirmation modal
        ├── create_model_dialog.py # Guided & raw variant builder + GGUF import
        ├── launch_dialog.py       # Context window & keep-alive launch modal
        ├── nickname_dialog.py     # Persistent model nickname editor
        ├── profile_dialog.py      # Workspace profile manager modal
        ├── vscode_dialog.py       # Continue YAML/JSON, Cline & CLI config generator
        ├── model_card.py          # Individual model card with avatar, badges, and actions
        ├── sidebar.py             # Navigation sidebar with NavButton & count badges
        ├── status_badge.py        # Online/Offline connection status dot
        ├── progress_bar.py        # Progress bar widget with percentage label
        └── tooltip.py             # Hover tooltip & inline help icon helper
packaging/
├── ollama_gui.spec          # PyInstaller --onedir build spec
└── ollama_gui.iss           # Inno Setup 6 Windows installer script
scripts/
└── build_windows.ps1        # Windows bundle + installer build script
```

---

## 3. Data Models (`models/data_models.py`)

- **`LocalModel`**: Represents an installed model. Key fields:
  - `name: str`: Exact model identifier (e.g. `hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S`)
  - `nickname: str`: Persistent friendly nickname (e.g. `"Qwen Coder"`)
  - `active_context_length: int | None`: Active context window allocated in memory (from `/api/ps`)
  - `max_context_length: int | None`: Architecture context limit (from `/api/tags` or `/api/show`)
  - `is_running: bool`: True if loaded in memory
  - `vram_size: int | None`: VRAM occupied in bytes
  - `processor: str | None`: e.g. `"100% GPU"`, `"80% GPU / 20% CPU"`
  - `parameter_size: str`: e.g. `"26.9B"`, `"9.0B"`
  - `quantization: str`: e.g. `"Q4_K_M"`
  - `family: str`: e.g. `"qwen35"`, `"llama"`
  - `capabilities: list[str]`: e.g. `["completion", "tools", "vision"]`

- **`ModelDetails`**: Full metadata returned by `/api/show`. Includes `template`, `system_prompt`, `license`, `modelfile`, `context_length`, `thinking_levels`, `default_thinking`, and `kv_bytes_per_token`.
- **`ServerStatus`**: Health snapshot including `is_online`, `version`, `model_count`, `running_count`, `total_disk_usage`, `running_models`, `all_models`, and `gpu_info`.
- **`ChatMessage`**: Single turn in multi-turn conversations (`role`, `content`, `thinking`, `meta`).

---

## 4. Services Layer & Ollama API Nuances

### `OllamaClient` (`services/ollama_client.py`)
Direct wrapper around the Ollama HTTP API (`http://localhost:11434`):
- `list_models()`: `GET /api/tags`
- `list_running()`: `GET /api/ps`
- `show_model(name)`: `POST /api/show`
- `load_model(name, num_ctx, keep_alive)`: `POST /api/generate` with `prompt: ""` and `stream: False`. Preloads model into memory with specific context window allocation.
- `stop_model(name)`: `POST /api/generate` with `keep_alive: 0` to unload immediately.
- `chat(model, messages, options, keep_alive, think, callback, stop_event)`: `POST /api/chat` with streaming, thinking trace chunks, and `stop_event` abort support.
- `generate(model, prompt, system, options, callback, stop_event)`: `POST /api/generate` with streaming. Delivers completion chunks and final performance metadata (`prompt_eval_count`, `eval_count`, `eval_duration`).
- `create_model(...)`: `POST /api/create` using structured JSON fields (`model`, `from`, `parameters`, `system`, `template`, `license`) — keep `think` as a top-level runtime field on `/api/chat`/`/api/generate` rather than inside `parameters`.
- `upload_blob(file_path, callback)`: Checks/pushes local GGUF blobs via `/api/blobs/sha256:...`.

### `ModelManager` (`services/model_manager.py`)
- Enriches models from `/api/tags` with runtime state from `/api/ps`.
- Merges persistent nicknames from `config.get_all_nicknames()`.
- Computes aggregated disk usage efficiently without duplicate API calls.
- Supports custom variant creation (`create_custom_model`, `prepare_effort_overrides`) and workspace stack activation (`apply_profile`).

### `StatusMonitor` (`services/status_monitor.py`)
- Background polling timer (`threading.Timer`) running every `refresh_interval` seconds.
- Dispatches status snapshots (including optional `get_gpu_info()`) to `app._on_status_update` which marshals to the Tkinter main thread.

---

## 5. UI Layer & Styling Rules

### Design Tokens
Always use the centralized adaptive `(light, dark)` tokens in `ollama_gui/utils/theme.py` instead of hardcoding colors (dark reference values):
- **Canvas Background (`theme.BG`)**: `#0b0f19`
- **Card Background (`theme.CARD_BG`)**: `#111827`
- **Card Borders (`theme.BORDER`)**: `#1f2937` (`border_width=1`, `corner_radius=10`)
- **Primary Accent Blue (`theme.BLUE`)**: `#3b82f6` (hover: `#2563eb`)
- **Success / Active Green (`theme.GREEN`)**: `#10b981` (hover: `#059669`)
- **Warning / Amber (`theme.AMBER`)**: `#f59e0b`
- **Danger / Red (`theme.RED`)**: `#ef4444` (hover: `#dc2626`)
- **Primary Text (`theme.TEXT`)**: `#f8fafc`
- **Muted / Secondary Text (`theme.TEXT_DIM`)**: `#94a3b8`

### UI Architecture Rules
1. **Thread Safety**: Tkinter widgets must **NEVER** be updated from background threads. Always use `self.after(0, callback)` or `run_in_thread(worker, on_success, on_error)`.
2. **Table Alignment**: In multi-column views like `RunningView`, avoid separate `CTkFrame` rows with independent column weights because long text values desynchronize columns. Use a **single unified `CTkFrame` table container** with grid rows.
3. **Icon & Asset Placement**: Resolve bundled assets via `theme.get_assets_dir()` so both source checkouts and PyInstaller `_MEIPASS` builds find icons. In fixed-size avatar containers, use `.place(relx=0.5, rely=0.5, anchor="center")` with explicit width/height.
4. **Sidebar Navigation**: Navigation buttons use `NavButton` (`ollama_gui/views/components/sidebar.py`) with fixed `28px` icon slots and right-aligned count badge pills to ensure consistent vertical alignment.
5. **Windows Taskbar Integration & Multi-Monitor Dialogs**: Maintain `ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ollamagui.desktop.app.1.0")` in `ollama_gui/app.py`, and use `theme.center_window()` / `theme.get_monitor_work_area()` so dialogs and tooltips clamp to the active display.

---

## 6. Persistence & Configuration (`utils/config.py`)

Configuration is persisted to `~/.ollama_gui/config.json`.
- Access configuration via `config.get(key)` and `config.save(updates)`.
- Use specialized helper functions:
  - `config.get_nickname(model_name: str) -> str` / `config.set_nickname(model_name: str, nickname: str) -> None`
  - `config.get_model_context(model_name: str, default: int = 8192) -> int` / `config.set_model_context(model_name: str, num_ctx: int) -> None`
  - `config.get_model_config(model_name: str) -> dict[str, Any]` / `config.set_model_config(...)` / `config.update_model_config(...)` (`model_configs`)
  - `config.get_profiles() -> dict[str, dict[str, Any]]` / `config.save_profile(...)` / `config.delete_profile(...)` (`profiles`, plus `startup_profile`)

---

## 7. How Context Windows Work Across Ollama & VSCode

When working on context-related features, understand the lifecycle:
1. **Model Architecture Limit**: Defined in the GGUF metadata (`details.context_length` or `model_info["*.context_length"]`). Models like Qwen 2.5 / 3.8 support up to 262,144 tokens.
2. **Ollama Default**: If started cold without parameters, Ollama allocates a default of 2,048 tokens.
3. **Preloading with `num_ctx`**: When launched via Ollama GUI, we send `options: {"num_ctx": N}` to `/api/generate`. Ollama allocates the KV cache in VRAM for `N` tokens.
4. **Runtime Reporting**: `/api/ps` reports `context_length: N`. Ollama GUI captures this in `LocalModel.active_context_length` and displays it in the status bar and running views.
5. **IDE Interaction**: Extensions like Continue send prompts to `http://localhost:11434`. If the model is already warm in memory, Ollama processes prompts up to `N` tokens without reload or truncation.

---

## 8. Agent Implementation Recipes

### Recipe 1: Adding a New View
1. Create `ollama_gui/views/my_new_view.py`:
   - Inherit from `customtkinter.CTkFrame`.
   - Accept `(master, app, **kwargs)`.
   - Apply adaptive theme styling (`fg_color=theme.BG`).
2. Register in `ollama_gui/app.py`:
   - Import `MyNewView` and register it in `self._views["MyView"] = MyNewView(...)`.
3. Add navigation button in `ollama_gui/views/components/sidebar.py`:
   - Add `("Icon", "Display Label")` to `NAV_ITEMS`.

### Recipe 2: Adding a New Configuration Setting
1. Open `ollama_gui/utils/config.py`:
   - Add default key-value pair to `_DEFAULTS`.
   - Add a getter/setter helper if it involves nested structures.
2. Add UI controls in `ollama_gui/views/settings_view.py`:
   - Add entry/switch widget inside the settings scrollable frame.
   - Wire widget value into `config.save({key: value})`.
3. Add a unit test in `tests/test_core.py` verifying persistence and defaults.

### Recipe 3: Calling Ollama REST Endpoints
1. Low-level: Add method to `OllamaClient` in `ollama_gui/services/ollama_client.py`:
   ```python
   def my_api_call(self, param: str) -> dict[str, Any]:
       return self._post("/api/endpoint", json={"param": param})
   ```
2. High-level: Expose domain method in `ModelManager` (`ollama_gui/services/model_manager.py`).
3. UI Dispatch: Execute via `run_in_thread()` from the invoking view to avoid blocking the Tkinter event loop.

### Recipe 4: Creating a Modal Dialog
1. Inherit from `customtkinter.CTkToplevel`.
2. Configure modal properties:
   ```python
   self.transient(parent)
   self.grab_set()  # Make modal
   self.focus_force()
   ```
3. Set adaptive styling (`fg_color=theme.BG` or `theme.CARD_BG`).
4. Center on parent monitor using `theme.center_window(self, parent, width, height)`.

---

## 9. Testing & Non-Blocking Verification

AI agents should verify changes without freezing execution:

1. **Run Unit Tests**:
   ```bash
   pytest tests/ -v
   # or
   python -m unittest discover -s tests -v
   ```

2. **Headless GUI Lifecycle Smoke Test**:
   Test that `OllamaGUI` initializes, mounts all components, updates the event loop, and cleanly exits without hanging:
   ```bash
   python -c "from ollama_gui.app import OllamaGUI; app = OllamaGUI(); app.update(); app.destroy()"
   ```

3. **Check Code Formatting & Typing**:
   ```bash
   ruff check ollama_gui/
   ```

---

## 10. Common Anti-Patterns to Avoid

- ❌ **Do NOT invoke `OllamaClient` on the main thread.** Any HTTP timeout or network delay will freeze the Tkinter GUI.
- ❌ **Do NOT update GUI elements inside background worker threads.** Always wrap UI updates in `widget.after(0, ...)`.
- ❌ **Do NOT split table columns across individual `CTkFrame` rows.** In views with variable-width text, separate row frames cause columns to desynchronize. Use a single parent grid container.
- ❌ **Do NOT use `time.sleep()` in UI code.** Use `widget.after(ms, callback)` for delayed actions.
- ❌ **Do NOT launch `python -m ollama_gui.app` directly in automated agent commands** without a timeout or headless wrapper, as it blocks indefinitely waiting for the user to close the window.
