# Ollama GUI

<p align="center">
  <img src="ollama_gui/assets/app_icon_64.png" alt="Ollama GUI Logo" width="96" height="96" />
</p>

<p align="center">
  <b>A sleek, developer-oriented desktop studio for local Ollama models.</b><br>
  Preload weights for IDEs, tune per-model defaults &amp; reasoning effort, bake custom model variants, track VRAM, benchmark A/B outputs, and test multi-turn chats without terminal friction.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Ollama-REST%20API-black?style=flat&logo=ollama&logoColor=white" alt="Ollama" />
  <img src="https://img.shields.io/badge/UI-CustomTkinter-1f2937?style=flat" alt="CustomTkinter" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT" />
  <a href="AGENTS.md"><img src="https://img.shields.io/badge/AI%20Agents-AGENTS.md-8b5cf6?style=flat" alt="AI Agent Guide" /></a>
  <a href="ARCHITECTURE.md"><img src="https://img.shields.io/badge/Docs-Architecture-blue?style=flat" alt="Architecture" /></a>
</p>

<p align="center">
  <img src="docs/screenshots/01_dashboard.png" alt="Ollama GUI Dashboard" width="850" />
</p>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
  - [🚀 Launch & Warm Preloading for VSCode](#-launch--warm-preloading-for-vscode)
  - [🎛️ Context Window (`num_ctx`) Control & Live Monitoring](#️-context-window-num_ctx-control--live-monitoring)
  - [⚙️ Per-Model Configuration & Reasoning Effort](#️-per-model-configuration--reasoning-effort)
  - [🧬 Custom Model Variant Builder & GGUF Import](#-custom-model-variant-builder--gguf-import)
  - [🗂️ Workspace Profiles](#️-workspace-profiles)
  - [🏷️ Persistent Model Nicknames](#️-persistent-model-nicknames)
  - [⚡ VSCode, Continue.dev & CLI Integration Helper](#-vscode-continuedev--cli-integration-helper)
  - [💬 Multi-Turn Test Chat with Thinking Traces](#-multi-turn-test-chat-with-thinking-traces)
  - [✨ v1.9.0 Context Engineering, Self-Config & Studio Polish](#-v190-context-engineering-self-config--studio-polish)
  - [🎙️ v1.8.0 Voice-First Studio & Call Mode](#️-v180-voice-first-studio--call-mode)
  - [⚡ v1.7.0 Power-Pack](#-v170-power-pack)
  - [🧠 Brainstorm Agentic Studio & Local Antigravity (v1.6.0)](#-brainstorm-agentic-studio--local-antigravity-v160)
  - [⚖️ Side-by-Side A/B Model & Effort Benchmark](#️-side-by-side-ab-model--effort-benchmark)
  - [🌐 API Gateway & Remote / VM Access](#-api-gateway--remote--vm-access)
  - [📊 Real-Time Memory, VRAM & Running Monitor](#-real-time-memory-vram--running-monitor)
  - [📦 Local Model Library, Inspector & Adaptive Themes](#-local-model-library-inspector--adaptive-themes)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)
- [🤖 For AI Coding Agents](#-for-ai-coding-agents)
- [Architecture & Tech Stack](#architecture--tech-stack)
- [Development & Testing](#development--testing)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Ollama is fantastic for running LLMs locally, but working with long model tags (`hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S`) and managing memory allocations across developer tools can be cumbersome:

- **Cold-start delays in VSCode**: Calling an unloaded model from extensions like [Continue](https://continue.dev/) or [Cline](https://github.com/cline/cline) often times out while weights load into VRAM.
- **Context window limits**: By default, Ollama initializes models with a 2,048 token window unless specified, truncating large codebase prompts even when models support 32k, 128k, or 256k tokens.
- **Unfriendly model tags & repeated tuning**: Cryptic GGUF quantization strings make selecting models in IDEs confusing, and tuning sampling or reasoning parameters per session gets repetitive.

**Ollama GUI** solves these problems with an adaptive-theme (Dark, Light, or System) desktop studio tailored for developers and AI-assisted coding workflows.

---

## Key Features

### 🚀 Launch & Warm Preloading for VSCode
- **Instant Readiness**: Click **`▶ Launch`** on any model card to prime weights into VRAM before opening your editor.
- **Live VRAM Estimation**: Preview estimated model + KV-cache memory requirements (`format_bytes` / GGUF-aware estimation) before loading a chosen context window.
- **Configurable Keep-Alive**: Choose how long the model stays loaded (e.g., *5m*, *30m*, *1 hour*, *4 hours*, *24h*, or *Indefinite / `-1`* for all-day coding sessions).
- **Two Launch Modes**:
  - **`⚡ Load for VSCode`**: Preloads the model into memory silently in the background with zero initial tokens generated.
  - **`💬 Launch & Chat`**: Preloads the model and immediately navigates to the interactive Chat tab.

<p align="center">
  <img src="docs/screenshots/06_launch_dialog.png" alt="Context Window & Keep-Alive Launch Modal" width="460" />
</p>

### 🎛️ Context Window (`num_ctx`) Control & Live Monitoring
- **Choose Your Context**: Configure the exact context window (e.g., `2,048`, `4,096`, `8,192`, `16,384`, `32,768`, `65,536`, `131,072`, or custom) when launching.
- **GGUF-Aware KV-Cache Estimation**: Estimates VRAM impact from model architecture metadata (`compute_kv_bytes_per_token()` when available, with parameter-based fallback) as you adjust `num_ctx`.
- **Persistent Defaults**: Save preferred context window defaults per model in your local config.
- **Real-Time Context Visibility**:
  - **Bottom Status Bar**: Permanently displays the active model and context window (`⚡ Active: Work Horse (64k ctx)`) from **every screen**.
  - **Running Models View**: Displays active allocated tokens (`⚡ 65,536 tokens (64k)`) alongside architecture capacity (`25% of 256k architecture capacity`).
  - **Model Cards**: Running models display an active green status pill with token counts.
  - **Chat View**: Top badge shows active memory allocation, and completed generations display token usage statistics.

<p align="center">
  <img src="docs/screenshots/03_running_monitor.png" alt="Running Models and Context Window Monitor" width="850" />
</p>

### ⚙️ Per-Model Configuration & Reasoning Effort
- Open any model's **Model Detail** view to tune and save persistent per-model defaults under the **Configuration** tab:
  - **Runtime & Context**: Default `num_ctx`, `keep_alive`, and `think` reasoning effort (`Auto / Inherit`, `Off`, `On`, `Low`, `Medium`, `High`).
  - **Sampling Parameters**: `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `num_predict`, and `seed`.
  - **System Prompt**: Save a per-model default system prompt used across Chat and baked exports.
- **Inline Help Tooltips (`ⓘ`)**: Hover over `ⓘ` icons next to parameters in **Model Detail** and the **Create Variant** dialog for concise explanations of each setting.

### 🧬 Custom Model Variant Builder & GGUF Import
- **Guided & Raw Modelfile Builder**: Create or edit custom Ollama model variants using `POST /api/create` directly from the UI (**Create Custom Model Variant** / **Save as New Model Variant**) without manually hand-crafting Modelfiles.
- **Bake Defaults Directly**: Freeze `num_ctx`, sampling parameters, template overrides, and system prompts into a standalone local model tag (e.g., `work_horse:dev`) so IDE clients and CLI tools inherit them automatically.
- **Local GGUF Import**: Browse and import a local `.gguf` weights file directly into Ollama.

### 🗂️ Workspace Profiles
- **Multi-Model Stacks**: Group multiple models into named **Workspace Profiles** (each entry specifying its own model, `num_ctx`, `keep_alive`, and reasoning effort).
- **One-Click Preload & Startup Profile**: Activate a whole workspace stack at once or set a `startup_profile` to automatically preload your coding models when Ollama GUI opens.

### 🏷️ Persistent Model Nicknames
- Give complex GGUF and HuggingFace tags clean, human-friendly names (e.g., turn `hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S` into **`Work Horse`**).
- Click the inline **`✎`** button on any card or header to edit nicknames at any time.
- Saved permanently in `~/.ollama_gui/config.json`.
- Nicknames appear across the Dashboard, Model list, Running view, Benchmark, and Chat dropdowns, and are fully searchable in the filter bar.

<p align="center">
  <img src="docs/screenshots/02_models_library.png" alt="Local Model Library with Nicknames and Architecture Badges" width="850" />
</p>

### ⚡ VSCode, Continue.dev & CLI Integration Helper
- Open **`⚡ IDE & CLI Integration Helper`** on any model to view and copy ready-to-use snippets across four tabs:
  - **Continue (YAML)** (`~/.continue/config.yaml`, with an **`Export all local models`** toggle)
  - **Continue (JSON)** (legacy `~/.continue/config.json`)
  - **Cline / Roo Code** (OpenAI-compatible local endpoint settings)
  - **CLI (Aider / OpenCode)** (ready-to-run terminal/config snippets)
- Automatically populates your custom nickname, model tag, server URL, configured context length, and saved sampling defaults.

<p align="center">
  <img src="docs/screenshots/07_vscode_dialog.png" alt="VSCode / Continue Integration Dialog" width="460" />
</p>

### 💬 Multi-Turn Test Chat with Thinking Traces
- Stateful multi-turn developer testing workspace powered by `/api/chat` with live streaming and an in-flight **Stop** abort button.
- **Thinking Traces & Reasoning Effort**: Displays collapsible model thinking/reasoning blocks separately from the final response, with quick Effort selection (`Auto`, `Off`, `On`, `Low`, `Medium`, `High`).
- Adjust **Temperature**, **Max Output Tokens (`num_predict`)**, and **Context Window (`num_ctx`)**.
- Built-in presets (*Default*, *Coding*, *Reasoning*, *Creative Writing*), expandable system prompt, and real-time token speed (`tok/s`) and context consumption analytics.

<p align="center">
  <img src="docs/screenshots/04_chat_playground.png" alt="Interactive Test Chat with Token Speed Metrics" width="850" />
</p>

### ✨ v1.9.0 Context Engineering, Self-Config & Studio Polish
- **Lossless Tool-Output Offloading & KV-Cache Stability**: Oversized tool outputs (`>3500` chars) automatically offload to `~/.ollama_gui/scratch/` with compact previews inspectable via `read_scratch` and `search_scratch`; multi-step loops prune stale tool outputs, and system prompt sections are ordered from static to volatile for better Ollama KV-cache reuse.
- **Persistent Knowledge Graph (`memory` MCP Preset) & `context-engineering` Skill**: Built-in `memory` MCP server preset (`@modelcontextprotocol/server-memory`) and starter `context-engineering` skill for clean context hygiene.
- **Self-Config Guide & Live Brainstorm Settings Tools**: Models can consult `get_brainstorm_guide`, inspect `get_brainstorm_settings`, and tune VAD/voice/permission settings live via permission-gated `update_brainstorm_settings`.
- **Call Chimes, Message Timestamps & Clearer Navigator Labels**: Distinct `call_start` / `call_end` chimes, local timestamps (`1:07 PM`) on transcript turns, and clearer **`+ Project`** / **`+ Workspace`** navigator buttons.

### 🎙️ v1.8.0 Voice-First Studio & Call Mode
- **Explicit Call Mode (`📞 Start Call` / `📵 End Call`)**: Opens in clean Text Mode without grabbing the mic prematurely; prewarms Whisper STT & Kokoro TTS in the background when Brainstorm opens for zero-lag call start.
- **Instant Mic Mute (`🎤 Mic On` / `🔇 Muted`)**: Mute/unmute live microphone capture via button, local `Ctrl+M`, or global hotkey (`Ctrl+Shift+M`).
- **Decluttered Main UI + `⚙ Studio Settings`**: Moved dense audio/device/agent controls into a tabbed `Studio Settings` modal so Brainstorm fits cleanly at `1100×700`.
- **Spoken-Synced Text Reveal & True Interruption Memory**: Reveals transcript sentences in lockstep with Kokoro TTS playback, truncates interrupted turns at the exact spoken word boundary with `[Interrupted aloud here...]`, and offers one-click **`▶ Continue`** to resume without another LLM call.
- **Voice-Mode vs. Text-Mode Context + `Ctrl+V` Image Paste**: Automatically switches first-position system instructions between live voice call and written chat, and supports pasting clipboard images (`Ctrl+V`) or attaching multiple image files (`📎`) alongside screen snapshots (`📷`).

### ⚡ v1.7.0 Power-Pack
- **⏰ Scheduled Local Automations**: Create recurring daily or interval local LLM jobs (`Nightly Project Audit`, `Git Changes Digest`, `TODO & Tech Debt Scanner`, or custom prompts) with read-only tools, `▶ Run Now`, and expandable run history.
- **🤝 Dual-Model Planner + Executor Pairing**: Choose a dedicated `Planner` model in Brainstorm when `📋 Plan` is enabled, then execute the approved plan on your active Executor model with **`▶ Proceed`**.
- **🗜 Live Context Usage Meter & Compact Now**: Real-time token estimate vs. `num_ctx` (`~1.2k / 64k · 2%`, color-coded Green/Amber/Red) plus one-click **`🗜 Compact`** to summarize older turns cleanly.
- **🔍 1-Click Local MCP Auto-Detect**: Import existing MCP server configs directly from **Antigravity**, **Claude Desktop**, **Cursor**, and **Windsurf** into `MCPView` or `MCPManagerDialog`.
- **📝 Rich Markdown Transcript & `Ctrl+F` Search**: Styled headings, bold/italic, inline & fenced code blocks, quotes, and lists in Brainstorm, paired with an inline `Ctrl+F` / `🔍` search bar (`↑`/`↓`, match counter, `Esc` to close).

### 🧠 Brainstorm Agentic Studio & Local Antigravity (v1.6.0)
- **Terminal Runner & Safety Policies**: Execute shell commands inside the active project via `run_command` with configurable policies (`Ask`, `Auto RO`, `Auto All`), catastrophic-command blocking, and thread-safe GUI approval prompts.
- **Plan Mode (`📋 Plan`) & Inspector/Diff Drawer (`◨ Panel`)**: Restrict tools to read-only research, auto-parse step checklists into a collapsible right-hand **Inspector** drawer (`Plan`, `Diffs`, `Artifacts`) with one-click **`▶ Proceed / Execute Plan`** and per-diff **`↩ Undo`**.
- **Skills, Personas (`🎭 Skills`) & Project Rules**: Choose constructive, model-agnostic personas, toggle reusable Markdown skills, and auto-load `AGENTS.md`, `CLAUDE.md`, or `.cursorrules` from the active repo.
- **Git Status Badges & Local Researcher Subagents**: Live `M`, `A`, `D`, `?` status badges in the `Files` tab, plus `run_subagent` for isolated read-only codebase research.
- **External `/mcp` Gateway Endpoint**: Expose Ollama GUI's self-management and connected MCP tools over authenticated `POST /mcp` (JSON-RPC 2.0) on the built-in API Gateway.
- **Hands-Free Voice & Barge-In**: Local CPU **Silero VAD v6** + Faster-Whisper STT + **Kokoro TTS** streaming with automatic **Voice Barge-In** (`turn_id` guarded), global hotkey, and tunable VAD/Pause controls.
- **Workspace File Tools + Undo**: Let models list, search, read, create, and edit files inside the active project with strict path-traversal protection and one-click **`↩ Undo`**.
- **Web Search & Fetch**: Zero-dependency DuckDuckGo HTML search and clean webpage text extraction.
- **🔌 MCP Server Manager**: Built-in STDIO & HTTP Model Context Protocol client host with presets, JSON import, and live server/tool toggles.
- **Ollama GUI Self-Management & Dual-Model Handoff**: Models can inspect GPU VRAM, load/unload models, tune settings, apply workspace profiles, or delegate sub-tasks to another local model (`delegate_to_model`).
- **Screen Vision (`📷 Screen`) & Engineering Specs (`📋 Spec`)**: Attach a scaled screen snapshot to your next turn for vision-capable models, or distill threads into `docs/<slug>_spec.md`.
- **Audio Chimes (`🔔`), Project Memory (`🧠 Mem`) & Auto-Compaction**: Subtle earcons for speech lock-on, barge-in, and tool calls; persistent per-project `BRAINSTORM_MEMORY.md`; and automatic older-turn compaction when approaching `num_ctx`.

### ⚖️ Side-by-Side A/B Model & Effort Benchmark
- Compare two models, custom variants, or reasoning effort levels on the same prompt in **Benchmark**.
- Runs **Model A** then **Model B** sequentially (eliminating VRAM contention) and displays live streaming output alongside **TTFT** (time to first token), generation speed (`tok/s`), and token counts.

### 🌐 API Gateway & Remote / VM Access
- **Built-In Authenticated Reverse Proxy**: Safely expose your local Ollama instance to Virtual Machines or LAN devices without restarting Ollama or setting `OLLAMA_HOST`.
- **Bearer API Key Authentication**: Automatically generates persistent `ogui_...` keys validated via `Authorization: Bearer <key>` or `X-API-Key` (with one-click copy, mask/reveal, and key rotation).
- **VM Adapter Detection & Snippets**: Detects your host LAN / VM adapter IPv4 addresses and provides ready-to-paste configs for **OpenAI Python SDK (`/v1`)**, **cURL**, **Continue / Cline**, plus **Windows Firewall** & **SSH tunnel** commands.
- **Live Request Log & Instant Kill Switch**: Monitor incoming VM/LAN requests in real time (`HTTP status`, path, latency) and shut off access with one click.

### 📊 Real-Time Memory, VRAM & Running Monitor
- Live background polling via Ollama's `/api/ps`.
- Shows each running model with its family avatar, nickname, allocated context window, VRAM usage, and processor allocation (% GPU / % CPU).
- Optional NVIDIA GPU VRAM telemetry via `nvidia-smi` when available on the host.
- One-click **`⏹ Stop`** or **`⏹ Stop All`** to free up VRAM on demand.

### 📦 Local Model Library, Inspector & Adaptive Themes
- Search and filter across installed models by full name or nickname.
- Rich metadata badges: Parameter Size (`27B`, `9B`), Quantization (`Q4_K_M`), Max Architecture Context (`262k max ctx`), and Capabilities (`Tools`, `Vision`, `Thinking`).
- Pull new models from [ollama.com](https://ollama.com/) with real-time byte progress tracking.
- Inspect full Modelfiles, system prompts, templates, and license terms, or clone/duplicate models with custom tags.
- **Adaptive Themes & Multi-Monitor Support**: Switch between **Dark**, **Light**, and **System** appearance modes in Settings, with monitor-aware window centering and tooltip placement across multi-display setups.

<p align="center">
  <img src="docs/screenshots/05_model_details.png" alt="Model Detail and Context Inspection" width="850" />
</p>

---

## Installation

### Option 1: Windows Installer (Recommended for Windows)
1. Download `OllamaGUI-Setup-1.1.0.exe` from the [Releases](https://github.com/fhuezo/ollama_gui/releases) page (or build it yourself using [Building the Windows Installer](#building-the-windows-installer)).
2. Run the installer — supports per-user or system-wide install with Start Menu and optional Desktop shortcuts.
3. Ensure [Ollama](https://ollama.com/) is installed and running (`http://localhost:11434`).

### Option 2: Cross-Platform Python Package (`pipx` / `uv` / `pip`)
Requires **Python 3.10+** and **Ollama**:
```bash
# Install directly from GitHub into an isolated environment
pipx install git+https://github.com/fhuezo/ollama_gui.git
# or with uv
uv tool install git+https://github.com/fhuezo/ollama_gui.git

# Launch from anywhere
ollama-gui
```

### Option 3: From Source

#### Prerequisites
- **Python 3.10+**
- **Ollama** installed and running (`ollama serve` or Ollama background service)
- On Linux, ensure Tkinter is installed (`sudo apt install python3-tk` on Debian/Ubuntu)

#### Windows
```powershell
# Clone the repository
git clone https://github.com/fhuezo/ollama_gui.git
cd ollama_gui

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### macOS / Linux
```bash
# Clone the repository
git clone https://github.com/fhuezo/ollama_gui.git
cd ollama_gui

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Launching the Application

**Option 1: Desktop Shortcut (Windows)**
- Double-click **`Run Ollama GUI.lnk`** in the project root.

**Option 2: Batch Script (Windows)**
- Run **`run_ollama_gui.bat`**.

**Option 3: Terminal (Cross-Platform)**
```bash
python -m ollama_gui.app
```

> [!NOTE]
> Make sure the Ollama server is running (`http://localhost:11434`) before launching. The GUI will automatically detect the server and display a green `● Online` badge.

---

## Configuration Reference

Configuration is stored in `~/.ollama_gui/config.json`. You can edit settings inside the app via the **Settings** view or directly in JSON:

```json
{
  "server_url": "http://localhost:11434",
  "theme": "dark",
  "refresh_interval": 5,
  "connect_timeout": 5,
  "read_timeout": 30,
  "window_width": 1100,
  "window_height": 700,
  "model_nicknames": {
    "hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S": "Work Horse",
    "hf.co/Ruler97/Godoter-27B-GGUF:q4_k_m": "Godot Expert"
  },
  "model_context_windows": {
    "hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S": 65536,
    "hf.co/Ruler97/Godoter-27B-GGUF:q4_k_m": 32768
  },
  "model_configs": {},
  "profiles": {},
  "startup_profile": "",
  "proxy_host": "0.0.0.0",
  "proxy_port": 11435,
  "proxy_require_auth": true,
  "proxy_api_key": "",
  "proxy_auto_start": false
}
```

| Key | Type | Default | Description |
|---|---|---|---|
| `server_url` | `string` | `"http://localhost:11434"` | Ollama REST API base URL |
| `theme` | `string` | `"dark"` | UI appearance: `"dark"`, `"light"`, or `"system"` |
| `refresh_interval` | `int` | `5` | Background status polling frequency in seconds |
| `connect_timeout` | `int` | `5` | HTTP connection timeout in seconds |
| `read_timeout` | `int` | `30` | HTTP read timeout in seconds |
| `model_nicknames` | `object` | `{}` | Map of full model tags to persistent nicknames |
| `model_context_windows` | `object` | `{}` | Map of model tags to default `num_ctx` tokens |
| `model_configs` | `object` | `{}` | Map of model tags to saved sampling, `keep_alive`, `think` effort, and prompt defaults |
| `profiles` | `object` | `{}` | Named workspace profiles defining multi-model preload stacks |
| `startup_profile` | `string` | `""` | Optional workspace profile name to preload on startup |
| `proxy_host` | `string` | `"0.0.0.0"` | Bind interface IP for the built-in API Gateway |
| `proxy_port` | `int` | `11435` | Listen port for the built-in API Gateway |
| `proxy_require_auth` | `bool` | `true` | Require `Bearer` / `X-API-Key` authentication on proxy requests |
| `proxy_api_key` | `string` | `""` | Auto-generated persistent API key (`ogui_...`) |
| `proxy_auto_start` | `bool` | `false` | Automatically start the API Gateway on app launch |

---

## 🤖 For AI Coding Agents

If you are an AI assistant (Cursor, Windsurf, Claude Code, Copilot Workspace, Antigravity, Aider, Devin, etc.) working on this repository:

- **Read [AGENTS.md](AGENTS.md)**: Contains critical thread-safety rules, data models, Ollama API details, and step-by-step implementation recipes.
- **Read [ARCHITECTURE.md](ARCHITECTURE.md)**: Contains detailed sequence diagrams, concurrency models, and design system tokens.
- **Never make blocking network calls on the main thread**: Always use `run_in_thread()`.
- **Never mutate UI widgets from worker threads**: Always use `widget.after(0, ...)`.
- **Non-blocking smoke testing**: Run `python -c "from ollama_gui.app import OllamaGUI; app = OllamaGUI(); app.update(); app.destroy()"` to verify UI instantiation without hanging your session.

---

## Architecture & Tech Stack

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams and system flows.

```
ollama_gui/
├── app.py                   # Main CTk shell, window configuration, taskbar AppUserModelID
├── assets/                  # App icons (app_icon.ico, app_icon.png, app_icon_32.png, app_icon_64.png)
├── models/
│   └── data_models.py       # Dataclasses: LocalModel, ModelDetails, ServerStatus, ChatMessage, etc.
├── services/
│   ├── api_proxy.py         # Built-in authenticated reverse proxy for VM / remote access
│   ├── ollama_client.py     # Low-level REST API client wrapping Ollama HTTP endpoints
│   ├── model_manager.py     # Business logic: CRUD, preloading, variants, metadata enrichment
│   └── status_monitor.py    # Background threaded health and memory monitor
├── utils/
│   ├── config.py            # Local JSON settings, nicknames, model configs & profile persistence
│   ├── formatting.py        # Byte, KV-cache/VRAM estimation, and time formatting helpers
│   ├── hardware.py          # Optional local NVIDIA GPU telemetry via nvidia-smi
│   ├── theme.py             # Adaptive Dark/Light palette & multi-monitor centering helpers
│   └── threading_utils.py   # Background thread runner with main-thread UI marshaling
├── views/
│   ├── dashboard_view.py    # Overview metric cards, profiles & quick actions
│   ├── models_view.py       # Model list, filter, variant creation, launch & nicknames
│   ├── model_detail_view.py # Model inspection, per-model config/effort tab, license & modelfile
│   ├── running_view.py      # Unified live memory table with active context allocations
│   ├── chat_view.py         # Multi-turn chat playground with thinking traces, abort & analytics
│   ├── benchmark_view.py    # Sequential side-by-side A/B model & effort benchmark
│   ├── remote_view.py       # Authenticated API Gateway, VM snippets & live request log
│   ├── pull_dialog.py       # Model pull modal with byte-level progress bar
│   ├── settings_view.py     # Server endpoint, polling, startup profile, and appearance controls
│   └── components/          # Reusable widgets & modals (ModelCard, LaunchDialog, CreateModelDialog,
│                            # CloneDialog, ProfileDialog, VSCodeDialog, NicknameDialog, ToolTip, etc.)
├── packaging/
│   ├── ollama_gui.spec      # PyInstaller --onedir build specification
│   └── ollama_gui.iss       # Inno Setup 6 Windows installer script
└── scripts/
    └── build_windows.ps1    # Builds PyInstaller bundle + Windows installer .exe
```

- **Frontend**: [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) with adaptive Dark, Light, and System themes.
- **Image Processing**: [Pillow](https://python-pillow.org/) for multi-resolution `.ico` and `.png` asset management.
- **Networking**: `requests` for REST calls with streaming line parsing.
- **Threading**: Background workers marshal updates to Tkinter's main thread via `widget.after(0, ...)`.

---

## Development & Testing

### Running Tests
Unit and integration tests can be executed via `pytest` or Python's built-in `unittest`:

```bash
# Run test suite with pytest
pytest tests/ -v

# Or with Python built-in unittest
python -m unittest discover -s tests -v

# Run non-blocking headless smoke test
python -c "from ollama_gui.app import OllamaGUI; app = OllamaGUI(); app.update(); app.destroy()"

# Regenerate documentation screenshots
python scripts/capture_docs_screenshots.py
```

### Code Quality
```bash
# Type checking
mypy ollama_gui/

# Linting
ruff check ollama_gui/
```

### Building the Windows Installer
Requires PyInstaller (`pip install -e ".[build]"`) and [Inno Setup 6](https://jrsoftware.org/isinfo.php):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```
Outputs a standalone bundle in `dist/OllamaGUI/` and a setup executable in `dist/installer/OllamaGUI-Setup-<version>.exe`.

---

## Contributing

Contributions, bug reports, and feature suggestions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) for full development guidelines, branch naming, and pull request workflows.

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/amazing-feature`).
3. Commit your changes (`git commit -m 'feat: add amazing feature'`).
4. Push to the branch (`git push origin feature/amazing-feature`).
5. Open a Pull Request.

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.
