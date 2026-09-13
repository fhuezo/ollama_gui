# Ollama GUI

<p align="center">
  <img src="ollama_gui/assets/app_icon_64.png" alt="Ollama GUI Logo" width="96" height="96" />
</p>

<p align="center">
  <b>A sleek, developer-oriented desktop studio for local Ollama models.</b><br>
  Preload weights for VSCode, control context windows, assign persistent nicknames, track VRAM usage, and test completions without terminal friction.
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
  - [🏷️ Persistent Model Nicknames](#️-persistent-model-nicknames)
  - [⚡ VSCode & Continue.dev Integration Helper](#-vscode--continuedev-integration-helper)
  - [💬 Interactive Test Chat with Token Metrics](#-interactive-test-chat-with-token-metrics)
  - [📊 Real-Time Memory & Running Monitor](#-real-time-memory--running-monitor)
  - [📦 Local Model Library & Pulling](#-local-model-library--pulling)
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
- **Unfriendly model tags**: Cryptic GGUF quantization strings make selecting models in IDEs confusing.

**Ollama GUI** solves these problems with a clean, dark-mode desktop interface tailored for developers and AI-assisted workflows.

---

## Key Features

### 🚀 Launch & Warm Preloading for VSCode
- **Instant Readiness**: Click **`▶ Launch`** on any model card to prime weights into VRAM before opening your editor.
- **Configurable Keep-Alive**: Choose how long the model stays loaded (e.g., *1 hour*, *4 hours*, or *Indefinite / Always Loaded* for all-day coding sessions).
- **Two Launch Modes**:
  - **`⚡ Load for VSCode`**: Preloads the model into memory silently in the background with zero initial tokens generated.
  - **`💬 Launch & Chat`**: Preloads the model and immediately navigates to the interactive Chat tab.

<p align="center">
  <img src="docs/screenshots/06_launch_dialog.png" alt="Context Window & Keep-Alive Launch Modal" width="460" />
</p>

### 🎛️ Context Window (`num_ctx`) Control & Live Monitoring
- **Choose Your Context**: Configure the exact context window (e.g., `2,048`, `4,096`, `8,192`, `16,384`, `32,768`, `65,536`, `131,072`, or custom) when launching.
- **Persistent Defaults**: Save preferred context window defaults per model in your local config.
- **Real-Time Context Visibility**:
  - **Bottom Status Bar**: Permanently displays the active model and context window (`⚡ Active: Work Horse (64k ctx)`) from **every screen**.
  - **Running Models View**: Displays active allocated tokens (`⚡ 65,536 tokens (64k)`) alongside architecture capacity (`25% of 256k architecture capacity`).
  - **Model Cards**: Running models display an active green status pill with token counts.
  - **Chat View**: Top badge shows active memory allocation, and completed generations display token usage statistics.

<p align="center">
  <img src="docs/screenshots/03_running_monitor.png" alt="Running Models and Context Window Monitor" width="850" />
</p>

### 🏷️ Persistent Model Nicknames
- Give complex GGUF and HuggingFace tags clean, human-friendly names (e.g., turn `hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S` into **`Work Horse`**).
- Click the inline **`✎`** button on any card or header to edit nicknames at any time.
- Saved permanently in `~/.ollama_gui/config.json`.
- Nicknames appear across the Dashboard, Model list, Running view, and Chat dropdowns, and are fully searchable in the filter bar.

<p align="center">
  <img src="docs/screenshots/02_models_library.png" alt="Local Model Library with Nicknames and Architecture Badges" width="850" />
</p>

### ⚡ VSCode & Continue.dev Integration Helper
- Open **`⚡ VSCode Config`** on any model to view and copy ready-to-use JSON snippets for:
  - **Continue** (`~/.continue/config.json`)
  - **Cline / Roo Code / OpenAI-compatible local endpoints**
- Automatically includes your custom nickname, model tag, server URL, and configured context length.

<p align="center">
  <img src="docs/screenshots/07_vscode_dialog.png" alt="VSCode / Continue Integration Dialog" width="460" />
</p>

### 💬 Interactive Test Chat with Token Metrics
- Lightweight developer testing sandbox to verify coding capabilities before deploying in your IDE.
- Adjust **Temperature**, **Max Output Tokens (`num_predict`)**, and **Context Window (`num_ctx`)**.
- Built-in presets: *Default*, *Coding*, *Reasoning*, and *Creative Writing*.
- Expandable system prompt configuration.
- Real-time token speed (`tok/s`) and context consumption analytics.

<p align="center">
  <img src="docs/screenshots/04_chat_playground.png" alt="Interactive Test Chat with Token Speed Metrics" width="850" />
</p>

### 📊 Real-Time Memory & Running Monitor
- Live background polling via Ollama's `/api/ps`.
- Shows each running model with its family avatar, nickname, allocated context window, VRAM usage, and processor allocation (% GPU / % CPU).
- One-click **`⏹ Stop`** or **`⏹ Stop All`** to free up VRAM on demand.

### 📦 Local Model Library & Metadata Inspector
- Search and filter across installed models by full name or nickname.
- Rich metadata badges: Parameter Size (`27B`, `9B`), Quantization (`Q4_K_M`), Max Architecture Context (`262k max ctx`), and Capabilities (`Tools`, `Vision`, `Thinking`).
- Pull new models from [ollama.com](https://ollama.com/) with real-time byte progress tracking.
- Inspect full Modelfiles, system prompts, templates, and license terms.
- Clone / duplicate models with custom tags.

<p align="center">
  <img src="docs/screenshots/05_model_details.png" alt="Model Detail and Context Inspection" width="850" />
</p>

---

## Installation

### Prerequisites
- **Python 3.10+**
- **Ollama** installed and running (`ollama serve` or Ollama background service)

### Windows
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

### macOS / Linux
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
  }
}
```

| Key | Type | Default | Description |
|---|---|---|---|
| `server_url` | `string` | `"http://localhost:11434"` | Ollama REST API base URL |
| `theme` | `string` | `"dark"` | UI appearance: `"dark"`, `"light"`, or `"system"` |
| `refresh_interval` | `int` | `5` | Background status polling frequency in seconds |
| `connect_timeout` | `int` | `5` | HTTP connection timeout in seconds |
| `model_nicknames` | `object` | `{}` | Map of full model tags to persistent nicknames |
| `model_context_windows` | `object` | `{}` | Map of model tags to default `num_ctx` tokens |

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
├── assets/                  # App icons (app_icon.ico, app_icon.png, app_icon_64.png)
├── models/
│   └── data_models.py       # Dataclasses: LocalModel, ModelDetails, ServerStatus, PullProgress
├── services/
│   ├── ollama_client.py     # Low-level REST API client wrapping Ollama HTTP endpoints
│   ├── model_manager.py     # Business logic: CRUD, preloading, metadata enrichment
│   └── status_monitor.py    # Background threaded health and memory monitor
├── utils/
│   ├── config.py            # Local JSON settings & nickname persistence
│   ├── formatting.py        # Byte and relative time formatting helpers
│   └── threading_utils.py   # Background thread runner with main-thread UI marshaling
└── views/
    ├── app.py               # Main CTk shell, window configuration, taskbar AppUserModelID
    ├── dashboard_view.py    # Overview metric cards & quick actions
    ├── models_view.py       # Model list, filter, launch, and nickname management
    ├── model_detail_view.py # Full model metadata, VSCode & context tab, license, modelfile
    ├── running_view.py      # Unified live memory table with active context allocations
    ├── chat_view.py         # Testing playground with live context & token analytics
    ├── settings_view.py     # Server endpoint, polling, and appearance controls
    └── components/          # Reusable widgets (ModelCard, LaunchDialog, NicknameDialog, etc.)
```

- **Frontend**: [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) for dark-mode desktop styling.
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
