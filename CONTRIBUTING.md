# Contributing to Ollama GUI

Thank you for your interest in contributing to **Ollama GUI**! Whether you are reporting a bug, proposing a feature, or writing code, we welcome your contributions.

Please review this guide before opening an issue or pull request.

---

## 1. Development Setup

### Prerequisites
- **Python 3.10+** (Python 3.11 or 3.12 recommended)
- **Git**
- **Ollama** installed and running locally on `http://localhost:11434`

### Installation Steps

1. **Fork and clone the repository**:
   ```bash
   git clone https://github.com/fhuezo/ollama_gui.git
   cd ollama_gui
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -e ".[dev]"
   # or install runtime + dev packages separately
   pip install -r requirements.txt
   pip install pytest mypy ruff
   ```

4. **Verify the installation**:
   ```bash
   # Run tests
   pytest tests/ -v

   # Run application in development mode
   python -m ollama_gui.app
   ```

---

## 2. Project Architecture & Standards

Before modifying code, please review:
- [ARCHITECTURE.md](ARCHITECTURE.md) for data flow, sequence diagrams, and threading mechanics.
- [AGENTS.md](AGENTS.md) for non-negotiable coding rules, data model schemas, and thread safety contracts.

### Core Rules

1. **Thread Safety (Critical)**:
   - Tkinter widgets must **never** be updated directly from background threads.
   - Any long-running or network operation (calling `OllamaClient`) must run in a background thread using `run_in_thread()`.
   - Marshall all UI updates back to the main thread via `widget.after(0, callback)`.

2. **Adaptive Theme System**:
   - Always import color tokens from `ollama_gui/utils/theme.py` (`theme.BG`, `theme.CARD_BG`, `theme.BORDER`, `theme.BLUE`, `theme.GREEN`, `theme.RED`, `theme.TEXT`, `theme.TEXT_DIM`, etc.) so both Light and Dark appearance modes stay consistent instead of hardcoding hex colors.
   - Use `theme.get_assets_dir()` for bundled icons and `theme.center_window()` for modal placement across monitors.

3. **Python Typing & Quality**:
   - Use Python 3.10+ type annotations: `from __future__ import annotations`.
   - Prefer dataclasses for domain data transfers (`models/data_models.py`).
   - Run linter and type checks before committing:
     ```bash
     ruff check ollama_gui/
     mypy ollama_gui/
     ```

---

## 3. Testing

All new features, service methods, and bug fixes must include unit tests.

```bash
# Run pytest
pytest tests/ -v

# Or use standard library unittest
python -m unittest discover -s tests -v

# Verify headless application launch without window hang
python -c "from ollama_gui.app import OllamaGUI; app = OllamaGUI(); app.update(); app.destroy()"

# Optionally verify Windows PyInstaller + Inno Setup packaging
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

---

## 4. Git & Pull Request Guidelines

### Branch Naming
- Features: `feature/short-description` (e.g. `feature/export-chat-history`)
- Bug fixes: `fix/short-description` (e.g. `fix/context-window-overflow`)
- Documentation: `docs/short-description` (e.g. `docs/update-readme`)

### Commit Messages
Follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:
- `feat: add model tag search autocomplete`
- `fix: resolve icon centering in sidebar button`
- `docs: clarify VSCode Continue setup steps`
- `refactor: extract unified table component in running view`
- `test: add unit tests for context window persistence`

### Submitting a Pull Request
1. Ensure all tests pass (`pytest tests/ -v`).
2. Verify code formatting and linting.
3. Push your branch to your fork.
4. Open a Pull Request against `main`.
5. Fill out the Pull Request template detailing what changed, why, and how you verified it.

---

## 5. Reporting Issues

- **Bug Reports**: Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) template. Include your OS version, Python version, Ollama version, and logs.
- **Feature Requests**: Use the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) template. Describe the use case and how it improves local LLM workflows.
