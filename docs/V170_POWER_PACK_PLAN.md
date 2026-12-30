# Ollama GUI `v1.7.0` Power-Pack — Plan & Handoff

> **Scope:** Ship items **#2 Scheduled Local Automations**, **#4 Dual-Model Planner/Executor + Live Context Meter & Compact Now**, **#5 1-Click Local MCP Auto-Detect**, and **#6 Rich Markdown Transcript + `Ctrl+F` Search** — zero new pip dependencies, built with parallel **Gemini Hydrogen (Medium)** subagents.

## Baseline
- Starting point: `v1.6.0` (`34e01c5` on `origin/main`), **105/105 tests**, `ruff` clean.

## Wave 1 (Parallel, Zero File Overlap)

### Subagent 1 — Scheduled Local Automations
- `ollama_gui/services/automation_runner.py`
  - `AutomationJob`, `AutomationRunRecord`, `AUTOMATION_TEMPLATES`, `compute_next_run(job, now_utc=None)`
  - `AutomationRunner(client_getter, app=None, store_path=None)`: persistent `~/.ollama_gui/automations.json`, CRUD, `start()`/`stop()` scheduler thread (15s poll, skips if offline), `run_job_now(job_id, on_complete=None)` with bounded 6-step tool loop (`BrainstormToolRegistry` + `TerminalRunner("auto_readonly")`).
- `ollama_gui/views/automations_view.py`
  - `AutomationsView(ctk.CTkFrame)`: templates, collapsible `+ New Automation` form, scrollable cards with status pill, enable switch, `▶ Run Now`, `📄 Output` history toggle, `🗑 Delete`, `refresh()`.
- `tests/test_automations.py`

### Subagent 2 — 1-Click Local MCP Auto-Detect
- `ollama_gui/services/mcp_manager.py`: add `discover_local_mcp_configs(extra_sources=None)` scanning Antigravity, Claude Desktop, Cursor, and Windsurf configs.
- `ollama_gui/views/components/mcp_dialog.py`: add `_AutoDetectMCPDialog` + `🔍 Auto-Detect` button.
- `ollama_gui/views/mcp_view.py`: add `🔍 Auto-Detect` button in toolbar.
- `tests/test_mcp_manager.py`: add discovery tests using `extra_sources`.

### Subagent 3 — Rich Markdown Transcript + Search
- `ollama_gui/views/components/markdown_transcript.py`: `MarkdownTranscriptHelper` (`apply_theme_tags`, `insert_markdown`, `search_all`, `highlight_current`, `clear_search`).
- `tests/test_markdown_transcript.py`

## Wave 2 — Integration & Release (`v1.7.0`)
- `ollama_gui/utils/config.py`: add `"brainstorm_planner_model": ""`.
- `ollama_gui/views/components/sidebar.py`: add `("⏰", "Automations")` right after `("🔌", "MCP")`.
- `ollama_gui/app.py`: instantiate `self.automation_runner`, register `AutomationsView`, start/stop scheduler cleanly.
- `ollama_gui/views/brainstorm_view.py`: Planner model selector, Live Context Meter + `🗜 Compact` button, `MarkdownTranscriptHelper` rendering, inline `Ctrl+F` search bar.
- Version bump `1.7.0`, `README.md` update, full test/lint/smoke verification, `OllamaGUI-Setup-1.7.0.exe`, commit & push.

## Checklist
### Wave 1
- [x] `automation_runner.py` + `automations_view.py` + `tests/test_automations.py` *(Subagent 1)*
- [x] `discover_local_mcp_configs` + `_AutoDetectMCPDialog` + `MCPView`/`MCPManagerDialog` button *(Subagent 2)*
- [x] `markdown_transcript.py` + `tests/test_markdown_transcript.py` *(Subagent 3)*

### Wave 2 & Release
- [x] Integration (`config.py`, `sidebar.py`, `app.py`, `brainstorm_view.py`, `v1.7.0`, `README.md`) *(Subagent 4)*
- [x] Full `unittest`, `ruff`, and isolated GUI smoke test
- [x] Build `dist/installer/OllamaGUI-Setup-1.7.0.exe` (82.06 MB), commit, and push to `origin/main`
