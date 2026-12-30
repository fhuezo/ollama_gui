# Local Antigravity (`v1.6.0`) — Architecture & Handoff Plan

> **Goal:** Evolve **Ollama GUI `v1.5.0`** into a **model-agnostic "Local Antigravity"** desktop studio (works cleanly with **Muse-Glimmer-1.5**, **Qwen4 35B-A3B**, future **Qwen4 27B**, etc.) without relying on model-specific quirks or harsh prompting.
> Any new session or subscription can read this doc + `AGENTS.md` and resume from the next unchecked item.

---

## 1. Baseline

- **Starting point:** `v1.5.0` (`fc86462` on `origin/main`) — 72/72 tests passing, `ruff` clean, zero extra pip deps.
- Already shipped: Silero VAD v6 + Barge-In, Kokoro CPU TTS, Audio Chimes, Workspace File Tools + Undo, DuckDuckGo Web Search/Fetch, `🔌 MCP` Client & Sidebar View, Ollama GUI Self-Management Tools, Screen Vision, Project Memory (`BRAINSTORM_MEMORY.md`), Auto-Compaction, `delegate_to_model`.

---

## 2. Wave 1 — Core Services (Parallel, Zero File Overlap)

### 2.1 `ollama_gui/services/terminal_runner.py` *(Subagent 1)*
- `CommandResult(ok, exit_code, stdout, stderr, duration_sec, timed_out, aborted, category)`
- `classify_command(command: str) -> str`: `"blocked"` | `"read_only"` | `"mutating"`
  - Blocks catastrophic patterns (`rm -rf /`, `format-volume`, `rd /s /q c:\`, `del /s /q c:\`, `shutdown`, `restart-computer`).
  - Recognizes safe read-only / verification commands (`git status`, `git diff`, `git log`, `pytest`, `unittest`, `ruff`, `dir`, `ls`, `get-childitem`, `select-string`, `rg`, `findstr`, `where`, `python --version`, `node --version`, `cargo check`, `npm test`).
- `TerminalRunner(policy: str = "auto_readonly", approval_cb: Callable[[str, str], bool] | None = None)`:
  - Policies: `"ask"`, `"auto_readonly"`, `"auto_all"`.
  - `run(command, cwd, timeout_sec=60, stop_event=None, max_chars=12000) -> CommandResult`.
  - Runs via PowerShell (`CREATE_NO_WINDOW`) on Windows or `sh -c` on POSIX; honors timeout and `stop_event` termination.
- `compute_unified_diff(old_text: str, new_text: str, path_label: str) -> str`
- `get_git_status_map(project_root: str) -> dict[str, str]` (short 3s timeout, `{rel_posix_path: status_code}`).

### 2.2 `ollama_gui/services/skills_manager.py` *(Subagent 2)*
- `PERSONA_PRESETS: dict[str, str]` (5 constructive, model-agnostic personas: `"Collaborative Partner"`, `"Senior Engineer"`, `"Code Reviewer"`, `"Teacher / Explainer"`, `"Concise Voice"`).
- `STARTER_SKILLS: dict[str, str]` (`"godot-gdscript"`, `"python-architect"`, `"code-reviewer"`, `"game-designer"`).
- `SkillInfo(name, description, path, scope, content)` (`"global"` | `"project"`).
- `SkillsManager(global_dir: Path | None = None)`:
  - Default `Path.home() / ".ollama_gui" / "skills"`.
  - `ensure_starter_skills()`, `list_skills(project_path="")`, `save_skill(name, content, project_path="")`, `delete_skill(path)`, `load_project_rules(project_path, max_chars=8000)`, `build_system_prompt_extras(project_path, active_skill_names, persona_name)`.

### 2.3 `ollama_gui/services/plan_tracker.py` & `ollama_gui/services/api_proxy.py` *(Subagent 3)*
- `plan_tracker.py`:
  - `PlanStep(title: str, status: str = "pending")`
  - `PlanState(goal: str = "", steps: list[PlanStep], raw_markdown: str = "", approved: bool = False)`
  - `parse_plan_from_markdown(text: str) -> list[PlanStep]`
  - `format_plan_markdown(plan: PlanState) -> str`
  - `build_plan_mode_instruction() -> str`
- `api_proxy.py`:
  - Optional `mcp_tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None` on `APIProxyServer` + `set_mcp_handler(handler)`.
  - Authenticated `POST /mcp` JSON-RPC 2.0 endpoint supporting `initialize`, `notifications/initialized`, `tools/list`, and `tools/call` (100% backward-compatible with `/api/*` forwarding).

---

## 3. Wave 2 — Tools, UI Components & Integration

### 3.1 Tools & Components *(Subagent 4)*
- `brainstorm_tools.py`:
  - `ToolResult.diff: str = ""` (unified diff populated on `create_file` / `edit_file`).
  - Optional `terminal_runner` & `stop_event_getter` on `BrainstormToolRegistry`.
  - New tools: `run_command(command, timeout_sec=60)`, `run_subagent(role, task, model="")` (clean isolated read-only researcher loop, max 4 steps).
  - `plan_mode: bool = False` on `get_ollama_tools(...)` omitting mutating tools when `True`.
- `ollama_gui/views/components/skills_dialog.py`: `SkillsManagerDialog(ctk.CTkToplevel)`.
- `ollama_gui/views/components/artifact_drawer.py`: Collapsible right-hand `ArtifactDrawer(ctk.CTkFrame)` with `Plan`, `Diffs`, and `Artifacts` tabs.

### 3.2 Brainstorm & App Wiring *(Subagent 5)*
- `config.py`: `brainstorm_persona`, `brainstorm_active_skills`, `brainstorm_cmd_policy`, `brainstorm_plan_mode`.
- `app.py`: Wire `self.api_proxy.set_mcp_handler(...)` exposing Ollama GUI self-management tools over `POST /mcp`.
- `brainstorm_view.py`: Wire `SkillsManager`, `TerminalRunner` (thread-safe approval modal), `PlanState`, `ArtifactDrawer`, Git status badges in `Files` tab, `📋 Plan` switch, `🎭 Skills` button, `Cmd` policy menu, `◨ Panel` button.
- Version bump `1.6.0` + `README.md` update.

---

## 4. Live Progress Checklist

### Wave 1
- [x] `ollama_gui/services/terminal_runner.py` + `tests/test_terminal_runner.py` *(Subagent 1)*
- [x] `ollama_gui/services/skills_manager.py` + `tests/test_skills_manager.py` *(Subagent 2)*
- [x] `ollama_gui/services/plan_tracker.py` + `api_proxy.py` `/mcp` + `tests/test_plan_and_gateway_mcp.py` *(Subagent 3)*

### Wave 2A
- [x] `brainstorm_tools.py` (`diff`, `run_command`, `run_subagent`, `plan_mode`) + tests *(Subagent 4)*
- [x] `ollama_gui/views/components/skills_dialog.py` *(Subagent 4)*
- [x] `ollama_gui/views/components/artifact_drawer.py` *(Subagent 4)*

### Wave 2B & Release `v1.6.0`
- [x] `config.py`, `app.py` (`/mcp`), `brainstorm_view.py` wiring + `v1.6.0` bump + `README.md` *(Subagent 5)*
- [x] Full `unittest discover -s tests -v`, `uvx ruff check ollama_gui/ tests/`, isolated GUI smoke test
- [x] Build `dist/installer/OllamaGUI-Setup-1.6.0.exe` (82.03 MB), commit, and push to `origin/main`

---

## 5. Verification Commands (PowerShell 5.1)

```powershell
& "G:\DevProjects\ollama_gui\venv\Scripts\python.exe" -m unittest discover -s tests -v
uvx ruff check ollama_gui/ tests/
& "G:\DevProjects\ollama_gui\venv\Scripts\python.exe" -m ollama_gui.app
```
