# Brainstorm Agentic Studio — Implementation & Handoff Plan

> **Purpose:** Self-contained architecture spec, interface contracts, and live checklist for turning **Ollama GUI → 🧠 Brainstorm** into a full local agentic voice studio (workspace file tools, web search/fetch, MCP client host, self-managing Ollama GUI MCP, screen vision, and one-click spec doc generation).
> Any new session or subscription can read this file + `AGENTS.md` and resume cleanly from the next unchecked item.

---

## 1. Current Baseline

- **Repo:** `G:\DevProjects\ollama_gui` (`main` at `60351c3`, version `1.4.4`, plus uncommitted local barge-in changes ready to test from source)
- **Voice pipeline already working:**
  - `ollama_gui/services/voice_engine.py`: Silero VAD v6 streaming (`SileroStreamVAD`, `check_barge_in`), `normalize_audio_for_stt`, Kokoro CPU TTS streaming, rotating log at `~/.ollama_gui/brainstorm.log`.
  - `ollama_gui/views/brainstorm_view.py`: Codex-style navigator (`Projects` + `Files` tabs), persistent threads (`BrainstormStore`), Hands-Free Auto-VAD, Automatic Voice Barge-In (`turn_id` guarded), `Barge-In` toggle & `Pause` selector.
  - `ollama_gui/utils/config.py`: `brainstorm_vad_prob`, `brainstorm_silence_sec`, `brainstorm_barge_in`, `brainstorm_hands_free` defaults.
- **Target verification before this work:** 40/40 tests passing, `uvx ruff check ollama_gui/ tests/` clean.

---

## 2. Exact Module & Interface Contracts

### 2.1 `ollama_gui/services/ollama_client.py`
Extend `OllamaClient.chat(...)` while remaining **100% backward-compatible** with existing callers and the 4-arg callback `(content, thinking, done, meta)`:
- Change `messages` annotation from `list[dict[str, str]]` to `list[dict[str, Any]]`.
- Add optional keyword parameter: `tools: list[dict[str, Any]] | None = None`.
- When `tools` is non-empty, include `"tools": tools` in the `/api/chat` JSON payload.
- While streaming lines, accumulate `msg.get("tool_calls")` (list of dicts) if present.
- Include `"tool_calls": tool_calls` in the returned dictionary:
  ```python
  {
      "content": full_content,
      "thinking": full_thinking,
      "tool_calls": tool_calls,
      "meta": last_meta,
      "aborted": aborted,
  }
  ```

### 2.2 `ollama_gui/services/brainstorm_tools.py`
Zero new pip dependencies (uses stdlib + `requests` + existing project helpers).

- **`ToolResult` dataclass:**
  ```python
  @dataclass
  class ToolResult:
      ok: bool
      summary: str
      output: str
      undo_id: str | None = None
      changed_files: list[str] = field(default_factory=list)
  ```
- **`UndoManager`:**
  - Keeps in-memory snapshots of pre-mutation file bytes (or `None` when a file was newly created) keyed by short `undo_id`.
  - Methods: `record_create(path: Path) -> str`, `record_modify(path: Path, previous_bytes: bytes) -> str`, `undo(undo_id: str) -> tuple[bool, str]`, `latest_undo_id() -> str | None`, `list_undo_ids() -> list[str]`.
- **`BrainstormToolRegistry(project_root_getter, app=None, mcp_manager=None)`:**
  - `project_root_getter: Callable[[], str]` returns the active project directory path (or `""` if General).
  - Strictly validates all file paths via `Path.resolve().relative_to(root.resolve())` to reject path traversal outside the active project.
  - **Workspace File Tools:**
    - `list_project_files(subdir: str = "", pattern: str = "") -> ToolResult`
    - `search_in_files(query: str, glob: str = "") -> ToolResult`
    - `read_file(path: str, start_line: int = 1, end_line: int = 200) -> ToolResult`
    - `create_file(path: str, content: str, overwrite: bool = False) -> ToolResult` (records undo snapshot, sets `changed_files`)
    - `edit_file(path: str, target: str, replacement: str) -> ToolResult` (exact string replacement, records undo snapshot, sets `changed_files`)
  - **Web Tools (zero new deps — `requests` + stdlib `html.parser`):**
    - `web_search(query: str, max_results: int = 5) -> ToolResult` — queries DuckDuckGo HTML endpoint (`https://html.duckduckgo.com/html/`), extracts title/url/snippet pairs, returns clean Markdown.
    - `fetch_webpage(url: str, max_chars: int = 8000) -> ToolResult` — fetches `http(s)` URL, strips `<script>`, `<style>`, `<nav>`, `<footer>`, `<noscript>`, returns clean readable text/Markdown truncated cleanly to `max_chars`.
  - **Ollama GUI Self-Management Tools (exposed when `app is not None`):**
    - `list_ollama_models()`
    - `get_gpu_status()`
    - `load_ollama_model(name: str, num_ctx: int | None = None, keep_alive: str = "1h")`
    - `unload_ollama_model(name: str)`
    - `get_model_settings(name: str)`
    - `update_model_settings(name: str, num_ctx: int | None = None, temperature: float | None = None, top_p: float | None = None, top_k: int | None = None, repeat_penalty: float | None = None, keep_alive: str | None = None, system_prompt: str | None = None)`
    - `list_profiles()`
    - `apply_profile(name: str)`
  - **MCP Management Delegation Tools (exposed when `mcp_manager is not None`):**
    - `list_mcp_servers()`
    - `add_mcp_server(name: str, transport: str, command: str = "", args: list[str] | None = None, url: str = "", env: dict[str, str] | None = None, headers: dict[str, str] | None = None, enabled: bool = True)`
    - `toggle_mcp_server(name: str, enabled: bool)`
  - **Public API:**
    - `undo_manager: UndoManager`
    - `get_ollama_tools(include_files: bool = True, include_web: bool = True, include_self: bool = True, include_mcp: bool = True) -> list[dict[str, Any]]`
    - `execute(name: str, arguments: dict[str, Any] | None = None) -> ToolResult` — dispatches built-in tools and any `mcp__<server>__<tool>` calls via `mcp_manager.call_tool(...)`.

### 2.3 `ollama_gui/services/mcp_manager.py`
Zero new pip dependencies (stdlib JSON-RPC 2.0 over `subprocess.Popen` STDIO and `requests.post` HTTP).

- **Config path:** `~/.ollama_gui/mcp_servers.json` (accepts override `config_path: Path | None = None` for tests).
- **Schema:** Standard `mcpServers` JSON format so Claude Desktop / Cursor / Antigravity configs import in 1 click:
  ```json
  {
    "mcpServers": {
      "filesystem": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "G:/DevProjects"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": true
      }
    }
  }
  ```
- **`MCPServerConfig` dataclass:** `name`, `transport` (`"stdio"` | `"http"`), `command`, `args`, `env`, `url`, `headers`, `enabled`, plus `to_dict()` / `from_dict()`.
- **`MCP_PRESETS` dict:** Ready-to-add templates for `filesystem`, `git`, `fetch`, `playwright`, `context7`, `godot`, `comfyui`.
- **Clients:**
  - `MCPStdioClient(cfg: MCPServerConfig)`: thread-safe `subprocess.Popen` (with line-buffered stdout reader thread + stderr ring buffer), JSON-RPC 2.0 `initialize` -> `notifications/initialized` -> `tools/list` -> `tools/call`, per-request timeout, clean `close()`.
  - `MCPHttpClient(cfg: MCPServerConfig)`: JSON-RPC 2.0 over `requests.post` (handles plain JSON or `text/event-stream` `data:` responses), `initialize` -> `tools/list` -> `tools/call`.
- **`MCPManager(config_path: Path | None = None)`:**
  - `list_servers() -> list[MCPServerConfig]`
  - `add_server(...) -> MCPServerConfig`
  - `remove_server(name: str) -> bool`
  - `toggle_server(name: str, enabled: bool) -> MCPServerConfig | None`
  - `import_from_json(raw_json_or_path: str | Path) -> list[str]` (returns imported server names; supports both `{"mcpServers": {...}}` and flat `{name: {...}}`)
  - `start_server(name: str) -> tuple[bool, str]`
  - `stop_server(name: str) -> None`
  - `discover_tools(name: str) -> list[dict[str, Any]]` (caches discovered tool definitions)
  - `get_server_status(name: str) -> dict[str, Any]` (`connected`, `tool_count`, `last_error`, `stderr_tail`)
  - `get_ollama_tools() -> list[dict[str, Any]]` — namespaces every tool as `mcp__<server>__<tool>` using Ollama's `{"type": "function", "function": {"name", "description", "parameters"}}` schema.
  - `call_tool(qualified_name: str, arguments: dict[str, Any] | None = None) -> tuple[bool, str]`
  - `shutdown_all() -> None`

### 2.4 UI Integration (`ollama_gui/views/components/mcp_dialog.py` & `ollama_gui/views/brainstorm_view.py`)
- **`config.py`:** Add `"brainstorm_tools_enabled": True`.
- **`MCPManagerDialog(ctk.CTkToplevel)`** (`ollama_gui/views/components/mcp_dialog.py`):
  - Follows `AGENTS.md` Recipe 4 (`transient`, `grab_set`, `theme.center_window`, adaptive `theme.*` tokens).
  - Lists configured servers with status indicator, tool count, Enable/Disable toggle, Test/Connect button, Remove button.
  - Actions: `+ Add Server` (form for STDIO/HTTP), `Presets` dropdown (`MCP_PRESETS`), `Import JSON` (paste or file picker).
- **`BrainstormView`** (`ollama_gui/views/brainstorm_view.py`):
  - Toolbar controls: `🔧 Tools` toggle switch (`brainstorm_tools_enabled`), `🔌 MCP` button (opens `MCPManagerDialog`), `📷 Screen` button (`PIL.ImageGrab` screenshot attached as base64 `images` on next turn for Gemma 4 vision), `📋 Spec` button (distills active thread into `docs/<slug>_spec.md` in project or save dialog).
  - Multi-step agent loop inside `_start_turn()` (`max_steps = 8`, honoring `self._stop_event` and `self._turn_id` barge-in!):
    - Sends `tools=self._tools.get_ollama_tools(...)` when Tools toggle is on.
    - When `tool_calls` are returned, executes each call on the background worker thread, appends compact tool status lines (`🔧 <name> → <summary>`) in the transcript without speaking raw JSON, appends `role: "tool"` messages, and loops until final text reply.
    - Refreshes the left `Files` tab whenever `changed_files` is non-empty.
    - Shows a compact `↩ Undo` button when `undo_manager.latest_undo_id()` is available.
  - Calls `self._mcp.shutdown_all()` in `shutdown()` / app destroy.

---

## 3. Live Progress Checklist

### Milestone 1 — Ollama Tool Calling & Built-in Tools *(Subagent A)*
- [x] Extend `OllamaClient.chat()` with `tools` & `tool_calls` accumulation
- [x] Implement `ollama_gui/services/brainstorm_tools.py` (`ToolResult`, `UndoManager`, file/web/self/MCP tools)
- [x] Add & pass `tests/test_brainstorm_tools.py` + `ruff check`

### Milestone 2 — Zero-Dependency MCP Client & Manager *(Subagent B)*
- [x] Implement `ollama_gui/services/mcp_manager.py` (`MCPServerConfig`, `MCP_PRESETS`, `MCPStdioClient`, `MCPHttpClient`, `MCPManager`)
- [x] Add & pass `tests/test_mcp_manager.py` (including real local mock STDIO server test) + `ruff check`

### Milestone 3 — Brainstorm UI Integration *(Subagent C)*
- [x] Add `brainstorm_tools_enabled` default in `ollama_gui/utils/config.py`
- [x] Create `ollama_gui/views/components/mcp_dialog.py`
- [x] Wire tools loop, Undo, `🔌 MCP`, `📷 Screen` vision, and `📋 Spec` into `ollama_gui/views/brainstorm_view.py`
- [x] Full `unittest discover -s tests -v` (59/59 passed), `ruff check` (clean), and isolated headless GUI smoke test (`SMOKE_TEST_OK`)

### Milestone 4 — Polish & Release
- [x] Subtle audio chimes for speech lock-on, barge-in, tool start/done
- [x] Auto-compaction + per-project `BRAINSTORM_MEMORY.md`
- [x] Dual-model handoff (`delegate_to_model`)
- [x] Build Windows installer `v1.5.0` (`dist/installer/OllamaGUI-Setup-1.5.0.exe`, 81.97 MB)

---

## 4. Verification & Test Commands (PowerShell 5.1)

```powershell
# Run full unit test suite
& "G:\DevProjects\ollama_gui\venv\Scripts\python.exe" -m unittest discover -s tests -v

# Lint
uvx ruff check ollama_gui/ tests/

# Launch live from source (no installer rebuild needed)
& "G:\DevProjects\ollama_gui\venv\Scripts\python.exe" -m ollama_gui.app
```
