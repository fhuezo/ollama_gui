"""Unit tests for OllamaClient.chat tools support and BrainstormToolRegistry."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services.brainstorm_tools import BrainstormToolRegistry
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.terminal_runner import CommandResult, normalize_permission_mode
from ollama_gui.utils.hardware import GPUInfo


class _FakeStreamResponse:
    def __init__(self, lines: list[dict]) -> None:
        self.status_code = 200
        self._lines = [json.dumps(item).encode("utf-8") for item in lines]

    def iter_lines(self):
        return iter(self._lines)

    def close(self) -> None:
        pass


class TestOllamaClientChatTools(unittest.TestCase):
    def test_chat_includes_tools_and_accumulates_tool_calls(self) -> None:
        client = OllamaClient(base_url="http://localhost:11434")
        stream_lines = [
            {"message": {"role": "assistant", "content": "Checking ", "thinking": "hmm"}},
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "done."}, "done": True, "eval_count": 12},
        ]
        captured_payload: dict = {}

        def _fake_post(url, json=None, stream=None, timeout=None):
            captured_payload["url"] = url
            captured_payload["json"] = json
            return _FakeStreamResponse(stream_lines)

        chunks: list[tuple[str, str, bool, dict | None]] = []

        def _cb(c: str, t: str, d: bool, m: dict | None) -> None:
            chunks.append((c, t, d, m))

        tools = [
            {
                "type": "function",
                "function": {"name": "read_file", "description": "Read", "parameters": {}},
            }
        ]
        with patch.object(client._session, "post", side_effect=_fake_post):
            res = client.chat(
                model="qwen3:8b",
                messages=[{"role": "user", "content": "hi"}],
                callback=_cb,
                tools=tools,
            )

        self.assertEqual(captured_payload["json"]["tools"], tools)
        self.assertEqual(res["content"], "Checking done.")
        self.assertEqual(res["thinking"], "hmm")
        self.assertEqual(
            res["tool_calls"],
            [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        )
        self.assertFalse(res["aborted"])
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[-1][2])
        self.assertEqual(chunks[-1][3]["eval_count"], 12)

    def test_chat_omits_tools_when_none(self) -> None:
        client = OllamaClient(base_url="http://localhost:11434")
        captured: dict = {}

        def _fake_post(url, json=None, stream=None, timeout=None):
            captured["json"] = json
            return _FakeStreamResponse([{"message": {"content": "ok"}, "done": True}])

        with patch.object(client._session, "post", side_effect=_fake_post):
            res = client.chat(model="qwen3:8b", messages=[{"role": "user", "content": "hi"}])

        self.assertNotIn("tools", captured["json"])
        self.assertEqual(res["content"], "ok")
        self.assertEqual(res["tool_calls"], [])


class TestWorkspaceFileTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.outside = Path(self._tmp.name) / "outside.txt"
        self.root.mkdir()
        self.outside.write_text("secret", encoding="utf-8")
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text(
            "line1\nhello world\nline3\nline4\n", encoding="utf-8"
        )
        (self.root / "README.md").write_text("# Title\n", encoding="utf-8")
        self.registry = BrainstormToolRegistry(lambda: str(self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_list_search_and_read(self) -> None:
        listed = self.registry.execute("list_project_files", {"pattern": "*.py"})
        self.assertTrue(listed.ok)
        self.assertIn("src/main.py", listed.output)
        self.assertNotIn("README.md", listed.output)

        searched = self.registry.execute("search_in_files", {"query": "HELLO", "glob": "*.py"})
        self.assertTrue(searched.ok)
        self.assertIn("src/main.py:2: hello world", searched.output)

        read_res = self.registry.execute(
            "read_file", {"path": "src/main.py", "start_line": 2, "end_line": 3}
        )
        self.assertTrue(read_res.ok)
        self.assertIn("2: hello world", read_res.output)
        self.assertIn("3: line3", read_res.output)
        self.assertNotIn("4: line4", read_res.output)

    def test_create_overwrite_guard_and_undo(self) -> None:
        created = self.registry.execute(
            "create_file", {"path": "notes/todo.txt", "content": "first\n"}
        )
        self.assertTrue(created.ok)
        self.assertIsNotNone(created.undo_id)
        self.assertEqual(created.changed_files, ["notes/todo.txt"])
        target = self.root / "notes" / "todo.txt"
        self.assertTrue(target.exists())

        blocked = self.registry.execute(
            "create_file", {"path": "notes/todo.txt", "content": "second\n", "overwrite": False}
        )
        self.assertFalse(blocked.ok)
        self.assertEqual(target.read_text(encoding="utf-8"), "first\n")

        ok_undo, _ = self.registry.undo_manager.undo(created.undo_id or "")
        self.assertTrue(ok_undo)
        self.assertFalse(target.exists())

    def test_edit_and_undo(self) -> None:
        edited = self.registry.execute(
            "edit_file",
            {"path": "src/main.py", "target": "hello world", "replacement": "hello agent"},
        )
        self.assertTrue(edited.ok)
        self.assertIsNotNone(edited.undo_id)
        self.assertEqual(edited.changed_files, ["src/main.py"])
        self.assertIn("hello agent", (self.root / "src" / "main.py").read_text(encoding="utf-8"))

        ok_undo, _ = self.registry.undo_manager.undo(edited.undo_id or "")
        self.assertTrue(ok_undo)
        self.assertIn("hello world", (self.root / "src" / "main.py").read_text(encoding="utf-8"))

    def test_path_traversal_rejected(self) -> None:
        res_rel = self.registry.execute("read_file", {"path": "../outside.txt"})
        self.assertFalse(res_rel.ok)
        self.assertIn("escapes", res_rel.output)

        res_abs = self.registry.execute("read_file", {"path": str(self.outside)})
        self.assertFalse(res_abs.ok)


class TestWebTools(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = BrainstormToolRegistry(lambda: "")

    def test_web_search_parses_duckduckgo_html(self) -> None:
        ddg_html = """
        <html><body>
          <div class="result">
            <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>
            <a class="result__snippet">Helpful documentation snippet.</a>
          </div>
        </body></html>
        """
        fake_resp = MagicMock()
        fake_resp.text = ddg_html
        fake_resp.raise_for_status = MagicMock()

        with patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=fake_resp):
            res = self.registry.execute("web_search", {"query": "example docs", "max_results": 3})

        self.assertTrue(res.ok)
        self.assertIn("[Example Docs](https://example.com/docs)", res.output)
        self.assertIn("Helpful documentation snippet.", res.output)

    def test_fetch_webpage_strips_tags_truncates_and_rejects_non_http(self) -> None:
        bad = self.registry.execute("fetch_webpage", {"url": "file:///etc/passwd"})
        self.assertFalse(bad.ok)
        self.assertIn("http://", bad.output)

        page_html = """
        <html>
          <head><style>.x{color:red;}</style><script>alert(1)</script></head>
          <body>
            <nav>Menu Item</nav>
            <main><p>Main readable content here.</p><p>More details follow.</p></main>
            <noscript>Enable JS</noscript>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        fake_resp = MagicMock()
        fake_resp.text = page_html
        fake_resp.raise_for_status = MagicMock()

        with patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=fake_resp):
            res = self.registry.execute(
                "fetch_webpage", {"url": "https://example.com/page", "max_chars": 120}
            )

        self.assertTrue(res.ok)
        self.assertIn("Main readable content here.", res.output)
        self.assertNotIn("alert(1)", res.output)
        self.assertNotIn("Menu Item", res.output)
        self.assertNotIn("Copyright 2026", res.output)
        self.assertNotIn("Enable JS", res.output)


class TestSelfAndMcpTools(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_mgr = MagicMock()
        self.mock_mgr.refresh_models.return_value = [
            LocalModel(
                name="qwen3:8b",
                size=5_000_000_000,
                size_display="4.7 GB",
                digest="abc",
                modified_at="",
                is_running=True,
                processor="100% GPU",
                nickname="Qwen",
                active_context_length=16384,
                max_context_length=32768,
            )
        ]
        self.app = SimpleNamespace(model_manager=self.mock_mgr)

        self.mock_mcp = MagicMock()
        self.mock_mcp.list_servers.return_value = [
            SimpleNamespace(name="demo", transport="stdio", enabled=True)
        ]
        self.mock_mcp.get_server_status.return_value = {"connected": True, "tool_count": 1}
        self.mock_mcp.add_server.return_value = SimpleNamespace(
            name="fs", transport="stdio", enabled=True
        )
        self.mock_mcp.toggle_server.return_value = SimpleNamespace(name="demo", enabled=False)
        self.mock_mcp.get_ollama_tools.return_value = [
            {"type": "function", "function": {"name": "mcp__demo__ping", "description": "Ping", "parameters": {}}}
        ]
        self.mock_mcp.call_tool.return_value = (True, "pong")

        self.registry = BrainstormToolRegistry(
            lambda: "", app=self.app, mcp_manager=self.mock_mcp
        )

    def test_self_management_tools(self) -> None:
        models_res = self.registry.execute("list_ollama_models")
        self.assertTrue(models_res.ok)
        self.assertIn("qwen3:8b (Qwen)", models_res.output)

        with patch(
            "ollama_gui.services.brainstorm_tools.hardware.get_gpu_info",
            return_value=[GPUInfo(name="RTX 4090", vram_used_mb=8000, vram_total_mb=24576)],
        ):
            gpu_res = self.registry.execute("get_gpu_status")
        self.assertTrue(gpu_res.ok)
        self.assertIn("RTX 4090", gpu_res.output)

        load_res = self.registry.execute(
            "load_ollama_model", {"name": "qwen3:8b", "num_ctx": 32768, "keep_alive": "2h"}
        )
        self.assertTrue(load_res.ok)
        self.mock_mgr.launch_model.assert_called_once_with(
            name="qwen3:8b", num_ctx=32768, keep_alive="2h"
        )

        unload_res = self.registry.execute("unload_ollama_model", {"name": "qwen3:8b"})
        self.assertTrue(unload_res.ok)
        self.mock_mgr.stop_model.assert_called_once_with("qwen3:8b")

        with patch("ollama_gui.services.brainstorm_tools.config.get_model_config", return_value={"num_ctx": 16384}), \
             patch("ollama_gui.services.brainstorm_tools.config.get_nickname", return_value="Qwen"):
            get_cfg = self.registry.execute("get_model_settings", {"name": "qwen3:8b"})
        self.assertTrue(get_cfg.ok)
        self.assertIn("16384", get_cfg.output)

        with patch("ollama_gui.services.brainstorm_tools.config.update_model_config") as mock_upd, \
             patch("ollama_gui.services.brainstorm_tools.config.get_model_config", return_value={"temperature": 0.2, "system": "Be terse"}):
            upd_cfg = self.registry.execute(
                "update_model_settings",
                {"name": "qwen3:8b", "temperature": 0.2, "system_prompt": "Be terse"},
            )
        self.assertTrue(upd_cfg.ok)
        mock_upd.assert_called_once_with("qwen3:8b", {"temperature": 0.2, "system": "Be terse"})

        with patch("ollama_gui.services.brainstorm_tools.config.get_profiles", return_value={"Coding": {"models": [{"name": "qwen3:8b"}]}}), \
             patch("ollama_gui.services.brainstorm_tools.config.get", return_value="Coding"):
            prof_res = self.registry.execute("list_profiles")
        self.assertTrue(prof_res.ok)
        self.assertIn("Coding (startup)", prof_res.output)

        apply_res = self.registry.execute("apply_profile", {"name": "Coding"})
        self.assertTrue(apply_res.ok)
        self.mock_mgr.apply_profile.assert_called_once_with("Coding")

    def test_mcp_delegation_and_schema(self) -> None:
        schemas = self.registry.get_ollama_tools()
        names = [s["function"]["name"] for s in schemas]
        self.assertIn("mcp__demo__ping", names)
        self.assertIn("list_mcp_servers", names)
        self.assertIn("list_ollama_models", names)

        listed = self.registry.execute("list_mcp_servers")
        self.assertTrue(listed.ok)
        self.assertIn("demo", listed.output)

        added = self.registry.execute(
            "add_mcp_server", {"name": "fs", "transport": "stdio", "command": "npx"}
        )
        self.assertTrue(added.ok)

        toggled = self.registry.execute("toggle_mcp_server", {"name": "demo", "enabled": False})
        self.assertTrue(toggled.ok)
        self.assertIn("disabled", toggled.output)

        ping = self.registry.execute("mcp__demo__ping", {"x": 1})
        self.assertTrue(ping.ok)
        self.assertEqual(ping.output, "pong")
        self.mock_mcp.call_tool.assert_called_once_with("mcp__demo__ping", {"x": 1})

    def test_minimal_registry_omits_self_and_mcp(self) -> None:
        minimal = BrainstormToolRegistry(lambda: "")
        names = [s["function"]["name"] for s in minimal.get_ollama_tools()]
        self.assertNotIn("list_ollama_models", names)
        self.assertNotIn("delegate_to_model", names)
        self.assertNotIn("list_mcp_servers", names)
        self.assertIn("read_file", names)
        self.assertIn("remember_decision", names)
        self.assertIn("read_project_memory", names)
        self.assertIn("web_search", names)

    def test_delegate_to_model_and_project_memory_tools(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.return_value = {
            "content": "Use SQLite WAL mode for concurrent reads.",
            "thinking": "",
            "tool_calls": [],
            "meta": {"prompt_eval_count": 42, "eval_count": 15},
            "aborted": False,
        }
        with tempfile.TemporaryDirectory() as tmp:
            app = SimpleNamespace(model_manager=self.mock_mgr, client=mock_client)
            reg = BrainstormToolRegistry(lambda: tmp, app=app)

            tool_names = [s["function"]["name"] for s in reg.get_ollama_tools()]
            self.assertIn("delegate_to_model", tool_names)
            self.assertIn("remember_decision", tool_names)
            self.assertIn("read_project_memory", tool_names)

            del_res = reg.execute(
                "delegate_to_model",
                {
                    "model": "qwen3:30b",
                    "prompt": "Best SQLite mode?",
                    "system": "Be concise.",
                },
            )
            self.assertTrue(del_res.ok)
            self.assertIn("Use SQLite WAL mode", del_res.output)
            self.assertIn("prompt_tokens=42", del_res.output)
            self.assertIn("completion_tokens=15", del_res.output)
            mock_client.chat.assert_called_once_with(
                model="qwen3:30b",
                messages=[
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Best SQLite mode?"},
                ],
                think=None,
            )

            empty_mem = reg.execute("read_project_memory")
            self.assertTrue(empty_mem.ok)
            self.assertIn("No project memory", empty_mem.output)

            saved = reg.execute("remember_decision", {"note": "Always use WAL mode."})
            self.assertTrue(saved.ok)
            self.assertTrue((Path(tmp) / "BRAINSTORM_MEMORY.md").is_file())

            read_mem = reg.execute("read_project_memory")
            self.assertTrue(read_mem.ok)
            self.assertIn("Always use WAL mode.", read_mem.output)


class TestV16ToolsAndPlanMode(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_create_and_edit_populate_unified_diff(self) -> None:
        reg = BrainstormToolRegistry(lambda: str(self.root))
        created = reg.execute("create_file", {"path": "new.txt", "content": "hello\nworld\n"})
        self.assertTrue(created.ok)
        self.assertIn("--- a/new.txt", created.diff)
        self.assertIn("+++ b/new.txt", created.diff)
        self.assertIn("+hello", created.diff)

        overwritten = reg.execute(
            "create_file",
            {"path": "new.txt", "content": "hello\nthere\n", "overwrite": True},
        )
        self.assertTrue(overwritten.ok)
        self.assertIn("-world", overwritten.diff)
        self.assertIn("+there", overwritten.diff)

        edited = reg.execute(
            "edit_file",
            {"path": "app.py", "target": "y = 2", "replacement": "y = 42"},
        )
        self.assertTrue(edited.ok)
        self.assertIn("--- a/app.py", edited.diff)
        self.assertIn("-y = 2", edited.diff)
        self.assertIn("+y = 42", edited.diff)

    def test_run_command_schema_and_execution(self) -> None:
        stop_ev = threading.Event()
        mock_runner = MagicMock()
        mock_runner.run.return_value = CommandResult(
            ok=True,
            exit_code=0,
            stdout="All 5 tests passed",
            stderr="",
            duration_sec=0.42,
            category="read_only",
        )
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            terminal_runner=mock_runner,
            stop_event_getter=lambda: stop_ev,
        )
        tool_names = [s["function"]["name"] for s in reg.get_ollama_tools()]
        self.assertIn("run_command", tool_names)

        res = reg.execute("run_command", {"command": "pytest", "timeout_sec": 30})
        self.assertTrue(res.ok)
        self.assertIn("Exit 0", res.summary)
        self.assertIn("All 5 tests passed", res.output)
        mock_runner.run.assert_called_once_with(
            "pytest",
            cwd=str(self.root),
            timeout_sec=30,
            stop_event=stop_ev,
        )

    def test_plan_mode_omits_mutating_tools(self) -> None:
        mock_runner = MagicMock()
        mock_mcp = MagicMock()
        mock_mcp.get_ollama_tools.return_value = []
        app = SimpleNamespace(model_manager=MagicMock(), client=MagicMock())
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            mcp_manager=mock_mcp,
            terminal_runner=mock_runner,
        )
        plan_names = {s["function"]["name"] for s in reg.get_ollama_tools(plan_mode=True)}
        mutating = {
            "create_file",
            "edit_file",
            "run_command",
            "remember_decision",
            "update_model_settings",
            "add_mcp_server",
            "toggle_mcp_server",
            "apply_profile",
            "load_ollama_model",
            "unload_ollama_model",
        }
        self.assertTrue(plan_names.isdisjoint(mutating))
        for ro_tool in (
            "list_project_files",
            "search_in_files",
            "read_file",
            "read_project_memory",
            "web_search",
            "fetch_webpage",
            "list_ollama_models",
            "run_subagent",
        ):
            self.assertIn(ro_tool, plan_names)

    def test_run_subagent_uses_readonly_tools_and_active_model(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            {
                "content": "",
                "thinking": "",
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"path": "app.py"}}}
                ],
                "meta": {},
                "aborted": False,
            },
            {
                "content": "app.py defines x=1 and y=2.",
                "thinking": "",
                "tool_calls": [],
                "meta": {},
                "aborted": False,
            },
        ]
        app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            terminal_runner=MagicMock(),
            active_model_getter=lambda: "qwen3:8b",
        )

        res = reg.execute(
            "run_subagent",
            {"role": "Code Researcher", "task": "Inspect app.py"},
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.summary, "Subagent (Code Researcher) finished")
        self.assertIn("app.py defines x=1 and y=2.", res.output)
        self.assertEqual(mock_client.chat.call_count, 2)
        first_call_kwargs = mock_client.chat.call_args_list[0].kwargs
        self.assertEqual(first_call_kwargs["model"], "qwen3:8b")
        sub_tool_names = {t["function"]["name"] for t in first_call_kwargs["tools"]}
        self.assertIn("read_file", sub_tool_names)
        self.assertNotIn("edit_file", sub_tool_names)
        self.assertNotIn("run_command", sub_tool_names)
        self.assertNotIn("run_subagent", sub_tool_names)


class TestLocalPermissionsEnforcement(unittest.TestCase):
    """Verify normalize_permission_mode and Local Permissions gating in BrainstormToolRegistry."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        (self.root / "notes.txt").write_text("hello\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_normalize_permission_mode(self) -> None:
        self.assertEqual(normalize_permission_mode("ask"), "request_review")
        self.assertEqual(normalize_permission_mode("request_review"), "request_review")
        self.assertEqual(normalize_permission_mode("auto_readonly"), "auto")
        self.assertEqual(normalize_permission_mode("auto"), "auto")
        self.assertEqual(normalize_permission_mode("auto_all"), "turbo")
        self.assertEqual(normalize_permission_mode("turbo"), "turbo")
        self.assertEqual(normalize_permission_mode("unknown"), "auto")
        self.assertEqual(normalize_permission_mode(""), "auto")

    def test_request_review_prompts_for_mutating_sensitive_and_mcp(self) -> None:
        approval_cb = MagicMock(return_value=False)
        mock_mcp = MagicMock()
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=mock_mcp,
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=approval_cb,
        )

        # Read-only tool does not prompt
        read_res = reg.execute("read_file", {"path": "notes.txt"})
        self.assertTrue(read_res.ok)
        approval_cb.assert_not_called()

        # Mutating file tool prompts and denies cleanly
        create_res = reg.execute("create_file", {"path": "new.txt", "content": "abc"})
        self.assertFalse(create_res.ok)
        self.assertEqual(create_res.summary, "Denied by user (create_file)")
        self.assertIn("Local Permissions", create_res.output)
        self.assertFalse((self.root / "new.txt").exists())

        # Sensitive config tool prompts
        cfg_res = reg.execute("update_model_settings", {"model": "qwen3:8b", "num_ctx": 8192})
        self.assertFalse(cfg_res.ok)
        self.assertEqual(cfg_res.summary, "Denied by user (update_model_settings)")

        # MCP tool prompts
        mcp_res = reg.execute("mcp__demo__ping", {"x": 1})
        self.assertFalse(mcp_res.ok)
        self.assertEqual(mcp_res.summary, "Denied by user (mcp__demo__ping)")
        mock_mcp.call_tool.assert_not_called()

        self.assertEqual(approval_cb.call_count, 3)

    def test_auto_allows_file_edits_and_prompts_sensitive_tools(self) -> None:
        approval_cb = MagicMock(return_value=False)
        mock_mcp = MagicMock()
        mock_mcp.call_tool.return_value = (True, "pong")
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=mock_mcp,
            permission_mode_getter=lambda: "auto",
            tool_approval_cb=approval_cb,
        )

        # File creation is auto-allowed (Undo covers edits)
        create_res = reg.execute("create_file", {"path": "auto.txt", "content": "ok"})
        self.assertTrue(create_res.ok)
        self.assertTrue((self.root / "auto.txt").exists())
        approval_cb.assert_not_called()

        # MCP tool is auto-allowed under auto
        mcp_res = reg.execute("mcp__demo__ping", {})
        self.assertTrue(mcp_res.ok)
        approval_cb.assert_not_called()

        # add_mcp_server & update_model_settings prompt under auto
        add_res = reg.execute("add_mcp_server", {"name": "s1", "command": "npx"})
        self.assertFalse(add_res.ok)
        self.assertEqual(add_res.summary, "Denied by user (add_mcp_server)")

        upd_res = reg.execute("update_model_settings", {"model": "qwen3:8b", "num_ctx": 8192})
        self.assertFalse(upd_res.ok)
        self.assertEqual(upd_res.summary, "Denied by user (update_model_settings)")
        self.assertEqual(approval_cb.call_count, 2)

    def test_turbo_allows_all_tools_without_prompting(self) -> None:
        approval_cb = MagicMock(return_value=False)
        mock_mcp = MagicMock()
        mock_mcp.call_tool.return_value = (True, "pong")
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=mock_mcp,
            permission_mode_getter=lambda: "turbo",
            tool_approval_cb=approval_cb,
        )

        create_res = reg.execute("create_file", {"path": "turbo.txt", "content": "fast"})
        self.assertTrue(create_res.ok)
        mcp_res = reg.execute("mcp__demo__ping", {})
        self.assertTrue(mcp_res.ok)
        approval_cb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
