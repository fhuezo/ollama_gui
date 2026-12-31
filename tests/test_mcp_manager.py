"""Unit and integration tests for ``ollama_gui.services.mcp_manager``."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ollama_gui.services.mcp_manager import (
    MCP_PRESETS,
    MCPHttpClient,
    MCPManager,
    MCPServerConfig,
    discover_local_mcp_configs,
)

MOCK_STDIO_SERVER_SCRIPT = textwrap.dedent(
    """\
    import json
    import sys

    sys.stderr.write("mock-mcp-server starting\\n")
    sys.stderr.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")

        if req_id is None:
            # Notification (e.g. notifications/initialized) -> no response
            continue

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mock-stdio", "version": "0.1.0"},
                },
            }
        elif method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "echo",
                            "description": "Echo back input text.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"text": {"type": "string"}},
                                "required": ["text"],
                            },
                        },
                        {
                            "name": "fail_me",
                            "description": "Always returns isError=True.",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ]
                },
            }
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "echo":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": f"echo:{args.get('text', '')}"},
                        ],
                        "isError": False,
                    },
                }
            elif name == "fail_me":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": "intentional failure"}],
                        "isError": True,
                    },
                }
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown method: {method}"},
            }

        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    """
)


class TestMCPConfigAndPresets(unittest.TestCase):
    """Tests for MCPServerConfig, MCP_PRESETS, persistence, and JSON import."""

    def test_config_round_trip(self) -> None:
        cfg = MCPServerConfig(
            name="fs",
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", "."],
            env={"NODE_ENV": "production"},
            url="",
            headers={},
            enabled=True,
        )
        raw = cfg.to_dict()
        restored = MCPServerConfig.from_dict("fs", raw)
        self.assertEqual(restored, cfg)

    def test_config_infers_http_from_url(self) -> None:
        cfg = MCPServerConfig.from_dict("remote", {"url": "http://127.0.0.1:8188/mcp"})
        self.assertEqual(cfg.transport, "http")
        self.assertEqual(cfg.url, "http://127.0.0.1:8188/mcp")

    def test_presets_sanity(self) -> None:
        expected = {"filesystem", "git", "fetch", "playwright", "context7", "godot", "comfyui", "blender"}
        self.assertTrue(expected.issubset(set(MCP_PRESETS.keys())))
        self.assertEqual(MCP_PRESETS["blender"]["transport"], "stdio")
        self.assertEqual(MCP_PRESETS["blender"]["command"], "uvx")
        self.assertEqual(MCP_PRESETS["blender"]["args"], ["blender-mcp"])
        for name, preset in MCP_PRESETS.items():
            cfg = MCPServerConfig.from_dict(name, preset)
            self.assertIn(cfg.transport, ("stdio", "http"))
            if cfg.transport == "stdio":
                self.assertTrue(cfg.command)
            else:
                self.assertTrue(cfg.url)

    def test_persistence_and_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "mcp_servers.json"
            mgr = MCPManager(config_path=cfg_path)
            self.assertEqual(mgr.list_servers(), [])

            mgr.add_server(
                "local-git",
                transport="stdio",
                command="uvx",
                args=["mcp-server-git"],
            )
            self.assertTrue(cfg_path.exists())

            mgr2 = MCPManager(config_path=cfg_path)
            servers = mgr2.list_servers()
            self.assertEqual(len(servers), 1)
            self.assertEqual(servers[0].name, "local-git")
            self.assertEqual(servers[0].args, ["mcp-server-git"])

            toggled = mgr2.toggle_server("local-git", False)
            self.assertIsNotNone(toggled)
            self.assertFalse(toggled.enabled)

            self.assertTrue(mgr2.remove_server("local-git"))
            self.assertFalse(mgr2.remove_server("local-git"))
            self.assertEqual(mgr2.list_servers(), [])

    def test_import_from_json_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "mcp_servers.json"
            mgr = MCPManager(config_path=cfg_path)

            # 1. Standard mcpServers wrapper
            wrapped = json.dumps(
                {
                    "mcpServers": {
                        "fs": {"command": "npx", "args": ["-y", "fs-server"]},
                        "remote": {"url": "http://localhost:9000/mcp"},
                    }
                }
            )
            imported = mgr.import_from_json(wrapped)
            self.assertEqual(set(imported), {"fs", "remote"})
            self.assertEqual(mgr.get_server("remote").transport, "http")

            # 2. Flat JSON string
            flat = json.dumps({"fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}})
            imported_flat = mgr.import_from_json(flat)
            self.assertEqual(imported_flat, ["fetch"])

            # 3. File path
            import_file = Path(tmpdir) / "import.json"
            import_file.write_text(
                json.dumps({"mcpServers": {"ctx7": {"command": "npx", "args": ["ctx7"]}}}),
                encoding="utf-8",
            )
            imported_file = mgr.import_from_json(import_file)
            self.assertEqual(imported_file, ["ctx7"])
            self.assertIsNotNone(mgr.get_server("ctx7"))


class TestMCPStdioEndToEnd(unittest.TestCase):
    """Real end-to-end STDIO JSON-RPC tests using a temporary Python mock server."""

    def test_stdio_lifecycle_and_tool_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            server_script = tmp / "mock_mcp.py"
            server_script.write_text(MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")

            mgr = MCPManager(config_path=tmp / "mcp_servers.json")
            mgr.add_server(
                "mock-stdio.v1",
                transport="stdio",
                command=sys.executable,
                args=["-u", str(server_script)],
            )

            try:
                ok, msg = mgr.start_server("mock-stdio.v1")
                self.assertTrue(ok, msg)
                self.assertIn("2 tools", msg)

                status = mgr.get_server_status("mock-stdio.v1")
                self.assertTrue(status["connected"])
                self.assertEqual(status["tool_count"], 2)
                self.assertEqual(status["last_error"], "")
                self.assertTrue(
                    any("mock-mcp-server starting" in line for line in status["stderr_tail"])
                )

                discovered = mgr.discover_tools("mock-stdio.v1")
                self.assertEqual({t["name"] for t in discovered}, {"echo", "fail_me"})

                ollama_tools = mgr.get_ollama_tools()
                names = {t["function"]["name"] for t in ollama_tools}
                self.assertEqual(
                    names,
                    {"mcp__mock_stdio_v1__echo", "mcp__mock_stdio_v1__fail_me"},
                )

                ok_call, out = mgr.call_tool("mcp__mock_stdio_v1__echo", {"text": "hello"})
                self.assertTrue(ok_call)
                self.assertEqual(out, "echo:hello")

                ok_err, err_out = mgr.call_tool("mcp__mock_stdio_v1__fail_me", {})
                self.assertFalse(ok_err)
                self.assertEqual(err_out, "intentional failure")

                ok_missing, missing_out = mgr.call_tool("mcp__unknown__nope", {})
                self.assertFalse(ok_missing)
                self.assertIn("Unknown MCP tool", missing_out)

                mgr.stop_server("mock-stdio.v1")
                self.assertFalse(mgr.get_server_status("mock-stdio.v1")["connected"])
                self.assertEqual(mgr.get_ollama_tools(), [])
            finally:
                mgr.shutdown_all()


class TestMCPHttpClient(unittest.TestCase):
    """Tests for MCPHttpClient over plain JSON and SSE responses."""

    def _make_response(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        json_data: dict | None = None,
        text: str = "",
    ) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status_code
        resp.headers = headers or {"Content-Type": "application/json"}
        resp.text = text
        if json_data is not None:
            resp.json.return_value = json_data
        resp.raise_for_status.return_value = None
        return resp

    @patch("ollama_gui.services.mcp_manager.requests.post")
    def test_http_plain_json_and_session_id(self, mock_post: MagicMock) -> None:
        init_resp = self._make_response(
            headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-123"},
            json_data={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05"}},
        )
        notif_resp = self._make_response(status_code=202, json_data={})
        list_resp = self._make_response(
            json_data={
                "jsonrpc": "2.0",
                "id": 2,
                "result": {"tools": [{"name": "ping", "description": "Ping"}]},
            }
        )
        call_resp = self._make_response(
            json_data={
                "jsonrpc": "2.0",
                "id": 3,
                "result": {"content": [{"type": "text", "text": "pong"}], "isError": False},
            }
        )
        mock_post.side_effect = [init_resp, notif_resp, list_resp, call_resp]

        cfg = MCPServerConfig(
            name="http-test",
            transport="http",
            url="http://127.0.0.1:8188/mcp",
            headers={"Authorization": "Bearer tok"},
        )
        client = MCPHttpClient(cfg)
        client.connect()
        self.assertTrue(client.is_connected)

        tools = client.list_tools()
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "ping")

        ok, out = client.call_tool("ping", {})
        self.assertTrue(ok)
        self.assertEqual(out, "pong")

        # Verify Mcp-Session-Id & custom Authorization header propagated on follow-up calls
        last_headers = mock_post.call_args_list[-1].kwargs["headers"]
        self.assertEqual(last_headers.get("Mcp-Session-Id"), "sess-123")
        self.assertEqual(last_headers.get("Authorization"), "Bearer tok")

        client.close()
        self.assertFalse(client.is_connected)

    @patch("ollama_gui.services.mcp_manager.requests.post")
    def test_http_sse_response(self, mock_post: MagicMock) -> None:
        sse_init = self._make_response(
            headers={"Content-Type": "text/event-stream"},
            text=(
                "event: message\n"
                'data: {"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05"}}\n\n'
            ),
        )
        sse_notif = self._make_response(status_code=202, text="")
        sse_call = self._make_response(
            headers={"Content-Type": "text/event-stream"},
            text=(
                "event: message\n"
                'data: {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}\n\n'
                "event: message\n"
                'data: {"jsonrpc": "2.0", "id": 2, "result": '
                '{"content": [{"type": "image", "mimeType": "image/png", "data": "abcd"}], '
                '"isError": false}}\n\n'
            ),
        )
        mock_post.side_effect = [sse_init, sse_notif, sse_call]

        cfg = MCPServerConfig(name="sse-test", transport="http", url="http://127.0.0.1:8188/mcp")
        client = MCPHttpClient(cfg)
        client.connect()
        ok, out = client.call_tool("render", {})
        self.assertTrue(ok)
        self.assertIn("[image: image/png, 4 chars base64]", out)

    @patch("ollama_gui.services.mcp_manager.requests.post")
    def test_http_sse_multiline_data_and_missing_id_raises(self, mock_post: MagicMock) -> None:
        sse_multiline = self._make_response(
            headers={"Content-Type": "text/event-stream"},
            text=(
                "event: message\n"
                'data: {"jsonrpc": "2.0", "id": 99, "result": {"wrong": true}}\n\n'
                "event: message\n"
                'data: {"jsonrpc": "2.0",\n'
                'data: "id": 1,\n'
                'data: "result": {"protocolVersion": "2024-11-05"}}\n\n'
            ),
        )
        sse_notif = self._make_response(status_code=202, text="")
        sse_wrong_only = self._make_response(
            headers={"Content-Type": "text/event-stream"},
            text='data: {"jsonrpc": "2.0", "id": 999, "result": {}}\n\n',
        )
        mock_post.side_effect = [sse_multiline, sse_notif, sse_wrong_only]

        cfg = MCPServerConfig(name="sse-multi", transport="http", url="http://127.0.0.1:8188/mcp")
        client = MCPHttpClient(cfg)
        client.connect()
        self.assertTrue(client.is_connected)

        with self.assertRaises(RuntimeError):
            client._request("tools/list", {})

    def test_start_server_race_and_discover_tools_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = MCPManager(config_path=Path(tmpdir) / "mcp_servers.json")
            mgr.add_server("srv", transport="stdio", command="npx")

            fake_client = MagicMock()
            fake_client.is_connected = True
            fake_client.list_tools.return_value = []

            def _disable_during_connect() -> None:
                mgr.toggle_server("srv", False)

            fake_client.connect.side_effect = _disable_during_connect

            with patch("ollama_gui.services.mcp_manager.MCPStdioClient", return_value=fake_client):
                ok, msg = mgr.start_server("srv")
            self.assertFalse(ok)
            self.assertIn("disabled", msg)
            fake_client.close.assert_called_once()

            mgr.toggle_server("srv", True)
            fake_client.list_tools.side_effect = RuntimeError("list failed")
            with mgr._lock:
                mgr._clients["srv"] = fake_client
            tools = mgr.discover_tools("srv")
            self.assertEqual(tools, [])
            self.assertIn("list failed", mgr.get_server_status("srv")["last_error"])

    def test_stdio_connect_uses_shutil_which_and_close_uses_taskkill_on_windows(self) -> None:
        from ollama_gui.services.mcp_manager import MCPStdioClient

        cfg = MCPServerConfig(name="npx-srv", transport="stdio", command="npx", args=["-y", "pkg"])
        client = MCPStdioClient(cfg)

        mock_proc = MagicMock()
        mock_proc.pid = 4321
        mock_proc.poll.return_value = None
        mock_proc.stdout = MagicMock()
        mock_proc.stdout.__iter__.return_value = iter([])
        mock_proc.stdout.closed = False
        mock_proc.stderr = MagicMock()
        mock_proc.stderr.__iter__.return_value = iter([])
        mock_proc.stderr.closed = False
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.closed = False

        with (
            patch("ollama_gui.services.mcp_manager.shutil.which", return_value="C:\\nodejs\\npx.cmd") as mock_which,
            patch("ollama_gui.services.mcp_manager.subprocess.Popen", return_value=mock_proc) as mock_popen,
            patch.object(client, "_request", return_value={}),
            patch.object(client, "_notify"),
        ):
            client.connect()

        mock_which.assert_called_once()
        self.assertEqual(mock_popen.call_args.args[0][0], "C:\\nodejs\\npx.cmd")

        with (
            patch("ollama_gui.services.mcp_manager.os.name", "nt"),
            patch("ollama_gui.services.mcp_manager.subprocess.run") as mock_run,
        ):
            client.close()
        mock_run.assert_called_once()
        self.assertEqual(mock_run.call_args.args[0][:4], ["taskkill", "/F", "/T", "/PID"])


class TestDiscoverLocalMCPConfigs(unittest.TestCase):
    """Tests for discover_local_mcp_configs() across formats and edge cases."""

    def test_discovers_wrapped_flat_http_and_stdio_and_skips_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            wrapped_path = tmp / "antigravity.json"
            wrapped_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "fs": {
                                "command": "npx",
                                "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
                                "env": {"NODE_ENV": "production"},
                            },
                            "comfy": {
                                "url": "http://127.0.0.1:8188/mcp",
                                "headers": {"Authorization": "Bearer abc"},
                            },
                            "empty_entry": {"args": ["--foo"]},
                            "not_a_dict": "bad",
                        }
                    }
                ),
                encoding="utf-8",
            )

            flat_path = tmp / "cursor.json"
            flat_path.write_text(
                json.dumps(
                    {
                        "git": {"command": "uvx", "args": ["mcp-server-git"]},
                        "invalid_blank": {"command": "   ", "url": ""},
                    }
                ),
                encoding="utf-8",
            )

            malformed_path = tmp / "malformed.json"
            malformed_path.write_text("{not valid json", encoding="utf-8")

            non_dict_path = tmp / "list.json"
            non_dict_path.write_text(json.dumps(["a", "b"]), encoding="utf-8")

            missing_path = tmp / "does_not_exist.json"

            with (
                patch("ollama_gui.services.mcp_manager.Path.home", return_value=tmp / "fake_home"),
                patch.dict("os.environ", {"APPDATA": ""}, clear=False),
            ):
                results = discover_local_mcp_configs(
                    extra_sources=[
                        ("CustomWrapped", wrapped_path),
                        ("CustomFlat", flat_path),
                        ("Malformed", malformed_path),
                        ("NonDict", non_dict_path),
                        ("Missing", missing_path),
                    ]
                )

            self.assertEqual(len(results), 3)
            by_name = {item["name"]: item for item in results}
            self.assertEqual(set(by_name.keys()), {"fs", "comfy", "git"})

            self.assertEqual(by_name["fs"]["source"], "CustomWrapped")
            self.assertEqual(by_name["fs"]["path"], str(wrapped_path))
            self.assertEqual(by_name["fs"]["config"].transport, "stdio")
            self.assertEqual(by_name["fs"]["config"].command, "npx")
            self.assertEqual(by_name["fs"]["config"].env, {"NODE_ENV": "production"})

            self.assertEqual(by_name["comfy"]["config"].transport, "http")
            self.assertEqual(by_name["comfy"]["config"].url, "http://127.0.0.1:8188/mcp")
            self.assertEqual(by_name["comfy"]["config"].headers, {"Authorization": "Bearer abc"})

            self.assertEqual(by_name["git"]["source"], "CustomFlat")
            self.assertEqual(by_name["git"]["config"].transport, "stdio")
            self.assertEqual(by_name["git"]["config"].args, ["mcp-server-git"])

    def test_discovers_vscode_servers_key_claude_code_and_gemini_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_home = tmp / "home"
            fake_appdata = tmp / "appdata"

            vscode_path = fake_appdata / "Code" / "User" / "mcp.json"
            vscode_path.parent.mkdir(parents=True)
            vscode_path.write_text(
                json.dumps(
                    {
                        "servers": {
                            "blender": {"command": "uvx", "args": ["blender-mcp"]},
                        }
                    }
                ),
                encoding="utf-8",
            )

            claude_code_path = fake_home / ".claude.json"
            claude_code_path.parent.mkdir(parents=True)
            claude_code_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "cc-git": {"command": "uvx", "args": ["mcp-server-git"]},
                        }
                    }
                ),
                encoding="utf-8",
            )

            gemini_cli_path = fake_home / ".gemini" / "settings.json"
            gemini_cli_path.parent.mkdir(parents=True)
            gemini_cli_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "gem-http": {"url": "http://127.0.0.1:8188/mcp"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch("ollama_gui.services.mcp_manager.Path.home", return_value=fake_home),
                patch.dict("os.environ", {"APPDATA": str(fake_appdata)}, clear=False),
            ):
                results = discover_local_mcp_configs()

            by_name = {item["name"]: item for item in results}
            self.assertEqual(set(by_name.keys()), {"blender", "cc-git", "gem-http"})
            self.assertEqual(by_name["blender"]["source"], "VSCode")
            self.assertEqual(by_name["blender"]["config"].command, "uvx")
            self.assertEqual(by_name["blender"]["config"].args, ["blender-mcp"])
            self.assertEqual(by_name["cc-git"]["source"], "Claude Code")
            self.assertEqual(by_name["gem-http"]["source"], "Gemini CLI")
            self.assertEqual(by_name["gem-http"]["config"].transport, "http")


if __name__ == "__main__":
    unittest.main()
