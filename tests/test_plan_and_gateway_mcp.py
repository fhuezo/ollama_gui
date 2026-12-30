"""Unit tests for plan_tracker and APIProxyServer /mcp JSON-RPC 2.0 endpoint."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import requests

from ollama_gui.services.api_proxy import APIProxyServer, ProxyLogEntry
from ollama_gui.services.plan_tracker import (
    PlanState,
    PlanStep,
    build_plan_mode_instruction,
    format_plan_markdown,
    parse_plan_from_markdown,
)


class TestPlanTracker(unittest.TestCase):
    """Tests for PlanStep, PlanState, markdown parsing/formatting, and plan instruction."""

    def test_parse_checkboxes_and_numbered_lists(self) -> None:
        md = """
Here is the proposed plan:

- [ ] **Inspect existing config** and settings
- [x] Read `api_proxy.py`
- [X] Verify test harness
* [ ] **Add unit tests**
1. **Implement** `plan_tracker.py`
2. Wire `/mcp` endpoint
3) [x] Document changes
"""
        steps = parse_plan_from_markdown(md)
        self.assertEqual(
            steps,
            [
                PlanStep(title="Inspect existing config and settings", status="pending"),
                PlanStep(title="Read `api_proxy.py`", status="done"),
                PlanStep(title="Verify test harness", status="done"),
                PlanStep(title="Add unit tests", status="pending"),
                PlanStep(title="Implement `plan_tracker.py`", status="pending"),
                PlanStep(title="Wire `/mcp` endpoint", status="pending"),
                PlanStep(title="Document changes", status="done"),
            ],
        )

    def test_parse_ignores_fenced_code_blocks(self) -> None:
        md = """
- [ ] Real step one
```markdown
- [ ] Fake step inside backtick fence
1. Fake numbered step inside fence
```
~~~
* [ ] Fake step inside tilde fence
~~~
2. Real step two
"""
        steps = parse_plan_from_markdown(md)
        self.assertEqual(
            steps,
            [
                PlanStep(title="Real step one", status="pending"),
                PlanStep(title="Real step two", status="pending"),
            ],
        )

    def test_format_plan_markdown(self) -> None:
        plan = PlanState(
            goal="Add Plan Mode & MCP Gateway",
            steps=[
                PlanStep(title="Create plan_tracker", status="done"),
                PlanStep(title="Update api_proxy", status="pending"),
            ],
        )
        rendered = format_plan_markdown(plan)
        self.assertIn("Add Plan Mode & MCP Gateway", rendered)
        self.assertIn("- [x] Create plan_tracker", rendered)
        self.assertIn("- [ ] Update api_proxy", rendered)

    def test_build_plan_mode_instruction(self) -> None:
        inst = build_plan_mode_instruction()
        self.assertIsInstance(inst, str)
        self.assertIn("read-only", inst.lower())
        self.assertIn("approval", inst.lower())


class TestGatewayMCP(unittest.TestCase):
    """Tests for authenticated POST /mcp on APIProxyServer."""

    def setUp(self) -> None:
        self.logs: list[ProxyLogEntry] = []
        self.proxy = APIProxyServer(
            target_url_getter=lambda: "http://127.0.0.1:11434",
            on_log=self.logs.append,
        )
        self.proxy.start("127.0.0.1", 0, require_auth=True, api_key="ogui_mcp_secret")
        self.url = f"http://127.0.0.1:{self.proxy.port}/mcp"
        self.headers = {"Authorization": "Bearer ogui_mcp_secret"}

    def tearDown(self) -> None:
        self.proxy.stop()

    def test_mcp_requires_auth(self) -> None:
        resp = requests.post(
            self.url,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            timeout=5,
        )
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(self.logs[-1].note, "unauthorized")

    def test_mcp_initialize_and_notifications_initialized(self) -> None:
        init_resp = requests.post(
            self.url,
            headers=self.headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            timeout=5,
        )
        self.assertEqual(init_resp.status_code, 200)
        data = init_resp.json()
        self.assertEqual(data["id"], 1)
        self.assertEqual(data["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(data["result"]["capabilities"], {"tools": {}})
        self.assertEqual(data["result"]["serverInfo"], {"name": "ollama_gui", "version": "1.6.0"})
        self.assertEqual(self.logs[-1].note, "mcp:initialize")

        notif_resp = requests.post(
            self.url,
            headers=self.headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=5,
        )
        self.assertEqual(notif_resp.status_code, 202)
        self.assertEqual(notif_resp.content, b"")
        self.assertEqual(self.logs[-1].note, "mcp:notifications/initialized")

    def test_mcp_tools_without_handler_returns_method_not_found(self) -> None:
        resp = requests.post(
            self.url,
            headers=self.headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            timeout=5,
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["id"], 2)
        self.assertEqual(data["error"]["code"], -32601)

    def test_mcp_tools_list_and_call_with_handler(self) -> None:
        calls: list[tuple[str, dict[str, Any]]] = []

        def handler(method: str, params: dict[str, Any]) -> dict[str, Any]:
            calls.append((method, params))
            if method == "tools/list":
                return {"tools": [{"name": "ping", "description": "Ping"}]}
            if method == "tools/call":
                name = params.get("name")
                if name == "boom":
                    raise RuntimeError("boom failed")
                return {"content": [{"type": "text", "text": f"called:{name}"}], "isError": False}
            raise ValueError(f"unexpected: {method}")

        self.proxy.set_mcp_handler(handler)

        list_resp = requests.post(
            self.url,
            headers=self.headers,
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
            timeout=5,
        )
        self.assertEqual(list_resp.status_code, 200)
        self.assertEqual(list_resp.json()["result"], {"tools": [{"name": "ping", "description": "Ping"}]})

        call_resp = requests.post(
            self.url,
            headers=self.headers,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "ping", "arguments": {"x": 1}},
            },
            timeout=5,
        )
        self.assertEqual(call_resp.status_code, 200)
        self.assertEqual(
            call_resp.json()["result"],
            {"content": [{"type": "text", "text": "called:ping"}], "isError": False},
        )
        self.assertEqual(calls[1], ("tools/call", {"name": "ping", "arguments": {"x": 1}}))

        err_resp = requests.post(
            self.url,
            headers=self.headers,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "boom", "arguments": {}},
            },
            timeout=5,
        )
        self.assertEqual(err_resp.status_code, 200)
        self.assertEqual(err_resp.json()["error"]["code"], -32603)
        self.assertIn("boom failed", err_resp.json()["error"]["message"])

        unknown_resp = requests.post(
            self.url,
            headers=self.headers,
            json={"jsonrpc": "2.0", "id": 6, "method": "resources/list", "params": {}},
            timeout=5,
        )
        self.assertEqual(unknown_resp.status_code, 200)
        self.assertEqual(unknown_resp.json()["error"]["code"], -32601)

    def test_proxy_rejects_ssrf_paths_bad_content_length_and_oversized_mcp(self) -> None:
        import http.client

        # Raw HTTP request with @evil.com request-target SSRF
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=5)
        try:
            conn.request("GET", "@evil.com/api/tags", headers=self.headers)
            resp = conn.getresponse()
            self.assertEqual(resp.status, 400)
            resp.read()
        finally:
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=5)
        try:
            conn.request("GET", "http://evil.com/api/tags", headers=self.headers)
            resp = conn.getresponse()
            self.assertEqual(resp.status, 400)
            resp.read()
        finally:
            conn.close()

        # Negative Content-Length on proxy -> 400
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/tags")
            conn.putheader("Authorization", "Bearer ogui_mcp_secret")
            conn.putheader("Content-Length", "-5")
            conn.endheaders()
            resp = conn.getresponse()
            self.assertEqual(resp.status, 400)
            resp.read()
        finally:
            conn.close()

        # Oversized Content-Length on /mcp -> 413
        conn = http.client.HTTPConnection("127.0.0.1", self.proxy.port, timeout=5)
        try:
            conn.putrequest("POST", "/mcp")
            conn.putheader("Authorization", "Bearer ogui_mcp_secret")
            conn.putheader("Content-Length", str(2 * 1024 * 1024))
            conn.endheaders()
            resp = conn.getresponse()
            self.assertEqual(resp.status, 413)
            resp.read()
        finally:
            conn.close()

    def test_proxy_midstream_error_does_not_corrupt_headers(self) -> None:
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.headers = {"Content-Type": "application/json"}

        def _broken_iter(chunk_size=None):
            yield b'{"part":1}\n'
            raise requests.RequestException("midstream drop")

        fake_resp.iter_content.side_effect = _broken_iter
        ctx = MagicMock()
        ctx.__enter__.return_value = fake_resp
        ctx.__exit__.return_value = False

        with patch("ollama_gui.services.api_proxy.requests.request", return_value=ctx):
            raw = requests.get(
                f"http://127.0.0.1:{self.proxy.port}/api/tags",
                headers=self.headers,
                timeout=5,
            )
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(raw.content, b'{"part":1}\n')
        self.assertEqual(self.logs[-1].status, 502)
        self.assertEqual(self.logs[-1].note, "upstream stream error")


if __name__ == "__main__":
    unittest.main()
