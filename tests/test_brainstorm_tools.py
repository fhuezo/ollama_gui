"""Unit tests for OllamaClient.chat tools support and BrainstormToolRegistry."""

from __future__ import annotations

import base64
import io
import json
import socket
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ollama_gui.models.data_models import LocalModel
from ollama_gui.services import brainstorm_store
from ollama_gui.services.brainstorm_store import (
    IMAGE_EXTS,
    BrainstormStore,
    build_context_from_project,
    list_project_files,
)
from ollama_gui.services.brainstorm_tools import BrainstormToolRegistry
from ollama_gui.services.context_offload import ScratchOffloader
from ollama_gui.services.project_brain import ProjectBrain
from ollama_gui.services.ollama_client import OllamaClient
from ollama_gui.services.terminal_runner import CommandResult, normalize_permission_mode
from ollama_gui.utils.hardware import GPUInfo


class _FakeStreamResponse:
    def __init__(self, lines: list[dict], status_code: int = 200) -> None:
        self.status_code = status_code
        self._lines = [json.dumps(item).encode("utf-8") for item in lines]
        self.closed = False

    def iter_lines(self):
        return iter(self._lines)

    def close(self) -> None:
        self.closed = True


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

    def test_chat_and_generate_handle_none_fields_chunked_tools_and_close_on_error(self) -> None:
        client = OllamaClient(base_url="http://localhost:11434")
        resp = _FakeStreamResponse(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "thinking": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": '},
                            }
                        ],
                    }
                },
                {
                    "message": {
                        "role": "assistant",
                        "content": "ok",
                        "thinking": None,
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"a.py"}'}},
                            {"index": 1, "function": {"name": "bad", "arguments": "{not json"}},
                        ],
                    },
                    "done": True,
                },
            ]
        )
        with patch.object(client._session, "post", return_value=resp):
            res = client.chat(model="qwen3:8b", messages=[{"role": "user", "content": "hi"}])

        self.assertTrue(resp.closed)
        self.assertEqual(res["content"], "ok")
        self.assertEqual(res["thinking"], "")
        self.assertEqual(res["tool_calls"][0]["function"]["arguments"], {"path": "a.py"})
        self.assertEqual(res["tool_calls"][1]["function"]["arguments"], {})

        gen_resp = _FakeStreamResponse([{"response": None, "done": False}, {"response": "hi", "done": True}])
        with patch.object(client._session, "post", return_value=gen_resp):
            out = client.generate(model="qwen3:8b", prompt="hello")
        self.assertEqual(out, "hi")
        self.assertTrue(gen_resp.closed)

        err_resp = _FakeStreamResponse([{"error": "boom"}])
        with patch.object(client._session, "post", return_value=err_resp):
            with self.assertRaises(Exception):
                client.chat(model="qwen3:8b", messages=[{"role": "user", "content": "hi"}])
        self.assertTrue(err_resp.closed)

        pull_err = _FakeStreamResponse([{"error": "pull fail"}])
        with patch.object(client._session, "post", return_value=pull_err):
            with self.assertRaises(Exception):
                client.pull_model("missing")
        self.assertTrue(pull_err.closed)

        create_err = _FakeStreamResponse([{"error": "create fail"}])
        with patch.object(client._session, "post", return_value=create_err):
            with self.assertRaises(Exception):
                client.create_model("custom", from_model="qwen3:8b")
        self.assertTrue(create_err.closed)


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

    def test_create_and_edit_preserve_crlf_line_endings(self) -> None:
        created = self.registry.execute(
            "create_file", {"path": "crlf.txt", "content": "a\r\nb\r\n"}
        )
        self.assertTrue(created.ok)
        raw = (self.root / "crlf.txt").read_bytes()
        self.assertEqual(raw, b"a\r\nb\r\n")

        edited = self.registry.execute(
            "edit_file",
            {"path": "crlf.txt", "target": "b\r\n", "replacement": "c\r\n"},
        )
        self.assertTrue(edited.ok)
        self.assertEqual((self.root / "crlf.txt").read_bytes(), b"a\r\nc\r\n")

    def test_symlink_escape_skipped_in_list_and_search(self) -> None:
        link_path = self.root / "escape.txt"
        try:
            link_path.symlink_to(self.outside)
        except OSError:
            self.skipTest("Symlink creation not permitted in this environment")

        listed = self.registry.execute("list_project_files", {})
        self.assertTrue(listed.ok)
        self.assertNotIn("escape.txt", listed.output)

        searched = self.registry.execute("search_in_files", {"query": "secret"})
        self.assertTrue(searched.ok)
        self.assertNotIn("escape.txt", searched.output)


class TestWebTools(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = BrainstormToolRegistry(lambda: "")
        self._cfg_patcher = patch(
            "ollama_gui.services.brainstorm_tools.config.get",
            side_effect=lambda k: {"web_search_provider": "Auto (Free)", "web_search_api_key": ""}.get(k),
        )
        self._cfg_patcher.start()
        self.addCleanup(self._cfg_patcher.stop)

    def test_web_search_bing_rss_primary(self) -> None:
        bing_rss = """<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0">
          <channel>
            <item>
              <title>Example &amp;amp; &lt;b&gt;Docs&lt;/b&gt;</title>
              <link>https://example.com/docs</link>
              <description>&lt;p&gt;Helpful &amp;quot;documentation&amp;quot; snippet.&lt;/p&gt;</description>
            </item>
          </channel>
        </rss>
        """
        bing_resp = MagicMock()
        bing_resp.status_code = 200
        bing_resp.text = bing_rss
        bing_resp.raise_for_status = MagicMock()

        with (
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=bing_resp) as mock_get,
            patch("ollama_gui.services.brainstorm_tools.requests.post") as mock_post,
        ):
            res = self.registry.execute("web_search", {"query": "example docs", "max_results": 3})

        self.assertTrue(res.ok)
        self.assertEqual(res.summary, "1 web result(s) via Bing")
        self.assertIn("[Example & Docs](https://example.com/docs)", res.output)
        self.assertIn('Helpful "documentation" snippet.', res.output)
        mock_get.assert_called_once()
        mock_post.assert_not_called()
        bing_resp.close.assert_called_once()

    def test_web_search_ddg_fallback_when_bing_fails(self) -> None:
        bing_resp = MagicMock()
        bing_resp.status_code = 503
        bing_resp.raise_for_status.side_effect = RuntimeError("503 Service Unavailable")

        ddg_html = """
        <html><body>
          <div class="result">
            <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>
            <a class="result__snippet">Helpful documentation snippet.</a>
          </div>
        </body></html>
        """
        ddg_resp = MagicMock()
        ddg_resp.status_code = 200
        ddg_resp.text = ddg_html
        ddg_resp.raise_for_status = MagicMock()

        with (
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=bing_resp),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=ddg_resp),
        ):
            res = self.registry.execute("web_search", {"query": "example docs", "max_results": 3})

        self.assertTrue(res.ok)
        self.assertEqual(res.summary, "1 web result(s) via DuckDuckGo")
        self.assertIn("[Example Docs](https://example.com/docs)", res.output)
        self.assertIn("Helpful documentation snippet.", res.output)
        bing_resp.close.assert_called_once()
        ddg_resp.close.assert_called_once()

    def test_web_search_ddg_202_skipped_and_wikipedia_fallback(self) -> None:
        ddg_202 = MagicMock()
        ddg_202.status_code = 202
        ddg_202.text = (
            '<div class="result"><a class="result__a" href="https://bad.example">Challenge</a></div>'
        )
        ddg_202.raise_for_status = MagicMock()

        wiki_resp = MagicMock()
        wiki_resp.status_code = 200
        wiki_resp.raise_for_status = MagicMock()
        wiki_resp.json.return_value = [
            "banana",
            ["Banana", "Banana split"],
            ["Edible fruit produced by Musa.", "Ice cream dessert."],
            ["https://en.wikipedia.org/wiki/Banana", "https://en.wikipedia.org/wiki/Banana_split"],
        ]

        with (
            patch(
                "ollama_gui.services.brainstorm_tools.requests.get",
                side_effect=[RuntimeError("Bing timeout"), wiki_resp],
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=ddg_202),
        ):
            res = self.registry.execute("web_search", {"query": "banana", "max_results": 2})

        self.assertTrue(res.ok)
        self.assertEqual(res.summary, "2 web result(s) via Wikipedia")
        self.assertIn("[Banana](https://en.wikipedia.org/wiki/Banana)", res.output)
        self.assertIn("Edible fruit produced by Musa.", res.output)
        self.assertNotIn("bad.example", res.output)
        ddg_202.close.assert_called_once()
        wiki_resp.close.assert_called_once()

    def test_web_search_all_providers_fail_vs_zero_results(self) -> None:
        ddg_202 = MagicMock()
        ddg_202.status_code = 202
        ddg_202.raise_for_status = MagicMock()

        with (
            patch(
                "ollama_gui.services.brainstorm_tools.requests.get",
                side_effect=[RuntimeError("Bing down"), RuntimeError("Wiki down")],
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=ddg_202),
        ):
            fail_res = self.registry.execute("web_search", {"query": "banana"})

        self.assertFalse(fail_res.ok)
        self.assertEqual(fail_res.summary, "Search failed")
        self.assertIn("Bing RSS", fail_res.output)
        self.assertIn("HTTP 202", fail_res.output)
        self.assertIn("Wiki down", fail_res.output)

        empty_bing = MagicMock(status_code=200, text="<rss><channel></channel></rss>")
        empty_ddg = MagicMock(status_code=200, text="<html><body></body></html>")
        empty_wiki = MagicMock(status_code=200)
        empty_wiki.json.return_value = ["zzzxxyy", [], [], []]

        with (
            patch(
                "ollama_gui.services.brainstorm_tools.requests.get",
                side_effect=[empty_bing, empty_wiki],
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=empty_ddg),
        ):
            zero_res = self.registry.execute("web_search", {"query": "zzzxxyy"})

        self.assertTrue(zero_res.ok)
        self.assertEqual(zero_res.summary, "0 results")

    def test_is_poisoned_search_results_heuristics(self) -> None:
        # Poisoned Bing honeypot results (Google Translate / Classroom / Microsoft Login)
        honeypot_items = [
            {"title": "Google Translate", "url": "https://translate.google.com/", "snippet": "Translate text"},
            {"title": "Google Classroom", "url": "https://classroom.google.com/", "snippet": "Sign in"},
            {"title": "Microsoft Account", "url": "https://account.microsoft.com/", "snippet": "Manage account"},
            {"title": "Sign in", "url": "https://login.microsoftonline.com/", "snippet": "Login"},
        ]
        self.assertTrue(
            BrainstormToolRegistry._is_poisoned_search_results("Juxtappose design app", honeypot_items)
        )

        # Unrelated junk results (Tyson Chicken Strips / NMSU) with zero query overlap
        unrelated_items = [
            {"title": "Tyson Crispy Chicken Strips", "url": "https://www.tyson.com/products", "snippet": "Delicious frozen chicken"},
            {"title": "New Mexico State University", "url": "https://nmsu.edu/", "snippet": "Aggies campus directory"},
        ]
        self.assertTrue(
            BrainstormToolRegistry._is_poisoned_search_results("Juxtappose", unrelated_items)
        )

        # Real matching result is accepted
        real_items = [
            {"title": "Juxtappose — Visual Moodboards", "url": "https://juxtappose.app/", "snippet": "Design comparison tool"}
        ]
        self.assertFalse(
            BrainstormToolRegistry._is_poisoned_search_results("Juxtappose", real_items)
        )

        # Query explicitly asking for Google Translate is NOT flagged as honeypot
        self.assertFalse(
            BrainstormToolRegistry._is_poisoned_search_results("google translate", honeypot_items[:2])
        )

        # Empty / punctuation-only, short, and stopword queries are handled safely
        self.assertFalse(BrainstormToolRegistry._is_poisoned_search_results("", unrelated_items))
        self.assertFalse(BrainstormToolRegistry._is_poisoned_search_results("???", unrelated_items))
        self.assertFalse(
            BrainstormToolRegistry._is_poisoned_search_results(
                "uv",
                [{"title": "uv — Python package manager", "url": "https://docs.astral.sh/uv/", "snippet": "Fast"}],
            )
        )
        self.assertFalse(
            BrainstormToolRegistry._is_poisoned_search_results(
                "best free tool",
                [{"title": "Free Developer Tool", "url": "https://example.com/", "snippet": "Guide"}],
            )
        )
        self.assertFalse(BrainstormToolRegistry._is_poisoned_search_results("Juxtappose", []))

    def test_web_search_bing_poisoned_fallback_and_filtered_error(self) -> None:
        poisoned_bing_rss = """<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0"><channel>
          <item><title>Google Translate</title><link>https://translate.google.com/</link><description>Translate</description></item>
          <item><title>Google Classroom</title><link>https://classroom.google.com/</link><description>Classroom</description></item>
          <item><title>Microsoft Login</title><link>https://login.microsoftonline.com/</link><description>Sign in</description></item>
        </channel></rss>
        """
        bing_resp = MagicMock(status_code=200, text=poisoned_bing_rss)
        ddg_202 = MagicMock(status_code=202)
        wiki_empty = MagicMock(status_code=200)
        wiki_empty.json.return_value = ["Juxtappose", [], [], []]

        with (
            patch("ollama_gui.services.brainstorm_tools.requests.get", side_effect=[bing_resp, wiki_empty]),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=ddg_202),
        ):
            res = self.registry.execute("web_search", {"query": "Juxtappose"})

        self.assertFalse(res.ok)
        self.assertEqual(res.summary, "Unrelated results filtered")
        self.assertIn("Juxtappose", res.output)
        self.assertIn("Tavily", res.output)
        self.assertIn("Serper", res.output)
        bing_resp.close.assert_called_once()
        ddg_202.close.assert_called_once()
        wiki_empty.close.assert_called_once()

    def test_web_search_api_providers_success_env_fallback_and_error_redaction(self) -> None:
        # 1. Tavily success
        tavily_resp = MagicMock(status_code=200)
        tavily_resp.json.return_value = {
            "results": [{"title": "Tavily Hit", "url": "https://tavily.example/1", "content": "Snippet T"}]
        }
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Tavily", "web_search_api_key": "tvly-secret-123"}.get(k),
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=tavily_resp) as mock_post,
        ):
            res_t = self.registry.execute("web_search", {"query": "juxtappose", "max_results": 4})
        self.assertTrue(res_t.ok)
        self.assertEqual(res_t.summary, "1 web result(s) via Tavily")
        self.assertIn("[Tavily Hit](https://tavily.example/1)", res_t.output)
        self.assertEqual(mock_post.call_args.kwargs["json"]["api_key"], "tvly-secret-123")
        tavily_resp.close.assert_called_once()

        # 2. Serper (Google) via env var fallback
        serper_resp = MagicMock(status_code=200)
        serper_resp.json.return_value = {
            "organic": [{"title": "Serper Hit", "link": "https://serper.example/1", "snippet": "Snippet S"}]
        }
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Serper (Google)", "web_search_api_key": ""}.get(k),
            ),
            patch.dict("os.environ", {"SERPER_API_KEY": "serper-env-key"}),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=serper_resp) as mock_post,
        ):
            res_s = self.registry.execute("web_search", {"query": "juxtappose", "max_results": 3})
        self.assertTrue(res_s.ok)
        self.assertEqual(res_s.summary, "1 web result(s) via Serper (Google)")
        self.assertEqual(mock_post.call_args.kwargs["headers"]["X-API-KEY"], "serper-env-key")
        serper_resp.close.assert_called_once()

        # 3. Brave GET success
        brave_resp = MagicMock(status_code=200)
        brave_resp.json.return_value = {
            "web": {"results": [{"title": "Brave Hit", "url": "https://brave.example/1", "description": "Snippet B"}]}
        }
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Brave", "web_search_api_key": "brave-key-1"}.get(k),
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=brave_resp) as mock_get,
        ):
            res_b = self.registry.execute("web_search", {"query": "juxtappose", "max_results": 2})
        self.assertTrue(res_b.ok)
        self.assertEqual(res_b.summary, "1 web result(s) via Brave")
        self.assertEqual(mock_get.call_args.kwargs["headers"]["X-Subscription-Token"], "brave-key-1")
        brave_resp.close.assert_called_once()

        # 4. Ollama Web POST success
        ollama_resp = MagicMock(status_code=200)
        ollama_resp.json.return_value = {
            "results": [{"title": "Ollama Hit", "url": "https://ollama.example/1", "content": "Snippet O"}]
        }
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Ollama Web", "web_search_api_key": "oll-key-1"}.get(k),
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=ollama_resp) as mock_post,
        ):
            res_o = self.registry.execute("web_search", {"query": "juxtappose", "max_results": 2})
        self.assertTrue(res_o.ok)
        self.assertEqual(res_o.summary, "1 web result(s) via Ollama Web")
        self.assertEqual(mock_post.call_args.kwargs["headers"]["Authorization"], "Bearer oll-key-1")
        ollama_resp.close.assert_called_once()

        # 5. API error falls back to Bing RSS and never leaks api_key even if exception contains it
        err_resp = MagicMock(status_code=401)
        err_resp.raise_for_status.side_effect = RuntimeError("Unauthorized key=super-secret-token")
        bing_ok = MagicMock(
            status_code=200,
            text="<rss><channel><item><title>Juxtappose Home</title><link>https://juxtappose.app/</link><description>Official</description></item></channel></rss>",
        )
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Tavily", "web_search_api_key": "super-secret-token"}.get(k),
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", return_value=err_resp),
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=bing_ok),
        ):
            res_fb = self.registry.execute("web_search", {"query": "Juxtappose"})
        self.assertTrue(res_fb.ok)
        self.assertEqual(res_fb.summary, "1 web result(s) via Bing")
        err_resp.close.assert_called_once()

        # If Bing also fails, error detail must redact api_key
        with (
            patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: {"web_search_provider": "Tavily", "web_search_api_key": "super-secret-token"}.get(k),
            ),
            patch("ollama_gui.services.brainstorm_tools.requests.post", side_effect=[err_resp, RuntimeError("DDG down")]),
            patch("ollama_gui.services.brainstorm_tools.requests.get", side_effect=[RuntimeError("Bing down"), RuntimeError("Wiki down")]),
        ):
            res_all_err = self.registry.execute("web_search", {"query": "Juxtappose"})
        self.assertFalse(res_all_err.ok)
        self.assertNotIn("super-secret-token", res_all_err.output)
        self.assertIn("***", res_all_err.output)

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
        public_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

        with (
            patch("ollama_gui.services.brainstorm_tools.socket.getaddrinfo", return_value=public_addr),
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=fake_resp),
        ):
            res = self.registry.execute(
                "fetch_webpage", {"url": "https://example.com/page", "max_chars": 120}
            )

        self.assertTrue(res.ok)
        self.assertIn("Main readable content here.", res.output)
        self.assertNotIn("alert(1)", res.output)
        self.assertNotIn("Menu Item", res.output)
        self.assertNotIn("Copyright 2026", res.output)
        self.assertNotIn("Enable JS", res.output)

    def test_fetch_webpage_caps_bytes_and_rejects_binary_content_type(self) -> None:
        pdf_resp = MagicMock()
        pdf_resp.headers = {"Content-Type": "application/pdf"}
        pdf_resp.raise_for_status = MagicMock()
        public_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        with (
            patch("ollama_gui.services.brainstorm_tools.socket.getaddrinfo", return_value=public_addr),
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=pdf_resp),
        ):
            res_pdf = self.registry.execute("fetch_webpage", {"url": "https://example.com/doc.pdf"})
        self.assertFalse(res_pdf.ok)
        self.assertIn("Content-Type", res_pdf.output)
        pdf_resp.close.assert_called_once()

        big_resp = MagicMock()
        big_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        big_resp.encoding = "utf-8"
        big_resp.raise_for_status = MagicMock()
        big_resp.iter_content.return_value = [b"<p>" + b"A" * (1024 * 1024), b"B" * (2 * 1024 * 1024) + b"</p>"]
        with (
            patch("ollama_gui.services.brainstorm_tools.socket.getaddrinfo", return_value=public_addr),
            patch("ollama_gui.services.brainstorm_tools.requests.get", return_value=big_resp),
        ):
            res_big = self.registry.execute("fetch_webpage", {"url": "https://example.com/big", "max_chars": 200})
        self.assertTrue(res_big.ok)
        big_resp.close.assert_called_once()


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
        self.assertIn("discover_local_mcp_servers", names)
        self.assertIn("list_ollama_models", names)

        plan_names = [s["function"]["name"] for s in self.registry.get_ollama_tools(plan_mode=True)]
        self.assertIn("discover_local_mcp_servers", plan_names)

        listed = self.registry.execute("list_mcp_servers")
        self.assertTrue(listed.ok)
        self.assertIn("demo", listed.output)

        discovered_items = [
            {
                "source": "VSCode",
                "path": "C:/Users/me/AppData/Roaming/Code/User/mcp.json",
                "name": "blender",
                "config": SimpleNamespace(transport="stdio", command="uvx", args=["blender-mcp"], url=""),
            },
            {
                "source": "Antigravity",
                "path": "C:/Users/me/.gemini/antigravity/mcp_config.json",
                "name": "demo",
                "config": SimpleNamespace(transport="http", command="", args=[], url="http://127.0.0.1:9000/mcp"),
            },
        ]
        with patch("ollama_gui.services.brainstorm_tools.discover_local_mcp_configs", return_value=discovered_items):
            disc = self.registry.execute("discover_local_mcp_servers")
        self.assertTrue(disc.ok)
        self.assertIn("2 local MCP server(s) discovered", disc.summary)
        self.assertIn("| VSCode | blender | stdio | `uvx blender-mcp` | Not added |", disc.output)
        self.assertIn("| Antigravity | demo | http | `http://127.0.0.1:9000/mcp` | Already added |", disc.output)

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
        self.assertNotIn("discover_local_mcp_servers", names)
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
                stop_event=None,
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
            "delegate_to_model",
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
        second_msgs = mock_client.chat.call_args_list[1].kwargs["messages"]
        tool_msgs = [m for m in second_msgs if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].get("tool_name"), "read_file")

    def test_delegate_to_model_passes_stop_event(self) -> None:
        stop_ev = threading.Event()
        mock_client = MagicMock()
        mock_client.chat.return_value = {
            "content": "Delegated response.",
            "thinking": "",
            "tool_calls": [],
            "meta": {},
            "aborted": False,
        }
        app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            stop_event_getter=lambda: stop_ev,
        )
        res = reg.execute(
            "delegate_to_model",
            {"model": "qwen3:8b", "prompt": "Check status"},
        )
        self.assertTrue(res.ok)
        mock_client.chat.assert_called_once_with(
            model="qwen3:8b",
            messages=[{"role": "user", "content": "Check status"}],
            think=None,
            stop_event=stop_ev,
        )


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

        # MCP tool, unload_ollama_model, and SENSITIVE_CONFIG_TOOLS prompt under auto
        mcp_res = reg.execute("mcp__demo__ping", {})
        self.assertFalse(mcp_res.ok)
        self.assertEqual(mcp_res.summary, "Denied by user (mcp__demo__ping)")

        unload_res = reg.execute("unload_ollama_model", {"name": "qwen3:8b"})
        self.assertFalse(unload_res.ok)
        self.assertEqual(unload_res.summary, "Denied by user (unload_ollama_model)")

        add_res = reg.execute("add_mcp_server", {"name": "s1", "command": "npx"})
        self.assertFalse(add_res.ok)
        self.assertEqual(add_res.summary, "Denied by user (add_mcp_server)")

        upd_res = reg.execute("update_model_settings", {"model": "qwen3:8b", "num_ctx": 8192})
        self.assertFalse(upd_res.ok)
        self.assertEqual(upd_res.summary, "Denied by user (update_model_settings)")
        self.assertEqual(approval_cb.call_count, 4)

    def test_fail_closed_without_approval_callback_and_request_review_covers_all_mutating(self) -> None:
        reg_no_cb = BrainstormToolRegistry(
            lambda: str(self.root),
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=None,
        )
        denied = reg_no_cb.execute("create_file", {"path": "x.txt", "content": "hi"})
        self.assertFalse(denied.ok)
        self.assertIn("no approval callback", denied.output)
        self.assertFalse((self.root / "x.txt").exists())

        approval_cb = MagicMock(return_value=False)
        mock_client = MagicMock()
        mock_client.chat.return_value = {"content": "ok", "tool_calls": [], "aborted": False}
        app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
        reg_rev = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=approval_cb,
            active_model_getter=lambda: "qwen3:8b",
        )
        for tool_name, args in (
            ("remember_decision", {"note": "test"}),
            ("load_ollama_model", {"name": "qwen3:8b"}),
            ("unload_ollama_model", {"name": "qwen3:8b"}),
            ("delegate_to_model", {"model": "qwen3:8b", "prompt": "hi"}),
        ):
            r = reg_rev.execute(tool_name, args)
            self.assertFalse(r.ok, msg=tool_name)
            self.assertIn("Denied by user", r.summary)

        # Read-only run_subagent is allowed without prompting
        sub = reg_rev.execute("run_subagent", {"role": "Reader", "task": "Summarize"})
        self.assertTrue(sub.ok)
        self.assertEqual(approval_cb.call_count, 4)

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


class TestV190OffloadingGuideAndSettingsTools(unittest.TestCase):
    """Verify v1.9.0 scratch offloading, guide, and permission-gated Brainstorm settings tools."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        self.scratch_dir = Path(self._tmp.name) / "scratch"
        self.offloader = ScratchOffloader(
            base_dir=self.scratch_dir,
            threshold_chars=120,
            preview_chars=60,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_offloading_oversized_and_passthrough_small_plus_scratch_tools(self) -> None:
        (self.root / "small.txt").write_text("short line\n", encoding="utf-8")
        big_lines = [f"line {i:03d}: alpha beta gamma delta" for i in range(1, 35)]
        big_lines[19] = "line 020: NEEDLE_FOUND_HERE"
        (self.root / "big.txt").write_text("\n".join(big_lines) + "\n", encoding="utf-8")

        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            scratch_offloader=self.offloader,
        )

        # Small output passes through untouched
        small_res = reg.execute("read_file", {"path": "small.txt"})
        self.assertTrue(small_res.ok)
        self.assertNotIn("[offloaded:", small_res.summary)
        self.assertIn("short line", small_res.output)
        self.assertFalse(self.scratch_dir.exists())

        # Oversized output is offloaded and inspectable via read_scratch / search_scratch
        big_res = reg.execute("read_file", {"path": "big.txt"})
        self.assertTrue(big_res.ok)
        self.assertIn("[offloaded:", big_res.summary)
        self.assertIn("scratch_id=", big_res.output)
        scratch_id = big_res.summary.split("[offloaded:", 1)[1].rstrip("]")

        read_sc = reg.execute(
            "read_scratch",
            {"scratch_id": scratch_id, "start_line": 18, "end_line": 22},
        )
        self.assertTrue(read_sc.ok)
        self.assertIn("NEEDLE_FOUND_HERE", read_sc.output)

        search_sc = reg.execute(
            "search_scratch",
            {"scratch_id": scratch_id, "query": "NEEDLE_FOUND"},
        )
        self.assertTrue(search_sc.ok)
        self.assertIn("NEEDLE_FOUND_HERE", search_sc.output)

    def test_get_brainstorm_guide_topics_and_schema_availability(self) -> None:
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            scratch_offloader=self.offloader,
        )
        names = {s["function"]["name"] for s in reg.get_ollama_tools(include_self=False, plan_mode=True)}
        self.assertIn("read_scratch", names)
        self.assertIn("search_scratch", names)
        self.assertIn("get_brainstorm_guide", names)

        noise = reg.execute("get_brainstorm_guide", {"topic": "noise"})
        self.assertTrue(noise.ok)
        self.assertIn("vad_prob", noise.output)

        all_guide = reg.execute("get_brainstorm_guide", {"topic": "all"})
        self.assertTrue(all_guide.ok)
        self.assertIn("Noisy Rooms", all_guide.output)
        self.assertIn("Call Mode", all_guide.output)

        bad = reg.execute("get_brainstorm_guide", {"topic": "nonexistent_topic"})
        self.assertFalse(bad.ok)
        self.assertIn("Unknown guide topic", bad.output)

    def test_get_and_update_brainstorm_settings_validation_and_permissions(self) -> None:
        fake_cfg = {
            "brainstorm_vad_prob": 0.45,
            "brainstorm_silence_sec": 0.9,
            "brainstorm_barge_in": True,
            "brainstorm_kokoro_voice": "af_heart",
            "brainstorm_speed": 1.1,
            "brainstorm_whisper_model": "small.en",
            "brainstorm_chimes": True,
            "brainstorm_voice_sync": True,
            "brainstorm_hands_free": True,
            "brainstorm_smart_turn": True,
            "local_permissions": "auto",
            "web_search_provider": "Tavily",
            "web_search_api_key": "secret-tavily-key-999",
        }
        cb_calls: list[dict] = []
        approval_cb = MagicMock(return_value=True)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            scratch_offloader=ScratchOffloader(base_dir=self.scratch_dir),
            permission_mode_getter=lambda: fake_cfg["local_permissions"],
            tool_approval_cb=approval_cb,
            brainstorm_settings_cb=lambda updates: cb_calls.append(dict(updates)),
        )

        # Plan mode omits update_brainstorm_settings but keeps get_brainstorm_settings
        plan_names = {s["function"]["name"] for s in reg.get_ollama_tools(plan_mode=True)}
        self.assertIn("get_brainstorm_settings", plan_names)
        self.assertNotIn("update_brainstorm_settings", plan_names)

        with patch("ollama_gui.services.brainstorm_tools.config.get", side_effect=lambda k: fake_cfg.get(k)), \
             patch("ollama_gui.services.brainstorm_tools.config.save", side_effect=lambda u: fake_cfg.update(u)) as mock_save:
            got = reg.execute("get_brainstorm_settings")
            self.assertTrue(got.ok)
            self.assertNotIn("secret-tavily-key-999", got.output)
            self.assertNotIn("web_search_api_key", got.output)
            parsed = json.loads(got.output)
            self.assertEqual(parsed["current"]["brainstorm_vad_prob"], 0.45)
            self.assertIs(parsed["current"]["brainstorm_smart_turn"], True)
            self.assertEqual(parsed["current"]["web_search_provider"], "Tavily")
            self.assertTrue(parsed["current"]["web_search_has_key"])
            self.assertIn("af_heart", parsed["valid_options"]["kokoro_voice"])
            self.assertIn("small.en", parsed["valid_options"]["whisper_model"])
            self.assertEqual(parsed["valid_options"]["smart_turn"], "boolean")
            approval_cb.assert_not_called()

            # Valid update under auto -> prompts approval, saves, and fires callback
            upd = reg.execute(
                "update_brainstorm_settings",
                {
                    "vad_prob": 0.65,
                    "silence_sec": 1.2,
                    "barge_in": False,
                    "kokoro_voice": "am_michael",
                    "speed": 1.0,
                    "whisper_model": "base.en",
                    "chimes": False,
                    "voice_sync": False,
                    "hands_free": True,
                    "smart_turn": False,
                    "local_permissions": "turbo",
                },
            )
            self.assertTrue(upd.ok)
            approval_cb.assert_called_once()
            mock_save.assert_called_once()
            expected_updates = {
                "brainstorm_vad_prob": 0.65,
                "brainstorm_silence_sec": 1.2,
                "brainstorm_barge_in": False,
                "brainstorm_kokoro_voice": "am_michael",
                "brainstorm_speed": 1.0,
                "brainstorm_whisper_model": "base.en",
                "brainstorm_chimes": False,
                "brainstorm_voice_sync": False,
                "brainstorm_hands_free": True,
                "brainstorm_smart_turn": False,
                "local_permissions": "turbo",
            }
            self.assertEqual(cb_calls, [expected_updates])
            self.assertIn("brainstorm_vad_prob: 0.65", upd.output)

            # Invalid enum or out-of-range float rejected without calling save/cb
            bad_vad = reg.execute("update_brainstorm_settings", {"vad_prob": 0.99})
            self.assertFalse(bad_vad.ok)
            self.assertIn("0.2", bad_vad.output)

            bad_voice = reg.execute("update_brainstorm_settings", {"kokoro_voice": "unknown_voice"})
            self.assertFalse(bad_voice.ok)
            self.assertIn("Invalid kokoro_voice", bad_voice.output)

            bad_perm = reg.execute("update_brainstorm_settings", {"local_permissions": "root"})
            self.assertFalse(bad_perm.ok)
            self.assertIn("Invalid local_permissions", bad_perm.output)

            self.assertEqual(mock_save.call_count, 1)

        # Denied under request_review
        deny_cb = MagicMock(return_value=False)
        reg_deny = BrainstormToolRegistry(
            lambda: str(self.root),
            scratch_offloader=self.offloader,
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=deny_cb,
            brainstorm_settings_cb=lambda u: cb_calls.append(dict(u)),
        )
        with patch("ollama_gui.services.brainstorm_tools.config.save") as mock_save_deny:
            denied = reg_deny.execute("update_brainstorm_settings", {"vad_prob": 0.55})
            self.assertFalse(denied.ok)
            self.assertEqual(denied.summary, "Denied by user (update_brainstorm_settings)")
            mock_save_deny.assert_not_called()


class TestBrainSecurityBombGuardAndFilesExplorer(unittest.TestCase):
    """Regression tests for Project Brain tool gating, image guards, and Files explorer images."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        self.brain = ProjectBrain(str(self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_save_brain_artifact_requires_approval_under_request_review_and_tainted_sensitive(self) -> None:
        approval_cb = MagicMock(return_value=False)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            permission_mode_getter=lambda: "request_review",
            tool_approval_cb=approval_cb,
            brain_getter=lambda: self.brain,
        )
        denied = reg.execute("save_brain_artifact", {"title": "Spec", "content": "body"})
        self.assertFalse(denied.ok)
        self.assertIn("Denied", denied.summary)
        approval_cb.assert_called_once()

        # Under turbo mode + web taint, save_brain_artifact is elevated to tainted_sensitive
        approval_cb.reset_mock()
        reg_turbo = BrainstormToolRegistry(
            lambda: str(self.root),
            permission_mode_getter=lambda: "turbo",
            tool_approval_cb=approval_cb,
            brain_getter=lambda: self.brain,
            thread_id_getter=lambda: "thread_99",
        )
        reg_turbo.mark_web_tainted("web_search:test")
        tainted_denied = reg_turbo.execute("save_brain_artifact", {"title": "Spec", "content": "body"})
        self.assertFalse(tainted_denied.ok)
        approval_cb.assert_called_once()
        self.assertIn("web taint active", approval_cb.call_args.args[1])

        # When approved, thread_id is persisted on the saved artifact
        approval_cb.return_value = True
        ok_res = reg_turbo.execute("save_brain_artifact", {"title": "Spec", "content": "body"})
        self.assertTrue(ok_res.ok)
        arts = self.brain.list_assets(kind="artifact", thread_id="thread_99")
        self.assertEqual(len(arts), 1)

    def test_save_brain_artifact_and_view_image_excluded_from_run_subagent(self) -> None:
        for scope in ("workspace", "web"):
            mock_client = MagicMock()
            mock_client.chat.return_value = {"content": "done", "tool_calls": [], "aborted": False}
            app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
            reg = BrainstormToolRegistry(
                lambda: str(self.root),
                app=app,
                active_model_getter=lambda: "qwen3:8b",
                brain_getter=lambda: self.brain,
            )
            res = reg.execute(
                "run_subagent",
                {"role": "Auditor", "task": "Inspect", "scope": scope},
            )
            self.assertTrue(res.ok, msg=scope)
            tool_names = {
                t["function"]["name"]
                for t in mock_client.chat.call_args.kwargs["tools"]
            }
            self.assertNotIn("save_brain_artifact", tool_names, msg=scope)
            self.assertNotIn("view_image", tool_names, msg=scope)

    def test_view_image_rejects_oversized_bytes_and_pixels(self) -> None:
        from PIL import Image

        img_path = self.root / "sample.png"
        Image.new("RGB", (40, 40), (10, 20, 30)).save(img_path, format="PNG")
        reg = BrainstormToolRegistry(lambda: str(self.root), brain_getter=lambda: self.brain)

        # > 25 MB rejected before opening
        target_resolved = img_path.resolve()
        big_stat = MagicMock()
        big_stat.st_mode = stat.S_IFREG | 0o644
        big_stat.st_size = 26 * 1024 * 1024
        real_stat = Path.stat

        def _fake_stat(p: Path, *args, **kwargs):
            if p == target_resolved:
                return big_stat
            return real_stat(p, *args, **kwargs)

        with patch.object(Path, "stat", _fake_stat):
            res_bytes = reg.execute("view_image", {"target": "sample.png"})
        self.assertFalse(res_bytes.ok)
        self.assertIn("25 MB", res_bytes.output)

        # > 40 MP rejected before copy/decode
        fake_im = MagicMock()
        fake_im.size = (8000, 6000)
        fake_ctx = MagicMock()
        fake_ctx.__enter__.return_value = fake_im
        fake_ctx.__exit__.return_value = False
        with patch("PIL.Image.open", return_value=fake_ctx):
            res_px = reg.execute("view_image", {"target": "sample.png"})
        self.assertFalse(res_px.ok)
        self.assertIn("40,000,000", res_px.output)
        fake_im.copy.assert_not_called()

    def test_read_brain_asset_exempt_from_offload_and_truncates_single_long_line(self) -> None:
        scratch_dir = Path(self._tmp.name) / "scratch"
        offloader = ScratchOffloader(base_dir=scratch_dir, threshold_chars=120, preview_chars=60)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            scratch_offloader=offloader,
            brain_getter=lambda: self.brain,
        )
        long_json = '{"data":"' + ("x" * 15000) + '"}'
        asset = self.brain.save_file_content("minified.json", long_json)

        res = reg.execute("read_brain_asset", {"asset_id": asset.id, "start_line": 1, "end_line": 50})
        self.assertTrue(res.ok)
        self.assertNotIn("[offloaded:", res.summary)
        self.assertFalse(scratch_dir.exists())
        self.assertIn("1: {\"data\":\"", res.output)
        self.assertIn("[line truncated]", res.output)
        self.assertIn("[Output capped at 12000 chars", res.output)
        self.assertLessEqual(len(res.output), 12000)

    def test_list_project_files_includes_images_and_context_emits_view_image_stub(self) -> None:
        self.assertEqual(
            IMAGE_EXTS,
            frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}),
        )
        self.assertIs(brainstorm_store._IMAGE_EXTS, IMAGE_EXTS)

        (self.root / "code.py").write_text("print('hi')\n", encoding="utf-8")
        (self.root / "assets").mkdir()
        for fname in ("icon.png", "photo.jpg", "banner.webp"):
            (self.root / "assets" / fname).write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        (self.root / "app.exe").write_bytes(b"MZ\x00")

        files = list_project_files(str(self.root))
        self.assertIn("code.py", files)
        self.assertIn("assets/icon.png", files)
        self.assertIn("assets/photo.jpg", files)
        self.assertIn("assets/banner.webp", files)
        self.assertNotIn("app.exe", files)

        ctx_md, included = build_context_from_project(
            str(self.root),
            pinned_files=["code.py", "assets/icon.png"],
            max_chars=4000,
        )
        self.assertIn("assets/icon.png", included)
        self.assertIn('[Image file: assets/icon.png (', ctx_md)
        self.assertIn('use view_image("assets/icon.png") to inspect visually]', ctx_md)
        self.assertNotIn("\x89PNG", ctx_md)

    def test_update_thread_auto_title_prefers_display_text(self) -> None:
        store = BrainstormStore(store_file=Path(self._tmp.name) / "threads.json")
        t = store.create_thread(project_path=str(self.root))
        updated = store.update_thread(
            t.id,
            messages=[
                {
                    "role": "user",
                    "display_text": "Refactor the auth middleware",
                    "content": "[Project Brain saved references]\n- [id=img_1] mock.png\n\nRefactor the auth middleware",
                }
            ],
        )
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated.title, "Refactor the auth middleware")

        t2 = store.create_thread(project_path=str(self.root))
        updated2 = store.update_thread(
            t2.id,
            messages=[{"role": "user", "content": "Fallback plain prompt"}],
        )
        assert updated2 is not None
        self.assertEqual(updated2.title, "Fallback plain prompt")


class TestV230PresetsSubagentsAndMcpConnect(unittest.TestCase):
    """Tests for v2.3.0 preset-driven subagents, switch_preset, MCP connect, scoping, and image capture."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        (self.root / "main.py").write_text("print('ok')\n", encoding="utf-8")
        self.brain = ProjectBrain(str(self.root))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_png_b64(self, size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (20, 120, 220)) -> str:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def test_run_subagent_with_coding_preset_passes_options_think_and_guidance(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.return_value = {
            "content": "Reviewed main.py.",
            "tool_calls": [],
            "aborted": False,
        }
        app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            active_model_getter=lambda: "qwen3:8b",
            model_thinking_levels_getter=lambda _m: ["low", "medium", "high"],
        )

        with patch("ollama_gui.services.brainstorm_presets.config.get_custom_presets", return_value={}):
            res = reg.execute(
                "run_subagent",
                {
                    "role": "Code Auditor",
                    "task": "Inspect main.py",
                    "preset": "coding",
                },
            )
            self.assertTrue(res.ok)
            kwargs = mock_client.chat.call_args.kwargs
            self.assertEqual(kwargs["think"], "high")
            self.assertEqual(
                kwargs["options"],
                {"temperature": 0.2, "top_p": 0.90, "repeat_penalty": 1.05},
            )
            sys_msg = kwargs["messages"][0]["content"]
            self.assertIn("surgical diffs", sys_msg)

            # Explicit effort & temperature override preset defaults
            res2 = reg.execute(
                "run_subagent",
                {
                    "role": "Code Auditor",
                    "task": "Inspect main.py",
                    "preset": "coding",
                    "effort": "low",
                    "temperature": 1.4,
                },
            )
            self.assertTrue(res2.ok)
            kwargs2 = mock_client.chat.call_args.kwargs
            self.assertEqual(kwargs2["think"], "low")
            self.assertEqual(kwargs2["options"]["temperature"], 1.4)

    def test_run_subagent_visual_artist_workspace_vision_and_web_quarantine(self) -> None:
        from PIL import Image

        img_path = self.root / "render.png"
        Image.new("RGB", (40, 30), (200, 40, 40)).save(img_path, format="PNG")

        # 1. workspace + visual_artist + vision-capable model -> view_image allowed & images forwarded
        mock_client = MagicMock()
        mock_client.chat.side_effect = [
            {
                "content": "",
                "tool_calls": [{"function": {"name": "view_image", "arguments": {"target": "render.png"}}}],
                "aborted": False,
            },
            {
                "content": "Lighting looks balanced.",
                "tool_calls": [],
                "aborted": False,
            },
        ]
        app = SimpleNamespace(model_manager=MagicMock(), client=mock_client)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            app=app,
            active_model_getter=lambda: "qwen3-vl:8b",
            brain_getter=lambda: self.brain,
            model_thinking_levels_getter=lambda _m: ["low", "medium", "high"],
            model_supports_vision_getter=lambda _m: True,
        )
        with patch("ollama_gui.services.brainstorm_presets.config.get_custom_presets", return_value={}):
            res = reg.execute(
                "run_subagent",
                {
                    "role": "Art Critic",
                    "task": "Critique render.png",
                    "scope": "workspace",
                    "preset": "visual_artist",
                },
            )
        self.assertTrue(res.ok)
        self.assertIn("Lighting looks balanced.", res.output)
        first_tools = {t["function"]["name"] for t in mock_client.chat.call_args_list[0].kwargs["tools"]}
        self.assertIn("view_image", first_tools)
        self.assertNotIn("save_brain_artifact", first_tools)
        self.assertNotIn("create_file", first_tools)
        second_msgs = mock_client.chat.call_args_list[1].kwargs["messages"]
        img_msgs = [m for m in second_msgs if m.get("role") == "user" and m.get("images")]
        self.assertEqual(len(img_msgs), 1)
        self.assertTrue(img_msgs[0]["content"].startswith("[Visual inspection image(s) loaded by tool:"))

        # 2. workspace + visual_artist + non-vision model -> omits images and notes it
        mock_client_nv = MagicMock()
        mock_client_nv.chat.side_effect = [
            {
                "content": "",
                "tool_calls": [{"function": {"name": "view_image", "arguments": {"target": "render.png"}}}],
                "aborted": False,
            },
            {"content": "Done.", "tool_calls": [], "aborted": False},
        ]
        reg_nv = BrainstormToolRegistry(
            lambda: str(self.root),
            app=SimpleNamespace(model_manager=MagicMock(), client=mock_client_nv),
            active_model_getter=lambda: "qwen3:8b",
            brain_getter=lambda: self.brain,
            model_supports_vision_getter=lambda _m: False,
        )
        with patch("ollama_gui.services.brainstorm_presets.config.get_custom_presets", return_value={}):
            res_nv = reg_nv.execute(
                "run_subagent",
                {"role": "Art Critic", "task": "Inspect", "scope": "workspace", "preset": "visual_artist"},
            )
        self.assertTrue(res_nv.ok)
        msgs_nv = mock_client_nv.chat.call_args_list[1].kwargs["messages"]
        self.assertFalse(any(m.get("images") for m in msgs_nv))
        self.assertTrue(any("does not support vision" in m.get("content", "") for m in msgs_nv if m.get("role") == "user"))

        # 3. scope="web" ALWAYS blocks view_image even with preset="visual_artist"
        mock_client_web = MagicMock()
        mock_client_web.chat.side_effect = [
            {
                "content": "",
                "tool_calls": [{"function": {"name": "view_image", "arguments": {"target": "render.png"}}}],
                "aborted": False,
            },
            {"content": "Blocked.", "tool_calls": [], "aborted": False},
        ]
        reg_web = BrainstormToolRegistry(
            lambda: str(self.root),
            app=SimpleNamespace(model_manager=MagicMock(), client=mock_client_web),
            active_model_getter=lambda: "qwen3-vl:8b",
            brain_getter=lambda: self.brain,
        )
        with patch("ollama_gui.services.brainstorm_presets.config.get_custom_presets", return_value={}):
            res_web = reg_web.execute(
                "run_subagent",
                {"role": "Web Artist", "task": "Check", "scope": "web", "preset": "visual_artist"},
            )
        self.assertTrue(res_web.ok)
        web_tools = {t["function"]["name"] for t in mock_client_web.chat.call_args_list[0].kwargs["tools"]}
        self.assertNotIn("view_image", web_tools)
        self.assertNotIn("read_file", web_tools)
        web_tool_msgs = [m for m in mock_client_web.chat.call_args_list[1].kwargs["messages"] if m.get("role") == "tool"]
        self.assertIn("not allowed", web_tool_msgs[0]["content"])

    def test_switch_preset_enabled_disabled_and_unknown(self) -> None:
        switched: list[tuple[str, str]] = []
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            preset_changed_cb=lambda pid, reason: switched.append((pid, reason)),
        )
        tool_names = {t["function"]["name"] for t in reg.get_ollama_tools(include_self=True)}
        self.assertIn("switch_preset", tool_names)

        with patch("ollama_gui.services.brainstorm_presets.config.get_custom_presets", return_value={}):
            with patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: True if k == "brainstorm_allow_agent_preset_switch" else None,
            ):
                ok_res = reg.execute(
                    "switch_preset",
                    {"preset": "coding", "reason": "Debugging Python tests"},
                )
                self.assertTrue(ok_res.ok)
                self.assertEqual(ok_res.summary, "Switched preset → Coding")
                self.assertEqual(switched, [("coding", "Debugging Python tests")])

                unk_res = reg.execute("switch_preset", {"preset": "nonexistent_preset"})
                self.assertFalse(unk_res.ok)
                self.assertEqual(unk_res.summary, "Unknown preset")
                self.assertIn("coding", unk_res.output)
                self.assertIn("visual_artist", unk_res.output)

            with patch(
                "ollama_gui.services.brainstorm_tools.config.get",
                side_effect=lambda k: False if k == "brainstorm_allow_agent_preset_switch" else None,
            ):
                dis_res = reg.execute("switch_preset", {"preset": "architect"})
                self.assertFalse(dis_res.ok)
                self.assertEqual(dis_res.summary, "Preset switching disabled")
                self.assertEqual(len(switched), 1)

    def test_connect_and_disconnect_mcp_server_and_security_gating(self) -> None:
        mock_mcp = MagicMock()
        mock_mcp.get_ollama_tools.return_value = []
        srv_enabled = SimpleNamespace(name="blender", transport="stdio", enabled=True)
        srv_disabled = SimpleNamespace(name="godot", transport="stdio", enabled=False)
        mock_mcp.get_server.side_effect = lambda n: {"blender": srv_enabled, "godot": srv_disabled}.get(n)
        mock_mcp.get_server_status.return_value = {"connected": True, "tool_count": 5}
        mock_mcp.start_server.return_value = (True, "Connected (5 tools)")

        perm_mode = "auto"
        approval_cb = MagicMock(return_value=False)
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=mock_mcp,
            permission_mode_getter=lambda: perm_mode,
            tool_approval_cb=approval_cb,
        )

        mcp_names = {t["function"]["name"] for t in reg.get_ollama_tools(include_mcp=True)}
        self.assertIn("connect_mcp_server", mcp_names)
        self.assertIn("disconnect_mcp_server", mcp_names)

        with patch(
            "ollama_gui.services.brainstorm_tools.config.get",
            side_effect=lambda k: True if k == "brainstorm_allow_agent_mcp_connect" else None,
        ):
            # Untainted auto executes autonomously
            conn_ok = reg.execute("connect_mcp_server", {"name": "blender"})
            self.assertTrue(conn_ok.ok)
            self.assertEqual(conn_ok.summary, "Connected blender")
            mock_mcp.start_server.assert_called_once_with("blender")

            # reconnect=False when already connected does not restart
            mock_mcp.start_server.reset_mock()
            already = reg.execute("connect_mcp_server", {"name": "blender", "reconnect": False})
            self.assertTrue(already.ok)
            self.assertIn("already connected", already.summary)
            mock_mcp.start_server.assert_not_called()

            # Disabled / unknown server rejected
            dis_srv = reg.execute("connect_mcp_server", {"name": "godot"})
            self.assertFalse(dis_srv.ok)
            self.assertEqual(dis_srv.summary, "Server disabled")

            unk_srv = reg.execute("connect_mcp_server", {"name": "missing"})
            self.assertFalse(unk_srv.ok)
            self.assertEqual(unk_srv.summary, "Server not found")

            # Disconnect works under untainted auto
            disc_ok = reg.execute("disconnect_mcp_server", {"name": "blender"})
            self.assertTrue(disc_ok.ok)
            mock_mcp.stop_server.assert_called_once_with("blender")
            approval_cb.assert_not_called()

            # request_review prompts approval
            perm_mode = "request_review"
            rev_conn = reg.execute("connect_mcp_server", {"name": "blender"})
            self.assertFalse(rev_conn.ok)
            self.assertIn("Denied by user", rev_conn.summary)
            rev_disc = reg.execute("disconnect_mcp_server", {"name": "blender"})
            self.assertFalse(rev_disc.ok)
            self.assertIn("Denied by user", rev_disc.summary)
            self.assertEqual(approval_cb.call_count, 2)

            # Web-tainted turbo ALWAYS prompts approval
            perm_mode = "turbo"
            reg.begin_turn(1)
            reg.mark_web_tainted("web_search:test")
            tainted_conn = reg.execute("connect_mcp_server", {"name": "blender"})
            self.assertFalse(tainted_conn.ok)
            self.assertIn("Denied by user", tainted_conn.summary)
            tainted_disc = reg.execute("disconnect_mcp_server", {"name": "blender"})
            self.assertFalse(tainted_disc.ok)
            self.assertIn("Denied by user", tainted_disc.summary)
            reg.end_turn(1)
            self.assertEqual(approval_cb.call_count, 4)

        # Disabled in Studio Settings rejects both
        with patch(
            "ollama_gui.services.brainstorm_tools.config.get",
            side_effect=lambda k: False if k == "brainstorm_allow_agent_mcp_connect" else None,
        ):
            off_conn = reg.execute("connect_mcp_server", {"name": "blender"})
            self.assertFalse(off_conn.ok)
            self.assertEqual(off_conn.summary, "MCP reconnect disabled")
            off_disc = reg.execute("disconnect_mcp_server", {"name": "blender"})
            self.assertFalse(off_disc.ok)
            self.assertEqual(off_disc.summary, "MCP reconnect disabled")

    def test_per_project_mcp_scoping_filters_schemas_and_blocks_out_of_scope_calls(self) -> None:
        class _FakeScopedMcp:
            def __init__(self) -> None:
                self._tool_map = {
                    "mcp__blender__render": ("blender", "render"),
                    "mcp__godot__run": ("godot", "run"),
                }
                self.called: list[str] = []

            def get_ollama_tools(self, allowed_servers=None):
                all_t = [
                    {"type": "function", "function": {"name": "mcp__blender__render", "description": "R", "parameters": {}}},
                    {"type": "function", "function": {"name": "mcp__godot__run", "description": "G", "parameters": {}}},
                ]
                if allowed_servers is None:
                    return all_t
                allow = set(allowed_servers)
                return [t for t in all_t if self._tool_map[t["function"]["name"]][0] in allow]

            def call_tool(self, name, args=None):
                self.called.append(name)
                return True, f"ran {name}"

        fake_mcp = _FakeScopedMcp()
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=fake_mcp,
            allowed_mcp_servers_getter=lambda: ["blender"],
        )

        names = {t["function"]["name"] for t in reg.get_ollama_tools(include_mcp=True)}
        self.assertIn("mcp__blender__render", names)
        self.assertNotIn("mcp__godot__run", names)

        blocked = reg.execute("mcp__godot__run", {})
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.summary, "MCP server not enabled for project")
        self.assertEqual(fake_mcp.called, [])

        allowed_res = reg.execute("mcp__blender__render", {})
        self.assertTrue(allowed_res.ok)
        self.assertEqual(fake_mcp.called, ["mcp__blender__render"])

        # Legacy mock without allowed_servers kwarg falls back cleanly
        class _LegacyMcp:
            def get_ollama_tools(self):
                return [{"type": "function", "function": {"name": "mcp__legacy__ping", "description": "P", "parameters": {}}}]

        reg_legacy = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=_LegacyMcp(),
            allowed_mcp_servers_getter=lambda: ["legacy"],
        )
        legacy_names = {t["function"]["name"] for t in reg_legacy.get_ollama_tools(include_mcp=True)}
        self.assertIn("mcp__legacy__ping", legacy_names)

    def test_mcp_image_auto_capture_into_project_brain_and_oversize_guard(self) -> None:
        valid_b64 = self._make_png_b64((64, 48), (15, 180, 90))
        mock_mcp = MagicMock()
        mock_mcp._tool_map = {"mcp__blender__screenshot": ("blender", "screenshot")}
        mock_mcp.call_tool_with_media.return_value = (
            True,
            "Viewport captured.",
            [{"mime_type": "image/png", "data": valid_b64}],
        )
        brain_updated = MagicMock()
        reg = BrainstormToolRegistry(
            lambda: str(self.root),
            mcp_manager=mock_mcp,
            brain_getter=lambda: self.brain,
            on_brain_updated=brain_updated,
            thread_id_getter=lambda: "thread_mcp_1",
        )

        res = reg.execute("mcp__blender__screenshot", {"area": "VIEW_3D"})
        self.assertTrue(res.ok)
        self.assertEqual(len(res.images), 1)
        self.assertIn("Viewport captured.", res.output)
        self.assertIn("[Saved MCP image to Project Brain:", res.output)
        brain_updated.assert_called_once()
        assets = self.brain.list_assets(kind="image", thread_id="thread_mcp_1")
        self.assertEqual(len(assets), 1)
        self.assertEqual(assets[0].source, "mcp")
        self.assertEqual(assets[0].caption, "MCP mcp__blender__screenshot")

        # Oversized pixel image guard (> 40 MP) skips without saving or crashing
        fake_im = MagicMock()
        fake_im.size = (8000, 6000)
        fake_ctx = MagicMock()
        fake_ctx.__enter__.return_value = fake_im
        fake_ctx.__exit__.return_value = False
        with patch("PIL.Image.open", return_value=fake_ctx):
            big_res = reg.execute("mcp__blender__screenshot", {})
        self.assertTrue(big_res.ok)
        self.assertEqual(big_res.images, [])
        self.assertIn("Skipped oversized MCP image", big_res.output)
        fake_im.copy.assert_not_called()

        # > 25 MB raw base64 payload guard
        huge_b64 = "A" * ((26 * 1024 * 1024 * 4) // 3)
        mock_mcp.call_tool_with_media.return_value = (
            True,
            "Big image",
            [{"mime_type": "image/png", "data": huge_b64}],
        )
        huge_res = reg.execute("mcp__blender__screenshot", {})
        self.assertTrue(huge_res.ok)
        self.assertEqual(huge_res.images, [])
        self.assertIn("25 MB limit", huge_res.output)


if __name__ == "__main__":
    unittest.main()
