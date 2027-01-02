"""Zero-dependency MCP (Model Context Protocol) client host & server manager.

Supports both local STDIO servers (``subprocess.Popen``) and remote/local HTTP
Streamable/JSON-RPC servers (``requests.post``) with standard ``mcpServers``
JSON configuration persistence.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import requests

DEFAULT_CONFIG_PATH = Path.home() / ".ollama_gui" / "mcp_servers.json"
MCP_PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "ollama_gui", "version": "1.5.0"}


MCP_PRESETS: dict[str, dict[str, Any]] = {
    "filesystem": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "git": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-git", "--repository", "."],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "fetch": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["mcp-server-fetch"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "playwright": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@playwright/mcp@latest"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "context7": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@upstash/context7-mcp"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "godot": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "godot-mcp"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
    },
    "comfyui": {
        "transport": "http",
        "command": "",
        "args": [],
        "env": {},
        "url": "http://127.0.0.1:8188/mcp",
        "headers": {},
        "enabled": True,
    },
    "memory": {
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-memory"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
        "description": "Anthropic's local Knowledge Graph memory bank for persistent facts across sessions.",
    },
    "blender": {
        "transport": "stdio",
        "command": "uvx",
        "args": ["blender-mcp"],
        "env": {},
        "url": "",
        "headers": {},
        "enabled": True,
        "description": "ahujasid/blender-mcp — inspect Blender scenes and create/modify 3D objects, materials, and lighting via socket.",
    },
}


@dataclass
class MCPServerConfig:
    """Configuration for a single MCP server."""

    name: str
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible ``mcpServers`` entry."""
        return {
            "transport": self.transport,
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
            "url": self.url,
            "headers": dict(self.headers),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> MCPServerConfig:
        """Create an ``MCPServerConfig`` from a raw dictionary."""
        command = str(data.get("command") or "").strip()
        url = str(data.get("url") or "").strip()
        raw_transport = str(data.get("transport") or "").strip().lower()
        if not raw_transport:
            transport = "http" if url and not command else "stdio"
        else:
            transport = "http" if raw_transport in ("http", "sse", "streamable-http") else "stdio"

        raw_args = data.get("args") or []
        args = [str(item) for item in raw_args] if isinstance(raw_args, list) else []

        raw_env = data.get("env") or {}
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}

        raw_headers = data.get("headers") or {}
        headers = (
            {str(k): str(v) for k, v in raw_headers.items()}
            if isinstance(raw_headers, dict)
            else {}
        )

        enabled = bool(data.get("enabled", True))
        return cls(
            name=name,
            transport=transport,
            command=command,
            args=args,
            env=env,
            url=url,
            headers=headers,
            enabled=enabled,
        )


def _format_tool_result_with_media(
    result: dict[str, Any],
) -> tuple[bool, str, list[dict[str, str]]]:
    """Format an MCP ``tools/call`` result payload into ``(ok, text, images)``."""
    is_error = bool(result.get("isError", False))
    content = result.get("content")
    parts: list[str] = []
    images: list[dict[str, str]] = []

    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type", "")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "image":
                mime = str(block.get("mimeType") or "image/*")
                data = block.get("data", "")
                if isinstance(data, str) and data:
                    images.append({"mime_type": mime, "data": data})
                    data_len = len(data)
                else:
                    data_len = len(data) if data is not None else 0
                parts.append(f"[image: {mime}, {data_len} chars base64]")
            elif btype == "audio":
                mime = block.get("mimeType", "audio/*")
                parts.append(f"[audio: {mime}]")
            elif btype == "resource":
                res = block.get("resource") or {}
                if isinstance(res, dict) and "text" in res:
                    parts.append(str(res["text"]))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
    elif content is not None:
        parts.append(str(content))

    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, indent=2))

    text = "\n".join(p for p in parts if p != "").strip()
    if not text and is_error:
        text = "MCP tool returned an error with no message."
    return (not is_error, text, images)


def _format_tool_result(result: dict[str, Any]) -> tuple[bool, str]:
    """Format an MCP ``tools/call`` result payload into ``(ok, text)``."""
    ok, text, _ = _format_tool_result_with_media(result)
    return (ok, text)


def _sanitize_server_name(name: str) -> str:
    """Sanitize a server name for use inside an Ollama function name."""
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")
    return sanitized or "server"


class MCPStdioClient:
    """Thread-safe JSON-RPC 2.0 client over ``subprocess.Popen`` STDIO."""

    def __init__(self, cfg: MCPServerConfig, request_timeout: float = 20.0) -> None:
        self.cfg = cfg
        self.request_timeout = request_timeout
        self._proc: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._waiters_lock = threading.Lock()
        self._waiters: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 1
        self._stderr_tail: deque[str] = deque(maxlen=100)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._connected = False
        self._closed = False

    @property
    def is_connected(self) -> bool:
        return self._connected and self._proc is not None and self._proc.poll() is None

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)

    def connect(self) -> None:
        """Spawn the STDIO server process and complete the MCP handshake."""
        if not self.cfg.command:
            raise ValueError(f"STDIO MCP server '{self.cfg.name}' has no command configured.")

        self._closed = False
        env = os.environ.copy()
        env.update(self.cfg.env)

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": env,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        cmd0 = shutil.which(self.cfg.command, path=env.get("PATH")) or self.cfg.command
        cmd = [cmd0, *self.cfg.args]
        self._proc = subprocess.Popen(cmd, **popen_kwargs)

        self._stdout_thread = threading.Thread(
            target=self._read_stdout, name=f"mcp-stdout-{self.cfg.name}", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, name=f"mcp-stderr-{self.cfg.name}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": CLIENT_INFO,
                },
            )
            self._notify("notifications/initialized")
            self._connected = True
        except Exception:
            self.close()
            raise

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover all tools exposed by the server."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self._request("tools/list", params)
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(t for t in batch if isinstance(t, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        """Invoke a tool and return ``(ok, formatted_output)``."""
        try:
            result = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
            )
            return _format_tool_result(result)
        except Exception as exc:
            return (False, f"MCP STDIO call failed: {exc}")

    def call_tool_with_media(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str, list[dict[str, str]]]:
        """Invoke a tool and return ``(ok, formatted_output, images)``."""
        try:
            result = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
            )
            return _format_tool_result_with_media(result)
        except Exception as exc:
            return (False, f"MCP STDIO call failed: {exc}", [])

    def close(self) -> None:
        """Terminate the subprocess cleanly."""
        self._closed = True
        self._connected = False
        proc = self._proc
        self._proc = None

        self._fail_all_waiters("MCP STDIO client closed.")

        if proc is None:
            return

        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass

        if proc.poll() is None:
            if os.name == "nt":
                try:
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=3,
                        creationflags=creationflags,
                        check=False,
                    )
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except OSError:
                        pass
                except OSError:
                    pass

        for stream in (proc.stdout, proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except OSError:
                pass

    def _allocate_id(self) -> int:
        with self._waiters_lock:
            req_id = self._next_id
            self._next_id += 1
            return req_id

    def _send_payload(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError(f"MCP STDIO server '{self.cfg.name}' is not running.")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            proc.stdin.write(line)
            proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send_payload(payload)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._allocate_id()
        waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._waiters_lock:
            self._waiters[req_id] = waiter

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        try:
            self._send_payload(payload)
            try:
                msg = waiter.get(timeout=self.request_timeout)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"MCP server '{self.cfg.name}' timed out on '{method}' "
                    f"after {self.request_timeout:.0f}s."
                ) from exc
        finally:
            with self._waiters_lock:
                self._waiters.pop(req_id, None)

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raise RuntimeError(
                    f"MCP error {err.get('code', '')}: {err.get('message', err)}"
                )
            raise RuntimeError(f"MCP error: {err}")

        result = msg.get("result")
        return result if isinstance(result, dict) else {}

    def _fail_all_waiters(self, reason: str) -> None:
        with self._waiters_lock:
            waiters = list(self._waiters.values())
            self._waiters.clear()
        for waiter in waiters:
            try:
                waiter.put_nowait({"error": {"code": -32000, "message": reason}})
            except queue.Full:
                pass

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    self._stderr_tail.append(f"[stdout non-json] {line[:200]}")
                    continue
                if not isinstance(msg, dict):
                    continue
                req_id = msg.get("id")
                if req_id is None:
                    # Server notification — ignore
                    continue
                with self._waiters_lock:
                    waiter = self._waiters.get(req_id)
                if waiter is not None:
                    try:
                        waiter.put_nowait(msg)
                    except queue.Full:
                        pass
        except OSError:
            pass
        finally:
            if not self._closed:
                self._connected = False
                self._fail_all_waiters(f"MCP server '{self.cfg.name}' stdout closed.")

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw_line in proc.stderr:
                self._stderr_tail.append(raw_line.rstrip("\r\n"))
        except OSError:
            pass


class MCPHttpClient:
    """JSON-RPC 2.0 client over HTTP POST (plain JSON or SSE ``data:``)."""

    def __init__(self, cfg: MCPServerConfig, request_timeout: float = 20.0) -> None:
        self.cfg = cfg
        self.request_timeout = request_timeout
        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: str | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def stderr_tail(self) -> list[str]:
        return []

    def connect(self) -> None:
        """Run MCP ``initialize`` and ``notifications/initialized`` over HTTP."""
        if not self.cfg.url:
            raise ValueError(f"HTTP MCP server '{self.cfg.name}' has no URL configured.")

        self._session_id = None
        self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
        )
        try:
            self._notify("notifications/initialized")
        except Exception:
            # Some HTTP MCP servers do not implement or require the initialized notification
            pass
        self._connected = True

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover all tools exposed by the HTTP MCP server."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self._request("tools/list", params)
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(t for t in batch if isinstance(t, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        """Invoke a tool over HTTP and return ``(ok, formatted_output)``."""
        try:
            result = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
            )
            return _format_tool_result(result)
        except Exception as exc:
            return (False, f"MCP HTTP call failed: {exc}")

    def call_tool_with_media(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str, list[dict[str, str]]]:
        """Invoke a tool over HTTP and return ``(ok, formatted_output, images)``."""
        try:
            result = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
            )
            return _format_tool_result_with_media(result)
        except Exception as exc:
            return (False, f"MCP HTTP call failed: {exc}", [])

    def close(self) -> None:
        """Reset HTTP session state."""
        self._connected = False
        self._session_id = None

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        headers.update(self.cfg.headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _allocate_id(self) -> int:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            return req_id

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        resp = requests.post(
            self.cfg.url,
            json=payload,
            headers=self._build_headers(),
            timeout=self.request_timeout,
        )
        try:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._allocate_id()
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        resp = requests.post(
            self.cfg.url,
            json=payload,
            headers=self._build_headers(),
            stream=True,
            timeout=self.request_timeout,
        )
        try:
            resp.raise_for_status()

            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid

            msg = self._parse_response(resp, req_id)
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                raise RuntimeError(
                    f"MCP error {err.get('code', '')}: {err.get('message', err)}"
                )
            raise RuntimeError(f"MCP error: {err}")

        result = msg.get("result")
        return result if isinstance(result, dict) else {}

    @staticmethod
    def _iter_sse_lines(resp: Any) -> Iterator[str]:
        raw_text = getattr(resp, "__dict__", {}).get("text")
        if isinstance(raw_text, str):
            yield from raw_text.splitlines()
            return
        for raw_line in resp.iter_lines(decode_unicode=True):
            if isinstance(raw_line, bytes):
                yield raw_line.decode("utf-8", errors="replace")
            elif isinstance(raw_line, str):
                yield raw_line

    @classmethod
    def _parse_sse_lines(cls, lines: Iterator[str], req_id: int) -> dict[str, Any]:
        data_lines: list[str] = []

        def _flush_event() -> dict[str, Any] | None:
            if not data_lines:
                return None
            payload_str = "\n".join(data_lines).strip()
            data_lines.clear()
            if not payload_str or payload_str == "[DONE]":
                return None
            try:
                parsed = json.loads(payload_str)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict) and parsed.get("id") == req_id:
                return parsed
            return None

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if line == "":
                matched = _flush_event()
                if matched is not None:
                    return matched
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                data_lines.append(val)

        matched = _flush_event()
        if matched is not None:
            return matched
        raise RuntimeError(f"No matching JSON-RPC response (id={req_id}) found in SSE stream.")

    @classmethod
    def _parse_response(cls, resp: Any, req_id: int) -> dict[str, Any]:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in content_type:
            return cls._parse_sse_lines(cls._iter_sse_lines(resp), req_id)

        raw_text = getattr(resp, "__dict__", {}).get("text")
        if isinstance(raw_text, str) and (
            raw_text.lstrip().startswith("data:") or "\ndata:" in raw_text
        ):
            return cls._parse_sse_lines(iter(raw_text.splitlines()), req_id)

        try:
            data = resp.json()
        except ValueError:
            body_text = resp.text or ""
            if body_text.lstrip().startswith("data:") or "\ndata:" in body_text:
                return cls._parse_sse_lines(iter(body_text.splitlines()), req_id)
            raise

        if not isinstance(data, dict):
            raise RuntimeError("Invalid JSON-RPC response from HTTP MCP server.")
        if data.get("id") is not None and data.get("id") != req_id:
            raise RuntimeError(
                f"Mismatched JSON-RPC response id={data.get('id')!r} (expected {req_id!r})."
            )
        return data


class MCPManager:
    """Manages MCP server configurations, connections, tool discovery, and calls."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self._lock = threading.RLock()
        self._servers: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPStdioClient | MCPHttpClient] = {}
        self._tools_by_server: dict[str, list[dict[str, Any]]] = {}
        self._last_errors: dict[str, str] = {}
        self._tool_map: dict[str, tuple[str, str]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            self._servers.clear()
            if not self.config_path.exists():
                return
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            if not isinstance(raw, dict):
                return
            entries = raw.get("mcpServers", raw)
            if not isinstance(entries, dict):
                return
            for name, data in entries.items():
                if isinstance(data, dict):
                    self._servers[str(name)] = MCPServerConfig.from_dict(str(name), data)

    def _save(self) -> None:
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "mcpServers": {
                    name: cfg.to_dict() for name, cfg in self._servers.items()
                }
            }
            self.config_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def list_servers(self) -> list[MCPServerConfig]:
        with self._lock:
            return list(self._servers.values())

    def get_server(self, name: str) -> MCPServerConfig | None:
        with self._lock:
            return self._servers.get(name)

    def add_server(
        self,
        name: str,
        transport: str = "stdio",
        command: str = "",
        args: list[str] | None = None,
        url: str = "",
        env: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> MCPServerConfig:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("MCP server name cannot be empty.")
        cfg = MCPServerConfig(
            name=clean_name,
            transport=transport.strip().lower() or "stdio",
            command=command.strip(),
            args=list(args or []),
            env=dict(env or {}),
            url=url.strip(),
            headers=dict(headers or {}),
            enabled=bool(enabled),
        )
        with self._lock:
            self._servers[clean_name] = cfg
            self._save()
        return cfg

    def remove_server(self, name: str) -> bool:
        with self._lock:
            if name not in self._servers:
                return False
            self.stop_server(name)
            del self._servers[name]
            self._last_errors.pop(name, None)
            self._save()
            return True

    def toggle_server(self, name: str, enabled: bool) -> MCPServerConfig | None:
        with self._lock:
            cfg = self._servers.get(name)
            if cfg is None:
                return None
            cfg.enabled = bool(enabled)
            if not cfg.enabled:
                self.stop_server(name)
            self._save()
            return cfg

    def import_from_json(self, raw_json_or_path: str | Path) -> list[str]:
        """Import servers from a JSON string or file path (supports ``mcpServers`` or flat dicts)."""
        if isinstance(raw_json_or_path, Path):
            text = raw_json_or_path.read_text(encoding="utf-8")
        else:
            candidate = raw_json_or_path.strip()
            if not candidate.startswith("{"):
                path = Path(candidate)
                if path.is_file():
                    text = path.read_text(encoding="utf-8")
                else:
                    raise ValueError(f"Invalid JSON or missing file path: {raw_json_or_path}")
            else:
                text = candidate

        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("MCP import JSON must be an object.")

        if "mcpServers" in parsed:
            entries = parsed.get("mcpServers")
        elif "servers" in parsed:
            entries = parsed.get("servers")
        else:
            entries = parsed
        if not isinstance(entries, dict):
            raise ValueError("Expected 'mcpServers' or 'servers' object in MCP import JSON.")

        imported: list[str] = []
        with self._lock:
            for name, data in entries.items():
                if not isinstance(data, dict):
                    continue
                cfg = MCPServerConfig.from_dict(str(name), data)
                self._servers[cfg.name] = cfg
                imported.append(cfg.name)
            if imported:
                self._save()
        return imported

    def start_server(self, name: str) -> tuple[bool, str]:
        """Connect to a configured server and discover its tools."""
        with self._lock:
            cfg = self._servers.get(name)
            if cfg is None:
                return (False, f"Unknown MCP server: {name}")
            if not cfg.enabled:
                return (False, f"MCP server '{name}' is disabled.")
            self.stop_server(name)
            client: MCPStdioClient | MCPHttpClient
            if cfg.transport == "http":
                client = MCPHttpClient(cfg)
            else:
                client = MCPStdioClient(cfg)

        try:
            client.connect()
            tools = client.list_tools()
        except Exception as exc:
            client.close()
            with self._lock:
                self._last_errors[name] = str(exc)
            return (False, str(exc))

        with self._lock:
            cfg_after = self._servers.get(name)
            if cfg_after is not None and cfg_after.enabled:
                self._clients[name] = client
                self._tools_by_server[name] = tools
                self._last_errors[name] = ""
                self._rebuild_tool_map()
                return (True, f"Connected ({len(tools)} tools)")

        client.close()
        return (False, f"MCP server '{name}' was removed or disabled during startup.")

    def stop_server(self, name: str) -> None:
        """Disconnect and clean up a running server."""
        with self._lock:
            client = self._clients.pop(name, None)
            self._tools_by_server.pop(name, None)
            self._rebuild_tool_map()
        if client is not None:
            client.close()

    def discover_tools(self, name: str) -> list[dict[str, Any]]:
        """Refresh and return the tool list for a server."""
        with self._lock:
            client = self._clients.get(name)
        if client is None or not client.is_connected:
            ok, _ = self.start_server(name)
            if not ok:
                return []
            with self._lock:
                return list(self._tools_by_server.get(name, []))

        try:
            tools = client.list_tools()
        except Exception as exc:
            with self._lock:
                self._last_errors[name] = str(exc)
            return []
        with self._lock:
            self._tools_by_server[name] = tools
            self._last_errors[name] = ""
            self._rebuild_tool_map()
        return list(tools)

    def get_server_status(self, name: str) -> dict[str, Any]:
        """Return live status details for a server."""
        with self._lock:
            client = self._clients.get(name)
            connected = bool(client is not None and client.is_connected)
            tools = self._tools_by_server.get(name, [])
            last_error = self._last_errors.get(name, "")
            stderr_tail = client.stderr_tail if client is not None else []
        return {
            "connected": connected,
            "tool_count": len(tools),
            "last_error": last_error,
            "stderr_tail": stderr_tail,
        }

    def _rebuild_tool_map(self) -> None:
        self._tool_map.clear()
        for server_name, tools in self._tools_by_server.items():
            cfg = self._servers.get(server_name)
            if cfg is None or not cfg.enabled:
                continue
            safe_server = _sanitize_server_name(server_name)
            for tool in tools:
                raw_name = str(tool.get("name") or "").strip()
                if not raw_name:
                    continue
                qualified = f"mcp__{safe_server}__{raw_name}"
                self._tool_map[qualified] = (server_name, raw_name)

    def get_ollama_tools(
        self,
        allowed_servers: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Return Ollama function-calling tool schemas for connected & enabled servers.

        When *allowed_servers* is provided, only servers whose name is in
        *allowed_servers* are included (an empty collection yields ``[]``).
        """
        allowed_set = (
            {str(s) for s in allowed_servers} if allowed_servers is not None else None
        )
        ollama_tools: list[dict[str, Any]] = []
        with self._lock:
            self._rebuild_tool_map()
            for server_name, tools in self._tools_by_server.items():
                if allowed_set is not None and server_name not in allowed_set:
                    continue
                cfg = self._servers.get(server_name)
                client = self._clients.get(server_name)
                if cfg is None or not cfg.enabled or client is None or not client.is_connected:
                    continue
                safe_server = _sanitize_server_name(server_name)
                for tool in tools:
                    raw_name = str(tool.get("name") or "").strip()
                    if not raw_name:
                        continue
                    qualified = f"mcp__{safe_server}__{raw_name}"
                    schema = tool.get("inputSchema")
                    if not isinstance(schema, dict):
                        schema = {"type": "object", "properties": {}}
                    ollama_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": qualified,
                                "description": str(tool.get("description") or raw_name),
                                "parameters": schema,
                            },
                        }
                    )
        return ollama_tools

    def call_tool(
        self, qualified_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        """Invoke a namespaced ``mcp__<server>__<tool>`` tool."""
        with self._lock:
            target = self._tool_map.get(qualified_name)
            if target is None:
                return (False, f"Unknown MCP tool: {qualified_name}")
            server_name, raw_tool_name = target
            cfg = self._servers.get(server_name)
            client = self._clients.get(server_name)
            if cfg is None or not cfg.enabled:
                return (False, f"MCP server '{server_name}' is disabled.")
            if client is None or not client.is_connected:
                return (False, f"MCP server '{server_name}' is not connected.")

        return client.call_tool(raw_tool_name, arguments)

    def call_tool_with_media(
        self, qualified_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str, list[dict[str, str]]]:
        """Invoke a namespaced ``mcp__<server>__<tool>`` tool and return media blocks."""
        with self._lock:
            target = self._tool_map.get(qualified_name)
            if target is None:
                return (False, f"Unknown MCP tool: {qualified_name}", [])
            server_name, raw_tool_name = target
            cfg = self._servers.get(server_name)
            client = self._clients.get(server_name)
            if cfg is None or not cfg.enabled:
                return (False, f"MCP server '{server_name}' is disabled.", [])
            if client is None or not client.is_connected:
                return (False, f"MCP server '{server_name}' is not connected.", [])

        if hasattr(client, "call_tool_with_media"):
            return client.call_tool_with_media(raw_tool_name, arguments)
        ok, text = client.call_tool(raw_tool_name, arguments)
        return (ok, text, [])

    def shutdown_all(self) -> None:
        """Stop all active MCP server connections."""
        with self._lock:
            names = list(self._clients.keys())
        for name in names:
            self.stop_server(name)


def discover_local_mcp_configs(
    extra_sources: list[tuple[str, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Scan standard local AI tool MCP configs and return discovered server entries.

    Each returned item has the shape:
    ``{"source": str, "path": str, "name": str, "config": MCPServerConfig}``.
    """
    sources: list[tuple[str, Path]] = [
        ("Antigravity", Path.home() / ".gemini" / "antigravity" / "mcp_config.json"),
    ]
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        sources.append(
            ("Claude Desktop", Path(appdata) / "Claude" / "claude_desktop_config.json")
        )
        sources.append(
            ("VSCode", Path(appdata) / "Code" / "User" / "mcp.json")
        )
    if sys.platform == "darwin":
        sources.append(
            (
                "Claude Desktop",
                Path.home()
                / "Library"
                / "Application Support"
                / "Claude"
                / "claude_desktop_config.json",
            )
        )
        sources.append(
            (
                "VSCode",
                Path.home()
                / "Library"
                / "Application Support"
                / "Code"
                / "User"
                / "mcp.json",
            )
        )
    elif sys.platform.startswith("linux"):
        sources.append(
            (
                "VSCode",
                Path.home() / ".config" / "Code" / "User" / "mcp.json",
            )
        )
    sources.extend(
        [
            ("Cursor", Path.home() / ".cursor" / "mcp.json"),
            ("Windsurf", Path.home() / ".codeium" / "windsurf" / "mcp_config.json"),
            ("Claude Code", Path.home() / ".claude.json"),
            ("Gemini CLI", Path.home() / ".gemini" / "settings.json"),
        ]
    )
    if extra_sources:
        sources.extend((str(label), Path(path)) for label, path in extra_sources)

    discovered: list[dict[str, Any]] = []
    for source_name, raw_path in sources:
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue

        if "mcpServers" in parsed:
            entries = parsed.get("mcpServers")
        elif "servers" in parsed:
            entries = parsed.get("servers")
        else:
            entries = parsed
        if not isinstance(entries, dict):
            continue

        for raw_name, data in entries.items():
            if not isinstance(data, dict):
                continue
            name = str(raw_name).strip()
            if not name:
                continue
            cfg = MCPServerConfig.from_dict(name, data)
            if not cfg.command and not cfg.url:
                continue
            discovered.append(
                {
                    "source": source_name,
                    "path": str(path),
                    "name": cfg.name,
                    "config": cfg,
                }
            )

    return discovered
