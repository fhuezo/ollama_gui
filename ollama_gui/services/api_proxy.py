"""Built-in authenticated reverse proxy for exposing local Ollama to VMs and LAN clients."""

from __future__ import annotations

import hmac
import json
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import requests

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})

_MAX_PROXY_BODY_BYTES = 64 * 1024 * 1024
_MAX_MCP_BODY_BYTES = 1 * 1024 * 1024


def get_local_ip_addresses() -> list[tuple[str, str]]:
    """Detect local IPv4 addresses on this machine for VM/LAN connectivity."""
    results: list[tuple[str, str]] = []
    seen: set[str] = set()

    # Probe primary outbound interface (UDP connect sends no packets)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            primary_ip = sock.getsockname()[0]
            if primary_ip and primary_ip != "0.0.0.0":
                results.append(("Primary LAN", primary_ip))
                seen.add(primary_ip)
    except OSError:
        pass

    # Enumerate all bound host IPv4 addresses (e.g. Hyper-V / VirtualBox / VMware adapters)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and ip not in seen and ip != "127.0.0.1" and ip != "0.0.0.0":
                results.append(("Adapter", ip))
                seen.add(ip)
    except OSError:
        pass

    if "127.0.0.1" not in seen:
        results.append(("Localhost", "127.0.0.1"))
    return results


@dataclass
class ProxyLogEntry:
    """Single HTTP request handled by the built-in API gateway."""

    timestamp: str
    client_ip: str
    method: str
    path: str
    status: int
    duration_ms: float
    note: str = ""


class _GatewayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls, gateway: "APIProxyServer") -> None:
        self.gateway = gateway
        super().__init__(server_address, handler_cls)


class _ProxyHandler(BaseHTTPRequestHandler):
    """Forwards authenticated HTTP/streaming requests to the local Ollama backend."""

    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Suppress stderr HTTP server access spam
        return

    def _emit_log(self, method: str, status: int, start_t: float, note: str = "") -> None:
        entry = ProxyLogEntry(
            timestamp=time.strftime("%H:%M:%S"),
            client_ip=str(self.client_address[0]) if self.client_address else "-",
            method=method,
            path=self.path,
            status=status,
            duration_ms=(time.monotonic() - start_t) * 1000.0,
            note=note,
        )
        self.server.gateway._record_log(entry)  # type: ignore[attr-defined]

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, HEAD")

    def _send_json_error(self, status: int, message: str) -> None:
        payload = json.dumps({"error": message}).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _is_authorized(self, require_auth: bool, expected_key: str) -> bool:
        if not require_auth:
            return True
        if not expected_key:
            return False

        token = ""
        auth_header = self.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        elif self.headers.get("X-API-Key"):
            token = self.headers.get("X-API-Key", "").strip()

        if not token:
            return False
        return hmac.compare_digest(token, expected_key)

    def _handle_proxy(self, method: str) -> None:
        start_t = time.monotonic()
        gateway: APIProxyServer = self.server.gateway  # type: ignore[attr-defined]
        require_auth, expected_key = gateway._get_auth_snapshot()

        if not self._is_authorized(require_auth, expected_key):
            self._send_json_error(401, "Unauthorized: missing or invalid API key")
            self._emit_log(method, 401, start_t, note="unauthorized")
            return

        if not self.path.startswith("/") or self.path.startswith("//"):
            self._send_json_error(400, "Bad Request: invalid request target")
            self._emit_log(method, 400, start_t, note="invalid path")
            return

        raw_cl = self.headers.get("Content-Length")
        if raw_cl is not None and raw_cl.strip() != "":
            try:
                content_length = int(raw_cl)
            except ValueError:
                self._send_json_error(400, "Bad Request: invalid Content-Length")
                self._emit_log(method, 400, start_t, note="invalid content-length")
                return
            if content_length < 0:
                self._send_json_error(400, "Bad Request: negative Content-Length")
                self._emit_log(method, 400, start_t, note="negative content-length")
                return
            if content_length > _MAX_PROXY_BODY_BYTES:
                self._send_json_error(413, "Payload Too Large")
                self._emit_log(method, 413, start_t, note="payload too large")
                return
        else:
            content_length = 0

        body = self.rfile.read(content_length) if content_length > 0 else None

        forward_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in _HOP_BY_HOP_HEADERS or kl in ("host", "authorization", "x-api-key", "accept-encoding"):
                continue
            forward_headers[k] = v

        target_base = gateway._target_url_getter().rstrip("/")
        target_url = f"{target_base}{self.path}"

        headers_sent = False
        try:
            with requests.request(
                method=method,
                url=target_url,
                headers=forward_headers,
                data=body,
                stream=True,
                timeout=(10, None),
            ) as resp:
                self.send_response(resp.status_code)
                self._send_cors_headers()
                self.send_header("Connection", "close")
                for h_name, h_val in resp.headers.items():
                    hl = h_name.lower()
                    if hl in _HOP_BY_HOP_HEADERS or hl in ("content-encoding", "access-control-allow-origin", "server", "date"):
                        continue
                    self.send_header(h_name, h_val)
                self.end_headers()
                headers_sent = True

                if method != "HEAD":
                    for chunk in resp.iter_content(chunk_size=None):
                        if not chunk:
                            continue
                        self.wfile.write(chunk)
                        self.wfile.flush()

                self._emit_log(method, resp.status_code, start_t)
        except (BrokenPipeError, ConnectionResetError):
            self._emit_log(method, 499, start_t, note="client disconnected")
        except requests.RequestException as exc:
            if not headers_sent:
                self._send_json_error(502, f"Upstream Ollama error: {exc}")
                self._emit_log(method, 502, start_t, note="upstream error")
            else:
                self._emit_log(method, 502, start_t, note="upstream stream error")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._handle_proxy("GET")

    def _send_json_rpc(self, status: int, payload: dict[str, Any] | None) -> None:
        self.send_response(status)
        self._send_cors_headers()
        if payload is None:
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return

        raw = json.dumps(payload).encode("utf-8")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(raw)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle_mcp(self) -> None:
        start_t = time.monotonic()
        gateway: APIProxyServer = self.server.gateway  # type: ignore[attr-defined]
        require_auth, expected_key = gateway._get_auth_snapshot()

        if not self._is_authorized(require_auth, expected_key):
            self._send_json_error(401, "Unauthorized: missing or invalid API key")
            self._emit_log("POST", 401, start_t, note="unauthorized")
            return

        raw_cl = self.headers.get("Content-Length")
        if raw_cl is not None and raw_cl.strip() != "":
            try:
                content_length = int(raw_cl)
            except ValueError:
                self._send_json_rpc(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                self._emit_log("POST", 400, start_t, note="mcp:parse_error")
                return
            if content_length < 0:
                self._send_json_rpc(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Negative Content-Length"}})
                self._emit_log("POST", 400, start_t, note="mcp:parse_error")
                return
            if content_length > _MAX_MCP_BODY_BYTES:
                self._send_json_error(413, "Payload Too Large")
                self._emit_log("POST", 413, start_t, note="mcp:payload_too_large")
                return
        else:
            content_length = 0

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json_rpc(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            self._emit_log("POST", 400, start_t, note="mcp:parse_error")
            return

        if not isinstance(req, dict):
            self._send_json_rpc(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
            self._emit_log("POST", 400, start_t, note="mcp:invalid_request")
            return

        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            self._send_json_rpc(
                200,
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected object"}},
            )
            self._emit_log("POST", 200, start_t, note=f"mcp:{method}")
            return

        if method == "initialize":
            self._send_json_rpc(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "ollama_gui", "version": "1.6.0"},
                    },
                },
            )
            self._emit_log("POST", 200, start_t, note=f"mcp:{method}")
            return

        if method == "notifications/initialized":
            self._send_json_rpc(202, None)
            self._emit_log("POST", 202, start_t, note=f"mcp:{method}")
            return

        if method in ("tools/list", "tools/call"):
            handler = gateway._get_mcp_handler()
            if handler is None:
                self._send_json_rpc(
                    200,
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "MCP handler not configured"}},
                )
                self._emit_log("POST", 200, start_t, note=f"mcp:{method}")
                return

            try:
                result = handler(method, params)
            except Exception as exc:
                self._send_json_rpc(
                    200,
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}},
                )
                self._emit_log("POST", 200, start_t, note=f"mcp:{method}")
                return

            self._send_json_rpc(200, {"jsonrpc": "2.0", "id": req_id, "result": result})
            self._emit_log("POST", 200, start_t, note=f"mcp:{method}")
            return

        self._send_json_rpc(
            200,
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}},
        )
        self._emit_log("POST", 200, start_t, note=f"mcp:{method}")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/mcp":
            self._handle_mcp()
            return
        self._handle_proxy("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle_proxy("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle_proxy("DELETE")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_proxy("HEAD")


class APIProxyServer:
    """Thread-safe lifecycle controller for the authenticated Ollama reverse proxy."""

    def __init__(
        self,
        target_url_getter: Callable[[], str],
        on_log: Callable[[ProxyLogEntry], None] | None = None,
        on_state_change: Callable[[bool, str], None] | None = None,
        mcp_tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._target_url_getter = target_url_getter
        self._on_log = on_log
        self._on_state_change = on_state_change
        self._mcp_tool_handler = mcp_tool_handler
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._server: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._host: str = "0.0.0.0"
        self._port: int = 11435
        self._require_auth: bool = True
        self._api_key: str = ""
        self._request_count: int = 0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None

    @property
    def host(self) -> str:
        with self._lock:
            return self._host

    @property
    def port(self) -> int:
        with self._lock:
            return self._port

    @property
    def require_auth(self) -> bool:
        with self._lock:
            return self._require_auth

    @property
    def api_key(self) -> str:
        with self._lock:
            return self._api_key

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._request_count

    def _get_auth_snapshot(self) -> tuple[bool, str]:
        with self._lock:
            return self._require_auth, self._api_key

    def _get_mcp_handler(self) -> Callable[[str, dict[str, Any]], dict[str, Any]] | None:
        with self._lock:
            return self._mcp_tool_handler

    def set_mcp_handler(
        self,
        handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None,
    ) -> None:
        """Register or clear the MCP JSON-RPC tool handler."""
        with self._lock:
            self._mcp_tool_handler = handler

    def _record_log(self, entry: ProxyLogEntry) -> None:
        with self._lock:
            self._request_count += 1
        if self._on_log:
            self._on_log(entry)

    def update_auth(self, require_auth: bool, api_key: str) -> None:
        """Update authentication requirements live without restarting the server."""
        with self._lock:
            self._require_auth = bool(require_auth)
            self._api_key = api_key

    def start(self, host: str, port: int, require_auth: bool, api_key: str) -> None:
        """Start listening on *host*:*port* in a background daemon thread."""
        with self._lifecycle_lock:
            self.stop()
            with self._lock:
                self._host = host
                self._require_auth = bool(require_auth)
                self._api_key = api_key

            try:
                srv = _GatewayHTTPServer((host, int(port)), _ProxyHandler, gateway=self)
            except OSError as exc:
                if self._on_state_change:
                    self._on_state_change(False, str(exc))
                raise

            actual_port = int(srv.server_address[1])
            with self._lock:
                self._server = srv
                self._port = actual_port

            t = threading.Thread(target=self._serve_loop, args=(srv,), daemon=True)
            with self._lock:
                self._thread = t
            t.start()

            if self._on_state_change:
                self._on_state_change(True, "")

    def _serve_loop(self, srv: _GatewayHTTPServer) -> None:
        try:
            srv.serve_forever(poll_interval=0.2)
        finally:
            with self._lock:
                if self._server is srv:
                    self._server = None
                    self._thread = None

    def stop(self) -> None:
        """Stop the reverse proxy server cleanly."""
        with self._lifecycle_lock:
            with self._lock:
                srv = self._server
                thread = self._thread
                self._server = None
                self._thread = None

            if srv is not None:
                try:
                    srv.shutdown()
                except Exception:
                    pass
                try:
                    srv.server_close()
                except Exception:
                    pass
                if thread is not None and thread.is_alive():
                    thread.join(timeout=1.5)
                if self._on_state_change:
                    self._on_state_change(False, "")
