"""Low-level HTTP client wrapping every Ollama REST API endpoint."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import threading
from typing import Any, Callable, Iterator

import requests

from ollama_gui.utils import config
from ollama_gui.utils.formatting import _coerce_param_value


def parse_modelfile_to_payload(name: str, modelfile: str) -> dict[str, Any]:
    """Convert a Modelfile string into Ollama's structured /api/create JSON payload."""
    payload: dict[str, Any] = {"model": name, "stream": True}
    if not modelfile or not modelfile.strip():
        return payload

    lines = modelfile.splitlines()
    i = 0
    parameters: dict[str, Any] = {}
    licenses: list[str] = []

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue

        m = re.match(r"^([A-Za-z]+)\s+(.*)$", stripped)
        if not m:
            continue
        directive = m.group(1).upper()
        rest = m.group(2).strip()

        def _read_block(initial: str) -> str:
            nonlocal i
            for quote in ('"""', "'''"):
                if initial.startswith(quote):
                    after = initial[len(quote):]
                    if after.endswith(quote) and len(after) >= len(quote):
                        return after[:-len(quote)]
                    buf = [after] if after else []
                    while i < len(lines):
                        ln = lines[i]
                        i += 1
                        if quote in ln:
                            before, _ = ln.split(quote, 1)
                            if before:
                                buf.append(before)
                            break
                        buf.append(ln)
                    return "\n".join(buf)
            if len(initial) >= 2 and ((initial[0] == initial[-1] == '"') or (initial[0] == initial[-1] == "'")):
                return initial[1:-1]
            return initial

        if directive == "FROM":
            payload["from"] = _read_block(rest)
        elif directive == "SYSTEM":
            payload["system"] = _read_block(rest)
        elif directive == "TEMPLATE":
            payload["template"] = _read_block(rest)
        elif directive == "LICENSE":
            licenses.append(_read_block(rest))
        elif directive == "PARAMETER":
            try:
                toks = shlex.split(rest)
            except ValueError:
                toks = rest.split(None, 1)
            if len(toks) >= 2:
                pkey = toks[0].strip()
                if pkey.lower() in ("think", "reasoning_effort"):
                    continue
                pval = _coerce_param_value(" ".join(toks[1:]))
                if pkey == "stop":
                    existing = parameters.get("stop")
                    if isinstance(existing, list):
                        existing.append(str(pval))
                    elif existing is not None:
                        parameters["stop"] = [str(existing), str(pval)]
                    else:
                        parameters["stop"] = [str(pval)]
                else:
                    parameters[pkey] = pval

    if parameters:
        payload["parameters"] = parameters
    if licenses:
        payload["license"] = licenses[0] if len(licenses) == 1 else licenses
    return payload


class OllamaError(Exception):
    """Raised when an Ollama API call fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaClient:
    """Thin wrapper around the Ollama REST API.

    Every public method maps 1-to-1 to an API endpoint documented at
    https://docs.ollama.com/api.
    """

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or config.get("server_url")).rstrip("/")
        self._session = requests.Session()
        self._connect_timeout: int = config.get("connect_timeout")
        self._read_timeout: int = config.get("read_timeout")

    @property
    def _timeout(self) -> tuple[int, int]:
        return (self._connect_timeout, self._read_timeout)

    def _merge_runtime_options(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(options) if options else {}
        if "use_mmap" not in merged and bool(config.get("disable_mmap")):
            merged["use_mmap"] = False
        return merged

    # ------------------------------------------------------------------
    # Health / meta
    # ------------------------------------------------------------------

    def check_health(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            r = self._session.get(self.base_url, timeout=(self._connect_timeout, 5))
            return r.status_code == 200
        except requests.ConnectionError:
            return False
        except Exception:
            return False

    def get_version(self) -> str | None:
        """Return the Ollama server version string, or None on failure."""
        try:
            r = self._session.get(
                f"{self.base_url}/api/version", timeout=self._timeout
            )
            r.raise_for_status()
            return r.json().get("version")
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Model listing
    # ------------------------------------------------------------------

    def list_models(self) -> list[dict[str, Any]]:
        """GET /api/tags — list all locally stored models."""
        r = self._session.get(f"{self.base_url}/api/tags", timeout=self._timeout)
        self._check(r)
        return r.json().get("models", [])

    def list_running(self) -> list[dict[str, Any]]:
        """GET /api/ps — list models currently loaded in memory."""
        r = self._session.get(f"{self.base_url}/api/ps", timeout=self._timeout)
        self._check(r)
        return r.json().get("models", [])

    # ------------------------------------------------------------------
    # Model details
    # ------------------------------------------------------------------

    def show_model(self, name: str, verbose: bool = False) -> dict[str, Any]:
        """POST /api/show — return full model details."""
        payload: dict[str, Any] = {"name": name}
        if verbose:
            payload["verbose"] = True
        r = self._session.post(
            f"{self.base_url}/api/show",
            json=payload,
            timeout=self._timeout,
        )
        self._check(r)
        return r.json()

    # ------------------------------------------------------------------
    # Pull / download
    # ------------------------------------------------------------------

    def pull_model(
        self,
        name: str,
        callback: Callable[[str, int, int], None] | None = None,
    ) -> None:
        """POST /api/pull — stream-download a model.

        *callback(status, completed_bytes, total_bytes)* is called for
        every progress line received from the server.
        """
        r = self._session.post(
            f"{self.base_url}/api/pull",
            json={"name": name, "stream": True},
            stream=True,
            timeout=(self._connect_timeout, 600),  # pulls can be very slow
        )
        try:
            self._check(r)
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                status = data.get("status", "")
                completed = data.get("completed", 0)
                total = data.get("total", 0)
                if callback:
                    callback(status, completed, total)
                if "error" in data:
                    raise OllamaError(data["error"])
        finally:
            try:
                r.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_model(self, name: str) -> None:
        """DELETE /api/delete — remove a model from local storage."""
        r = self._session.delete(
            f"{self.base_url}/api/delete",
            json={"name": name},
            timeout=self._timeout,
        )
        self._check(r)

    # ------------------------------------------------------------------
    # Copy / rename
    # ------------------------------------------------------------------

    def copy_model(self, source: str, destination: str) -> None:
        """POST /api/copy — duplicate a model under a new name."""
        r = self._session.post(
            f"{self.base_url}/api/copy",
            json={"source": source, "destination": destination},
            timeout=self._timeout,
        )
        self._check(r)

    # ------------------------------------------------------------------
    # Create / Blobs (from Modelfile or structured JSON)
    # ------------------------------------------------------------------

    def upload_blob(
        self,
        file_path: str,
        callback: Callable[[str, int, int], None] | None = None,
    ) -> str:
        """Hash and upload a local file (e.g. GGUF) to /api/blobs, returning its sha256 digest."""
        total_bytes = os.path.getsize(file_path)
        hasher = hashlib.sha256()
        hashed = 0
        chunk_size = 1024 * 1024

        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
                hashed += len(chunk)
                if callback:
                    callback("Hashing GGUF file...", hashed, total_bytes)

        digest = f"sha256:{hasher.hexdigest()}"
        head_resp = self._session.head(
            f"{self.base_url}/api/blobs/{digest}",
            timeout=self._timeout,
        )
        if head_resp.status_code == 200:
            if callback:
                callback("Blob already exists on server.", total_bytes, total_bytes)
            return digest

        def _file_iter() -> Iterator[bytes]:
            sent = 0
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    sent += len(chunk)
                    if callback:
                        callback("Uploading GGUF blob...", sent, total_bytes)
                    yield chunk

        post_resp = self._session.post(
            f"{self.base_url}/api/blobs/{digest}",
            data=_file_iter(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=(self._connect_timeout, 1800),
        )
        self._check(post_resp)
        return digest

    def create_model(
        self,
        name: str,
        modelfile: str | None = None,
        *,
        from_model: str | None = None,
        files: dict[str, str] | None = None,
        system: str | None = None,
        template: str | None = None,
        parameters: dict[str, Any] | None = None,
        license: str | list[str] | None = None,
        callback: Callable[[str], None] | None = None,
    ) -> None:
        """POST /api/create — create a custom model via structured JSON or Modelfile."""
        if modelfile and from_model is None and files is None:
            payload = parse_modelfile_to_payload(name, modelfile)
        else:
            payload = {"model": name, "stream": True}
            if from_model:
                payload["from"] = from_model
            if files:
                payload["files"] = files
            if system is not None and system != "":
                payload["system"] = system
            if template is not None and template != "":
                payload["template"] = template
            if parameters:
                clean_params = {
                    k: v
                    for k, v in parameters.items()
                    if v is not None and v != "" and k.lower() not in ("think", "reasoning_effort")
                }
                if clean_params:
                    payload["parameters"] = clean_params
            if license:
                payload["license"] = license

        r = self._session.post(
            f"{self.base_url}/api/create",
            json=payload,
            stream=True,
            timeout=(self._connect_timeout, 600),
        )
        try:
            self._check(r)
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if callback:
                    callback(data.get("status", ""))
                if "error" in data:
                    raise OllamaError(data["error"])
        finally:
            try:
                r.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Chat & Generate (for the chat/test/benchmark panels)
    # ------------------------------------------------------------------

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        think: bool | str | None = None,
        keep_alive: str | int | None = None,
        callback: Callable[[str, str, bool, dict[str, Any] | None], None] | None = None,
        stop_event: threading.Event | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """POST /api/chat — stream a multi-turn chat completion with optional thinking trace and tools."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        merged_opts = self._merge_runtime_options(options)
        if merged_opts:
            payload["options"] = merged_opts
        if think is not None:
            payload["think"] = think
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if tools:
            payload["tools"] = tools

        r = self._session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=(self._connect_timeout, 300),
        )
        full_content = ""
        full_thinking = ""
        raw_tool_calls: list[dict[str, Any]] = []
        indexed_calls: dict[int, dict[str, Any]] = {}
        last_meta: dict[str, Any] | None = None
        aborted = False

        try:
            self._check(r)
            for line in r.iter_lines():
                if stop_event is not None and stop_event.is_set():
                    aborted = True
                    break
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in data:
                    raise OllamaError(data["error"])
                msg = data.get("message") or {}
                content_chunk = msg.get("content") or ""
                thinking_chunk = msg.get("thinking") or ""
                chunk_tool_calls = msg.get("tool_calls")
                if isinstance(chunk_tool_calls, list):
                    for tc in chunk_tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        idx = tc.get("index")
                        if isinstance(idx, int):
                            entry = indexed_calls.get(idx)
                            if entry is None:
                                entry = {"function": {}}
                                indexed_calls[idx] = entry
                                raw_tool_calls.append(entry)
                            for k, v in tc.items():
                                if k != "function" and v is not None:
                                    entry[k] = v
                            fn = tc.get("function")
                            if isinstance(fn, dict):
                                dst_fn = entry.setdefault("function", {})
                                if fn.get("name") and not dst_fn.get("name"):
                                    dst_fn["name"] = fn["name"]
                                args = fn.get("arguments")
                                if isinstance(args, str):
                                    prev = dst_fn.get("arguments")
                                    if isinstance(prev, str):
                                        dst_fn["arguments"] = prev + args
                                    elif prev is None:
                                        dst_fn["arguments"] = args
                                elif isinstance(args, dict):
                                    prev = dst_fn.get("arguments")
                                    if isinstance(prev, dict):
                                        prev.update(args)
                                    else:
                                        dst_fn["arguments"] = dict(args)
                                for fk, fv in fn.items():
                                    if fk not in ("name", "arguments") and fv is not None:
                                        dst_fn[fk] = fv
                        else:
                            raw_tool_calls.append(dict(tc))
                done = bool(data.get("done", False))
                full_content += content_chunk
                full_thinking += thinking_chunk
                if done:
                    last_meta = data
                if callback:
                    callback(content_chunk, thinking_chunk, done, data if done else None)
        finally:
            try:
                r.close()
            except Exception:
                pass

        tool_calls: list[dict[str, Any]] = []
        for tc in raw_tool_calls:
            fn = tc.get("function")
            if isinstance(fn, dict):
                fn_copy = dict(fn)
                raw_args = fn_copy.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                        fn_copy["arguments"] = parsed_args if isinstance(parsed_args, dict) else {}
                    except json.JSONDecodeError:
                        fn_copy["arguments"] = {}
                elif raw_args is None:
                    fn_copy["arguments"] = {}
                tc = {**tc, "function": fn_copy}
            tool_calls.append(tc)

        return {
            "content": full_content,
            "thinking": full_thinking,
            "tool_calls": tool_calls,
            "meta": last_meta,
            "aborted": aborted,
        }

    def generate(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        options: dict[str, Any] | None = None,
        callback: Callable[..., None] | None = None,
        think: bool | str | None = None,
        keep_alive: str | int | None = None,
        stop_event: threading.Event | None = None,
    ) -> str:
        """POST /api/generate — stream a completion.

        *callback(token, is_done)* is called for each token chunk.
        Returns the full concatenated response.
        """
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
        }
        if system:
            payload["system"] = system
        merged_opts = self._merge_runtime_options(options)
        if merged_opts:
            payload["options"] = merged_opts
        if think is not None:
            payload["think"] = think
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        r = self._session.post(
            f"{self.base_url}/api/generate",
            json=payload,
            stream=True,
            timeout=(self._connect_timeout, 300),
        )
        full_response = ""
        try:
            self._check(r)
            for line in r.iter_lines():
                if stop_event is not None and stop_event.is_set():
                    break
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in data:
                    raise OllamaError(data["error"])
                token = data.get("response") or ""
                done = data.get("done", False)
                full_response += token
                if callback:
                    try:
                        callback(token, done, data if done else None)
                    except TypeError:
                        callback(token, done)
        finally:
            try:
                r.close()
            except Exception:
                pass
        return full_response

    # ------------------------------------------------------------------
    # Load / Launch (preload into memory)
    # ------------------------------------------------------------------

    def load_model(
        self,
        name: str,
        num_ctx: int | None = None,
        keep_alive: str | int = "1h",
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Preload a model into memory with optional custom context window (num_ctx).

        Useful for priming models for VSCode or interactive use without cold starts.
        """
        payload: dict[str, Any] = {
            "model": name,
            "prompt": "",
            "keep_alive": keep_alive,
            "stream": False,
        }
        merged_opts = self._merge_runtime_options(options)
        if num_ctx is not None and num_ctx > 0:
            merged_opts["num_ctx"] = num_ctx
        if merged_opts:
            payload["options"] = merged_opts

        r = self._session.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=(self._connect_timeout, 180),  # model loading into VRAM may take up to 3 mins
        )
        self._check(r)
        return r.json()

    # ------------------------------------------------------------------
    # Stop (unload from memory)
    # ------------------------------------------------------------------

    def stop_model(self, name: str) -> None:
        """Unload a model from memory by setting keep_alive to 0."""
        r = self._session.post(
            f"{self.base_url}/api/generate",
            json={"model": name, "keep_alive": 0},
            timeout=self._timeout,
        )
        self._check(r)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check(self, response: requests.Response) -> None:
        """Raise OllamaError on non-2xx status codes."""
        if response.status_code >= 400:
            try:
                msg = response.json().get("error", response.text)
            except Exception:
                msg = response.text
            raise OllamaError(msg, status_code=response.status_code)
