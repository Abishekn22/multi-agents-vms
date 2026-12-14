"""Lightweight Ollama HTTP client built on Python's standard library."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Callable, Iterator


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_TIMEOUT = 600.0


def _resolve_num_ctx() -> int:
    """Context window for every request.

    Ollama's built-in default (2k-4k tokens) silently truncates long system prompts and
    specifications, which makes agents "forget" earlier work and re-do it in loops.
    Override with OLLAMA_NUM_CTX if your GPU/RAM needs a smaller value.
    """
    raw = (os.environ.get("LLM_NUM_CTX") or os.environ.get("OLLAMA_NUM_CTX") or "").strip()
    try:
        return max(2048, int(raw)) if raw else 8192
    except ValueError:
        return 8192


DEFAULT_OLLAMA_OPTIONS: dict[str, Any] = {
    "repeat_penalty": 1.15,
    "repeat_last_n": 128,
    "num_predict": 8192,
    "num_ctx": _resolve_num_ctx(),
}

_UNSET: Any = object()

_TREE_PREFIX_RE = re.compile(r"^[\s│├└─|+`*>-]+")
_PUNCT_ONLY_RE = re.compile(r"^[\s`*_=\-|+~#.,:;()\[\]{}]+$")


class OllamaError(RuntimeError):
    """Raised when communication with the Ollama server fails."""


class OllamaCancelledError(OllamaError):
    """Raised when a caller-supplied stop signal aborts an in-flight generation."""


class OllamaStallError(OllamaError):
    """Raised when a stream that had started producing tokens goes silent too long."""


class OllamaRepetitionError(OllamaError):
    """Raised when Ollama enters a degenerative token/line repetition loop."""

    def __init__(self, message: str, partial_text: str = "") -> None:
        super().__init__(message)
        self.partial_text = partial_text


def _set_socket_timeout(response: Any, seconds: float) -> None:
    """Shorten the socket read timeout once tokens flow (CPython http.client internals)."""
    try:
        response.fp.raw._sock.settimeout(seconds)
    except AttributeError:
        pass


class ConcurrencyGate:
    """Per-model limit on in-flight LLM requests, adjustable at runtime (adaptive backoff).

    Requests beyond the limit wait here - where no network timeout is ticking - instead of
    piling up silently in Ollama's queue until the socket times out.
    """

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self.inflight = 0
        self._cond = threading.Condition()

    def acquire(self, should_abort: Callable[[], bool] | None = None, poll: float = 0.2) -> float:
        """Block until a slot is free; returns seconds waited. Raises OllamaCancelledError."""
        started = time.monotonic()
        with self._cond:
            while self.inflight >= self.limit:
                if should_abort is not None and should_abort():
                    raise OllamaCancelledError("Cancelled while waiting for a model slot.")
                self._cond.wait(timeout=poll)
            self.inflight += 1
        return time.monotonic() - started

    def release(self) -> None:
        with self._cond:
            self.inflight = max(0, self.inflight - 1)
            self._cond.notify_all()

    def set_limit(self, limit: int) -> None:
        with self._cond:
            self.limit = max(1, int(limit))
            self._cond.notify_all()


def supported_kwargs(func: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    """Keep only keyword arguments that ``func`` accepts (custom/fake clients stay compatible)."""
    import inspect

    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in kwargs.items() if v is not None}
    return {k: v for k, v in kwargs.items() if k in params and v is not None}


def normalize_host(host: str | None = None) -> str:
    """Resolve and normalize the Ollama base URL."""
    raw = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def resolve_timeout(timeout: float | None = None) -> float | None:
    """Resolve the socket timeout in seconds (<= 0 disables the timeout)."""
    if timeout is None:
        raw_env = os.environ.get("OLLAMA_TIMEOUT", "").strip()
        if not raw_env:
            return DEFAULT_OLLAMA_TIMEOUT
        try:
            timeout = float(raw_env)
        except ValueError as exc:
            raise ValueError(
                f"Invalid OLLAMA_TIMEOUT value {raw_env!r}; expected a number of seconds."
            ) from exc
    if timeout <= 0:
        return None
    return float(timeout)


def _normalize_line_for_loop_check(line: str) -> str:
    stripped = _TREE_PREFIX_RE.sub("", line).strip().lower()
    return re.sub(r"\s+", " ", stripped)


class RepetitionGuard:
    """Detects runaway repetitive lines or inline loops during LLM generation."""

    def __init__(
        self,
        max_consecutive_lines: int = 5,
        window_size: int = 16,
        max_window_repeats: int = 8,
        max_chars: int = 32000,
        inline_check: bool = True,
    ) -> None:
        self.max_consecutive_lines = max_consecutive_lines
        self.window_size = window_size
        self.max_window_repeats = max_window_repeats
        self.max_chars = max_chars
        self.inline_check = inline_check
        self._buffer = ""
        self._recent_lines: deque[str] = deque(maxlen=window_size)
        self._last_line = ""
        self._consecutive_count = 0
        self.total_chars = 0
        self.chunks: list[str] = []

    def feed(self, chunk: str) -> str | None:
        """Feed a streamed chunk; return a reason string if a loop is detected."""
        if not chunk:
            return None
        self.chunks.append(chunk)
        self.total_chars += len(chunk)
        if self.total_chars > self.max_chars:
            return f"Output exceeded {self.max_chars} characters."

        self._buffer += chunk
        while "\n" in self._buffer:
            raw_line, self._buffer = self._buffer.split("\n", 1)
            reason = self._check_line(raw_line)
            if reason:
                return reason

        # Also catch single-line inline repetition loops without newlines. Disabled for
        # JSON-mode tool calls: escaped source code (e.g. a keypad of similar buttons)
        # legitimately repeats short substrings and must not be cut off.
        if self.inline_check and len(self._buffer) >= 300:
            tail = self._buffer[-300:]
            for unit_len in (25, 40, 60):
                unit = tail[-unit_len:]
                if unit.strip() and tail.count(unit) >= 5:
                    return "Detected inline repetitive text loop."
        return None

    def _check_line(self, raw_line: str) -> str | None:
        if _PUNCT_ONLY_RE.match(raw_line):
            return None
        normalized = _normalize_line_for_loop_check(raw_line)
        if len(normalized) < 6:
            return None

        if normalized == self._last_line:
            self._consecutive_count += 1
        else:
            self._last_line = normalized
            self._consecutive_count = 1

        if self._consecutive_count >= self.max_consecutive_lines:
            return f"Detected {self._consecutive_count} consecutive repeated lines ('{normalized[:60]}')."

        self._recent_lines.append(normalized)
        if self._recent_lines.count(normalized) >= self.max_window_repeats:
            return f"Detected recurring line loop ('{normalized[:60]}')."
        return None

    def partial_text(self) -> str:
        return "".join(self.chunks)


def truncate_repetition_tail(text: str) -> str:
    """Trim trailing repetitive lines from a partially generated output."""
    lines = text.splitlines()
    if not lines:
        return text
    seen_counts: dict[str, int] = {}
    kept: list[str] = []
    for line in lines:
        norm = _normalize_line_for_loop_check(line)
        if len(norm) >= 6 and not _PUNCT_ONLY_RE.match(line):
            seen_counts[norm] = seen_counts.get(norm, 0) + 1
            if seen_counts[norm] >= 4:
                break
        kept.append(line)
    return "\n".join(kept).strip()


class OllamaClient:
    """Client for Ollama's local REST API (/api/tags and /api/chat)."""

    def __init__(
        self, host: str | None = None, timeout: float | None = None
    ) -> None:
        self.base_url = normalize_host(host)
        self.timeout = resolve_timeout(timeout)
        self._no_think: set[str] = set()
        self._no_schema: set[str] = set()

    def _timeout_message(self, timeout: float | None) -> str:
        suffix = f" after {timeout:g}s" if timeout is not None else ""
        return (
            f"Request to Ollama at {self.base_url} timed out{suffix}. "
            "Increase timeout with `--timeout` or `OLLAMA_TIMEOUT` (use `0` to disable)."
        )

    def _effective_timeout(self, timeout: float | None) -> float | None:
        if timeout is _UNSET:
            return self.timeout
        if timeout is None or timeout <= 0:
            return None
        return float(timeout)

    def _open(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = _UNSET,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST" if data is not None else "GET",
        )
        effective_timeout = self._effective_timeout(timeout)
        try:
            return urllib.request.urlopen(request, timeout=effective_timeout)
        except urllib.error.HTTPError as exc:
            detail = self._extract_error_detail(exc)
            raise OllamaError(f"Ollama API error ({exc.code}): {detail}") from exc
        except TimeoutError as exc:
            raise OllamaError(self._timeout_message(effective_timeout)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise OllamaError(self._timeout_message(effective_timeout)) from exc
            raise OllamaError(
                f"Could not connect to Ollama at {self.base_url}: {exc.reason}. "
                "Make sure Ollama is running (e.g., `ollama serve`)."
            ) from exc

    @staticmethod
    def _extract_error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return str(exc.reason)
        if not body:
            return str(exc.reason)
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and "error" in parsed:
                return str(parsed["error"])
        except json.JSONDecodeError:
            pass
        return body

    def list_models(self, timeout: float = 5.0) -> list[str]:
        """Return the names of locally available Ollama models."""
        with self._open("/api/tags", timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaError("Invalid JSON received from Ollama /api/tags.") from exc
        models = data.get("models", [])
        return [str(m["name"]) for m in models if isinstance(m, dict) and "name" in m]

    def _build_chat_payload(
        self,
        model: str,
        messages: list[dict[str, str]],
        stream: bool,
        options: dict[str, Any] | None = None,
        response_format: str | dict[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: Any = None,
    ) -> dict[str, Any]:
        merged_options = dict(DEFAULT_OLLAMA_OPTIONS)
        if options:
            merged_options.update(options)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": merged_options,
        }
        if response_format:
            # Constrained decoding: "json" or a full JSON schema (Ollama >= 0.5).
            if isinstance(response_format, dict) and model in self._no_schema:
                response_format = "json"
            payload["format"] = response_format
        if think is not None and model not in self._no_think:
            payload["think"] = think  # qwen3/deepseek-r1 etc: False skips hidden reasoning
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive  # e.g. -1 keeps the model loaded
        return payload

    def _downgrade_for(self, model: str, exc: "OllamaError", payload: dict[str, Any]) -> bool:
        """Remember unsupported features (think / JSON schema) and report if a retry helps."""
        msg = str(exc).lower()
        if "think" in payload and "think" in msg:
            self._no_think.add(model)
            return True
        if isinstance(payload.get("format"), dict) and ("format" in msg or "schema" in msg):
            self._no_schema.add(model)
            return True
        return False

    @staticmethod
    def _collect_stats(chunk: dict[str, Any], stats: dict[str, Any] | None) -> None:
        if stats is None:
            return
        for key in (
            "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
            "eval_count", "eval_duration",
        ):
            if key in chunk:
                stats[key] = chunk[key]

    def warmup(self, model: str, keep_alive: Any = -1, timeout: float = 600.0) -> bool:
        """Load a model into memory ahead of use (empty chat request)."""
        payload: dict[str, Any] = {"model": model, "messages": [], "stream": False}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        try:
            with self._open("/api/chat", payload=payload, timeout=timeout) as response:
                response.read()
            return True
        except OllamaError:
            return False

    def list_running(self, timeout: float = 5.0) -> list[dict[str, Any]]:
        """Models currently loaded by the server (/api/ps), incl. size and size_vram."""
        with self._open("/api/ps", timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaError("Invalid JSON received from Ollama /api/ps.") from exc
        return [m for m in data.get("models", []) if isinstance(m, dict)]

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        detect_repetition: bool = True,
        response_format: str | dict[str, Any] | None = None,
        should_stop: Callable[[], bool] | None = None,
        max_output_chars: int = 32000,
        think: bool | None = None,
        keep_alive: Any = None,
        stats: dict[str, Any] | None = None,
        first_token_timeout: float | None = None,
        stream_timeout: float | None = None,
    ) -> Iterator[str]:
        """Stream assistant response text chunks from /api/chat with loop protection.

        ``should_stop`` is polled for every received chunk so a human stop/cancel takes
        effect mid-generation instead of waiting for the model to finish.

        Two timeouts: Ollama sends nothing until the request has left its queue, the model
        is loaded and the prompt is processed, so ``first_token_timeout`` must be long.
        Once tokens flow, ``stream_timeout`` detects a genuinely stalled generation.
        """
        wait_timeout = first_token_timeout if first_token_timeout is not None else _UNSET
        payload = self._build_chat_payload(
            model, messages, stream=True, options=options, response_format=response_format,
            think=think, keep_alive=keep_alive,
        )
        try:
            response_cm = self._open("/api/chat", payload=payload, timeout=wait_timeout)
        except OllamaError as exc:
            if not self._downgrade_for(model, exc, payload):
                raise
            payload = self._build_chat_payload(
                model, messages, stream=True, options=options, response_format=response_format,
                think=think, keep_alive=keep_alive,
            )
            response_cm = self._open("/api/chat", payload=payload, timeout=wait_timeout)
        first_line = True
        guard = (
            RepetitionGuard(max_chars=max_output_chars, inline_check=not response_format)
            if detect_repetition
            else None
        )
        try:
            with response_cm as response:
                for raw_line in response:
                    if first_line:
                        first_line = False
                        if stream_timeout is not None:
                            _set_socket_timeout(response, stream_timeout)
                    if should_stop is not None and should_stop():
                        raise OllamaCancelledError(
                            "Generation cancelled by controller.",
                        )
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(
                            f"Invalid JSON chunk from Ollama /api/chat: {line}"
                        ) from exc
                    if "error" in chunk:
                        raise OllamaError(f"Ollama error: {chunk['error']}")
                    message = chunk.get("message")
                    if isinstance(message, dict):
                        content = message.get("content", "")
                        if content:
                            text = str(content)
                            if guard is not None:
                                loop_reason = guard.feed(text)
                                if loop_reason:
                                    raise OllamaRepetitionError(
                                        loop_reason, partial_text=guard.partial_text()
                                    )
                            yield text
                    if chunk.get("done"):
                        self._collect_stats(chunk, stats)
                        break
        except TimeoutError as exc:
            if not first_line and stream_timeout is not None:
                raise OllamaStallError(
                    f"Ollama stopped streaming for {stream_timeout:g}s (generation stalled)."
                ) from exc
            raise OllamaError(self._timeout_message(self.timeout)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise OllamaError(self._timeout_message(self.timeout)) from exc
            raise OllamaError(
                f"Lost connection to Ollama at {self.base_url}: {exc.reason}."
            ) from exc

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        detect_repetition: bool = True,
        response_format: str | dict[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: Any = None,
    ) -> str:
        """Send a non-streaming /api/chat request and return the full reply."""
        payload = self._build_chat_payload(
            model, messages, stream=False, options=options, response_format=response_format,
            think=think, keep_alive=keep_alive,
        )
        try:
            try:
                response_cm = self._open("/api/chat", payload=payload)
            except OllamaError as exc:
                if not self._downgrade_for(model, exc, payload):
                    raise
                payload = self._build_chat_payload(
                    model, messages, stream=False, options=options,
                    response_format=response_format, think=think, keep_alive=keep_alive,
                )
                response_cm = self._open("/api/chat", payload=payload)
            with response_cm as response:
                raw = response.read().decode("utf-8")
        except TimeoutError as exc:
            raise OllamaError(self._timeout_message(self.timeout)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise OllamaError(self._timeout_message(self.timeout)) from exc
            raise OllamaError(
                f"Lost connection to Ollama at {self.base_url}: {exc.reason}."
            ) from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaError("Invalid JSON received from Ollama /api/chat.") from exc
        if "error" in data:
            raise OllamaError(f"Ollama error: {data['error']}")
        message = data.get("message")
        content = str(message.get("content", "")) if isinstance(message, dict) else ""
        if detect_repetition and content:
            guard = RepetitionGuard()
            loop_reason = guard.feed(content + "\n")
            if loop_reason:
                raise OllamaRepetitionError(loop_reason, partial_text=content)
        return content
