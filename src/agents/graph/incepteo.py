"""IncepteoAI - the entry agent: conversational Business Analyst and specification author."""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable

from src.agents.llm.ollama_client import (
    OllamaClient,
    OllamaRepetitionError,
    supported_kwargs,
    truncate_repetition_tail,
)
from src.agents.prompts.agents import (
    INCEPTEO_CHAT_PROMPT,
    INCEPTEO_REVISION_INSTRUCTIONS,
    INCEPTEO_SPEC_PROMPT,
)
from src.agents.tools.workspace import sanitize_app_name

INCEPTEO_NAME = "IncepteoAI"

# ---------------------------------------------------------------------------
# Spec parsing helpers
# ---------------------------------------------------------------------------

CODE_BLOCK_RE = re.compile(r"```([^\n`]*)\n(.*?)```", flags=re.DOTALL)
ALLOWED_SPEC_FENCE_LANGS = {
    "mermaid", "text", "plaintext", "txt", "ascii", "tree", "json", "yaml", "yml", "http",
    "markdown", "md", "",
}
CODE_SYNTAX_RE = re.compile(
    r"(?im)^(?:\s*(?:def\s+\w+\s*\(|async\s+def\s+\w+\s*\(|class\s+\w+[:(]|import\s+\w+|from\s+[\w.]+\s+import\s+|function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|export\s+(?:default|function|class|const)\b|<!DOCTYPE\s+html|<html\b|<script\b|CREATE\s+TABLE\b))"
)
BACKEND_FLAG_RE = re.compile(r"(?i)\bBACKEND_REQUIRED\b\s*[:=]\s*\**\s*(YES|NO)\b")
UPDATE_MARKER_RE = re.compile(r"(?im)^\s*\**REQUIREMENT_UPDATE\**\s*:\s*(.+?)\s*$")
READY_MARKER_RE = re.compile(r"(?im)^\s*\**READY_TO_BUILD\**\s*$")
BUILD_INTENT_RE = re.compile(
    r"(?i)^\s*(?:ok(?:ay)?[,! ]*)?(?:please\s+)?(?:go ahead|start building|build it|build now|"
    r"let'?s build|start (?:the )?(?:build|development)|ship it)\b"
)


def _is_forbidden_fence(lang: str, body: str, allow_diagrams: bool) -> bool:
    if not allow_diagrams:
        return True
    normalized = lang.strip().lower()
    if normalized in ALLOWED_SPEC_FENCE_LANGS:
        return bool(CODE_SYNTAX_RE.search(body))
    return True


def contains_forbidden_code(text: str, allow_diagrams: bool = False) -> bool:
    """Return True if text contains implementation code (not allowed in specifications)."""
    for match in CODE_BLOCK_RE.finditer(text):
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return True
    cleaned = CODE_BLOCK_RE.sub("", text)
    return bool(CODE_SYNTAX_RE.search(cleaned))


def strip_forbidden_code_blocks(text: str, allow_diagrams: bool = False) -> str:
    """Remove code blocks / raw code lines from a specification (no regeneration round-trip)."""
    notice = "[Code omitted: implementation code is written by the build agents.]"

    def _replace(match: re.Match[str]) -> str:
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return notice
        return match.group(0)

    result = CODE_BLOCK_RE.sub(_replace, text)
    filtered_lines = [line for line in result.splitlines() if not CODE_SYNTAX_RE.match(line)]
    return "\n".join(filtered_lines).strip()


def extract_backend_required(spec_text: str) -> bool:
    """Parse the BACKEND_REQUIRED routing flag (defaults to True if omitted)."""
    match = BACKEND_FLAG_RE.search(spec_text)
    if match:
        return match.group(1).upper() == "YES"
    return True


def extract_application_name(spec_text: str, fallback: str = "Generated_App") -> str:
    """Extract and sanitize the Application Name from the specification."""
    match = re.search(
        r"(?im)^(?:[-*\d.\s#]+)?\**(?:suggested\s+)?(?:application|project)\s+name\**\s*:\s*\**([^\n*,|`]+)",
        spec_text,
    )
    if match:
        return sanitize_app_name(match.group(1))
    return sanitize_app_name(fallback)


def parse_chat_markers(reply: str) -> tuple[str, str | None, bool]:
    """Split IncepteoAI's reply into (visible_text, requirement_update, ready_to_build)."""
    update_match = UPDATE_MARKER_RE.search(reply)
    update = update_match.group(1).strip() if update_match else None
    ready = bool(READY_MARKER_RE.search(reply))
    visible = UPDATE_MARKER_RE.sub("", reply)
    visible = READY_MARKER_RE.sub("", visible).strip()
    return visible, update, ready


def is_build_intent(text: str) -> bool:
    return bool(BUILD_INTENT_RE.match(text or ""))


def format_transcript(history: list[dict[str, str]], max_chars: int = 8000) -> str:
    lines = []
    for msg in history:
        who = "User" if msg.get("role") == "user" else INCEPTEO_NAME
        lines.append(f"{who}: {msg.get('content', '').strip()}")
    text = "\n".join(lines)
    return text[-max_chars:]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class IncepteoAI:
    """Entry agent. Chats with the user like a BA and owns the requirements specification."""

    name = INCEPTEO_NAME

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        options: dict[str, Any] | None = None,
        history_window: int = 24,
    ) -> None:
        self.client = client
        self.model = model
        self.options = options
        self.history_window = history_window
        self._lock = threading.RLock()
        self.think: bool | None = None
        self.keep_alive: Any = None
        self.extra_options: dict[str, Any] = {}
        self.first_token_timeout: float | None = None
        self.stream_timeout: float | None = None
        self.on_metrics: Callable[[str, float, dict[str, Any], int], None] | None = None

    # ----- generation helpers -------------------------------------------------------
    def _generate(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        sink: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        full = [{"role": "system", "content": system_prompt}, *messages]
        chunks: list[str] = []
        stats: dict[str, Any] = {}
        options = dict(self.options or {})
        options.update(self.extra_options)
        extra = supported_kwargs(
            self.client.chat_stream, think=self.think, keep_alive=self.keep_alive, stats=stats,
            first_token_timeout=self.first_token_timeout, stream_timeout=self.stream_timeout,
        )
        started = time.monotonic()
        try:
            for chunk in self.client.chat_stream(
                self.model, full, options=options or None, should_stop=should_stop, **extra
            ):
                chunks.append(chunk)
                if sink:
                    sink(chunk)
        except OllamaRepetitionError as exc:
            trimmed = truncate_repetition_tail(exc.partial_text)
            if len(trimmed) < 80:
                raise
            return trimmed
        finally:
            if self.on_metrics is not None:
                try:
                    self.on_metrics(self.model, time.monotonic() - started, stats, sum(len(c) for c in chunks))
                except Exception:  # noqa: BLE001
                    pass
        return "".join(chunks)

    # ----- conversation (BA mode) -------------------------------------------------
    def chat(
        self,
        history: list[dict[str, str]],
        user_text: str,
        live_status: str = "",
        spec: str = "",
        sink: Callable[[str], None] | None = None,
    ) -> tuple[str, str | None, bool]:
        """One BA conversation turn. Mutates ``history``. Returns (reply, update, ready)."""
        with self._lock:
            history.append({"role": "user", "content": user_text})
            context_parts = []
            if spec:
                context_parts.append(f"CURRENT SPECIFICATION (summary):\n{spec[:3500]}")
            if live_status:
                context_parts.append(f"LIVE RUN STATUS:\n{live_status}")
            system = INCEPTEO_CHAT_PROMPT
            if context_parts:
                system = f"{system}\n\n" + "\n\n".join(context_parts)
            window = history[-self.history_window:]
        try:
            raw = self._generate(system, window, sink=sink)
        except Exception:
            with self._lock:
                if history and history[-1].get("content") == user_text:
                    history.pop()
            raise
        visible, update, ready = parse_chat_markers(raw)
        with self._lock:
            history.append({"role": "assistant", "content": raw.strip()})
        if is_build_intent(user_text):
            ready = True
        return visible, update, ready

    # ----- specification -----------------------------------------------------------
    def write_spec(
        self,
        user_prompt: str,
        chat_history: list[dict[str, str]] | None = None,
        sink: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        """Produce the full specification. Never blocks on clarification questions."""
        parts = [f"User Application Request:\n{user_prompt.strip()}"]
        if chat_history:
            parts.append(
                "Conversation with the user so far (agreed details override the request):\n"
                + format_transcript(chat_history)
            )
        parts.append(
            "Write the complete specification now. Do not ask questions; record any defaults "
            "you choose under Assumptions."
        )
        content = "\n\n".join(parts)
        spec = self._generate(
            INCEPTEO_SPEC_PROMPT, [{"role": "user", "content": content}], sink, should_stop
        )
        return self._finalize_spec(spec, content, should_stop)

    def revise_spec(
        self,
        current_spec: str,
        change: str,
        sink: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> str:
        content = (
            f"{INCEPTEO_REVISION_INSTRUCTIONS}\n\nREQUIREMENT CHANGE:\n{change.strip()}\n\n"
            f"CURRENT SPECIFICATION:\n{current_spec}"
        )
        spec = self._generate(
            INCEPTEO_SPEC_PROMPT, [{"role": "user", "content": content}], sink, should_stop
        )
        revised = self._finalize_spec(spec, content, should_stop)
        if len(revised) < max(200, len(current_spec) // 4):
            # Model produced a fragment instead of a full spec: keep the old one plus the delta.
            return append_requirement_update(current_spec, change)
        return revised

    def _finalize_spec(
        self, spec: str, prompt: str, should_stop: Callable[[], bool] | None
    ) -> str:
        spec = spec.strip()
        if contains_forbidden_code(spec, allow_diagrams=True):
            spec = strip_forbidden_code_blocks(spec, allow_diagrams=True)
        if len(spec) < 200:
            # One concise retry instead of the old multi-round regeneration loop.
            retry = self._generate(
                INCEPTEO_SPEC_PROMPT,
                [
                    {
                        "role": "user",
                        "content": prompt
                        + "\n\nYour previous answer was incomplete. Output the full specification "
                        "in the required section format, concisely, with no code.",
                    }
                ],
                None,
                should_stop,
            ).strip()
            if contains_forbidden_code(retry, allow_diagrams=True):
                retry = strip_forbidden_code_blocks(retry, allow_diagrams=True)
            if len(retry) > len(spec):
                spec = retry
        return spec


def append_requirement_update(spec: str, change: str) -> str:
    """Deterministic fallback: record a requirement change at the end of the spec."""
    marker = "## Requirement Updates"
    if marker not in spec:
        spec = f"{spec.rstrip()}\n\n{marker}"
    return f"{spec}\n- (UPDATED) {change.strip()}"


def summarize_for_display(spec: str, max_lines: int = 14) -> str:
    lines = [ln for ln in spec.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more lines)"


__all__ = [
    "INCEPTEO_NAME",
    "IncepteoAI",
    "append_requirement_update",
    "contains_forbidden_code",
    "extract_application_name",
    "extract_backend_required",
    "format_transcript",
    "is_build_intent",
    "parse_chat_markers",
    "strip_forbidden_code_blocks",
    "summarize_for_display",
]
