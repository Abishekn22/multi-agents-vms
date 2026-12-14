"""Parallel multi-agent orchestrator with Stage 1 contract, Stage 2 parallel build, and Stage 3 live QA."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TextIO

from src.agents.llm.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaRepetitionError,
    truncate_repetition_tail,
)
from src.agents.observability.tracker import (
    DEFAULT_RUNS_DIR,
    ExecutionTracker,
    ProjectContext,
    RunStore,
    WorkflowPhase,
)
from src.agents.prompts.agents import (
    AGENT_01_PROMPT,
    AGENT_02A_PROMPT,
    AGENT_02B_PROMPT,
    AGENT_03_PROMPT,
)
from src.agents.tools.workspace import (
    DEFAULT_PROJECTS_ROOT,
    ProjectWorkspace,
    prepare_project_directory,
    sanitize_app_name,
)


class WorkflowViolationError(RuntimeError):
    """Raised when an unauthorized phase transition or handoff is attempted."""


ALLOWED_TRANSITIONS: dict[WorkflowPhase, set[WorkflowPhase]] = {
    WorkflowPhase.USER_PROMPT: {WorkflowPhase.AGENT_01_REQUIREMENTS},
    WorkflowPhase.AGENT_01_REQUIREMENTS: {
        WorkflowPhase.AGENT_01_CLARIFICATION,
        WorkflowPhase.REQUIREMENTS_SPEC,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.AGENT_01_CLARIFICATION: {
        WorkflowPhase.AGENT_01_REQUIREMENTS,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.REQUIREMENTS_SPEC: {
        WorkflowPhase.AGENT_01_REQUIREMENTS,
        WorkflowPhase.USER_APPROVAL_GATE,
        WorkflowPhase.AGENT_02_PLANNING,
    },
    WorkflowPhase.AGENT_02_PLANNING: {
        WorkflowPhase.DEVELOPMENT_BLUEPRINT,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.DEVELOPMENT_BLUEPRINT: {WorkflowPhase.USER_APPROVAL_GATE},
    WorkflowPhase.USER_APPROVAL_GATE: {
        WorkflowPhase.AGENT_01_REQUIREMENTS,
        WorkflowPhase.AGENT_02_REVISES_PLAN,
        WorkflowPhase.STAGE_2_PARALLEL_BUILD,
        WorkflowPhase.AGENT_03_DEVELOPMENT,
    },
    WorkflowPhase.AGENT_02_REVISES_PLAN: {
        WorkflowPhase.DEVELOPMENT_BLUEPRINT,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.STAGE_2_PARALLEL_BUILD: {
        WorkflowPhase.AGENT_03_DEVELOPMENT,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.AGENT_03_DEVELOPMENT: {
        WorkflowPhase.FINAL_VALIDATION,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.FINAL_VALIDATION: {
        WorkflowPhase.PROJECT_STORAGE,
        WorkflowPhase.AGENT_03_DEVELOPMENT,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.PROJECT_STORAGE: {WorkflowPhase.FINAL_DELIVERY_REPORT},
    WorkflowPhase.FINAL_DELIVERY_REPORT: {WorkflowPhase.COMPLETED},
    WorkflowPhase.COMPLETED: set(),
    WorkflowPhase.FAILED: {
        WorkflowPhase.AGENT_01_REQUIREMENTS,
        WorkflowPhase.AGENT_01_CLARIFICATION,
        WorkflowPhase.AGENT_02_PLANNING,
        WorkflowPhase.AGENT_02_REVISES_PLAN,
        WorkflowPhase.USER_APPROVAL_GATE,
        WorkflowPhase.STAGE_2_PARALLEL_BUILD,
        WorkflowPhase.AGENT_03_DEVELOPMENT,
        WorkflowPhase.FINAL_VALIDATION,
    },
}


def _infer_resume_phase(context: ProjectContext) -> WorkflowPhase:
    """Infer the active workflow phase to recover into when resuming a FAILED run."""
    for entry in reversed(context.execution_history):
        event = str(entry.get("event", ""))
        if event.startswith("transition:") and event.endswith("->FAILED"):
            source_name = event[len("transition:") : -len("->FAILED")]
            try:
                candidate = WorkflowPhase(source_name)
                if candidate != WorkflowPhase.FAILED:
                    return candidate
            except ValueError:
                pass
    if context.blueprint_approved and context.worker_results:
        return WorkflowPhase.AGENT_03_DEVELOPMENT
    if context.blueprint_approved and (
        context.requirements_spec.strip() or context.development_blueprint.strip()
    ):
        return WorkflowPhase.STAGE_2_PARALLEL_BUILD
    if context.requirements_spec.strip():
        return WorkflowPhase.USER_APPROVAL_GATE
    return WorkflowPhase.AGENT_01_REQUIREMENTS


def validate_transition(current: WorkflowPhase, target: WorkflowPhase) -> None:
    """Ensure only authorized workflow transitions occur."""
    allowed = ALLOWED_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise WorkflowViolationError(
            f"Unauthorized transition from {current.value} to {target.value}."
        )


def validate_handoff(target: WorkflowPhase, context: ProjectContext) -> None:
    """Validate deliverable prerequisites before handing off to the next stage."""
    if target == WorkflowPhase.AGENT_02_PLANNING and not context.requirements_spec.strip():
        raise WorkflowViolationError(
            "Cannot hand off without a non-empty Architecture & Contract Specification."
        )
    if target in {WorkflowPhase.STAGE_2_PARALLEL_BUILD, WorkflowPhase.AGENT_03_DEVELOPMENT}:
        if not context.blueprint_approved:
            raise WorkflowViolationError(
                "Cannot start implementation: Architecture & Contract has not been approved by the user."
            )
        spec = context.development_blueprint.strip() or context.requirements_spec.strip()
        if not spec:
            raise WorkflowViolationError(
                "Cannot start implementation without a finalized Architecture & Contract Specification."
            )
    if target == WorkflowPhase.FINAL_DELIVERY_REPORT:
        if not context.project_path or context.final_report is None:
            raise WorkflowViolationError(
                "Cannot issue Final Delivery Report without project path and report data."
            )


CODE_BLOCK_RE = re.compile(r"```([^\n`]*)\n(.*?)```", flags=re.DOTALL)
ALLOWED_BLUEPRINT_FENCE_LANGS = {
    "mermaid",
    "text",
    "plaintext",
    "txt",
    "ascii",
    "tree",
    "json",
    "yaml",
    "yml",
    "http",
    "markdown",
    "md",
}
CODE_SYNTAX_RE = re.compile(
    r"(?im)^(?:\s*(?:def\s+\w+\s*\(|async\s+def\s+\w+\s*\(|class\s+\w+[:(]|import\s+\w+|from\s+[\w.]+\s+import\s+|function\s+\w+\s*\(|(?:const|let|var)\s+\w+\s*=|export\s+(?:default|function|class|const)\b|<!DOCTYPE\s+html|<html\b|<script\b|CREATE\s+TABLE\b))"
)


def _is_forbidden_fence(lang: str, body: str, allow_diagrams: bool) -> bool:
    if not allow_diagrams:
        return True
    normalized = lang.strip().lower()
    if normalized in ALLOWED_BLUEPRINT_FENCE_LANGS:
        return bool(CODE_SYNTAX_RE.search(body))
    if normalized:
        return True
    return bool(CODE_SYNTAX_RE.search(body))


def contains_forbidden_code(text: str, allow_diagrams: bool = False) -> bool:
    """Return True if text contains implementation code prohibited for Agent 01."""
    for match in CODE_BLOCK_RE.finditer(text):
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return True
    cleaned = CODE_BLOCK_RE.sub("", text)
    return bool(CODE_SYNTAX_RE.search(cleaned))


def strip_forbidden_code_blocks(text: str, allow_diagrams: bool = False) -> str:
    """Remove any forbidden code blocks or raw code lines as a final safety net."""
    notice = "[Code omitted: only build agents write implementation code after approval.]"

    def _replace(match: re.Match[str]) -> str:
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return notice
        return match.group(0)

    result = CODE_BLOCK_RE.sub(_replace, text)
    filtered_lines = [
        line for line in result.splitlines() if not CODE_SYNTAX_RE.match(line)
    ]
    return "\n".join(filtered_lines).strip()


BACKEND_FLAG_RE = re.compile(
    r"(?i)\bBACKEND_REQUIRED\b\s*[:=]\s*\**\s*(YES|NO)\b"
)


def extract_backend_required(spec_text: str) -> bool:
    """Parse Agent 01's BACKEND_REQUIRED routing flag (defaults to True if omitted)."""
    match = BACKEND_FLAG_RE.search(spec_text)
    if match:
        return match.group(1).upper() == "YES"
    return True


def _resolve_backend_required(ctx: ProjectContext) -> bool:
    if ctx.backend_required is not None:
        return ctx.backend_required
    return extract_backend_required(ctx.requirements_spec)


def extract_application_name(spec_text: str, fallback: str = "Generated_App") -> str:
    """Extract and sanitize the Application Name from Agent 01's specification."""
    match = re.search(
        r"(?im)^(?:[-*\d.\s#]+)?\**(?:suggested\s+)?(?:application|project)\s+name\**\s*:\s*\**([^\n*,|]+)",
        spec_text,
    )
    if match:
        return sanitize_app_name(match.group(1))
    return sanitize_app_name(fallback)


def extract_json_action(raw_text: str) -> dict[str, Any]:
    """Parse the first valid JSON tool action object from build/QA agent output."""
    text = raw_text.strip()
    decoder = json.JSONDecoder()
    idx = 0
    last_error: Exception | None = None
    while idx < len(text):
        start = text.find("{", idx)
        if start == -1:
            break
        try:
            parsed, _ = decoder.raw_decode(text, start)
            if isinstance(parsed, dict) and "action" in parsed:
                return parsed
            last_error = ValueError(
                "JSON response must be an object containing an 'action' field."
            )
        except json.JSONDecodeError as exc:
            last_error = exc
        idx = start + 1
    if last_error is not None:
        raise last_error
    raise ValueError("JSON response must be an object containing an 'action' field.")


def format_delivery_report(report: dict[str, Any]) -> str:
    """Render Agent 03's Final Delivery Report for terminal display."""
    lines = ["", "=" * 60, "FINAL DELIVERY REPORT", "=" * 60]
    fields = [
        ("Application Name", "application_name"),
        ("Project Location", "project_location"),
        ("Status", "status"),
        ("Live Frontend URL", "live_frontend_url"),
        ("Live Backend URL", "live_backend_url"),
        ("API Docs URL", "api_docs_url"),
        ("Technology Stack", "technology_stack"),
        ("Implemented Modules", "implemented_modules"),
        ("Completed Features", "completed_features"),
        ("Frontend URL", "frontend_url"),
        ("Backend URL", "backend_url"),
        ("Database Status", "database_status"),
        ("Test & Health Check Output", "test_and_health_check_output"),
        ("Test Execution Results", "test_execution_results"),
        ("Fixes Applied", "fixes_applied"),
        ("How To Stop / Restart", "how_to_stop_or_restart"),
        ("Remaining Issues", "remaining_issues"),
        ("Run Instructions", "run_instructions"),
    ]
    for label, key in fields:
        value = report.get(key)
        if isinstance(value, list):
            if value:
                lines.append(f"{label}:")
                for item in value:
                    lines.append(f"  - {item}")
        elif value:
            lines.append(f"{label}: {value}")
    lines.append("=" * 60)
    return "\n".join(lines)


class MultiAgentOrchestrator:
    """Coordinates Stage 1 (Agent 01), parallel Stage 2 (02A + 02B), and Stage 3 (Agent 03)."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        projects_root: Path = DEFAULT_PROJECTS_ROOT,
        input_fn: Callable[[str], str] = input,
        out: TextIO = sys.stdout,
        options: dict[str, Any] | None = None,
        max_build_steps: int = 40,
    ) -> None:
        self.client = client
        self.model = model
        self.store = RunStore(runs_dir=runs_dir)
        self.projects_root = Path(projects_root)
        self.input_fn = input_fn
        self.out = out
        self.options = options
        self.max_build_steps = max_build_steps
        self._out_lock = threading.Lock()

    def _write_out(self, text: str) -> None:
        with self._out_lock:
            self.out.write(text)
            self.out.flush()

    def _stream_agent_response(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> str:
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        chunks: list[str] = []
        try:
            for chunk in self.client.chat_stream(
                self.model, full_messages, options=self.options
            ):
                self._write_out(chunk)
                chunks.append(chunk)
        except OllamaRepetitionError as exc:
            self._write_out("\n")
            raise exc
        self._write_out("\n")
        return "".join(chunks)

    def _stream_json_agent_response(
        self,
        agent_label: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        step: int,
    ) -> str:
        """Stream a JSON-emitting agent turn while avoiding raw JSON noise."""
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        chunks: list[str] = []
        self._write_out(f"[{agent_label} #{step}] Generating...\n")
        for chunk in self.client.chat_stream(
            self.model, full_messages, options=self.options
        ):
            chunks.append(chunk)
        return "".join(chunks)

    def _fail_run(
        self, tracker: ExecutionTracker, agent: str, reason: str
    ) -> None:
        """Record a blocker, mark the run FAILED, and print a resume command."""
        ctx = tracker.context
        tracker.record_blocker(reason)
        self._transition(tracker, WorkflowPhase.FAILED, agent=agent, reason=reason)
        self._write_out(
            f"\n[Orchestrator] Run {ctx.run_id} failed ({reason}). Resume later with:\n"
            f"  python main.py --resume {ctx.run_id}\n"
        )

    def _call_with_timeout_retry(
        self,
        tracker: ExecutionTracker,
        agent_name: str,
        fn: Callable[[], str],
    ) -> str:
        """Retry once if Ollama times out (e.g., during initial model cold-load)."""
        try:
            return fn()
        except OllamaError as exc:
            if isinstance(exc, OllamaRepetitionError) or "timed out" not in str(exc).lower():
                raise
            self._write_out(
                f"\n[Orchestrator] {agent_name} request timed out; retrying once...\n"
            )
            tracker.record_event(
                agent=agent_name,
                event="ollama_timeout_retry",
                status="warning",
                details=str(exc),
            )
            return fn()

    def _generate_with_loop_guard(
        self,
        tracker: ExecutionTracker,
        agent_name: str,
        system_prompt: str,
        base_prompt: str,
        allow_diagrams: bool = False,
    ) -> str:
        """Stream an agent response while breaking repetition loops and enforcing no-code."""
        try:
            response = self._call_with_timeout_retry(
                tracker,
                agent_name,
                lambda: self._stream_agent_response(
                    system_prompt, [{"role": "user", "content": base_prompt}]
                ),
            )
        except OllamaRepetitionError as exc:
            self._write_out(
                f"\n[Orchestrator] Repetition loop detected in {agent_name} ({exc}). "
                "Stopping loop and regenerating concisely...\n"
            )
            tracker.record_event(
                agent=agent_name,
                event="repetition_loop_retry",
                status="warning",
                details=str(exc),
            )
            anti_loop_prompt = (
                f"{base_prompt}\n\n"
                "CRITICAL ANTI-LOOP INSTRUCTION: Your previous response got stuck in a "
                "repetition loop. Produce a concise, complete response without repeating lines "
                "or sections. Keep any folder structure to at most 3 directory levels and under "
                "25 lines total."
            )
            try:
                response = self._stream_agent_response(
                    system_prompt, [{"role": "user", "content": anti_loop_prompt}]
                )
            except OllamaRepetitionError as exc2:
                cleaned = truncate_repetition_tail(exc2.partial_text)
                if len(cleaned) < 120:
                    raise
                self._write_out(
                    f"\n[Orchestrator] Trimmed trailing repetition from {agent_name} output.\n"
                )
                tracker.record_event(
                    agent=agent_name,
                    event="repetition_tail_trimmed",
                    status="warning",
                    details=str(exc2),
                )
                response = cleaned

        return self._enforce_no_code(
            tracker=tracker,
            agent_name=agent_name,
            system_prompt=system_prompt,
            base_prompt=base_prompt,
            response=response,
            allow_diagrams=allow_diagrams,
        )

    def _enforce_no_code(
        self,
        tracker: ExecutionTracker,
        agent_name: str,
        system_prompt: str,
        base_prompt: str,
        response: str,
        allow_diagrams: bool = False,
    ) -> str:
        """Ensure Agent 01 never passes rough/implementation code downstream."""
        current = response
        notice = "[Code omitted: only build agents write implementation code after approval.]"
        if not contains_forbidden_code(current, allow_diagrams=allow_diagrams):
            return current

        stripped = strip_forbidden_code_blocks(current, allow_diagrams=allow_diagrams)
        meaningful = stripped.replace(notice, "").strip()
        if len(meaningful) >= 200:
            self._write_out(
                f"\n[Orchestrator] Removed prohibited code snippet from {agent_name} output "
                "(only build agents write code); proceeding.\n"
            )
            tracker.record_event(
                agent=agent_name,
                event="no_code_blocks_stripped",
                status="warning",
                details="Stripped code snippet while preserving valid deliverable.",
            )
            return stripped

        for attempt in range(1, 3):
            self._write_out(
                f"\n[Orchestrator] Code detected in {agent_name} output "
                "(only build agents may write code). Regenerating without code...\n"
            )
            tracker.record_event(
                agent=agent_name,
                event=f"no_code_violation_retry_{attempt}",
                status="warning",
                details="Detected prohibited code block or code syntax.",
            )
            correction = (
                "POLICY VIOLATION: Your previous output included code blocks or implementation code. "
                "Agent 01 is STRICTLY FORBIDDEN from writing any code, rough code, "
                "or code snippets—only build agents write code after user approval.\n"
                "Rewrite your complete deliverable using ONLY Markdown headings, bullet lists, "
                "and Markdown tables, with ZERO code blocks or code snippets."
            )
            try:
                current = self._stream_agent_response(
                    system_prompt,
                    [
                        {"role": "user", "content": base_prompt},
                        {"role": "assistant", "content": current},
                        {"role": "user", "content": correction},
                    ],
                )
            except OllamaRepetitionError as exc:
                cleaned = truncate_repetition_tail(exc.partial_text)
                if cleaned:
                    current = cleaned
                break
            if not contains_forbidden_code(current, allow_diagrams=allow_diagrams):
                return current

        tracker.record_event(
            agent=agent_name,
            event="no_code_blocks_stripped",
            status="warning",
            details="Stripped residual code blocks after retry limit.",
        )
        return strip_forbidden_code_blocks(current, allow_diagrams=allow_diagrams)

    def _transition(
        self,
        tracker: ExecutionTracker,
        target: WorkflowPhase,
        agent: str,
        reason: str = "",
    ) -> None:
        with tracker._lock:
            validate_transition(tracker.context.phase, target)
            validate_handoff(target, tracker.context)
            tracker.transition(target, agent=agent, reason=reason)

    def run_new(self, user_prompt: str) -> ProjectContext:
        """Start the parallel multi-agent workflow from a user prompt."""
        context = ProjectContext.new(model=self.model, user_prompt=user_prompt)
        self.store.save(context)
        self._write_out(
            f"\n[Orchestrator] Started run {context.run_id} (model: {self.model})\n"
        )
        return self.execute(context)

    def resume(self, run_id: str) -> ProjectContext:
        """Resume a previously persisted workflow run."""
        context = self.store.load(run_id)
        if self.model:
            context.model = self.model
        if context.phase == WorkflowPhase.FAILED:
            target_phase = _infer_resume_phase(context)
            tracker = ExecutionTracker(context, self.store)
            self._transition(
                tracker,
                target_phase,
                agent="orchestrator",
                reason="Resuming previously failed run",
            )
            self._write_out(
                f"\n[Orchestrator] Recovered failed run {context.run_id} -> "
                f"phase {context.phase.value}\n"
            )
        else:
            self._write_out(
                f"\n[Orchestrator] Resuming run {context.run_id} at phase {context.phase.value}\n"
            )
        return self.execute(context)

    def execute(self, context: ProjectContext) -> ProjectContext:
        """Drive the workflow state machine from context.phase until pause or completion."""
        tracker = ExecutionTracker(context, self.store)

        if context.phase == WorkflowPhase.USER_PROMPT:
            self._transition(
                tracker,
                WorkflowPhase.AGENT_01_REQUIREMENTS,
                agent="orchestrator",
                reason="Initial user prompt received",
            )

        if context.phase in {
            WorkflowPhase.AGENT_01_REQUIREMENTS,
            WorkflowPhase.AGENT_01_CLARIFICATION,
        }:
            self._run_agent_01(tracker)

        if context.phase in {
            WorkflowPhase.REQUIREMENTS_SPEC,
            WorkflowPhase.DEVELOPMENT_BLUEPRINT,
        }:
            self._transition(
                tracker,
                WorkflowPhase.USER_APPROVAL_GATE,
                agent="orchestrator",
                reason="Architecture and contract presented at approval gate",
            )

        while context.phase == WorkflowPhase.USER_APPROVAL_GATE:
            approved = self._handle_approval_gate(tracker)
            if not approved:
                return context

        if context.phase == WorkflowPhase.STAGE_2_PARALLEL_BUILD:
            self._run_stage_2_parallel(tracker)

        if context.phase == WorkflowPhase.AGENT_03_DEVELOPMENT:
            self._run_agent_03(tracker)

        return context

    def _run_agent_01(
        self, tracker: ExecutionTracker, revision_feedback: str = ""
    ) -> None:
        ctx = tracker.context
        for round_idx in range(3):
            if ctx.phase == WorkflowPhase.AGENT_01_CLARIFICATION:
                self._write_out("\n[Agent 01 Clarification Needed]\n")
                answer = self.input_fn("Your answers: ").strip()
                ctx.clarifications[-1]["answer"] = answer
                self.store.save(ctx)
                self._transition(
                    tracker,
                    WorkflowPhase.AGENT_01_REQUIREMENTS,
                    agent="user",
                    reason="Clarification answers provided",
                )

            self._write_out("\n" + "=" * 60 + "\n")
            self._write_out("STAGE 1 - AGENT 01: REQUIREMENTS, ARCHITECTURE & CONTRACT ARCHITECT\n")
            self._write_out("=" * 60 + "\n")

            clarification_block = ""
            if ctx.clarifications:
                pairs = [
                    f"Questions:\n{c['question']}\nUser Answers:\n{c.get('answer', '')}"
                    for c in ctx.clarifications
                ]
                clarification_block = "\n\nClarifications:\n" + "\n---\n".join(pairs)

            revision_block = ""
            if revision_feedback:
                revision_block = (
                    f"\n\nPrevious Architecture & Contract:\n{ctx.requirements_spec}\n\n"
                    f"User Requested Revisions (incorporate all of these):\n{revision_feedback}"
                )

            prompt_content = (
                f"User Application Request:\n{ctx.user_prompt}"
                f"{clarification_block}"
                f"{revision_block}\n\n"
                + (
                    "All clarifications have been answered. Produce the complete Requirements, "
                    "Architecture & Contract specification now without asking more questions."
                    if round_idx == 2 or revision_feedback
                    else ""
                )
            ).strip()

            try:
                response = self._generate_with_loop_guard(
                    tracker=tracker,
                    agent_name="agent_01",
                    system_prompt=AGENT_01_PROMPT,
                    base_prompt=prompt_content,
                    allow_diagrams=True,
                )
            except OllamaError as exc:
                self._fail_run(tracker, agent="agent_01", reason=str(exc))
                raise

            if (
                not revision_feedback
                and response.lstrip().startswith("[CLARIFICATION_NEEDED]")
                and round_idx < 2
            ):
                ctx.clarifications.append({"question": response.strip(), "answer": ""})
                self._transition(
                    tracker,
                    WorkflowPhase.AGENT_01_CLARIFICATION,
                    agent="agent_01",
                    reason="Clarification requested from user",
                )
                continue

            ctx.requirements_spec = response.strip()
            ctx.development_blueprint = ctx.requirements_spec
            ctx.backend_required = extract_backend_required(ctx.requirements_spec)
            ctx.application_name = extract_application_name(
                ctx.requirements_spec, fallback=ctx.application_name or "Generated_App"
            )
            flag = "YES" if ctx.backend_required else "NO"
            self._write_out(f"\n[Orchestrator] Routing flag: BACKEND_REQUIRED={flag}\n")
            tracker.record_event(
                agent="orchestrator",
                event="routing_decision",
                status="ok",
                details=f"BACKEND_REQUIRED={flag}",
            )
            self._transition(
                tracker,
                WorkflowPhase.REQUIREMENTS_SPEC,
                agent="agent_01",
                reason="Architecture and API/Data contract completed",
            )
            return

    def _handle_approval_gate(self, tracker: ExecutionTracker) -> bool:
        ctx = tracker.context
        flag = "YES" if _resolve_backend_required(ctx) else "NO"
        self._write_out("\n" + "-" * 60 + "\n")
        self._write_out("APPROVAL GATE (Stage 1 -> Stage 2 Parallel Build)\n")
        self._write_out(
            f"Run ID: {ctx.run_id} | Application: {ctx.application_name} | "
            f"BACKEND_REQUIRED={flag}\n"
        )
        self._write_out(
            "Options: 'approve' to launch Stage 2 (Frontend + Backend in parallel), "
            "'pause' to save & exit, or type revision instructions for Agent 01.\n"
        )
        decision = self.input_fn("Approval decision: ").strip()

        normalized = decision.lower()
        if normalized in {"approve", "approved", "yes", "y"}:
            ctx.blueprint_approved = True
            self._transition(
                tracker,
                WorkflowPhase.STAGE_2_PARALLEL_BUILD,
                agent="user",
                reason="Architecture and contract explicitly approved by user",
            )
            return True

        if normalized in {"pause", "quit", "exit", "stop"}:
            self.store.save(ctx)
            self._write_out(
                f"\n[Orchestrator] Paused at approval gate. Resume later with:\n"
                f"  python main.py --resume {ctx.run_id}\n"
            )
            return False

        if not decision:
            self._write_out("Please enter 'approve', 'pause', or specific revision notes.\n")
            return True

        ctx.blueprint_revisions.append(ctx.requirements_spec)
        self._transition(
            tracker,
            WorkflowPhase.AGENT_01_REQUIREMENTS,
            agent="user",
            reason=f"Revision requested: {decision[:120]}",
        )
        self._run_agent_01(tracker, revision_feedback=decision)
        self._transition(
            tracker,
            WorkflowPhase.USER_APPROVAL_GATE,
            agent="orchestrator",
            reason="Revised specification returned to approval gate",
        )
        return True

    def _resolve_project_conflict(self, existing_path: Path) -> str:
        self._write_out(
            f"\n[Project Storage] Directory already exists: {existing_path}\n"
        )
        choice = self.input_fn(
            "Choose action: 'version' (create _v2), 'update' (modify existing), or 'cancel': "
        ).strip()
        return choice or "cancel"

    def _ensure_project_workspace(self, ctx: ProjectContext) -> ProjectWorkspace:
        backend_required = _resolve_backend_required(ctx)
        if not ctx.project_path:
            project_dir = prepare_project_directory(
                ctx.application_name or "Generated_App",
                projects_root=self.projects_root,
                conflict_resolver=self._resolve_project_conflict,
            )
            ctx.project_path = str(project_dir)
            self.store.save(ctx)
        else:
            project_dir = Path(ctx.project_path)

        workspace = ProjectWorkspace(project_dir)
        workspace.initialize_standard_layout(backend_required=backend_required)
        return workspace

    def _run_stage_2_parallel(self, tracker: ExecutionTracker) -> None:
        ctx = tracker.context
        validate_handoff(WorkflowPhase.STAGE_2_PARALLEL_BUILD, ctx)
        backend_required = _resolve_backend_required(ctx)
        workspace = self._ensure_project_workspace(ctx)

        self._write_out("\n" + "=" * 60 + "\n")
        self._write_out("STAGE 2: PARALLEL EXECUTION (AGENT 02A FRONTEND + AGENT 02B BACKEND)\n")
        self._write_out("=" * 60 + "\n")
        self._write_out(
            f"[Stage 2] Project directory: {workspace.project_root} "
            f"(BACKEND_REQUIRED={'YES' if backend_required else 'NO'})\n"
        )

        spec = ctx.requirements_spec.strip() or ctx.development_blueprint.strip()
        if not ctx.agent_02a_messages:
            ctx.agent_02a_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Implement the frontend for `{ctx.application_name}` inside `frontend/` "
                        f"(relative to `{workspace.project_root.name}`).\n\n"
                        f"Approved Architecture & API Contract (from Agent 01):\n{spec}\n\n"
                        "Use `write_files` batches to create all frontend files, run quick static/build "
                        "checks if appropriate, and finish with `complete_worker`."
                    ),
                }
            )
        if backend_required and not ctx.agent_02b_messages:
            ctx.agent_02b_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Implement the backend and database for `{ctx.application_name}` inside "
                        f"`backend/` / `database/` (relative to `{workspace.project_root.name}`).\n\n"
                        f"Approved Architecture & API Contract (from Agent 01):\n{spec}\n\n"
                        "Use `write_files` batches to create all backend files and `.env.example`, "
                        "run quick syntax/dependency checks, and finish with `complete_worker`."
                    ),
                }
            )
        self.store.save(ctx)

        def run_frontend() -> None:
            if ctx.worker_results.get("frontend"):
                self._write_out("[Agent 02A] Already completed in saved checkpoint; skipping.\n")
                return
            result = self._run_worker_loop(
                tracker=tracker,
                agent_name="agent_02a",
                agent_label="Agent 02A:Frontend",
                system_prompt=AGENT_02A_PROMPT,
                messages=ctx.agent_02a_messages,
                workspace=workspace,
                blocked_prefixes=("backend/", "database/"),
                expected_terminal_action="complete_worker",
            )
            with tracker._lock:
                ctx.worker_results["frontend"] = result
                self.store.save(ctx)

        def run_backend() -> None:
            if not backend_required:
                skipped = {
                    "action": "complete_worker",
                    "worker": "backend",
                    "activated": False,
                    "files_created": [],
                    "notes": "Skipped immediately because BACKEND_REQUIRED=NO.",
                }
                with tracker._lock:
                    ctx.worker_results["backend"] = skipped
                    self.store.save(ctx)
                self._write_out(
                    "[Agent 02B:Backend] BACKEND_REQUIRED=NO -> exited with activated=false.\n"
                )
                tracker.record_event(
                    agent="agent_02b",
                    event="backend_skipped",
                    status="ok",
                    details="BACKEND_REQUIRED=NO",
                )
                return
            if ctx.worker_results.get("backend"):
                self._write_out("[Agent 02B] Already completed in saved checkpoint; skipping.\n")
                return
            result = self._run_worker_loop(
                tracker=tracker,
                agent_name="agent_02b",
                agent_label="Agent 02B:Backend",
                system_prompt=AGENT_02B_PROMPT,
                messages=ctx.agent_02b_messages,
                workspace=workspace,
                blocked_prefixes=("frontend/",),
                expected_terminal_action="complete_worker",
            )
            with tracker._lock:
                ctx.worker_results["backend"] = result
                self.store.save(ctx)

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_fe = pool.submit(run_frontend)
                fut_be = pool.submit(run_backend)
                fut_fe.result()
                fut_be.result()
        except (OllamaError, RuntimeError) as exc:
            self._fail_run(tracker, agent="stage_2_parallel", reason=str(exc))
            raise

        self._transition(
            tracker,
            WorkflowPhase.AGENT_03_DEVELOPMENT,
            agent="orchestrator",
            reason="Stage 2 parallel frontend/backend workers completed",
        )

    def _run_agent_03(self, tracker: ExecutionTracker) -> None:
        ctx = tracker.context
        validate_handoff(WorkflowPhase.AGENT_03_DEVELOPMENT, ctx)
        workspace = self._ensure_project_workspace(ctx)

        self._write_out("\n" + "=" * 60 + "\n")
        self._write_out("STAGE 3 - AGENT 03: SENIOR FULL-STACK QA & LIVE DELIVERY ENGINEER\n")
        self._write_out("=" * 60 + "\n")
        self._write_out(f"[Agent 03] Project directory: {workspace.project_root}\n")

        if not ctx.agent_03_messages:
            spec = ctx.requirements_spec.strip() or ctx.development_blueprint.strip()
            worker_summary = json.dumps(ctx.worker_results, indent=2) if ctx.worker_results else "{}"
            existing_files = json.dumps(workspace.list_files(), indent=2)
            ctx.agent_03_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Audit, test, fix, and deploy live `{ctx.application_name}` inside "
                        f"`{workspace.project_root.name}`.\n\n"
                        f"Approved Architecture & API Contract (from Agent 01):\n{spec}\n\n"
                        f"Stage 2 Parallel Worker Reports:\n{worker_summary}\n\n"
                        f"Current Project Files:\n{existing_files}\n\n"
                        "Perform your Integration Audit, write README.md (and .env if needed), "
                        "run tests/build checks, start detached background server(s), verify HTTP 200 "
                        "health checks, leave servers running live, and emit `complete`."
                    ),
                }
            )
            self.store.save(ctx)

        try:
            action_obj = self._run_worker_loop(
                tracker=tracker,
                agent_name="agent_03",
                agent_label="Agent 03:QA&Live",
                system_prompt=AGENT_03_PROMPT,
                messages=ctx.agent_03_messages,
                workspace=workspace,
                blocked_prefixes=(),
                expected_terminal_action="complete",
            )
        except (OllamaError, RuntimeError) as exc:
            self._fail_run(tracker, agent="agent_03", reason=str(exc))
            raise

        report = action_obj.get("report")
        if not isinstance(report, dict):
            report = {"application_name": ctx.application_name}
        report.setdefault("application_name", ctx.application_name)
        report.setdefault("project_location", str(workspace.project_root))
        ctx.final_report = report

        self._transition(
            tracker,
            WorkflowPhase.FINAL_VALIDATION,
            agent="agent_03",
            reason="Agent 03 verified live deployment and requested final validation",
        )
        self._transition(
            tracker,
            WorkflowPhase.PROJECT_STORAGE,
            agent="orchestrator",
            reason=f"Verified project stored at {workspace.project_root}",
        )
        self._transition(
            tracker,
            WorkflowPhase.FINAL_DELIVERY_REPORT,
            agent="agent_03",
            reason="Final live delivery report compiled",
        )
        self._transition(
            tracker,
            WorkflowPhase.COMPLETED,
            agent="orchestrator",
            reason="Multi-agent parallel delivery completed",
        )
        self._write_out(format_delivery_report(report) + "\n")

    def _run_worker_loop(
        self,
        tracker: ExecutionTracker,
        agent_name: str,
        agent_label: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        workspace: ProjectWorkspace,
        blocked_prefixes: tuple[str, ...],
        expected_terminal_action: str,
    ) -> dict[str, Any]:
        """Shared JSON tool-execution loop for Agent 02A, Agent 02B, and Agent 03."""
        ctx = tracker.context
        consecutive_parse_errors = 0
        last_action_sig: tuple[str, str, str] | None = None
        repeat_action_count = 0

        for step in range(1, self.max_build_steps + 1):
            with tracker._lock:
                window_messages = (
                    list(messages)
                    if len(messages) <= 13
                    else [messages[0], *messages[-12:]]
                )

            try:
                raw_reply = self._call_with_timeout_retry(
                    tracker,
                    agent_name,
                    lambda: self._stream_json_agent_response(
                        agent_label, system_prompt, window_messages, step=step
                    ),
                )
            except OllamaRepetitionError as exc:
                raw_reply = truncate_repetition_tail(exc.partial_text)
                tracker.record_event(
                    agent=agent_name,
                    event=f"{agent_name}_repetition_loop",
                    status="warning",
                    details=str(exc),
                )

            with tracker._lock:
                messages.append({"role": "assistant", "content": raw_reply})

            try:
                action_obj = extract_json_action(raw_reply)
                consecutive_parse_errors = 0
            except (json.JSONDecodeError, ValueError) as exc:
                consecutive_parse_errors += 1
                if consecutive_parse_errors >= 3:
                    raise RuntimeError(
                        f"{agent_label} failed to produce valid JSON action: {exc}"
                    ) from exc
                with tracker._lock:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Invalid JSON action ({exc}). Respond with ONLY a single valid JSON "
                                f"object using action write_files, read_file, list_files, run_command, "
                                f"or {expected_terminal_action}."
                            ),
                        }
                    )
                    self.store.save(ctx)
                continue

            action = str(action_obj.get("action", "")).strip()
            target_key = self._action_target_key(action_obj)
            payload_source = json.dumps(
                action_obj.get("files", action_obj.get("content", "")),
                sort_keys=True,
            )
            content_hash = hashlib.sha1(payload_source.encode("utf-8")).hexdigest()[:12]
            action_sig = (action, target_key, content_hash)

            if action_sig == last_action_sig:
                repeat_action_count += 1
            else:
                last_action_sig = action_sig
                repeat_action_count = 1

            if repeat_action_count >= 5:
                raise RuntimeError(
                    f"{agent_label} stuck repeating identical '{action}' action ({target_key})."
                )

            if repeat_action_count >= 3 and action != expected_terminal_action:
                self._write_out(
                    f"[{agent_label} #{step}] Repeated action '{action}' blocked; steering to next step.\n"
                )
                tracker.record_event(
                    agent=agent_name,
                    event="repeated_action_blocked",
                    status="warning",
                    details=f"{action} {target_key}",
                )
                with tracker._lock:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"LOOP DETECTED: You repeated '{action}' on '{target_key}' "
                                f"{repeat_action_count} times. Do NOT repeat this call. "
                                f"Move to the next file, fix the issue differently, or emit "
                                f"'{expected_terminal_action}' if done."
                            ),
                        }
                    )
                    self.store.save(ctx)
                continue

            if action == expected_terminal_action or (
                expected_terminal_action == "complete_worker" and action == "complete"
            ):
                self._write_out(f"[{agent_label} #{step}] {action} -> done\n")
                return action_obj

            tool_feedback = self._execute_tool_action(
                action_obj=action_obj,
                workspace=workspace,
                tracker=tracker,
                agent_label=agent_label,
                step=step,
                blocked_prefixes=blocked_prefixes,
            )
            with tracker._lock:
                messages.append({"role": "user", "content": tool_feedback})
                self.store.save(ctx)

        raise RuntimeError(
            f"{agent_label} exceeded max_build_steps ({self.max_build_steps}) without completing."
        )

    @staticmethod
    def _action_target_key(action_obj: dict[str, Any]) -> str:
        if "files" in action_obj and isinstance(action_obj["files"], list):
            paths = [str(f.get("path", "")) for f in action_obj["files"] if isinstance(f, dict)]
            return ",".join(paths)
        return str(action_obj.get("path", action_obj.get("command", "")))

    def _execute_tool_action(
        self,
        action_obj: dict[str, Any],
        workspace: ProjectWorkspace,
        tracker: ExecutionTracker,
        agent_label: str,
        step: int,
        blocked_prefixes: tuple[str, ...] = (),
    ) -> str:
        action = str(action_obj.get("action", "")).strip()
        try:
            if action == "write_files":
                files = action_obj.get("files")
                if not isinstance(files, list) or not files:
                    raise ValueError("'write_files' requires a non-empty 'files' list.")
                written = workspace.write_files(files, blocked_prefixes=blocked_prefixes)
                summary = str(action_obj.get("summary") or f"write {len(written)} files")
                tracker.add_completed_task(f"[{agent_label}] {summary}")
                self._write_out(
                    f"[{agent_label} #{step}] write_files -> {', '.join(written)}\n"
                )
                return json.dumps({"ok": True, "written": written})

            if action == "write_file":
                rel_path = str(action_obj["path"])
                content = str(action_obj["content"])
                written = workspace.write_file(
                    rel_path, content, blocked_prefixes=blocked_prefixes
                )
                summary = str(action_obj.get("summary") or f"write {written}")
                tracker.add_completed_task(f"[{agent_label}] {summary}")
                self._write_out(f"[{agent_label} #{step}] write_file -> {written}\n")
                return json.dumps({"ok": True, "written": written})

            if action == "read_file":
                rel_path = str(action_obj["path"])
                content = workspace.read_file(rel_path)
                self._write_out(f"[{agent_label} #{step}] read_file -> {rel_path}\n")
                return json.dumps({"ok": True, "path": rel_path, "content": content})

            if action == "list_files":
                files = workspace.list_files()
                self._write_out(
                    f"[{agent_label} #{step}] list_files ({len(files)} files)\n"
                )
                return json.dumps({"ok": True, "files": files})

            if action == "run_command":
                command = str(action_obj["command"])
                self._write_out(f"[{agent_label} #{step}] run_command -> {command}\n")
                result = workspace.run_command(command)
                tracker.record_test_result(
                    f"[{agent_label}] {command}",
                    int(result["exit_code"]),
                    f"{result['stdout']}\n{result['stderr']}".strip(),
                )
                if result["exit_code"] == 0:
                    tracker.add_completed_task(
                        f"[{agent_label}] "
                        + str(action_obj.get("summary") or f"command: {command}")
                    )
                else:
                    tracker.add_failed_task(
                        f"[{agent_label}] command: {command}",
                        f"Exit {result['exit_code']}: {result['stderr'] or result['stdout']}",
                    )
                self._write_out(
                    f"[{agent_label} #{step}] exit_code={result['exit_code']}\n"
                )
                return json.dumps(result)

            return json.dumps({"ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            tracker.add_failed_task(f"[{agent_label}] {action}", str(exc))
            self._write_out(f"[{agent_label} #{step}] error -> {exc}\n")
            return json.dumps({"ok": False, "error": str(exc)})
