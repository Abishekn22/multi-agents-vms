"""Centralized three-agent orchestrator with strict gates and resumable state."""

from __future__ import annotations

import hashlib
import json
import re
import sys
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
    AGENT_02_PROMPT,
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
        WorkflowPhase.AGENT_02_PLANNING,
    },
    WorkflowPhase.AGENT_02_PLANNING: {
        WorkflowPhase.DEVELOPMENT_BLUEPRINT,
        WorkflowPhase.FAILED,
    },
    WorkflowPhase.DEVELOPMENT_BLUEPRINT: {WorkflowPhase.USER_APPROVAL_GATE},
    WorkflowPhase.USER_APPROVAL_GATE: {
        WorkflowPhase.AGENT_02_REVISES_PLAN,
        WorkflowPhase.AGENT_03_DEVELOPMENT,
    },
    WorkflowPhase.AGENT_02_REVISES_PLAN: {
        WorkflowPhase.DEVELOPMENT_BLUEPRINT,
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
    if context.blueprint_approved and context.development_blueprint.strip():
        return WorkflowPhase.AGENT_03_DEVELOPMENT
    if context.development_blueprint.strip():
        return WorkflowPhase.USER_APPROVAL_GATE
    if context.requirements_spec.strip():
        return WorkflowPhase.AGENT_02_PLANNING
    return WorkflowPhase.AGENT_01_REQUIREMENTS


def validate_transition(current: WorkflowPhase, target: WorkflowPhase) -> None:
    """Ensure only authorized workflow transitions occur."""
    allowed = ALLOWED_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise WorkflowViolationError(
            f"Unauthorized transition from {current.value} to {target.value}."
        )


def validate_handoff(target: WorkflowPhase, context: ProjectContext) -> None:
    """Validate deliverable prerequisites before handing off to the next agent."""
    if target == WorkflowPhase.AGENT_02_PLANNING and not context.requirements_spec.strip():
        raise WorkflowViolationError(
            "Cannot hand off to Agent 02 without a non-empty Requirements Specification."
        )
    if target == WorkflowPhase.AGENT_03_DEVELOPMENT:
        if not context.blueprint_approved:
            raise WorkflowViolationError(
                "Cannot start Agent 03: Development Blueprint has not been approved by the user."
            )
        if not context.development_blueprint.strip():
            raise WorkflowViolationError(
                "Cannot start Agent 03 without a finalized Development Blueprint."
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
    """Return True if text contains implementation code prohibited for Agent 01/02."""
    for match in CODE_BLOCK_RE.finditer(text):
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return True
    cleaned = CODE_BLOCK_RE.sub("", text)
    return bool(CODE_SYNTAX_RE.search(cleaned))


def strip_forbidden_code_blocks(text: str, allow_diagrams: bool = False) -> str:
    """Remove any forbidden code blocks or raw code lines as a final safety net."""
    notice = "[Code omitted: only Agent 03 writes implementation code after blueprint approval.]"

    def _replace(match: re.Match[str]) -> str:
        if _is_forbidden_fence(match.group(1), match.group(2), allow_diagrams):
            return notice
        return match.group(0)

    result = CODE_BLOCK_RE.sub(_replace, text)
    filtered_lines = [
        line for line in result.splitlines() if not CODE_SYNTAX_RE.match(line)
    ]
    return "\n".join(filtered_lines).strip()


def extract_application_name(blueprint_text: str, fallback: str = "Generated_App") -> str:
    """Extract and sanitize the Application Name from Agent 02's blueprint."""
    match = re.search(
        r"(?im)^(?:#+\s*|\*\*)?application\s+name\**\s*:\s*\**([^\n*]+)",
        blueprint_text,
    )
    if match:
        return sanitize_app_name(match.group(1))
    return sanitize_app_name(fallback)


def extract_json_action(raw_text: str) -> dict[str, Any]:
    """Parse the first valid JSON tool action object from Agent 03 output."""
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
        ("Technology Stack", "technology_stack"),
        ("Implemented Modules", "implemented_modules"),
        ("Completed Features", "completed_features"),
        ("Frontend URL", "frontend_url"),
        ("Backend URL", "backend_url"),
        ("API Docs URL", "api_docs_url"),
        ("Database Status", "database_status"),
        ("Test Execution Results", "test_execution_results"),
        ("Remaining Issues", "remaining_issues"),
        ("Run Instructions", "run_instructions"),
    ]
    for label, key in fields:
        value = report.get(key)
        if isinstance(value, list):
            lines.append(f"{label}:")
            for item in value:
                lines.append(f"  - {item}")
        elif value:
            lines.append(f"{label}: {value}")
    lines.append("=" * 60)
    return "\n".join(lines)


class MultiAgentOrchestrator:
    """Coordinates Agent 01, Agent 02, and Agent 03 with strict gates and resume support."""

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

    def _stream_agent_response(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> str:
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        chunks: list[str] = []
        try:
            for chunk in self.client.chat_stream(
                self.model, full_messages, options=self.options
            ):
                self.out.write(chunk)
                self.out.flush()
                chunks.append(chunk)
        except OllamaRepetitionError as exc:
            self.out.write("\n")
            self.out.flush()
            raise exc
        self.out.write("\n")
        self.out.flush()
        return "".join(chunks)

    def _stream_agent_03_response(
        self, system_prompt: str, messages: list[dict[str, str]], step: int
    ) -> str:
        """Stream an Agent 03 JSON action silently to prevent non-streaming timeouts."""
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        chunks: list[str] = []
        self.out.write(f"[Agent 03 #{step}] Generating...")
        self.out.flush()
        try:
            for idx, chunk in enumerate(
                self.client.chat_stream(
                    self.model, full_messages, options=self.options
                ),
                start=1,
            ):
                chunks.append(chunk)
                if idx % 25 == 0:
                    self.out.write(".")
                    self.out.flush()
        except Exception:
            self.out.write("\n")
            self.out.flush()
            raise
        self.out.write("\n")
        self.out.flush()
        return "".join(chunks)

    def _fail_run(
        self, tracker: ExecutionTracker, agent: str, reason: str
    ) -> None:
        """Record a blocker, mark the run FAILED, and print a resume command."""
        ctx = tracker.context
        tracker.record_blocker(reason)
        self._transition(tracker, WorkflowPhase.FAILED, agent=agent, reason=reason)
        self.out.write(
            f"\n[Orchestrator] Run {ctx.run_id} failed ({reason}). Resume later with:\n"
            f"  python main.py --resume {ctx.run_id}\n"
        )
        self.out.flush()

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
            self.out.write(
                f"\n[Orchestrator] {agent_name} request timed out; retrying once...\n"
            )
            self.out.flush()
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
            self.out.write(
                f"\n[Orchestrator] Repetition loop detected in {agent_name} ({exc}). "
                "Stopping loop and regenerating concisely...\n"
            )
            self.out.flush()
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
                self.out.write(
                    f"\n[Orchestrator] Trimmed trailing repetition from {agent_name} output.\n"
                )
                self.out.flush()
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
        """Ensure Agent 01 and Agent 02 never pass rough/implementation code downstream."""
        current = response
        notice = "[Code omitted: only Agent 03 writes implementation code after blueprint approval.]"
        if not contains_forbidden_code(current, allow_diagrams=allow_diagrams):
            return current

        stripped = strip_forbidden_code_blocks(current, allow_diagrams=allow_diagrams)
        meaningful = stripped.replace(notice, "").strip()
        if len(meaningful) >= 200:
            self.out.write(
                f"\n[Orchestrator] Removed prohibited code snippet from {agent_name} output "
                "(only Agent 03 writes code); proceeding.\n"
            )
            self.out.flush()
            tracker.record_event(
                agent=agent_name,
                event="no_code_blocks_stripped",
                status="warning",
                details="Stripped code snippet while preserving valid deliverable.",
            )
            return stripped

        for attempt in range(1, 3):
            self.out.write(
                f"\n[Orchestrator] Code detected in {agent_name} output "
                "(only Agent 03 may write code). Regenerating without code...\n"
            )
            self.out.flush()
            tracker.record_event(
                agent=agent_name,
                event=f"no_code_violation_retry_{attempt}",
                status="warning",
                details="Detected prohibited code block or code syntax.",
            )
            correction = (
                "POLICY VIOLATION: Your previous output included code blocks or implementation code. "
                "Agent 01 and Agent 02 are STRICTLY FORBIDDEN from writing any code, rough code, "
                "or code snippets—only Agent 03 writes code after user approval.\n"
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
        validate_transition(tracker.context.phase, target)
        validate_handoff(target, tracker.context)
        tracker.transition(target, agent=agent, reason=reason)

    def run_new(self, user_prompt: str) -> ProjectContext:
        """Start a fresh three-agent workflow from a user prompt."""
        context = ProjectContext.new(model=self.model, user_prompt=user_prompt)
        self.store.save(context)
        self.out.write(f"\n[Orchestrator] Started run {context.run_id} (model: {self.model})\n")
        self.out.flush()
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
            self.out.write(
                f"\n[Orchestrator] Recovered failed run {context.run_id} -> "
                f"phase {context.phase.value}\n"
            )
        else:
            self.out.write(
                f"\n[Orchestrator] Resuming run {context.run_id} at phase {context.phase.value}\n"
            )
        self.out.flush()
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

        if context.phase == WorkflowPhase.REQUIREMENTS_SPEC:
            self._review_requirements_before_planning(tracker)
            self._transition(
                tracker,
                WorkflowPhase.AGENT_02_PLANNING,
                agent="orchestrator",
                reason="Requirements specification handed off to Agent 02",
            )

        if context.phase in {
            WorkflowPhase.AGENT_02_PLANNING,
            WorkflowPhase.AGENT_02_REVISES_PLAN,
        }:
            self._run_agent_02(tracker)

        if context.phase == WorkflowPhase.DEVELOPMENT_BLUEPRINT:
            self._transition(
                tracker,
                WorkflowPhase.USER_APPROVAL_GATE,
                agent="orchestrator",
                reason="Blueprint presented at critical approval gate",
            )

        while context.phase == WorkflowPhase.USER_APPROVAL_GATE:
            approved = self._handle_approval_gate(tracker)
            if not approved:
                return context

        if context.phase == WorkflowPhase.AGENT_03_DEVELOPMENT:
            self._run_agent_03(tracker)

        return context

    def _run_agent_01(self, tracker: ExecutionTracker) -> None:
        ctx = tracker.context
        for round_idx in range(3):
            if ctx.phase == WorkflowPhase.AGENT_01_CLARIFICATION:
                questions_text = ctx.clarifications[-1]["question"]
                self.out.write("\n[Agent 01 Clarification Needed]\n")
                self.out.flush()
                answer = self.input_fn("Your answers: ").strip()
                ctx.clarifications[-1]["answer"] = answer
                self.store.save(ctx)
                self._transition(
                    tracker,
                    WorkflowPhase.AGENT_01_REQUIREMENTS,
                    agent="user",
                    reason="Clarification answers provided",
                )

            self.out.write("\n" + "=" * 60 + "\n")
            self.out.write("AGENT 01: PRINCIPAL REQUIREMENTS & TECHNOLOGY ARCHITECT\n")
            self.out.write("=" * 60 + "\n")
            self.out.flush()

            clarification_block = ""
            if ctx.clarifications:
                pairs = [
                    f"Questions:\n{c['question']}\nUser Answers:\n{c.get('answer', '')}"
                    for c in ctx.clarifications
                ]
                clarification_block = "\n\nClarifications:\n" + "\n---\n".join(pairs)

            prompt_content = (
                f"User Application Request:\n{ctx.user_prompt}{clarification_block}\n\n"
                + (
                    "All clarifications have been answered. Produce the complete Requirements "
                    "and Technology Specification now without asking more questions."
                    if round_idx == 2
                    else ""
                )
            ).strip()

            try:
                response = self._generate_with_loop_guard(
                    tracker=tracker,
                    agent_name="agent_01",
                    system_prompt=AGENT_01_PROMPT,
                    base_prompt=prompt_content,
                    allow_diagrams=False,
                )
            except OllamaError as exc:
                self._fail_run(tracker, agent="agent_01", reason=str(exc))
                raise

            if response.lstrip().startswith("[CLARIFICATION_NEEDED]") and round_idx < 2:
                ctx.clarifications.append({"question": response.strip(), "answer": ""})
                self._transition(
                    tracker,
                    WorkflowPhase.AGENT_01_CLARIFICATION,
                    agent="agent_01",
                    reason="Clarification requested from user",
                )
                continue

            ctx.requirements_spec = response.strip()
            self._transition(
                tracker,
                WorkflowPhase.REQUIREMENTS_SPEC,
                agent="agent_01",
                reason="Requirements specification completed",
            )
            return

    def _review_requirements_before_planning(self, tracker: ExecutionTracker) -> None:
        ctx = tracker.context
        self.out.write(
            "\n[Orchestrator] Review Agent 01's Requirements Specification above.\n"
        )
        notes = self.input_fn(
            "Press Enter to pass to Agent 02, or type extra requirements/notes: "
        ).strip()
        if notes:
            ctx.clarifications.append(
                {"question": "User review additions", "answer": notes}
            )
            self._transition(
                tracker,
                WorkflowPhase.AGENT_01_REQUIREMENTS,
                agent="user",
                reason="User refined requirements before planning",
            )
            self._run_agent_01(tracker)

    def _run_agent_02(
        self, tracker: ExecutionTracker, revision_feedback: str = ""
    ) -> None:
        ctx = tracker.context
        self.out.write("\n" + "=" * 60 + "\n")
        self.out.write("AGENT 02: PRINCIPAL SOLUTION ARCHITECT & DEVELOPMENT PLANNER\n")
        self.out.write("=" * 60 + "\n")
        self.out.flush()

        user_msg = (
            f"Original User Request:\n{ctx.user_prompt}\n\n"
            f"Approved Requirements & Technology Specification (from Agent 01):\n"
            f"{ctx.requirements_spec}"
        )
        if revision_feedback:
            user_msg += (
                f"\n\nPrevious Blueprint:\n{ctx.development_blueprint}\n\n"
                f"User Requested Revisions (incorporate all of these):\n{revision_feedback}"
            )

        try:
            blueprint = self._generate_with_loop_guard(
                tracker=tracker,
                agent_name="agent_02",
                system_prompt=AGENT_02_PROMPT,
                base_prompt=user_msg,
                allow_diagrams=True,
            )
        except OllamaError as exc:
            self._fail_run(tracker, agent="agent_02", reason=str(exc))
            raise

        ctx.development_blueprint = blueprint.strip()
        ctx.application_name = extract_application_name(
            ctx.development_blueprint, fallback=ctx.application_name or "Generated_App"
        )
        self._transition(
            tracker,
            WorkflowPhase.DEVELOPMENT_BLUEPRINT,
            agent="agent_02",
            reason="Development blueprint generated",
        )

    def _handle_approval_gate(self, tracker: ExecutionTracker) -> bool:
        ctx = tracker.context
        self.out.write("\n" + "-" * 60 + "\n")
        self.out.write("CRITICAL APPROVAL GATE (Agent 02 -> Agent 03)\n")
        self.out.write(f"Run ID: {ctx.run_id} | Application: {ctx.application_name}\n")
        self.out.write(
            "Options: 'approve' to start Agent 03, 'pause' to save & exit, "
            "or type revision instructions for Agent 02.\n"
        )
        self.out.flush()
        decision = self.input_fn("Approval decision: ").strip()

        normalized = decision.lower()
        if normalized in {"approve", "approved", "yes", "y"}:
            ctx.blueprint_approved = True
            self._transition(
                tracker,
                WorkflowPhase.AGENT_03_DEVELOPMENT,
                agent="user",
                reason="Development blueprint explicitly approved by user",
            )
            return True

        if normalized in {"pause", "quit", "exit", "stop"}:
            self.store.save(ctx)
            self.out.write(
                f"\n[Orchestrator] Paused at approval gate. Resume later with:\n"
                f"  python main.py --resume {ctx.run_id}\n"
            )
            self.out.flush()
            return False

        if not decision:
            self.out.write("Please enter 'approve', 'pause', or specific revision notes.\n")
            return True

        ctx.blueprint_revisions.append(ctx.development_blueprint)
        self._transition(
            tracker,
            WorkflowPhase.AGENT_02_REVISES_PLAN,
            agent="user",
            reason=f"Revision requested: {decision[:120]}",
        )
        self._run_agent_02(tracker, revision_feedback=decision)
        self._transition(
            tracker,
            WorkflowPhase.USER_APPROVAL_GATE,
            agent="orchestrator",
            reason="Revised blueprint returned to approval gate",
        )
        return True

    def _resolve_project_conflict(self, existing_path: Path) -> str:
        self.out.write(
            f"\n[Project Storage] Directory already exists: {existing_path}\n"
        )
        choice = self.input_fn(
            "Choose action: 'version' (create _v2), 'update' (modify existing), or 'cancel': "
        ).strip()
        return choice or "cancel"

    def _run_agent_03(self, tracker: ExecutionTracker) -> None:
        ctx = tracker.context
        validate_handoff(WorkflowPhase.AGENT_03_DEVELOPMENT, ctx)

        self.out.write("\n" + "=" * 60 + "\n")
        self.out.write("AGENT 03: PRINCIPAL SOFTWARE ENGINEER & DELIVERY AGENT\n")
        self.out.write("=" * 60 + "\n")
        self.out.flush()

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
        workspace.initialize_standard_layout()
        self.out.write(f"[Agent 03] Project directory: {workspace.project_root}\n")
        self.out.flush()

        if not ctx.agent_03_messages:
            ctx.agent_03_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Implement the approved application inside `{workspace.project_root.name}`.\n"
                        f"Application Name: {ctx.application_name}\n\n"
                        f"Approved Requirements Specification:\n{ctx.requirements_spec}\n\n"
                        f"Approved Development Blueprint:\n{ctx.development_blueprint}\n\n"
                        "Begin by creating project files with `write_file`, then run tests and checks "
                        "with `run_command`, verify README.md and .env.example exist, and emit `complete`."
                    ),
                }
            )
            self.store.save(ctx)

        consecutive_parse_errors = 0
        last_action_sig: tuple[str, str, str] | None = None
        repeat_action_count = 0
        for step in range(1, self.max_build_steps + 1):
            window_messages = (
                ctx.agent_03_messages
                if len(ctx.agent_03_messages) <= 13
                else [ctx.agent_03_messages[0], *ctx.agent_03_messages[-12:]]
            )
            try:
                raw_reply = self._call_with_timeout_retry(
                    tracker,
                    "agent_03",
                    lambda: self._stream_agent_03_response(
                        AGENT_03_PROMPT, window_messages, step=step
                    ),
                )
            except OllamaRepetitionError as exc:
                raw_reply = truncate_repetition_tail(exc.partial_text)
                tracker.record_event(
                    agent="agent_03",
                    event="agent_03_repetition_loop",
                    status="warning",
                    details=str(exc),
                )
            except OllamaError as exc:
                self._fail_run(tracker, agent="agent_03", reason=str(exc))
                raise

            ctx.agent_03_messages.append({"role": "assistant", "content": raw_reply})

            try:
                action_obj = extract_json_action(raw_reply)
                consecutive_parse_errors = 0
            except (json.JSONDecodeError, ValueError) as exc:
                consecutive_parse_errors += 1
                if consecutive_parse_errors >= 3:
                    msg = f"Agent 03 failed to produce valid JSON action: {exc}"
                    self._fail_run(tracker, agent="agent_03", reason=msg)
                    raise RuntimeError(msg) from exc
                ctx.agent_03_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Invalid JSON action ({exc}). Respond with ONLY a single valid JSON "
                            "object using action write_file, read_file, list_files, run_command, or complete."
                        ),
                    }
                )
                self.store.save(ctx)
                continue

            action = str(action_obj.get("action", "")).strip()
            target_key = str(action_obj.get("path", action_obj.get("command", "")))
            content_hash = hashlib.sha1(
                str(action_obj.get("content", "")).encode("utf-8")
            ).hexdigest()[:12]
            action_sig = (action, target_key, content_hash)
            if action_sig == last_action_sig:
                repeat_action_count += 1
            else:
                last_action_sig = action_sig
                repeat_action_count = 1

            if repeat_action_count >= 5:
                blocker = (
                    f"Agent 03 stuck repeating identical '{action}' action ({target_key})."
                )
                self._fail_run(tracker, agent="agent_03", reason=blocker)
                raise RuntimeError(blocker)

            if repeat_action_count >= 3 and action != "complete":
                self.out.write(
                    f"[Agent 03 #{step}] Repeated action '{action}' blocked; steering to next step.\n"
                )
                self.out.flush()
                tracker.record_event(
                    agent="agent_03",
                    event="repeated_action_blocked",
                    status="warning",
                    details=f"{action} {target_key}",
                )
                ctx.agent_03_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"LOOP DETECTED: You repeated '{action}' on '{target_key}' "
                            f"{repeat_action_count} times. Do NOT repeat this call. "
                            "Move to the next file, fix the issue differently, or emit 'complete' if done."
                        ),
                    }
                )
                self.store.save(ctx)
                continue
            if action == "complete":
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
                    reason="Agent 03 requested final validation",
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
                    reason="Final delivery report compiled",
                )
                self._transition(
                    tracker,
                    WorkflowPhase.COMPLETED,
                    agent="orchestrator",
                    reason="Three-agent delivery completed",
                )
                self.out.write(format_delivery_report(report) + "\n")
                self.out.flush()
                return

            tool_feedback = self._execute_agent_03_action(
                action_obj, workspace, tracker, step
            )
            ctx.agent_03_messages.append({"role": "user", "content": tool_feedback})
            self.store.save(ctx)

        blocker = f"Agent 03 exceeded max_build_steps ({self.max_build_steps}) without completing."
        self._fail_run(tracker, agent="agent_03", reason=blocker)
        raise RuntimeError(blocker)

    def _execute_agent_03_action(
        self,
        action_obj: dict[str, Any],
        workspace: ProjectWorkspace,
        tracker: ExecutionTracker,
        step: int,
    ) -> str:
        action = str(action_obj.get("action", "")).strip()
        try:
            if action == "write_file":
                rel_path = str(action_obj["path"])
                content = str(action_obj["content"])
                written = workspace.write_file(rel_path, content)
                summary = str(action_obj.get("summary") or f"write {written}")
                tracker.add_completed_task(summary)
                self.out.write(f"[Agent 03 #{step}] write_file -> {written}\n")
                self.out.flush()
                return json.dumps({"ok": True, "written": written})

            if action == "read_file":
                rel_path = str(action_obj["path"])
                content = workspace.read_file(rel_path)
                self.out.write(f"[Agent 03 #{step}] read_file -> {rel_path}\n")
                self.out.flush()
                return json.dumps({"ok": True, "path": rel_path, "content": content})

            if action == "list_files":
                files = workspace.list_files()
                self.out.write(f"[Agent 03 #{step}] list_files ({len(files)} files)\n")
                self.out.flush()
                return json.dumps({"ok": True, "files": files})

            if action == "run_command":
                command = str(action_obj["command"])
                self.out.write(f"[Agent 03 #{step}] run_command -> {command}\n")
                self.out.flush()
                result = workspace.run_command(command)
                tracker.record_test_result(
                    command,
                    int(result["exit_code"]),
                    f"{result['stdout']}\n{result['stderr']}".strip(),
                )
                if result["exit_code"] == 0:
                    tracker.add_completed_task(
                        str(action_obj.get("summary") or f"command: {command}")
                    )
                else:
                    tracker.add_failed_task(
                        f"command: {command}",
                        f"Exit {result['exit_code']}: {result['stderr'] or result['stdout']}",
                    )
                self.out.write(
                    f"[Agent 03 #{step}] exit_code={result['exit_code']}\n"
                )
                self.out.flush()
                return json.dumps(result)

            return json.dumps({"ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            tracker.add_failed_task(action, str(exc))
            return json.dumps({"ok": False, "error": str(exc)})

