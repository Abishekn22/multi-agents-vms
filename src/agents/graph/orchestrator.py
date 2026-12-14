"""Continuous, autonomous multi-agent orchestrator with dynamic agent spawning.

Flow (no approval gate, runs end-to-end):

    IncepteoAI (spec) -> Planner (task DAG) -> BUILD (N specialist agents, parallel where
    independent, linear where dependent) -> Integrator (assemble, test, launch) -> DONE

A human can steer at any moment without stopping the flow (see ``control.py``):
pause/resume/stop, change requirements, send instructions to a specific agent, restart a
task or phase from its checkpoint, or spawn an extra specialist.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, TextIO

from src.agents.config import ModelEndpoint, ModelRouter, Settings
from src.agents.graph.control import RunController, RunStopped, TaskCancelled
from src.agents.graph.incepteo import (
    INCEPTEO_NAME,
    IncepteoAI,
    append_requirement_update,
    contains_forbidden_code,
    extract_application_name,
    extract_backend_required,
    strip_forbidden_code_blocks,
)
from src.agents.graph.planning import (
    critical_path_weights,
    dependents_of,
    extract_json_object,
    fallback_plan,
    validate_plan,
)
from src.agents.llm.ollama_client import (
    ConcurrencyGate,
    OllamaCancelledError,
    OllamaStallError,
    OllamaClient,
    OllamaError,
    OllamaRepetitionError,
    supported_kwargs,
    truncate_repetition_tail,
)
from src.agents.observability.metrics import MetricsCollector
from src.agents.observability.tracker import (
    DEFAULT_RUNS_DIR,
    TERMINAL_TASK_STATES,
    ExecutionTracker,
    ProjectContext,
    RunStore,
    WorkflowPhase,
    parse_phase,
)
from src.agents.prompts.agents import (
    FRONTEND_PLANNING_HINT,
    PLANNER_CONTRACT_FIRST_HINT,
    PLANNER_DELTA_PROMPT,
    PLANNER_PROMPT,
    PLANNER_SCAFFOLD_HINT,
    build_integrator_prompt,
    build_specialist_prompt,
    react_vite_conventions,
)
from src.agents.tools.frontend_checks import (
    AUTO_FIXABLE,
    auto_fix,
    check_frontend,
    find_frontend_apps,
    format_issues,
    paths_in_build_output,
)
from src.agents.tools.checks import contract_check, format_contract_report, static_check_files
from src.agents.tools.templates import apply_templates, detect_templates
from src.agents.tools.workspace import (
    DEFAULT_PROJECTS_ROOT,
    ProjectWorkspace,
    looks_like_server_command,
    prepare_project_directory,
)

__all__ = [
    "ALLOWED_TRANSITIONS",
    "JsonCompletionTracker",
    "MultiAgentOrchestrator",
    "WorkflowViolationError",
    "contains_forbidden_code",
    "extract_application_name",
    "extract_backend_required",
    "extract_json_action",
    "format_delivery_report",
    "strip_forbidden_code_blocks",
    "validate_handoff",
    "validate_transition",
]


_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": {"type": "string"}}
_TASK_ITEM = {
    "type": "object",
    "properties": {
        "id": _STR, "title": _STR, "role": _STR,
        "tier": {"type": "string", "enum": ["light", "standard", "heavy"]},
        "scope": _STR_LIST, "depends_on": _STR_LIST, "description": _STR, "deliverables": _STR_LIST,
    },
    "required": ["id", "title", "role", "tier", "scope", "depends_on", "description"],
}
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object", "properties": {"tasks": {"type": "array", "items": _TASK_ITEM}}, "required": ["tasks"],
}
DELTA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "new_tasks": {"type": "array", "items": _TASK_ITEM},
        "reopen": {"type": "array", "items": {"type": "object", "properties": {"id": _STR, "instruction": _STR}, "required": ["id", "instruction"]}},
    },
    "required": ["new_tasks", "reopen"],
}


def tool_schema(actions: list[str]) -> dict[str, Any]:
    """Flat JSON schema for one tool action (well supported by Ollama structured outputs)."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": actions},
            "files": {"type": "array", "items": {"type": "object", "properties": {"path": _STR, "content": _STR}, "required": ["path", "content"]}},
            "edits": {"type": "array", "items": {"type": "object", "properties": {"search": _STR, "replace": _STR}, "required": ["search", "replace"]}},
            "path": _STR, "to": _STR, "command": _STR, "message": _STR, "summary": _STR,
            "done": {"type": "boolean"},
            "files_created": _STR_LIST, "interfaces": _STR, "notes": _STR,
            "report": {"type": "object"},
            "tasks": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["action"],
    }


SPECIALIST_ACTIONS = ["write_files", "edit_file", "read_file", "list_files", "rename_file", "delete_file", "run_command", "share", "complete_task"]
INTEGRATOR_ACTIONS = ["write_files", "edit_file", "read_file", "list_files", "rename_file", "delete_file", "run_command", "delegate", "complete"]


class WorkflowViolationError(RuntimeError):
    """Raised when an unauthorized phase transition or handoff is attempted."""


class _PhaseJump(Exception):
    """Internal: a human restart/requirement change moved the run to another phase."""


P = WorkflowPhase
_RECOVERABLE = {P.INCEPTION, P.PLANNING, P.BUILD, P.INTEGRATION}

ALLOWED_TRANSITIONS: dict[WorkflowPhase, set[WorkflowPhase]] = {
    P.USER_PROMPT: {P.INCEPTION, P.STOPPED},
    P.INCEPTION: {P.PLANNING, P.INCEPTION, P.STOPPED, P.FAILED},
    P.PLANNING: {P.BUILD, P.INCEPTION, P.PLANNING, P.STOPPED, P.FAILED},
    P.BUILD: {P.INTEGRATION, P.BUILD, P.PLANNING, P.INCEPTION, P.STOPPED, P.FAILED},
    P.INTEGRATION: {P.COMPLETED, P.BUILD, P.PLANNING, P.INCEPTION, P.INTEGRATION, P.STOPPED, P.FAILED},
    P.COMPLETED: {P.BUILD, P.PLANNING, P.INCEPTION, P.INTEGRATION},
    P.STOPPED: _RECOVERABLE | {P.STOPPED},
    P.FAILED: _RECOVERABLE | {P.FAILED},
}


def validate_transition(current: WorkflowPhase, target: WorkflowPhase) -> None:
    """Ensure only authorized workflow transitions occur."""
    if target not in ALLOWED_TRANSITIONS.get(current, set()):
        raise WorkflowViolationError(
            f"Unauthorized transition from {current.value} to {target.value}."
        )


def validate_handoff(target: WorkflowPhase, context: ProjectContext) -> None:
    """Validate deliverable prerequisites before handing off to the next phase."""
    if target in {P.PLANNING, P.BUILD} and not context.requirements_spec.strip():
        raise WorkflowViolationError("Cannot plan or build without a specification.")
    if target == P.BUILD and not context.tasks:
        raise WorkflowViolationError("Cannot build without a task plan.")
    if target == P.INTEGRATION and not context.project_path:
        raise WorkflowViolationError("Cannot integrate without a project directory.")
    if target == P.COMPLETED and context.final_report is None:
        raise WorkflowViolationError("Cannot complete without a delivery report.")


def extract_json_action(raw_text: str) -> dict[str, Any]:
    """Parse the first JSON tool action from an agent reply."""
    try:
        obj = extract_json_object(raw_text, required_key="action")
    except ValueError:
        obj = extract_json_object(raw_text)
        if isinstance(obj.get("files"), list):
            obj["action"] = "write_files"
        elif "command" in obj:
            obj["action"] = "run_command"
        else:
            raise ValueError("JSON response must be an object containing an 'action' field.")
    return obj


class JsonCompletionTracker:
    """Detects when a streamed JSON object is complete so generation can stop early.

    With Ollama's JSON mode some models keep emitting whitespace after the closing brace
    until ``num_predict`` is exhausted - a silent multi-minute stall. Stopping at the
    closing brace removes it and saves tokens on every step.
    """

    def __init__(self) -> None:
        self.depth = 0
        self.started = False
        self.in_string = False
        self.escape = False
        self.complete = False

    def feed(self, chunk: str) -> bool:
        for ch in chunk:
            if self.complete:
                break
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                continue
            if ch == '"' and self.started:
                self.in_string = True
            elif ch == "{":
                self.depth += 1
                self.started = True
            elif ch == "}" and self.started:
                self.depth -= 1
                if self.depth == 0:
                    self.complete = True
        return self.complete


def format_delivery_report(report: dict[str, Any]) -> str:
    """Render the Integrator's Final Delivery Report for terminal display."""
    lines = ["", "=" * 64, "FINAL DELIVERY REPORT", "=" * 64]
    fields = [
        ("Application Name", "application_name"),
        ("Project Location", "project_location"),
        ("Status", "status"),
        ("Live Frontend URL", "live_frontend_url"),
        ("Live Backend URL", "live_backend_url"),
        ("API Docs URL", "api_docs_url"),
        ("Technology Stack", "technology_stack"),
        ("Implemented Modules", "implemented_modules"),
        ("Agents / Tasks", "agents"),
        ("Test & Health Check Output", "test_and_health_check_output"),
        ("Fixes Applied", "fixes_applied"),
        ("Remaining Issues", "remaining_issues"),
        ("How To Stop / Restart", "how_to_stop_or_restart"),
        ("Run Instructions", "run_instructions"),
    ]
    for label, key in fields:
        value = report.get(key)
        if isinstance(value, list):
            if value:
                lines.append(f"{label}:")
                lines.extend(f"  - {item}" for item in value)
        elif value:
            lines.append(f"{label}: {value}")
    lines.append("=" * 64)
    return "\n".join(lines)


def _short(text: Any, limit: int) -> str:
    s = str(text)
    return s if len(s) <= limit else s[: limit - 20] + f"...[+{len(s) - limit + 20} chars]"


def _tail(text: Any, limit: int) -> str:
    s = str(text or "")
    return s if len(s) <= limit else "...[truncated]..." + s[-limit:]


def compute_waves(tasks: list[dict[str, Any]]) -> list[list[str]]:
    """Group task ids into execution waves (tasks in one wave can run in parallel)."""
    level: dict[str, int] = {}
    ids = {t["id"] for t in tasks}
    remaining = list(tasks)
    for _ in range(len(tasks) + 1):
        progressed = False
        for task in list(remaining):
            deps = [d for d in task.get("depends_on", []) if d in ids]
            if all(d in level for d in deps):
                level[task["id"]] = 1 + max((level[d] for d in deps), default=-1)
                remaining.remove(task)
                progressed = True
        if not progressed:
            break
    for task in remaining:
        level[task["id"]] = max(level.values(), default=-1) + 1
    waves: dict[int, list[str]] = {}
    for tid, lvl in level.items():
        waves.setdefault(lvl, []).append(tid)
    return [waves[k] for k in sorted(waves)]


class MultiAgentOrchestrator:
    """Drives IncepteoAI -> Planner -> parallel Specialists -> Integrator, continuously."""

    WINDOW = 8  # recent messages kept verbatim in each agent turn (ledger covers the rest)

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        projects_root: Path = DEFAULT_PROJECTS_ROOT,
        input_fn: Callable[[str], str] = input,
        out: TextIO = sys.stdout,
        options: dict[str, Any] | None = None,
        max_build_steps: int | None = None,
        max_integration_steps: int | None = None,
        max_parallel: int | None = None,
        max_tasks: int | None = None,
        controller: RunController | None = None,
        conflict_resolver: Callable[[Path], str] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.store = RunStore(runs_dir=runs_dir)
        self.projects_root = Path(projects_root)
        self.input_fn = input_fn
        self.out = out
        self.options = options
        # Explicit constructor/CLI values win; otherwise values come live from .env/settings.
        self._ov_build_steps = max_build_steps
        self._ov_integration_steps = max_integration_steps
        self._ov_parallel = max_parallel
        self._ov_tasks = max_tasks
        self.settings = settings or Settings()
        self.router = ModelRouter(self.settings, fallback_model=model)
        self._clients: dict[str, OllamaClient] = {}
        self._gates: dict[str, ConcurrencyGate] = {}
        self._gates_lock = threading.Lock()
        self.metrics: MetricsCollector | None = None
        self._preflight_done_for = -1
        self.controller = controller or RunController()
        self.conflict_resolver = conflict_resolver
        self.incepteo = IncepteoAI(client, model, options=options)
        self.context: ProjectContext | None = None
        self.tracker: ExecutionTracker | None = None
        self.workspace: ProjectWorkspace | None = None
        self.console: Any = None  # set by ControlConsole for control-file commands
        self._out_lock = threading.Lock()
        self._jump: WorkflowPhase | None = None
        self._running_ids: set[str] = set()
        self._last_save = 0.0
        self._control_offset = 0
        self._active = threading.Event()
        self._configure_incepteo()

    # ==================================================================== settings
    @property
    def max_build_steps(self) -> int:
        v = self._ov_build_steps if self._ov_build_steps is not None else self.settings.get_int("AGENT_MAX_STEPS")
        return max(4, int(v))

    @property
    def max_integration_steps(self) -> int:
        v = self._ov_integration_steps if self._ov_integration_steps is not None else self.settings.get_int("INTEGRATOR_MAX_STEPS")
        return max(6, int(v))

    @property
    def max_parallel(self) -> int:
        v = self._ov_parallel if self._ov_parallel is not None else self.settings.get_int("AGENTS_MAX_PARALLEL")
        return max(1, int(v))

    @property
    def max_tasks(self) -> int:
        v = self._ov_tasks if self._ov_tasks is not None else self.settings.get_int("AGENTS_MAX_TASKS")
        return max(1, int(v))

    def reload_settings(self, announce: bool = True) -> bool:
        """Hot-reload .env; new values apply to every agent started afterwards."""
        changed = self.settings.reload_if_changed()
        if changed:
            self._configure_incepteo()
            with self._gates_lock:
                for gate in self._gates.values():
                    if not getattr(gate, "adapted", False):
                        gate.set_limit(self._configured_inflight())
            if announce:
                self._log("Config", ".env changed -> reloaded (applies to newly started agents)")
            if self.metrics:
                self.metrics.record_event("config_reload", "env file reloaded")
        return changed

    def _client_for(self, host: str | None) -> Any:
        base = getattr(self.client, "base_url", None)
        if not host or host == base:
            return self.client
        if host not in self._clients:
            self._clients[host] = OllamaClient(host=host, timeout=getattr(self.client, "timeout", None) or 0)
        return self._clients[host]

    def _configured_inflight(self) -> int:
        raw = self.settings.get("LLM_MAX_INFLIGHT").lower()
        if raw in {"", "auto"}:
            raw = self.settings.get("OLLAMA_NUM_PARALLEL", "")
        try:
            return max(1, int(raw))
        except ValueError:
            return self.max_parallel

    def _gate_for(self, key: str) -> ConcurrencyGate:
        with self._gates_lock:
            gate = self._gates.get(key)
            if gate is None:
                gate = ConcurrencyGate(self._configured_inflight())
                gate.adapted = False  # type: ignore[attr-defined]
                self._gates[key] = gate
            return gate

    def _timeouts(self) -> tuple[float | None, float | None]:
        """(first_token, stream) timeouts; a disabled client timeout (0) disables both."""
        client_timeout = getattr(self.client, "timeout", 600.0)
        if client_timeout is None:
            return 0, None
        first = max(self.settings.get_float("LLM_FIRST_TOKEN_TIMEOUT"), float(client_timeout))
        return first, self.settings.get_float("LLM_STREAM_TIMEOUT")

    def _adapt_concurrency(self, key: str, gate: ConcurrencyGate, agent_id: str) -> None:
        if not self.settings.get_bool("LLM_ADAPTIVE_CONCURRENCY"):
            return
        with self._gates_lock:
            busy = max(gate.inflight, gate.limit)
            new_limit = max(1, busy // 2)
            if new_limit >= gate.limit:
                return
            gate.set_limit(new_limit)
            gate.adapted = True  # type: ignore[attr-defined]
        self._log("Orchestrator", f"Ollama is overloaded for {key} -> limiting to {new_limit} concurrent request(s); other agents wait their turn without timing out")
        if self.metrics:
            self.metrics.record_event("concurrency_reduced", f"{key} -> {new_limit}")

    def _llm_options(self, json_mode: bool) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if json_mode:
            opts["temperature"] = self.settings.get_float("LLM_TEMPERATURE_TOOLS")
        num_ctx = self.settings.get("LLM_NUM_CTX")
        if num_ctx:
            try:
                opts["num_ctx"] = int(num_ctx)
            except ValueError:
                pass
        if self.options:
            opts.update(self.options)
        return opts

    def _configure_incepteo(self) -> None:
        ep = self.router.resolve("incepteo")
        if ep.model:
            self.incepteo.model = ep.model
        self.incepteo.client = self._client_for(ep.host)
        self.incepteo.think = self.settings.think_for("incepteo")
        self.incepteo.keep_alive = self.settings.keep_alive()
        self.incepteo.first_token_timeout, self.incepteo.stream_timeout = self._timeouts()
        self.incepteo.extra_options = {k: v for k, v in self._llm_options(False).items() if k not in (self.options or {})}
        self.incepteo.on_metrics = lambda model, wall, stats, chars: (
            self.metrics.record_llm(INCEPTEO_NAME, model, wall, stats, chars) if self.metrics else None
        )

    def preflight(self, background: bool = True) -> None:
        """Check configured models exist, warm them up, and warn about CPU spill. Non-blocking."""
        if self._preflight_done_for == self.settings.reload_count:
            return
        self._preflight_done_for = self.settings.reload_count
        if background:
            threading.Thread(target=self._preflight, name="preflight", daemon=True).start()
        else:
            self._preflight()

    def _preflight(self) -> None:
        models = self.router.distinct_models()
        by_host: dict[str | None, list[ModelEndpoint]] = {}
        for ep in models:
            by_host.setdefault(ep.host, []).append(ep)
        for host, eps in by_host.items():
            client = self._client_for(host)
            if hasattr(client, "list_models"):
                try:
                    available = set(client.list_models())
                    for ep in eps:
                        if ep.model and ep.model not in available and f"{ep.model}:latest" not in available:
                            self._log("Config", f"WARNING model '{ep.model}' not found on {host or 'default server'} -> run: ollama pull {ep.model}")
                except OllamaError:
                    pass
        if self.max_parallel > 1:
            self._log("Config", f"{self.max_parallel} agents may run in parallel: start Ollama with OLLAMA_NUM_PARALLEL>={self.max_parallel} for real concurrency")
        if not self.settings.get_bool("LLM_WARMUP"):
            return
        order = ["incepteo", "planner", "specialist", "integrator"]
        warmed: set[str] = set()
        for agent_type in order:
            ep = self.router.resolve(agent_type)
            client = self._client_for(ep.host)
            if not ep.model or ep.label in warmed or not hasattr(client, "warmup"):
                continue
            warmed.add(ep.label)
            started = time.monotonic()
            if client.warmup(ep.model, keep_alive=self.settings.keep_alive()):
                if self.metrics:
                    self.metrics.record_event("warmup", f"{ep.label} {time.monotonic() - started:.1f}s")
        for host in {self.router.resolve(t).host for t in order}:
            client = self._client_for(host)
            if not hasattr(client, "list_running"):
                continue
            try:
                for m in client.list_running():
                    size, vram = int(m.get("size", 0) or 0), int(m.get("size_vram", 0) or 0)
                    if size and vram < size * 0.95:
                        pct = 100 * (size - vram) // size
                        self._log("Config", f"WARNING {m.get('name')} is {pct}% on CPU (slow). Lower LLM_NUM_CTX / AGENTS_MAX_PARALLEL or use a smaller model.")
            except OllamaError:
                pass

    # ==================================================================== output/persist
    def _write_out(self, text: str) -> None:
        with self._out_lock:
            self.out.write(text)
            self.out.flush()

    def _log(self, who: str, message: str) -> None:
        self._write_out(f"[{who}] {message}\n")

    def _banner(self, title: str) -> None:
        self._write_out(f"\n{'=' * 64}\n{title}\n{'=' * 64}\n")

    @property
    def _lock(self) -> threading.RLock:
        assert self.tracker is not None
        return self.tracker._lock

    def _checkpoint(self, force: bool = False) -> None:
        if self.context is None or self.tracker is None:
            return
        now = time.monotonic()
        if not force and now - self._last_save < 0.75:
            return
        with self._lock:
            for attempt in range(3):
                try:
                    self.store.save(self.context)
                    break
                except RuntimeError:  # concurrent mutation during serialization
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
            self._last_save = now

    def _transition(self, target: WorkflowPhase, agent: str, reason: str = "") -> None:
        assert self.tracker is not None
        with self._lock:
            validate_transition(self.tracker.context.phase, target)
            validate_handoff(target, self.tracker.context)
            self.tracker.transition(target, agent=agent, reason=reason)

    @property
    def is_active(self) -> bool:
        return self._active.is_set()

    # ==================================================================== entry points
    def run_new(
        self, user_prompt: str, chat_history: list[dict[str, str]] | None = None
    ) -> ProjectContext:
        """Start a new continuous run from the initial prompt (no approval gate)."""
        context = ProjectContext.new(model=self.model, user_prompt=user_prompt)
        if chat_history:
            context.chat_history = list(chat_history)
        self.store.save(context)
        self._write_out(
            f"\n[Orchestrator] Run {context.run_id} started (model: {self.model}, "
            f"up to {self.max_parallel} agents in parallel). Type /help any time to steer it.\n"
        )
        return self.execute(context)

    def resume(self, run_id: str) -> ProjectContext:
        context = self.store.load(run_id)
        if self.model:
            context.model = self.model
        self._write_out(
            f"\n[Orchestrator] Resuming run {context.run_id} from phase {context.phase.value}"
            + (f" (checkpoint: {context.stopped_from})" if context.stopped_from else "")
            + "\n"
        )
        return self.execute(context)

    def _infer_resume_phase(self, ctx: ProjectContext) -> WorkflowPhase:
        if ctx.stopped_from:
            phase = parse_phase(ctx.stopped_from)
            if phase in _RECOVERABLE:
                if phase == P.BUILD and not ctx.tasks:
                    return P.PLANNING if ctx.requirements_spec else P.INCEPTION
                if phase == P.INTEGRATION and not ctx.project_path:
                    return P.PLANNING
                return phase
        if not ctx.requirements_spec.strip():
            return P.INCEPTION
        if not ctx.tasks:
            return P.PLANNING
        if any(t["status"] not in TERMINAL_TASK_STATES for t in ctx.tasks):
            return P.BUILD
        return P.INTEGRATION

    # ==================================================================== main driver
    def execute(self, context: ProjectContext) -> ProjectContext:
        """Drive the workflow continuously until completion, stop or failure."""
        self.context = context
        self.tracker = ExecutionTracker(context, self.store)
        self.reload_settings(announce=False)
        if self.settings.get_bool("METRICS") and (self.metrics is None or self.metrics.path != self.store.runs_dir / f"{context.run_id}.metrics.json"):
            self.metrics = MetricsCollector(self.store.runs_dir / f"{context.run_id}.metrics.json")
        self._configure_incepteo()
        self.preflight()
        if self.controller.stopped:
            self.controller.reset()
        self._jump = None
        self._active.set()
        try:
            if context.phase == P.USER_PROMPT:
                self._transition(P.INCEPTION, "orchestrator", "Initial prompt received")
            elif context.phase in {P.STOPPED, P.FAILED}:
                target = self._infer_resume_phase(context)
                self._transition(target, "orchestrator", "Resumed from checkpoint")
            # Apply anything the human queued while the run was idle/stopped/finished.
            self._apply_events()
            self._consume_jump()
            if context.phase == P.COMPLETED and self._pending_work():
                self._transition(P.BUILD, "orchestrator", "New work after completion")

            while context.phase != P.COMPLETED:
                self._apply_events()
                if self._consume_jump():
                    continue
                phase = context.phase
                try:
                    if phase == P.INCEPTION:
                        self._run_inception()
                        if not self._consume_jump():
                            self._transition(P.PLANNING, INCEPTEO_NAME, "Specification ready")
                    elif phase == P.PLANNING:
                        self._run_planning()
                        if not self._consume_jump():
                            self._transition(P.BUILD, "planner", "Task graph ready")
                    elif phase == P.BUILD:
                        self._run_build()
                        if self._jump is None:
                            self._frontend_gate()
                        if not self._consume_jump():
                            self._transition(P.INTEGRATION, "orchestrator", "All build tasks finished")
                    elif phase == P.INTEGRATION:
                        finished = self._run_integration()
                        if not self._consume_jump() and finished:
                            self._transition(P.COMPLETED, "integrator", "Delivered")
                            self._write_out(format_delivery_report(context.final_report or {}) + "\n")
                            if self.metrics:
                                self.metrics.save()
                                self._write_out(self.metrics.format_summary() + "\n")
                    else:
                        raise WorkflowViolationError(f"Cannot execute from phase {phase.value}")
                except _PhaseJump:
                    self._consume_jump()
            return context
        except (RunStopped, KeyboardInterrupt):
            self.controller.stop()
            self._halt("STOPPED", P.STOPPED, "Stopped by user; state checkpointed")
            return context
        except OllamaError as exc:
            self.controller.stop()
            self._halt(str(exc), P.FAILED, str(exc))
            raise
        finally:
            self._running_ids.clear()
            self._checkpoint(force=True)
            if self.metrics:
                self.metrics.save()
            self._active.clear()

    def _halt(self, label: str, phase: WorkflowPhase, reason: str) -> None:
        ctx = self.context
        assert ctx is not None and self.tracker is not None
        with self._lock:
            if ctx.phase not in {P.STOPPED, P.FAILED, P.COMPLETED}:
                ctx.stopped_from = ctx.phase.value
            for task in ctx.tasks:
                if task["status"] == "running":
                    task["status"] = "pending"
            if phase == P.FAILED:
                self.tracker.record_blocker(reason)
            if ctx.phase != phase and ctx.phase != P.COMPLETED:
                self.tracker.transition(phase, agent="orchestrator", reason=reason)
        self._write_out(
            f"\n[Orchestrator] Run {ctx.run_id} {label.lower() if phase == P.STOPPED else 'failed: ' + label}."
            f" Continue later with:\n  python main.py --resume {ctx.run_id}\n"
        )

    def _consume_jump(self) -> bool:
        if self._jump is None:
            return False
        target, self._jump = self._jump, None
        ctx = self.context
        assert ctx is not None
        if target == P.BUILD and not ctx.tasks:
            target = P.PLANNING
        if target in {P.PLANNING, P.BUILD} and not ctx.requirements_spec.strip():
            target = P.INCEPTION
        self._transition(target, "user", "Human steering: continue from checkpoint")
        return True

    def _pending_work(self) -> bool:
        ctx = self.context
        return bool(ctx and any(t["status"] not in TERMINAL_TASK_STATES for t in ctx.tasks))

    # ==================================================================== LLM helpers
    def _llm_json(
        self,
        agent_id: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        endpoint: ModelEndpoint | None = None,
        agent_type: str = "specialist",
        schema: dict[str, Any] | None = None,
    ) -> str:
        """One JSON-mode LLM turn with stop-awareness, early completion and smart retries."""
        endpoint = endpoint or self.router.resolve(agent_type)
        client = self._client_for(endpoint.host)
        model = endpoint.model or self.model
        full = [{"role": "system", "content": system_prompt}, *messages]
        fmt: Any = schema if (schema and self.settings.get_bool("LLM_JSON_SCHEMA")) else "json"
        gate_key = endpoint.label or model
        gate = self._gate_for(gate_key)
        first_timeout, stream_timeout = self._timeouts()
        timeouts_left, transient_left = 1, 2
        while True:
            self.controller.checkpoint(agent_id)
            chunks: list[str] = []
            stats: dict[str, Any] = {}
            tracker = JsonCompletionTracker()
            extra = supported_kwargs(
                client.chat_stream,
                think=self.settings.think_for(agent_type),
                keep_alive=self.settings.keep_alive(),
                stats=stats,
                first_token_timeout=first_timeout,
                stream_timeout=stream_timeout,
            )
            after_complete = 0
            acquired = False
            try:
                waited = gate.acquire(lambda: self.controller.should_abort(agent_id))
                acquired = True
                if waited > 5 and self.metrics:
                    self.metrics.record_event("slot_wait", f"{agent_id} waited {waited:.0f}s for {gate_key}")
                started = time.monotonic()
                for chunk in client.chat_stream(
                    model,
                    full,
                    options=self._llm_options(True),
                    response_format=fmt,
                    should_stop=lambda: self.controller.should_abort(agent_id),
                    max_output_chars=200000,
                    **extra,
                ):
                    if tracker.complete:
                        # Object finished: read a few more chunks so Ollama's timing stats
                        # arrive, but never wait on trailing whitespace.
                        after_complete += 1
                        if after_complete > 12:
                            break
                        continue
                    chunks.append(chunk)
                    tracker.feed(chunk)
                text = "".join(chunks)
                if self.metrics:
                    self.metrics.record_llm(agent_id, endpoint.label or model, time.monotonic() - started, stats, len(text))
                return text
            except OllamaCancelledError:
                if self.controller.stopped:
                    raise RunStopped("Run stopped by user.")
                raise TaskCancelled(f"{agent_id} cancelled")
            except OllamaRepetitionError as exc:
                return truncate_repetition_tail(exc.partial_text)
            except OllamaError as exc:
                msg = str(exc).lower()
                is_timeout = "timed out" in msg or isinstance(exc, OllamaStallError)
                transient = "lost connection" in msg or "(5" in msg
                if is_timeout and timeouts_left > 0:
                    timeouts_left -= 1
                    if not isinstance(exc, OllamaStallError):
                        self._adapt_concurrency(gate_key, gate, agent_id)
                elif transient and transient_left > 0:
                    transient_left -= 1
                    time.sleep(2.0)
                else:
                    raise
                if self.tracker:
                    self.tracker.record_event(agent_id, "llm_retry", "warning", str(exc)[:300])
                self._log(agent_id, f"LLM call failed ({_short(exc, 110)}); retrying once")
            finally:
                if acquired:
                    gate.release()

    def _stream_sink(self, prefix: str) -> Callable[[str], None]:
        self._write_out(prefix)
        return lambda chunk: self._write_out(chunk)

    # ==================================================================== INCEPTION
    def _run_inception(self) -> None:
        ctx = self.context
        assert ctx is not None
        self._banner(f"{INCEPTEO_NAME}: REQUIREMENTS, ARCHITECTURE & CONTRACT")
        stop = lambda: self.controller.should_abort(INCEPTEO_NAME.lower())
        updates = [u for u in ctx.requirement_updates if not u.get("applied")]
        try:
            if ctx.requirements_spec.strip() and updates:
                change = "\n".join(f"- {u['text']}" for u in updates)
                spec = self.incepteo.revise_spec(
                    ctx.requirements_spec, change, sink=self._stream_sink(""), should_stop=stop
                )
            else:
                prompt = ctx.user_prompt
                if ctx.requirement_updates:
                    prompt += "\n\nAdditional requirements from the user:\n" + "\n".join(
                        f"- {u['text']}" for u in ctx.requirement_updates
                    )
                spec = self.incepteo.write_spec(
                    prompt, ctx.chat_history, sink=self._stream_sink(""), should_stop=stop
                )
        except OllamaCancelledError:
            raise RunStopped("Run stopped by user.")
        self._set_spec(spec)
        with self._lock:
            for u in ctx.requirement_updates:
                u["applied"] = True
        self._write_out("\n")
        if not ctx.requirements_spec.strip():
            self._set_spec(f"Application Name: Generated_App\n\n## Request\n{ctx.user_prompt}")
        self._ensure_workspace()
        self._apply_scaffold()
        flag = "YES" if ctx.backend_required else "NO"
        self._log(
            "Orchestrator",
            f"Application: {ctx.application_name} | BACKEND_REQUIRED={flag} | "
            f"project: {ctx.project_path} -> continuing to planning (no approval gate)",
        )

    def _set_spec(self, spec: str) -> None:
        ctx = self.context
        assert ctx is not None
        with self._lock:
            if ctx.requirements_spec.strip() and ctx.requirements_spec != spec:
                ctx.spec_history.append(ctx.requirements_spec)
            ctx.requirements_spec = spec.strip()
            ctx.backend_required = extract_backend_required(ctx.requirements_spec)
            if not ctx.application_name:
                ctx.application_name = extract_application_name(
                    ctx.requirements_spec, fallback="Generated_App"
                )
        self._checkpoint(force=True)

    def _frontend_stack(self) -> tuple[bool, bool]:
        """(is_react_vite, uses_tailwind) for convention prompts."""
        ctx = self.context
        if ctx is None:
            return False, False
        templates = ctx.scaffold.get("templates", []) if ctx.scaffold else []
        spec = ctx.requirements_spec.lower()
        react = "react-vite" in templates or (bool(re.search(r"\breact\b", spec)) and not re.search(r"\b(next\.?js|react native)\b", spec))
        tailwind = "tailwind" in templates or "tailwind" in spec
        if self.workspace is not None:
            pkg = self.workspace.project_root / "frontend" / "package.json"
            if pkg.is_file():
                text = pkg.read_text(encoding="utf-8", errors="replace")
                react = react or ('"react"' in text and '"vite"' in text)
                tailwind = tailwind or '"tailwindcss"' in text
        return react, tailwind

    def _conventions_for(self, scope: list[str] | None) -> str:
        react, tailwind = self._frontend_stack()
        if not react:
            return ""
        if scope is not None and scope and not any(s == "" or s.startswith("frontend") for s in scope):
            return ""
        return react_vite_conventions(tailwind)

    def _apply_scaffold(self) -> None:
        """Write runnable starter templates instantly (no LLM) when the stack is recognised."""
        ctx = self.context
        assert ctx is not None and self.workspace is not None
        if ctx.scaffold or not self.settings.get_bool("SCAFFOLD_TEMPLATES"):
            return
        names = detect_templates(ctx.requirements_spec, bool(ctx.backend_required))
        if not names:
            ctx.scaffold = {"templates": [], "files": []}
            return
        files = apply_templates(self.workspace, names, ctx.application_name or "App")
        ctx.scaffold = {"templates": names, "files": files}
        self._log("Scaffold", f"{', '.join(names)} -> {len(files)} starter file(s) written instantly (no LLM)")
        if self.metrics:
            self.metrics.record_event("scaffold", ",".join(names))
        self._checkpoint(force=True)

    def _ensure_workspace(self) -> ProjectWorkspace:
        ctx = self.context
        assert ctx is not None
        if not ctx.project_path:
            project_dir = prepare_project_directory(
                ctx.application_name or "Generated_App",
                projects_root=self.projects_root,
                conflict_resolver=self.conflict_resolver,  # None -> non-blocking versioning
            )
            ctx.project_path = str(project_dir)
            self._checkpoint(force=True)
        if self.workspace is None or self.workspace.project_root != Path(ctx.project_path).resolve():
            self.workspace = ProjectWorkspace(Path(ctx.project_path))
        self.workspace.initialize_standard_layout(backend_required=bool(ctx.backend_required))
        return self.workspace

    # ==================================================================== PLANNING
    def _run_planning(self) -> None:
        ctx = self.context
        assert ctx is not None
        self._banner("PLANNER: DYNAMIC TASK DECOMPOSITION")
        self.reload_settings()
        workspace = self._ensure_workspace()
        self._apply_scaffold()
        existing_files = workspace.list_files(limit=120)
        user_msg = (
            f"Application: {ctx.application_name}\nBACKEND_REQUIRED: "
            f"{'YES' if ctx.backend_required else 'NO'}\nMaximum tasks: {self.max_tasks}\n"
            + (f"Files already in the project (reuse, don't recreate): {existing_files}\n" if existing_files else "")
            + f"\nSPECIFICATION:\n{ctx.requirements_spec}"
        )
        messages = [{"role": "user", "content": user_msg}]
        planner_prompt = PLANNER_PROMPT
        if self.settings.get_bool("SCHEDULING_CONTRACT_FIRST") and ctx.backend_required:
            planner_prompt += PLANNER_CONTRACT_FIRST_HINT
        if self._frontend_stack()[0]:
            planner_prompt += FRONTEND_PLANNING_HINT
        if ctx.scaffold.get("files"):
            planner_prompt += PLANNER_SCAFFOLD_HINT.format(
                templates=", ".join(ctx.scaffold["templates"]), files=ctx.scaffold["files"]
            )
        tasks: list[dict[str, Any]] = []
        notes: list[str] = []
        for attempt in range(2):
            try:
                raw = self._llm_json("planner", planner_prompt, messages, agent_type="planner", schema=PLAN_SCHEMA)
                parsed = extract_json_object(raw, required_key="tasks")
                tasks, notes = validate_plan(
                    parsed.get("tasks"),
                    bool(ctx.backend_required),
                    project_name=ctx.application_name,
                    max_tasks=self.max_tasks,
                )
            except ValueError as exc:
                notes = [f"planner output invalid: {exc}"]
                tasks = []
            if tasks:
                break
            messages = messages + [
                {"role": "assistant", "content": "(invalid plan)"},
                {"role": "user", "content": "Return ONLY the JSON object {\"tasks\": [...]} with at least one task."},
            ]
        if not tasks:
            tasks = fallback_plan(bool(ctx.backend_required))
            notes.append("using deterministic fallback plan")
        with self._lock:
            if ctx.tasks:
                ctx.execution_history.append(
                    {"event": "plan_replaced", "old_tasks": [t["id"] for t in ctx.tasks]}
                )
            ctx.tasks = tasks
            ctx.plan_version += 1
            ctx.integrator_messages = []
            ctx.integrator_ledger = {}
        for note in notes:
            self.tracker.record_event("planner", "plan_note", "warning", note)  # type: ignore[union-attr]
        self._print_plan(tasks, notes)
        self._checkpoint(force=True)

    def _print_plan(self, tasks: list[dict[str, Any]], notes: list[str]) -> None:
        waves = compute_waves(tasks)
        lines = [f"[Planner] {len(tasks)} tasks -> {len(tasks)} specialist agents in {len(waves)} wave(s)"]
        for idx, wave in enumerate(waves, 1):
            lines.append(f"  Wave {idx} ({'parallel' if len(wave) > 1 else 'sequential'}):")
            for tid in wave:
                t = next(x for x in tasks if x["id"] == tid)
                deps = f" <- {', '.join(t['depends_on'])}" if t["depends_on"] else ""
                model = self.router.resolve("specialist", t["role"], t.get("tier", "standard")).label
                lines.append(f"    {t['id']:<4} [{t['role']}|{t.get('tier', 'standard')}] {t['title']}  scope={t['scope']}{deps}  model={model}")
        for note in notes:
            lines.append(f"  note: {note}")
        self._write_out("\n".join(lines) + "\n")

    # ==================================================================== BUILD (DAG)
    def _ready_tasks(self, ids: set[str] | None) -> list[dict[str, Any]]:
        ctx = self.context
        assert ctx is not None
        status = {t["id"]: t["status"] for t in ctx.tasks}
        ready = []
        for task in ctx.tasks:
            if ids is not None and task["id"] not in ids:
                continue
            if task["status"] != "pending":
                continue
            if all(status.get(d, "done") in TERMINAL_TASK_STATES for d in task["depends_on"]):
                ready.append(task)
        if self.settings.get("SCHEDULING").lower() == "critical_path" and len(ready) > 1:
            weights = critical_path_weights(ctx.tasks)
            order = {t["id"]: i for i, t in enumerate(ctx.tasks)}
            ready.sort(key=lambda t: (-weights.get(t["id"], 0.0), order[t["id"]]))
        return ready

    def _run_build(self, only_ids: set[str] | None = None) -> None:
        ctx = self.context
        assert ctx is not None
        self._ensure_workspace()
        if only_ids is None:
            self._banner("BUILD: DYNAMIC PARALLEL SPECIALIST AGENTS")
        with self._lock:
            for task in ctx.tasks:
                if task["status"] == "running":
                    task["status"] = "pending"  # resumed from checkpoint
        pool = ThreadPoolExecutor(max_workers=max(self.max_parallel, 16), thread_name_prefix="agent")
        running: dict[Future, str] = {}
        try:
            while True:
                if only_ids is None:
                    self._apply_events()
                if self._jump is not None:
                    for tid in running.values():
                        self.controller.cancel(tid)
                    self._drain(running)
                    return
                if self.controller.stopped:
                    self._drain(running)
                    raise RunStopped("Run stopped by user.")
                if not self.controller.paused:
                    for task in self._ready_tasks(only_ids):
                        if len(running) >= self.max_parallel:
                            break
                        with self._lock:
                            task["status"] = "running"
                            task["attempts"] = int(task.get("attempts", 0)) + 1
                            self._running_ids.add(task["id"])
                        self.controller.clear_cancel(task["id"])
                        running[pool.submit(self._run_task_agent, task)] = task["id"]
                if not running:
                    pending = [
                        t for t in ctx.tasks
                        if t["status"] == "pending" and (only_ids is None or t["id"] in only_ids)
                    ]
                    if not pending:
                        return
                    if self.controller.paused:
                        time.sleep(0.2)
                        continue
                    # Nothing runnable but work remains: a dependency can never finish.
                    stuck = pending[0]
                    self._log("Orchestrator", f"Releasing blocked dependencies of {stuck['id']} to keep flowing")
                    with self._lock:
                        stuck["depends_on"] = []
                    continue
                done, _ = wait(list(running), timeout=0.25, return_when=FIRST_COMPLETED)
                for fut in done:
                    self._finish_task(running.pop(fut), fut)
                self._checkpoint()
        except BaseException:
            self.controller.stop()
            self._drain(running)
            raise
        finally:
            pool.shutdown(wait=True)

    def _drain(self, running: dict[Future, str]) -> None:
        if running:
            wait(list(running))
            for fut, tid in list(running.items()):
                try:
                    self._finish_task(tid, fut)
                except Exception:  # noqa: BLE001 - already shutting down
                    pass
            running.clear()

    def _finish_task(self, task_id: str, fut: Future) -> None:
        ctx = self.context
        assert ctx is not None and self.tracker is not None
        task = ctx.task(task_id)
        self._running_ids.discard(task_id)
        if task is None:
            return
        label = f"{task_id}:{task['role']}"
        try:
            result = fut.result()
        except TaskCancelled:
            self.controller.clear_cancel(task_id)
            with self._lock:
                if task.pop("restart_requested", False):
                    self._reset_task(task, fresh=True)
                    self._log(label, "restarted from checkpoint by user")
                else:
                    task["status"] = "pending"
            return
        except RunStopped:
            with self._lock:
                task["status"] = "pending"
            return
        except OllamaError as exc:
            if "could not connect" in str(exc).lower():
                with self._lock:
                    task["status"] = "pending"
                raise
            self._task_crashed(task, label, exc)
            return
        except Exception as exc:  # noqa: BLE001 - one agent must never break the flow
            self._task_crashed(task, label, exc)
            return
        status = result.get("status", "done")
        if status in {"partial", "failed"} and self._maybe_escalate(task, label, result):
            return
        with self._lock:
            task["status"] = status
            task["result"] = result
            self.tracker.add_completed_task(f"[{label}] {task['title']} ({task['status']})")
        files = result.get("files_created") or []
        self._log(label, f"{task['status'].upper()} - {len(files)} file(s). {_short(result.get('notes', ''), 160)}")

    def _maybe_escalate(self, task: dict[str, Any], label: str, result: dict[str, Any]) -> bool:
        """Retry an unfinished task once on the next-stronger model tier."""
        escalation = int(task.get("escalation", 0))
        if escalation >= 1:
            return False
        current = self.router.resolve("specialist", task["role"], task.get("tier", "standard"), escalation)
        if not self.router.can_escalate(task.get("tier", "standard"), escalation, current):
            return False
        nxt = self.router.resolve("specialist", task["role"], task.get("tier", "standard"), escalation + 1)
        with self._lock:
            task["escalation"] = escalation + 1
            task["status"] = "pending"
            task["attempts"] = 0
            task["messages"].append({"role": "user", "content": (
                f"A stronger model ({nxt.label}) is taking over this task. Previous outcome: "
                f"{_short(result.get('notes', ''), 400)} Continue from the PROGRESS LEDGER; finish the deliverables."
            )})
            task.setdefault("ledger", {})["fix_allowed"] = True
        self._log(label, f"{result.get('status', '').upper()} -> escalating to {nxt.label}")
        if self.metrics:
            self.metrics.record_event("escalation", f"{task['id']} -> {nxt.label}")
        return True

    def _task_crashed(self, task: dict[str, Any], label: str, exc: Exception) -> None:
        assert self.tracker is not None
        with self._lock:
            if int(task.get("attempts", 0)) < 2:
                task["status"] = "pending"
                task["messages"].append(
                    {"role": "user", "content": f"Your previous attempt crashed ({_short(exc, 300)}). Continue from the PROGRESS LEDGER."}
                )
                self._log(label, f"crashed ({_short(exc, 140)}); retrying once")
            else:
                task["status"] = "failed"
                task["result"] = {"status": "failed", "notes": f"crashed: {_short(exc, 400)}", "files_created": list(task.get("ledger", {}).get("files", {}))}
                self.tracker.add_failed_task(f"[{label}] {task['title']}", str(exc))
                self._log(label, "FAILED after retry; the Integrator will cover it")

    def _reset_task(self, task: dict[str, Any], fresh: bool) -> None:
        task["status"] = "pending"
        task["attempts"] = 0
        task["result"] = None
        if fresh:
            task["messages"] = []
            task["ledger"] = {}

    def _run_task_agent(self, task: dict[str, Any]) -> dict[str, Any]:
        ctx = self.context
        assert ctx is not None and self.workspace is not None
        agent_id = task["id"]
        if not task["messages"]:
            self.controller.mark_broadcast_seen(agent_id)
            task["messages"].append({"role": "user", "content": self._task_brief(task)})
        self.reload_settings()
        endpoint = self.router.resolve("specialist", task["role"], task.get("tier", "standard"), int(task.get("escalation", 0)))
        task["model"] = endpoint.label
        self._log(f"{agent_id}:{task['role']}", f"spawned -> {task['title']}  [model {endpoint.label or self.model}]")
        system = build_specialist_prompt(
            task["role"], agent_id, task["scope"],
            edit_mode=self.settings.get("EDIT_MODE").lower(),
            single_turn=self.settings.get_bool("AGENT_SINGLE_TURN_COMPLETE"),
            conventions=self._conventions_for(task["scope"]),
        )
        return self._agent_loop(
            agent_id=agent_id,
            role=task["role"],
            label=f"{agent_id}:{task['role']}",
            system_prompt=system,
            state=task,
            allowed_prefixes=task["scope"],
            terminal_actions={"complete_task", "complete", "complete_worker"},
            max_steps=self.max_build_steps,
            allow_servers=False,
            deliverables=task.get("deliverables", []),
            endpoint=endpoint,
            agent_type="specialist",
            schema=tool_schema(SPECIALIST_ACTIONS),
        )

    def _task_brief(self, task: dict[str, Any]) -> str:
        ctx = self.context
        assert ctx is not None and self.workspace is not None
        dep_lines = []
        for dep_id in task["depends_on"]:
            dep = ctx.task(dep_id)
            if not dep:
                continue
            res = dep.get("result") or {}
            dep_lines.append(
                f"- {dep_id} [{dep['role']}] {dep['title']} -> {dep['status']}; files: "
                f"{_short(res.get('files_created', []), 600)}; interfaces: {_short(res.get('interfaces', ''), 600)}; "
                f"notes: {_short(res.get('notes', ''), 300)}"
            )
        board = "\n".join(f"- {b['from']}: {_short(b['message'], 300)}" for b in ctx.blackboard[-8:])
        files = self.workspace.list_files(limit=150)
        return (
            f"PROJECT: {ctx.application_name} (paths are relative to the project root)\n"
            f"YOUR TASK {task['id']} [{task['role']}]: {task['title']}\n{task['description']}\n"
            + (f"Deliverables: {task['deliverables']}\n" if task.get("deliverables") else "")
            + f"Write scope: {task['scope']}\n"
            + ("\nFINISHED DEPENDENCIES:\n" + "\n".join(dep_lines) + "\n" if dep_lines else "")
            + (f"\nTEAM NOTES:\n{board}\n" if board else "")
            + f"\nCURRENT PROJECT FILES: {files}\n"
            + f"\nSPECIFICATION (authoritative):\n{_short(ctx.requirements_spec, 14000)}\n\n"
            "Start now. Respond with exactly one JSON action."
        )

    # ==================================================================== agent loop
    def _render_ledger(self, ledger: dict[str, Any], step: int, max_steps: int) -> str:
        files = ledger.get("files", {})
        cmds = ledger.get("commands", [])[-6:]
        lines = [f"PROGRESS LEDGER (your memory; step {step}/{max_steps}):"]
        if files:
            lines.append("Files you have written (complete - do NOT rewrite unless a check failed): "
                         + ", ".join(f"{p}(x{n})" for p, n in files.items()))
        else:
            lines.append("Files you have written: none yet.")
        if cmds:
            lines.append("Recent commands: " + "; ".join(f"`{_short(c['cmd'], 80)}` -> exit {c['exit']}" for c in cmds))
        remaining = max_steps - step
        if remaining <= 3:
            lines.append(f"ONLY {remaining} STEP(S) LEFT: finish now with your completion action.")
        return "\n".join(lines)

    @staticmethod
    def _compact_assistant(content: str) -> str:
        """Replace bulky file contents in stored history by a compact summary."""
        try:
            obj = extract_json_action(content)
        except ValueError:
            return _short(content, 400)
        if obj.get("action") in {"write_files", "write_file"}:
            files = obj.get("files") or [{"path": obj.get("path")}]
            paths = [str(f.get("path")) for f in files if isinstance(f, dict)]
            return json.dumps({"action": obj["action"], "files": paths, "note": "contents written (omitted)"})
        return _short(content, 1500)

    def _context_budget_chars(self) -> int:
        try:
            num_ctx = int(self.settings.get("LLM_NUM_CTX") or 0)
        except ValueError:
            num_ctx = 0
        if not num_ctx:
            from src.agents.llm.ollama_client import DEFAULT_OLLAMA_OPTIONS
            num_ctx = int(DEFAULT_OLLAMA_OPTIONS.get("num_ctx", 8192))
        return int(num_ctx * 3.2 * 0.6)  # ~chars, leaving room for system prompt + output

    def _build_window(self, state: dict[str, Any], ledger_text: str, extra: list[str]) -> list[dict[str, str]]:
        if not self.settings.get_bool("LLM_PREFIX_CACHE_FRIENDLY"):
            return self._build_sliding_window(state, ledger_text, extra)
        # Append-only window: earlier messages render identically every turn so Ollama can
        # reuse its KV cache for the shared prefix; compaction happens only occasionally.
        messages: list[dict[str, str]] = state["messages"]
        ledger = state.setdefault("ledger", {})
        start = max(1, int(ledger.get("win_start", 1)))
        cap = 6000

        def render(m: dict[str, str]) -> dict[str, str]:
            return {"role": m["role"], "content": _short(m["content"], cap)}

        body = [render(m) for m in messages[start:]]
        size = len(messages[0]["content"]) + sum(len(m["content"]) for m in body)
        if len(body) > 3 * self.WINDOW or size > self._context_budget_chars():
            start = max(1, len(messages) - self.WINDOW)
            ledger["win_start"] = start
            body = [render(m) for m in messages[start:]]
            if self.metrics:
                self.metrics.record_event("context_compacted", f"window starts at message {start}")
        window = [dict(messages[0]), *body]
        suffix = "\n\n".join(x for x in [*extra, ledger_text] if x)
        if window[-1]["role"] == "user":
            window[-1] = {"role": "user", "content": f"{window[-1]['content']}\n\n{suffix}"}
        else:
            window.append({"role": "user", "content": suffix})
        return window

    def _build_sliding_window(self, state: dict[str, Any], ledger_text: str, extra: list[str]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = state["messages"]
        head, rest = messages[0], messages[1:]
        tail = rest[-self.WINDOW:]
        window = [dict(head)]
        for idx, msg in enumerate(tail):
            m = dict(msg)
            if m["role"] == "user" and idx < len(tail) - 2:
                m["content"] = _short(m["content"], 700)
            window.append(m)
        suffix = "\n\n".join(x for x in [*extra, ledger_text] if x)
        if window[-1]["role"] == "user":
            window[-1]["content"] = f"{window[-1]['content']}\n\n{suffix}"
        else:
            window.append({"role": "user", "content": suffix})
        return window

    def _agent_loop(
        self,
        agent_id: str,
        role: str,
        label: str,
        system_prompt: str,
        state: dict[str, Any],
        allowed_prefixes: list[str] | None,
        terminal_actions: set[str],
        max_steps: int,
        allow_servers: bool,
        deliverables: list[str] | None = None,
        on_delegate: Callable[[dict[str, Any]], str] | None = None,
        main_thread: bool = False,
        endpoint: ModelEndpoint | None = None,
        agent_type: str = "specialist",
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Loop-proof JSON tool loop shared by every specialist and the Integrator."""
        ctx = self.context
        workspace = self.workspace
        assert ctx is not None and workspace is not None and self.tracker is not None
        ledger = state.setdefault("ledger", {})
        ledger.setdefault("files", {})
        ledger.setdefault("commands", [])
        ledger.setdefault("cmd_seen", {})
        ledger.setdefault("reads", {})
        ledger.setdefault("fix_allowed", False)
        ledger.setdefault("bb_seen", len(ctx.blackboard))
        ledger.setdefault("rejected_completion", False)
        ledger["pass_start"] = int(ledger.get("step", 0))
        ledger["idle"] = 0
        invalid_json = 0
        rewrite_limit = 3 if allow_servers else 2

        while True:
            step = int(ledger.get("step", 0)) - ledger["pass_start"] + 1
            if main_thread:
                self._apply_events()
                if self._jump is not None:
                    raise _PhaseJump()
            self.controller.checkpoint(agent_id)

            if step > max_steps or ledger["idle"] >= 8:
                reason = "step budget reached" if step > max_steps else "no progress for 8 steps"
                self._log(label, f"auto-finishing ({reason}); handing over to the next agent")
                self.tracker.record_event(agent_id, "auto_finish", "warning", reason)
                return self._auto_result(ledger, reason)

            extra: list[str] = []
            human = self.controller.take_instructions(agent_id, role)
            if human:
                with self._lock:
                    for text in human:
                        state["messages"].append({"role": "user", "content": f"HUMAN INSTRUCTION (highest priority): {text}"})
                ledger["idle"] = 0
                ledger["fix_allowed"] = True
                self._log(label, f"received {len(human)} human instruction(s)")
            new_notes = [b for b in ctx.blackboard[ledger["bb_seen"]:] if b.get("from") != agent_id]
            ledger["bb_seen"] = len(ctx.blackboard)
            if new_notes:
                extra.append("TEAM UPDATES:\n" + "\n".join(f"- {b['from']}: {_short(b['message'], 300)}" for b in new_notes))
            if ledger["idle"] >= 5:
                extra.append("You are not making progress. Do something new, or emit your completion action NOW.")

            window = self._build_window(state, self._render_ledger(ledger, step, max_steps), extra)
            raw = self._llm_json(agent_id, system_prompt, window, endpoint=endpoint, agent_type=agent_type, schema=schema)
            with self._lock:
                ledger["step"] = int(ledger.get("step", 0)) + 1

            try:
                action_obj = extract_json_action(raw)
                invalid_json = 0
            except (ValueError, json.JSONDecodeError) as exc:
                invalid_json += 1
                ledger["idle"] += 1
                self.tracker.record_event(agent_id, "invalid_json", "warning", _short(exc, 200))
                if invalid_json >= 3:
                    self._log(label, "could not produce valid JSON 3x; handing over with partial result")
                    return self._auto_result(ledger, "invalid JSON responses")
                with self._lock:
                    state["messages"].append({"role": "assistant", "content": _short(raw, 300)})
                    state["messages"].append({"role": "user", "content": f"Invalid JSON ({_short(exc, 160)}). Reply with ONE valid JSON action object only."})
                continue

            action = str(action_obj.get("action", "")).strip()
            with self._lock:
                state["messages"].append({"role": "assistant", "content": self._compact_assistant(raw)})

            if action in terminal_actions:
                if (
                    not allow_servers
                    and not ledger["files"]
                    and not ledger["rejected_completion"]
                    and deliverables
                    and not all((workspace.project_root / d).exists() for d in deliverables)
                ):
                    ledger["rejected_completion"] = True
                    feedback = "You have not written any of your deliverables yet. Write them now, then complete."
                else:
                    gate = self._auto_check_gate(label, ledger, None if allow_servers else (allowed_prefixes or []))
                    if gate is None:
                        self._log(label, f"#{step} {action}")
                        return self._make_result(action_obj, ledger)
                    feedback = gate
            else:
                feedback, progressed = self._execute_action(
                    action_obj, action, agent_id, label, step, ledger, allowed_prefixes,
                    allow_servers, rewrite_limit, on_delegate,
                )
                ledger["idle"] = 0 if progressed else ledger["idle"] + 1
                if (
                    action_obj.get("done") is True
                    and not allow_servers
                    and action in {"write_files", "write_file", "edit_file"}
                    and self.settings.get_bool("AGENT_SINGLE_TURN_COMPLETE")
                    and '"rejected' not in feedback
                    and '"ok": false' not in feedback
                ):
                    gate = self._auto_check_gate(label, ledger, allowed_prefixes or [])
                    if gate is None:
                        self._log(label, f"#{step} done (single-turn completion)")
                        return self._make_result(action_obj, ledger)
                    feedback = f"{feedback}\n{gate}"
            with self._lock:
                state["messages"].append({"role": "user", "content": feedback})
            self._checkpoint()

    def _scoped_frontend_failures(self, files: list[str], scope: list[str] | None) -> list[dict[str, str]]:
        """Frontend integrity errors in this agent's own files (teammates' pending work excluded)."""
        if not self.settings.get_bool("FRONTEND_CHECKS") or self.workspace is None:
            return []
        if not any(f.startswith("frontend/") or f.endswith((".jsx", ".tsx")) for f in files):
            return []
        mine = set(files)
        out: list[dict[str, str]] = []
        for issue in check_frontend(self.workspace.project_root):
            if issue["severity"] != "error" or issue["path"] not in mine:
                continue
            target = issue.get("target", "")
            if issue["code"] == "missing-module" and scope and not any(
                s == "" or (target.startswith(s) if s.endswith("/") else target == s) for s in scope
            ):
                continue  # a teammate may still create it; the post-build gate re-checks
            out.append({"path": issue["path"], "error": issue["message"]})
        return out

    def _auto_check_gate(self, label: str, ledger: dict[str, Any], scope: list[str] | None = None) -> str | None:
        """Syntax/integrity-check this agent's files before it may finish. Returns feedback or None."""
        if not self.settings.get_bool("AUTO_CHECKS") or self.workspace is None:
            return None
        files = list(ledger.get("files", {}))
        if not files:
            return None
        started = time.monotonic()
        failures = static_check_files(self.workspace.project_root, files)
        if scope is not None:
            failures += self._scoped_frontend_failures(files, scope)
        if self.metrics:
            self.metrics.record_command(label, "auto-check", time.monotonic() - started, 1 if failures else 0)
        if not failures:
            ledger.pop("check_failures", None)
            return None
        rounds = int(ledger.get("autocheck_rounds", 0))
        if rounds >= self.settings.get_int("AUTO_CHECK_ROUNDS"):
            ledger["check_failures"] = failures
            return None  # bounded: hand over with the failures noted for the Integrator
        ledger["autocheck_rounds"] = rounds + 1
        ledger["fix_allowed"] = True
        self._log(label, f"auto-check found {len(failures)} problem(s); sending back for a fix")
        details = "; ".join(f"{f['path']}: {_short(f['error'], 300)}" for f in failures[:8])
        return json.dumps({"ok": False, "auto_check_failed": details,
                           "instruction": "Fix these with edit_file (or write_files), then finish again."})

    def _make_result(self, action_obj: dict[str, Any], ledger: dict[str, Any]) -> dict[str, Any]:
        files = action_obj.get("files_created") or list(ledger.get("files", {}))
        notes = action_obj.get("notes", action_obj.get("summary", "")) or ""
        if ledger.get("check_failures"):
            notes = f"{notes} Unresolved syntax-check failures: " + "; ".join(
                f"{f['path']}: {_short(f['error'], 150)}" for f in ledger["check_failures"][:4]
            )
        return {
            "status": "done",
            "files_created": files if isinstance(files, list) else [str(files)],
            "interfaces": action_obj.get("interfaces", ""),
            "notes": notes.strip(),
            "report": action_obj.get("report"),
            "steps": ledger.get("step", 0),
        }

    def _auto_result(self, ledger: dict[str, Any], reason: str) -> dict[str, Any]:
        failing = [c for c in ledger.get("commands", []) if c["exit"] != 0][-3:]
        notes = f"Auto-finished: {reason}."
        if failing:
            notes += " Last failing commands: " + "; ".join(f"`{c['cmd']}` (exit {c['exit']})" for c in failing)
        return {
            "status": "partial" if ledger.get("files") else "failed",
            "files_created": list(ledger.get("files", {})),
            "interfaces": "",
            "notes": notes,
            "report": None,
            "steps": ledger.get("step", 0),
        }

    def _execute_action(
        self,
        action_obj: dict[str, Any],
        action: str,
        agent_id: str,
        label: str,
        step: int,
        ledger: dict[str, Any],
        allowed_prefixes: list[str] | None,
        allow_servers: bool,
        rewrite_limit: int,
        on_delegate: Callable[[dict[str, Any]], str] | None,
    ) -> tuple[str, bool]:
        """Run one tool action. Returns (feedback_json, made_progress)."""
        ctx = self.context
        workspace = self.workspace
        assert ctx is not None and workspace is not None and self.tracker is not None
        try:
            if action in {"write_files", "write_file"}:
                files = action_obj.get("files")
                if action == "write_file" or not isinstance(files, list):
                    files = [{"path": action_obj.get("path"), "content": action_obj.get("content", "")}]
                results: list[dict[str, str]] = []
                changed_any = False
                for entry in files:
                    if not isinstance(entry, dict) or not entry.get("path"):
                        results.append({"path": "?", "status": "error: each file needs path and content"})
                        continue
                    content = entry.get("content", "")
                    if not isinstance(content, str):
                        content = json.dumps(content, indent=2)
                    try:
                        rel = workspace.resolve_safe_path(str(entry["path"]), allowed_prefixes=allowed_prefixes)
                        rel_key = rel.relative_to(workspace.project_root).as_posix()
                    except ValueError as exc:
                        results.append({"path": str(entry["path"]), "status": f"rejected: {exc}"})
                        continue
                    count = ledger["files"].get(rel_key, 0)
                    if count >= rewrite_limit and not ledger["fix_allowed"]:
                        results.append({"path": rel_key, "status": f"rejected: already written {count}x and no check has failed since. It is done - move on or complete."})
                        continue
                    _, changed = workspace.write_file_ex(rel_key, content, allowed_prefixes=allowed_prefixes, owner=agent_id)
                    if changed:
                        changed_any = True
                        with self._lock:
                            ledger["files"][rel_key] = count + 1
                        results.append({"path": rel_key, "status": "written"})
                    else:
                        results.append({"path": rel_key, "status": "unchanged (identical content already on disk)"})
                if changed_any:
                    ledger["fix_allowed"] = False
                    self.tracker.add_completed_task(f"[{label}] {_short(action_obj.get('summary') or 'write files', 120)}")
                written = [r["path"] for r in results if r["status"] == "written"]
                self._log(label, f"#{step} write_files -> {', '.join(written) or 'no changes'}")
                return json.dumps({"ok": changed_any, "results": results}), changed_any

            if action in {"rename_file", "delete_file"}:
                return self._file_op_action(action_obj, action, agent_id, label, step, ledger, allowed_prefixes)

            if action == "edit_file":
                return self._edit_file_action(action_obj, agent_id, label, step, ledger, allowed_prefixes, rewrite_limit)

            if action == "read_file":
                rel_path = str(action_obj.get("path", ""))
                last = ledger["reads"].get(rel_path)
                content = workspace.read_file(rel_path)
                digest = hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()[:10]
                ledger["reads"][rel_path] = {"step": step, "hash": digest}
                self._log(label, f"#{step} read_file -> {rel_path}")
                if last and last.get("hash") == digest and step - int(last.get("step", 0)) <= 6:
                    return json.dumps({"ok": True, "path": rel_path, "note": "You read this exact file recently and it has not changed. Use what you already know and move on."}), False
                return json.dumps({"ok": True, "path": rel_path, "content": content}), False

            if action == "list_files":
                files = workspace.list_files()
                self._log(label, f"#{step} list_files ({len(files)})")
                return json.dumps({"ok": True, "files": files}), False

            if action == "share":
                message = str(action_obj.get("message", "")).strip()
                if not message:
                    return json.dumps({"ok": False, "error": "'share' needs a message"}), False
                with self._lock:
                    ctx.blackboard.append({"from": agent_id, "message": message, "at": time.time()})
                    ledger["bb_seen"] = len(ctx.blackboard)
                self._log(label, f"#{step} shared: {_short(message, 120)}")
                return json.dumps({"ok": True, "shared": True}), True

            if action == "delegate":
                if on_delegate is None:
                    return json.dumps({"ok": False, "error": "delegate is only available to the Integrator"}), False
                return on_delegate(action_obj), True

            if action == "run_command":
                return self._run_command_action(action_obj, label, step, ledger, allow_servers)

            return json.dumps({"ok": False, "error": f"Unknown action '{action}'."}), False
        except Exception as exc:  # noqa: BLE001 - tool errors are fed back, never fatal
            self.tracker.add_failed_task(f"[{label}] {action}", str(exc))
            self._log(label, f"#{step} {action} error -> {_short(exc, 160)}")
            return json.dumps({"ok": False, "error": str(exc)}), False

    def _file_op_action(
        self,
        action_obj: dict[str, Any],
        action: str,
        agent_id: str,
        label: str,
        step: int,
        ledger: dict[str, Any],
        allowed_prefixes: list[str] | None,
    ) -> tuple[str, bool]:
        workspace = self.workspace
        assert workspace is not None
        src = workspace.resolve_safe_path(str(action_obj.get("path", "")), allowed_prefixes=allowed_prefixes)
        rel = src.relative_to(workspace.project_root).as_posix()
        if not src.is_file():
            return json.dumps({"ok": False, "error": f"{rel} does not exist"}), False
        if action == "delete_file":
            src.unlink()
            with self._lock:
                ledger["files"].pop(rel, None)
                ledger.setdefault("deleted", []).append(rel)
            self._log(label, f"#{step} delete_file -> {rel}")
            return json.dumps({"ok": True, "deleted": rel}), True
        dest = workspace.resolve_safe_path(str(action_obj.get("to", "")), allowed_prefixes=allowed_prefixes)
        dest_rel = dest.relative_to(workspace.project_root).as_posix()
        if dest.exists():
            return json.dumps({"ok": False, "error": f"{dest_rel} already exists"}), False
        dest.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dest)
        with self._lock:
            ledger["files"][dest_rel] = ledger["files"].pop(rel, 0) + 1
        workspace.file_owners[dest_rel] = agent_id
        self._log(label, f"#{step} rename_file -> {rel} -> {dest_rel}")
        return json.dumps({"ok": True, "renamed": {"from": rel, "to": dest_rel},
                           "note": "Update every import of the old path (edit_file)."}), True

    def _edit_file_action(
        self,
        action_obj: dict[str, Any],
        agent_id: str,
        label: str,
        step: int,
        ledger: dict[str, Any],
        allowed_prefixes: list[str] | None,
        rewrite_limit: int,
    ) -> tuple[str, bool]:
        """Atomic search/replace edits: far fewer output tokens than rewriting a file."""
        workspace = self.workspace
        assert workspace is not None and self.tracker is not None
        path = str(action_obj.get("path", ""))
        edits = action_obj.get("edits")
        if not path or not isinstance(edits, list) or not edits:
            return json.dumps({"ok": False, "error": "edit_file needs 'path' and a non-empty 'edits' list of {search, replace}"}), False
        target = workspace.resolve_safe_path(path, allowed_prefixes=allowed_prefixes)
        rel = target.relative_to(workspace.project_root).as_posix()
        if not target.is_file():
            return json.dumps({"ok": False, "error": f"{rel} does not exist; create it with write_files"}), False
        count = ledger["files"].get(rel, 0)
        if count >= rewrite_limit + 1 and not ledger["fix_allowed"]:
            return json.dumps({"ok": False, "error": f"{rel} was already changed {count}x and no check has failed since. Move on or complete."}), False
        text = target.read_text(encoding="utf-8", errors="replace")
        errors: list[str] = []
        for idx, edit in enumerate(edits, 1):
            if not isinstance(edit, dict):
                errors.append(f"edit {idx}: must be an object")
                continue
            search = str(edit.get("search", edit.get("old", "")))
            replace = str(edit.get("replace", edit.get("new", "")))
            if not search:
                errors.append(f"edit {idx}: empty search text")
                continue
            hits = text.count(search)
            if hits == 0:
                errors.append(f"edit {idx}: search text not found (read_file to see the current content)")
            elif hits > 1 and not edit.get("all"):
                errors.append(f"edit {idx}: search text matches {hits} places; include more surrounding lines")
            else:
                text = text.replace(search, replace) if edit.get("all") else text.replace(search, replace, 1)
        if errors:
            self._log(label, f"#{step} edit_file {rel} -> rejected ({len(errors)} problem(s))")
            return json.dumps({"ok": False, "path": rel, "errors": errors}), False
        _, changed = workspace.write_file_ex(rel, text, allowed_prefixes=allowed_prefixes, owner=agent_id)
        if changed:
            with self._lock:
                ledger["files"][rel] = count + 1
            ledger["fix_allowed"] = False
            self.tracker.add_completed_task(f"[{label}] {_short(action_obj.get('summary') or 'edit ' + rel, 120)}")
        self._log(label, f"#{step} edit_file -> {rel} ({len(edits)} edit(s))")
        return json.dumps({"ok": True, "path": rel, "applied": len(edits), "changed": changed}), changed

    def _run_command_action(
        self,
        action_obj: dict[str, Any],
        label: str,
        step: int,
        ledger: dict[str, Any],
        allow_servers: bool,
    ) -> tuple[str, bool]:
        workspace = self.workspace
        assert workspace is not None and self.tracker is not None
        command = str(action_obj.get("command", "")).strip()
        if not command:
            return json.dumps({"ok": False, "error": "'run_command' needs a command"}), False
        backgrounded = bool(re.search(r"(?<!&)&\s*$", command))
        if looks_like_server_command(command) and not backgrounded:
            if not allow_servers:
                return json.dumps({"ok": False, "error": "Starting servers/watchers is not allowed for build agents (it would block). The Integrator launches the app. Use build/lint/test commands instead."}), False
            slug = re.sub(r"[^a-z0-9]+", "-", command.lower())[:30].strip("-") or "server"
            command = f"nohup {command} > logs/{slug}.log 2>&1 &"
        total_writes = sum(ledger["files"].values())
        seen = ledger["cmd_seen"].get(command)
        if seen and seen["writes"] == total_writes and not backgrounded:
            return json.dumps({"ok": False, "note": f"You already ran this exact command and no files changed since (exit {seen['exit']}). Do not repeat it: change the code, try a different check, or finish."}), False
        self._log(label, f"#{step} run_command -> {_short(command, 140)}")
        long_running = bool(re.search(r"(?i)\b(install|ci|build|test|pytest|compile)\b", command))
        started = time.monotonic()
        result = workspace.run_command(command, timeout=600.0 if long_running else 180.0)
        exit_code = int(result.get("exit_code", -1))
        if self.metrics:
            self.metrics.record_command(label, command, time.monotonic() - started, exit_code)
        with self._lock:
            ledger["cmd_seen"][command] = {"exit": exit_code, "writes": total_writes}
            ledger["commands"].append({"cmd": command, "exit": exit_code, "step": step})
            if exit_code != 0:
                ledger["fix_allowed"] = True
        output = f"{result.get('stdout', '')}\n{result.get('stderr', '')}".strip()
        self.tracker.record_test_result(f"[{label}] {command}", exit_code, output)
        self._log(label, f"#{step} exit_code={exit_code}")
        feedback = {
            "command": command,
            "exit_code": exit_code,
            "stdout": _tail(result.get("stdout"), 2500),
            "stderr": _tail(result.get("stderr"), 2500),
        }
        if "pid" in result:
            feedback["pid"] = result["pid"]
            feedback["log_file"] = result.get("log_file")
        return json.dumps(feedback), True

    # ==================================================================== INTEGRATION
    def _run_integration(self) -> bool:
        ctx = self.context
        assert ctx is not None
        workspace = self._ensure_workspace()
        self._banner("INTEGRATOR: ASSEMBLY, QA & LIVE DELIVERY")
        self.reload_settings()
        contract_note = self._contract_report()
        state = {"messages": ctx.integrator_messages, "ledger": ctx.integrator_ledger}
        fresh = [t for t in ctx.tasks if not t.get("integrated")]
        if not ctx.integrator_messages:
            ctx.integrator_messages.append({"role": "user", "content": self._integrator_brief(workspace) + contract_note + self._frontend_note()})
        elif fresh:
            ctx.integrator_messages.append(
                {
                    "role": "user",
                    "content": "The team completed additional work since your last pass:\n"
                    + self._task_report_lines(fresh)
                    + "\nRe-audit the affected integration points, re-run checks, relaunch if needed, then emit complete."
                    + contract_note + self._frontend_note(),
                }
            )
        ctx.integrator_ledger = state["ledger"]
        endpoint = self.router.resolve("integrator")
        self._log("Integrator", f"model {endpoint.label or self.model}")
        try:
            result = self._agent_loop(
                agent_id="integrator",
                role="integrator",
                label="Integrator",
                system_prompt=build_integrator_prompt(self.settings.get("EDIT_MODE").lower(), self._conventions_for(None)),
                state=state,
                allowed_prefixes=None,
                terminal_actions={"complete"},
                max_steps=self.max_integration_steps,
                allow_servers=True,
                on_delegate=self._delegate,
                main_thread=True,
                endpoint=endpoint,
                agent_type="integrator",
                schema=tool_schema(INTEGRATOR_ACTIONS),
            )
        except _PhaseJump:
            return False
        report = result.get("report") if isinstance(result.get("report"), dict) else None
        if report is None:
            report = {
                "status": "PARTIAL",
                "remaining_issues": [result.get("notes", "Integrator did not emit a report.")],
            }
        report.setdefault("application_name", ctx.application_name)
        report.setdefault("project_location", str(workspace.project_root))
        report["agents"] = [
            f"{t['id']} [{t['role']}|{t.get('tier', 'standard')}] {t['title']}: {t['status']}"
            + (f" (model {t['model']})" if t.get("model") else "")
            for t in ctx.tasks
        ]
        if self.settings.get_bool("CONTRACT_CHECK") and ctx.backend_required:
            final_contract = contract_check(workspace.project_root, ctx.requirements_spec)
            report["contract_check"] = format_contract_report(final_contract)
        with self._lock:
            ctx.final_report = report
            for task in ctx.tasks:
                task["integrated"] = True
        self._checkpoint(force=True)
        return True

    # ==================================================================== frontend gate
    def _owner_of(self, rel_path: str, prefer_scope: bool = False) -> dict[str, Any] | None:
        """Task that owns a file: the last task that wrote it, else the most specific scope."""
        ctx = self.context
        assert ctx is not None
        writer = None
        if not prefer_scope:
            for task in ctx.tasks:
                if rel_path in (task.get("ledger") or {}).get("files", {}):
                    writer = task
            if writer is not None:
                return writer
        best, best_len = None, -1
        for task in ctx.tasks:
            for s in task.get("scope", []):
                hit = rel_path.startswith(s) if s.endswith("/") else rel_path == s
                if hit and len(s) > best_len:
                    best, best_len = task, len(s)
        return best

    def _route_frontend_issues(self, issues: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        routed: dict[str, list[dict[str, Any]]] = {}
        unrouted: list[dict[str, Any]] = []
        for issue in issues:
            owner = None
            target = issue.get("target")
            if issue["code"] == "missing-module" and target and self.workspace and not (self.workspace.project_root / target).exists():
                owner = self._owner_of(target, prefer_scope=True)
            if owner is None:
                owner = self._owner_of(issue["path"])
            if owner is not None and owner["status"] in TERMINAL_TASK_STATES and owner["status"] != "cancelled":
                routed.setdefault(owner["id"], []).append(issue)
            else:
                unrouted.append(issue)
        return routed, unrouted

    def _frontend_build(self, apps: list[Path]) -> list[dict[str, Any]]:
        """Real `npm install` (when package.json changed) + `npm run build`. Returns issues."""
        import shutil

        workspace = self.workspace
        assert workspace is not None
        if shutil.which("npm") is None:
            self._log("FrontendGate", "npm not found - skipping the real build check (static checks still ran)")
            return []
        issues: list[dict[str, Any]] = []
        for app in apps:
            pkg = app / "package.json"
            if not pkg.is_file():
                continue
            try:
                scripts = json.loads(pkg.read_text(encoding="utf-8", errors="replace")).get("scripts", {})
            except json.JSONDecodeError:
                continue
            rel_app = app.relative_to(workspace.project_root).as_posix() or "."
            cd = f'cd "{rel_app}" && ' if rel_app != "." else ""
            digest = hashlib.sha1(pkg.read_bytes()).hexdigest()
            marker = app / "node_modules" / ".agents-pkg-hash"
            if not marker.is_file() or marker.read_text(encoding="utf-8", errors="replace").strip() != digest:
                self._log("FrontendGate", f"npm install in {rel_app}/ ...")
                started = time.monotonic()
                res = workspace.run_command(f"{cd}npm install --no-audit --no-fund --loglevel=error", timeout=900.0)
                if self.metrics:
                    self.metrics.record_command("frontend-gate", "npm install", time.monotonic() - started, int(res["exit_code"]))
                if res["exit_code"] != 0:
                    issues.append({"path": f"{rel_app}/package.json".lstrip("./"), "code": "npm-install-failed", "severity": "error",
                                   "message": "npm install failed: " + _tail(f"{res['stdout']}\n{res['stderr']}", 1200)})
                    continue
                try:
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(digest, encoding="utf-8")
                except OSError:
                    pass
            if "build" not in scripts:
                continue
            started = time.monotonic()
            res = workspace.run_command(f"{cd}npm run build", timeout=600.0)
            if self.metrics:
                self.metrics.record_command("frontend-gate", "npm run build", time.monotonic() - started, int(res["exit_code"]))
            if res["exit_code"] == 0:
                self._log("FrontendGate", f"npm run build in {rel_app}/ passed")
                continue
            output = f"{res['stdout']}\n{res['stderr']}"
            paths = paths_in_build_output(output, workspace.project_root)
            message = "`npm run build` failed: " + _tail(output, 1500)
            for path in paths[:5] or [f"{rel_app}/package.json".lstrip("./")]:
                issues.append({"path": path, "code": "build-failed", "severity": "error", "message": message})
        return issues

    def _frontend_gate(self) -> None:
        """After the build phase: auto-fix mechanical issues, send the rest to the owning
        agents (bounded rounds), then verify with a real build before integration."""
        ctx = self.context
        if ctx is None or self.workspace is None or not self.settings.get_bool("FRONTEND_CHECKS"):
            return
        root = self.workspace.project_root
        apps = find_frontend_apps(root)
        if not apps:
            return
        self._banner("FRONTEND INTEGRITY GATE (automatic checks, no LLM)")
        rounds = max(0, self.settings.get_int("FRONTEND_GATE_ROUNDS"))
        report: dict[str, Any] = {"auto_fixed": [], "rounds": 0}
        issues: list[dict[str, Any]] = []
        for rnd in range(rounds + 1):
            started = time.monotonic()
            issues = check_frontend(root)
            if self.settings.get_bool("FRONTEND_AUTOFIX") and any(i["code"] in AUTO_FIXABLE and i["severity"] == "error" or i["code"] == "css-not-imported" for i in issues):
                fixes = auto_fix(root, issues)
                for fix in fixes:
                    self._log("FrontendGate", f"auto-fixed {fix['path']}: {fix['fix']}")
                    if fix.get("renamed_from"):
                        for task in ctx.tasks:
                            files = (task.get("ledger") or {}).get("files", {})
                            if fix["renamed_from"] in files:
                                files[fix["path"]] = files.pop(fix["renamed_from"])
                report["auto_fixed"].extend(fixes)
                issues = check_frontend(root)
            errors = [i for i in issues if i["severity"] == "error"]
            if not errors and self.settings.get_bool("FRONTEND_BUILD_CHECK"):
                errors = self._frontend_build(apps)
                issues = issues + errors
            if self.metrics:
                self.metrics.record_command("frontend-gate", f"round {rnd}", time.monotonic() - started, 1 if errors else 0)
            report["rounds"] = rnd
            if not errors:
                self._log("FrontendGate", "frontend structure, imports and build are consistent")
                break
            self._log("FrontendGate", f"{len(errors)} problem(s) found:\n{format_issues(errors, 12)}")
            if rnd == rounds:
                break
            routed, unrouted = self._route_frontend_issues(errors)
            if not routed:
                break
            with self._lock:
                for tid, task_issues in routed.items():
                    task = ctx.task(tid)
                    if task is None:
                        continue
                    task["status"] = "pending"
                    task["attempts"] = 0
                    task.pop("integrated", None)
                    task.setdefault("ledger", {})["fix_allowed"] = True
                    task["ledger"]["autocheck_rounds"] = 0
                    task["messages"].append({"role": "user", "content": (
                        "FRONTEND INTEGRITY GATE (automatic checks of the whole frontend) found problems "
                        "you must fix in files you own:\n" + format_issues(task_issues, 15)
                        + "\nFix them (create missing files, align import/export names, use rename_file for "
                        "wrong extensions), then complete again."
                    )})
            self._log("FrontendGate", f"sending fixes back to: {', '.join(sorted(routed))}")
            self._run_build(only_ids=set(routed))
            if self._jump is not None:
                return
        ctx.frontend_report = {
            "auto_fixed": report["auto_fixed"],
            "rounds": report["rounds"],
            "remaining": [i for i in issues if i["severity"] == "error"],
            "warnings": [i for i in issues if i["severity"] == "warning"],
        }
        self._checkpoint(force=True)

    def _frontend_note(self) -> str:
        ctx = self.context
        if ctx is None or not ctx.frontend_report:
            return ""
        rep = ctx.frontend_report
        parts = []
        if rep.get("remaining"):
            parts.append("Unresolved frontend errors (fix these first):\n" + format_issues(rep["remaining"], 20))
        if rep.get("warnings"):
            parts.append("Frontend warnings (review):\n" + format_issues(rep["warnings"], 10))
        if rep.get("auto_fixed"):
            parts.append(f"{len(rep['auto_fixed'])} mechanical issue(s) were auto-fixed already.")
        return "\n\nAUTOMATIC FRONTEND GATE:\n" + "\n".join(parts) if parts else "\n\nAUTOMATIC FRONTEND GATE: passed."

    def _contract_report(self) -> str:
        ctx = self.context
        if (
            ctx is None or self.workspace is None or not ctx.backend_required
            or not self.settings.get_bool("CONTRACT_CHECK")
        ):
            return ""
        started = time.monotonic()
        report = contract_check(self.workspace.project_root, ctx.requirements_spec)
        if self.metrics:
            self.metrics.record_command("orchestrator", "contract-check", time.monotonic() - started, 0 if report["ok"] else 1)
        text = format_contract_report(report)
        self._log("ContractCheck", text.splitlines()[0])
        return f"\n\nAUTOMATIC CONTRACT CHECK:\n{text}"

    def _task_report_lines(self, tasks: list[dict[str, Any]]) -> str:
        lines = []
        for t in tasks:
            res = t.get("result") or {}
            lines.append(
                f"- {t['id']} [{t['role']}] {t['title']} -> {t['status'].upper()}; files: "
                f"{_short(res.get('files_created', []), 500)}; interfaces: {_short(res.get('interfaces', ''), 400)}; "
                f"notes: {_short(res.get('notes', ''), 400)}"
            )
        return "\n".join(lines)

    def _integrator_brief(self, workspace: ProjectWorkspace) -> str:
        ctx = self.context
        assert ctx is not None
        board = "\n".join(f"- {b['from']}: {_short(b['message'], 300)}" for b in ctx.blackboard[-12:])
        updates = "\n".join(f"- {u['text']}" for u in ctx.requirement_updates)
        return (
            f"Integrate, test and launch `{ctx.application_name}` (project root = current directory).\n\n"
            f"SPECIALIST REPORTS:\n{self._task_report_lines(ctx.tasks)}\n\n"
            + (f"TEAM NOTES:\n{board}\n\n" if board else "")
            + (f"REQUIREMENT UPDATES DURING THE RUN:\n{updates}\n\n" if updates else "")
            + f"PROJECT FILES: {workspace.list_files(limit=200)}\n\n"
            f"SPECIFICATION:\n{_short(ctx.requirements_spec, 12000)}\n\n"
            "Work through your checklist. Respond with one JSON action."
        )

    def _delegate(self, action_obj: dict[str, Any]) -> str:
        ctx = self.context
        assert ctx is not None
        if ctx.integrator_delegations >= 3:
            return json.dumps({"ok": False, "error": "Delegation limit reached; fix remaining issues yourself."})
        new_tasks, notes = validate_plan(
            action_obj.get("tasks"), bool(ctx.backend_required), ctx.application_name,
            max_tasks=4, id_prefix="F", existing=ctx.tasks, origin="integrator",
        )
        if not new_tasks:
            return json.dumps({"ok": False, "error": "No valid tasks to delegate (need title, role, scope, description)."})
        with self._lock:
            ctx.integrator_delegations += 1
            ctx.tasks.extend(new_tasks)
        ids = {t["id"] for t in new_tasks}
        self._log("Integrator", f"delegating {len(ids)} task(s) to new parallel specialists: {sorted(ids)}")
        self._run_build(only_ids=ids)
        summary = [
            {"id": t["id"], "status": t["status"], "files": (t.get("result") or {}).get("files_created", []),
             "notes": _short((t.get("result") or {}).get("notes", ""), 300)}
            for t in new_tasks
        ]
        return json.dumps({"ok": True, "delegated_results": summary, "plan_notes": notes})

    # ==================================================================== human steering
    def _poll_control_file(self) -> None:
        ctx = self.context
        if ctx is None or self.console is None:
            return
        path = self.store.control_path(ctx.run_id)
        try:
            if not path.is_file() or path.stat().st_size <= self._control_offset:
                return
            with open(path, "r", encoding="utf-8") as fh:
                fh.seek(self._control_offset)
                data = fh.read()
                self._control_offset = fh.tell()
        except OSError:
            return
        for line in data.splitlines():
            if line.strip():
                self.console.handle_line(line.strip(), source="control-file")

    def _apply_events(self) -> None:
        self._poll_control_file()
        for event in self.controller.drain_events():
            try:
                if event.kind == "req":
                    self.apply_requirement_update(event.text)
                elif event.kind == "assign":
                    self.assign(event.target, event.text)
                elif event.kind == "restart":
                    self.restart(event.target)
                elif event.kind == "spawn":
                    self.spawn(event.target, event.text, event.data.get("scope"))
            except (RunStopped, KeyboardInterrupt):
                raise
            except OllamaCancelledError:
                raise RunStopped("Run stopped by user.")
            except Exception as exc:  # noqa: BLE001 - steering must never crash the run
                self._log("Orchestrator", f"could not apply /{event.kind}: {exc}")

    def _record_human(self, kind: str, target: str, text: str) -> None:
        ctx = self.context
        if ctx is None or self.tracker is None:
            return
        with self._lock:
            ctx.human_instructions.append({"kind": kind, "target": target, "text": text, "phase": ctx.phase.value, "at": time.time()})
        self.tracker.record_event("user", f"human_{kind}", "ok", f"{target}: {_short(text, 300)}")

    def apply_requirement_update(self, change: str) -> None:
        """IncepteoAI revises the spec, the Planner adds/reopens tasks; the flow continues."""
        ctx = self.context
        assert ctx is not None and self.tracker is not None
        change = change.strip()
        if not change:
            return
        self._record_human("requirement_update", INCEPTEO_NAME, change)
        with self._lock:
            ctx.requirement_updates.append({"text": change, "phase": ctx.phase.value, "applied": False})
        if ctx.phase in {P.USER_PROMPT, P.INCEPTION} or not ctx.requirements_spec.strip():
            self._log(INCEPTEO_NAME, "requirement noted; it will be part of the specification")
            return
        self._log(INCEPTEO_NAME, f"updating the specification: {_short(change, 160)}")
        try:
            new_spec = self.incepteo.revise_spec(
                ctx.requirements_spec, change, should_stop=lambda: self.controller.stopped
            )
        except OllamaCancelledError:
            raise
        except OllamaError as exc:
            self._log(INCEPTEO_NAME, f"spec revision via LLM failed ({_short(exc, 100)}); recording the change directly")
            new_spec = append_requirement_update(ctx.requirements_spec, change)
        app_name = ctx.application_name
        self._set_spec(new_spec)
        ctx.application_name = app_name  # never move the project mid-run
        with self._lock:
            ctx.requirement_updates[-1]["applied"] = True
        if ctx.phase == P.PLANNING or not ctx.tasks:
            return  # planning (re)runs with the new spec
        added, reopened = self._plan_delta(change)
        self.controller.post_instruction(
            "*",
            f"REQUIREMENTS UPDATED by the user: {change}. Adjust your remaining work if it is "
            "affected; do not redo unaffected work.",
        )
        self._log(INCEPTEO_NAME, f"change applied -> {len(added)} new agent task(s), {len(reopened)} reopened; flow continues")
        if ctx.phase in {P.INTEGRATION, P.COMPLETED}:
            self._jump = P.BUILD

    def _plan_delta(self, change: str) -> tuple[list[str], list[str]]:
        ctx = self.context
        assert ctx is not None
        current = [
            {"id": t["id"], "title": t["title"], "role": t["role"], "scope": t["scope"], "status": t["status"]}
            for t in ctx.tasks
        ]
        msg = (
            f"REQUIREMENT CHANGE:\n{change}\n\nCURRENT TASKS:\n{json.dumps(current)}\n\n"
            f"UPDATED SPECIFICATION:\n{_short(ctx.requirements_spec, 10000)}"
        )
        new_tasks: list[dict[str, Any]] = []
        reopened: list[str] = []
        try:
            raw = self._llm_json("planner", PLANNER_DELTA_PROMPT, [{"role": "user", "content": msg}], agent_type="planner", schema=DELTA_SCHEMA)
            parsed = extract_json_object(raw)
            new_tasks, _ = validate_plan(
                parsed.get("new_tasks", []), bool(ctx.backend_required), ctx.application_name,
                max_tasks=6, id_prefix="U", existing=ctx.tasks, origin="requirement_update",
            )
            for item in parsed.get("reopen", []) or []:
                if isinstance(item, dict) and ctx.task(str(item.get("id"))):
                    self.assign(str(item["id"]), str(item.get("instruction") or change), record=False)
                    reopened.append(str(item["id"]))
        except (ValueError, OllamaError) as exc:
            if isinstance(exc, OllamaCancelledError):
                raise
            self._log("Planner", f"delta planning failed ({_short(exc, 100)}); spawning one update agent")
        if not new_tasks and not reopened:
            new_tasks, _ = validate_plan(
                [{"title": f"Apply requirement update: {_short(change, 60)}", "role": "fullstack",
                  "scope": ["frontend/", "backend/", "database/", "tests/"] if ctx.backend_required else ["frontend/", "tests/"],
                  "description": f"Implement this requirement change across the codebase: {change}. Read the relevant files first and change only what is needed."}],
                bool(ctx.backend_required), ctx.application_name, max_tasks=1, id_prefix="U",
                existing=ctx.tasks, origin="requirement_update",
            )
        with self._lock:
            ctx.tasks.extend(new_tasks)
        for t in new_tasks:
            self._log("Planner", f"+ {t['id']} [{t['role']}] {t['title']} (deps: {t['depends_on'] or 'none'})")
        self._checkpoint(force=True)
        return [t["id"] for t in new_tasks], reopened

    def _match_tasks(self, target: str) -> list[dict[str, Any]]:
        ctx = self.context
        assert ctx is not None
        t = target.strip().lower()
        exact = [x for x in ctx.tasks if x["id"].lower() == t]
        if exact:
            return exact
        return [x for x in ctx.tasks if x["role"].lower() == t] or [
            x for x in ctx.tasks if t and t in x["role"].lower()
        ]

    def assign(self, target: str, text: str, record: bool = True) -> None:
        """Send an instruction straight to an agent; reopens finished work or spawns an agent."""
        ctx = self.context
        assert ctx is not None
        key = target.strip().lower()
        if record:
            self._record_human("assign", target, text)
        if key in {"incepteo", "incepteoai", "ba", "requirements"}:
            self.apply_requirement_update(text)
            return
        if key in {"integrator", "qa", "delivery"}:
            self.controller.post_instruction("integrator", text)
            self._log("Orchestrator", "instruction queued for the Integrator")
            if ctx.phase == P.COMPLETED:
                self._jump = P.INTEGRATION
            return
        if key in {"*", "all", "team"}:
            self.controller.post_instruction("*", text)
            self._log("Orchestrator", "instruction broadcast to every active agent")
            return
        matches = self._match_tasks(key)
        if not matches:
            self.spawn(key, text)
            return
        for task in matches:
            if task["status"] == "running":
                self.controller.post_instruction(task["id"], text)
                self._log(f"{task['id']}:{task['role']}", "instruction delivered to the running agent")
            elif task["status"] == "pending":
                with self._lock:
                    if task["messages"]:
                        task["messages"].append({"role": "user", "content": f"HUMAN INSTRUCTION (highest priority): {text}"})
                    else:
                        task["description"] += f"\n\nHUMAN INSTRUCTION (highest priority): {text}"
                self._log(f"{task['id']}:{task['role']}", "instruction attached to the queued task")
            else:
                with self._lock:
                    task["status"] = "pending"
                    task["attempts"] = 0
                    task.pop("integrated", None)
                    if task["messages"]:
                        task["messages"].append({"role": "user", "content": f"HUMAN INSTRUCTION (highest priority): {text}\nYour task is reopened. Apply this change, then complete again."})
                    else:
                        task["description"] += f"\n\nHUMAN INSTRUCTION (highest priority): {text}"
                    task.setdefault("ledger", {})["fix_allowed"] = True
                self._log(f"{task['id']}:{task['role']}", "reopened with the new instruction")
                if ctx.phase in {P.INTEGRATION, P.COMPLETED}:
                    self._jump = P.BUILD
        self._checkpoint(force=True)

    def spawn(self, role: str, text: str, scope: list[str] | None = None) -> str:
        """Dynamically spin up an additional specialist agent."""
        ctx = self.context
        assert ctx is not None
        self._record_human("spawn", role, text)
        raw_scope = scope or (["frontend/", "backend/", "database/", "tests/", "docs/", "scripts/"])
        tasks, _ = validate_plan(
            [{"title": _short(text, 70), "role": role or "fullstack", "scope": raw_scope, "description": text}],
            bool(ctx.backend_required), ctx.application_name, max_tasks=1, id_prefix="H",
            existing=ctx.tasks, origin="human",
        )
        if not tasks:
            return ""
        with self._lock:
            ctx.tasks.extend(tasks)
        task = tasks[0]
        self._log("Orchestrator", f"spawned new agent {task['id']} [{task['role']}] (deps: {task['depends_on'] or 'none'})")
        if ctx.phase in {P.INTEGRATION, P.COMPLETED}:
            self._jump = P.BUILD
        self._checkpoint(force=True)
        return task["id"]

    def restart(self, target: str) -> None:
        """Restart a task (and re-verify its dependents) or a whole phase from its checkpoint."""
        ctx = self.context
        assert ctx is not None
        key = target.strip().lower()
        self._record_human("restart", target, "")
        phase_map = {
            "inception": P.INCEPTION, "incepteo": P.INCEPTION, "incepteoai": P.INCEPTION, "spec": P.INCEPTION,
            "planning": P.PLANNING, "plan": P.PLANNING, "planner": P.PLANNING,
            "build": P.BUILD, "integration": P.INTEGRATION, "integrator": P.INTEGRATION, "qa": P.INTEGRATION,
        }
        if key in phase_map:
            phase = phase_map[key]
            for tid in list(self._running_ids):
                self.controller.cancel(tid)
            with self._lock:
                if phase == P.INCEPTION:
                    if ctx.requirements_spec:
                        ctx.spec_history.append(ctx.requirements_spec)
                    ctx.requirements_spec = ""
                    for update in ctx.requirement_updates:
                        update["applied"] = False  # fold every update into the new spec
                if phase == P.BUILD:
                    for task in ctx.tasks:
                        task["restart_requested"] = task["status"] == "running"
                        if task["status"] != "running":
                            self._reset_task(task, fresh=True)
                if phase == P.INTEGRATION:
                    ctx.integrator_messages = []
                    ctx.integrator_ledger = {}
            self._jump = phase
            self._log("Orchestrator", f"restarting from the {phase.value} checkpoint")
            return
        matches = self._match_tasks(key)
        if not matches:
            self._log("Orchestrator", f"unknown restart target '{target}' (use a task id, role, or phase)")
            return
        for task in matches:
            with self._lock:
                if task["status"] == "running":
                    task["restart_requested"] = True
                    self.controller.cancel(task["id"])
                else:
                    self._reset_task(task, fresh=True)
                for dep_id in dependents_of(ctx.tasks, task["id"]):
                    dep = ctx.task(dep_id)
                    if dep and dep["status"] in TERMINAL_TASK_STATES:
                        dep["status"] = "pending"
                        dep["attempts"] = 0
                        if dep["messages"]:
                            dep["messages"].append({"role": "user", "content": f"Upstream task {task['id']} was rebuilt. Re-verify your files against it, fix anything affected, then complete."})
                        dep.setdefault("ledger", {})["fix_allowed"] = True
            self._log(f"{task['id']}:{task['role']}", "restart requested (dependents will re-verify)")
        if ctx.phase in {P.INTEGRATION, P.COMPLETED}:
            self._jump = P.BUILD
        self._checkpoint(force=True)

    # ==================================================================== status
    def status_text(self) -> str:
        ctx = self.context
        if ctx is None:
            return "No active run."
        state = "PAUSED" if self.controller.paused else ("STOPPING" if self.controller.stopped else "RUNNING")
        lines = [
            f"Run {ctx.run_id} | app={ctx.application_name or '?'} | phase={ctx.phase.value} | {state}"
            + (f" ({self.controller.pause_reason})" if self.controller.paused else "")
        ]
        for t in ctx.tasks:
            ledger = t.get("ledger") or {}
            lines.append(
                f"  {t['id']:<4} {t['status']:<9} [{t['role']}|{t.get('tier', 'standard')}] {_short(t['title'], 60)}"
                f"  files={len(ledger.get('files', {}))} steps={ledger.get('step', 0)}"
                + (f" model={t['model']}" if t.get("model") else "")
            )
        if ctx.phase == P.INTEGRATION:
            lines.append(f"  Integrator steps={ctx.integrator_ledger.get('step', 0)}")
        if ctx.blackboard:
            lines.append(f"  Latest team note: {ctx.blackboard[-1]['from']}: {_short(ctx.blackboard[-1]['message'], 120)}")
        return "\n".join(lines)
