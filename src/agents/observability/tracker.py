"""Observability, execution logging, and resumable workflow state persistence."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# Anchored to the project folder (not the current directory) so runs are always found.
PROJECT_HOME = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_DIR = PROJECT_HOME / "data" / "runs"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class WorkflowPhase(str, Enum):
    """Phases of the continuous, autonomous multi-agent delivery workflow.

    There is no approval gate: INCEPTION -> PLANNING -> BUILD -> INTEGRATION -> COMPLETED
    runs end-to-end. Humans steer the run without blocking it (pause/stop/inject/assign),
    and STOPPED is a resumable checkpoint rather than a failure.
    """

    USER_PROMPT = "USER_PROMPT"
    INCEPTION = "INCEPTION"
    PLANNING = "PLANNING"
    BUILD = "BUILD"
    INTEGRATION = "INTEGRATION"
    COMPLETED = "COMPLETED"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


# Phases written by the previous fixed 3-agent pipeline, mapped onto the new flow so old
# checkpoints under data/runs/ can still be resumed.
LEGACY_PHASE_MAP: dict[str, WorkflowPhase] = {
    "AGENT_01_REQUIREMENTS": WorkflowPhase.INCEPTION,
    "AGENT_01_CLARIFICATION": WorkflowPhase.INCEPTION,
    "REQUIREMENTS_SPEC": WorkflowPhase.PLANNING,
    "AGENT_02_PLANNING": WorkflowPhase.PLANNING,
    "DEVELOPMENT_BLUEPRINT": WorkflowPhase.PLANNING,
    "USER_APPROVAL_GATE": WorkflowPhase.PLANNING,
    "AGENT_02_REVISES_PLAN": WorkflowPhase.PLANNING,
    "STAGE_2_PARALLEL_BUILD": WorkflowPhase.PLANNING,
    "AGENT_03_DEVELOPMENT": WorkflowPhase.INTEGRATION,
    "FINAL_VALIDATION": WorkflowPhase.INTEGRATION,
    "PROJECT_STORAGE": WorkflowPhase.INTEGRATION,
    "FINAL_DELIVERY_REPORT": WorkflowPhase.INTEGRATION,
}

TERMINAL_TASK_STATES = {"done", "partial", "failed", "cancelled"}


def parse_phase(value: str) -> WorkflowPhase:
    try:
        return WorkflowPhase(value)
    except ValueError:
        return LEGACY_PHASE_MAP.get(str(value), WorkflowPhase.INCEPTION)


@dataclass
class ProjectContext:
    """Shared context preserved across agents and resumable checkpoints."""

    run_id: str
    model: str
    user_prompt: str
    phase: WorkflowPhase = WorkflowPhase.USER_PROMPT
    # IncepteoAI (entry / business-analyst agent)
    chat_history: list[dict[str, str]] = field(default_factory=list)
    requirements_spec: str = ""
    spec_history: list[str] = field(default_factory=list)
    requirement_updates: list[dict[str, Any]] = field(default_factory=list)
    backend_required: bool | None = None
    application_name: str = ""
    project_path: str = ""
    # Dynamic task graph (planner output + runtime state of every spawned agent)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    plan_version: int = 0
    blackboard: list[dict[str, Any]] = field(default_factory=list)
    scaffold: dict[str, Any] = field(default_factory=dict)
    frontend_report: dict[str, Any] = field(default_factory=dict)
    # Integrator (QA, integration and live delivery)
    integrator_messages: list[dict[str, str]] = field(default_factory=list)
    integrator_ledger: dict[str, Any] = field(default_factory=dict)
    integrator_delegations: int = 0
    # Human-in-the-loop audit trail and checkpoint information
    human_instructions: list[dict[str, Any]] = field(default_factory=list)
    stopped_from: str = ""
    completed_tasks: list[str] = field(default_factory=list)
    pending_tasks: list[str] = field(default_factory=list)
    failed_tasks: list[str] = field(default_factory=list)
    test_results: list[dict[str, Any]] = field(default_factory=list)
    known_bugs: list[str] = field(default_factory=list)
    technical_blockers: list[str] = field(default_factory=list)
    execution_history: list[dict[str, Any]] = field(default_factory=list)
    final_report: dict[str, Any] | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def new(cls, model: str, user_prompt: str) -> "ProjectContext":
        short_id = uuid.uuid4().hex[:8]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return cls(
            run_id=f"{stamp}-{short_id}",
            model=model,
            user_prompt=user_prompt,
        )

    def task(self, task_id: str) -> dict[str, Any] | None:
        for item in self.tasks:
            if item.get("id") == task_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectContext":
        copied = dict(data)
        legacy_phase = str(copied.get("phase", "USER_PROMPT"))
        copied["phase"] = parse_phase(legacy_phase)
        # Migrate old 3-agent checkpoints.
        if not copied.get("requirements_spec") and copied.get("development_blueprint"):
            copied["requirements_spec"] = copied["development_blueprint"]
        if not copied.get("integrator_messages") and copied.get("agent_03_messages"):
            copied["integrator_messages"] = copied["agent_03_messages"]
        if copied["phase"] == WorkflowPhase.FAILED:
            copied.setdefault("stopped_from", "")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in copied.items() if k in known})


class RunStore:
    """Persists and loads ProjectContext checkpoints in JSON files (thread-safe)."""

    CONTROL_SUFFIX = ".control"

    def __init__(self, runs_dir: Path = DEFAULT_RUNS_DIR) -> None:
        self.runs_dir = Path(runs_dir)
        self._lock = threading.RLock()

    def path_for(self, run_id: str) -> Path:
        safe_id = Path(run_id).name
        return self.runs_dir / f"{safe_id}.json"

    def control_path(self, run_id: str) -> Path:
        """Append-only command file other terminals can write to steer a live run."""
        return self.runs_dir / f"{Path(run_id).name}{self.CONTROL_SUFFIX}"

    def append_control(self, run_id: str, line: str) -> Path:
        with self._lock:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            path = self.control_path(run_id)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line.replace("\n", " ").strip() + "\n")
            return path

    def save(self, context: ProjectContext) -> Path:
        with self._lock:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            context.updated_at = utc_now_iso()
            target = self.path_for(context.run_id)
            tmp = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp")
            payload = json.dumps(context.to_dict(), indent=2, ensure_ascii=False, default=str)
            tmp.write_text(payload, encoding="utf-8")
            for attempt in range(5):
                try:
                    tmp.replace(target)
                    break
                except PermissionError:
                    # Windows: target briefly locked by an editor/antivirus -> retry quickly.
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
            return target

    def load(self, run_id: str) -> ProjectContext:
        target = self.path_for(run_id)
        if not target.is_file():
            raise FileNotFoundError(f"Saved workflow run not found: {run_id}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        return ProjectContext.from_dict(raw)

    def list_runs(self) -> list[dict[str, str]]:
        if not self.runs_dir.is_dir():
            return []
        summaries: list[dict[str, str]] = []
        for path in sorted(self.runs_dir.glob("*.json"), reverse=True):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    {
                        "run_id": str(raw.get("run_id", path.stem)),
                        "phase": parse_phase(str(raw.get("phase", ""))).value,
                        "model": str(raw.get("model", "")),
                        "application_name": str(raw.get("application_name", "")),
                        "updated_at": str(raw.get("updated_at", "")),
                    }
                )
            except Exception:
                continue
        return summaries


class ExecutionTracker:
    """Tracks agent execution events, tasks, tests, and checkpoints state."""

    def __init__(self, context: ProjectContext, store: RunStore) -> None:
        self.context = context
        self.store = store
        self._lock = threading.RLock()

    def record_event(
        self,
        agent: str,
        event: str,
        status: str = "ok",
        details: str = "",
    ) -> None:
        with self._lock:
            self.context.execution_history.append(
                {
                    "timestamp": utc_now_iso(),
                    "phase": self.context.phase.value,
                    "agent": agent,
                    "event": event,
                    "status": status,
                    "details": details,
                }
            )
            self.store.save(self.context)

    def transition(self, next_phase: WorkflowPhase, agent: str, reason: str = "") -> None:
        with self._lock:
            prev = self.context.phase
            self.context.phase = next_phase
            self.record_event(
                agent=agent,
                event=f"transition:{prev.value}->{next_phase.value}",
                status="ok",
                details=reason,
            )

    def add_completed_task(self, task: str) -> None:
        with self._lock:
            if task in self.context.pending_tasks:
                self.context.pending_tasks.remove(task)
            if task and task not in self.context.completed_tasks:
                self.context.completed_tasks.append(task)
            self.store.save(self.context)

    def add_failed_task(self, task: str, reason: str = "") -> None:
        with self._lock:
            if task and task not in self.context.failed_tasks:
                self.context.failed_tasks.append(task)
            if reason and reason not in self.context.known_bugs:
                self.context.known_bugs.append(reason)
            self.store.save(self.context)

    def record_test_result(self, command: str, exit_code: int, output: str) -> None:
        with self._lock:
            self.context.test_results.append(
                {
                    "timestamp": utc_now_iso(),
                    "command": command,
                    "exit_code": exit_code,
                    "passed": exit_code == 0,
                    "output": output[-2000:],
                }
            )
            self.store.save(self.context)

    def record_blocker(self, blocker: str) -> None:
        with self._lock:
            if blocker and blocker not in self.context.technical_blockers:
                self.context.technical_blockers.append(blocker)
            self.store.save(self.context)

