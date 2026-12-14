"""Observability, execution logging, and resumable workflow state persistence."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


DEFAULT_RUNS_DIR = Path("data") / "runs"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class WorkflowPhase(str, Enum):
    """Authorized phases of the three-agent software development workflow."""

    USER_PROMPT = "USER_PROMPT"
    AGENT_01_REQUIREMENTS = "AGENT_01_REQUIREMENTS"
    AGENT_01_CLARIFICATION = "AGENT_01_CLARIFICATION"
    REQUIREMENTS_SPEC = "REQUIREMENTS_SPEC"
    AGENT_02_PLANNING = "AGENT_02_PLANNING"
    DEVELOPMENT_BLUEPRINT = "DEVELOPMENT_BLUEPRINT"
    USER_APPROVAL_GATE = "USER_APPROVAL_GATE"
    AGENT_02_REVISES_PLAN = "AGENT_02_REVISES_PLAN"
    STAGE_2_PARALLEL_BUILD = "STAGE_2_PARALLEL_BUILD"
    AGENT_03_DEVELOPMENT = "AGENT_03_DEVELOPMENT"
    FINAL_VALIDATION = "FINAL_VALIDATION"
    PROJECT_STORAGE = "PROJECT_STORAGE"
    FINAL_DELIVERY_REPORT = "FINAL_DELIVERY_REPORT"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class ProjectContext:
    """Shared context preserved across agents and resumable checkpoints."""

    run_id: str
    model: str
    user_prompt: str
    phase: WorkflowPhase = WorkflowPhase.USER_PROMPT
    clarifications: list[dict[str, str]] = field(default_factory=list)
    requirements_spec: str = ""
    backend_required: bool | None = None
    development_blueprint: str = ""
    blueprint_revisions: list[str] = field(default_factory=list)
    blueprint_approved: bool = False
    application_name: str = ""
    project_path: str = ""
    agent_02a_messages: list[dict[str, str]] = field(default_factory=list)
    agent_02b_messages: list[dict[str, str]] = field(default_factory=list)
    worker_results: dict[str, Any] = field(default_factory=dict)
    agent_03_messages: list[dict[str, str]] = field(default_factory=list)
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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectContext":
        copied = dict(data)
        copied["phase"] = WorkflowPhase(copied["phase"])
        return cls(**copied)


class RunStore:
    """Persists and loads ProjectContext checkpoints in JSON files (thread-safe)."""

    def __init__(self, runs_dir: Path = DEFAULT_RUNS_DIR) -> None:
        self.runs_dir = Path(runs_dir)
        self._lock = threading.RLock()

    def path_for(self, run_id: str) -> Path:
        safe_id = Path(run_id).name
        return self.runs_dir / f"{safe_id}.json"

    def save(self, context: ProjectContext) -> Path:
        with self._lock:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            context.updated_at = utc_now_iso()
            target = self.path_for(context.run_id)
            tmp = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.tmp")
            payload = json.dumps(context.to_dict(), indent=2, ensure_ascii=False)
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(target)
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
                        "phase": str(raw.get("phase", "")),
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

