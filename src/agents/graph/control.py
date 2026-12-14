"""Non-blocking human-in-the-loop control for a running multi-agent delivery.

The orchestrator and every agent thread consult a shared ``RunController``:

* ``checkpoint(agent_id)`` is called before every agent step. It blocks while the run is
  paused, and raises ``RunStopped`` / ``TaskCancelled`` when the human stops the run or
  restarts that particular task.
* ``should_abort(agent_id)`` is polled while an LLM response is streaming, so stop/cancel
  takes effect mid-generation.
* Human messages are queued as *events* (requirement update, assign, restart, spawn) that
  the orchestrator applies between scheduling ticks, or as *instructions* that are delivered
  straight into a specific running agent's next turn. Nothing waits for the human.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any


class RunStopped(Exception):
    """Raised inside agents when the human stops the run (state is checkpointed)."""


class TaskCancelled(Exception):
    """Raised inside one agent when the human restarts/cancels its task."""


@dataclass
class ControlEvent:
    """A human command the orchestrator must apply (kind: req|assign|restart|spawn)."""

    kind: str
    target: str = ""
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class RunController:
    """Thread-safe pause/resume/stop flags, instruction mailboxes and an event queue."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._running = threading.Event()
        self._running.set()
        self._stopped = threading.Event()
        self._cancelled: set[str] = set()
        self._events: deque[ControlEvent] = deque()
        self._direct: dict[str, list[str]] = {}
        self._broadcast: list[str] = []
        self._broadcast_seen: dict[str, int] = {}
        self.pause_reason = ""

    # ----- pause / resume / stop -------------------------------------------------
    def pause(self, reason: str = "") -> None:
        self.pause_reason = reason or "paused by user"
        self._running.clear()

    def resume(self) -> None:
        self.pause_reason = ""
        self._running.set()

    def stop(self) -> None:
        self._stopped.set()
        self._running.set()  # wake paused agents so they can exit cleanly

    def reset(self) -> None:
        """Re-arm the controller after a stopped run is resumed."""
        with self._lock:
            self._stopped.clear()
            self._running.set()
            self._cancelled.clear()
            self.pause_reason = ""

    @property
    def paused(self) -> bool:
        return not self._running.is_set() and not self._stopped.is_set()

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()

    # ----- per-task cancellation (restart from checkpoint) ------------------------
    def cancel(self, agent_id: str) -> None:
        with self._lock:
            self._cancelled.add(agent_id)

    def clear_cancel(self, agent_id: str) -> None:
        with self._lock:
            self._cancelled.discard(agent_id)

    def is_cancelled(self, agent_id: str) -> bool:
        with self._lock:
            return agent_id in self._cancelled

    def should_abort(self, agent_id: str = "") -> bool:
        return self.stopped or (bool(agent_id) and self.is_cancelled(agent_id))

    def checkpoint(self, agent_id: str = "") -> None:
        """Called by agents between steps: wait while paused, exit if stopped/cancelled."""
        while not self._running.wait(timeout=0.2):
            if self._stopped.is_set():
                break
            if agent_id and self.is_cancelled(agent_id):
                break
        if self._stopped.is_set():
            raise RunStopped("Run stopped by user.")
        if agent_id and self.is_cancelled(agent_id):
            raise TaskCancelled(f"{agent_id} cancelled by user.")

    # ----- instructions delivered straight into agents ------------------------------
    def post_instruction(self, target: str, text: str) -> None:
        """Queue a message for an agent id/role, or '*' for every agent."""
        with self._lock:
            if target in {"*", "all"}:
                self._broadcast.append(text)
            else:
                self._direct.setdefault(target.lower(), []).append(text)

    def take_instructions(self, agent_id: str, role: str = "") -> list[str]:
        with self._lock:
            out: list[str] = []
            for key in {agent_id.lower(), role.lower()} - {""}:
                out.extend(self._direct.pop(key, []))
            seen = self._broadcast_seen.get(agent_id, 0)
            if seen < len(self._broadcast):
                out.extend(self._broadcast[seen:])
                self._broadcast_seen[agent_id] = len(self._broadcast)
            return out

    def mark_broadcast_seen(self, agent_id: str) -> None:
        """A newly started agent should not receive broadcasts issued before it existed."""
        with self._lock:
            self._broadcast_seen[agent_id] = len(self._broadcast)

    def pending_direct_targets(self) -> list[str]:
        with self._lock:
            return [k for k, v in self._direct.items() if v]

    def pop_direct(self, target: str) -> list[str]:
        with self._lock:
            return self._direct.pop(target.lower(), [])

    # ----- events for the orchestrator ---------------------------------------------
    def submit(self, event: ControlEvent) -> None:
        with self._lock:
            self._events.append(event)

    def drain_events(self) -> list[ControlEvent]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def has_events(self) -> bool:
        with self._lock:
            return bool(self._events)
