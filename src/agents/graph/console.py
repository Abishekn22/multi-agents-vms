"""Interactive control console: chat with IncepteoAI and steer a live run without blocking it."""

from __future__ import annotations

import queue
import sys
import threading
from typing import TYPE_CHECKING, Callable, TextIO

from src.agents.graph.control import ControlEvent
from src.agents.graph.incepteo import INCEPTEO_NAME

if TYPE_CHECKING:  # pragma: no cover
    from src.agents.graph.orchestrator import MultiAgentOrchestrator


LIVE_HELP = f"""Live controls (type any time - the team keeps working):
  <plain text>               Chat with {INCEPTEO_NAME}; requirement changes are applied live
  /status, /tasks            Show phase and every agent's progress
  /pause [reason]            Pause all agents at their next step (nothing is lost)
  /resume                    Resume after a pause
  /stop                      Stop and checkpoint (continue later with --resume <run_id>)
  /req <change>              Update requirements -> {INCEPTEO_NAME} revises spec, Planner adds/reopens tasks
  /assign <target> <text>    Send an instruction to an agent: task id (T3), role (backend-api),
                             'integrator', or 'all'. Finished tasks reopen; unknown roles spawn a new agent
  /spawn <role> <text>       Spin up an extra specialist agent for <text>
  /restart <target>          Restart a task id/role (dependents re-verify) or a phase:
                             inception | planning | build | integration
  /models                    Show which model each agent type / tier / role uses
  /metrics                   Show per-agent time, tokens and tokens/s so far
  /reload                    Re-read .env now (also automatic when the file changes)
  /help                      Show this help"""


class LineReader:
    """Reads stdin on a daemon thread so the console never blocks the orchestrator."""

    def __init__(self, input_fn: Callable[[str], str] = input) -> None:
        self.input_fn = input_fn
        self.lines: "queue.Queue[str | None]" = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> "LineReader":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="stdin-reader", daemon=True)
            self._thread.start()
        return self

    def _loop(self) -> None:
        while True:
            try:
                line = self.input_fn("")
            except (EOFError, KeyboardInterrupt, OSError):
                self.lines.put(None)
                return
            self.lines.put(line)

    def get(self, timeout: float | None = None) -> str | None:
        """Next line; None on EOF. Raises queue.Empty on timeout."""
        return self.lines.get(timeout=timeout)


class ControlConsole:
    """Turns human lines into controller actions/events. Safe to call from any thread."""

    def __init__(self, orchestrator: "MultiAgentOrchestrator", out: TextIO = sys.stdout) -> None:
        self.orch = orchestrator
        self.out = out
        orchestrator.console = self

    def _say(self, text: str) -> None:
        self.orch._write_out(text.rstrip() + "\n")

    def handle_line(self, line: str, source: str = "console") -> None:
        text = (line or "").strip()
        if not text:
            return
        ctrl = self.orch.controller
        if not text.startswith("/"):
            self._chat(text)
            return
        parts = text.split(maxsplit=2)
        cmd = parts[0].lower()
        arg1 = parts[1] if len(parts) > 1 else ""
        rest = text.split(maxsplit=1)[1] if len(parts) > 1 else ""
        if cmd in {"/help", "/?"}:
            self._say(LIVE_HELP)
        elif cmd in {"/status", "/tasks"}:
            self._say(self.orch.status_text())
        elif cmd == "/models":
            self.orch.settings.reload_if_changed()
            self._say(self.orch.router.describe())
        elif cmd == "/metrics":
            self._say(self.orch.metrics.format_summary() if self.orch.metrics else "Metrics are off (METRICS=false) or no run yet.")
        elif cmd == "/reload":
            self.orch.settings.reload_if_changed(force=True)
            self.orch._configure_incepteo()
            self._say("[Config] .env reloaded; new values apply to agents started from now on.\n" + self.orch.router.describe())
        elif cmd == "/pause":
            ctrl.pause(rest)
            self._say("[Control] Pausing: agents halt at their next step. /resume to continue, "
                      "/req or /assign to change course first.")
        elif cmd in {"/resume", "/continue"}:
            ctrl.resume()
            self._say("[Control] Resumed.")
        elif cmd in {"/stop", "/quit", "/exit"}:
            ctrl.stop()
            self._say("[Control] Stopping: finishing in-flight steps and checkpointing...")
        elif cmd in {"/req", "/requirement", "/update"}:
            if not rest:
                self._say("Usage: /req <requirement change>")
            else:
                ctrl.submit(ControlEvent("req", text=rest))
                self._say(f"[Control] Requirement update queued for {INCEPTEO_NAME} (flow continues).")
        elif cmd in {"/assign", "/tell", "/ask"}:
            if len(parts) < 3:
                self._say("Usage: /assign <task-id|role|integrator|all> <instruction>")
            else:
                ctrl.submit(ControlEvent("assign", target=arg1, text=parts[2]))
                self._say(f"[Control] Instruction for '{arg1}' queued.")
        elif cmd == "/spawn":
            if len(parts) < 3:
                self._say("Usage: /spawn <role> <what the new agent should build>")
            else:
                ctrl.submit(ControlEvent("spawn", target=arg1, text=parts[2]))
                self._say(f"[Control] New '{arg1}' agent requested.")
        elif cmd == "/restart":
            if not arg1:
                self._say("Usage: /restart <task-id|role|inception|planning|build|integration>")
            else:
                ctrl.submit(ControlEvent("restart", target=arg1))
                self._say(f"[Control] Restart of '{arg1}' queued.")
        else:
            self._say(f"Unknown command {cmd}. Type /help.")

    def _chat(self, text: str) -> None:
        """Talk to IncepteoAI while the team works; detected requirement changes go live."""
        orch = self.orch
        ctx = orch.context
        history = ctx.chat_history if ctx is not None else []
        try:
            reply, update, _ = orch.incepteo.chat(
                history,
                text,
                live_status=orch.status_text(),
                spec=ctx.requirements_spec if ctx is not None else "",
            )
        except Exception as exc:  # noqa: BLE001
            self._say(f"[{INCEPTEO_NAME}] (unavailable: {exc})")
            return
        self._say(f"\n{INCEPTEO_NAME}: {reply}\n")
        if update:
            orch.controller.submit(ControlEvent("req", text=update))
            self._say(f"[Control] {INCEPTEO_NAME} detected a requirement change -> applying live: {update}")


class ConsoleDispatcher:
    """Feeds lines from a LineReader into a ControlConsole while a run is active."""

    def __init__(self, reader: LineReader, console: ControlConsole) -> None:
        self.reader = reader
        self.console = console
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.eof = False

    def start(self) -> "ConsoleDispatcher":
        self._thread = threading.Thread(target=self._loop, name="console-dispatch", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._done.is_set():
            try:
                line = self.reader.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                self.eof = True
                return
            try:
                self.console.handle_line(line)
            except Exception as exc:  # noqa: BLE001
                self.console._say(f"[Control] error: {exc}")

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
