"""Tests for the continuous IncepteoAI-led pipeline, dynamic DAG scheduling, loop guards,
non-blocking human control, workspace isolation and checkpoint persistence."""

from __future__ import annotations

import io
import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable

from src.agents.config import Settings
from src.agents.graph.console import ControlConsole
from src.agents.graph.control import ControlEvent, RunController, RunStopped, TaskCancelled
from src.agents.graph.incepteo import (
    INCEPTEO_NAME,
    contains_forbidden_code,
    extract_application_name,
    extract_backend_required,
    is_build_intent,
    parse_chat_markers,
    strip_forbidden_code_blocks,
)
from src.agents.graph.orchestrator import (
    JsonCompletionTracker,
    MultiAgentOrchestrator,
    WorkflowViolationError,
    compute_waves,
    extract_json_action,
    validate_handoff,
    validate_transition,
)
from src.agents.graph.planning import dependents_of, fallback_plan, validate_plan
from src.agents.observability.tracker import ProjectContext, RunStore, WorkflowPhase
from src.agents.tools.workspace import (
    ProjectWorkspace,
    looks_like_server_command,
    prepare_project_directory,
    sanitize_app_name,
)

SPEC = (
    "BACKEND_REQUIRED: YES\nApplication Name: Task Flow\n\n## 1. Overview\nA task tracker for small "
    "teams with a REST API and a React frontend. " + "Details. " * 40
)

PLAN = {
    "tasks": [
        {"id": "T1", "title": "Backend API", "role": "backend-api", "scope": ["backend/"],
         "depends_on": [], "description": "Build the API", "deliverables": ["backend/app.py"]},
        {"id": "T2", "title": "Frontend UI", "role": "frontend-ui", "scope": ["frontend/"],
         "depends_on": [], "description": "Build the UI", "deliverables": ["frontend/index.html"]},
        {"id": "T3", "title": "Tests", "role": "tests", "scope": ["tests/"],
         "depends_on": ["T1", "T2"], "description": "Write tests", "deliverables": ["tests/test_app.py"]},
    ]
}


def j(obj: dict[str, Any]) -> str:
    return json.dumps(obj)


def write(path: str, content: str) -> str:
    return j({"action": "write_files", "files": [{"path": path, "content": content}], "summary": f"write {path}"})


def complete_task(notes: str = "") -> str:
    return j({"action": "complete_task", "files_created": [], "interfaces": "", "notes": notes})


def integrator_complete() -> str:
    return j({"action": "complete", "report": {"status": "RUNNING_LIVE", "live_frontend_url": "http://localhost:5173"}})


class ScriptedClient:
    """Fake Ollama client: routes each request to a per-agent script by its system prompt."""

    def __init__(self, scripts: dict[str, list[Any]] | None = None, delay: float = 0.0) -> None:
        self.scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self.delay = delay
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.hooks: dict[str, Callable[[], None]] = {}
        self.models: list[tuple[str, str]] = []
        self.kwargs: list[tuple[str, dict[str, Any]]] = []

    @staticmethod
    def agent_of(messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"] if len(messages) > 1 else ""
        if system.startswith("You are IncepteoAI, the entry agent and senior Business Analyst"):
            return "chat"
        if system.startswith("You are IncepteoAI, the entry agent:"):
            return "revise" if "REQUIREMENT CHANGE" in user else "spec"
        if system.startswith("You are the Delivery Planner. Requirements changed"):
            return "delta"
        if system.startswith("You are the Delivery Planner"):
            return "planner"
        if system.startswith("You are the INTEGRATOR"):
            return "integrator"
        match = re.search(r"engineer \(([A-Z]+\d+)\)", system)
        return match.group(1) if match else "unknown"

    def _next(self, agent: str) -> str:
        script = self.scripts.get(agent)
        if not script:
            defaults = {
                "spec": SPEC,
                "revise": SPEC + "\n- (UPDATED) dark mode",
                "planner": j(PLAN),
                "delta": j({"new_tasks": [], "reopen": []}),
                "chat": "Sounds good.",
                "integrator": integrator_complete(),
            }
            return defaults.get(agent, complete_task("default"))
        item = script.pop(0)
        return item() if callable(item) else item

    def chat_stream(self, model, messages, options=None, detect_repetition=True,
                    response_format=None, should_stop=None, max_output_chars=32000, **kwargs):
        agent = self.agent_of(messages)
        with self._lock:
            self.calls.append((agent, messages))
            self.models.append((agent, model))
            self.kwargs.append((agent, dict(kwargs, response_format=response_format, options=options)))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if agent in self.hooks:
                self.hooks.pop(agent)()
            if self.delay:
                end = time.time() + self.delay
                while time.time() < end:
                    if should_stop and should_stop():
                        from src.agents.llm.ollama_client import OllamaCancelledError
                        raise OllamaCancelledError("cancelled")
                    time.sleep(0.01)
            text = self._next(agent)
        finally:
            with self._lock:
                self.active -= 1
        # stream in a few chunks, then trailing whitespace a JSON-mode model might emit forever
        step = max(1, len(text) // 3)
        for i in range(0, len(text), step):
            yield text[i:i + step]
        if response_format:
            for _ in range(50):
                yield "\n "

    def calls_for(self, agent: str) -> list[list[dict[str, str]]]:
        return [m for a, m in self.calls if a == agent]


def no_input(prompt: str) -> str:
    raise AssertionError(f"The pipeline must never block on human input (asked: {prompt!r})")


class Harness:
    def __init__(self, client: ScriptedClient, **kwargs: Any) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.out = io.StringIO()
        self.controller = kwargs.pop("controller", None) or RunController()
        self.orch = MultiAgentOrchestrator(
            client=client,  # type: ignore[arg-type]
            model="fake-model",
            runs_dir=root / "runs",
            projects_root=root / "Projects",
            input_fn=no_input,
            out=self.out,
            controller=self.controller,
            # These tests cover loops, control and scheduling; the frontend gate has its own tests.
            settings=kwargs.pop("settings", None) or Settings(env_file=None, environ={"FRONTEND_CHECKS": "false"}),
            **kwargs,
        )

    def close(self) -> None:
        self.tmp.cleanup()


class TestContinuousPipeline(unittest.TestCase):
    def test_end_to_end_without_approval_gate_runs_parallel_then_linear(self) -> None:
        client = ScriptedClient(
            {
                "T1": [write("backend/app.py", "print('api')\n"), complete_task("api on :8000")],
                "T2": [write("frontend/index.html", "<h1>Task Flow</h1>\n"), complete_task()],
                "T3": [write("tests/test_app.py", "def test_ok():\n    assert True\n"), complete_task()],
                "integrator": [
                    write("README.md", "# Task Flow\n"),
                    j({"action": "run_command", "command": "python backend/app.py"}),
                    integrator_complete(),
                ],
            },
            delay=0.15,
        )
        h = Harness(client, max_parallel=4)
        try:
            ctx = h.orch.run_new("Build a task tracker")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertEqual(ctx.application_name, "Task_Flow")
            self.assertEqual({t["id"]: t["status"] for t in ctx.tasks}, {"T1": "done", "T2": "done", "T3": "done"})
            root = Path(ctx.project_path)
            for rel in ("backend/app.py", "frontend/index.html", "tests/test_app.py", "README.md"):
                self.assertTrue((root / rel).is_file(), rel)
            # T1 and T2 are independent -> ran concurrently; T3 waited for both.
            self.assertGreaterEqual(client.max_active, 2)
            order = [a for a, _ in client.calls if a in {"T1", "T2", "T3"}]
            self.assertGreater(order.index("T3"), max(i for i, a in enumerate(order) if a in {"T1", "T2"}) - 1)
            t3_brief = client.calls_for("T3")[0][1]["content"]
            self.assertIn("FINISHED DEPENDENCIES", t3_brief)
            self.assertIn("api on :8000", t3_brief)
            self.assertEqual(ctx.final_report["status"], "RUNNING_LIVE")
            self.assertIn("FINAL DELIVERY REPORT", h.out.getvalue())
            self.assertTrue(any(r["passed"] for r in ctx.test_results))
            # Persisted and reloadable.
            reloaded = h.orch.store.load(ctx.run_id)
            self.assertEqual(reloaded.phase, WorkflowPhase.COMPLETED)
            self.assertEqual(len(reloaded.tasks), 3)
        finally:
            h.close()

    def test_invalid_plan_falls_back_and_spec_code_is_stripped_without_regeneration(self) -> None:
        spec_with_code = SPEC + "\n```python\ndef hack():\n    pass\n```\n"
        client = ScriptedClient({"spec": [spec_with_code], "planner": ["not json", "{\"oops\": 1}"]})
        h = Harness(client)
        try:
            ctx = h.orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertNotIn("def hack", ctx.requirements_spec)
            self.assertEqual(len(client.calls_for("spec")), 1)  # no regeneration round-trips
            self.assertEqual([t["id"] for t in ctx.tasks], [t["id"] for t in fallback_plan(True)])
        finally:
            h.close()


class TestLoopGuards(unittest.TestCase):
    def test_rewrite_cycles_repeated_commands_and_bad_json_cannot_stall_the_run(self) -> None:
        same = write("frontend/index.html", "<p>v1</p>")
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [
                    {"id": "T1", "title": "UI", "role": "frontend-ui", "scope": ["frontend/"], "description": "ui"},
                    {"id": "T2", "title": "API", "role": "backend-api", "scope": ["backend/"], "description": "api"},
                ]})],
                # T1 is stuck: rewrites, re-runs the same command, re-writes again forever.
                "T1": [
                    same,
                    write("frontend/index.html", "<p>v2</p>"),
                    write("frontend/index.html", "<p>v3</p>"),
                    j({"action": "run_command", "command": "python -c \"print(1)\""}),
                    j({"action": "run_command", "command": "python -c \"print(1)\""}),
                ] + [write("frontend/index.html", f"<p>v{i}</p>") for i in range(4, 40)],
                # T2 only emits garbage.
                "T2": ["garbage", "{not json", "still not json"],
            }
        )
        h = Harness(client, max_build_steps=12)
        try:
            ctx = h.orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            t1, t2 = ctx.task("T1"), ctx.task("T2")
            self.assertEqual(t1["status"], "partial")
            self.assertEqual(t1["ledger"]["files"]["frontend/index.html"], 2)  # 3rd+ rewrite rejected
            self.assertLessEqual(len(client.calls_for("T1")), 12)
            feedback = " ".join(m["content"] for m in t1["messages"] if m["role"] == "user")
            self.assertIn("already written", feedback)
            self.assertIn("already ran this exact command", feedback)
            self.assertEqual(t2["status"], "failed")
            self.assertEqual(len(client.calls_for("T2")), 3)
            # The Integrator is told about the partial/failed work.
            brief = client.calls_for("integrator")[0][1]["content"]
            self.assertIn("PARTIAL", brief)
            self.assertIn("FAILED", brief)
            # Stored history is compacted: file contents are not kept.
            stored = json.dumps(t1["messages"])
            self.assertIn("contents written (omitted)", stored)
        finally:
            h.close()

    def test_scope_isolation_and_server_commands_blocked_for_build_agents(self) -> None:
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [{"id": "T1", "title": "UI", "role": "frontend-ui", "scope": ["frontend/"], "description": "ui"}]})],
                "T1": [
                    write("backend/evil.py", "x=1"),
                    j({"action": "run_command", "command": "npm run dev"}),
                    write("frontend/app.js", "console.log(1)"),
                    complete_task(),
                ],
            }
        )
        h = Harness(client)
        try:
            ctx = h.orch.run_new("app")
            root = Path(ctx.project_path)
            self.assertFalse((root / "backend/evil.py").exists())
            self.assertTrue((root / "frontend/app.js").exists())
            feedback = " ".join(m["content"] for m in ctx.task("T1")["messages"] if m["role"] == "user")
            self.assertIn("outside this agent", feedback)
            self.assertIn("not allowed for build agents", feedback)
        finally:
            h.close()

    def test_json_completion_tracker_stops_trailing_whitespace(self) -> None:
        tr = JsonCompletionTracker()
        self.assertFalse(tr.feed('{"action": "write_files", "files": [{"content": "a } b { \\" }'))
        self.assertTrue(tr.feed('"}]}\n\n\n   '))
        self.assertEqual(extract_json_action('```json\n{"files": [{"path": "a", "content": "b"}]}\n```')["action"], "write_files")


class TestHumanControl(unittest.TestCase):
    def test_pause_assign_requirement_update_while_running(self) -> None:
        controller = RunController()
        events: dict[str, Any] = {}

        def on_t1_first_call() -> None:
            controller.pause("checking")
            events["paused_at"] = time.time()

            def later() -> None:
                time.sleep(0.3)
                controller.post_instruction("T1", "Use port 9000")
                controller.submit(ControlEvent("req", text="Add CSV export"))
                time.sleep(0.6)  # the scheduler applies the change while agents are paused
                events["applied_while_paused"] = controller.paused
                controller.resume()

            threading.Thread(target=later, daemon=True).start()

        client = ScriptedClient(
            {
                "planner": [j({"tasks": [
                    {"id": "T1", "title": "API", "role": "backend-api", "scope": ["backend/"], "description": "api"},
                ]})],
                "T1": [write("backend/app.py", "a=1"), write("backend/config.py", "PORT=9000"), complete_task()],
                "delta": [j({"new_tasks": [{"id": "U1", "title": "CSV export", "role": "backend-api",
                                            "scope": ["backend/export/"], "description": "csv"}], "reopen": []})],
                "U1": [write("backend/export/csv.py", "x=1"), complete_task()],
            }
        )
        client.hooks["T1"] = on_t1_first_call
        h = Harness(client, controller=controller)
        try:
            ctx = h.orch.run_new("api")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            t1_user = " ".join(m["content"] for m in ctx.task("T1")["messages"] if m["role"] == "user")
            self.assertTrue(events["applied_while_paused"])
            self.assertIn("HUMAN INSTRUCTION (highest priority): Use port 9000", t1_user)
            self.assertIn("REQUIREMENTS UPDATED", t1_user)
            self.assertIsNotNone(ctx.task("U1"))
            self.assertEqual(ctx.task("U1")["status"], "done")
            self.assertTrue((Path(ctx.project_path) / "backend/export/csv.py").is_file())
            self.assertIn("(UPDATED)", ctx.requirements_spec)
            self.assertEqual(len(ctx.spec_history), 1)
            kinds = [x["kind"] for x in ctx.human_instructions]
            self.assertIn("requirement_update", kinds)
        finally:
            h.close()

    def test_stop_checkpoints_and_resume_continues_from_there(self) -> None:
        controller = RunController()
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [
                    {"id": "T1", "title": "API", "role": "backend-api", "scope": ["backend/"], "description": "api"},
                    {"id": "T2", "title": "UI", "role": "frontend-ui", "scope": ["frontend/"], "depends_on": ["T1"], "description": "ui"},
                ]})],
                "T1": [write("backend/app.py", "a=1"), complete_task()],
                "T2": [lambda: (controller.stop(), write("frontend/index.html", "<p/>"))[1],
                       write("frontend/index.html", "<p>ok</p>"), complete_task()],
            }
        )
        h = Harness(client, controller=controller)
        try:
            ctx = h.orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.STOPPED)
            self.assertEqual(ctx.stopped_from, "BUILD")
            self.assertEqual(ctx.task("T1")["status"], "done")
            self.assertEqual(ctx.task("T2")["status"], "pending")
            self.assertIn("--resume", h.out.getvalue())

            h2 = MultiAgentOrchestrator(client=client, model="fake-model", runs_dir=h.orch.store.runs_dir,
                                        projects_root=h.orch.projects_root, input_fn=no_input, out=io.StringIO(),
                                        settings=Settings(env_file=None, environ={"FRONTEND_CHECKS": "false"}))
            resumed = h2.resume(ctx.run_id)
            self.assertEqual(resumed.phase, WorkflowPhase.COMPLETED)
            self.assertEqual(resumed.task("T2")["status"], "done")
            self.assertEqual(len(client.calls_for("T1")), 2)  # T1 was not redone
        finally:
            h.close()

    def test_restart_task_assign_reopens_and_unknown_role_spawns_agent_after_completion(self) -> None:
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [
                    {"id": "T1", "title": "API", "role": "backend-api", "scope": ["backend/"], "description": "api"},
                    {"id": "T2", "title": "UI", "role": "frontend-ui", "scope": ["frontend/"], "depends_on": ["T1"], "description": "ui"},
                ]})],
                "T1": [write("backend/app.py", "a=1"), complete_task(), write("backend/app.py", "a=2"), complete_task()],
                "T2": [write("frontend/index.html", "<p/>"), complete_task(), complete_task("re-verified")],
                "H1": [write("docs/SECURITY.md", "# Security"), complete_task()],
            }
        )
        h = Harness(client)
        try:
            ctx = h.orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            # Human restarts T1 after delivery: T1 rebuilt fresh, dependent T2 re-verifies.
            h.controller.submit(ControlEvent("restart", target="T1"))
            # And asks a role that does not exist yet -> a new agent is spawned dynamically.
            h.controller.submit(ControlEvent("assign", target="security-reviewer", text="Write a security review in docs/"))
            ctx = h.orch.execute(ctx)
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertEqual((Path(ctx.project_path) / "backend/app.py").read_text(), "a=2")
            self.assertEqual(ctx.task("T2")["result"]["notes"], "re-verified")
            spawned = ctx.task("H1")
            self.assertIsNotNone(spawned)
            self.assertEqual(spawned["role"], "security-reviewer")
            self.assertEqual(spawned["status"], "done")
            self.assertEqual(len(client.calls_for("integrator")), 2)  # integrator re-verified
        finally:
            h.close()

    def test_integrator_delegates_parallel_fix_tasks(self) -> None:
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [{"id": "T1", "title": "UI", "role": "frontend-ui", "scope": ["frontend/"], "description": "ui"}]})],
                "T1": [write("frontend/index.html", "<p/>"), complete_task()],
                "integrator": [
                    j({"action": "delegate", "tasks": [
                        {"title": "Docs", "role": "docs", "scope": ["docs/"], "description": "write docs"},
                        {"title": "Tests", "role": "tests", "scope": ["tests/"], "description": "write tests"},
                    ]}),
                    integrator_complete(),
                ],
                "F1": [write("docs/guide.md", "# Guide"), complete_task()],
                "F2": [write("tests/test_x.py", "def test(): pass"), complete_task()],
            },
            delay=0.1,
        )
        h = Harness(client)
        try:
            ctx = h.orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertEqual(ctx.task("F1")["status"], "done")
            self.assertEqual(ctx.task("F2")["status"], "done")
            self.assertEqual(ctx.integrator_delegations, 1)
            feedback = [m["content"] for m in ctx.integrator_messages if m["role"] == "user"][-1]
            self.assertIn("delegated_results", feedback)
        finally:
            h.close()

    def test_console_commands_and_incepteo_detects_live_requirement_change(self) -> None:
        client = ScriptedClient({"chat": ["Sure, I'll add that.\nREQUIREMENT_UPDATE: Add dark mode"]})
        h = Harness(client)
        try:
            console = ControlConsole(h.orch, out=h.out)
            ctx = ProjectContext.new(model="m", user_prompt="x")
            h.orch.context = ctx
            console.handle_line("/pause need a minute")
            self.assertTrue(h.controller.paused)
            console.handle_line("/resume")
            self.assertFalse(h.controller.paused)
            console.handle_line("/assign T3 use tailwind")
            console.handle_line("/restart planning")
            console.handle_line("/spawn devops add a Dockerfile")
            console.handle_line("Please also support dark mode")
            kinds = [(e.kind, e.target) for e in h.controller.drain_events()]
            self.assertEqual(kinds, [("assign", "T3"), ("restart", "planning"), ("spawn", "devops"), ("req", "")])
            self.assertIn(f"{INCEPTEO_NAME}: Sure, I'll add that.", h.out.getvalue())
            self.assertNotIn("REQUIREMENT_UPDATE", h.out.getvalue().split("Sure")[1].split("\n")[0])
            console.handle_line("/stop")
            self.assertTrue(h.controller.stopped)
            with self.assertRaises(RunStopped):
                h.controller.checkpoint("T1")
        finally:
            h.close()

    def test_controller_cancel_and_broadcast_semantics(self) -> None:
        c = RunController()
        c.post_instruction("*", "everyone")
        c.mark_broadcast_seen("late")
        self.assertEqual(c.take_instructions("T1", "ui"), ["everyone"])
        self.assertEqual(c.take_instructions("T1", "ui"), [])
        self.assertEqual(c.take_instructions("late"), [])
        c.post_instruction("backend-api", "role msg")
        self.assertEqual(c.take_instructions("T1", "backend-api"), ["role msg"])
        c.cancel("T2")
        with self.assertRaises(TaskCancelled):
            c.checkpoint("T2")
        c.checkpoint("T1")


class TestPlanningAndValidation(unittest.TestCase):
    def test_plan_validation_breaks_cycles_and_serializes_scope_conflicts(self) -> None:
        tasks, notes = validate_plan(
            [
                {"id": "A", "title": "scaffold", "role": "scaffold", "scope": ["frontend/package.json"]},
                {"id": "B", "title": "ui", "role": "Frontend UI", "scope": ["./frontend/src/"], "depends_on": ["A"]},
                {"id": "C", "title": "all fe", "role": "frontend", "scope": ["frontend"]},
                {"id": "D", "title": "api", "role": "backend", "scope": ["Projects/App/backend"], "depends_on": ["E", "ZZ"]},
                {"id": "E", "title": "db", "role": "database", "depends_on": ["D"]},
                {"id": "A", "title": "dup id", "role": "docs", "scope": ["docs/"]},
                {"title": "", "description": ""},
            ],
            backend_required=True,
            project_name="App",
        )
        by_id = {t["id"]: t for t in tasks}
        self.assertEqual(len(tasks), 6)
        self.assertEqual(by_id["B"]["role"], "frontend-ui")
        self.assertEqual(by_id["D"]["scope"], ["backend/"])
        self.assertEqual(by_id["E"]["scope"], ["database/"])
        self.assertNotIn("ZZ", by_id["D"]["depends_on"])
        self.assertFalse("E" in by_id["D"]["depends_on"] and "D" in by_id["E"]["depends_on"])
        self.assertTrue({"A", "B"} <= set(by_id["C"]["depends_on"]))
        self.assertTrue(any("cycle" in n for n in notes))
        waves = compute_waves(tasks)
        self.assertIn("A", waves[0])
        self.assertEqual(dependents_of(tasks, "A"), ["B", "C"])

    def test_plan_is_capped_and_merged(self) -> None:
        raw = [{"title": f"t{i}", "role": "frontend", "scope": [f"frontend/m{i}/"]} for i in range(10)]
        tasks, notes = validate_plan(raw, False, max_tasks=4)
        self.assertEqual(len(tasks), 4)
        self.assertIn("frontend/m9/", tasks[-1]["scope"])
        self.assertTrue(any("capped" in n for n in notes))

    def test_transitions_and_handoffs(self) -> None:
        with self.assertRaises(WorkflowViolationError):
            validate_transition(WorkflowPhase.USER_PROMPT, WorkflowPhase.BUILD)
        validate_transition(WorkflowPhase.INCEPTION, WorkflowPhase.PLANNING)
        validate_transition(WorkflowPhase.COMPLETED, WorkflowPhase.BUILD)
        ctx = ProjectContext.new(model="m", user_prompt="x")
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.BUILD, ctx)
        ctx.requirements_spec = "spec"
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.BUILD, ctx)

    def test_spec_helpers_and_chat_markers(self) -> None:
        spec = "1. Routing Flag: **BACKEND_REQUIRED:** YES\nApplication Name: **Invoice Flow**\n"
        self.assertEqual(extract_application_name(spec), "Invoice_Flow")
        self.assertTrue(extract_backend_required(spec))
        self.assertFalse(extract_backend_required("BACKEND_REQUIRED: NO"))
        self.assertTrue(contains_forbidden_code("```python\nimport os\n```"))
        self.assertFalse(contains_forbidden_code("```text\nfrontend/\n  src/\n```", allow_diagrams=True))
        self.assertNotIn("import os", strip_forbidden_code_blocks("Spec\n```python\nimport os\n```"))
        visible, update, ready = parse_chat_markers("Got it.\nREQUIREMENT_UPDATE: add login\nREADY_TO_BUILD")
        self.assertEqual((visible, update, ready), ("Got it.", "add login", True))
        self.assertTrue(is_build_intent("ok, build it"))
        self.assertFalse(is_build_intent("what would you build?"))


class TestPersistenceAndWorkspace(unittest.TestCase):
    def test_legacy_checkpoints_migrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(Path(tmp))
            legacy = {
                "run_id": "old-1", "model": "m", "user_prompt": "x", "phase": "USER_APPROVAL_GATE",
                "development_blueprint": "BACKEND_REQUIRED: NO\nApplication Name: Old", "blueprint_approved": False,
                "agent_02a_messages": [], "agent_03_messages": [{"role": "user", "content": "hi"}],
            }
            store.path_for("old-1").write_text(json.dumps(legacy), encoding="utf-8")
            ctx = store.load("old-1")
            self.assertEqual(ctx.phase, WorkflowPhase.PLANNING)
            self.assertIn("Application Name: Old", ctx.requirements_spec)
            self.assertEqual(ctx.integrator_messages[0]["content"], "hi")
            self.assertEqual(store.list_runs()[0]["phase"], "PLANNING")
            store.append_control("old-1", "/pause")
            self.assertEqual(store.control_path("old-1").read_text().strip(), "/pause")

    def test_control_file_commands_reach_a_live_run(self) -> None:
        client = ScriptedClient(
            {
                "planner": [j({"tasks": [{"id": "T1", "title": "API", "role": "backend-api", "scope": ["backend/"], "description": "api"}]})],
                "T1": [write("backend/a.py", "a=1"), write("backend/b.py", "b=1"), complete_task()],
            },
            delay=0.05,
        )
        h = Harness(client)
        try:
            ControlConsole(h.orch, out=h.out)
            seen: list[str] = []

            def hook() -> None:
                h.orch.store.append_control(h.orch.context.run_id, "/assign T1 add docstrings")
                seen.append("x")

            client.hooks["T1"] = hook
            ctx = h.orch.run_new("api")
            msgs = " ".join(m["content"] for m in ctx.task("T1")["messages"])
            self.assertIn("add docstrings", msgs)
        finally:
            h.close()

    def test_sanitize_and_prepare_without_overwriting(self) -> None:
        self.assertEqual(sanitize_app_name("Task Tracker Pro!"), "Task_Tracker_Pro")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = prepare_project_directory("Task Tracker", projects_root=root)
            (first / "README.md").write_text("existing", encoding="utf-8")
            second = prepare_project_directory("Task Tracker", projects_root=root)  # non-blocking default
            self.assertEqual(second.name, "Task_Tracker_v2")
            with self.assertRaises(FileExistsError):
                prepare_project_directory("Task Tracker", projects_root=root, conflict_resolver=lambda _: "cancel")

    def test_workspace_isolation_batch_write_and_detached_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = ProjectWorkspace(Path(tmp) / "App")
            ws.initialize_standard_layout(backend_required=True)
            written = ws.write_files(
                [
                    {"path": "Projects/App/frontend/index.html", "content": "<h1>Hi</h1>\n"},
                    {"path": "App/backend/app.py", "content": "print('hello')\n"},
                ]
            )
            self.assertEqual(written, ["frontend/index.html", "backend/app.py"])
            self.assertEqual(ws.write_file_ex("frontend/index.html", "<h1>Hi</h1>\n")[1], False)
            for bad in ("../escape.txt", "C:/Windows/temp.txt", "/etc/passwd", "C:\\x.txt"):
                with self.assertRaises(ValueError, msg=bad):
                    ws.write_file(bad, "bad")
            with self.assertRaises(ValueError):
                ws.write_file("backend/secret.py", "x", blocked_prefixes=("backend/",))
            with self.assertRaises(ValueError):
                ws.write_file("backend/x.py", "x", allowed_prefixes=["frontend/", "README.md"])
            ws.write_file("README.md", "ok", allowed_prefixes=["frontend/", "README.md"])

            res = ws.run_command("python backend/app.py")
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["stdout"].strip(), "hello")
            # stdin is closed: an interactive prompt fails fast instead of hanging.
            res = ws.run_command("python -c \"input('continue? ')\"", timeout=20)
            self.assertNotEqual(res["exit_code"], 0)
            self.assertNotIn("timed out", res["stderr"])

            bg = ws.run_command('nohup python -c "print(\'live\', flush=True)" > srv.log 2>&1 &')
            self.assertEqual(bg["exit_code"], 0)
            self.assertEqual(bg["log_file"], "srv.log")
            deadline = time.time() + 3.0
            log_text = ""
            while time.time() < deadline:
                log_text = ws.read_file("srv.log")
                if "live" in log_text:
                    break
                time.sleep(0.1)
            self.assertIn("live", log_text)

    def test_server_command_detection(self) -> None:
        for cmd in ("npm run dev", "npm start", "uvicorn app:app", "python -m http.server", "node server.js",
                    "cd fe && npx vite", "python backend/server.py", "python app.py --port 8000"):
            self.assertTrue(looks_like_server_command(cmd), cmd)
        for cmd in ("npm install", "npm run build", "npx vite build", "python -m pytest", "node --check server.js",
                    "npm test", "python -m py_compile backend/server.py", "python manage.py migrate"):
            self.assertFalse(looks_like_server_command(cmd), cmd)

    def test_timed_out_command_kills_whole_process_tree(self) -> None:
        import socket
        with tempfile.TemporaryDirectory() as tmp:
            ws = ProjectWorkspace(Path(tmp) / "App")
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            started = time.time()
            res = ws.run_command(
                f"python -c \"import http.server as h; h.HTTPServer(('127.0.0.1', {port}), h.SimpleHTTPRequestHandler).serve_forever()\"",
                timeout=1.5,
            )
            self.assertEqual(res["exit_code"], -1)
            self.assertLess(time.time() - started, 10)
            time.sleep(0.5)
            probe = socket.socket()
            try:
                self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0, "orphan server still listening")
            finally:
                probe.close()


if __name__ == "__main__":
    unittest.main()
