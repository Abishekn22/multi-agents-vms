"""Tests for parallel multi-agent orchestrator, isolation, detached runner, and persistence."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.agents.graph.orchestrator import (
    MultiAgentOrchestrator,
    WorkflowViolationError,
    contains_forbidden_code,
    extract_application_name,
    extract_backend_required,
    extract_json_action,
    strip_forbidden_code_blocks,
    validate_handoff,
    validate_transition,
)
from src.agents.llm.ollama_client import OllamaError, OllamaRepetitionError
from src.agents.observability.tracker import ProjectContext, RunStore, WorkflowPhase
from src.agents.tools.workspace import (
    ProjectWorkspace,
    prepare_project_directory,
    sanitize_app_name,
)


class TestProjectWorkspace(unittest.TestCase):
    def test_sanitize_and_prepare_without_overwriting(self) -> None:
        self.assertEqual(sanitize_app_name("Task Tracker Pro!"), "Task_Tracker_Pro")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = prepare_project_directory("Task Tracker", projects_root=root)
            (first / "README.md").write_text("existing", encoding="utf-8")

            second = prepare_project_directory(
                "Task Tracker",
                projects_root=root,
                conflict_resolver=lambda _: "version",
            )
            self.assertEqual(second.name, "Task_Tracker_v2")
            self.assertTrue((first / "README.md").is_file())

            with self.assertRaises(FileExistsError):
                prepare_project_directory(
                    "Task Tracker",
                    projects_root=root,
                    conflict_resolver=lambda _: "cancel",
                )

    def test_workspace_isolation_batch_write_and_detached_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = ProjectWorkspace(Path(tmp) / "App")
            ws.initialize_standard_layout(backend_required=True)

            # Redundant Projects/App/ prefix is normalized cleanly
            written = ws.write_files(
                [
                    {"path": "Projects/App/frontend/index.html", "content": "<h1>Hi</h1>\n"},
                    {"path": "backend/app.py", "content": "print('hello')\n"},
                ]
            )
            self.assertEqual(written, ["frontend/index.html", "backend/app.py"])
            self.assertIn("Hi", ws.read_file("frontend/index.html"))
            self.assertIn("backend/app.py", ws.list_files())

            # Path traversal and worker scope isolation
            with self.assertRaises(ValueError):
                ws.write_file("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                ws.write_file("C:/Windows/temp.txt", "bad")
            with self.assertRaises(ValueError):
                ws.write_file(
                    "backend/secret.py", "x = 1", blocked_prefixes=("backend/", "database/")
                )
            with self.assertRaises(ValueError):
                ws.write_file(
                    "frontend/App.jsx", "x = 1", blocked_prefixes=("frontend/",)
                )

            res = ws.run_command("python backend/app.py")
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["stdout"].strip(), "hello")

            # Detached command pattern (`nohup ... > log 2>&1 &`)
            bg_res = ws.run_command(
                'nohup python -c "print(\'live\', flush=True)" > srv.log 2>&1 &'
            )
            self.assertEqual(bg_res["exit_code"], 0)
            self.assertEqual(bg_res["log_file"], "srv.log")
            self.assertIn("PID", bg_res["stdout"])
            deadline = time.time() + 3.0
            log_text = ""
            while time.time() < deadline:
                log_text = ws.read_file("srv.log")
                if "live" in log_text:
                    break
                time.sleep(0.1)
            self.assertIn("live", log_text)


class TestOrchestratorParallelPipeline(unittest.TestCase):
    def test_handoff_and_transition_validation(self) -> None:
        with self.assertRaises(WorkflowViolationError):
            validate_transition(
                WorkflowPhase.USER_PROMPT, WorkflowPhase.STAGE_2_PARALLEL_BUILD
            )

        ctx = ProjectContext.new(model="qwen2.5-coder", user_prompt="Build a CRM")
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.STAGE_2_PARALLEL_BUILD, ctx)

        ctx.requirements_spec = "Spec ready"
        ctx.blueprint_approved = False
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.STAGE_2_PARALLEL_BUILD, ctx)

    def test_extractors(self) -> None:
        spec = (
            "1. Routing Flag: **BACKEND_REQUIRED:** YES\n"
            "2. Project Overview:\nApplication Name: **Invoice Flow**\n"
        )
        self.assertEqual(extract_application_name(spec), "Invoice_Flow")
        self.assertTrue(extract_backend_required(spec))
        self.assertFalse(extract_backend_required("1. Routing Flag: BACKEND_REQUIRED: NO"))
        self.assertTrue(extract_backend_required("No routing flag"))

        fenced = (
            '**write_files**\n'
            '```json\n{"action": "write_files", "files": [{"path": "README.md", "content": "hi"}]}\n```\n'
        )
        parsed = extract_json_action(fenced)
        self.assertEqual(parsed["action"], "write_files")

    def test_parallel_stage_2_with_clarification_revision_pause_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            projects_root = tmp_path / "Projects"

            mock_client = MagicMock()
            concurrent_lock = threading.Lock()
            active_workers = 0
            max_concurrent_workers = 0

            fe_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [
                                {"path": "frontend/index.html", "content": "<html></html>\n"},
                                {"path": "frontend/app.js", "content": "fetch('/api/tasks');\n"},
                            ],
                            "phase": "frontend_build",
                            "summary": "Create frontend UI",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "complete_worker",
                            "worker": "frontend",
                            "files_created": ["frontend/index.html", "frontend/app.js"],
                            "frontend_port": 3000,
                            "start_command": "python -m http.server 3000",
                            "notes": "Wired to /api/tasks",
                        }
                    ),
                ]
            )
            be_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [
                                {"path": "backend/app.py", "content": "def get_tasks(): return []\n"},
                                {"path": ".env.example", "content": "PORT=8000\n"},
                            ],
                            "phase": "backend_build",
                            "summary": "Create backend API",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "complete_worker",
                            "worker": "backend",
                            "activated": True,
                            "files_created": ["backend/app.py", ".env.example"],
                            "backend_port": 8000,
                            "start_command": "python backend/app.py",
                            "notes": "API ready",
                        }
                    ),
                ]
            )
            qa_turns = iter(
                [
                    json.dumps({"action": "list_files"}),
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "README.md", "content": "# Task_Tracker\n"}],
                            "phase": "qa_and_docs",
                            "summary": "Write README",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "run_command",
                            "command": "python backend/app.py",
                            "phase": "live_deployment",
                            "summary": "Verify backend entrypoint",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {
                                "application_name": "Task_Tracker",
                                "status": "RUNNING_LIVE",
                                "live_frontend_url": "http://localhost:3000",
                                "live_backend_url": "http://localhost:8000",
                                "api_docs_url": "http://localhost:8000/docs",
                                "test_and_health_check_output": "HTTP 200 OK",
                                "fixes_applied": [],
                                "how_to_stop_or_restart": ["kill PID"],
                            },
                        }
                    ),
                ]
            )
            stage1_turns = iter(
                [
                    "[CLARIFICATION_NEEDED]\n1. Single-user or multi-tenant?",
                    "1. Routing Flag: BACKEND_REQUIRED: YES\nApplication Name: Task_Tracker\nInitial architecture.",
                    "1. Routing Flag: BACKEND_REQUIRED: YES\nApplication Name: Task_Tracker\nRevised architecture with pytest.",
                ]
            )

            def routed_chat_stream(model, messages, options=None):
                nonlocal active_workers, max_concurrent_workers
                sys_prompt = messages[0]["content"]
                if "AGENT 02A:" in sys_prompt:
                    with concurrent_lock:
                        active_workers += 1
                        max_concurrent_workers = max(max_concurrent_workers, active_workers)
                    try:
                        time.sleep(0.03)
                        return iter([next(fe_turns)])
                    finally:
                        with concurrent_lock:
                            active_workers -= 1
                if "AGENT 02B:" in sys_prompt:
                    with concurrent_lock:
                        active_workers += 1
                        max_concurrent_workers = max(max_concurrent_workers, active_workers)
                    try:
                        time.sleep(0.03)
                        return iter([next(be_turns)])
                    finally:
                        with concurrent_lock:
                            active_workers -= 1
                if "AGENT 03:" in sys_prompt:
                    return iter([next(qa_turns)])
                return iter([next(stage1_turns)])

            mock_client.chat_stream.side_effect = routed_chat_stream

            # Phase 1 inputs: clarification answer, revision request, then pause
            inputs_part1 = iter(
                [
                    "Single-user app",
                    "Add pytest verification",
                    "pause",
                ]
            )
            out1 = io.StringIO()
            orch1 = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                input_fn=lambda _: next(inputs_part1),
                out=out1,
            )
            paused_ctx = orch1.run_new("Build a task tracker app")
            self.assertEqual(paused_ctx.phase, WorkflowPhase.USER_APPROVAL_GATE)
            self.assertFalse(paused_ctx.blueprint_approved)
            self.assertEqual(len(paused_ctx.blueprint_revisions), 1)
            self.assertFalse((projects_root / "Task_Tracker").exists())

            # Resume, approve, run parallel Stage 2 + Stage 3
            inputs_part2 = iter(["approve"])
            out2 = io.StringIO()
            orch2 = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                input_fn=lambda _: next(inputs_part2),
                out=out2,
            )
            done_ctx = orch2.resume(paused_ctx.run_id)
            self.assertEqual(done_ctx.phase, WorkflowPhase.COMPLETED)
            self.assertTrue(done_ctx.blueprint_approved)
            self.assertTrue(done_ctx.backend_required)
            # Both 02A and 02B ran concurrently
            self.assertEqual(max_concurrent_workers, 2)
            self.assertTrue((projects_root / "Task_Tracker" / "frontend" / "index.html").is_file())
            self.assertTrue((projects_root / "Task_Tracker" / "backend" / "app.py").is_file())
            self.assertTrue((projects_root / "Task_Tracker" / "README.md").is_file())
            self.assertIn("RUNNING_LIVE", out2.getvalue())
            self.assertIn("FINAL DELIVERY REPORT", out2.getvalue())

            reloaded = RunStore(runs_dir=runs_dir).load(done_ctx.run_id)
            self.assertEqual(reloaded.phase, WorkflowPhase.COMPLETED)
            self.assertTrue(reloaded.worker_results["backend"]["activated"])

    def test_backend_skipped_and_file_isolation_enforced_when_backend_not_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_client = MagicMock()

            stage1_turns = iter(
                [
                    "1. Routing Flag: BACKEND_REQUIRED: NO\nApplication Name: SimpleCalc\nStatic calculator UI."
                ]
            )
            # Frontend tries to write backend/hack.py (blocked by isolation), then writes frontend/index.html
            fe_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "backend/hack.py", "content": "bad"}],
                            "summary": "Attempt cross-scope write",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "frontend/index.html", "content": "<div>Calc</div>"}],
                            "summary": "Write calculator UI",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "complete_worker",
                            "worker": "frontend",
                            "files_created": ["frontend/index.html"],
                            "frontend_port": 3000,
                            "start_command": "python -m http.server 3000",
                            "notes": "Static app",
                        }
                    ),
                ]
            )
            qa_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "README.md", "content": "# SimpleCalc\n"}],
                            "summary": "Write README",
                        }
                    ),
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {
                                "application_name": "SimpleCalc",
                                "status": "RUNNING_LIVE",
                                "live_frontend_url": "http://localhost:3000",
                                "live_backend_url": "N/A",
                            },
                        }
                    ),
                ]
            )

            def routed_chat_stream(model, messages, options=None):
                sys_prompt = messages[0]["content"]
                if "AGENT 02B:" in sys_prompt:
                    raise AssertionError("Agent 02B LLM should not be invoked when BACKEND_REQUIRED=NO")
                if "AGENT 02A:" in sys_prompt:
                    return iter([next(fe_turns)])
                if "AGENT 03:" in sys_prompt:
                    return iter([next(qa_turns)])
                return iter([next(stage1_turns)])

            mock_client.chat_stream.side_effect = routed_chat_stream

            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3-coder:30b",
                runs_dir=tmp_path / "runs",
                projects_root=tmp_path / "Projects",
                input_fn=lambda _: "approve",
                out=out,
            )
            ctx = orch.run_new("create a basic calculator website")

            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertFalse(ctx.backend_required)
            self.assertFalse(ctx.worker_results["backend"]["activated"])
            self.assertIn("File isolation violation", out.getvalue())
            project_dir = tmp_path / "Projects" / "SimpleCalc"
            self.assertTrue((project_dir / "frontend" / "index.html").is_file())
            self.assertFalse((project_dir / "backend").exists())
            self.assertFalse((project_dir / "database").exists())

    def test_no_code_detection_and_stripping(self) -> None:
        self.assertTrue(
            contains_forbidden_code("Rough code:\n```python\nprint('hi')\n```", allow_diagrams=False)
        )
        self.assertFalse(
            contains_forbidden_code("```text\nProjects/\n  App/\n    frontend/\n```", allow_diagrams=True)
        )
        self.assertTrue(
            contains_forbidden_code("def run_server():\n    pass", allow_diagrams=True)
        )
        cleaned = strip_forbidden_code_blocks(
            "Overview\n```python\nprint('rough')\n```\nEnd.",
            allow_diagrams=False,
        )
        self.assertNotIn("print('rough')", cleaned)
        self.assertIn("only build agents write implementation code", cleaned)

    def test_timeout_retry_and_resume_from_failed_stage_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            projects_root = tmp_path / "Projects"

            def timeout_stream():
                raise OllamaError("Request to Ollama at http://localhost:11434 timed out after 600s.")
                yield ""  # pragma: no cover

            mock_client = MagicMock()
            mock_client.chat_stream.side_effect = [
                iter(["1. Routing Flag: BACKEND_REQUIRED: NO\nApplication Name: CalcApp\nStatic UI."]),
                timeout_stream(),
                timeout_stream(),
            ]
            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                input_fn=lambda _: "approve",
                out=out,
            )
            with self.assertRaises(OllamaError):
                orch.run_new("calculator")

            run_id = RunStore(runs_dir=runs_dir).list_runs()[0]["run_id"]
            self.assertIn("retrying once", out.getvalue())

            # Resume from FAILED Stage 2 and finish Stage 2 + Stage 3
            mock_client2 = MagicMock()
            fe_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "frontend/index.html", "content": "<div>ok</div>"}],
                            "summary": "Write UI",
                        }
                    ),
                    json.dumps({"action": "complete_worker", "worker": "frontend", "files_created": ["frontend/index.html"]}),
                ]
            )
            qa_turns = iter(
                [
                    json.dumps(
                        {
                            "action": "write_files",
                            "files": [{"path": "README.md", "content": "# CalcApp\n"}],
                            "summary": "Write README",
                        }
                    ),
                    json.dumps({"action": "complete", "report": {"application_name": "CalcApp", "status": "RUNNING_LIVE"}}),
                ]
            )

            def resume_stream(model, messages, options=None):
                if "AGENT 02A:" in messages[0]["content"]:
                    return iter([next(fe_turns)])
                return iter([next(qa_turns)])

            mock_client2.chat_stream.side_effect = resume_stream
            out2 = io.StringIO()
            resumed = MultiAgentOrchestrator(
                client=mock_client2,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                out=out2,
            ).resume(run_id)
            self.assertEqual(resumed.phase, WorkflowPhase.COMPLETED)
            self.assertIn("Recovered failed run", out2.getvalue())


if __name__ == "__main__":
    unittest.main()
