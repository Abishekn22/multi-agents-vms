"""Tests for three-agent orchestrator, handoff gates, persistence, and workspace tools."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.agents.graph.orchestrator import (
    MultiAgentOrchestrator,
    WorkflowViolationError,
    contains_forbidden_code,
    extract_application_name,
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

    def test_workspace_blocks_path_traversal_and_runs_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = ProjectWorkspace(Path(tmp) / "App")
            ws.initialize_standard_layout()
            written = ws.write_file("backend/app.py", "print('hello')\n")
            self.assertEqual(written, "backend/app.py")
            self.assertIn("hello", ws.read_file("backend/app.py"))
            self.assertIn("backend/app.py", ws.list_files())

            with self.assertRaises(ValueError):
                ws.write_file("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                ws.write_file("C:/Windows/temp.txt", "bad")

            res = ws.run_command("python backend/app.py")
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(res["stdout"].strip(), "hello")


class TestOrchestratorWorkflowAndPersistence(unittest.TestCase):
    def test_handoff_and_transition_validation(self) -> None:
        with self.assertRaises(WorkflowViolationError):
            validate_transition(WorkflowPhase.USER_PROMPT, WorkflowPhase.AGENT_03_DEVELOPMENT)

        ctx = ProjectContext.new(model="qwen2.5-coder", user_prompt="Build a CRM")
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.AGENT_02_PLANNING, ctx)

        ctx.requirements_spec = "Spec ready"
        ctx.development_blueprint = "Blueprint ready"
        ctx.blueprint_approved = False
        with self.assertRaises(WorkflowViolationError):
            validate_handoff(WorkflowPhase.AGENT_03_DEVELOPMENT, ctx)

    def test_extractors(self) -> None:
        bp = "# Blueprint\nApplication Name: **Invoice Flow**\n..."
        self.assertEqual(extract_application_name(bp), "Invoice_Flow")

        fenced = (
            '**write_file**\n'
            '```json\n{"action": "write_file", "path": "README.md", "content": "hi"}\n```\n'
            'Output:\n```\n# trailing non-json block\n```'
        )
        parsed = extract_json_action(fenced)
        self.assertEqual(parsed["action"], "write_file")

    def test_full_three_agent_workflow_with_clarification_revision_pause_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            projects_root = tmp_path / "Projects"

            mock_client = MagicMock()
            # Streaming turns:
            # 1) Agent 01 asks clarification
            # 2) Agent 01 produces final spec
            # 3) Agent 02 produces initial blueprint
            # 4) Agent 02 revises blueprint
            # 5-9) Agent 03 JSON tool turns (streamed)
            mock_client.chat_stream.side_effect = [
                iter(["[CLARIFICATION_NEEDED]\n1. Single-user or multi-tenant?"]),
                iter(["# Requirements Specification\nBuild Task_Tracker CLI app."]),
                iter(["# Development Blueprint\nApplication Name: Task_Tracker\nInitial plan."]),
                iter(["# Development Blueprint\nApplication Name: Task_Tracker\nRevised with pytest."]),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "backend/app.py",
                            "content": "def add(a, b):\n    return a + b\n",
                            "summary": "Create backend app",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "tests/test_app.py",
                            "content": "from backend.app import add\nassert add(2, 3) == 5\n",
                            "summary": "Create unit test",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "README.md",
                            "content": "# Task_Tracker\n",
                            "summary": "Create README",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "run_command",
                            "command": "python -m tests.test_app",
                            "summary": "Verify backend test",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {
                                "application_name": "Task_Tracker",
                                "technology_stack": ["Python"],
                                "implemented_modules": ["backend/app.py", "tests/test_app.py"],
                                "completed_features": ["Addition helper and test"],
                                "test_execution_results": "exit_code=0",
                                "run_instructions": ["python -m tests.test_app"],
                            },
                        }
                    )
                ]),
            ]

            # Phase 1 run inputs:
            # 1) Clarification answer
            # 2) Press Enter to confirm spec -> Agent 02
            # 3) Revision request at approval gate
            # 4) Pause at revised approval gate
            inputs_part1 = iter(
                [
                    "Single-user local app",
                    "",
                    "Add pytest verification",
                    "pause",
                ]
            )
            out1 = io.StringIO()
            orch1 = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen2.5-coder",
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

            # Resume from saved checkpoint and approve
            inputs_part2 = iter(["approve"])
            out2 = io.StringIO()
            orch2 = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen2.5-coder",
                runs_dir=runs_dir,
                projects_root=projects_root,
                input_fn=lambda _: next(inputs_part2),
                out=out2,
            )
            done_ctx = orch2.resume(paused_ctx.run_id)
            self.assertEqual(done_ctx.phase, WorkflowPhase.COMPLETED)
            self.assertTrue(done_ctx.blueprint_approved)
            self.assertTrue((projects_root / "Task_Tracker" / "backend" / "app.py").is_file())
            self.assertTrue((projects_root / "Task_Tracker" / "README.md").is_file())
            self.assertTrue(done_ctx.test_results[-1]["passed"])
            self.assertIn("FINAL DELIVERY REPORT", out2.getvalue())

            # Verify RunStore persisted final state
            reloaded = RunStore(runs_dir=runs_dir).load(done_ctx.run_id)
            self.assertEqual(reloaded.phase, WorkflowPhase.COMPLETED)
            self.assertIsNotNone(reloaded.final_report)

    def test_no_code_detection_and_stripping(self) -> None:
        self.assertTrue(
            contains_forbidden_code("Here is rough code:\n```python\nprint('hi')\n```", allow_diagrams=False)
        )
        self.assertTrue(
            contains_forbidden_code("```mermaid\ngraph TD\nA-->B\n```", allow_diagrams=False)
        )
        self.assertFalse(
            contains_forbidden_code("```mermaid\ngraph TD\nA-->B\n```", allow_diagrams=True)
        )
        self.assertFalse(
            contains_forbidden_code("```text\nProjects/\n  App/\n    backend/\n```", allow_diagrams=True)
        )
        self.assertFalse(
            contains_forbidden_code('```json\n{"result": 42}\n```', allow_diagrams=True)
        )
        self.assertTrue(
            contains_forbidden_code("def run_server():\n    pass", allow_diagrams=True)
        )

        cleaned = strip_forbidden_code_blocks(
            "Overview\n```python\nprint('rough')\n```\nEnd.",
            allow_diagrams=False,
        )
        self.assertNotIn("print('rough')", cleaned)
        self.assertIn("only Agent 03 writes implementation code", cleaned)

    def test_orchestrator_retries_and_strips_rough_code_from_agent_01_and_02(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_client = MagicMock()
            # 1) Agent 01 emits rough code -> rejected
            # 2) Agent 01 rewrites cleanly without code -> accepted
            # 3) Agent 02 emits code on initial + 2 retries -> stripped as fallback
            mock_client.chat_stream.side_effect = [
                iter(["# Spec\n```python\ndef rough():\n    pass\n```"]),
                iter(["# Requirements Specification\nClean prose and tables only."]),
                iter(["# Blueprint\nApplication Name: CleanApp\n```js\nconst x = 1;\n```"]),
                iter(["# Blueprint\nApplication Name: CleanApp\n```js\nconst x = 1;\n```"]),
                iter(["# Blueprint\nApplication Name: CleanApp\n```js\nconst x = 1;\n```"]),
            ]

            inputs = iter(["", "pause"])
            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="llama3.2",
                runs_dir=tmp_path / "runs",
                projects_root=tmp_path / "Projects",
                input_fn=lambda _: next(inputs),
                out=out,
            )
            ctx = orch.run_new("Build a portfolio website")
            self.assertEqual(ctx.phase, WorkflowPhase.USER_APPROVAL_GATE)
            self.assertNotIn("def rough", ctx.requirements_spec)
            self.assertIn("Clean prose and tables only", ctx.requirements_spec)
            self.assertNotIn("const x = 1", ctx.development_blueprint)
            self.assertIn("Regenerating without code", out.getvalue())

    def test_substantial_blueprint_with_stray_code_strips_and_proceeds_to_agent_03(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_client = MagicMock()
            long_spec = "# Requirements Spec\n" + ("Detailed calculator requirements. " * 12)
            long_blueprint = (
                "# Development Blueprint\n"
                "Application Name: CalcPro\n"
                + ("Architecture, database schema, API endpoints, and milestones. " * 8)
                + "\n```python\ndef stray_example():\n    return 1\n```\n"
                "## Acceptance Criteria\n1. Arithmetic works."
            )
            mock_client.chat_stream.side_effect = [
                iter([long_spec]),
                iter([long_blueprint]),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "README.md",
                            "content": "# CalcPro\n",
                            "summary": "Write README",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {"application_name": "CalcPro"},
                        }
                    )
                ]),
            ]
            inputs = iter(["", "approve"])
            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3:4b",
                runs_dir=tmp_path / "runs",
                projects_root=tmp_path / "Projects",
                input_fn=lambda _: next(inputs),
                out=out,
            )
            ctx = orch.run_new("Create a calculator website")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            # 2 calls for Agent 01/02 (no slow regeneration) + 2 streamed calls for Agent 03
            self.assertEqual(mock_client.chat_stream.call_count, 4)
            mock_client.chat.assert_not_called()
            self.assertNotIn("def stray_example", ctx.development_blueprint)
            self.assertIn("Removed prohibited code snippet from agent_02 output", out.getvalue())

    def test_orchestrator_breaks_repetition_loops_in_agent_01_02_and_03(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_client = MagicMock()

            def agent_01_loop():
                yield "# Spec\n"
                raise OllamaRepetitionError("loop", partial_text="# Spec\npartial")

            def agent_02_loop():
                yield "# Blueprint\nApplication Name: LoopFreeApp\n"
                raise OllamaRepetitionError(
                    "Detected 5 consecutive repeated lines",
                    partial_text="# Blueprint\nApplication Name: LoopFreeApp\n",
                )

            mock_client.chat_stream.side_effect = [
                agent_01_loop(),
                iter(["# Requirements Specification\nClean spec."]),
                agent_02_loop(),
                iter(["# Development Blueprint\nApplication Name: LoopFreeApp\nConcise 3-level tree."]),
                # Agent 03 repeats list_files 3 times, gets steered, then completes.
                iter([json.dumps({"action": "list_files"})]),
                iter([json.dumps({"action": "list_files"})]),
                iter([json.dumps({"action": "list_files"})]),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "README.md",
                            "content": "# LoopFreeApp\n",
                            "summary": "Write README",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {"application_name": "LoopFreeApp"},
                        }
                    )
                ]),
            ]

            inputs = iter(["", "approve"])
            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3:1.7b",
                runs_dir=tmp_path / "runs",
                projects_root=tmp_path / "Projects",
                input_fn=lambda _: next(inputs),
                out=out,
            )
            ctx = orch.run_new("Create a calculator website")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertIn("Repetition loop detected in agent_01", out.getvalue())
            self.assertIn("Repetition loop detected in agent_02", out.getvalue())
            self.assertIn("Repeated action 'list_files' blocked", out.getvalue())
            events = [e["event"] for e in ctx.execution_history]
            self.assertIn("repetition_loop_retry", events)
            self.assertIn("repeated_action_blocked", events)

    def test_agent_03_retries_timeout_and_resumes_from_failed_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            projects_root = tmp_path / "Projects"

            def timeout_stream():
                raise OllamaError("Request to Ollama at http://localhost:11434 timed out after 600s.")
                yield ""  # pragma: no cover

            mock_client = MagicMock()
            # Agent 01 & 02 succeed; Agent 03 times out twice (initial + retry) -> FAILED
            mock_client.chat_stream.side_effect = [
                iter(["# Requirements Specification\nBasic calc."]),
                iter(["# Development Blueprint\nApplication Name: SimpleCalc\nStatic HTML/JS app."]),
                timeout_stream(),
                timeout_stream(),
            ]

            inputs = iter(["", "approve"])
            out = io.StringIO()
            orch = MultiAgentOrchestrator(
                client=mock_client,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                input_fn=lambda _: next(inputs),
                out=out,
            )
            with self.assertRaises(OllamaError):
                orch.run_new("create a basic calculator website")

            saved_runs = RunStore(runs_dir=runs_dir).list_runs()
            self.assertEqual(len(saved_runs), 1)
            run_id = saved_runs[0]["run_id"]
            self.assertEqual(saved_runs[0]["phase"], WorkflowPhase.FAILED.value)
            self.assertIn("retrying once", out.getvalue())
            self.assertIn(f"python main.py --resume {run_id}", out.getvalue())

            # Now resume the FAILED run: first attempt times out once, retry succeeds, then completes.
            mock_client2 = MagicMock()
            mock_client2.chat_stream.side_effect = [
                timeout_stream(),
                iter([
                    json.dumps(
                        {
                            "action": "write_file",
                            "path": "README.md",
                            "content": "# SimpleCalc\n",
                            "summary": "Write README",
                        }
                    )
                ]),
                iter([
                    json.dumps(
                        {
                            "action": "complete",
                            "report": {"application_name": "SimpleCalc"},
                        }
                    )
                ]),
            ]
            out2 = io.StringIO()
            orch2 = MultiAgentOrchestrator(
                client=mock_client2,
                model="qwen3-coder:30b",
                runs_dir=runs_dir,
                projects_root=projects_root,
                out=out2,
            )
            resumed_ctx = orch2.resume(run_id)
            self.assertEqual(resumed_ctx.phase, WorkflowPhase.COMPLETED)
            self.assertTrue((projects_root / "SimpleCalc" / "README.md").is_file())
            self.assertIn("Recovered failed run", out2.getvalue())


if __name__ == "__main__":
    unittest.main()

