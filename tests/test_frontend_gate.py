"""Frontend integrity gate, auto-fixes, owner routing, timeouts and adaptive concurrency."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents.config import Settings
from src.agents.graph.orchestrator import MultiAgentOrchestrator
from src.agents.llm.ollama_client import ConcurrencyGate, OllamaCancelledError, OllamaClient, OllamaError, OllamaStallError
from src.agents.observability.tracker import WorkflowPhase
from src.agents.prompts.agents import build_specialist_prompt, react_vite_conventions
from src.agents.tools.frontend_checks import auto_fix, check_frontend, paths_in_build_output
from src.agents.tools.templates import detect_templates, render_templates
from tests.test_orchestrator import SPEC, ScriptedClient, complete_task, j, no_input, write

PKG = json.dumps({
    "name": "calc", "type": "module", "scripts": {"dev": "vite", "build": "vite build"},
    "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1"},
    "devDependencies": {"vite": "^5.4.0", "@vitejs/plugin-react": "^4.3.1"},
})
VITE = "import { defineConfig } from 'vite';\nimport react from '@vitejs/plugin-react';\nexport default defineConfig({ plugins: [react()] });\n"
MAIN = ("import React from 'react';\nimport ReactDOM from 'react-dom/client';\nimport App from './App';\n"
        "ReactDOM.createRoot(document.getElementById('root')).render(<App />);\n")
CALC = ("import { useState } from 'react';\nimport Button from './Button';\nimport { Display } from './Display';\n"
        "export default function Calculator() {\n  const [v, setV] = useState('0');\n"
        "  return (<div><Display value={v} /><Button label=\"1\" onClick={() => setV('1')} /></div>);\n}\n")
BUTTON = "export default function Button({ label, onClick }) {\n  return <button onClick={onClick}>{label}</button>;\n}\n"
DISPLAY = "const Display = ({ value }) => <div className=\"display-area\">{value}</div>;\nexport default Display;\n"
TW_CSS = "@tailwind base;\n@tailwind components;\n@tailwind utilities;\n.display-area { padding: 1rem; }\n"


def build_broken_calculator(root: Path) -> None:
    """The exact failure pattern reported: misplaced index.html, missing App, JSX in .js,
    Tailwind directives without setup, stylesheet never imported, unused hook."""
    fe = root / "frontend"
    for rel, content in {
        "package.json": PKG, "vite.config.js": VITE,
        "src/index.html": '<!doctype html><html><body><div id="root"></div><script type="module" src="./main.jsx"></script></body></html>\n',
        "src/main.jsx": MAIN, "src/components/Calculator.js": CALC, "src/components/Button.js": BUTTON,
        "src/components/Display.js": DISPLAY, "src/styles/main.css": TW_CSS,
        "src/hooks/useCalculator.js": "import { useState } from 'react';\nexport function useCalculator() { return useState(0); }\n",
    }.items():
        path = fe / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def settings(**values: str) -> Settings:
    base = {"FRONTEND_BUILD_CHECK": "false", "SCAFFOLD_TEMPLATES": "false"}
    base.update({k: str(v) for k, v in values.items()})
    return Settings(env_file=None, environ=base)


class TestFrontendChecker(unittest.TestCase):
    def test_reported_failures_are_all_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_broken_calculator(Path(tmp))
            issues = check_frontend(Path(tmp))
            codes = {(i["code"], i["path"]) for i in issues if i["severity"] == "error"}
            self.assertIn(("index-html-location", "frontend/src/index.html"), codes)
            self.assertIn(("missing-module", "frontend/src/main.jsx"), codes)
            for name in ("Calculator", "Button", "Display"):
                self.assertIn(("jsx-in-js", f"frontend/src/components/{name}.js"), codes)
            self.assertIn(("tailwind-setup", "frontend/src/styles/main.css"), codes)
            self.assertIn(("css-not-imported", "frontend/src/styles/main.css"), codes)
            self.assertIn(("missing-export", "frontend/src/components/Calculator.js"), codes)
            warnings = {(i["code"], i["path"]) for i in issues if i["severity"] == "warning"}
            self.assertIn(("unused-module", "frontend/src/hooks/useCalculator.js"), warnings)

    def test_auto_fix_resolves_mechanical_issues_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_broken_calculator(root)
            fixes = auto_fix(root, check_frontend(root))
            self.assertTrue((root / "frontend/index.html").is_file())
            self.assertFalse((root / "frontend/src/index.html").exists())
            self.assertIn('src="/src/main.jsx"', (root / "frontend/index.html").read_text())
            self.assertTrue((root / "frontend/src/components/Button.jsx").is_file())
            self.assertFalse((root / "frontend/src/components/Button.js").exists())
            self.assertTrue((root / "frontend/tailwind.config.js").is_file())
            self.assertIn("tailwindcss", json.loads((root / "frontend/package.json").read_text())["devDependencies"])
            self.assertIn("import './styles/main.css';", (root / "frontend/src/main.jsx").read_text())
            self.assertGreaterEqual(len(fixes), 7)
            remaining = {i["code"] for i in check_frontend(root) if i["severity"] == "error"}
            self.assertEqual(remaining, {"missing-module", "missing-export"})  # need real code changes

    def test_explicit_extension_imports_are_updated_on_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_broken_calculator(root)
            (root / "frontend/src/App.jsx").write_text(
                "import Calculator from './components/Calculator.js';\nexport default function App() { return <Calculator />; }\n")
            auto_fix(root, check_frontend(root))
            self.assertIn("'./components/Calculator.jsx'", (root / "frontend/src/App.jsx").read_text())

    def test_valid_projects_produce_no_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in render_templates(["react-vite", "tailwind", "fastapi"], "Demo").items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(content, encoding="utf-8")
            errors = [i for i in check_frontend(root) if i["severity"] == "error"]
            self.assertEqual(errors, [])
            self.assertIn("vitest run", (root / "frontend/package.json").read_text())
            self.assertEqual(detect_templates("Tech Stack: React + Vite + Tailwind", False), ["react-vite", "tailwind"])

    def test_case_mismatch_alias_and_missing_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fe = root / "frontend"
            (fe / "src/components").mkdir(parents=True)
            (fe / "package.json").write_text(PKG)
            (fe / "vite.config.js").write_text(VITE)
            (fe / "index.html").write_text('<script type="module" src="/src/main.jsx"></script>')
            (fe / "src/main.jsx").write_text("import axios from 'axios';\nimport App from '@/App';\nimport x from './components/button';\n")
            (fe / "src/components/Button.jsx").write_text("export default function Button() { return null; }\n")
            codes = {i["code"] for i in check_frontend(root)}
            self.assertIn("missing-dependency", codes)
            self.assertIn("alias-missing", codes)
            import os
            if os.path.normcase("A") == "a":  # Windows: file exists case-insensitively
                self.assertIn("case-mismatch", codes)
            else:
                self.assertIn("missing-module", codes)

    def test_build_output_paths_are_mapped_to_project_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "frontend/src").mkdir(parents=True)
            (root / "frontend/src/App.jsx").write_text("x")
            out = '[vite]: Rollup failed to resolve import "./Missing" from "src/App.jsx".'
            self.assertEqual(paths_in_build_output(out, root), ["frontend/src/App.jsx"])


class TestFrontendGateInPipeline(unittest.TestCase):
    def test_gate_autofixes_then_routes_remaining_errors_to_owning_agents(self) -> None:
        shell_scope = ["frontend/package.json", "frontend/vite.config.js", "frontend/src/index.html",
                       "frontend/src/main.jsx", "frontend/src/App.jsx", "frontend/src/styles/"]
        plan = {"tasks": [
            {"id": "T1", "title": "App shell", "role": "frontend-shell", "tier": "standard", "scope": shell_scope, "depends_on": [], "description": "shell"},
            {"id": "T2", "title": "Calculator UI", "role": "frontend-ui", "tier": "standard", "scope": ["frontend/src/components/"], "depends_on": ["T1"], "description": "ui"},
        ]}
        t1_files = [
            {"path": "frontend/package.json", "content": PKG}, {"path": "frontend/vite.config.js", "content": VITE},
            {"path": "frontend/src/index.html", "content": '<div id="root"></div><script type="module" src="./main.jsx"></script>'},
            {"path": "frontend/src/main.jsx", "content": MAIN}, {"path": "frontend/src/styles/main.css", "content": TW_CSS},
        ]
        t2_files = [{"path": f"frontend/src/components/{n}.js", "content": c}
                    for n, c in (("Calculator", CALC), ("Button", BUTTON), ("Display", DISPLAY))]
        client = ScriptedClient({
            "planner": [j(plan)],
            "T1": [j({"action": "write_files", "files": t1_files}), complete_task("shell"),
                   # reopened by the gate: App.jsx was never created
                   write("frontend/src/App.jsx", "import Calculator from './components/Calculator';\n"
                         "export default function App() {\n  return <Calculator />;\n}\n"), complete_task("added App")],
            "T2": [j({"action": "write_files", "files": t2_files}), complete_task("ui"),
                   # reopened by the gate: wrong named import (file was auto-renamed to .jsx)
                   j({"action": "edit_file", "path": "frontend/src/components/Calculator.jsx",
                      "edits": [{"search": "import { Display } from './Display';", "replace": "import Display from './Display';"}]}),
                   complete_task("fixed import")],
        })
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            orch = MultiAgentOrchestrator(client=client, model="m", runs_dir=Path(tmp) / "runs",  # type: ignore[arg-type]
                                          projects_root=Path(tmp) / "Projects", input_fn=no_input, out=out,
                                          settings=settings(AUTO_CHECKS="false"))
            ctx = orch.run_new("calculator")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            root = Path(ctx.project_path)
            self.assertEqual([i for i in check_frontend(root) if i["severity"] == "error"], [])
            self.assertTrue((root / "frontend/index.html").is_file())
            self.assertTrue((root / "frontend/src/App.jsx").is_file())
            self.assertTrue((root / "frontend/src/components/Calculator.jsx").is_file())
            self.assertEqual(ctx.task("T1")["result"]["notes"], "added App")
            self.assertEqual(ctx.task("T2")["result"]["notes"], "fixed import")
            report = ctx.frontend_report
            self.assertEqual(report["remaining"], [])
            self.assertGreaterEqual(len(report["auto_fixed"]), 7)
            gate_msg = [m["content"] for m in ctx.task("T1")["messages"] if "FRONTEND INTEGRITY GATE" in m["content"]][0]
            self.assertIn("App.jsx does not exist", gate_msg)
            self.assertIn("AUTOMATIC FRONTEND GATE", client.calls_for("integrator")[0][1]["content"])
            self.assertIn("auto-fixed", out.getvalue())

    def test_per_task_check_sends_jsx_in_js_back_and_rename_file_fixes_it(self) -> None:
        plan = {"tasks": [{"id": "T1", "title": "UI", "role": "frontend-ui", "tier": "standard",
                           "scope": ["frontend/"], "depends_on": [], "description": "ui"}]}
        client = ScriptedClient({
            "planner": [j(plan)],
            "T1": [
                j({"action": "write_files", "files": [
                    {"path": "frontend/package.json", "content": PKG}, {"path": "frontend/vite.config.js", "content": VITE},
                    {"path": "frontend/index.html", "content": '<div id="root"></div><script type="module" src="/src/main.jsx"></script>'},
                    {"path": "frontend/src/main.jsx", "content": MAIN.replace("'./App'", "'./App.jsx'")},
                    {"path": "frontend/src/App.js", "content": "export default function App() { return <h1>Hi</h1>; }\n"},
                ]}),
                complete_task(),
                j({"action": "rename_file", "path": "frontend/src/App.js", "to": "frontend/src/App.jsx"}),
                complete_task("renamed"),
            ],
        })
        with tempfile.TemporaryDirectory() as tmp:
            orch = MultiAgentOrchestrator(client=client, model="m", runs_dir=Path(tmp) / "runs",  # type: ignore[arg-type]
                                          projects_root=Path(tmp) / "Projects", input_fn=no_input, out=io.StringIO(),
                                          settings=settings())
            ctx = orch.run_new("app")
            feedback = " ".join(m["content"] for m in ctx.task("T1")["messages"] if m["role"] == "user")
            self.assertIn("contains JSX but has a .js extension", feedback)
            self.assertEqual(ctx.task("T1")["result"]["notes"], "renamed")
            self.assertIn("frontend/src/App.jsx", ctx.task("T1")["ledger"]["files"])
            self.assertFalse((Path(ctx.project_path) / "frontend/src/App.js").exists())

    def test_conventions_injected_for_frontend_agents_only(self) -> None:
        spec = SPEC + "\n## 5. Tech Stack\n- React + Vite\n- FastAPI\n"
        plan = {"tasks": [
            {"id": "T1", "title": "API", "role": "backend-api", "tier": "standard", "scope": ["backend/"], "depends_on": [], "description": "a"},
            {"id": "T2", "title": "UI", "role": "frontend-ui", "tier": "standard", "scope": ["frontend/src/components/"], "depends_on": [], "description": "b"},
        ]}
        client = ScriptedClient({"spec": [spec], "planner": [j(plan)]})
        with tempfile.TemporaryDirectory() as tmp:
            orch = MultiAgentOrchestrator(client=client, model="m", runs_dir=Path(tmp) / "runs",  # type: ignore[arg-type]
                                          projects_root=Path(tmp) / "Projects", input_fn=no_input, out=io.StringIO(),
                                          settings=settings(SCAFFOLD_TEMPLATES="true"))
            orch.run_new("app")
        self.assertNotIn("React + Vite project rules", client.calls_for("T1")[0][0]["content"])
        t2_system = client.calls_for("T2")[0][0]["content"]
        self.assertIn("React + Vite project rules", t2_system)
        self.assertIn("Do NOT use Tailwind", t2_system)
        self.assertIn("Frontend planning rules", client.calls_for("planner")[0][0]["content"])
        self.assertIn("React + Vite project rules", client.calls_for("integrator")[0][0]["content"])
        self.assertIn("Tailwind CSS is installed", react_vite_conventions(True))
        self.assertIn("rename_file", build_specialist_prompt("ui", "T1", ["frontend/"]))


class TestTimeoutsAndConcurrency(unittest.TestCase):
    def test_gate_limits_inflight_and_waits_without_timeout(self) -> None:
        gate = ConcurrencyGate(1)
        gate.acquire()
        order: list[str] = []

        def second() -> None:
            waited = gate.acquire()
            order.append(f"second after {waited:.1f}s")
            gate.release()

        t = threading.Thread(target=second)
        t.start()
        time.sleep(0.3)
        self.assertEqual(order, [])
        gate.release()
        t.join(2)
        self.assertEqual(len(order), 1)
        gate.acquire()
        with self.assertRaises(OllamaCancelledError):
            gate.acquire(should_abort=lambda: True)

    def test_timeout_halves_concurrency_and_retries_instead_of_failing(self) -> None:
        class FlakyClient(ScriptedClient):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.failed = False

            def chat_stream(self, model, messages, **kwargs):
                if self.agent_of(messages) == "T1" and not self.failed:
                    self.failed = True
                    raise OllamaError("Request to Ollama at http://localhost:11434 timed out after 600s.")
                return super().chat_stream(model, messages, **kwargs)

        client = FlakyClient({"T1": [write("backend/a.py", "a = 1\n"), complete_task("ok")]})
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            orch = MultiAgentOrchestrator(client=client, model="m", runs_dir=Path(tmp) / "runs",  # type: ignore[arg-type]
                                          projects_root=Path(tmp) / "Projects", input_fn=no_input, out=out,
                                          settings=settings(LLM_MAX_INFLIGHT="4"))
            ctx = orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            self.assertEqual(ctx.task("T1")["status"], "done")
            self.assertEqual(orch._gates["m"].limit, 2)
            self.assertIn("limiting to 2 concurrent request(s)", out.getvalue())

    def test_auto_inflight_uses_ollama_num_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = MultiAgentOrchestrator(client=ScriptedClient(), model="m", runs_dir=Path(tmp) / "r",  # type: ignore[arg-type]
                                          projects_root=Path(tmp) / "p", input_fn=no_input, out=io.StringIO(),
                                          settings=settings(OLLAMA_NUM_PARALLEL="2", AGENTS_MAX_PARALLEL="6"))
            self.assertEqual(orch._configured_inflight(), 2)
            self.assertEqual(orch._timeouts(), (1800.0, 300.0))

    def test_client_uses_first_token_timeout_then_detects_stalls(self) -> None:
        seen = []

        class Stalling:
            def __init__(self):
                self.lines = [json.dumps({"message": {"content": "{"}, "done": False}).encode() + b"\n"]

            def __iter__(self):
                yield from self.lines
                raise TimeoutError("read timed out")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake(req, timeout=None):
            seen.append(timeout)
            return Stalling()

        client = OllamaClient(timeout=600)
        with patch("urllib.request.urlopen", side_effect=fake):
            with self.assertRaises(OllamaStallError):
                list(client.chat_stream("m", [{"role": "user", "content": "x"}], first_token_timeout=1800, stream_timeout=300))
        self.assertEqual(seen, [1800])


if __name__ == "__main__":
    unittest.main()
