"""Tests for .env configuration, per-agent model routing, and the speed/quality features."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.agents.config import ModelRouter, Settings, parse_env_file, parse_model_spec
from src.agents.graph.orchestrator import MultiAgentOrchestrator
from src.agents.graph.planning import critical_path_weights, infer_tier, validate_plan
from src.agents.llm.ollama_client import OllamaClient
from src.agents.observability.tracker import WorkflowPhase
from src.agents.prompts.agents import build_integrator_prompt, build_specialist_prompt
from src.agents.tools.checks import contract_check, static_check_files
from src.agents.tools.templates import detect_templates
from src.agents.tools.workspace import ProjectWorkspace
from tests.test_orchestrator import SPEC, ScriptedClient, complete_task, j, no_input, write

REPO_ROOT = Path(__file__).resolve().parents[1]


def settings(**values: str) -> Settings:
    base = {"FRONTEND_BUILD_CHECK": "false"}  # no npm/network inside unit tests
    base.update({k: str(v) for k, v in values.items()})
    return Settings(env_file=None, environ=base)


def make_orch(client: ScriptedClient, tmp: str, cfg: Settings, **kw) -> tuple[MultiAgentOrchestrator, io.StringIO]:
    out = io.StringIO()
    orch = MultiAgentOrchestrator(
        client=client, model="fallback-model", runs_dir=Path(tmp) / "runs",
        projects_root=Path(tmp) / "Projects", input_fn=no_input, out=out, settings=cfg, **kw,
    )
    return orch, out


class TestSettings(unittest.TestCase):
    def test_env_file_parsing_precedence_and_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text(
                "# comment\nexport MODEL_DEFAULT=qwen3-coder:30b   # inline\nAGENTS_MAX_PARALLEL=3\n"
                "LLM_THINK=false\nMODEL_PLANNER='qwen3:4b'\nLLM_KEEP_ALIVE=30m\nTHINK_INCEPTEO=true\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_env_file(env)["MODEL_DEFAULT"], "qwen3-coder:30b")
            cfg = Settings(env_file=env, environ={"AGENTS_MAX_PARALLEL": "6"}, overrides={"AGENT_MAX_STEPS": 9})
            self.assertEqual(cfg.get_int("AGENTS_MAX_PARALLEL"), 6)          # env beats .env
            self.assertEqual(cfg.source_of("AGENTS_MAX_PARALLEL"), "env")
            self.assertEqual(cfg.get_int("AGENT_MAX_STEPS"), 9)              # CLI beats all
            self.assertEqual(cfg.get("MODEL_PLANNER"), "qwen3:4b")
            self.assertEqual(cfg.get_int("INTEGRATOR_MAX_STEPS"), 32)        # built-in default
            self.assertIs(cfg.think_for("planner"), False)
            self.assertIs(cfg.think_for("incepteo"), True)
            self.assertEqual(cfg.keep_alive(), "30m")
            self.assertFalse(cfg.reload_if_changed())
            time.sleep(0.05)
            env.write_text("MODEL_PLANNER=qwen3:8b\nLLM_KEEP_ALIVE=-1\n", encoding="utf-8")
            os.utime(env, (time.time() + 5, time.time() + 5))
            self.assertTrue(cfg.reload_if_changed())
            self.assertEqual(cfg.get("MODEL_PLANNER"), "qwen3:8b")
            self.assertEqual(cfg.keep_alive(), -1)

    def test_env_example_is_valid_and_documents_every_setting(self) -> None:
        values = parse_env_file(REPO_ROOT / ".env.example")
        self.assertEqual(values["MODEL_TIER_LIGHT"], "qwen3:4b")
        text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        from src.agents.config import DEFAULTS
        for key in DEFAULTS:
            self.assertIn(key, text, key)


class TestModelRouter(unittest.TestCase):
    def test_resolution_order_role_tier_type_default_and_hosts(self) -> None:
        cfg = settings(
            MODEL_DEFAULT="big", MODEL_PLANNER="small", MODEL_SPECIALIST="coder",
            MODEL_TIER_LIGHT="small", MODEL_TIER_HEAVY="huge@http://gpu2:11434",
            MODEL_ROLE_RULES="docs*=tiny; tests*=tester",
        )
        r = ModelRouter(cfg, fallback_model="cli")
        self.assertEqual(r.resolve("planner").model, "small")
        self.assertEqual(r.resolve("integrator").model, "big")                     # falls to default
        self.assertEqual(r.resolve("specialist", "docs-writer", "heavy").model, "tiny")  # role rule first
        self.assertEqual(r.resolve("specialist", "frontend-ui", "light").model, "small")
        heavy = r.resolve("specialist", "auth", "heavy")
        self.assertEqual((heavy.model, heavy.host), ("huge", "http://gpu2:11434"))
        self.assertEqual(r.resolve("specialist", "frontend-ui", "standard").model, "coder")  # no standard tier set
        self.assertEqual(r.resolve("specialist", "frontend-ui", "light", escalation=1).model, "coder")
        self.assertEqual(r.resolve("specialist", "docs-writer", "light", escalation=1).model, "coder")  # escalation skips role rule
        self.assertTrue(r.can_escalate("light", 0, r.resolve("specialist", "x", "light")))
        self.assertIn("planner", r.describe())
        self.assertEqual(ModelRouter(settings(), fallback_model="cli").resolve("specialist").model, "cli")

    def test_pool_round_robin_and_spec_parsing(self) -> None:
        r = ModelRouter(settings(MODEL_SPECIALIST_POOL="a@http://h1:1, b@http://h2:2"), "x")
        picks = [r.resolve("specialist", "fe").label for _ in range(4)]
        self.assertEqual(picks, ["a@http://h1:1", "b@http://h2:2", "a@http://h1:1", "b@http://h2:2"])
        self.assertEqual(parse_model_spec("qwen3:4b").model, "qwen3:4b")
        self.assertIsNone(parse_model_spec("  "))


class TestRoutingInPipeline(unittest.TestCase):
    def test_each_agent_uses_its_configured_model_and_failed_tasks_escalate(self) -> None:
        cfg = settings(
            MODEL_DEFAULT="default-m", MODEL_INCEPTEO="ba-m", MODEL_PLANNER="plan-m",
            MODEL_INTEGRATOR="int-m", MODEL_TIER_LIGHT="light-m", MODEL_TIER_STANDARD="std-m",
            MODEL_TIER_HEAVY="heavy-m", SCAFFOLD_TEMPLATES="false",
        )
        plan = {"tasks": [
            {"id": "T1", "title": "Docs", "role": "docs", "tier": "light", "scope": ["docs/"], "depends_on": [], "description": "d"},
            {"id": "T2", "title": "Auth", "role": "auth", "tier": "heavy", "scope": ["backend/"], "depends_on": [], "description": "a"},
        ]}
        client = ScriptedClient({
            "planner": [j(plan)],
            # T1 produces garbage on the light model -> auto-fails -> escalates to std-m and succeeds.
            "T1": ["x", "y", "z", write("docs/guide.md", "# Guide"), complete_task()],
            "T2": [write("backend/auth.py", "x = 1\n"), complete_task()],
        })
        with tempfile.TemporaryDirectory() as tmp:
            orch, out = make_orch(client, tmp, cfg)
            ctx = orch.run_new("app")
            self.assertEqual(ctx.phase, WorkflowPhase.COMPLETED)
            models = {}
            for agent, model in client.models:
                models.setdefault(agent, []).append(model)
            self.assertEqual(set(models["spec"]), {"ba-m"})
            self.assertEqual(set(models["planner"]), {"plan-m"})
            self.assertEqual(set(models["integrator"]), {"int-m"})
            self.assertEqual(set(models["T2"]), {"heavy-m"})
            self.assertEqual(models["T1"][:3], ["light-m"] * 3)
            self.assertEqual(set(models["T1"][3:]), {"std-m"})
            self.assertEqual(ctx.task("T1")["status"], "done")
            self.assertEqual(ctx.task("T1")["escalation"], 1)
            self.assertIn("escalating to std-m", out.getvalue())

    def test_think_keep_alive_schema_and_options_reach_the_client(self) -> None:
        cfg = settings(LLM_THINK="false", THINK_INCEPTEO="true", LLM_KEEP_ALIVE="-1", LLM_NUM_CTX="4096",
                       SCAFFOLD_TEMPLATES="false")
        client = ScriptedClient()
        with tempfile.TemporaryDirectory() as tmp:
            orch, _ = make_orch(client, tmp, cfg)
            orch.run_new("app")
        by_agent = {}
        for agent, kw in client.kwargs:
            by_agent.setdefault(agent, kw)
        self.assertIs(by_agent["planner"]["think"], False)
        self.assertIs(by_agent["spec"]["think"], True)
        self.assertEqual(by_agent["T1"]["keep_alive"], -1)
        self.assertIsInstance(by_agent["planner"]["response_format"], dict)
        self.assertIn("tasks", by_agent["planner"]["response_format"]["properties"])
        self.assertIn("edit_file", by_agent["T1"]["response_format"]["properties"]["action"]["enum"])
        self.assertEqual(by_agent["T1"]["options"]["num_ctx"], 4096)
        self.assertEqual(by_agent["T1"]["options"]["temperature"], 0.2)
        cfg2 = settings(LLM_JSON_SCHEMA="false", SCAFFOLD_TEMPLATES="false")
        client2 = ScriptedClient()
        with tempfile.TemporaryDirectory() as tmp:
            orch, _ = make_orch(client2, tmp, cfg2)
            orch.run_new("app")
        self.assertEqual(dict(client2.kwargs)["planner"]["response_format"], "json")

    def test_env_change_mid_run_applies_to_newly_started_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("MODEL_SPECIALIST=old-m\nSCAFFOLD_TEMPLATES=false\n", encoding="utf-8")
            cfg = Settings(env_file=env, environ={})
            plan = {"tasks": [
                {"id": "T1", "title": "A", "role": "backend", "tier": "standard", "scope": ["backend/"], "depends_on": [], "description": "a"},
                {"id": "T2", "title": "B", "role": "frontend", "tier": "standard", "scope": ["frontend/"], "depends_on": ["T1"], "description": "b"},
            ]}

            def edit_env_then_finish() -> str:
                env.write_text("MODEL_SPECIALIST=new-m\nSCAFFOLD_TEMPLATES=false\n", encoding="utf-8")
                os.utime(env, (time.time() + 10, time.time() + 10))
                return complete_task()

            client = ScriptedClient({"planner": [j(plan)], "T1": [write("backend/a.py", "a=1\n"), edit_env_then_finish]})
            orch, out = make_orch(client, tmp, cfg)
            ctx = orch.run_new("app")
            self.assertEqual(ctx.task("T1")["model"], "old-m")
            self.assertEqual(ctx.task("T2")["model"], "new-m")
            self.assertIn(".env changed -> reloaded", out.getvalue())


class TestFasterAgentLoop(unittest.TestCase):
    def _single_task_run(self, task_script, cfg=None, role="backend-api", scope="backend/"):
        plan = {"tasks": [{"id": "T1", "title": "X", "role": role, "tier": "standard", "scope": [scope], "depends_on": [], "description": "x"}]}
        client = ScriptedClient({"planner": [j(plan)], "T1": task_script})
        tmp = tempfile.TemporaryDirectory()
        orch, out = make_orch(client, tmp.name, cfg or settings(SCAFFOLD_TEMPLATES="false"))
        ctx = orch.run_new("app")
        return ctx, client, out, tmp, orch

    def test_single_turn_completion(self) -> None:
        done = j({"action": "write_files", "files": [{"path": "backend/app.py", "content": "x = 1\n"}],
                  "done": True, "files_created": ["backend/app.py"], "interfaces": "x", "notes": "one turn"})
        ctx, client, out, tmp, _ = self._single_task_run([done])
        try:
            self.assertEqual(len(client.calls_for("T1")), 1)
            self.assertEqual(ctx.task("T1")["result"]["notes"], "one turn")
            self.assertIn("single-turn completion", out.getvalue())
        finally:
            tmp.cleanup()

    def test_edit_file_patch_mode_and_auto_check_send_back_for_fix(self) -> None:
        bad = j({"action": "write_files", "files": [{"path": "backend/app.py", "content": "def f(:\n    return 1\n"}], "done": True})
        not_found = j({"action": "edit_file", "path": "backend/app.py", "edits": [{"search": "nope", "replace": "x"}]})
        fix = j({"action": "edit_file", "path": "backend/app.py", "edits": [{"search": "def f(:", "replace": "def f():"}], "done": True, "notes": "fixed"})
        ctx, client, out, tmp, orch = self._single_task_run([bad, not_found, fix])
        try:
            feedback = " ".join(m["content"] for m in ctx.task("T1")["messages"] if m["role"] == "user")
            self.assertIn("auto_check_failed", feedback)
            self.assertIn("search text not found", feedback)
            self.assertEqual((Path(ctx.project_path) / "backend/app.py").read_text(), "def f():\n    return 1\n")
            self.assertEqual(ctx.task("T1")["result"]["notes"], "fixed")
            self.assertEqual(len(client.calls_for("T1")), 3)
        finally:
            tmp.cleanup()

    def test_auto_check_is_bounded_and_failures_reach_the_integrator(self) -> None:
        bad = j({"action": "write_files", "files": [{"path": "backend/app.py", "content": "def f(:\n"}], "done": True})
        cfg = settings(SCAFFOLD_TEMPLATES="false", AUTO_CHECK_ROUNDS="1")
        ctx, client, out, tmp, _ = self._single_task_run([bad, complete_task(), complete_task()], cfg)
        try:
            self.assertEqual(ctx.task("T1")["status"], "done")
            self.assertIn("Unresolved syntax-check failures", ctx.task("T1")["result"]["notes"])
            self.assertIn("Unresolved syntax-check", client.calls_for("integrator")[0][1]["content"])
        finally:
            tmp.cleanup()

    def test_prefix_cache_window_keeps_earlier_messages_stable(self) -> None:
        client = ScriptedClient()
        with tempfile.TemporaryDirectory() as tmp:
            orch, _ = make_orch(client, tmp, settings())
            state = {"messages": [{"role": "user", "content": "BRIEF"}], "ledger": {}}
            windows = []
            for i in range(6):
                state["messages"].append({"role": "assistant", "content": f"action {i}"})
                state["messages"].append({"role": "user", "content": f"result {i} " + "x" * 2000})
                windows.append(orch._build_window(state, f"LEDGER {i}", []))
            prev, cur = windows[-2], windows[-1]
            self.assertEqual(prev[:-1], cur[: len(prev) - 1])  # identical prefix -> KV cache reuse
            self.assertTrue(cur[-1]["content"].endswith("LEDGER 5"))
            for i in range(40):  # long histories compact occasionally, not every turn
                state["messages"].append({"role": "assistant", "content": f"a{i}"})
                state["messages"].append({"role": "user", "content": f"r{i}"})
            w = orch._build_window(state, "L", [])
            self.assertLessEqual(len(w), 3 * orch.WINDOW + 2)
            self.assertEqual(w[0]["content"], "BRIEF")

    def test_metrics_are_collected_and_saved(self) -> None:
        ctx, client, out, tmp, orch = self._single_task_run([write("backend/a.py", "a=1\n"), complete_task()])
        try:
            summary = orch.metrics.summary()
            self.assertIn("T1", summary["agents"])
            self.assertIn("integrator", summary["agents"])
            self.assertGreaterEqual(summary["agents"]["T1"]["calls"], 2)
            path = orch.store.runs_dir / f"{ctx.run_id}.metrics.json"
            self.assertTrue(path.is_file())
            self.assertIn("PERFORMANCE", out.getvalue())
        finally:
            tmp.cleanup()


class TestSchedulingTemplatesChecks(unittest.TestCase):
    def test_critical_path_starts_the_longest_chain_first(self) -> None:
        plan = {"tasks": [
            {"id": "T1", "title": "leaf", "role": "docs", "tier": "light", "scope": ["docs/"], "depends_on": [], "description": "x"},
            {"id": "T2", "title": "root", "role": "backend", "tier": "standard", "scope": ["backend/core/"], "depends_on": [], "description": "x"},
            {"id": "T3", "title": "mid", "role": "backend", "tier": "standard", "scope": ["backend/api/"], "depends_on": ["T2"], "description": "x"},
            {"id": "T4", "title": "end", "role": "frontend", "tier": "heavy", "scope": ["frontend/"], "depends_on": ["T3"], "description": "x"},
        ]}
        tasks, _ = validate_plan(plan["tasks"], True)
        w = critical_path_weights(tasks)
        self.assertGreater(w["T2"], w["T1"])
        client = ScriptedClient({"planner": [j(plan)]})
        with tempfile.TemporaryDirectory() as tmp:
            orch, _ = make_orch(client, tmp, settings(SCAFFOLD_TEMPLATES="false"), max_parallel=1)
            orch.run_new("app")
        order = [a for a, _ in client.calls if a.startswith("T")]
        self.assertEqual(order[0], "T2")
        self.assertEqual(infer_tier("docs-writer"), "light")
        self.assertEqual(infer_tier("auth-service"), "heavy")
        self.assertEqual(infer_tier("x", "complex"), "heavy")

    def test_scaffold_templates_applied_once_and_told_to_planner(self) -> None:
        spec = SPEC + "\n## 5. Tech Stack\n- React + Vite\n- FastAPI\n## 6. Folder Structure\n"
        client = ScriptedClient({"spec": [spec]})
        with tempfile.TemporaryDirectory() as tmp:
            orch, out = make_orch(client, tmp, settings())
            ctx = orch.run_new("app")
            root = Path(ctx.project_path)
            for rel in ("frontend/package.json", "frontend/src/api/client.js", "backend/app/main.py", "backend/requirements.txt"):
                self.assertTrue((root / rel).is_file(), rel)
            self.assertEqual(ctx.scaffold["templates"], ["react-vite", "fastapi"])
            planner_system = client.calls_for("planner")[0][0]["content"]
            self.assertIn("Existing scaffold", planner_system)
            self.assertIn("Contract-first", planner_system)
            self.assertIn("starter file(s) written instantly", out.getvalue())
        self.assertEqual(detect_templates("Tech Stack: Next.js, Express", True), ["express"])
        self.assertEqual(detect_templates("Tech Stack: Vue 3", False), [])

    def test_static_and_contract_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = ProjectWorkspace(Path(tmp) / "App")
            ws.write_file("backend/app/routes.py",
                          "from fastapi import APIRouter\nrouter = APIRouter(prefix='/api/items')\n"
                          "@router.get('/')\ndef a(): pass\n@router.post('/')\ndef b(): pass\n"
                          "@router.delete('/{item_id}')\ndef c(item_id: int): pass\n")
            ws.write_file("frontend/src/api.js",
                          "export const list = () => fetch(`${API}/api/items`);\n"
                          "export const del = (id) => fetch(`${API}/api/items/${id}`, { method: 'DELETE' });\n"
                          "export const bad = () => axios.get('/api/users');\n")
            ws.write_file("backend/broken.py", "def x(:\n")
            ws.write_file("frontend/data.json", "{bad json}")
            spec = "| GET | /api/items |\n| POST | /api/items |\n| PUT | /api/items/{id} |"
            report = contract_check(ws.project_root, spec)
            self.assertFalse(report["ok"])
            self.assertEqual([c["path"] for c in report["frontend_calls_without_backend_route"]], ["/api/users"])
            self.assertEqual([(e["method"], e["path"]) for e in report["spec_endpoints_not_implemented"]], [("PUT", "/api/items/{}")])
            failures = {f["path"] for f in static_check_files(ws.project_root, ["backend/broken.py", "frontend/data.json", "backend/app/routes.py"])}
            self.assertEqual(failures, {"backend/broken.py", "frontend/data.json"})

    def test_prompts_reflect_edit_mode_and_single_turn(self) -> None:
        self.assertIn("edit_file", build_specialist_prompt("ui", "T1", ["frontend/"]))
        self.assertIn('"done": true', build_specialist_prompt("ui", "T1", ["frontend/"]))
        plain = build_specialist_prompt("ui", "T1", ["frontend/"], edit_mode="full", single_turn=False)
        self.assertNotIn("edit_file", plain)
        self.assertNotIn('"done": true', plain)
        self.assertIn("edit_file", build_integrator_prompt("patch"))
        self.assertNotIn("edit_file", build_integrator_prompt("full"))


class _Resp:
    def __init__(self, body: str) -> None:
        self._b = body.encode()

    def read(self) -> bytes:
        return self._b

    def __iter__(self):
        yield from self._b.splitlines(keepends=True)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestClientFeatures(unittest.TestCase):
    def test_think_and_schema_fall_back_when_unsupported_and_stats_are_captured(self) -> None:
        payloads = []
        body = "\n".join([
            json.dumps({"message": {"content": "{}"}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True, "eval_count": 7, "eval_duration": 10**9, "load_duration": 5}),
        ])

        def fake(req, timeout=None):
            data = json.loads(req.data.decode())
            payloads.append(data)
            if "think" in data:
                raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b'{"error":"llama3.2 does not support thinking"}'))
            return _Resp(body)

        client = OllamaClient()
        stats: dict = {}
        with patch("urllib.request.urlopen", side_effect=fake):
            out = "".join(client.chat_stream("llama3.2", [{"role": "user", "content": "x"}], think=False,
                                             keep_alive=-1, response_format={"type": "object"}, stats=stats))
            self.assertEqual(out, "{}")
            "".join(client.chat_stream("llama3.2", [{"role": "user", "content": "x"}], think=False))
        self.assertIn("think", payloads[0])
        self.assertNotIn("think", payloads[1])
        self.assertNotIn("think", payloads[2])  # remembered per model
        self.assertEqual(payloads[1]["keep_alive"], -1)
        self.assertEqual(payloads[1]["format"], {"type": "object"})
        self.assertEqual(stats["eval_count"], 7)

    def test_warmup_and_running_models(self) -> None:
        client = OllamaClient()
        with patch("urllib.request.urlopen", return_value=_Resp("{}")) as m:
            self.assertTrue(client.warmup("qwen3:4b", keep_alive=-1))
            sent = json.loads(m.call_args[0][0].data.decode())
            self.assertEqual((sent["messages"], sent["keep_alive"]), ([], -1))
        with patch("urllib.request.urlopen", return_value=_Resp(json.dumps({"models": [{"name": "a", "size": 10, "size_vram": 5}]}))):
            self.assertEqual(client.list_running()[0]["size_vram"], 5)


if __name__ == "__main__":
    unittest.main()
