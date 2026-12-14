"""Unit tests for Ollama client, hardcoded prompts, and terminal chat CLI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.agents.chat import (
    ChatSession,
    handle_command,
    main,
    run_chat_loop,
    select_model_interactively,
)
from src.agents.llm.ollama_client import (
    DEFAULT_OLLAMA_OPTIONS,
    DEFAULT_OLLAMA_TIMEOUT,
    OllamaCancelledError,
    OllamaClient,
    OllamaError,
    OllamaRepetitionError,
    RepetitionGuard,
    normalize_host,
    resolve_timeout,
)
from src.agents.prompts.system import (
    DEFAULT_PROMPT_NAME,
    SYSTEM_PROMPTS,
    get_available_prompts,
    resolve_system_prompt,
)


class FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, body: str) -> None:
        self._bytes = body.encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __iter__(self):
        for line in self._bytes.splitlines(keepends=True):
            yield line

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestOllamaClient(unittest.TestCase):
    def test_normalize_host(self) -> None:
        self.assertEqual(normalize_host("localhost:11434"), "http://localhost:11434")
        self.assertEqual(
            normalize_host("https://example.com:11434/"),
            "https://example.com:11434",
        )

    def test_list_models(self) -> None:
        payload = json.dumps({"models": [{"name": "llama3.2"}, {"name": "qwen2.5"}]})
        client = OllamaClient(host="http://localhost:11434")
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(payload)):
            self.assertEqual(client.list_models(), ["llama3.2", "qwen2.5"])

    def test_chat_stream_yields_chunks(self) -> None:
        ndjson = "\n".join(
            [
                json.dumps({"message": {"role": "assistant", "content": "Hello"}, "done": False}),
                json.dumps({"message": {"role": "assistant", "content": " world"}, "done": True}),
            ]
        )
        client = OllamaClient()
        captured_requests = []

        def fake_urlopen(req, timeout=None):
            captured_requests.append(json.loads(req.data.decode("utf-8")))
            return FakeHTTPResponse(ndjson)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            chunks = list(
                client.chat_stream(
                    "llama3.2",
                    [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Hi"},
                    ],
                )
            )

        self.assertEqual(chunks, ["Hello", " world"])
        self.assertTrue(captured_requests[0]["stream"])
        self.assertEqual(captured_requests[0]["messages"][0]["role"], "system")
        self.assertEqual(captured_requests[0]["options"], DEFAULT_OLLAMA_OPTIONS)

    def test_chat_stream_breaks_file_tree_repetition_loop(self) -> None:
        repeated_lines = [
            json.dumps({"message": {"role": "assistant", "content": "Projects/App/\n"}, "done": False}),
        ] + [
            json.dumps({"message": {"role": "assistant", "content": "├── utils/helper_module.py\n"}, "done": False})
            for _ in range(10)
        ]
        ndjson = "\n".join(repeated_lines)
        client = OllamaClient()
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(ndjson)):
            with self.assertRaises(OllamaRepetitionError) as ctx:
                list(client.chat_stream("qwen3:1.7b", [{"role": "user", "content": "Plan"}]))
        self.assertIn("Projects/App/", ctx.exception.partial_text)

    def test_repetition_guard_allows_normal_lines_and_catches_loops(self) -> None:
        guard = RepetitionGuard()
        for line in ("---\n", "---\n", "---\n", "---\n", "---\n"):
            self.assertIsNone(guard.feed(line))
        loop_reason = None
        for _ in range(6):
            loop_reason = guard.feed("│   ├── repeated_component.tsx\n")
            if loop_reason:
                break
        self.assertIsNotNone(loop_reason)

    def test_json_format_payload_and_stop_signal(self) -> None:
        ndjson = "\n".join(
            json.dumps({"message": {"role": "assistant", "content": c}, "done": False}) for c in ["{", "}", " "]
        )
        captured = []

        def fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            return FakeHTTPResponse(ndjson)

        client = OllamaClient()
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertEqual("".join(client.chat_stream("m", [{"role": "user", "content": "x"}], response_format="json")), "{} ")
        self.assertEqual(captured[0]["format"], "json")
        self.assertIn("num_ctx", captured[0]["options"])
        calls = iter([False, True])
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(ndjson)):
            with self.assertRaises(OllamaCancelledError):
                list(client.chat_stream("m", [{"role": "user", "content": "x"}], should_stop=lambda: next(calls)))

    def test_chat_non_streaming(self) -> None:
        body = json.dumps({"message": {"role": "assistant", "content": "Pong"}})
        client = OllamaClient()
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(body)):
            reply = client.chat("llama3.2", [{"role": "user", "content": "Ping"}])
        self.assertEqual(reply, "Pong")

    def test_connection_error_raises_ollama_error(self) -> None:
        client = OllamaClient()
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            with self.assertRaises(OllamaError) as ctx:
                client.list_models()
        self.assertIn("Could not connect to Ollama", str(ctx.exception))

    def test_resolve_timeout_and_timeout_errors(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            self.assertEqual(resolve_timeout(), DEFAULT_OLLAMA_TIMEOUT)
        with patch.dict("os.environ", {"OLLAMA_TIMEOUT": "900"}):
            self.assertEqual(resolve_timeout(), 900.0)
        with patch.dict("os.environ", {"OLLAMA_TIMEOUT": "0"}):
            self.assertIsNone(resolve_timeout())
        self.assertIsNone(resolve_timeout(0))

        client = OllamaClient(timeout=120.0)
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(OllamaError) as ctx:
                client.chat("llama3.2", [{"role": "user", "content": "Hi"}])
        self.assertIn("timed out", str(ctx.exception))

        class TimeoutMidStreamResponse(FakeHTTPResponse):
            def __iter__(self):
                yield json.dumps({"message": {"role": "assistant", "content": "Hi"}, "done": False}).encode("utf-8") + b"\n"
                raise TimeoutError("read timed out")

        with patch("urllib.request.urlopen", return_value=TimeoutMidStreamResponse("")):
            with self.assertRaises(OllamaError) as ctx2:
                list(client.chat_stream("llama3.2", [{"role": "user", "content": "Hi"}]))
        self.assertIn("timed out", str(ctx2.exception))


class TestSystemPromptResolution(unittest.TestCase):
    def test_hardcoded_team_prompts_exist(self) -> None:
        for key in ("incepteo", "incepteo_spec", "planner", "specialist", "integrator", "agent_01", "agent_03", "default"):
            self.assertIn(key, SYSTEM_PROMPTS)
        self.assertIn("IncepteoAI", SYSTEM_PROMPTS["incepteo"])
        self.assertIn("Business Analyst", SYSTEM_PROMPTS["incepteo"])
        self.assertIn("REQUIREMENT_UPDATE", SYSTEM_PROMPTS["incepteo"])
        self.assertIn("GLOBAL ENGINEERING STANDARDS", SYSTEM_PROMPTS["incepteo_spec"])
        self.assertIn("BACKEND_REQUIRED", SYSTEM_PROMPTS["incepteo_spec"])
        self.assertIn("Never ask the user questions", SYSTEM_PROMPTS["incepteo_spec"])
        self.assertIn("depends_on", SYSTEM_PROMPTS["planner"])
        self.assertIn("complete_task", SYSTEM_PROMPTS["specialist"])
        self.assertIn("delegate", SYSTEM_PROMPTS["integrator"])
        self.assertIn("RUNNING_LIVE", SYSTEM_PROMPTS["agent_03"])
        self.assertNotIn("APPROVE ->", SYSTEM_PROMPTS["incepteo_spec"])

    def test_default_hardcoded_prompt_resolves_directly(self) -> None:
        label, text = resolve_system_prompt()
        self.assertEqual(label, DEFAULT_PROMPT_NAME)
        self.assertEqual(text, SYSTEM_PROMPTS[DEFAULT_PROMPT_NAME])

    def test_named_hardcoded_prompt(self) -> None:
        label, text = resolve_system_prompt(prompt_name="planner")
        self.assertEqual(label, "planner")
        self.assertEqual(text, SYSTEM_PROMPTS["planner"])

    def test_unknown_prompt_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_system_prompt(prompt_name="does-not-exist")

    def test_discovers_txt_prompts_in_prompts_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "reviewer.txt").write_text("Review code strictly.\n", encoding="utf-8")
            prompts = get_available_prompts(prompts_dir=tmp_dir)
            self.assertEqual(prompts["reviewer"], "Review code strictly.")
            label, text = resolve_system_prompt(prompt_name="reviewer", prompts_dir=tmp_dir)
            self.assertEqual(label, "reviewer")
            self.assertEqual(text, "Review code strictly.")

    def test_cli_string_and_file_overrides(self) -> None:
        self.assertEqual(resolve_system_prompt(system="  Be concise. "), ("custom", "Be concise."))
        with tempfile.TemporaryDirectory() as tmp:
            prompt_path = Path(tmp) / "prompt.txt"
            prompt_path.write_text("You are a Python tutor.\n", encoding="utf-8")
            self.assertEqual(
                resolve_system_prompt(system_file=str(prompt_path)),
                ("prompt.txt", "You are a Python tutor."),
            )


class TestChatSessionAndCLI(unittest.TestCase):
    def test_select_model_shows_serial_numbers_and_validates_choice(self) -> None:
        payload = json.dumps(
            {"models": [{"name": "qwen3:1.7b"}, {"name": "llama3.2:latest"}]}
        )
        client = OllamaClient()
        out = io.StringIO()
        choices = iter(["9", "2"])
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(payload)):
            selected = select_model_interactively(
                client,
                input_fn=lambda _: next(choices),
                out=out,
            )
        self.assertEqual(selected, "llama3.2:latest")
        rendered = out.getvalue()
        self.assertIn("1. qwen3:1.7b", rendered)
        self.assertIn("2. llama3.2:latest", rendered)
        self.assertIn("Invalid Sl. No.", rendered)

    def test_select_model_falls_back_to_ollama_cli_when_http_unavailable(self) -> None:
        client = OllamaClient()
        out = io.StringIO()
        fake_proc = type(
            "Proc",
            (),
            {
                "returncode": 0,
                "stdout": "NAME            ID              SIZE      MODIFIED\nqwen3:1.7b      abc123          1.4 GB    2 hours ago\n",
            },
        )()
        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")),
            patch("subprocess.run", return_value=fake_proc),
        ):
            selected = select_model_interactively(
                client,
                input_fn=lambda _: "1",
                out=out,
            )
        self.assertEqual(selected, "qwen3:1.7b")
        self.assertIn("1. qwen3:1.7b", out.getvalue())

    def test_session_includes_system_prompt_and_history(self) -> None:
        ndjson = json.dumps(
            {"message": {"role": "assistant", "content": "42"}, "done": True}
        )
        client = OllamaClient()
        session = ChatSession(
            client=client,
            model="llama3.2",
            system_prompt="Answer only with numbers.",
            prompt_label="math",
            stream=True,
        )
        out = io.StringIO()
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(ndjson)):
            reply = session.ask("What is 6*7?", out=out)

        self.assertEqual(reply, "42")
        self.assertEqual(out.getvalue(), "42\n")
        self.assertEqual(
            session.build_messages(),
            [
                {"role": "system", "content": "Answer only with numbers."},
                {"role": "user", "content": "What is 6*7?"},
                {"role": "assistant", "content": "42"},
            ],
        )

    def test_failed_ask_rolls_back_user_message(self) -> None:
        client = OllamaClient()
        session = ChatSession(client=client, model="llama3.2", system_prompt="Sys")
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("down"),
        ):
            with self.assertRaises(OllamaError):
                session.ask("Hello", out=io.StringIO())
        self.assertEqual(session.history, [])

    def test_commands_and_chat_loop(self) -> None:
        client = OllamaClient()
        session = ChatSession(client=client, model="llama3.2", system_prompt="Initial", stream=False)
        out = io.StringIO()
        self.assertTrue(handle_command("/prompt integrator", session, out=out))
        self.assertEqual(session.prompt_label, "integrator")
        self.assertEqual(session.system_prompt, SYSTEM_PROMPTS["integrator"])

        self.assertTrue(handle_command("/system Updated prompt", session, out=out))
        self.assertEqual(session.system_prompt, "Updated prompt")

        session.history.append({"role": "user", "content": "hi"})
        self.assertTrue(handle_command("/clear", session, out=out))
        self.assertEqual(session.history, [])
        self.assertFalse(handle_command("/exit", session, out=out))

        inputs = iter(["Hello", "/quit"])
        loop_out = io.StringIO()
        body = json.dumps({"message": {"role": "assistant", "content": "Hi there"}})
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(body)):
            run_chat_loop(session, input_fn=lambda _: next(inputs), out=loop_out)
        self.assertIn("Hi there", loop_out.getvalue())

    def test_main_one_shot_uses_hardcoded_prompt_directly(self) -> None:
        body = json.dumps({"message": {"role": "assistant", "content": "Ready"}})
        captured = []

        def fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            return FakeHTTPResponse(body)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            code = main(
                [
                    "--mode",
                    "chat",
                    "--model",
                    "llama3.2",
                    "--prompt-name",
                    "incepteo",
                    "--prompt",
                    "Status?",
                    "--no-stream",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(captured[0]["messages"][0]["content"], SYSTEM_PROMPTS["incepteo"])

    def test_main_list_prompts_and_runs(self) -> None:
        self.assertEqual(main(["--list-prompts"]), 0)
        self.assertEqual(main(["--list-runs"]), 0)

    def test_main_passes_timeout_flag(self) -> None:
        body = json.dumps({"message": {"role": "assistant", "content": "Ok"}})
        seen_timeouts = []

        def fake_urlopen(req, timeout=None):
            seen_timeouts.append(timeout)
            return FakeHTTPResponse(body)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            code = main(
                [
                    "--mode",
                    "chat",
                    "--model",
                    "llama3.2",
                    "--prompt",
                    "Ping",
                    "--no-stream",
                    "--timeout",
                    "0",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(seen_timeouts, [None])


if __name__ == "__main__":
    unittest.main()
