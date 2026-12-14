"""Terminal CLI for the 3-agent Ollama software team and direct prompt chat."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Any, Callable, TextIO

from src.agents.graph.orchestrator import MultiAgentOrchestrator
from src.agents.llm.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaRepetitionError,
    truncate_repetition_tail,
)
from src.agents.observability.tracker import RunStore
from src.agents.prompts.system import (
    DEFAULT_PROMPT_NAME,
    get_available_prompts,
    resolve_system_prompt,
)


HELP_TEXT = """Commands:
  /help            Show this help message
  /prompts         List available hardcoded system prompts
  /prompt <name>   Switch to a hardcoded prompt from src/agents/prompts/
  /system [text]   Show or override the active system prompt
  /clear           Clear conversation history (keeps system prompt)
  /model [name]    Show or switch the active Ollama model
  /models          List locally available Ollama models
  /exit, /quit     Exit the chat"""


class ChatSession:
    """Maintains conversation history and system prompt for an Ollama chat."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        system_prompt: str = "",
        prompt_label: str = "custom",
        stream: bool = True,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_label = prompt_label
        self.stream = stream
        self.options = options
        self.history: list[dict[str, str]] = []

    def build_messages(self) -> list[dict[str, str]]:
        """Build the full message list including the system prompt if set."""
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.history)
        return messages

    def clear_history(self) -> None:
        """Reset conversation turns while keeping the system prompt."""
        self.history.clear()

    def ask(self, user_input: str, out: TextIO = sys.stdout) -> str:
        """Send a user message, stream or print the reply, and update history."""
        self.history.append({"role": "user", "content": user_input})
        messages = self.build_messages()
        try:
            if self.stream:
                chunks: list[str] = []
                for chunk in self.client.chat_stream(
                    self.model, messages, options=self.options
                ):
                    out.write(chunk)
                    out.flush()
                    chunks.append(chunk)
                out.write("\n")
                out.flush()
                reply = "".join(chunks)
            else:
                reply = self.client.chat(self.model, messages, options=self.options)
                out.write(f"{reply}\n")
                out.flush()
        except OllamaRepetitionError as exc:
            trimmed = truncate_repetition_tail(exc.partial_text)
            if not trimmed:
                self.history.pop()
                raise
            out.write("\n[Loop breaker stopped repetitive output.]\n")
            out.flush()
            reply = trimmed
        except Exception:
            # Avoid leaving an unanswered user message in history on failure.
            self.history.pop()
            raise

        self.history.append({"role": "assistant", "content": reply})
        return reply


def _list_models_via_cli() -> list[str]:
    """Fallback to `ollama list` CLI output if the HTTP server is not reachable."""
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    models: list[str] = []
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            models.append(parts[0])
    return models


def select_model_interactively(
    client: OllamaClient,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> str:
    """Display all available Ollama LLMs with serial numbers and let the user select one."""
    available: list[str] = []
    api_error: str | None = None
    try:
        available = client.list_models()
    except OllamaError as exc:
        api_error = str(exc)
        available = _list_models_via_cli()

    if api_error and not available:
        out.write(f"Warning: {api_error}\n")

    if available:
        out.write("Available Ollama LLMs:\n")
        for idx, name in enumerate(available, start=1):
            out.write(f"  {idx}. {name}\n")
        out.flush()

        while True:
            choice = input_fn(
                f"Select LLM by Sl. No. [1-{len(available)}, default 1]: "
            ).strip()
            if not choice:
                return available[0]
            if choice.isdigit():
                index = int(choice) - 1
                if 0 <= index < len(available):
                    return available[index]
                out.write(
                    f"Invalid Sl. No. '{choice}'. Please enter a number from 1 to {len(available)}.\n"
                )
                out.flush()
                continue
            return choice

    out.write("No local Ollama models detected (ensure `ollama serve` is running and a model is pulled).\n")
    out.flush()
    entered = input_fn("Enter Ollama model name (e.g., llama3.2): ").strip()
    if not entered:
        raise ValueError("A model name is required to start chatting.")
    return entered


def handle_command(
    raw_line: str,
    session: ChatSession,
    out: TextIO = sys.stdout,
) -> bool:
    """Handle a slash command. Returns False if the chat loop should exit."""
    parts = raw_line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return False
    if cmd == "/help":
        out.write(f"{HELP_TEXT}\n")
    elif cmd == "/prompts":
        prompts = get_available_prompts()
        out.write("Available hardcoded prompts:\n")
        for name, text in prompts.items():
            preview = text.replace("\n", " ")[:60]
            marker = " *" if name == session.prompt_label else ""
            out.write(f"  - {name}{marker}: {preview}\n")
    elif cmd == "/prompt":
        if not arg:
            out.write(f"Active prompt preset: {session.prompt_label}\n")
        else:
            try:
                label, text = resolve_system_prompt(prompt_name=arg)
                session.prompt_label = label
                session.system_prompt = text
                out.write(f"Switched system prompt to '{label}'.\n")
            except ValueError as exc:
                out.write(f"Error: {exc}\n")
    elif cmd == "/clear":
        session.clear_history()
        out.write("Conversation history cleared.\n")
    elif cmd == "/system":
        if arg:
            session.prompt_label = "custom"
            session.system_prompt = arg
            out.write("System prompt updated.\n")
        else:
            out.write(
                f"Current system prompt ({session.prompt_label}): "
                f"{session.system_prompt or '(none)'}\n"
            )
    elif cmd == "/model":
        if arg:
            session.model = arg
            out.write(f"Switched model to: {session.model}\n")
        else:
            out.write(f"Current model: {session.model}\n")
    elif cmd == "/models":
        try:
            models = session.client.list_models()
            if models:
                out.write("Available models:\n")
                for name in models:
                    out.write(f"  - {name}\n")
            else:
                out.write("No local Ollama models found. Run `ollama pull <model>`.\n")
        except OllamaError as exc:
            out.write(f"Error: {exc}\n")
    else:
        out.write(f"Unknown command: {cmd}. Type /help for available commands.\n")
    out.flush()
    return True


def run_chat_loop(
    session: ChatSession,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> None:
    """Run the interactive terminal chat loop."""
    out.write(f"\nChatting with Ollama model: {session.model}\n")
    out.write(f"Active prompt preset: {session.prompt_label}\n")
    out.write("Type /help for commands, or /exit to quit.\n\n")
    out.flush()

    while True:
        try:
            user_input = input_fn("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\nGoodbye!\n")
            out.flush()
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            if not handle_command(user_input, session, out=out):
                out.write("Goodbye!\n")
                out.flush()
                break
            continue

        out.write(f"{session.model}: ")
        out.flush()
        try:
            session.ask(user_input, out=out)
        except OllamaError as exc:
            out.write(f"\nError: {exc}\n")
            out.flush()


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Multi-agent parallel software delivery system (team mode) "
            "or direct Ollama prompt chat (chat mode)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["team", "chat"],
        default="team",
        help=(
            "'team' runs Stage 1 (Agent 01) -> Approval -> Stage 2 Parallel (02A+02B) -> Stage 3 (Agent 03); "
            "'chat' starts a direct single-prompt chat. Default: team."
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("OLLAMA_MODEL"),
        help="Ollama model name (e.g., qwen2.5-coder, llama3.2).",
    )
    parser.add_argument(
        "-i",
        "--idea",
        default=None,
        help="Application or website requirement prompt for team mode.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume a saved three-agent workflow by run_id.",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List saved three-agent workflow runs and exit.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40,
        help="Maximum build tool steps for Agent 03 in team mode (default: 40).",
    )
    parser.add_argument(
        "-n",
        "--prompt-name",
        default=DEFAULT_PROMPT_NAME,
        help=(
            "Hardcoded prompt name in src/agents/prompts/ for chat mode "
            f"(default: {DEFAULT_PROMPT_NAME})."
        ),
    )
    parser.add_argument(
        "-s",
        "--system",
        default=None,
        help="Optional inline system prompt override for chat mode.",
    )
    parser.add_argument(
        "--system-file",
        default=None,
        help="Optional path to a UTF-8 system prompt file for chat mode.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Optional single user prompt for one-shot chat mode.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama server URL (default: OLLAMA_HOST or http://localhost:11434).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            "Ollama HTTP request/chunk timeout in seconds "
            "(default: OLLAMA_TIMEOUT or 600; 0 disables timeout)."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (e.g., 0.7).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token streaming in chat mode.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List locally available Ollama models and exit.",
    )
    parser.add_argument(
        "--list-prompts",
        action="store_true",
        help="List hardcoded system prompts in src/agents/prompts/ and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_prompts:
        for name, text in get_available_prompts().items():
            preview = text.splitlines()[0] if text else ""
            print(f"{name}: {preview}")
        return 0

    if args.list_runs:
        runs = RunStore().list_runs()
        if not runs:
            print("No saved workflow runs found.")
        else:
            for item in runs:
                app = item["application_name"] or "(unnamed)"
                print(
                    f"{item['run_id']} | phase={item['phase']} | "
                    f"app={app} | model={item['model']}"
                )
        return 0

    try:
        client = OllamaClient(host=args.host, timeout=args.timeout)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.list_models:
        try:
            models = client.list_models()
        except OllamaError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if not models:
            print("No local Ollama models found.")
        else:
            for name in models:
                print(name)
        return 0

    try:
        model = args.model or select_model_interactively(client)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    options = {"temperature": args.temperature} if args.temperature is not None else None

    if args.mode == "team" and args.prompt is None:
        orchestrator = MultiAgentOrchestrator(
            client=client,
            model=model,
            options=options,
            max_build_steps=args.max_steps,
        )
        try:
            if args.resume:
                orchestrator.resume(args.resume)
                return 0
            idea = args.idea
            if not idea:
                print("Multi-Agent Parallel Software Delivery System")
                idea = input("Describe the application or website you want to build:\n> ").strip()
            if not idea:
                print("Error: Application requirements prompt cannot be empty.", file=sys.stderr)
                return 1
            orchestrator.run_new(idea)
            return 0
        except (EOFError, KeyboardInterrupt):
            print("\nInterrupted. Progress was checkpointed under data/runs/.")
            return 1
        except (FileNotFoundError, OllamaError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    try:
        prompt_label, system_prompt = resolve_system_prompt(
            prompt_name=args.prompt_name,
            system=args.system,
            system_file=args.system_file,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    session = ChatSession(
        client=client,
        model=model,
        system_prompt=system_prompt,
        prompt_label=prompt_label,
        stream=not args.no_stream,
        options=options,
    )

    if args.prompt is not None:
        try:
            session.ask(args.prompt)
            return 0
        except OllamaError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    run_chat_loop(session)
    return 0
