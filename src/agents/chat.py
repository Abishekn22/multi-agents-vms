"""Terminal CLI: IncepteoAI-led autonomous software team, and direct Ollama prompt chat."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Any, Callable, TextIO

from src.agents.config import DEFAULT_ENV_FILE, PROJECT_HOME, ModelRouter, Settings, resolve_storage_path
from src.agents.graph.console import (
    LIVE_HELP,
    ConsoleDispatcher,
    ControlConsole,
    LineReader,
)
from src.agents.graph.incepteo import INCEPTEO_NAME, is_build_intent
from src.agents.graph.orchestrator import MultiAgentOrchestrator
from src.agents.observability.tracker import ProjectContext, WorkflowPhase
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


INCEPTEO_HELP = f"""{INCEPTEO_NAME} commands (before/after a build):
  <plain text>          Discuss your product with {INCEPTEO_NAME} (BA-style requirement elicitation)
  /build [notes]        Start the autonomous build now (no approval gates; you can steer live)
  /status               Status of the current/last run
  /continue             Continue a stopped run, or apply queued changes to a finished one
  /resume <run_id>      Resume a saved run
  /runs                 List saved runs
  /help                 Show this help
  /exit                 Quit

{LIVE_HELP}"""


def _run_with_console(
    orchestrator: MultiAgentOrchestrator,
    action: Callable[[], ProjectContext],
    reader: LineReader | None,
) -> ProjectContext | None:
    """Run the orchestrator while a background console keeps accepting human commands."""
    dispatcher = None
    if reader is not None:
        console = orchestrator.console or ControlConsole(orchestrator, out=orchestrator.out)
        dispatcher = ConsoleDispatcher(reader, console).start()
    try:
        return action()
    finally:
        if dispatcher is not None:
            dispatcher.stop()


def run_incepteo_session(
    orchestrator: MultiAgentOrchestrator,
    reader: LineReader,
    out: TextIO = sys.stdout,
) -> ProjectContext | None:
    """Interactive entry point: chat with IncepteoAI like a BA, then build continuously."""
    console = ControlConsole(orchestrator, out=out)
    history: list[dict[str, str]] = []
    ctx: ProjectContext | None = None

    def write(text: str) -> None:
        orchestrator._write_out(text)

    def start_build(extra: str = "") -> None:
        nonlocal ctx
        user_lines = [m["content"] for m in history if m["role"] == "user" and not is_build_intent(m["content"])]
        if extra:
            user_lines.append(extra)
        if not user_lines:
            write(f"{INCEPTEO_NAME}: Tell me what you'd like to build first.\n")
            return
        prompt = "\n".join(user_lines)
        ctx = _run_with_console(orchestrator, lambda: orchestrator.run_new(prompt, chat_history=history), reader)

    def continue_run() -> None:
        nonlocal ctx
        if ctx is None:
            write("No run yet. Describe your app and type /build.\n")
            return
        current = ctx
        ctx = _run_with_console(orchestrator, lambda: orchestrator.execute(current), reader)

    write(
        f"\n{INCEPTEO_NAME}: Hi! I'm {INCEPTEO_NAME}, your business analyst. Tell me about the product "
        "you want to build - who it's for and what it must do. When you're ready, type /build "
        "(or just say 'build it') and the team will deliver it end-to-end. /help for commands.\n"
    )
    while True:
        write("\nYou: ")
        try:
            line = reader.get()
        except KeyboardInterrupt:
            write("\nGoodbye!\n")
            return ctx
        if line is None:
            write("\nGoodbye!\n")
            return ctx
        text = line.strip()
        if not text:
            continue
        try:
            if text.startswith("/"):
                cmd, _, arg = text.partition(" ")
                cmd = cmd.lower()
                arg = arg.strip()
                if cmd in {"/exit", "/quit"}:
                    write("Goodbye!\n")
                    return ctx
                if cmd in {"/help", "/?"}:
                    write(INCEPTEO_HELP + "\n")
                elif cmd == "/build":
                    if ctx is not None and ctx.phase != WorkflowPhase.USER_PROMPT:
                        if arg:
                            console.handle_line(f"/req {arg}")
                        continue_run()
                    else:
                        start_build(arg)
                elif cmd == "/runs":
                    for item in orchestrator.store.list_runs()[:20]:
                        write(f"  {item['run_id']} | {item['phase']} | {item['application_name'] or '(unnamed)'}\n")
                elif cmd == "/resume":
                    if not arg:
                        write("Usage: /resume <run_id>\n")
                    else:
                        ctx = _run_with_console(orchestrator, lambda: orchestrator.resume(arg), reader)
                elif cmd == "/continue":
                    continue_run()
                elif cmd in {"/req", "/assign", "/tell", "/spawn", "/restart"}:
                    if ctx is None:
                        write("No run yet - just describe the change to IncepteoAI.\n")
                    else:
                        console.handle_line(text)
                        continue_run()
                else:
                    console.handle_line(text)
                continue

            if ctx is None:
                write(f"\n{INCEPTEO_NAME}: ")
                reply, _, ready = orchestrator.incepteo.chat(history, text, sink=write)
                write("\n")
                if ready:
                    write(f"\n[{INCEPTEO_NAME}] Great - handing over to the delivery team now.\n")
                    start_build()
            else:
                write(f"\n{INCEPTEO_NAME}: ")
                reply, update, ready = orchestrator.incepteo.chat(
                    ctx.chat_history, text, live_status=orchestrator.status_text(),
                    spec=ctx.requirements_spec, sink=write,
                )
                write("\n")
                if update:
                    write(f"[{INCEPTEO_NAME}] Requirement change detected -> applying: {update}\n")
                    console.handle_line(f"/req {update}")
                    continue_run()
                elif ready and ctx.phase in {WorkflowPhase.STOPPED, WorkflowPhase.FAILED}:
                    continue_run()
        except OllamaError as exc:
            write(f"\nError: {exc}\n")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            f"Autonomous multi-agent software delivery led by {INCEPTEO_NAME} (team mode), "
            "or direct Ollama prompt chat (chat mode)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["team", "chat"],
        default="team",
        help=(
            f"'team' (default): chat with {INCEPTEO_NAME}, then IncepteoAI -> Planner -> dynamic "
            "parallel specialists -> Integrator, continuously. 'chat': direct single-prompt chat."
        ),
    )
    parser.add_argument("-m", "--model", default=os.environ.get("OLLAMA_MODEL"),
                        help="Ollama model name (e.g., qwen2.5-coder, llama3.2).")
    parser.add_argument("-i", "--idea", default=None,
                        help="Requirement prompt: skip the IncepteoAI chat and build immediately.")
    parser.add_argument("--resume", default=None, help="Resume a saved workflow run by run_id.")
    parser.add_argument("--list-runs", action="store_true", help="List saved workflow runs and exit.")
    parser.add_argument(
        "--control", nargs="+", metavar=("RUN_ID", "COMMAND"), default=None,
        help=("Steer a live run from another terminal, e.g. "
              "--control <run_id> /pause   or   --control <run_id> /assign T3 use dark mode"),
    )
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE),
                        help="Settings file (default: .env). Edits are picked up live by new agents.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Step budget per specialist agent (default: AGENT_MAX_STEPS or 18).")
    parser.add_argument("--max-integration-steps", type=int, default=None,
                        help="Step budget for the Integrator (default: INTEGRATOR_MAX_STEPS or 32).")
    parser.add_argument("--max-parallel", type=int, default=None,
                        help="Maximum agents running at the same time (default: AGENTS_MAX_PARALLEL or 4). "
                             "Set OLLAMA_NUM_PARALLEL on the Ollama server to match.")
    parser.add_argument("--max-tasks", type=int, default=None,
                        help="Upper bound on planned tasks/agents (default: AGENTS_MAX_TASKS or 14).")
    parser.add_argument("--no-console", action="store_true",
                        help="Do not read live commands from stdin during a run.")
    parser.add_argument("-n", "--prompt-name", default=DEFAULT_PROMPT_NAME,
                        help=("Hardcoded prompt name in src/agents/prompts/ for chat mode "
                              f"(default: {DEFAULT_PROMPT_NAME})."))
    parser.add_argument("-s", "--system", default=None, help="Inline system prompt override for chat mode.")
    parser.add_argument("--system-file", default=None, help="Path to a UTF-8 system prompt file for chat mode.")
    parser.add_argument("-p", "--prompt", default=None, help="Single user prompt for one-shot chat mode.")
    parser.add_argument("--host", default=None,
                        help="Ollama server URL (default: OLLAMA_HOST or http://localhost:11434).")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Ollama HTTP timeout in seconds (default: OLLAMA_TIMEOUT or 600; 0 disables).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (e.g., 0.7).")
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming in chat mode.")
    parser.add_argument("--list-models", action="store_true", help="List local Ollama models and exit.")
    parser.add_argument("--list-prompts", action="store_true", help="List hardcoded system prompts and exit.")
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

    settings = Settings(env_file=args.env_file)
    runs_dir = resolve_storage_path(settings.get("RUNS_DIR"), PROJECT_HOME / "data" / "runs")
    projects_dir = resolve_storage_path(settings.get("PROJECTS_DIR"), PROJECT_HOME / "Projects")

    if args.list_runs:
        runs = RunStore(runs_dir).list_runs()
        if not runs:
            print("No saved workflow runs found.")
        else:
            for item in runs:
                app = item["application_name"] or "(unnamed)"
                print(f"{item['run_id']} | phase={item['phase']} | app={app} | model={item['model']}")
        return 0

    if args.control:
        if len(args.control) < 2:
            print("Usage: --control <run_id> <command>", file=sys.stderr)
            return 1
        run_id, command = args.control[0], " ".join(args.control[1:])
        store = RunStore(runs_dir)
        if not store.path_for(run_id).is_file():
            print(f"Error: run not found: {run_id}", file=sys.stderr)
            return 1
        path = store.append_control(run_id, command)
        print(f"Queued for run {run_id}: {command}  ({path})")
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

    if args.model:
        settings.set_override("MODEL_DEFAULT", args.model)
    probe = ModelRouter(settings, fallback_model="")
    needed = ["incepteo", "planner", "specialist", "integrator"] if args.mode == "team" and args.prompt is None else []
    configured_default = probe.default().model
    try:
        if configured_default:
            model = configured_default
        elif needed and all(probe.resolve(t).model for t in needed):
            model = probe.resolve("specialist").model
        else:
            model = select_model_interactively(client)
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
            max_integration_steps=args.max_integration_steps,
            max_parallel=args.max_parallel,
            max_tasks=args.max_tasks,
            settings=settings,
            runs_dir=runs_dir,
            projects_root=projects_dir,
        )
        print(orchestrator.router.describe())
        print(f"Runs: {runs_dir}\nProjects: {projects_dir}")
        orchestrator.preflight()  # verify + warm models in the background while you chat
        use_console = not args.no_console
        reader = LineReader().start() if use_console else None
        try:
            if args.resume:
                _run_with_console(orchestrator, lambda: orchestrator.resume(args.resume), reader)
                return 0
            if args.idea:
                _run_with_console(orchestrator, lambda: orchestrator.run_new(args.idea), reader)
                return 0
            if reader is None:
                print("Error: provide --idea when --no-console is used.", file=sys.stderr)
                return 1
            run_incepteo_session(orchestrator, reader)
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
