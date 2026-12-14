"""Hardcoded system prompts and prompt loading helpers."""

from __future__ import annotations

from pathlib import Path

from src.agents.prompts.agents import (
    INCEPTEO_CHAT_PROMPT,
    INCEPTEO_SPEC_PROMPT,
    INTEGRATOR_PROMPT,
    PLANNER_PROMPT,
    build_specialist_prompt,
)


PROMPTS_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPT_NAME = "incepteo"

# Hardcoded system prompts available in src/agents/prompts/.
# Any .txt or .md files placed in src/agents/prompts/ are also auto-discovered by stem name.
SYSTEM_PROMPTS: dict[str, str] = {
    "incepteo": INCEPTEO_CHAT_PROMPT,
    "incepteo_spec": INCEPTEO_SPEC_PROMPT,
    "planner": PLANNER_PROMPT,
    "specialist": build_specialist_prompt("software", "S1", []),
    "integrator": INTEGRATOR_PROMPT,
    # Legacy aliases from the former fixed 3-agent pipeline.
    "agent_01": INCEPTEO_SPEC_PROMPT,
    "agent_03": INTEGRATOR_PROMPT,
    "default": (
        "You are a helpful, concise, and accurate AI assistant."
    ),
}

DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPTS[DEFAULT_PROMPT_NAME]


def load_system_prompt_file(file_path: str | Path) -> str:
    """Read a system prompt from a UTF-8 text file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"System prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def get_available_prompts(prompts_dir: Path = PROMPTS_DIR) -> dict[str, str]:
    """Return hardcoded SYSTEM_PROMPTS merged with any .txt/.md files in prompts_dir."""
    prompts = dict(SYSTEM_PROMPTS)
    if prompts_dir.is_dir():
        for file_path in sorted(prompts_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
                content = file_path.read_text(encoding="utf-8").strip()
                if content:
                    prompts[file_path.stem] = content
    return prompts


def resolve_system_prompt(
    prompt_name: str | None = None,
    system: str | None = None,
    system_file: str | None = None,
    prompts_dir: Path = PROMPTS_DIR,
) -> tuple[str, str]:
    """Resolve (label, prompt_text) directly from prompts, CLI string, or file."""
    if system_file is not None:
        return Path(system_file).name, load_system_prompt_file(system_file)
    if system is not None:
        return "custom", system.strip()

    prompts = get_available_prompts(prompts_dir=prompts_dir)
    selected = prompt_name or DEFAULT_PROMPT_NAME
    if selected not in prompts:
        available = ", ".join(sorted(prompts))
        raise ValueError(
            f"Unknown system prompt '{selected}'. Available prompts: {available}"
        )
    return selected, prompts[selected]
