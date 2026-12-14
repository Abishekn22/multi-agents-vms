"""System prompt definitions and helpers."""

from src.agents.prompts.agents import (
    AGENT_01_PROMPT,
    AGENT_02A_PROMPT,
    AGENT_02B_PROMPT,
    AGENT_03_PROMPT,
)
from src.agents.prompts.standards import GLOBAL_ENGINEERING_STANDARDS
from src.agents.prompts.system import (
    DEFAULT_PROMPT_NAME,
    DEFAULT_SYSTEM_PROMPT,
    SYSTEM_PROMPTS,
    get_available_prompts,
    load_system_prompt_file,
    resolve_system_prompt,
)

__all__ = [
    "AGENT_01_PROMPT",
    "AGENT_02A_PROMPT",
    "AGENT_02B_PROMPT",
    "AGENT_03_PROMPT",
    "DEFAULT_PROMPT_NAME",
    "DEFAULT_SYSTEM_PROMPT",
    "GLOBAL_ENGINEERING_STANDARDS",
    "SYSTEM_PROMPTS",
    "get_available_prompts",
    "load_system_prompt_file",
    "resolve_system_prompt",
]
