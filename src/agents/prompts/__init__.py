"""System prompt definitions and helpers."""

from src.agents.prompts.agents import (
    AGENT_01_PROMPT,
    AGENT_03_PROMPT,
    INCEPTEO_CHAT_PROMPT,
    INCEPTEO_REVISION_INSTRUCTIONS,
    INCEPTEO_SPEC_PROMPT,
    INTEGRATOR_PROMPT,
    PLANNER_CONTRACT_FIRST_HINT,
    PLANNER_DELTA_PROMPT,
    PLANNER_PROMPT,
    PLANNER_SCAFFOLD_HINT,
    SPECIALIST_PROMPT_TEMPLATE,
    build_integrator_prompt,
    build_specialist_prompt,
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
    "AGENT_03_PROMPT",
    "DEFAULT_PROMPT_NAME",
    "DEFAULT_SYSTEM_PROMPT",
    "GLOBAL_ENGINEERING_STANDARDS",
    "INCEPTEO_CHAT_PROMPT",
    "INCEPTEO_REVISION_INSTRUCTIONS",
    "INCEPTEO_SPEC_PROMPT",
    "INTEGRATOR_PROMPT",
    "PLANNER_CONTRACT_FIRST_HINT",
    "PLANNER_DELTA_PROMPT",
    "PLANNER_PROMPT",
    "PLANNER_SCAFFOLD_HINT",
    "SPECIALIST_PROMPT_TEMPLATE",
    "SYSTEM_PROMPTS",
    "build_integrator_prompt",
    "build_specialist_prompt",
    "get_available_prompts",
    "load_system_prompt_file",
    "resolve_system_prompt",
]
