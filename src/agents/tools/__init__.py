"""Tool definitions and project workspace helpers shared by all agents."""

from src.agents.tools.workspace import (
    DEFAULT_PROJECTS_ROOT,
    ProjectWorkspace,
    looks_like_server_command,
    next_versioned_dir,
    normalize_scope_entry,
    prepare_project_directory,
    sanitize_app_name,
    scopes_overlap,
)

__all__ = [
    "looks_like_server_command",
    "normalize_scope_entry",
    "scopes_overlap",
    "DEFAULT_PROJECTS_ROOT",
    "ProjectWorkspace",
    "next_versioned_dir",
    "prepare_project_directory",
    "sanitize_app_name",
]
