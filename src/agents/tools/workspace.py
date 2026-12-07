"""Project workspace tools for Agent 03 under Projects/<Application_Name>/."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, Callable


DEFAULT_PROJECTS_ROOT = Path("Projects")
IGNORED_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".pytest_cache"}


def sanitize_app_name(name: str) -> str:
    """Convert an application name into a safe directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    return cleaned or "Generated_Application"


def next_versioned_dir(base_dir: Path) -> Path:
    """Find the next unused versioned project directory (e.g., App_v2)."""
    version = 2
    while True:
        candidate = base_dir.parent / f"{base_dir.name}_v{version}"
        if not candidate.exists():
            return candidate
        version += 1


def prepare_project_directory(
    app_name: str,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    conflict_resolver: Callable[[Path], str] | None = None,
) -> Path:
    """Prepare Projects/<Application_Name>/ without overwriting existing projects silently."""
    root = Path(projects_root)
    root.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_app_name(app_name)
    target = root / safe_name

    if target.exists() and any(target.iterdir()):
        choice = conflict_resolver(target) if conflict_resolver else "version"
        normalized = choice.strip().lower()
        if normalized in {"u", "update", "overwrite"}:
            pass
        elif normalized in {"v", "version", "new"}:
            target = next_versioned_dir(target)
            target.mkdir(parents=True, exist_ok=True)
        else:
            raise FileExistsError(
                f"Project directory already exists and was not modified: {target}"
            )
    else:
        target.mkdir(parents=True, exist_ok=True)

    return target


class ProjectWorkspace:
    """Safe file and command executor confined to Projects/<Application_Name>/."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.project_root.mkdir(parents=True, exist_ok=True)

    def resolve_safe_path(self, rel_path: str) -> Path:
        """Resolve a relative path and ensure it stays inside project_root."""
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.project_root / candidate).resolve()
        if resolved != self.project_root and self.project_root not in resolved.parents:
            raise ValueError(f"Path escapes project directory: {rel_path}")
        return resolved

    def initialize_standard_layout(self) -> None:
        """Create standard project subdirectories."""
        for folder in ("frontend", "backend", "database", "tests", "docs", "scripts"):
            (self.project_root / folder).mkdir(parents=True, exist_ok=True)

    def write_file(self, rel_path: str, content: str) -> str:
        """Write UTF-8 content to a file inside project_root."""
        target = self.resolve_safe_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target.relative_to(self.project_root).as_posix()

    def read_file(self, rel_path: str, max_chars: int = 12000) -> str:
        """Read a project file safely."""
        target = self.resolve_safe_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            return text[:max_chars] + "\n...[truncated]..."
        return text

    def list_files(self) -> list[str]:
        """List all relative file paths inside project_root."""
        files: list[str] = []
        for path in sorted(self.project_root.rglob("*")):
            if path.is_file():
                parts = set(path.relative_to(self.project_root).parts)
                if parts & IGNORED_DIRS:
                    continue
                files.append(path.relative_to(self.project_root).as_posix())
        return files

    def run_command(self, command: str, timeout: float = 120.0) -> dict[str, Any]:
        """Execute a shell command inside project_root and capture its result."""
        try:
            proc = subprocess.run(
                command,
                cwd=self.project_root,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "command": command,
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-6000:],
                "stderr": proc.stderr[-4000:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "command": command,
                "exit_code": -1,
                "stdout": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
                "stderr": f"Command timed out after {timeout}s.",
            }

