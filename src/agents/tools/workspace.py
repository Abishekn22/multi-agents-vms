"""Project workspace tools for Agent 03 under Projects/<Application_Name>/."""

from __future__ import annotations

import os
import re
import subprocess
import time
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

    def _normalize_rel_path(self, rel_path: str) -> str:
        cleaned = rel_path.strip().replace("\\", "/")
        prefix = f"Projects/{self.project_root.name}/"
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :]
        return cleaned

    def resolve_safe_path(
        self,
        rel_path: str,
        blocked_prefixes: tuple[str, ...] = (),
    ) -> Path:
        """Resolve a relative path and ensure it stays inside project_root and allowed scope."""
        normalized = self._normalize_rel_path(rel_path)
        candidate = Path(normalized)
        if candidate.is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.project_root / candidate).resolve()
        if resolved != self.project_root and self.project_root not in resolved.parents:
            raise ValueError(f"Path escapes project directory: {rel_path}")
        if blocked_prefixes and resolved != self.project_root:
            rel_posix = resolved.relative_to(self.project_root).as_posix()
            for prefix in blocked_prefixes:
                clean_prefix = prefix.strip("/").lower()
                if rel_posix.lower() == clean_prefix or rel_posix.lower().startswith(
                    f"{clean_prefix}/"
                ):
                    raise ValueError(
                        f"File isolation violation: '{rel_posix}' is outside this worker's scope."
                    )
        return resolved

    def initialize_standard_layout(self, backend_required: bool = True) -> None:
        """Create standard project subdirectories tailored to backend routing."""
        folders = (
            ("frontend", "backend", "database", "tests", "docs", "scripts")
            if backend_required
            else ("frontend", "tests", "docs", "scripts")
        )
        for folder in folders:
            (self.project_root / folder).mkdir(parents=True, exist_ok=True)

    def write_file(
        self,
        rel_path: str,
        content: str,
        blocked_prefixes: tuple[str, ...] = (),
    ) -> str:
        """Write UTF-8 content to a file inside project_root."""
        target = self.resolve_safe_path(rel_path, blocked_prefixes=blocked_prefixes)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target.relative_to(self.project_root).as_posix()

    def write_files(
        self,
        files: list[dict[str, Any]],
        blocked_prefixes: tuple[str, ...] = (),
    ) -> list[str]:
        """Batch-write multiple files inside project_root."""
        written: list[str] = []
        for entry in files:
            rel_path = str(entry["path"])
            content = str(entry["content"])
            written.append(
                self.write_file(rel_path, content, blocked_prefixes=blocked_prefixes)
            )
        return written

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

    def _parse_background_command(self, command: str) -> tuple[str, str] | None:
        """Parse `nohup <cmd> [> logfile 2>&1] &` or `<cmd> &` for detached launch."""
        stripped = command.strip()
        if not re.search(r"(?<!&)&\s*$", stripped):
            return None
        body = re.sub(r"(?<!&)&\s*$", "", stripped).strip()
        log_name = "server.log"
        body = re.sub(r"\s+2>&1\s*$", "", body).strip()
        redir = re.search(r"\s+(?:1?>|>>)\s*(\S+)\s*$", body)
        if redir:
            log_name = redir.group(1).strip("\"'")
            body = body[: redir.start()].strip()
        body = re.sub(r"\bnohup\s+", "", body).strip()
        if not body:
            return None
        return body, log_name

    def _run_detached(self, inner_command: str, log_rel: str, original: str) -> dict[str, Any]:
        """Spawn a detached background process so servers survive after CLI exit."""
        log_path = self.resolve_safe_path(log_rel)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        popen_kwargs: dict[str, Any] = {
            "cwd": self.project_root,
            "shell": True,
            "stdin": subprocess.DEVNULL,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            popen_kwargs["start_new_session"] = True

        with open(log_path, "ab") as log_fh:
            popen_kwargs["stdout"] = log_fh
            proc = subprocess.Popen(inner_command, **popen_kwargs)

        time.sleep(0.5)
        exit_code = proc.poll()
        rel_log = log_path.relative_to(self.project_root).as_posix()
        if exit_code is not None and exit_code != 0:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            return {
                "command": original,
                "exit_code": exit_code,
                "pid": proc.pid,
                "log_file": rel_log,
                "stdout": "",
                "stderr": log_tail or f"Background process exited with code {exit_code}.",
            }
        return {
            "command": original,
            "exit_code": 0,
            "pid": proc.pid,
            "log_file": rel_log,
            "stdout": (
                f"Started detached background process (PID {proc.pid}); "
                f"logs at {rel_log}."
            ),
            "stderr": "",
        }

    def run_command(self, command: str, timeout: float = 120.0) -> dict[str, Any]:
        """Execute a shell command inside project_root and capture its result."""
        parsed_bg = self._parse_background_command(command)
        if parsed_bg is not None:
            inner_command, log_rel = parsed_bg
            return self._run_detached(inner_command, log_rel, command)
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

