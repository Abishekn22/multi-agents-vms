"""Project workspace tools shared by every agent under Projects/<Application_Name>/."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable


DEFAULT_PROJECTS_ROOT = Path(__file__).resolve().parents[3] / "Projects"
IGNORED_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache", "dist", "build"}

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

# Commands that start long-running servers / watchers and would block a worker forever.
_SERVER_COMMAND_RE = re.compile(
    r"""(?ix)
    (?:^|[;&|]\s*)
    (?:
        npm\s+(?:run\s+)?(?:start|dev|serve|preview)\b
      | yarn\s+(?:start|dev|serve|preview)\b
      | pnpm\s+(?:run\s+)?(?:start|dev|serve|preview)\b
      | npx\s+(?:vite(?!\s+build)|serve|http-server|live-server|next\s+(?:dev|start))\b
      | vite(?:\s+(?:dev|preview))?\s*$
      | uvicorn\b
      | gunicorn\b
      | flask\s+run\b
      | (?:python3?|py)\s+(?:-m\s+)?(?:http\.server|manage\.py\s+runserver)\b
      | (?:python3?|py)\s+(?:-u\s+)?\S*(?:server|app|main|run|wsgi|asgi|serve)\.py\s*(?:$|[;&|]|--?(?:port|host|reload)\b)
      | node\s+\S*(?:server|index|app|main)\.(?:c|m)?js\b
      | nodemon\b
      | php\s+-S\b
      | rails\s+s(?:erver)?\b
    )
    """
)
_WATCH_FLAG_RE = re.compile(r"(?i)\s--watch\b|\s-w\b")

# Env that keeps installers/test runners non-interactive so no command waits on a prompt.
NON_INTERACTIVE_ENV = {
    "CI": "1",
    "npm_config_yes": "true",
    "npm_config_fund": "false",
    "npm_config_audit": "false",
    "PIP_NO_INPUT": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PYTHONUNBUFFERED": "1",
    "BROWSER": "none",
    "GIT_TERMINAL_PROMPT": "0",
}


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
    """Prepare Projects/<Application_Name>/ without overwriting existing projects silently.

    With no resolver the policy is non-blocking: a new versioned directory is created.
    """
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


def normalize_scope_entry(entry: str, project_name: str = "") -> str:
    """Normalize a scope prefix ('./frontend' -> 'frontend/', 'src/App.jsx' stays a file)."""
    cleaned = str(entry or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if project_name:
        for prefix in (f"Projects/{project_name}/", f"{project_name}/"):
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):]
    if cleaned in {"", ".", "*", "**"}:
        return ""
    cleaned = cleaned.rstrip("*")
    last = cleaned.rstrip("/").rsplit("/", 1)[-1]
    if cleaned.endswith("/") or "." not in last:
        cleaned = cleaned.rstrip("/") + "/"
    return cleaned


def scopes_overlap(a: str, b: str) -> bool:
    """True when two normalized scope entries can touch the same file."""
    if a == "" or b == "":
        return True
    if a == b:
        return True
    if a.endswith("/") and b.startswith(a):
        return True
    if b.endswith("/") and a.startswith(b):
        return True
    return False


def looks_like_server_command(command: str) -> bool:
    """Detect commands that start a long-running server/watcher (would block a worker)."""
    stripped = command.strip()
    return bool(_SERVER_COMMAND_RE.search(stripped) or _WATCH_FLAG_RE.search(stripped))


class ProjectWorkspace:
    """Safe, thread-safe file and command executor confined to Projects/<Application_Name>/."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root).resolve()
        self.project_root.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self.file_owners: dict[str, str] = {}

    def _normalize_rel_path(self, rel_path: str) -> str:
        cleaned = str(rel_path).strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        name = self.project_root.name
        for prefix in (f"Projects/{name}/", f"{name}/"):
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):]
        return cleaned

    def resolve_safe_path(
        self,
        rel_path: str,
        blocked_prefixes: tuple[str, ...] = (),
        allowed_prefixes: Iterable[str] | None = None,
    ) -> Path:
        """Resolve a relative path and ensure it stays inside project_root and allowed scope."""
        normalized = self._normalize_rel_path(rel_path)
        if not normalized:
            raise ValueError("Empty path.")
        if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        candidate = Path(normalized)
        if candidate.is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.project_root / candidate).resolve()
        if resolved != self.project_root and self.project_root not in resolved.parents:
            raise ValueError(f"Path escapes project directory: {rel_path}")
        if resolved == self.project_root:
            return resolved
        rel_posix = resolved.relative_to(self.project_root).as_posix()
        for prefix in blocked_prefixes:
            clean_prefix = prefix.strip("/").lower()
            if rel_posix.lower() == clean_prefix or rel_posix.lower().startswith(
                f"{clean_prefix}/"
            ):
                raise ValueError(
                    f"File isolation violation: '{rel_posix}' is outside this worker's scope."
                )
        if allowed_prefixes is not None:
            scopes = [normalize_scope_entry(p) for p in allowed_prefixes]
            if scopes and "" not in scopes:
                low = rel_posix.lower()
                ok = any(
                    low == s.lower().rstrip("/") or (s.endswith("/") and low.startswith(s.lower()))
                    for s in scopes
                )
                if not ok:
                    raise ValueError(
                        f"File isolation violation: '{rel_posix}' is outside this agent's scope "
                        f"({', '.join(scopes)}). Ask the owning agent via 'share', or finish and "
                        "note it for the Integrator."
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

    def write_file_ex(
        self,
        rel_path: str,
        content: str,
        blocked_prefixes: tuple[str, ...] = (),
        allowed_prefixes: Iterable[str] | None = None,
        owner: str = "",
    ) -> tuple[str, bool]:
        """Write a file; returns (relative_path, changed). Identical content is a no-op."""
        target = self.resolve_safe_path(
            rel_path, blocked_prefixes=blocked_prefixes, allowed_prefixes=allowed_prefixes
        )
        rel = target.relative_to(self.project_root).as_posix()
        with self._write_lock:
            if target.is_file():
                try:
                    if target.read_text(encoding="utf-8") == content:
                        return rel, False
                except (OSError, UnicodeDecodeError):
                    pass
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            if owner:
                self.file_owners[rel] = owner
        return rel, True

    def write_file(
        self,
        rel_path: str,
        content: str,
        blocked_prefixes: tuple[str, ...] = (),
        allowed_prefixes: Iterable[str] | None = None,
    ) -> str:
        """Write UTF-8 content to a file inside project_root."""
        rel, _ = self.write_file_ex(
            rel_path, content, blocked_prefixes=blocked_prefixes, allowed_prefixes=allowed_prefixes
        )
        return rel

    def write_files(
        self,
        files: list[dict[str, Any]],
        blocked_prefixes: tuple[str, ...] = (),
        allowed_prefixes: Iterable[str] | None = None,
    ) -> list[str]:
        """Batch-write multiple files inside project_root."""
        written: list[str] = []
        for entry in files:
            written.append(
                self.write_file(
                    str(entry["path"]),
                    str(entry["content"]),
                    blocked_prefixes=blocked_prefixes,
                    allowed_prefixes=allowed_prefixes,
                )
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

    def list_files(self, limit: int = 400) -> list[str]:
        """List relative file paths inside project_root (dependency dirs ignored)."""
        files: list[str] = []
        for path in sorted(self.project_root.rglob("*")):
            if path.is_file():
                parts = set(path.relative_to(self.project_root).parts)
                if parts & IGNORED_DIRS:
                    continue
                files.append(path.relative_to(self.project_root).as_posix())
                if len(files) >= limit:
                    break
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

    @staticmethod
    def _command_env() -> dict[str, str]:
        env = dict(os.environ)
        env.update(NON_INTERACTIVE_ENV)
        return env

    def _run_detached(self, inner_command: str, log_rel: str, original: str) -> dict[str, Any]:
        """Spawn a detached background process so servers survive after CLI exit."""
        log_path = self.resolve_safe_path(log_rel)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        popen_kwargs: dict[str, Any] = {
            "cwd": self.project_root,
            "shell": True,
            "stdin": subprocess.DEVNULL,
            "stderr": subprocess.STDOUT,
            "env": self._command_env(),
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

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        """Kill a command and every child it spawned (a timed-out shell must not leave
        orphan servers holding ports)."""
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=15,
                )
            else:
                import signal

                os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001 - best effort
            pass
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass

    def run_command(self, command: str, timeout: float = 180.0) -> dict[str, Any]:
        """Execute a shell command inside project_root (non-interactive) and capture its result."""
        parsed_bg = self._parse_background_command(command)
        if parsed_bg is not None:
            inner_command, log_rel = parsed_bg
            return self._run_detached(inner_command, log_rel, command)
        popen_kwargs: dict[str, Any] = {
            "cwd": self.project_root,
            "shell": True,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": self._command_env(),
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(command, **popen_kwargs)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            try:
                stdout, _ = proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001
                stdout = ""
            return {
                "command": command,
                "exit_code": -1,
                "stdout": (stdout or "")[-4000:],
                "stderr": (
                    f"Command timed out after {timeout:g}s and was terminated. If it starts a "
                    "server or watcher, run it detached with `nohup <cmd> > server.log 2>&1 &`."
                ),
            }
        return {
            "command": command,
            "exit_code": proc.returncode,
            "stdout": (stdout or "")[-6000:],
            "stderr": (stderr or "")[-4000:],
        }
