"""Runtime configuration from .env + environment, and per-agent model routing.

Precedence (highest first): CLI overrides > process environment > .env file > defaults.
The .env file is re-read automatically when it changes, so edits apply to every agent
started afterwards (running agents keep the model they started with).

Model routing for a dynamic number of agents (first match wins):
  1. MODEL_ROLE_RULES   - wildcard rules on the agent's role, e.g. "docs*=qwen3:4b"
  2. MODEL_TIER_<TIER>  - the Planner tags each task light / standard / heavy
  3. MODEL_<TYPE>       - INCEPTEO / PLANNER / SPECIALIST / INTEGRATOR
                          (MODEL_SPECIALIST_POOL round-robins specialists across models/servers)
  4. MODEL_DEFAULT      - or --model
A model may carry its own server: "qwen3-coder:30b@http://192.168.1.20:11434".
"""

from __future__ import annotations

import fnmatch
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

PROJECT_HOME = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_HOME / ".env"
TIERS = ("light", "standard", "heavy")
AGENT_TYPES = ("incepteo", "planner", "specialist", "integrator")

# Every supported setting with its default (documented in .env.example).
DEFAULTS: dict[str, str] = {
    # models
    "MODEL_DEFAULT": "",
    "MODEL_INCEPTEO": "",
    "MODEL_PLANNER": "",
    "MODEL_SPECIALIST": "",
    "MODEL_INTEGRATOR": "",
    "MODEL_TIER_LIGHT": "",
    "MODEL_TIER_STANDARD": "",
    "MODEL_TIER_HEAVY": "",
    "MODEL_ROLE_RULES": "",
    "MODEL_SPECIALIST_POOL": "",
    "MODEL_ESCALATE_ON_FAILURE": "true",
    # llm performance
    "LLM_THINK": "false",
    "LLM_KEEP_ALIVE": "-1",
    "LLM_WARMUP": "true",
    "LLM_NUM_CTX": "",
    "LLM_JSON_SCHEMA": "true",
    "LLM_PREFIX_CACHE_FRIENDLY": "true",
    "LLM_TEMPERATURE_TOOLS": "0.2",
    "LLM_FIRST_TOKEN_TIMEOUT": "1800",
    "LLM_STREAM_TIMEOUT": "300",
    "LLM_MAX_INFLIGHT": "auto",
    "LLM_ADAPTIVE_CONCURRENCY": "true",
    # agents & scheduling
    "AGENTS_MAX_PARALLEL": "4",
    "AGENTS_MAX_TASKS": "14",
    "AGENT_MAX_STEPS": "18",
    "INTEGRATOR_MAX_STEPS": "32",
    "SCHEDULING": "critical_path",
    "SCHEDULING_CONTRACT_FIRST": "true",
    "AGENT_SINGLE_TURN_COMPLETE": "true",
    "EDIT_MODE": "patch",
    # quality
    "SCAFFOLD_TEMPLATES": "true",
    "AUTO_CHECKS": "true",
    "AUTO_CHECK_ROUNDS": "2",
    "CONTRACT_CHECK": "true",
    "FRONTEND_CHECKS": "true",
    "FRONTEND_BUILD_CHECK": "true",
    "FRONTEND_GATE_ROUNDS": "2",
    "FRONTEND_AUTOFIX": "true",
    # observability
    "METRICS": "true",
    # storage (relative paths are resolved against the project folder, not the cwd)
    "RUNS_DIR": "data/runs",
    "PROJECTS_DIR": "Projects",
}

_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}


def parse_env_file(path: Path) -> dict[str, str]:
    """Minimal, dependency-free .env parser (KEY=VALUE, comments, quotes, `export`)."""
    values: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        else:
            hash_at = value.find(" #")
            if hash_at != -1:
                value = value[:hash_at].rstrip()
        values[key] = value
    return values


class Settings:
    """Thread-safe settings view with hot reload of the .env file."""

    def __init__(
        self,
        env_file: str | Path | None = DEFAULT_ENV_FILE,
        overrides: Mapping[str, Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.env_file = Path(env_file) if env_file else None
        self.overrides = {k: str(v) for k, v in (overrides or {}).items() if v is not None}
        self.environ = os.environ if environ is None else environ
        self._lock = threading.RLock()
        self._file_values: dict[str, str] = {}
        self._mtime: float | None = None
        self.reload_count = 0
        self.reload_if_changed(force=True)

    def reload_if_changed(self, force: bool = False) -> bool:
        """Re-read the .env file if it changed. Returns True when values were reloaded."""
        if self.env_file is None:
            return False
        try:
            mtime = self.env_file.stat().st_mtime
        except OSError:
            mtime = None
        with self._lock:
            if not force and mtime == self._mtime:
                return False
            self._mtime = mtime
            self._file_values = parse_env_file(self.env_file) if mtime is not None else {}
            self.reload_count += 1
            return True

    def set_override(self, key: str, value: Any) -> None:
        with self._lock:
            if value is None:
                self.overrides.pop(key, None)
            else:
                self.overrides[key] = str(value)

    def source_of(self, key: str) -> str:
        with self._lock:
            if key in self.overrides:
                return "cli"
            if key in self.environ:
                return "env"
            if key in self._file_values:
                return ".env"
            return "default"

    def get(self, key: str, default: str | None = None) -> str:
        with self._lock:
            for layer in (self.overrides, self.environ, self._file_values):
                if key in layer and str(layer[key]).strip() != "":
                    return str(layer[key]).strip()
        if default is not None:
            return default
        return DEFAULTS.get(key, "")

    def get_bool(self, key: str, default: bool | None = None) -> bool:
        raw = self.get(key, None if default is None else str(default)).lower()
        if raw in _TRUE:
            return True
        if raw in _FALSE:
            return False
        return bool(default) if default is not None else DEFAULTS.get(key, "").lower() in _TRUE

    def get_int(self, key: str, default: int | None = None) -> int:
        raw = self.get(key, None if default is None else str(default))
        try:
            return int(float(raw))
        except ValueError:
            fallback = DEFAULTS.get(key, "0") if default is None else str(default)
            return int(float(fallback or 0))

    def get_float(self, key: str, default: float | None = None) -> float:
        raw = self.get(key, None if default is None else str(default))
        try:
            return float(raw)
        except ValueError:
            return float(default if default is not None else DEFAULTS.get(key, "0") or 0)

    def think_for(self, agent_type: str) -> bool | None:
        """think flag for an agent type: THINK_<TYPE> > LLM_THINK. 'auto' -> model default."""
        raw = self.get(f"THINK_{agent_type.upper()}", self.get("LLM_THINK")).lower()
        if raw in _TRUE:
            return True
        if raw in _FALSE:
            return False
        return None

    def keep_alive(self) -> Any:
        raw = self.get("LLM_KEEP_ALIVE")
        if raw == "" or raw.lower() == "default":
            return None
        try:
            return int(raw)
        except ValueError:
            return raw  # e.g. "30m"


def resolve_storage_path(value: str, default: Path) -> Path:
    """Relative storage paths resolve against the project folder, never the cwd."""
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_HOME / path


@dataclass(frozen=True)
class ModelEndpoint:
    model: str
    host: str | None = None
    source: str = "default"

    @property
    def label(self) -> str:
        return f"{self.model}@{self.host}" if self.host else self.model


def parse_model_spec(spec: str, source: str = "") -> ModelEndpoint | None:
    spec = (spec or "").strip()
    if not spec:
        return None
    host = None
    for marker in ("@http://", "@https://"):
        if marker in spec:
            spec, _, rest = spec.partition("@")
            host = rest.strip().rstrip("/")
            break
    return ModelEndpoint(spec.strip(), host, source)


def parse_role_rules(raw: str) -> list[tuple[str, str]]:
    """'docs*=qwen3:4b; tests*=qwen3:8b' -> [('docs*', 'qwen3:4b'), ...]."""
    rules: list[tuple[str, str]] = []
    for part in raw.replace("\n", ";").split(";"):
        if "=" not in part:
            continue
        pattern, _, model = part.partition("=")
        if pattern.strip() and model.strip():
            rules.append((pattern.strip().lower(), model.strip()))
    return rules


class ModelRouter:
    """Resolves which model (and server) each dynamically spawned agent uses."""

    def __init__(self, settings: Settings, fallback_model: str = "") -> None:
        self.settings = settings
        self.fallback_model = fallback_model
        self._rr = 0
        self._lock = threading.Lock()

    def default(self) -> ModelEndpoint:
        ep = parse_model_spec(self.settings.get("MODEL_DEFAULT"), "MODEL_DEFAULT")
        return ep or ModelEndpoint(self.fallback_model, None, "--model")

    def tier_model(self, tier: str) -> ModelEndpoint | None:
        tier = tier if tier in TIERS else "standard"
        return parse_model_spec(self.settings.get(f"MODEL_TIER_{tier.upper()}"), f"MODEL_TIER_{tier.upper()}")

    @staticmethod
    def escalated_tier(tier: str, escalation: int) -> str:
        idx = TIERS.index(tier) if tier in TIERS else 1
        return TIERS[min(len(TIERS) - 1, idx + max(0, escalation))]

    def resolve(
        self, agent_type: str, role: str = "", tier: str = "", escalation: int = 0
    ) -> ModelEndpoint:
        agent_type = agent_type.lower()
        if agent_type == "specialist":
            if escalation <= 0:
                for pattern, model in parse_role_rules(self.settings.get("MODEL_ROLE_RULES")):
                    if fnmatch.fnmatch((role or "").lower(), pattern):
                        ep = parse_model_spec(model, f"MODEL_ROLE_RULES[{pattern}]")
                        if ep:
                            return ep
            effective = self.escalated_tier(tier or "standard", escalation) if (tier or escalation) else ""
            if effective:
                ep = self.tier_model(effective)
                if ep:
                    return ep
            pool = [
                p for p in (parse_model_spec(x, "MODEL_SPECIALIST_POOL")
                            for x in self.settings.get("MODEL_SPECIALIST_POOL").split(","))
                if p
            ]
            if pool:
                with self._lock:
                    ep = pool[self._rr % len(pool)]
                    self._rr += 1
                return ep
        key = f"MODEL_{agent_type.upper()}"
        ep = parse_model_spec(self.settings.get(key), key)
        return ep or self.default()

    def can_escalate(self, tier: str, escalation: int, current: ModelEndpoint) -> bool:
        if not self.settings.get_bool("MODEL_ESCALATE_ON_FAILURE"):
            return False
        nxt = self.resolve("specialist", tier=tier or "standard", escalation=escalation + 1)
        return nxt.label != current.label

    def distinct_models(self) -> list[ModelEndpoint]:
        seen: dict[str, ModelEndpoint] = {}
        candidates = [self.resolve(t) for t in AGENT_TYPES]
        candidates += [ep for ep in (self.tier_model(t) for t in TIERS) if ep]
        candidates += [ep for ep in (parse_model_spec(m) for _, m in parse_role_rules(self.settings.get("MODEL_ROLE_RULES"))) if ep]
        candidates += [ep for ep in (parse_model_spec(x) for x in self.settings.get("MODEL_SPECIALIST_POOL").split(",")) if ep]
        for ep in candidates:
            if ep.model:
                seen.setdefault(ep.label, ep)
        return list(seen.values())

    def describe(self) -> str:
        lines = ["Model routing (first match wins: role rule > tier > agent type > default):"]
        for t in AGENT_TYPES:
            ep = self.resolve(t)
            lines.append(f"  {t:<11} -> {ep.label or '(unset)'}   [{ep.source}]")
        for tier in TIERS:
            ep = self.tier_model(tier)
            if ep:
                lines.append(f"  tier {tier:<6} -> {ep.label}")
        for pattern, model in parse_role_rules(self.settings.get("MODEL_ROLE_RULES")):
            lines.append(f"  role {pattern:<6} -> {model}")
        pool = self.settings.get("MODEL_SPECIALIST_POOL")
        if pool:
            lines.append(f"  specialist pool -> {pool}")
        lines.append(
            f"  escalate on failure: {'on' if self.settings.get_bool('MODEL_ESCALATE_ON_FAILURE') else 'off'}"
        )
        return "\n".join(lines)
