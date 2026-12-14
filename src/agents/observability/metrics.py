"""Per-agent / per-model performance metrics (time, tokens, tokens/s, command time)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

_NS = 1_000_000_000


class MetricsCollector:
    """Thread-safe accumulator. Ollama timing stats are used when available."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.started = time.time()
        self.agents: dict[str, dict[str, Any]] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.commands: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def _bucket() -> dict[str, Any]:
        return {"calls": 0, "wall_s": 0.0, "prompt_tokens": 0, "gen_tokens": 0,
                "gen_s": 0.0, "prompt_s": 0.0, "load_s": 0.0, "out_chars": 0}

    def record_llm(self, agent: str, model: str, wall_s: float, stats: dict[str, Any] | None, out_chars: int) -> None:
        stats = stats or {}
        with self._lock:
            for key, store in ((agent, self.agents), (model, self.models)):
                b = store.setdefault(key, self._bucket())
                b["calls"] += 1
                b["wall_s"] += wall_s
                b["out_chars"] += out_chars
                b["prompt_tokens"] += int(stats.get("prompt_eval_count", 0) or 0)
                b["gen_tokens"] += int(stats.get("eval_count", 0) or 0)
                b["gen_s"] += (stats.get("eval_duration", 0) or 0) / _NS
                b["prompt_s"] += (stats.get("prompt_eval_duration", 0) or 0) / _NS
                b["load_s"] += (stats.get("load_duration", 0) or 0) / _NS
                if store is self.agents:
                    b["model"] = model

    def record_command(self, agent: str, command: str, wall_s: float, exit_code: int) -> None:
        with self._lock:
            self.commands.append({"agent": agent, "command": command[:200], "wall_s": round(wall_s, 2), "exit": exit_code})

    def record_event(self, kind: str, detail: str) -> None:
        with self._lock:
            self.events.append({"t": round(time.time() - self.started, 2), "kind": kind, "detail": detail[:300]})

    @staticmethod
    def _rates(b: dict[str, Any]) -> dict[str, Any]:
        out = dict(b)
        out["wall_s"] = round(b["wall_s"], 2)
        out["gen_tok_per_s"] = round(b["gen_tokens"] / b["gen_s"], 1) if b["gen_s"] else None
        out["prompt_tok_per_s"] = round(b["prompt_tokens"] / b["prompt_s"], 1) if b["prompt_s"] else None
        out["avg_call_s"] = round(b["wall_s"] / b["calls"], 2) if b["calls"] else None
        for k in ("gen_s", "prompt_s", "load_s"):
            out[k] = round(b[k], 2)
        return out

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "elapsed_s": round(time.time() - self.started, 1),
                "agents": {k: self._rates(v) for k, v in self.agents.items()},
                "models": {k: self._rates(v) for k, v in self.models.items()},
                "commands_total_s": round(sum(c["wall_s"] for c in self.commands), 2),
                "slowest_commands": sorted(self.commands, key=lambda c: -c["wall_s"])[:5],
                "events": list(self.events[-50:]),
            }

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        except OSError:
            pass

    def format_summary(self) -> str:
        s = self.summary()
        lines = [f"PERFORMANCE (elapsed {s['elapsed_s']}s, commands {s['commands_total_s']}s)"]
        lines.append(f"  {'agent':<16}{'model':<24}{'calls':>6}{'time s':>9}{'avg s':>8}{'gen tok':>9}{'tok/s':>8}{'load s':>8}")
        for name, b in sorted(s["agents"].items(), key=lambda kv: -kv[1]["wall_s"]):
            lines.append(
                f"  {name[:15]:<16}{str(b.get('model', ''))[:23]:<24}{b['calls']:>6}{b['wall_s']:>9}"
                f"{(b['avg_call_s'] or 0):>8}{b['gen_tokens']:>9}{(b['gen_tok_per_s'] or '-'):>8}{b['load_s']:>8}"
            )
        if s["slowest_commands"]:
            lines.append("  slowest commands: " + "; ".join(f"{c['command'][:40]} ({c['wall_s']}s)" for c in s["slowest_commands"][:3]))
        loads = sum(b["load_s"] for b in s["models"].values())
        if loads > 5:
            lines.append(f"  note: {loads:.0f}s spent loading models - keep them loaded (LLM_KEEP_ALIVE=-1, LLM_WARMUP=true) or use fewer distinct models.")
        return "\n".join(lines)
