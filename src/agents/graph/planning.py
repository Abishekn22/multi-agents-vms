"""Task-graph construction and validation for dynamic agent spawning.

The Planner LLM proposes tasks; everything here is deterministic so a weak or partially
wrong plan can never deadlock or corrupt the build:

* ids are made unique, unknown/self dependencies are dropped, cycles are broken;
* scopes are normalised, and any two tasks with overlapping write scopes that are not
  already ordered get an automatic dependency (so parallel agents never collide);
* oversized plans are capped, and an empty/invalid plan falls back to a sane default.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from src.agents.tools.workspace import normalize_scope_entry, scopes_overlap

ROLE_DEFAULT_SCOPES: dict[str, list[str]] = {
    "frontend": ["frontend/"],
    "ui": ["frontend/"],
    "backend": ["backend/"],
    "api": ["backend/"],
    "database": ["database/"],
    "db": ["database/"],
    "test": ["tests/"],
    "qa": ["tests/"],
    "doc": ["docs/"],
    "devops": ["scripts/"],
}

TIERS = ("light", "standard", "heavy")
_LIGHT_ROLE_RE = re.compile(r"(doc|readme|config|copy|content|static)")
_HEAVY_ROLE_RE = re.compile(r"(auth|security|payment|algorithm|realtime|sync|migration|integration)")


def infer_tier(role: str, raw_tier: Any = None) -> str:
    """Planner-provided tier, else a role-based guess."""
    tier = str(raw_tier or "").strip().lower()
    if tier in TIERS:
        return tier
    if tier in {"low", "simple", "easy", "small"}:
        return "light"
    if tier in {"high", "complex", "hard", "large"}:
        return "heavy"
    if _LIGHT_ROLE_RE.search(role):
        return "light"
    if _HEAVY_ROLE_RE.search(role):
        return "heavy"
    return "standard"


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def extract_json_object(raw_text: str, required_key: str | None = None) -> dict[str, Any]:
    """Parse the first JSON object in an LLM reply (tolerates fences, prose, raw newlines)."""
    text = (raw_text or "").strip()
    candidates = [text]
    candidates.extend(m.group(1).strip() for m in _FENCE_RE.finditer(text))
    decoder = json.JSONDecoder(strict=False)
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate, strict=False)
            if isinstance(parsed, dict) and (required_key is None or required_key in parsed):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc
        idx = 0
        while idx < len(candidate):
            start = candidate.find("{", idx)
            if start == -1:
                break
            try:
                parsed, _ = decoder.raw_decode(candidate, start)
                if isinstance(parsed, dict) and (required_key is None or required_key in parsed):
                    return parsed
            except json.JSONDecodeError as exc:
                last_error = exc
            idx = start + 1
    if last_error is not None:
        raise ValueError(f"No valid JSON object found ({last_error}).")
    raise ValueError(
        f"JSON object must contain '{required_key}'." if required_key else "No JSON object found."
    )


def _default_scope_for_role(role: str, backend_required: bool) -> list[str]:
    low = role.lower()
    for key, scope in ROLE_DEFAULT_SCOPES.items():
        if key in low:
            return list(scope)
    return ["frontend/"] if not backend_required else ["backend/"]


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in re.split(r"[,\n]", value) if v.strip()]
    if isinstance(value, Iterable):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def new_task(
    task_id: str,
    title: str,
    role: str,
    scope: list[str],
    description: str,
    depends_on: list[str] | None = None,
    deliverables: list[str] | None = None,
    origin: str = "planner",
    tier: str = "standard",
) -> dict[str, Any]:
    return {
        "id": task_id,
        "tier": tier if tier in TIERS else "standard",
        "escalation": 0,
        "model": "",
        "title": title,
        "role": role,
        "scope": scope,
        "depends_on": list(depends_on or []),
        "description": description,
        "deliverables": list(deliverables or []),
        "status": "pending",
        "attempts": 0,
        "messages": [],
        "ledger": {},
        "result": None,
        "origin": origin,
    }


def _reachable(graph: dict[str, set[str]], start: str, goal: str) -> bool:
    stack, seen = [start], set()
    while stack:
        node = stack.pop()
        if node == goal:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(graph.get(node, ()))
    return False


def _break_cycles(tasks: list[dict[str, Any]]) -> list[str]:
    """Remove dependency edges that close a cycle. Returns descriptions of removed edges."""
    removed: list[str] = []
    graph = {t["id"]: set(t["depends_on"]) for t in tasks}
    for task in tasks:
        for dep in list(task["depends_on"]):
            graph[task["id"]].discard(dep)
            if _reachable(graph, dep, task["id"]):
                task["depends_on"].remove(dep)
                removed.append(f"{task['id']}->{dep}")
            else:
                graph[task["id"]].add(dep)
    return removed


def serialize_scope_conflicts(
    tasks: list[dict[str, Any]], existing: list[dict[str, Any]] | None = None
) -> list[str]:
    """Add dependencies so tasks with overlapping write scopes never run concurrently."""
    added: list[str] = []
    ordered = list(existing or []) + list(tasks)
    graph = {t["id"]: set(t.get("depends_on", [])) for t in ordered}
    new_ids = {t["id"] for t in tasks}
    for j, later in enumerate(ordered):
        if later["id"] not in new_ids:
            continue
        for earlier in ordered[:j]:
            if earlier.get("status") in {"done", "partial", "failed", "cancelled"} and earlier[
                "id"
            ] not in new_ids:
                continue  # finished work cannot collide with new work
            overlap = any(
                scopes_overlap(a, b) for a in earlier["scope"] for b in later["scope"]
            )
            if not overlap:
                continue
            if _reachable(graph, later["id"], earlier["id"]) or _reachable(
                graph, earlier["id"], later["id"]
            ):
                continue
            later["depends_on"].append(earlier["id"])
            graph[later["id"]].add(earlier["id"])
            added.append(f"{later['id']}->{earlier['id']}")
    return added


def validate_plan(
    raw_tasks: Any,
    backend_required: bool,
    project_name: str = "",
    max_tasks: int = 14,
    id_prefix: str = "T",
    existing: list[dict[str, Any]] | None = None,
    origin: str = "planner",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalise planner output into a safe, schedulable task DAG. Returns (tasks, notes)."""
    notes: list[str] = []
    existing = existing or []
    existing_ids = {t["id"] for t in existing}
    if not isinstance(raw_tasks, list):
        return [], ["plan is not a list"]

    tasks: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}
    used = set(existing_ids)
    counter = 1
    for raw in raw_tasks:
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title") or raw.get("name") or "").strip()
        description = str(raw.get("description") or raw.get("details") or title).strip()
        if not title and not description:
            continue
        role = str(raw.get("role") or raw.get("agent") or "fullstack").strip().lower()
        role = re.sub(r"[^a-z0-9_-]+", "-", role).strip("-") or "fullstack"
        orig_id = str(raw.get("id") or "").strip()
        new_id = orig_id if orig_id and orig_id not in used else ""
        while not new_id or new_id in used:
            new_id = f"{id_prefix}{counter}"
            counter += 1
        used.add(new_id)
        if orig_id and orig_id not in id_map:
            id_map[orig_id] = new_id  # first occurrence wins; duplicates get fresh ids

        deliverables = [
            normalize_scope_entry(d, project_name).rstrip("/") for d in _as_list(raw.get("deliverables"))
        ]
        deliverables = [d for d in deliverables if d]
        scope = [normalize_scope_entry(s, project_name) for s in _as_list(raw.get("scope"))]
        scope = [s for s in scope if s]  # never allow whole-project scope for a planned task
        if not scope and deliverables:
            scope = sorted({d.rsplit("/", 1)[0] + "/" if "/" in d else d for d in deliverables})
        if not scope:
            scope = _default_scope_for_role(role, backend_required)
            notes.append(f"{new_id}: no scope given, defaulted to {scope}")

        task = new_task(
            new_id,
            title or description[:60],
            role,
            scope,
            description,
            depends_on=_as_list(raw.get("depends_on") or raw.get("dependencies")),
            deliverables=deliverables,
            origin=origin,
            tier=infer_tier(role, raw.get("tier") or raw.get("complexity")),
        )
        tasks.append(task)

    if len(tasks) > max_tasks:
        notes.append(f"plan capped from {len(tasks)} to {max_tasks} tasks")
        dropped = tasks[max_tasks:]
        tasks = tasks[:max_tasks]
        tail = tasks[-1]
        for extra in dropped:
            tail["description"] += f"\n\nAlso complete: {extra['title']} - {extra['description']}"
            for s in extra["scope"]:
                if s not in tail["scope"]:
                    tail["scope"].append(s)

    valid_ids = {t["id"] for t in tasks} | existing_ids
    for task in tasks:
        deps: list[str] = []
        for dep in task["depends_on"]:
            dep = id_map.get(dep, dep)
            if dep in valid_ids and dep != task["id"] and dep not in deps:
                deps.append(dep)
        task["depends_on"] = deps

    removed = _break_cycles(existing + tasks)
    if removed:
        notes.append(f"broke dependency cycles: {', '.join(removed)}")
    added = serialize_scope_conflicts(tasks, existing)
    if added:
        notes.append(f"serialized overlapping scopes: {', '.join(added)}")
    return tasks, notes


def fallback_plan(backend_required: bool) -> list[dict[str, Any]]:
    """Deterministic plan used when the Planner output is unusable."""
    raw: list[dict[str, Any]] = []
    if backend_required:
        raw.append(
            {
                "id": "T1",
                "title": "Backend API, data models and persistence",
                "role": "backend-api",
                "scope": ["backend/", "database/"],
                "description": "Implement the complete backend exactly per the API & Data Contract: "
                "models, persistence, validation, error handling, CORS, config via env vars, "
                "dependency manifest and .env.example (inside backend/).",
            }
        )
    raw.append(
        {
            "id": "T2",
            "title": "Frontend application",
            "role": "frontend-ui",
            "scope": ["frontend/"],
            "description": "Implement the complete frontend per the UI/UX specification"
            + (" and wire every API call exactly per the API contract" if backend_required else "")
            + ": project config, pages, components, state, styles, loading/empty/error states.",
        }
    )
    raw.append(
        {
            "id": "T3",
            "title": "Automated tests",
            "role": "tests",
            "scope": ["tests/"],
            "depends_on": ["T1", "T2"] if backend_required else ["T2"],
            "description": "Write focused automated tests for the core requirements of the "
            "implemented modules (read their files first) and document how to run them.",
        }
    )
    tasks, _ = validate_plan(raw, backend_required)
    return tasks


def dependents_of(tasks: list[dict[str, Any]], task_id: str) -> list[str]:
    """All transitive dependents of task_id (in plan order)."""
    result: list[str] = []
    frontier = {task_id}
    changed = True
    while changed:
        changed = False
        for task in tasks:
            if task["id"] in frontier or task["id"] in result:
                continue
            if frontier.intersection(task.get("depends_on", [])):
                result.append(task["id"])
                frontier.add(task["id"])
                changed = True
    return result


def critical_path_weights(tasks: list[dict[str, Any]]) -> dict[str, float]:
    """Longest remaining chain below each task (tier-weighted), for priority scheduling."""
    cost = {"light": 1.0, "standard": 2.0, "heavy": 3.0}
    children: dict[str, list[str]] = {t["id"]: [] for t in tasks}
    for t in tasks:
        for d in t.get("depends_on", []):
            if d in children:
                children[d].append(t["id"])
    by_id = {t["id"]: t for t in tasks}
    memo: dict[str, float] = {}

    def weight(tid: str, stack: frozenset[str] = frozenset()) -> float:
        if tid in memo:
            return memo[tid]
        if tid in stack:
            return 0.0
        own = cost.get(by_id[tid].get("tier", "standard"), 2.0)
        best = max((weight(c, stack | {tid}) for c in children[tid]), default=0.0)
        memo[tid] = own + best
        return memo[tid]

    return {t["id"]: weight(t["id"]) for t in tasks}
