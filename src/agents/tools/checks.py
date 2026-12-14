"""Deterministic quality gates that run without an LLM call.

* ``static_check_files``: fast syntax checks on the files an agent just wrote
  (Python compile, JSON parse, ``node --check`` for plain JS when Node is installed).
* ``contract_check``: compares backend routes, frontend API calls and the endpoints in the
  specification, reporting mismatches before the Integrator spends turns finding them.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

_NODE = shutil.which("node")


def static_check_files(project_root: Path, rel_paths: Iterable[str], timeout: float = 20.0) -> list[dict[str, str]]:
    """Return a list of {path, error} for files that fail a syntax check."""
    failures: list[dict[str, str]] = []
    root = Path(project_root)
    for rel in sorted(set(rel_paths)):
        path = root / rel
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".py":
                source = path.read_text(encoding="utf-8", errors="replace")
                compile(source, rel, "exec")
            elif suffix == ".json" and path.name not in {"tsconfig.json", "jsconfig.json"}:
                json.loads(path.read_text(encoding="utf-8", errors="replace"))
            elif suffix in {".js", ".cjs", ".mjs"} and _NODE:
                proc = subprocess.run(
                    [_NODE, "--check", str(path)], capture_output=True, text=True,
                    timeout=timeout, stdin=subprocess.DEVNULL,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip()
                    if "Cannot use import statement" not in err:  # ESM without "type": "module"
                        failures.append({"path": rel, "error": err[-800:]})
        except SyntaxError as exc:
            failures.append({"path": rel, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"})
        except json.JSONDecodeError as exc:
            failures.append({"path": rel, "error": f"Invalid JSON: {exc}"})
        except (OSError, subprocess.SubprocessError):
            continue
    return failures


# ---------------------------------------------------------------------------- contract
_PARAM_RE = re.compile(r"(\{[^}/]*\}|<[^>/]*>|:[A-Za-z_][\w]*|\$\{[^}]*\})")
_BACKEND_PATTERNS = [
    # FastAPI / Flask-style decorators: @app.get("/x"), @router.post('/x'), @bp.route("/x", methods=[...])
    re.compile(r"@\w+\.(get|post|put|patch|delete|route|api_route)\(\s*[\"']([^\"']*)[\"'](.*)"),
    # Express / Koa / Fastify: app.get('/x', ...), router.post("/x"
    re.compile(r"\b(?:app|router|server|api|routes)\.(get|post|put|patch|delete|all)\(\s*[\"'`]([^\"'`]*)[\"'`]"),
]
_PREFIX_RE = re.compile(r"APIRouter\([^)]*prefix\s*=\s*[\"']([^\"']+)[\"']")
_FLASK_BP_PREFIX_RE = re.compile(r"Blueprint\([^)]*url_prefix\s*=\s*[\"']([^\"']+)[\"']")
_INCLUDE_PREFIX_RE = re.compile(r"include_router\([^)]*prefix\s*=\s*[\"']([^\"']+)[\"']")
_EXPRESS_USE_RE = re.compile(r"\.use\(\s*[\"'`](/[^\"'`]*)[\"'`]\s*,")
_FRONT_CALL_RE = re.compile(
    r"(?:fetch|axios(?:\.(get|post|put|patch|delete))?|api(?:Client)?\.(get|post|put|patch|delete)|http\.(get|post|put|patch|delete)|request)\(\s*([`\"'])([^`\"']+)\4"
    r"(?:[^)]{0,200}?method\s*:\s*[\"'](\w+)[\"'])?",
    re.IGNORECASE,
)
_SPEC_ENDPOINT_RE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\b[`*\s|:]*\s*(/[A-Za-z0-9_\-/{}:<>.$]*)")


def _norm_path(path: str) -> str:
    path = re.sub(r"^https?://[^/]+", "", path.strip())
    path = re.sub(r"^\$\{[^}]*\}", "", path)  # ${API_BASE}/items -> /items
    path = path.split("?", 1)[0].split("#", 1)[0]
    path = _PARAM_RE.sub("{}", path)
    path = re.sub(r"/{2,}", "/", path)
    if not path.startswith("/"):
        path = "/" + path
    return path.rstrip("/") or "/"


def _matches(a: str, b: str) -> bool:
    """Lenient match: equal, or one is a suffix of the other (unresolved mount prefixes)."""
    if a == b:
        return True
    pa, pb = a.strip("/").split("/"), b.strip("/").split("/")
    short, long_ = (pa, pb) if len(pa) <= len(pb) else (pb, pa)
    if not short or short == [""]:
        return False
    tail = long_[-len(short):]
    return all(x == y or "{}" in (x, y) for x, y in zip(short, tail))


def _iter_files(root: Path, top: str, exts: set[str]) -> Iterable[Path]:
    base = root / top
    if not base.is_dir():
        return []
    skip = {"node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".git"}
    return [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts and not (set(p.parts) & skip)]


def extract_backend_routes(root: Path) -> list[dict[str, str]]:
    routes: list[dict[str, str]] = []
    for path in _iter_files(root, "backend", {".py", ".js", ".ts", ".mjs", ".cjs"}):
        text = path.read_text(encoding="utf-8", errors="replace")
        prefix = ""
        for rx in (_PREFIX_RE, _FLASK_BP_PREFIX_RE):
            m = rx.search(text)
            if m:
                prefix = m.group(1)
        for rx in _BACKEND_PATTERNS:
            for m in rx.finditer(text):
                method = m.group(1).upper()
                raw = m.group(2)
                if method in {"ROUTE", "API_ROUTE", "ALL"}:
                    methods = re.findall(r"[\"'](GET|POST|PUT|PATCH|DELETE)[\"']", m.group(3) if m.lastindex and m.lastindex >= 3 else "", re.I)
                    method = ",".join(x.upper() for x in methods) or "GET"
                routes.append({"method": method, "path": _norm_path(prefix + raw), "file": path.relative_to(root).as_posix()})
    return routes


def extract_frontend_calls(root: Path) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []
    for path in _iter_files(root, "frontend", {".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".html"}):
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in _FRONT_CALL_RE.finditer(text):
            url = m.group(5)
            if not ("/" in url) or url.startswith(("./", "../")) or re.search(r"\.(css|svg|png|jpg|js|json|html)$", url):
                continue
            if url.startswith("http") and not re.match(r"https?://(localhost|127\.0\.0\.1)", url):
                continue
            method = (m.group(1) or m.group(2) or m.group(3) or m.group(6) or "GET").upper()
            calls.append({"method": method, "path": _norm_path(url), "file": path.relative_to(root).as_posix()})
    return calls


def extract_spec_endpoints(spec: str) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for m in _SPEC_ENDPOINT_RE.finditer(spec or ""):
        key = (m.group(1).upper(), _norm_path(m.group(2)))
        if key[1] in {"/", ""} or key in seen:
            continue
        seen.add(key)
        out.append({"method": key[0], "path": key[1]})
    return out


def contract_check(project_root: Path, spec: str = "") -> dict[str, Any]:
    """Compare frontend calls / spec endpoints with implemented backend routes."""
    root = Path(project_root)
    routes = extract_backend_routes(root)
    calls = extract_frontend_calls(root)
    spec_eps = extract_spec_endpoints(spec)

    def implemented(method: str, path: str) -> bool:
        for r in routes:
            methods = r["method"].split(",")
            if _matches(r["path"], path) and (method in methods or "ALL" in methods):
                return True
        return False

    unmatched_calls = [c for c in calls if routes and not implemented(c["method"], c["path"])]
    missing_spec = [e for e in spec_eps if routes and not implemented(e["method"], e["path"])]
    return {
        "backend_routes": len(routes),
        "frontend_calls": len(calls),
        "spec_endpoints": len(spec_eps),
        "frontend_calls_without_backend_route": unmatched_calls[:30],
        "spec_endpoints_not_implemented": missing_spec[:30],
        "ok": not unmatched_calls and not missing_spec,
    }


def format_contract_report(report: dict[str, Any]) -> str:
    if report.get("ok"):
        return (f"Contract check passed ({report['backend_routes']} backend routes, "
                f"{report['frontend_calls']} frontend calls, {report['spec_endpoints']} spec endpoints).")
    lines = ["Contract check found mismatches (heuristic - verify before changing):"]
    for c in report["frontend_calls_without_backend_route"]:
        lines.append(f"  - frontend {c['method']} {c['path']} ({c['file']}) has no matching backend route")
    for e in report["spec_endpoints_not_implemented"]:
        lines.append(f"  - spec endpoint {e['method']} {e['path']} is not implemented in backend/")
    return "\n".join(lines)
