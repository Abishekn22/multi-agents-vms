"""Deterministic frontend integrity checks (no LLM, milliseconds).

Catches the structural mistakes parallel agents make most often in Vite/React projects:

* index.html outside the Vite root, or an entry <script> that points nowhere
* imports of files that do not exist (incl. Windows-only case mismatches)
* named/default imports that the target module does not export
* JSX inside .js/.ts files (Vite only transforms .jsx/.tsx)
* packages imported but missing from package.json
* Tailwind directives without Tailwind/PostCSS setup, stylesheets never imported
* unreachable modules and tests the frontend runner cannot find (warnings)

Each issue names the file that needs the fix so the orchestrator can route it to the agent
that owns that file.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

SKIP_DIRS = {"node_modules", "dist", "build", ".vite", "coverage", ".next", ".git", "__pycache__", ".venv", "venv"}
MODULE_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte")
RESOLVE_EXTS = MODULE_EXTS + (".json", ".css", ".scss", ".sass", ".less", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
NODE_BUILTINS = {
    "fs", "path", "url", "os", "http", "https", "crypto", "util", "events", "stream", "child_process",
    "buffer", "process", "assert", "zlib", "net", "tls", "querystring", "module", "readline", "worker_threads",
}
CONFIG_NAME_RE = re.compile(r"^(vite|vitest|tailwind|postcss|eslint|prettier|babel|jest|webpack|svelte|astro)\.config\.|^\.eslintrc")
TEST_NAME_RE = re.compile(r"(\.test\.|\.spec\.|__tests__|setupTests|test-utils|\.stories\.)")

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT_RE = re.compile(r"(?m)^\s*//.*$")
_IMPORT_RE = re.compile(r"""(?m)^\s*import\s+(?:type\s+)?(?:([\w$*{}\s,]+?)\s+from\s+)?["']([^"']+)["']""")
_EXPORT_FROM_RE = re.compile(r"""(?m)^\s*export\s+(?:type\s+)?(\*(?:\s+as\s+\w+)?|\{[^}]*\})\s+from\s+["']([^"']+)["']""")
_DYNAMIC_RE = re.compile(r"""(?:import|require)\(\s*["']([^"']+)["']\s*\)""")
_EXPORT_DECL_RE = re.compile(r"(?m)^\s*export\s+(?:declare\s+)?(?:async\s+)?(?:function\*?|class|const|let|var|interface|type|enum)\s+([\w$]+)")
_EXPORT_LIST_RE = re.compile(r"(?m)^\s*export\s+(?:type\s+)?\{([^}]*)\}(?!\s*from)")
_JSX_RE = re.compile(r"</[A-Za-z][\w.\-]*\s*>|<[A-Za-z][\w.]*(?:\s[^<>]*?)?/>|<>|</>")
_SCRIPT_RE = re.compile(r"<script\b([^>]*)>", re.I)
_LINK_CSS_RE = re.compile(r"<link\b[^>]*rel=[\"']stylesheet[\"'][^>]*>", re.I)
_ATTR_RE = re.compile(r"""(\w+)\s*=\s*["']([^"']*)["']""")
_TW3_RE = re.compile(r"@tailwind\s+(base|components|utilities)")
_TW4_RE = re.compile(r"""@import\s+["']tailwindcss["']""")
_TW_CLASS_RE = re.compile(r"""className\s*=\s*["'`][^"'`]*\b(?:bg|text|p|px|py|m|mx|my|flex|grid|rounded|shadow|w|h|gap|items|justify)-[\w/\[\]-]+""")


def _describe_exports(names: set[str], has_default: bool) -> str:
    parts = []
    if names:
        parts.append("named: " + ", ".join(sorted(names)))
    if has_default:
        parts.append("a default export - use `import X from ...`")
    return f" (it has {'; '.join(parts)})" if parts else " (it exports nothing)"


def _strip_comments(text: str) -> str:
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", text))


def _walk(base: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            yield Path(dirpath) / name


def _exists_exact_case(path: Path) -> tuple[bool, bool]:
    """(exists, case_matches). Windows/macOS file systems ignore case; Linux builds do not."""
    if not path.exists():
        return False, False
    try:
        return True, path.name in os.listdir(path.parent)
    except OSError:
        return True, True


def find_frontend_apps(project_root: Path) -> list[Path]:
    """Directories holding a frontend package.json (or a plain static index.html)."""
    root = Path(project_root)
    apps: list[Path] = []
    candidates = [root / "frontend", root]
    fe = root / "frontend"
    if fe.is_dir():
        candidates += [p for p in fe.iterdir() if p.is_dir() and p.name not in SKIP_DIRS]
    for cand in candidates:
        pkg = cand / "package.json"
        if pkg.is_file():
            try:
                data = json.loads(pkg.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                apps.append(cand)
                continue
            deps = {**data.get("dependencies", {}), **data.get("devDependencies", {})}
            if any(k in deps for k in ("vite", "react", "react-scripts", "vue", "svelte", "next", "@angular/core", "preact")):
                if cand not in apps:
                    apps.append(cand)
    if not apps and (fe / "index.html").is_file():
        apps.append(fe)
    return apps


class _App:
    def __init__(self, project_root: Path, base: Path) -> None:
        self.project_root = project_root
        self.base = base
        self.issues: list[dict[str, Any]] = []
        self.pkg: dict[str, Any] = {}
        pkg_path = base / "package.json"
        if pkg_path.is_file():
            try:
                self.pkg = json.loads(pkg_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                self.add(pkg_path, "invalid-package-json", f"package.json is not valid JSON ({exc}).")
        self.deps = {
            **self.pkg.get("dependencies", {}), **self.pkg.get("devDependencies", {}),
            **self.pkg.get("peerDependencies", {}),
        }
        self.is_cra = "react-scripts" in self.deps
        self.is_next = "next" in self.deps
        self.vite_config = next((base / n for n in ("vite.config.js", "vite.config.mjs", "vite.config.ts", "vite.config.cjs") if (base / n).is_file()), None)
        self.is_vite = "vite" in self.deps or self.vite_config is not None
        self.config_text = self.vite_config.read_text(encoding="utf-8", errors="replace") if self.vite_config else ""
        self.has_package = bool(self.pkg)

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def add(self, path: Path, code: str, message: str, severity: str = "error", target: Path | None = None) -> None:
        issue = {"path": self.rel(path), "code": code, "message": message, "severity": severity}
        if target is not None:
            issue["target"] = self.rel(target)
        self.issues.append(issue)

    # ---------------------------------------------------------------- vite root / entry
    def vite_root(self) -> Path:
        m = re.search(r"""root\s*:\s*["']([^"']+)["']""", self.config_text) or re.search(
            r"""root\s*:\s*(?:path\.)?(?:resolve|join)\([^,]*,\s*["']([^"']+)["']\)""", self.config_text
        )
        return (self.base / m.group(1)).resolve() if m else self.base.resolve()

    def alias_target(self) -> Path | None:
        m = re.search(r"""["']@["']\s*:\s*(?:path\.)?(?:resolve|join)\([^,]*,\s*["']([^"']+)["']\)""", self.config_text)
        if m:
            return (self.base / m.group(1)).resolve()
        if re.search(r"""["']@["']\s*:""", self.config_text) or re.search(r"""find\s*:\s*["']@["']""", self.config_text):
            return (self.base / "src").resolve()
        tsconfig = self.base / "jsconfig.json" if (self.base / "jsconfig.json").is_file() else self.base / "tsconfig.json"
        if tsconfig.is_file() and '"@/*"' in tsconfig.read_text(encoding="utf-8", errors="replace"):
            return (self.base / "src").resolve()
        return None

    def check_html(self) -> list[Path]:
        """Validate index.html location and entry scripts; returns entry module paths."""
        entries: list[Path] = []
        if self.is_next:
            return entries
        if self.is_cra:
            index = self.base / "public" / "index.html"
            if not index.is_file():
                self.add(self.base / "public/index.html", "missing-index-html", "Create React App needs public/index.html.")
            for name in ("src/index.js", "src/index.jsx", "src/index.tsx"):
                if (self.base / name).is_file():
                    entries.append(self.base / name)
            return entries
        root = self.vite_root() if self.is_vite else self.base
        index = root / "index.html"
        if not index.is_file():
            found = [p for p in _walk(self.base) if p.name == "index.html" and "public" not in p.parts]
            if found:
                self.add(found[0], "index-html-location",
                         f"Vite serves index.html from its root ({self.rel(root) or '.'}/), but it is at "
                         f"{self.rel(found[0])}. Move it to {self.rel(index)} (do not change the Vite root) "
                         "and make its <script type=\"module\" src=\"/src/main.jsx\"> point at the entry.",
                         target=index)
                index = found[0]
            else:
                self.add(index, "missing-index-html", f"No index.html found; create {self.rel(index)}.")
                return entries
        html = index.read_text(encoding="utf-8", errors="replace")
        module_scripts = 0
        for m in _SCRIPT_RE.finditer(html):
            attrs = dict((k.lower(), v) for k, v in _ATTR_RE.findall(m.group(1)))
            src = attrs.get("src")
            if not src or src.startswith(("http://", "https://", "//")):
                continue
            if attrs.get("type", "").lower() == "module":
                module_scripts += 1
            target = (root / src.lstrip("/")) if src.startswith("/") else (index.parent / src)
            exists, case_ok = _exists_exact_case(target)
            if not exists:
                self.add(index, "entry-missing", f"index.html loads '{src}' but {self.rel(target)} does not exist.", target=target)
            elif not case_ok:
                self.add(index, "case-mismatch", f"index.html loads '{src}' but the file name differs in letter case (breaks on Linux).", target=target)
            else:
                entries.append(target)
        for m in _LINK_CSS_RE.finditer(html):
            href = dict((k.lower(), v) for k, v in _ATTR_RE.findall(m.group(0))).get("href", "")
            if href and not href.startswith(("http://", "https://", "//")):
                target = (root / href.lstrip("/")) if href.startswith("/") else (index.parent / href)
                if not target.exists():
                    self.add(index, "stylesheet-missing", f"index.html links '{href}' but {self.rel(target)} does not exist.", target=target)
                else:
                    entries.append(target)
        if self.is_vite and module_scripts == 0:
            self.add(index, "no-module-entry", "index.html has no <script type=\"module\" src=\"/src/main.jsx\"> entry for Vite.")
        return entries

    # ---------------------------------------------------------------- module graph
    def modules(self) -> list[Path]:
        return [p for p in _walk(self.base) if p.suffix.lower() in MODULE_EXTS]

    def resolve(self, importer: Path, spec: str) -> tuple[Path | None, Path]:
        """Resolve a relative/alias import. Returns (resolved or None, best-guess target)."""
        alias = None
        if spec.startswith("@/"):
            alias = self.alias_target()
            base = (alias or (self.base / "src")) / spec[2:]
        elif spec.startswith("/"):
            base = (self.vite_root() if self.is_vite else self.base) / spec.lstrip("/")
        else:
            base = importer.parent / spec
        candidates = [base] + [Path(str(base) + ext) for ext in RESOLVE_EXTS] + [base / f"index{ext}" for ext in MODULE_EXTS]
        for cand in candidates:
            if cand.is_file():
                return cand, cand
        guess = base if base.suffix else Path(str(base) + (".jsx" if importer.suffix in {".jsx", ".tsx"} else importer.suffix or ".js"))
        return None, guess

    @staticmethod
    def parse_exports(text: str) -> tuple[bool, set[str], bool]:
        clean = _strip_comments(text)
        names = set(_EXPORT_DECL_RE.findall(clean))
        has_default = bool(re.search(r"(?m)^\s*export\s+default\b", clean))
        for group in _EXPORT_LIST_RE.findall(clean):
            for part in group.split(","):
                part = part.strip()
                if not part:
                    continue
                exported = part.split(" as ")[-1].strip()
                if exported == "default":
                    has_default = True
                else:
                    names.add(exported)
        wildcard = bool(re.search(r"(?m)^\s*export\s+\*\s+from", clean))
        for group, _ in _EXPORT_FROM_RE.findall(clean):
            if group.startswith("{"):
                for part in group.strip("{} ").split(","):
                    if part.strip():
                        exported = part.strip().split(" as ")[-1].strip()
                        if exported == "default":
                            has_default = True
                        else:
                            names.add(exported)
        if re.search(r"module\.exports\s*=", clean):
            has_default, wildcard = True, True
        return has_default, names, wildcard

    @staticmethod
    def parse_clause(clause: str) -> tuple[str | None, list[str], bool]:
        clause = (clause or "").strip()
        if not clause:
            return None, [], False
        if clause.startswith("type "):
            return None, [], False
        namespace = "*" in clause
        default = None
        named: list[str] = []
        brace = re.search(r"\{([^}]*)\}", clause)
        head = clause[: brace.start()] if brace else clause
        head = head.replace(",", " ").split()
        if head and head[0] != "*" and not head[0].startswith("*"):
            default = head[0]
        if brace:
            for part in brace.group(1).split(","):
                part = part.strip()
                if not part or part.startswith("type "):
                    continue
                named.append(part.split(" as ")[0].strip())
        return default, named, namespace

    def check_modules(self, entries: list[Path]) -> None:
        modules = self.modules()
        graph: dict[Path, set[Path]] = {}
        export_cache: dict[Path, tuple[bool, set[str], bool]] = {}
        css_imported: set[Path] = set(p.resolve() for p in entries if p.suffix == ".css")
        jsx_tools = self.is_vite and not self.is_cra
        for mod in modules:
            text = mod.read_text(encoding="utf-8", errors="replace")
            clean = _strip_comments(text)
            is_config = bool(CONFIG_NAME_RE.match(mod.name)) and mod.parent == self.base
            graph[mod.resolve()] = set()
            if jsx_tools and mod.suffix in {".js", ".ts"} and not is_config and _JSX_RE.search(clean):
                self.add(mod, "jsx-in-js",
                         f"{mod.name} contains JSX but has a {mod.suffix} extension; Vite only compiles JSX in "
                         f".jsx/.tsx files. Rename it to {mod.stem}{mod.suffix}x and update its imports.")
            imports = [(c, s) for c, s in _IMPORT_RE.findall(clean)]
            imports += [(g if g.startswith("{") else "", s) for g, s in _EXPORT_FROM_RE.findall(clean)]
            imports += [("", s) for s in _DYNAMIC_RE.findall(clean)]
            for clause, spec in imports:
                spec = spec.strip()
                if spec.startswith(("http:", "https:", "data:", "virtual:", "node:", "/@", "~")) or "?" in spec:
                    continue
                if spec.startswith((".", "/", "@/")):
                    if spec.startswith("@/") and self.alias_target() is None and self.is_vite:
                        self.add(mod, "alias-missing", f"imports '{spec}' but no '@' alias is configured in vite.config; use a relative path.")
                        continue
                    resolved, guess = self.resolve(mod, spec)
                    if resolved is None:
                        self.add(mod, "missing-module", f"{mod.name} imports '{spec}' but {self.rel(guess)} does not exist.", target=guess)
                        continue
                    exists, case_ok = _exists_exact_case(resolved)
                    if not case_ok:
                        self.add(mod, "case-mismatch", f"imports '{spec}' but the real file is named differently in letter case (works on Windows, breaks on Linux/CI).", target=resolved)
                    if resolved.suffix in {".css", ".scss", ".sass", ".less"}:
                        css_imported.add(resolved.resolve())
                        continue
                    graph[mod.resolve()].add(resolved.resolve())
                    if resolved.suffix in MODULE_EXTS and clause and not clause.strip().startswith("*"):
                        if resolved not in export_cache:
                            export_cache[resolved] = self.parse_exports(resolved.read_text(encoding="utf-8", errors="replace"))
                        has_default, names, wildcard = export_cache[resolved]
                        default, named, namespace = self.parse_clause(clause)
                        if clause.startswith("{"):
                            default, named, namespace = None, self.parse_clause(clause)[1], False
                        if namespace or wildcard:
                            continue
                        if default and not has_default and resolved.suffix not in {".vue", ".svelte"}:
                            self.add(mod, "no-default-export",
                                     f"imports default '{default}' from '{spec}', but {resolved.name} has no `export default`"
                                     + (f" (it exports: {', '.join(sorted(names))})" if names else "") + ".",
                                     target=resolved)
                        for name in named:
                            if name not in names:
                                self.add(mod, "missing-export",
                                         f"imports {{ {name} }} from '{spec}', but {resolved.name} does not export '{name}'"
                                         + _describe_exports(names, has_default) + ".",
                                         target=resolved)
                else:
                    pkg = "/".join(spec.split("/")[:2]) if spec.startswith("@") else spec.split("/")[0]
                    if pkg in NODE_BUILTINS or not self.has_package:
                        continue
                    if pkg not in self.deps:
                        self.add(self.base / "package.json", "missing-dependency",
                                 f"'{pkg}' is imported by {self.rel(mod)} but is not listed in package.json dependencies.")
        self._check_reachability(graph, entries)
        self._check_styles(css_imported)

    def _check_reachability(self, graph: dict[Path, set[Path]], entries: list[Path]) -> None:
        starts = [p.resolve() for p in entries if p.suffix in MODULE_EXTS]
        if not starts:
            return
        seen: set[Path] = set()
        stack = list(starts)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(graph.get(node, ()))
        for mod in graph:
            name = mod.name
            if mod in seen or TEST_NAME_RE.search(str(mod)) or (CONFIG_NAME_RE.match(name) and mod.parent == self.base.resolve()):
                continue
            if "public" in mod.parts:
                continue
            self.add(mod, "unused-module", f"{self.rel(mod)} is never imported from the app entry (dead or disconnected code).", severity="warning")

    def _check_styles(self, css_imported: set[Path]) -> None:
        css_files = [p for p in _walk(self.base) if p.suffix in {".css", ".scss", ".sass", ".less"} and "public" not in p.parts]
        any_tw = False
        for css in css_files:
            text = css.read_text(encoding="utf-8", errors="replace")
            v3, v4 = bool(_TW3_RE.search(text)), bool(_TW4_RE.search(text))
            any_tw = any_tw or v3 or v4
            if css.resolve() not in css_imported and not self.is_next:
                self.add(css, "css-not-imported",
                         f"{self.rel(css)} is never imported (add `import './{css.name}'` in the entry, e.g. src/main.jsx)"
                         + (" - its Tailwind directives have no effect." if (v3 or v4) else "."),
                         severity="error" if (v3 or v4) else "warning")
            if v3:
                cfg = any((self.base / f"tailwind.config.{e}").is_file() for e in ("js", "cjs", "mjs", "ts"))
                postcss = any((self.base / f"postcss.config.{e}").is_file() for e in ("js", "cjs", "mjs")) or "postcss" in self.pkg
                missing = []
                if not cfg:
                    missing.append("tailwind.config.js (with content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'])")
                if not postcss:
                    missing.append("postcss.config.js (plugins: tailwindcss, autoprefixer)")
                if "tailwindcss" not in self.deps:
                    missing.append("devDependencies tailwindcss@^3, postcss, autoprefixer")
                if missing:
                    self.add(css, "tailwind-setup", "uses @tailwind directives but Tailwind is not set up: missing " + "; ".join(missing) + ".")
            if v4 and "@tailwindcss/vite" not in self.deps and "@tailwindcss/postcss" not in self.deps:
                self.add(css, "tailwind-setup", "uses `@import \"tailwindcss\"` (Tailwind v4) but neither @tailwindcss/vite nor @tailwindcss/postcss is installed/configured.")
        if not any_tw and "tailwindcss" not in self.deps:
            uses = [m for m in self.modules() if _TW_CLASS_RE.search(m.read_text(encoding="utf-8", errors="replace"))]
            if len(uses) >= 2:
                self.add(uses[0], "tailwind-classes-without-tailwind",
                         f"{len(uses)} files use Tailwind-style classes (bg-*, text-*, p-*) but Tailwind is not installed, so they render unstyled.",
                         severity="warning")

    def check_package(self) -> None:
        if not self.has_package:
            return
        scripts = self.pkg.get("scripts", {})
        if self.is_vite and "build" not in scripts:
            self.add(self.base / "package.json", "missing-script", "package.json has no \"build\" script (expected \"vite build\").")
        tests = [p for p in _walk(self.base) if TEST_NAME_RE.search(p.name) and p.suffix in MODULE_EXTS]
        if tests and "test" not in scripts:
            self.add(self.base / "package.json", "missing-script", "test files exist but package.json has no \"test\" script (e.g. \"vitest run\").", severity="warning")
        outside = [p for p in _walk(self.project_root / "tests") if p.suffix in {".jsx", ".tsx"} or (p.suffix in {".js", ".ts"} and "react" in p.read_text(encoding="utf-8", errors="replace"))] if (self.project_root / "tests").is_dir() else []
        if outside:
            self.add(outside[0], "tests-outside-frontend",
                     f"{len(outside)} frontend test file(s) are in tests/, outside {self.rel(self.base)}/ - the frontend test runner will not find them. Put them under {self.rel(self.base)}/src/.",
                     severity="warning")


def check_frontend(project_root: Path) -> list[dict[str, Any]]:
    """Run every frontend check. Returns issues: {path, code, message, severity[, target]}."""
    root = Path(project_root)
    issues: list[dict[str, Any]] = []
    for base in find_frontend_apps(root):
        app = _App(root, base)
        entries = app.check_html()
        app.check_package()
        if app.has_package:
            app.check_modules(entries)
        issues.extend(app.issues)
    seen: set[tuple[str, str, str]] = set()
    unique = []
    for issue in issues:
        key = (issue["path"], issue["code"], issue["message"])
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


def format_issues(issues: list[dict[str, Any]], limit: int = 25) -> str:
    lines = []
    for issue in issues[:limit]:
        lines.append(f"- [{issue['severity']}] {issue['path']}: {issue['message']}")
    if len(issues) > limit:
        lines.append(f"- ... and {len(issues) - limit} more")
    return "\n".join(lines)


_BUILD_PATH_RE = re.compile(r"""((?:[A-Za-z]:)?[\w./\\ -]*?(?:src|frontend)[\w./\\-]*\.(?:jsx?|tsx?|vue|svelte|css|html|mjs|cjs))""")


def paths_in_build_output(output: str, project_root: Path) -> list[str]:
    """Project-relative file paths mentioned in a build log (for routing errors to owners)."""
    root = Path(project_root).resolve()
    found: list[str] = []
    for raw in _BUILD_PATH_RE.findall(output or ""):
        cand = raw.strip().replace("\\", "/")
        for base in (Path(cand), root / cand, root / "frontend" / cand):
            try:
                resolved = base.resolve()
                if resolved.is_file() and root in resolved.parents:
                    rel = resolved.relative_to(root).as_posix()
                    if rel not in found:
                        found.append(rel)
                    break
            except (OSError, ValueError):
                continue
    return found


# ------------------------------------------------------------------------------- auto-fix
AUTO_FIXABLE = {"jsx-in-js", "index-html-location", "css-not-imported", "tailwind-setup"}


def _rel_import(from_file: Path, to_file: Path) -> str:
    rel = os.path.relpath(to_file, from_file.parent).replace("\\", "/")
    return rel if rel.startswith(".") else f"./{rel}"


def _module_entry(app: "_App") -> Path | None:
    root = app.vite_root() if app.is_vite else app.base
    index = root / "index.html"
    if not index.is_file():
        return None
    for m in _SCRIPT_RE.finditer(index.read_text(encoding="utf-8", errors="replace")):
        attrs = dict((k.lower(), v) for k, v in _ATTR_RE.findall(m.group(1)))
        src = attrs.get("src", "")
        if attrs.get("type", "").lower() == "module" and src and not src.startswith("http"):
            target = (root / src.lstrip("/")) if src.startswith("/") else (index.parent / src)
            if target.is_file():
                return target
    return None


def auto_fix(project_root: Path, issues: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Apply safe, mechanical fixes. Returns [{path, fix, renamed_from?}] for each change made."""
    root = Path(project_root).resolve()
    fixes: list[dict[str, str]] = []
    apps = {base.resolve(): _App(root, base) for base in find_frontend_apps(root)}

    def app_for(path: Path) -> "_App | None":
        for base, app in apps.items():
            if base == path or base in path.parents:
                return app
        return None

    # 1) index.html outside the Vite root -> move it and make its script/link paths root-absolute.
    for issue in [i for i in issues if i["code"] == "index-html-location"]:
        src_html, dest = root / issue["path"], root / issue.get("target", "")
        app = app_for(src_html.resolve())
        if app is None or not src_html.is_file() or dest.exists() or not issue.get("target"):
            continue
        vroot = app.vite_root()
        html = src_html.read_text(encoding="utf-8", errors="replace")

        def _absolutize(m: re.Match[str]) -> str:
            attr, quote, value = m.group(1), m.group(2), m.group(3)
            if value.startswith(("http:", "https:", "//", "/", "data:", "#")):
                return m.group(0)
            target = (src_html.parent / value).resolve()
            try:
                return f"{attr}={quote}/{target.relative_to(vroot).as_posix()}{quote}"
            except ValueError:
                return m.group(0)

        html = re.sub(r"""\b(src|href)=(["'])([^"']+)\2""", _absolutize, html)
        dest.write_text(html, encoding="utf-8")
        src_html.unlink()
        fixes.append({"path": issue["target"], "fix": f"moved index.html from {issue['path']} into the Vite root"})

    # 2) JSX in .js/.ts -> rename to .jsx/.tsx and update explicit-extension imports.
    renames: dict[Path, Path] = {}
    for issue in [i for i in issues if i["code"] == "jsx-in-js"]:
        old = root / issue["path"]
        new = old.with_suffix(old.suffix + "x")
        if old.is_file() and not new.exists():
            old.rename(new)
            renames[old.resolve()] = new.resolve()
            fixes.append({"path": new.relative_to(root).as_posix(), "fix": f"renamed {old.name} -> {new.name} (JSX needs .jsx)", "renamed_from": issue["path"]})
    if renames:
        for app in apps.values():
            for mod in app.modules():
                text = mod.read_text(encoding="utf-8", errors="replace")
                changed = text
                for old, new in renames.items():
                    for spec in set(re.findall(r"""["'](\.{1,2}/[^"']*?%s)["']""" % re.escape(old.name), text)):
                        if (mod.parent / spec).resolve() == old:
                            changed = changed.replace(f"'{spec}'", f"'{spec}x'").replace(f'"{spec}"', f'"{spec}x"')
                if changed != text:
                    mod.write_text(changed, encoding="utf-8")
                    fixes.append({"path": mod.relative_to(root).as_posix(), "fix": "updated imports after .jsx rename"})
        index_files = [p for p in _walk(root / "frontend") if p.name == "index.html"] if (root / "frontend").is_dir() else []
        for html_file in index_files:
            text = html_file.read_text(encoding="utf-8", errors="replace")
            changed = text
            for old, new in renames.items():
                changed = re.sub(r"""(src=["'][^"']*)%s(["'])""" % re.escape(old.name), r"\g<1>%s\2" % new.name, changed)
            if changed != text:
                html_file.write_text(changed, encoding="utf-8")
                fixes.append({"path": html_file.relative_to(root).as_posix(), "fix": "updated entry script after .jsx rename"})

    # 3) Tailwind v3 directives without setup -> add config files and devDependencies.
    for issue in [i for i in issues if i["code"] == "tailwind-setup" and "@tailwind directives" in i["message"]]:
        app = app_for((root / issue["path"]).resolve())
        if app is None or not app.has_package:
            continue
        esm = app.pkg.get("type") == "module"
        ext = "js" if esm else "cjs"
        export = "export default" if esm else "module.exports ="
        if not any((app.base / f"tailwind.config.{e}").is_file() for e in ("js", "cjs", "mjs", "ts")):
            (app.base / f"tailwind.config.{ext}").write_text(
                f"/** @type {{import('tailwindcss').Config}} */\n{export} {{\n"
                "  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],\n  theme: { extend: {} },\n  plugins: [],\n};\n",
                encoding="utf-8",
            )
            fixes.append({"path": app.rel(app.base / f"tailwind.config.{ext}"), "fix": "added Tailwind config"})
        if not any((app.base / f"postcss.config.{e}").is_file() for e in ("js", "cjs", "mjs")) and "postcss" not in app.pkg:
            (app.base / f"postcss.config.{ext}").write_text(
                f"{export} {{\n  plugins: {{\n    tailwindcss: {{}},\n    autoprefixer: {{}},\n  }},\n}};\n", encoding="utf-8"
            )
            fixes.append({"path": app.rel(app.base / f"postcss.config.{ext}"), "fix": "added PostCSS config for Tailwind"})
        dev = app.pkg.setdefault("devDependencies", {})
        added = []
        for name, version in (("tailwindcss", "^3.4.10"), ("postcss", "^8.4.41"), ("autoprefixer", "^10.4.19")):
            if name not in app.deps:
                dev[name] = version
                added.append(name)
        if added:
            (app.base / "package.json").write_text(json.dumps(app.pkg, indent=2) + "\n", encoding="utf-8")
            fixes.append({"path": app.rel(app.base / "package.json"), "fix": f"added devDependencies: {', '.join(added)}"})

    # 4) Stylesheets never imported -> import them from the entry module.
    css_issues = [i for i in issues if i["code"] == "css-not-imported" and not i["path"].endswith(".module.css")]
    for issue in css_issues:
        css = (root / issue["path"]).resolve()
        app = app_for(css)
        entry = _module_entry(app) if app else None
        if not css.is_file() or entry is None:
            continue
        text = entry.read_text(encoding="utf-8", errors="replace")
        line = f"import '{_rel_import(entry, css)}';"
        if line in text:
            continue
        lines = text.splitlines()
        last_import = max((i for i, ln in enumerate(lines) if re.match(r"\s*import\s", ln)), default=-1)
        lines.insert(last_import + 1, line)
        entry.write_text("\n".join(lines) + "\n", encoding="utf-8")
        fixes.append({"path": entry.relative_to(root).as_posix(), "fix": f"imported {css.name} in the entry module"})
    return fixes
