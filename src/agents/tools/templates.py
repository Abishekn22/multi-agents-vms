"""Deterministic scaffold templates: boilerplate is written instantly instead of by an LLM.

Detection reads the specification's tech stack. Templates never overwrite existing files,
and agents may freely modify the scaffold afterwards.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.agents.tools.workspace import ProjectWorkspace


def _react_vite(app: str, api_url: str) -> dict[str, str]:
    slug = re.sub(r"[^a-z0-9-]+", "-", app.lower()).strip("-") or "app"
    package = {
        "name": f"{slug}-frontend",
        "private": True,
        "version": "0.1.0",
        "type": "module",
        "scripts": {"dev": "vite", "build": "vite build", "preview": "vite preview", "test": "vitest run"},
        "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1"},
        "devDependencies": {
            "@testing-library/jest-dom": "^6.4.8",
            "@testing-library/react": "^16.0.0",
            "@vitejs/plugin-react": "^4.3.1",
            "jsdom": "^24.1.1",
            "vite": "^5.4.0",
            "vitest": "^2.0.5",
        },
    }
    return {
        "frontend/package.json": json.dumps(package, indent=2) + "\n",
        "frontend/vite.config.js": (
            "import { defineConfig } from 'vite';\nimport react from '@vitejs/plugin-react';\n\n"
            "// index.html lives in this folder (the Vite root); the entry is src/main.jsx.\n"
            "export default defineConfig({\n  plugins: [react()],\n  server: { port: 5173, host: true },\n"
            "  test: { environment: 'jsdom', globals: true, setupFiles: './src/setupTests.js' },\n});\n"
        ),
        "frontend/index.html": (
            "<!doctype html>\n<html lang=\"en\">\n  <head>\n    <meta charset=\"UTF-8\" />\n"
            "    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            f"    <title>{app}</title>\n  </head>\n  <body>\n    <div id=\"root\"></div>\n"
            "    <script type=\"module\" src=\"/src/main.jsx\"></script>\n  </body>\n</html>\n"
        ),
        "frontend/src/main.jsx": (
            "import React from 'react';\nimport ReactDOM from 'react-dom/client';\nimport App from './App.jsx';\n"
            "import './index.css';\n\nReactDOM.createRoot(document.getElementById('root')).render(\n"
            "  <React.StrictMode>\n    <App />\n  </React.StrictMode>,\n);\n"
        ),
        "frontend/src/App.jsx": (
            f"export default function App() {{\n  return (\n    <main className=\"app\">\n      <h1>{app}</h1>\n"
            "    </main>\n  );\n}\n"
        ),
        "frontend/src/index.css": (
            ":root {\n  font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;\n  color: #1f2933;\n"
            "  background: #f7f8fa;\n}\n\n* { box-sizing: border-box; }\n\nbody { margin: 0; }\n\n"
            ".app {\n  max-width: 1100px;\n  margin: 0 auto;\n  padding: 24px;\n}\n"
        ),
        "frontend/src/api/client.js": (
            f"const API_URL = import.meta.env.VITE_API_URL || '{api_url}';\n\n"
            "export async function request(path, { method = 'GET', body, headers = {} } = {}) {\n"
            "  const res = await fetch(`${API_URL}${path}`, {\n    method,\n"
            "    headers: { 'Content-Type': 'application/json', ...headers },\n"
            "    body: body !== undefined ? JSON.stringify(body) : undefined,\n  });\n"
            "  const text = await res.text();\n  const data = text ? JSON.parse(text) : null;\n"
            "  if (!res.ok) {\n    const message = (data && (data.detail || data.error || data.message)) || res.statusText;\n"
            "    throw new Error(message);\n  }\n  return data;\n}\n\n"
            "export const api = {\n  get: (path) => request(path),\n  post: (path, body) => request(path, { method: 'POST', body }),\n"
            "  put: (path, body) => request(path, { method: 'PUT', body }),\n"
            "  patch: (path, body) => request(path, { method: 'PATCH', body }),\n"
            "  delete: (path) => request(path, { method: 'DELETE' }),\n};\n"
        ),
        "frontend/.env.example": f"VITE_API_URL={api_url}\n",
        "frontend/src/setupTests.js": "import '@testing-library/jest-dom/vitest';\n",
        "frontend/src/App.test.jsx": (
            "import { render, screen } from '@testing-library/react';\nimport App from './App.jsx';\n\n"
            "describe('App', () => {\n  it('renders the application title', () => {\n    render(<App />);\n"
            f"    expect(screen.getByRole('heading', {{ name: /{re.escape(app)}/i }})).toBeInTheDocument();\n"
            "  });\n});\n"
        ),
    }


def _tailwind(files: dict[str, str]) -> dict[str, str]:
    """Tailwind v3 setup on top of react-vite (config, PostCSS, directives, deps)."""
    out = dict(files)
    pkg = json.loads(out["frontend/package.json"])
    pkg["devDependencies"].update({"autoprefixer": "^10.4.19", "postcss": "^8.4.41", "tailwindcss": "^3.4.10"})
    pkg["devDependencies"] = dict(sorted(pkg["devDependencies"].items()))
    out["frontend/package.json"] = json.dumps(pkg, indent=2) + "\n"
    out["frontend/tailwind.config.js"] = (
        "/** @type {import('tailwindcss').Config} */\nexport default {\n"
        "  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],\n  theme: { extend: {} },\n  plugins: [],\n};\n"
    )
    out["frontend/postcss.config.js"] = "export default {\n  plugins: {\n    tailwindcss: {},\n    autoprefixer: {},\n  },\n};\n"
    out["frontend/src/index.css"] = "@tailwind base;\n@tailwind components;\n@tailwind utilities;\n\n" + out["frontend/src/index.css"]
    return out


def _static_html(app: str) -> dict[str, str]:
    return {
        "frontend/index.html": (
            "<!doctype html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            f"  <title>{app}</title>\n  <link rel=\"stylesheet\" href=\"styles.css\" />\n</head>\n<body>\n"
            f"  <main class=\"app\">\n    <h1>{app}</h1>\n  </main>\n  <script src=\"app.js\" defer></script>\n</body>\n</html>\n"
        ),
        "frontend/styles.css": (
            ":root { font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; color: #1f2933; background: #f7f8fa; }\n"
            "* { box-sizing: border-box; }\nbody { margin: 0; }\n.app { max-width: 960px; margin: 0 auto; padding: 24px; }\n"
        ),
        "frontend/app.js": "'use strict';\n\ndocument.addEventListener('DOMContentLoaded', () => {\n  // App logic is implemented by the frontend agents.\n});\n",
    }


def _fastapi(app: str, origins: list[str]) -> dict[str, str]:
    origin_list = ", ".join(f'"{o}"' for o in origins)
    return {
        "backend/requirements.txt": "fastapi>=0.110\nuvicorn[standard]>=0.29\npydantic>=2.6\npython-dotenv>=1.0\n",
        "backend/app/__init__.py": "",
        "backend/app/config.py": (
            "import os\n\nfrom dotenv import load_dotenv\n\nload_dotenv()\n\n"
            f"APP_NAME = os.getenv(\"APP_NAME\", \"{app}\")\n"
            f"CORS_ORIGINS = [o.strip() for o in os.getenv(\"CORS_ORIGINS\", \"{','.join(origins)}\").split(\",\") if o.strip()]\n"
            "PORT = int(os.getenv(\"PORT\", \"8000\"))\n"
        ),
        "backend/app/main.py": (
            "from fastapi import FastAPI\nfrom fastapi.middleware.cors import CORSMiddleware\n\n"
            "from app.config import APP_NAME, CORS_ORIGINS\n\napp = FastAPI(title=APP_NAME)\n\n"
            "app.add_middleware(\n    CORSMiddleware,\n    allow_origins=CORS_ORIGINS,\n    allow_credentials=True,\n"
            "    allow_methods=[\"*\"],\n    allow_headers=[\"*\"],\n)\n\n\n"
            "@app.get(\"/health\")\ndef health() -> dict:\n    return {\"status\": \"ok\"}\n"
        ),
        "backend/.env.example": f"APP_NAME={app}\nPORT=8000\nCORS_ORIGINS={','.join(origins)}\n",
        "backend/README.md": (
            f"# {app} backend\n\n```bash\ncd backend\npython -m venv .venv\n"
            "pip install -r requirements.txt\nuvicorn app.main:app --reload --port 8000\n```\n"
            f"\nAllowed CORS origins default to: {origin_list}\n"
        ),
    }


def _express(app: str, origins: list[str]) -> dict[str, str]:
    slug = re.sub(r"[^a-z0-9-]+", "-", app.lower()).strip("-") or "app"
    package = {
        "name": f"{slug}-backend",
        "version": "0.1.0",
        "private": True,
        "type": "module",
        "main": "src/server.js",
        "scripts": {"start": "node src/server.js", "dev": "node --watch src/server.js"},
        "dependencies": {"cors": "^2.8.5", "dotenv": "^16.4.5", "express": "^4.19.2"},
    }
    return {
        "backend/package.json": json.dumps(package, indent=2) + "\n",
        "backend/src/app.js": (
            "import express from 'express';\nimport cors from 'cors';\n\n"
            f"const origins = (process.env.CORS_ORIGINS || '{','.join(origins)}').split(',').map((o) => o.trim()).filter(Boolean);\n\n"
            "export const app = express();\napp.use(cors({ origin: origins }));\napp.use(express.json());\n\n"
            "app.get('/health', (_req, res) => res.json({ status: 'ok' }));\n"
        ),
        "backend/src/server.js": (
            "import 'dotenv/config';\nimport { app } from './app.js';\n\nconst port = Number(process.env.PORT || 3001);\n\n"
            "app.use((err, _req, res, _next) => {\n  console.error(err);\n"
            "  res.status(err.status || 500).json({ error: err.expose ? err.message : 'Internal server error' });\n});\n\n"
            "app.listen(port, () => console.log(`API listening on http://localhost:${port}`));\n"
        ),
        "backend/.env.example": f"PORT=3001\nCORS_ORIGINS={','.join(origins)}\n",
    }


TEMPLATE_NAMES = ("react-vite", "tailwind", "static-html", "fastapi", "express")


def detect_templates(spec: str, backend_required: bool) -> list[str]:
    """Pick templates from the spec's tech stack; unknown stacks get none (the LLM builds them)."""
    text = (spec or "").lower()
    stack = text
    m = re.search(r"tech stack(.*?)(?:\n#+\s|\n\d+\.\s+folder|\Z)", text, re.S)
    if m:
        stack = m.group(1)
    chosen: list[str] = []
    other_front = re.search(r"\b(next\.?js|nuxt|angular|svelte|vue|remix|astro|flutter|react native)\b", stack)
    if re.search(r"\breact\b", stack) and not other_front:
        chosen.append("react-vite")
        if re.search(r"\btailwind", stack):
            chosen.append("tailwind")
    elif not other_front and not re.search(r"\breact\b", stack) and re.search(r"\b(html|vanilla|plain javascript|static)\b", stack):
        chosen.append("static-html")
    if backend_required:
        if re.search(r"\bfastapi\b", stack):
            chosen.append("fastapi")
        elif re.search(r"\bexpress\b", stack):
            chosen.append("express")
    return chosen


def render_templates(names: list[str], app: str) -> dict[str, str]:
    origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
    api_url = "http://localhost:8000" if "fastapi" in names else "http://localhost:3001"
    files: dict[str, str] = {}
    for name in names:
        if name == "react-vite":
            files.update(_react_vite(app, api_url))
        elif name == "tailwind" and "frontend/package.json" in files:
            files = _tailwind(files)
        elif name == "static-html":
            files.update(_static_html(app))
        elif name == "fastapi":
            files.update(_fastapi(app, origins))
        elif name == "express":
            files.update(_express(app, origins))
    return files


def apply_templates(workspace: ProjectWorkspace, names: list[str], app: str) -> list[str]:
    """Write template files that do not exist yet. Returns the written paths."""
    written: list[str] = []
    for rel, content in render_templates(names, app).items():
        if (workspace.project_root / rel).exists():
            continue
        rel_written, changed = workspace.write_file_ex(rel, content, owner="template")
        if changed:
            written.append(rel_written)
    return written


def template_summary(names: list[str], files: list[str]) -> dict[str, Any]:
    return {"templates": names, "files": files}
