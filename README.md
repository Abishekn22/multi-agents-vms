# Multi-Agent Software Delivery (IncepteoAI-led)

An autonomous team of local Ollama agents that turns a product idea into a running,
production-grade application — continuously, with no approval gates, while you can steer
it at any moment.

```
 You ──chat──► IncepteoAI ──spec──► Planner ──task DAG──► Specialist agents ──► Integrator ──► Live app
 (BA agent)    (requirements,       (splits work,        (1 agent per task;    (assemble, test,
               architecture,         decides roles,       parallel when          fix/delegate,
               API contract)         deps & scopes)       independent, linear    launch, report)
                                                          when dependent)
        ▲                                                                              │
        └──────── /pause /req /assign /restart /spawn  (non-blocking, any time) ───────┘
```

## Quick start

```bash
ollama serve                       # in another terminal
python main.py                     # chat with IncepteoAI, then type /build
python main.py --idea "A kanban board with login and a REST API"   # build immediately
python main.py --resume <run_id>   # continue a stopped/failed run from its checkpoint
python main.py --list-runs
```

## Agents

| Agent | Role |
|---|---|
| **IncepteoAI** | Entry agent. Chats with you like a Business Analyst (asks focused questions, proposes defaults, summarises scope). On `/build` it writes the full spec — requirements, assumptions, stack, folder layout, UI spec, exact API & data contract — without blocking on questions. During a run it answers progress questions and turns requirement changes you mention in plain English into live updates. |
| **Planner** | Splits the spec into small modular tasks sized to the project (2–14), assigns each a specialist role, a write scope and dependencies. The plan is validated deterministically: cycles are broken, overlapping scopes are serialised, oversize plans are merged, and an unusable plan falls back to a safe default. |
| **Specialists** | One agent spawned per task (`frontend-ui`, `backend-api`, `database`, `auth`, `tests`, …, any role the planner invents). Independent tasks run in parallel (`--max-parallel`), dependent tasks start as soon as their dependencies finish and receive their files, interfaces and notes. Agents can `share` interface details with each other through a team blackboard. |
| **Integrator** | Audits integration points, fills gaps, writes README/.env.example, installs, tests, launches servers detached, health-checks them, and emits the delivery report. It can `delegate` large independent fixes to new parallel specialists. |

## Steering a live run (non-blocking)

Type at any time while the team works (or from another terminal with
`python main.py --control <run_id> <command>`):

| Command | Effect |
|---|---|
| *plain text* | Talk to IncepteoAI. If you change a requirement, it is applied live. |
| `/status` | Phase and every agent's progress. |
| `/pause [reason]` / `/resume` | Agents halt at their next step; nothing is lost. |
| `/stop` | Stop and checkpoint; continue with `--resume <run_id>` or `/continue`. |
| `/req <change>` | IncepteoAI revises the spec; the Planner adds new tasks or reopens affected ones; running agents are notified. |
| `/assign <target> <text>` | Send an instruction to a task id (`T3`), a role (`backend-api`), `integrator`, or `all`. Finished tasks reopen; an unknown role spawns a new agent. |
| `/spawn <role> <text>` | Spin up an extra specialist. |
| `/restart <target>` | Restart a task (its dependents re-verify) or a phase: `inception`, `planning`, `build`, `integration`. |

Typical "pause → change → continue" flow: `/pause`, `/req …` or `/assign T2 …`, `/resume`.

## Reliability & speed safeguards

* **JSON-constrained output** (Ollama `format: json`) for every tool-calling agent, plus early
  stop at the closing brace (prevents the JSON-mode "endless whitespace" stall).
* **Larger context window** (`num_ctx`, default 8192 via `OLLAMA_NUM_CTX`) so specs and
  prompts are not silently truncated — a major cause of agents forgetting work and looping.
* **Progress ledger** injected every turn (files written, commands + exit codes, steps left),
  and compacted history (file contents are not resent), so agents never lose track.
* **Loop guards**: a file can't be rewritten again unless a check failed since; identical
  re-runs of a command without code changes are refused; repeated reads are short-circuited;
  idle agents are nudged and then auto-finished; step budgets hand over partial work instead
  of crashing the run; invalid JSON 3× hands over instead of failing.
* **Never-hang commands**: stdin closed, CI/non-interactive env, servers refused for build
  agents and auto-detached for the Integrator, whole process tree killed on timeout.
* **Crash isolation**: one agent's failure is retried once, then reported to the Integrator;
  the flow keeps going.

## Configuration (.env) and models per agent

Copy `.env.example` to `.env` and edit. Precedence: CLI flag > environment variable > `.env`
> built-in default. The file is re-read automatically when it changes, so edits apply to every
agent started afterwards (`/reload` forces it, `/models` shows the current routing).

Agents are spawned dynamically, so models are assigned by the **kind of work**, first match wins:

1. `MODEL_ROLE_RULES` - wildcard rules on the agent role, e.g. `docs*=qwen3:4b; tests*=qwen3:8b`
2. `MODEL_TIER_LIGHT / _STANDARD / _HEAVY` - the Planner tags every task with a complexity tier
3. `MODEL_INCEPTEO / _PLANNER / _SPECIALIST / _INTEGRATOR` - per agent type
4. `MODEL_DEFAULT` (or `--model`)

Extras: `MODEL_ESCALATE_ON_FAILURE` retries a partial/failed task once on the next tier up;
`MODEL_SPECIALIST_POOL` spreads parallel agents across several models/servers; any model can
name its own server (`qwen3-coder:30b@http://192.168.1.20:11434`). Without a `.env`, every
agent uses the model you pick at startup (previous behaviour).

## Speed & quality features (all switchable in .env)

| Feature | Setting | Effect |
|---|---|---|
| No hidden reasoning | `LLM_THINK=false` (per type: `THINK_<TYPE>`) | qwen3-style models answer immediately; auto-fallback for models without the option |
| Keep models loaded + warm-up | `LLM_KEEP_ALIVE=-1`, `LLM_WARMUP=true` | no cold-load stalls; models load while you chat with IncepteoAI |
| Exact output schema | `LLM_JSON_SCHEMA=true` | fewer malformed actions; auto-fallback to plain JSON mode |
| Prompt-cache friendly history | `LLM_PREFIX_CACHE_FRIENDLY=true` | append-only context lets Ollama reuse its KV cache |
| Single-turn completion | `AGENT_SINGLE_TURN_COMPLETE=true` | write + finish in one LLM call |
| Patch edits | `EDIT_MODE=patch` | `edit_file` search/replace instead of rewriting whole files |
| Scaffold templates | `SCAFFOLD_TEMPLATES=true` | React+Vite, static HTML, FastAPI, Express starters written instantly |
| Auto syntax checks | `AUTO_CHECKS=true`, `AUTO_CHECK_ROUNDS=2` | each agent fixes its own syntax errors before finishing |
| Contract check | `CONTRACT_CHECK=true` | frontend calls vs backend routes vs spec, reported to the Integrator |
| Critical-path scheduling | `SCHEDULING=critical_path` | longest dependency chain starts first |
| Contract-first planning | `SCHEDULING_CONTRACT_FIRST=true` | frontend/tests run in parallel with backend |
| Metrics | `METRICS=true` | per-agent time, tokens, tokens/s -> `data/runs/<run_id>.metrics.json`, `/metrics` |

### Frontend integrity gate (React/Vite)

After the build phase, before integration, the orchestrator checks the whole frontend without an LLM:
`index.html` inside the Vite root with a valid entry script, every import resolves (including
letter-case mismatches that only break on Linux), named/default imports match the target's exports,
JSX only in `.jsx/.tsx`, imported packages listed in `package.json`, Tailwind directives backed by
a real Tailwind/PostCSS setup, stylesheets actually imported, frontend tests inside `frontend/src/`.

1. **Auto-fix** (`FRONTEND_AUTOFIX`): moves a misplaced `index.html`, renames `.js`->`.jsx` and
   updates imports, imports unreferenced stylesheets, adds missing Tailwind config/dependencies.
2. **Route back** (`FRONTEND_GATE_ROUNDS`): remaining errors go to the agent that owns the file
   (or should have created it), which fixes them; independent fixes run in parallel.
3. **Real build** (`FRONTEND_BUILD_CHECK`): `npm install` (only when package.json changed) and
   `npm run build`; build errors are routed the same way. Leftovers go to the Integrator.

Each frontend agent also gets the checks for its own files before it may finish, plus explicit
React/Vite conventions in its prompt; the React starter includes Vitest (`npm test`) and, when the
spec asks for Tailwind, a complete Tailwind setup.

### Timeouts and overload

Ollama sends nothing while a request waits in its queue, loads the model and reads the prompt, so
agents wait up to `LLM_FIRST_TOKEN_TIMEOUT` (1800s) for the first token and only treat
`LLM_STREAM_TIMEOUT` (300s) of silence *after* tokens started as a stall. `LLM_MAX_INFLIGHT` caps
concurrent requests per model (auto = `OLLAMA_NUM_PARALLEL`); on a timeout the cap is halved
automatically (`LLM_ADAPTIVE_CONCURRENCY`) so queued agents wait their turn instead of timing out.

Runs (`data/runs`) and generated projects (`Projects/`) are stored in this project folder no matter
which directory you start from (override with `RUNS_DIR` / `PROJECTS_DIR`).

Startup checks warn when a configured model is not pulled, and when a loaded model spills to
CPU. Server-side Ollama settings (`OLLAMA_NUM_PARALLEL`, `OLLAMA_FLASH_ATTENTION`,
`OLLAMA_KV_CACHE_TYPE`, `OLLAMA_MAX_LOADED_MODELS`) are documented at the end of `.env.example`.

## Tuning

| Setting | Default | Notes |
|---|---|---|
| `--max-parallel` / `AGENTS_MAX_PARALLEL` | 4 | Agents running at once. Set `OLLAMA_NUM_PARALLEL` on the Ollama server to the same value for real concurrency. |
| `--max-tasks` / `AGENTS_MAX_TASKS` | 14 | Upper bound on planned agents. |
| `--max-steps` / `AGENT_MAX_STEPS` | 18 | Step budget per specialist. |
| `--max-integration-steps` / `INTEGRATOR_MAX_STEPS` | 32 | Step budget for the Integrator. |
| `LLM_NUM_CTX` (or `OLLAMA_NUM_CTX`) | 8192 | Lower it if your GPU runs out of memory; raise it for large projects. |
| `--timeout` / `OLLAMA_TIMEOUT` | 600 | Per-request timeout (transient failures are retried with backoff). |

## Layout

```
src/agents/
  config.py              .env settings (hot reload) and per-agent model routing
  chat.py                CLI: IncepteoAI session, live console, --control, chat mode
  graph/orchestrator.py  Phase driver, DAG scheduler, loop-proof agent loop, integrator
  graph/incepteo.py      IncepteoAI (BA chat, spec writing/revision)
  graph/planning.py      Plan validation, scope-conflict serialisation, fallback plan
  graph/control.py       RunController: pause/stop/cancel, instruction mailboxes, events
  graph/console.py       Console commands, stdin reader, dispatcher
  prompts/               System prompts (IncepteoAI, Planner, Specialist, Integrator)
  tools/workspace.py     Sandboxed file/command tools, scope isolation
  tools/checks.py        Syntax checks and frontend/backend/spec contract check (no LLM)
  tools/templates.py     Scaffold templates (react-vite + Vitest, tailwind, static-html, fastapi, express)
  tools/frontend_checks.py  Frontend integrity checks + safe auto-fixes (no LLM)
  observability/         Checkpoints (data/runs/<run_id>.json), metrics, migration
```

Older checkpoints from the previous fixed 3-agent pipeline are migrated automatically on load.

## Tests

```bash
python -m unittest discover -s tests -t .
```
