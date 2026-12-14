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

## Tuning

| Setting | Default | Notes |
|---|---|---|
| `--max-parallel` / `AGENTS_MAX_PARALLEL` | 4 | Agents running at once. Set `OLLAMA_NUM_PARALLEL` on the Ollama server to the same value for real concurrency. |
| `--max-tasks` | 14 | Upper bound on planned agents. |
| `--max-steps` | 18 | Step budget per specialist. |
| `--max-integration-steps` | 32 | Step budget for the Integrator. |
| `OLLAMA_NUM_CTX` | 8192 | Lower it if your GPU runs out of memory; raise it for large projects. |
| `--timeout` / `OLLAMA_TIMEOUT` | 600 | Per-request timeout (transient failures are retried with backoff). |

## Layout

```
src/agents/
  chat.py                CLI: IncepteoAI session, live console, --control, chat mode
  graph/orchestrator.py  Phase driver, DAG scheduler, loop-proof agent loop, integrator
  graph/incepteo.py      IncepteoAI (BA chat, spec writing/revision)
  graph/planning.py      Plan validation, scope-conflict serialisation, fallback plan
  graph/control.py       RunController: pause/stop/cancel, instruction mailboxes, events
  graph/console.py       Console commands, stdin reader, dispatcher
  prompts/               System prompts (IncepteoAI, Planner, Specialist, Integrator)
  tools/workspace.py     Sandboxed file/command tools, scope isolation
  observability/         Checkpoints (data/runs/<run_id>.json), events, migration
```

Older checkpoints from the previous fixed 3-agent pipeline are migrated automatically on load.

## Tests

```bash
python -m unittest discover -s tests -t .
```
