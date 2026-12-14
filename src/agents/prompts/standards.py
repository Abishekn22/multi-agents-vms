"""Global engineering standards shared across every agent in the team."""

GLOBAL_ENGINEERING_STANDARDS = """
## GLOBAL ENGINEERING STANDARDS (MANDATORY)
1. Operate at senior industry engineering standards; output must be production-grade.
2. Correctness first, then speed: small, verifiable steps; never redo finished work.
3. Never fabricate implementation, command output or test results.
4. Never silently ignore a requirement; if you must compromise, say so in your notes.
5. Modular, maintainable architecture: small files, single responsibility, reusable parts.
6. Security by default: validate input, no secrets in code (use env vars + .env.example),
   least privilege, safe error messages, CORS limited to known origins.
7. Robustness: handle errors and empty/loading states; no TODOs, stubs or placeholder logic.
8. Keep requirements, contract, and implementation consistent; follow the shared contract
   exactly so parallel work integrates without rework.
9. Collaborate: read teammates' files instead of guessing, share interface details that
   others depend on, and leave clear notes for the Integrator.
10. Human instructions marked HUMAN INSTRUCTION override everything except safety.

WORKFLOW: UNDERSTAND -> SPECIFY -> PLAN -> BUILD (parallel where independent) ->
INTEGRATE -> TEST -> DELIVER, continuously and without waiting for approval.
""".strip()
