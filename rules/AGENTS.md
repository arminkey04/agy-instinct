# AGY Instinct — 4-Layer SQLite Memory & Anti-Bloat Rules

- **SQLite Only (Zero Markdown Bloat)**: Store all project mistakes, domain pitfalls, and hard engineering guardrails in the local 4-layer SQLite Instinct Engine (`~/.gemini/config/instinct/instincts.db` for L3 global domains + `~/.gemini/config/instinct/projects/<slug>.db` for isolated L2 per-project DBs) — **never** append growing lesson lists to `AGENTS.md` or domain Markdown playbooks.
- **Proactive Pre-Flight (`instinct` Skill)**: Before planning, editing code, or emitting any install/launch/deploy script (including chat code blocks) in a project or recurring tech domain, follow the `instinct` skill and pull the full layered brief (`instinct_cli.py brief --workspace "<cwd>" --topics "<domains>"`) so guardrails tighten upfront rather than tripping hooks afterward.
- **Immediate Root-Cause Capture**: After fixing a recurring bug or receiving a user correction, persist the root cause via `instinct_cli.py add`:
  - Repo-specific lessons → `--project <slug>` (isolated L2 project DB);
  - Cross-project tech-stack traps → `--scope global --domain <domain>` (L3 global DB);
  - Deterministic high-risk traps → add `--hard-guard` with bidirectional `--guard-regex` + `--guard-allow-regex`.
- **Strict Hygiene**: Never persist secrets, API tokens, credentials, PII, or target-specific keys into SQLite DBs, rules, or hookify files.
