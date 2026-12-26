---
name: instinct
description: "Use BEFORE planning, coding, debugging, or writing launch/deploy scripts in any project or recurring tech domain (e.g. Docker, K8s, cloud/GPU ops, Colab, ComfyUI, backend/frontend stacks), and AFTER fixing a bug or user correction. Queries isolated per-project and full-domain SQLite memory via instinct_cli.py brief so known pitfalls tighten upfront instead of tripping hooks afterward."
---

# Instinct — 4-Layer SQLite Memory Protocol

Proactive discipline for the **AGY Instinct** engine (`~/.gemini/config/plugins/agy-instinct/instinct/instinct_cli.py`, or the exact CLI path injected by `[INSTINCT MEMORY MAP]` / `[INSTINCT BRIEF]`).
All domain and project lessons live strictly in **SQLite** — never dump pitfall lists into Markdown playbooks or bloat `AGENTS.md`.

## 4 Memory Layers

- **L0 Runtime** (ephemeral, per turn): `session_reads`, `session_touched_files`, `pending_lessons`, `guard_events`. Enforces GateGuard read-before-edit credit and Stop-gate closure.
- **L1 Session** (per conversation, 7d TTL): `session_context` (structured domain/tech tokens only) + `session_injections`. Carries active stack across turns without leaking raw prose.
- **L2 Project DB** (`~/.gemini/config/instinct/projects/<slug>.db`, isolated per repo): Auto-created on `SessionStart` / first turn in any real project workspace. Stores every mistake, build/test trap, and invariant specific to that repo — zero cross-project bleed.
- **L3 Global DB** (`~/.gemini/config/instinct/instincts.db`, domain-indexed): Cross-project tech-stack, OS, cloud, and tool traps plus deterministic `hard_guard` regexes.

## Step 1 — Pre-Flight Brief (Tighten the Wire BEFORE Acting)

Run **one** brief command BEFORE planning, editing code, or emitting any install/launch/deploy script (including chat code blocks) whenever ANY branch holds:
- Entering a project workspace (loads L2 Project DB mistakes first);
- Discussing or introducing a tech domain/tool shown in `[INSTINCT MEMORY MAP]` or `[INSTINCT BRIEF]` (pulls **all** rules for those domains — never rely on Top-3 hook recall alone).

```bash
# Replace <CLI> with the instinct_cli.py path from [INSTINCT MEMORY MAP]
# (default plugin install: ~/.gemini/config/plugins/agy-instinct/instinct/instinct_cli.py)
python -X utf8 "<CLI>" brief --workspace "<workspace_or_cwd>" --topics "<comma,separated,domains>"
```

To inspect all L2 Project DBs and L3 Global Domains at any time:

```bash
python -X utf8 "<CLI>" domains
```

**Done criterion:** Every returned `[HARD-GUARD]` and matching project/domain rule has been verified against your plan before writing code or scripts.

## Step 2 — Record Mistakes Into the Right Layer (After Fixes / Corrections)

- **Project-specific mistake** → L2 Project DB (`projects/<slug>.db`):
  ```bash
  python -X utf8 "<CLI>" add --project "<slug>" --id "<kebab-id>" --domain "<domain>" --triggers "<k1,k2>" --action "<imperative fix>" --confidence 0.85 --evidence "<root cause>"
  ```
- **Cross-project / tech-stack mistake** → L3 Global DB (`instincts.db`):
  ```bash
  python -X utf8 "<CLI>" add --scope global --domain "<canonical-domain>" --id "<kebab-id>" --triggers "<k1,k2>" --action "<imperative fix>" --confidence 0.90 --evidence "<root cause>"
  ```
- **Deterministic high-risk trap** → add `--hard-guard --guard-tools "write_file,edit_file,run_command" --guard-ext ".sh,.py,.bash" --guard-regex "<bidirectional-regex>" --guard-allow-regex "<safe-flag>"` so both `PreToolUse` and `Stop` chat code-block guards enforce it mechanically.
- **Strict hygiene**: Never persist credentials, API tokens, PII, or target-specific keys into SQLite.
- **Bilingual Chinese symptom gloss (for new rules)**: Append a concise 15–25 char Chinese visible-symptom phrase inside `--action` alongside English technical terms (e.g. `中文症状: 导出的视频没有声音`) so colloquial Chinese follow-ups match natively. Never batch-rewrite old rules unnecessarily.

## Step 3 — Promote & Verify

- Promote a mature project rule (`conf >= 0.85`, `hits >= 2`) to L3 Global when it recurs across projects:
  ```bash
  python -X utf8 "<CLI>" promote "<id>" --from-project "<slug>"
  ```
- Audit global DB, every `projects/*.db`, regexes, and `hooks.json`:
  ```bash
  python -X utf8 "<CLI>" doctor
  ```
