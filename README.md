# AGY Instinct (`v0.3.0`)

[English](README.md) | [简体中文](README.zh-CN.md)

**Zero-dependency 4-layer SQLite instinct memory & deterministic guardrail plugin for Google Antigravity.**

AGY Instinct keeps AI coding agents from repeating past mistakes across projects and tech stacks **without bloating `AGENTS.md` or Markdown playbooks**. Every project automatically gets its own physically isolated SQLite memory database on first contact, while cross-project domain lessons stay indexed in a global SQLite database paired with a universal proactive `instinct` Skill and mechanical lifecycle guards.

---

## What's New in v0.3.0

1. **Precision-Hardened 3-Tier Recall & Per-Turn Gating** — separates generic/ecosystem/specific triggers, gates `PreInvocation` once per user turn (`prompt_sig`) to eliminate mid-turn spam, adds an L1 post-work symptom sub-tier with a CJK-safe competing-stack guard, and redacts sensitive literals before persistence.
2. **Optional Local Cross-Encoder Reranker Sidecar (`C3v2_lean`)** — boosts colloquial and zero-literal prompt recall while keeping false positives near zero (`bge-reranker-base` int8 ONNX, CPU-only / 0 VRAM, detached localhost daemon with 900s idle auto-exit, pure-stdlib fail-open hook IPC, SHA-256 verified setup via `instinct_cli.py reranker setup`).
3. **Stop-Gate & Installer Hardening** — accurate L2/L3 Stop-gate resolution, Windows watched-directory safe in-place upgrades in `install.py`, and bilingual symptom guidance for newly captured rules.

---

## Why 4-Layer SQLite (v0.2.0+)?

Flat Markdown memory files inevitably bloat and get truncated, while flat Top-3 keyword hooks turn recall into a lottery once a domain accumulates 15+ pitfalls. AGY Instinct solves both structurally:

1. **4-Layer SQLite Architecture (Zero Markdown Bloat)** — clean separation between runtime state, per-session topic context, per-project isolated DBs, and domain-indexed global DB.
2. **Auto-Initialized Isolated Per-Project Databases** — starting a conversation in any new project automatically creates `~/.gemini/config/instinct/projects/<slug>.db` (outside your Git repo, zero cross-project leakage).
3. **Proactive `instinct` Skill (`brief`)** — tightens guardrails *before* planning or writing scripts by pulling the full L2 Project DB + full L3 domain rules in one CLI call instead of gambling on Top-3 recall.
4. **Stop-Hook Chat Code-Block Hard-Guard (`output_guard.py`)** — scans executable fenced code blocks in the assistant's reply (reading `transcript_full.jsonl` when available), so broken scripts pasted directly in chat cannot bypass `PreToolUse` guards.
5. **Denoised L1 Session Memory & Budget-Safe Packing** — tracks structured tech/domain tokens across turns without leaking raw prose, packs `[HARD-GUARD]` items first, and only marks rules that actually fit into the 900-char hook budget.

---

## Architecture: 4 Memory Layers

| Layer | Lifetime | Physical Storage | Role |
| :--- | :--- | :--- | :--- |
| **L0 Runtime** | Single turn / in-flight | `session_reads`, `session_touched_files`, `pending_lessons`, `guard_events` | GateGuard read-before-edit credit, rework tracking, Stop-gate closure |
| **L1 Session** | Per conversation (7d TTL) | `session_context` (structured domain tokens only), `session_injections` | Carries active tech stack across turns with zero prose-noise bleed |
| **L2 Project DB** | Permanent per project | `~/.gemini/config/instinct/projects/<slug>.db` | Physically isolated repository mistakes, conventions & project hard-guards (auto-created on `SessionStart` / first `PreInvocation`) |
| **L3 Global DB** | Permanent cross-project | `~/.gemini/config/instinct/instincts.db` | Domain-indexed tech-stack / OS / cloud / tooling pitfalls & global regex hard-guards |

### 5-Phase Antigravity Lifecycle Pipeline (`hooks.json`)

| Hook | Trigger | Behavior |
| :--- | :--- | :--- |
| **`SessionStart`** | New conversation starts | Auto-creates `projects/<slug>.db` for real project workspaces and injects a compact `[INSTINCT MEMORY MAP]` (L2 DB stats + L3 global domain catalog + `brief` pointer). |
| **`PreInvocation`** | Before model calls | Recalls Top-3 relevant rules (`<= 900` chars, `[HARD-GUARD]` first) from active L2 + L3 DBs; emits a one-shot `[INSTINCT BRIEF]` pointer whenever matched domains exceed Top-3; runs cross-domain preflights & `Hookify` prompt rules. |
| **`PreToolUse`** | `write_file \| edit_file \| run_command` | 3-stage deterministic gate: (1) L2 + L3 regex `hard_guard` reflexes (1st `deny`, 2nd `ask`), (2) declarative `Hookify` block rules, (3) ECC GateGuard (`DESTRUCTIVE COMMAND`, `SENSITIVE TARGET`, `READ-BEFORE-EDIT`, `PROBE-BEFORE-ACT`). |
| **`PostToolUse`** | `read_file \| write_file \| edit_file \| run_command` | Grants GateGuard prior-read credit on reads/probes; logs recurring tool failures (`observations` ring buffer); tracks `same_file_rework`, `complex_task`, and `missing_readme`. |
| **`Stop`** | Turn ends (`NO_TOOL_CALL`) | (1) **Output Hard-Guard**: scans executable fenced code blocks in the assistant's reply against L2 + L3 hard-guards; (2) critical low-disk check; (3) one-shot Stop-gate for unresolved errors/corrections/rework. |

---

## Installation

Requires **Python 3.8+** (standard library only, including SQLite with FTS5). Zero third-party dependencies.

### Option 1: Recommended Installer (Cross-Platform)

```bash
git clone https://github.com/arminkey04/agy-instinct.git
cd agy-instinct
python install.py
# Or on macOS / Linux:
python3 install.py
```

What `install.py` does:
- Copies the native Antigravity plugin bundle into `~/.gemini/config/plugins/agy-instinct/`.
- Detects and pins your verified host Python executable in `hooks.json`.
- Initializes `~/.gemini/config/instinct/instincts.db` and `projects/` (never overwrites existing data).
- Runs the full hermetic unit test suite and live 5-hook shell smoke tests.
- Checks for duplicate standalone `native-instinct-engine` entries in `~/.gemini/config/hooks.json`.

Useful installer flags:
- `--migrate-projects`: move legacy `scope='project:<slug>'` rows out of `instincts.db` into isolated `projects/<slug>.db` files.
- `--import <export.json>`: bulk-import exported instincts after installation.
- `--dry-run`: preview actions without modifying files.
- `--uninstall`: remove the plugin while preserving all SQLite databases under `~/.gemini/config/instinct/`.

### Option 2: Native Direct Clone / Release Zip

Since the repository root is itself a valid native Antigravity plugin (`plugin.json` + `hooks.json` at root):

```bash
git clone https://github.com/arminkey04/agy-instinct.git ~/.gemini/config/plugins/agy-instinct
```

Or download `agy-instinct-v0.3.0.zip` from [GitHub Releases](https://github.com/arminkey04/agy-instinct/releases), extract it, and run `python install.py`.

> **Note:** New `SessionStart` hooks and newly discovered skills take effect starting on your next conversation (or after Antigravity reloads plugins).

---

## CLI Usage (`instinct_cli.py`)

Set `CLI=~/.gemini/config/plugins/agy-instinct/instinct/instinct_cli.py`:

```bash
# 1. Pre-flight layered brief (L2 Project DB + full L3 Global domains — no Top-3 lottery)
python -X utf8 "$CLI" brief --workspace "/path/to/repo" --topics "docker,k8s"

# 2. List all L3 global domains and isolated L2 project DBs
python -X utf8 "$CLI" domains

# 3. Record a project-specific mistake into isolated projects/<slug>.db
python -X utf8 "$CLI" add --project "my-app" --id "my-app-port-8081" \
  --domain "backend" --triggers "port,server" \
  --action "Always bind port 8081 in my-app; 8080 is reserved by the sidecar." \
  --confidence 0.90

# 4. Record a global hard-guard trap (enforced by PreToolUse AND Stop chat code-block guard)
python -X utf8 "$CLI" add --scope global --domain "comfyui" \
  --id "comfyui-tunnel-cors" --triggers "ComfyUI,cloudflared,tunnel,403" \
  --action "Always pass --enable-cors-header when exposing ComfyUI behind a tunnel." \
  --confidence 0.95 --hard-guard \
  --guard-tools "write_file,edit_file,run_command" --guard-ext ".sh,.py,.bash" \
  --guard-regex '(?s)(?:cloudflared.{0,4000}main\.py|main\.py.{0,4000}cloudflared)' \
  --guard-allow-regex "--enable-cors-header"

# 5. Promote a proven project rule from L2 -> L3 global
python -X utf8 "$CLI" promote "my-app-port-8081" --from-project "my-app"

# 6. Health audit across global DB + every projects/*.db + hooks.json
python -X utf8 "$CLI" doctor

# 7. Backup / restore JSON (auto-routes project:* rows into projects/<slug>.db)
python -X utf8 "$CLI" export > backup.json
python -X utf8 "$CLI" import backup.json --skip-existing

# 8. Optional local Cross-Encoder reranker sidecar (improves colloquial recall; zero-dep core fails open if disabled)
python -X utf8 "$CLI" reranker setup --model-dir "/path/to/bge-reranker-base" --mirror hf-mirror
python -X utf8 "$CLI" reranker smoke
python -X utf8 "$CLI" reranker status
python -X utf8 "$CLI" reranker disable
```

---

## Repository Structure

```text
agy-instinct/
├── plugin.json               # Antigravity native plugin manifest (v0.3.0)
├── hooks.json                # 5 lifecycle hooks (SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop)
├── install.py                # Cross-platform installer / upgrader / uninstaller + smoke verifier
├── assets/logo.svg           # Plugin icon
├── rules/AGENTS.md           # Compact always-on SQLite-only & pre-flight rule
├── skills/instinct/SKILL.md  # Universal domain-agnostic 4-layer memory protocol skill
├── instinct/
│   ├── store.py              # SQLite + FTS5 core store (shared path via INSTINCT_DB_PATH / ~/.gemini/config/instinct/)
│   ├── project_store.py      # L2/L3 multi-DB router, project auto-init, migration & brief builder
│   ├── reflex.py             # Pure 5-phase hook handlers
│   ├── output_guard.py       # Transcript tail reader & chat fenced code-block hard-guard evaluator
│   ├── gateguard.py          # ECC GateGuard fact-forcing PreToolUse gate
│   ├── hookify.py            # Declarative hookify.*.local.md rule loader
│   ├── instinct_hook.py      # Fail-open stdin/stdout hook dispatcher
│   ├── semantic_recall.py    # Optional two-stage BM25/archetype + Cross-Encoder gate (pure stdlib)
│   ├── reranker_client.py    # Pure-stdlib fail-open IPC client & SHA-256 model setup manager
│   ├── reranker_daemon.py    # Detached localhost ONNX Cross-Encoder sidecar (idle auto-exit, 0 VRAM)
│   ├── instinct_cli.py       # Operator & skill CLI
│   └── test_instinct.py      # Hermetic unit & contract test suite
├── README.md                 # English documentation
├── README.zh-CN.md           # 简体中文文档
└── LICENSE                   # MIT + NO CLAUDE License (MITNC-1.0)
```

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`)
