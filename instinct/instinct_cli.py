#!/usr/bin/env python3
"""CLI manager for the Antigravity Native Instinct Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from project_store import ProjectMemoryManager, resolve_project_identity, sanitize_project_slug  # noqa: E402
from reflex import handle_pre_invocation, handle_pre_tool  # noqa: E402
from store import DEFAULT_DB_PATH, InstinctStore, _is_generic_trigger, _split_csv  # noqa: E402


def _resolve_target_store(
    global_store: InstinctStore,
    project: str = "",
    scope: str = "global",
    create_project: bool = False,
) -> tuple[InstinctStore, str, str]:
    """Return (target_store, normalized_scope, layer_label)."""
    slug = sanitize_project_slug(project)
    if not slug and scope.lower().startswith("project:"):
        slug = sanitize_project_slug(scope.split(":", 1)[1])
    if slug:
        mgr = ProjectMemoryManager(global_store)
        if create_project:
            pstore, _ = mgr.ensure_project_db(slug)
        else:
            pstore = mgr.open_project_db(slug)
            if pstore is None:
                return global_store, f"project:{slug}", f"L3 global (fallback; projects/{slug}.db not found)"
        return pstore, f"project:{slug}", f"L2 projects/{slug}.db"
    return global_store, "global", "L3 global"


def _bar(conf: float) -> str:
    filled = int(round(conf * 10))
    return "#" * filled + "-" * (10 - filled)


def cmd_status(store: InstinctStore, args: argparse.Namespace) -> int:
    target, _, label = _resolve_target_store(store, project=getattr(args, "project", ""), create_project=False)
    st = target.stats()
    items = target.list_all(include_archived=args.all)
    mgr = ProjectMemoryManager(store)
    proj_dbs = mgr.list_project_dbs()
    print("=" * 64)
    print(
        f" ANTIGRAVITY INSTINCT ENGINE [{label}] | active={st['active']} "
        f"hard_guards={st['hard_guards']} archived={st['archived']} "
        f"project_dbs={len(proj_dbs)} obs={st['observations']} db={st['db_bytes']/1024:.1f}KB"
    )
    print("=" * 64)
    if not items:
        print("(No instincts stored yet.)")
    else:
        current_scope = None
        for inst in items:
            if inst.scope != current_scope:
                current_scope = inst.scope
                print(f"\n[{current_scope}]")
            badge = " [HARD-GUARD]" if inst.hard_guard else ""
            arch = " [ARCHIVED]" if inst.archived else ""
            print(f"  [{_bar(inst.confidence)}] {inst.confidence:.2f}  {inst.id} (hits={inst.hits}){badge}{arch}")
            print(f"    domain={inst.domain} | triggers={inst.triggers}")
            print(f"    action: {inst.action}")
    if proj_dbs and not getattr(args, "project", ""):
        print("\n=== Isolated L2 Project DBs (use --project <slug> or `brief --project <slug>`) ===")
        for p in proj_dbs:
            root_note = f" | root={p['root_path']}" if p["root_path"] else ""
            print(f"  {p['slug']:24s} active={p['active']:2d}  guards={p['hard_guards']:2d}{root_note}")
    return 0


def cmd_add(store: InstinctStore, args: argparse.Namespace) -> int:
    raw_tr = (args.triggers or "").strip()
    if raw_tr and "," not in raw_tr and (len(raw_tr.split()) >= 5 or len(raw_tr) > 30):
        print(
            "[ERR] --triggers must be comma-separated keywords (not a prose sentence). "
            "Example: --triggers 'Wails v2,OnStartup,WebSocket,stream config'"
        )
        return 2
    if args.hard_guard and not (args.guard_regex or "").strip():
        print("[ERR] --hard-guard requires a non-empty --guard-regex (phantom hard-guards are rejected).")
        return 2

    target, norm_scope, label = _resolve_target_store(
        store, project=getattr(args, "project", ""), scope=args.scope, create_project=True
    )
    inst = target.upsert(
        instinct_id=args.id,
        scope=norm_scope,
        domain=args.domain,
        triggers=args.triggers,
        path_triggers=args.path_triggers,
        action=args.action,
        confidence=args.confidence,
        hard_guard=args.hard_guard,
        guard_tools=args.guard_tools,
        guard_ext=args.guard_ext,
        guard_regex=args.guard_regex,
        guard_allow_regex=args.guard_allow_regex,
        evidence=args.evidence,
    )
    print(f"[SAVED -> {label}] {inst.id} (scope={inst.scope}, conf={inst.confidence:.2f}, hard_guard={inst.hard_guard})")
    if norm_scope == "global":
        parts = _split_csv(raw_tr)
        if parts and all(_is_generic_trigger(p) for p in parts):
            print("[WARN] All triggers are generic words; add >=1 specific tool/library/domain anchor keyword for accurate recall.")
    return 0


def cmd_adjust(store: InstinctStore, args: argparse.Namespace, sign: float) -> int:
    target, _, label = _resolve_target_store(store, project=getattr(args, "project", ""), create_project=False)
    inst = target.adjust_confidence(args.id, sign * abs(args.delta), note=args.note)
    if not inst:
        print(f"[ERR] Instinct not found in {label}: {args.id}")
        return 1
    print(f"[UPDATED in {label}] {inst.id} -> confidence={inst.confidence:.2f}")
    return 0


def cmd_brief(store: InstinctStore, args: argparse.Namespace) -> int:
    mgr = ProjectMemoryManager(store)
    topics = [t.strip() for part in (args.topics or []) for t in part.split(",") if t.strip()]
    ws_paths = [w for w in (args.workspace or []) if w.strip()]
    result = mgr.build_brief(
        project_slug=args.project or "",
        workspace_paths=ws_paths,
        cwd=args.cwd or "",
        topics=topics,
        limit=args.limit,
        auto_init_project=not args.no_init,
    )
    if args.json:
        serializable = dict(result)
        serializable["project_rules"] = [i.__dict__ for i in result["project_rules"]]
        serializable["global_rules"] = [i.__dict__ for i in result["global_rules"]]
        print(json.dumps(serializable, ensure_ascii=False, indent=2))
        return 0

    slug = result["project_slug"]
    if slug:
        created_tag = " [NEW DB INITIALIZED]" if result["project_created"] else ""
        print(
            f"=== L2 PROJECT MEMORY [{slug}]{created_tag} "
            f"(showing {len(result['project_rules'])}/{result['project_total']}) ==="
        )
        if not result["project_rules"]:
            print("  (No project-specific mistakes recorded yet — record new ones with --project " + slug + ")")
        for inst in result["project_rules"]:
            badge = "HARD-GUARD " if inst.hard_guard else ""
            print(f"  - [{badge}{inst.confidence:.2f}] ({inst.id}) {inst.action}")
    else:
        print("=== L2 PROJECT MEMORY: (no project workspace detected) ===")

    if result["topics"]:
        print(
            f"\n=== L3 GLOBAL DOMAIN MEMORY [topics: {', '.join(result['topics'])}] "
            f"({len(result['global_rules'])} matched) ==="
        )
        if not result["global_rules"]:
            print("  (No global instincts matched those topics.)")
        for inst in result["global_rules"]:
            badge = "HARD-GUARD " if inst.hard_guard else ""
            print(f"  - [{badge}{inst.confidence:.2f} | {inst.domain}] ({inst.id}) {inst.action}")
    else:
        doms = ", ".join(
            f"{d['domain']}({d['count']}" + (f"/{d['hard_guards']}hg)" if d["hard_guards"] else ")")
            for d in result["global_domains"][:15]
        )
        print(f"\n=== L3 GLOBAL DOMAIN CATALOG (pass --topics \"a,b\" to pull full domain rules) ===\n  {doms}")
    return 0


def cmd_domains(store: InstinctStore) -> int:
    mgr = ProjectMemoryManager(store)
    print("=== L3 Global Domains (instincts.db) ===")
    for row in mgr.global_domain_catalog():
        print(f"  {row['domain']:24s} rules={row['count']:2d}  hard_guards={row['hard_guards']:2d}")
    print("\n=== L2 Isolated Project DBs (instinct/projects/*.db) ===")
    pdbs = mgr.list_project_dbs()
    if not pdbs:
        print("  (No isolated project DBs yet — auto-created on SessionStart or `init-project`.)")
    for p in pdbs:
        root_note = f"  root={p['root_path']}" if p["root_path"] else ""
        print(f"  {p['slug']:24s} rules={p['active']:2d}  hard_guards={p['hard_guards']:2d}{root_note}")
    return 0


def cmd_recall(store: InstinctStore, args: argparse.Namespace) -> int:
    ws_paths = args.workspace or []
    cwd = args.cwd or ""
    payload = {
        "conversationId": "",
        "lastUserInput": args.text,
        "workspacePaths": ws_paths,
        "cwd": cwd,
    }
    from reflex import _extract_salient_recall_text

    salient_text = _extract_salient_recall_text(args.text)
    ident = resolve_project_identity(ws_paths, cwd)
    mgr = ProjectMemoryManager(store)
    proj_slug = ident[0] if ident else ""
    if not proj_slug or mgr.open_project_db(proj_slug) is None:
        existing_ident = mgr.resolve_existing_project_for_paths(ws_paths, cwd)
        if existing_ident is not None:
            proj_slug = existing_ident[0]
    pstore = mgr.open_project_db(proj_slug) if proj_slug else None
    scored_g = store.recall(
        user_text=salient_text,
        workspace_paths=ws_paths,
        active_projects=(proj_slug,) if proj_slug else (),
        conversation_id="",
        top_k=args.top_k,
        min_confidence=0.45,
        mark_injected=False,
    )
    scored_p = (
        pstore.recall(
            user_text=salient_text,
            workspace_paths=ws_paths,
            active_projects=(proj_slug,),
            conversation_id="",
            top_k=args.top_k,
            min_confidence=0.45,
            mark_injected=False,
        )
        if pstore is not None
        else []
    )
    by_id = {it.instinct.id: it for it in scored_p}
    for it in scored_g:
        by_id.setdefault(it.instinct.id, it)
    scored = sorted(
        by_id.values(),
        key=lambda s: (s.score, s.instinct.confidence, s.instinct.hits),
        reverse=True,
    )[: args.top_k]
    if not scored:
        print("(No instincts triggered for this input — 0 tokens injected.)")
        return 0
    print(f"Triggered {len(scored)} instinct(s):")
    for item in scored:
        print(
            f"  score={item.score:.2f} conf={item.instinct.confidence:.2f} "
            f"id={item.instinct.id} matched={list(item.matched_triggers)}"
        )
        print(f"    -> {item.instinct.action}")
    if args.json:
        print("\nHook JSON preview:")
        print(json.dumps(handle_pre_invocation(store, payload), ensure_ascii=False, indent=2))
    return 0


def cmd_test_guard(store: InstinctStore, args: argparse.Namespace) -> int:
    if args.tool == "run_command":
        tool_args = {"CommandLine": args.content}
    elif args.tool == "write_file":
        tool_args = {"Path": args.path, "Content": args.content}
    else:
        tool_args = {"Path": args.path, "Replacement": args.content}

    payload = {
        "conversationId": args.conv_id,
        "toolCall": {"name": args.tool, "args": tool_args},
        "workspacePaths": args.workspace or [],
    }
    out = handle_pre_tool(store, payload)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_observations(store: InstinctStore, args: argparse.Namespace) -> int:
    if args.candidates:
        rows = store.recurring_error_candidates(min_count=args.min_count)
        if not rows:
            print("(No recurring error patterns detected yet.)")
            return 0
        print("=== Recurring Error Candidates (potential new instincts) ===")
        for r in rows:
            print(f"  x{r['cnt']} [{r['scope']}] {r['tool_name']}: {r['error_sig']}")
            print(f"      sample: {r['sample']}")
        return 0

    rows = store.recent_observations(limit=args.limit)
    if not rows:
        print("(No tool failure observations recorded.)")
        return 0
    for r in rows:
        print(f"  #{r['seq']} [{r['scope']}] {r['tool_name']}: {r['summary']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Antigravity Native Instinct Engine CLI")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show active instincts and DB stats")
    p_st.add_argument("--all", action="store_true", help="Include archived instincts")
    p_st.add_argument("--project", default="", help="Inspect an isolated L2 project DB")

    p_br = sub.add_parser("brief", help="Pre-flight layered memory brief (L2 Project DB + full L3 Global domains)")
    p_br.add_argument("--workspace", action="append", default=[], help="Workspace path(s) to auto-detect/init L2 DB")
    p_br.add_argument("--cwd", default="", help="Working directory fallback for project detection")
    p_br.add_argument("--project", default="", help="Explicit L2 project slug")
    p_br.add_argument("--topics", action="append", default=[], help="Comma-separated domain/stack topics (e.g. colab,comfyui)")
    p_br.add_argument("--limit", type=int, default=30)
    p_br.add_argument("--no-init", action="store_true", help="Do not auto-create project DB if missing")
    p_br.add_argument("--json", action="store_true")

    sub.add_parser("domains", help="List L3 global domain catalog and L2 isolated project DBs")

    p_init = sub.add_parser("init-project", help="Explicitly initialize an isolated L2 project SQLite DB")
    p_init.add_argument("target", help="Project slug or workspace directory path")

    sub.add_parser("migrate-projects", help="Migrate legacy project:* rows from global DB into isolated projects/<slug>.db")

    p_add = sub.add_parser("add", help="Add or update an instinct (routes project scope into L2 projects/<slug>.db)")
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--action", required=True)
    p_add.add_argument("--triggers", required=True, help="Comma-separated bilingual trigger keywords")
    p_add.add_argument("--project", default="", help="Shortcut for L2 project DB (routes to projects/<slug>.db)")
    p_add.add_argument("--scope", default="global", help="'global' or 'project:<slug>'")
    p_add.add_argument("--domain", default="general")
    p_add.add_argument("--path-triggers", default="")
    p_add.add_argument("--confidence", type=float, default=0.75)
    p_add.add_argument("--hard-guard", action="store_true")
    p_add.add_argument("--guard-tools", default="write_file,edit_file,run_command")
    p_add.add_argument("--guard-ext", default=".sh,.ps1,.py,.bash")
    p_add.add_argument("--guard-regex", default="")
    p_add.add_argument("--guard-allow-regex", default="")
    p_add.add_argument("--evidence", default="")

    for name in ("reinforce", "penalize"):
        p_adj = sub.add_parser(name, help=f"{name.title()} an instinct's confidence")
        p_adj.add_argument("id")
        p_adj.add_argument("--project", default="", help="Target isolated L2 project DB")
        p_adj.add_argument("--delta", type=float, default=0.1)
        p_adj.add_argument("--note", default="")

    p_arch = sub.add_parser("archive", help="Archive an instinct")
    p_arch.add_argument("id")
    p_arch.add_argument("--project", default="")
    p_del = sub.add_parser("delete", help="Delete an instinct permanently")
    p_del.add_argument("id")
    p_del.add_argument("--project", default="")

    p_rec = sub.add_parser("recall", help="Simulate PreInvocation recall (dry-run)")
    p_rec.add_argument("text")
    p_rec.add_argument("--workspace", action="append", default=[])
    p_rec.add_argument("--cwd", default="")
    p_rec.add_argument("--top-k", type=int, default=3)
    p_rec.add_argument("--json", action="store_true")

    p_tg = sub.add_parser("test-guard", help="Simulate PreToolUse spinal reflex")
    p_tg.add_argument("tool", choices=("write_file", "edit_file", "run_command"))
    p_tg.add_argument("content")
    p_tg.add_argument("--path", default="script.sh")
    p_tg.add_argument("--conv-id", default="")
    p_tg.add_argument("--workspace", action="append", default=[])

    p_obs = sub.add_parser("observations", help="View recent failure observations or recurring candidates")
    p_obs.add_argument("--limit", type=int, default=20)
    p_obs.add_argument("--candidates", action="store_true")
    p_obs.add_argument("--min-count", type=int, default=2)

    p_pr = sub.add_parser("prune", help="Archive stale low-confidence instincts")
    p_pr.add_argument("--days", type=int, default=90)
    p_pr.add_argument("--below", type=float, default=0.45)

    p_ack = sub.add_parser("ack", help="Explicitly acknowledge/dismiss a pending lesson with an auditable reason")
    p_ack.add_argument("--conv", default="", help="Conversation ID (from Stop-gate message)")
    p_ack.add_argument("--reason", required=True, help="Why this error/signal is one-off or already covered")

    p_acks = sub.add_parser("acks", help="Audit dismissed/acknowledged non-lessons (anti-cherry-picking log)")
    p_acks.add_argument("--limit", type=int, default=20)

    p_prom = sub.add_parser("promote", help="Promote a project-scoped instinct to global (or list candidates)")
    p_prom.add_argument("id", nargs="?", default="", help="Instinct ID to promote (omit to list candidates)")
    p_prom.add_argument("--from-project", default="", help="Source isolated L2 project slug")
    p_prom.add_argument("--auto", action="store_true", help="Auto-promote all eligible candidates (conf>=0.85, hits>=2)")
    p_prom.add_argument("--note", default="")

    sub.add_parser("projects", help="Show instinct counts and stats grouped by project scope")
    sub.add_parser("doctor", help="Audit SQLite integrity, FTS5 sync, guard regexes, hooks.json, and disk space")
    p_exp = sub.add_parser("export", help="Export active instincts as JSON")
    p_exp.add_argument("--project", default="", help="Export an isolated L2 project DB instead of global DB")
    p_imp = sub.add_parser("import", help="Import instincts from a JSON export file (auto-routes project:* to L2 DBs)")
    p_imp.add_argument("file", type=Path, help="Path to JSON array exported by `instinct_cli.py export`")
    p_imp.add_argument("--scope", default="", help="Optional scope filter (e.g. 'global')")
    p_imp.add_argument("--skip-existing", action="store_true", help="Do not overwrite existing instinct IDs")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    store = InstinctStore(args.db)

    if args.cmd == "status":
        return cmd_status(store, args)
    if args.cmd == "brief":
        return cmd_brief(store, args)
    if args.cmd == "domains":
        return cmd_domains(store)
    if args.cmd == "init-project":
        mgr = ProjectMemoryManager(store)
        p = Path(args.target)
        root = str(p.resolve()) if p.exists() else ""
        slug = sanitize_project_slug(p.name if p.exists() else args.target)
        pstore, created = mgr.ensure_project_db(slug, root)
        st = pstore.stats()
        verb = "CREATED" if created else "EXISTS"
        print(f"[{verb}] L2 project DB: {pstore.db_path} (active={st['active']}, guards={st['hard_guards']})")
        return 0
    if args.cmd == "migrate-projects":
        mgr = ProjectMemoryManager(store)
        moved = mgr.migrate_legacy_project_scopes()
        if not moved:
            print("(No legacy project:* rows left in global DB.)")
            return 0
        for slug, cnt in sorted(moved.items()):
            print(f"[MIGRATED] project:{slug} -> projects/{slug}.db ({cnt} rows)")
        return 0
    if args.cmd == "add":
        return cmd_add(store, args)
    if args.cmd == "reinforce":
        return cmd_adjust(store, args, +1.0)
    if args.cmd == "penalize":
        return cmd_adjust(store, args, -1.0)
    if args.cmd == "archive":
        target, _, label = _resolve_target_store(store, project=args.project, create_project=False)
        ok = target.set_archived(args.id, True)
        print(f"[ARCHIVED in {label}] {args.id}" if ok else f"[ERR] Not found in {label}: {args.id}")
        return 0 if ok else 1
    if args.cmd == "delete":
        target, _, label = _resolve_target_store(store, project=args.project, create_project=False)
        ok = target.delete(args.id)
        print(f"[DELETED in {label}] {args.id}" if ok else f"[ERR] Not found in {label}: {args.id}")
        return 0 if ok else 1
    if args.cmd == "recall":
        return cmd_recall(store, args)
    if args.cmd == "test-guard":
        return cmd_test_guard(store, args)
    if args.cmd == "observations":
        return cmd_observations(store, args)
    if args.cmd == "prune":
        count = store.prune_stale(max_age_days=args.days, below_confidence=args.below)
        print(f"[PRUNED] Archived {count} stale low-confidence instinct(s).")
        return 0
    if args.cmd == "ack":
        store.ack_pending_lesson(args.conv, args.reason)
        print(f"[ACKED] Logged explicit skip reason for conv={args.conv or 'global'}: {args.reason}")
        return 0
    if args.cmd == "acks":
        rows = store.recent_acks(limit=args.limit)
        if not rows:
            print("(No skipped/acknowledged lessons recorded.)")
            return 0
        for r in rows:
            print(f"  #{r['seq']} conv={r['conversation_id']} | signal={r['snippet']} | reason={r['reason']}")
        return 0
    if args.cmd == "promote":
        mgr = ProjectMemoryManager(store)
        if args.id:
            if args.from_project:
                inst = mgr.promote_from_project(args.from_project, args.id, note=args.note)
            else:
                inst = store.promote(args.id, note=args.note)
                if not inst:
                    for p in mgr.list_project_dbs():
                        inst = mgr.promote_from_project(p["slug"], args.id, note=args.note)
                        if inst:
                            break
            if not inst:
                print(f"[ERR] Instinct not found: {args.id}")
                return 1
            print(f"[PROMOTED] {inst.id} -> scope={inst.scope} (conf={inst.confidence:.2f})")
            return 0
        cands = [(None, c) for c in store.promotion_candidates()]
        for p in mgr.list_project_dbs():
            pstore = mgr.open_project_db(p["slug"])
            if pstore:
                for c in pstore.promotion_candidates():
                    cands.append((p["slug"], c))
        if not cands:
            print("(No project instincts ready for promotion yet — requires conf>=0.85 and hits>=2.)")
            return 0
        if args.auto:
            for slug, c in cands:
                if slug:
                    mgr.promote_from_project(slug, c.id, note=args.note or "auto-promoted")
                else:
                    store.promote(c.id, note=args.note or "auto-promoted")
                print(f"[PROMOTED] {c.id} -> global (conf={c.confidence:.2f}, hits={c.hits})")
            return 0
        print("=== Promotion Candidates (L2 project -> L3 global) ===")
        for slug, c in cands:
            src_lbl = f"projects/{slug}.db" if slug else c.scope
            print(f"  {c.id} [{src_lbl}] conf={c.confidence:.2f} hits={c.hits} | {c.action[:90]}")
        return 0
    if args.cmd == "projects":
        mgr = ProjectMemoryManager(store)
        rows = store.list_project_summary()
        for r in rows:
            print(
                f"  {r['scope']:28s} active={r['active_count']:2d}  "
                f"guards={r['hard_guards']:2d}  avg_conf={r['avg_confidence']:.2f}  hits={r['total_hits']}"
            )
        pdbs = mgr.list_project_dbs()
        if pdbs:
            print("  --- Isolated L2 Project DBs (instinct/projects/*.db) ---")
            for p in pdbs:
                print(f"  projects/{p['slug'] + '.db':19s} active={p['active']:2d}  guards={p['hard_guards']:2d}")
        if not rows and not pdbs:
            print("(No active instincts yet.)")
        return 0
    if args.cmd == "doctor":
        import shutil

        mgr = ProjectMemoryManager(store)
        report = mgr.doctor_all()
        hooks_candidates = [BASE_DIR.parent / "hooks.json", Path.home() / ".gemini" / "config" / "hooks.json"]
        hooks_path = next((p for p in hooks_candidates if p.is_file()), None)
        if hooks_path is None:
            report["issues"].append(f"Missing hooks.json (checked {[str(p) for p in hooks_candidates]})")
            report["ok"] = False
        else:
            hooks_txt = hooks_path.read_text(encoding="utf-8", errors="replace")
            if "read_file" not in hooks_txt:
                report["issues"].append("hooks.json PostToolUse matcher missing 'read_file' (GateGuard prior-read credit disabled)")
                report["ok"] = False
            if "SessionStart" not in hooks_txt:
                report["issues"].append("hooks.json missing SessionStart hook (L2 per-project DB auto-init disabled)")
                report["ok"] = False
        free_gb = shutil.disk_usage(Path.home()).free // (2**30)
        if free_gb < 15:
            report["issues"].append(f"Critical low disk space on home drive: {free_gb} GiB (<15 GiB)")
            report["ok"] = False
        st = report["stats"]
        proj_cnt = len(report.get("projects") or [])
        proj_rules = sum(p["stats"]["active"] for p in (report.get("projects") or []))
        status_str = "HEALTHY" if report["ok"] else "ISSUES FOUND"
        print(
            f"[DOCTOR: {status_str}] global={st['active']} (guards={st['hard_guards']}) "
            f"project_dbs={proj_cnt} (rules={proj_rules}) obs={st['observations']} "
            f"db={st['db_bytes']/1024:.1f}KB free_disk={free_gb}GiB"
        )
        for iss in report["issues"]:
            print(f"  [!] {iss}")
        for warn in report.get("warnings") or []:
            print(f"  [WARN] {warn}")
        return 0 if report["ok"] else 1
    if args.cmd == "export":
        target, _, _ = _resolve_target_store(store, project=args.project, create_project=False)
        data = [inst.__dict__ for inst in target.list_all(include_archived=False)]
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "import":
        raw = json.loads(args.file.expanduser().resolve().read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list):
            print(f"[ERR] Import file must contain a JSON array: {args.file}")
            return 1
        mgr = ProjectMemoryManager(store)
        global_recs = []
        by_proj: dict[str, list[dict]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            sc = str(item.get("scope") or "global").strip()
            if args.scope and sc.lower() != args.scope.strip().lower():
                continue
            if sc.lower().startswith("project:"):
                slug = sanitize_project_slug(sc.split(":", 1)[1])
                if slug:
                    by_proj.setdefault(slug, []).append(item)
                    continue
            global_recs.append(item)
        tot = {"added": 0, "updated": 0, "skipped": 0, "invalid": 0}
        if global_recs:
            r = store.import_records(global_recs, skip_existing=args.skip_existing)
            for k in tot:
                tot[k] += r[k]
        for slug, recs in by_proj.items():
            pstore, _ = mgr.ensure_project_db(slug)
            r = pstore.import_records(recs, skip_existing=args.skip_existing)
            for k in tot:
                tot[k] += r[k]
        print(
            f"[IMPORTED] added={tot['added']} updated={tot['updated']} "
            f"skipped={tot['skipped']} invalid={tot['invalid']} (project_dbs={len(by_proj)})"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
