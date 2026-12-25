"""Reflex handlers for Antigravity lifecycle hooks (PreInvocation, PreToolUse, PostToolUse).

All handlers are pure functions over (store, payload) -> dict so they can be
tested hermetically without spawning Antigravity.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
CLI_PATH = (BASE_DIR / "instinct_cli.py").as_posix()
BASE_DIR_NORM = BASE_DIR.as_posix().lower().rstrip("/")
PYTHON_CMD = "python" if os.name == "nt" else "python3"


def _cli_invocation() -> str:
    return f'{PYTHON_CMD} -X utf8 "{CLI_PATH}"'

from gateguard import (
    evaluate_gateguard,
    is_sensitive_path,
    mark_path_gated,
    record_investigation,
)
from hookify import load_hookify_rules, match_hookify_rules
from output_guard import (
    evaluate_output_hard_guards,
    read_current_turn_assistant_text,
    read_latest_assistant_after_step,
)
from project_store import ProjectMemoryManager, resolve_project_identity
from store import InstinctStore, _split_csv

MAX_INJECTED_CHARS = 900
DEFAULT_TOP_K = 3
RECURRING_OBS_THRESHOLD = 3
DISK_CRIT_GB = 15
COMPLEX_TASK_FILE_THRESHOLD = 4
DOC_AND_META_EXTENSIONS = {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".lock"}
RUNNABLE_SCRIPT_EXTENSIONS = {".py", ".ps1", ".sh", ".bat", ".cmd", ".js", ".ts", ".go", ".rb"}
README_EXEMPT_DIR_SEGMENTS = {".gemini", "scratch", "tmp", "temp", "tests", "test", "__pycache__", "node_modules", ".venv", "venv"}

CORRECTION_INTENT_RE = re.compile(
    r"别再|(?<!要)不要再|下次注意|踩坑|教训|记一下|记住这个|写进.{0,8}(?:记忆|instinct)"
    r"|犯.{0,4}错|错了.{0,12}(?:应该|得|要)|不对.{0,12}(?:应该|得|要)"
    r"|don'?t\s+do\s+that\s+again|lesson\s+learned|remember\s+this\s+(?:mistake|lesson|pitfall)",
    re.IGNORECASE,
)

# Cross-domain structural pre-flight gates (domain-agnostic, zero-LLM).
CONTINUOUS_OPS_RE = re.compile(
    r"监控|保活|巡检|定时.{0,6}(?:跑|查|执行|监控)|防.{0,4}(?:杀|掉|断|死|崩)|不被杀|避免.{0,4}被杀|一直跑|挂机|无人值守"
    r"|\b(?:watchdog|keepalive|unattended|auto[- ]?heal)\b"
    r"|\bmonitor(?:ing)?\s+(?:the\s+|this\s+|my\s+|our\s+|a\s+)?(?:service|server|process|job|task|daemon|container|gpu|pod|cluster|runtime|endpoint|health|uptime|logs?|status|app)\b"
    r"|\b(?:service|server|process|health|uptime|continuous|background|system)\s+monitor(?:ing)?\b"
    r"|\bprevent\b.{0,24}\b(?:kill|drop|timeout|die)\b",
    re.IGNORECASE,
)

NATIVE_FIRST_RE = re.compile(
    r"(?:怎么|如何).{0,14}(?:网页|浏览器|连上去|连上|连接|接入|进入|挂载|bridge|tunnel)"
    r"|隧道|端口转发|反代|proxy\s*bridge"
    r"|\b(?:connect|attach)\s+to\b.{0,24}\b(?:browser|web|runtime|server|session|container)\b",
    re.IGNORECASE,
)

MACHINE_TRACEBACK_RE = re.compile(
    r"(Traceback \(most recent call last\)|(?:Value|Runtime|Type|Key|Attribute|Import|ModuleNotFound|FileNotFound|Permission|CUDA|OSError|Assertion)Error\b"
    r"|\[ERROR\]|Exception during processing|exit code [1-9]|No module named\b|OOM|out of memory)",
    re.IGNORECASE,
)

_LOG_DUMP_LINE_RE = re.compile(
    r"^(?:\t|\s+at\s+\S|\s+\.\.\.\s+\d+\s+more\b|\s+File\s+\"[^\"]+\",\s+line\s+\d+"
    r"|\s*\[?\d{2,4}[-/:]\d{2}[-/:]\d{2}(?:[T\s]\d{2}:\d{2})?"
    r"|\s*Stacktrace:|[^\n]*\|[^\n]*\|[^\n]*\|)",
    re.IGNORECASE,
)

_HIGH_SIGNAL_ERROR_LINE_RE = re.compile(
    r"(?:Caused by:|^[A-Za-z0-9_.$]+(?:Exception|Error)\b|Registry Object not present|FATAL|PANIC|Traceback \(most recent call last\))",
    re.IGNORECASE,
)

MAX_RECALL_USER_CHARS = 3000
MAX_INTENT_USER_CHARS = 1500
MAX_ASST_CARRY_TOKENS = 5
CANDIDATE_GLOBAL_MAX_AGE_SECONDS = 86400


def _extract_intent_text(user_text: str, max_chars: int = MAX_INTENT_USER_CHARS) -> str:
    """Return human-written prose portion of user_text for intent regexes (strip pasted log/stack dumps)."""
    if not user_text:
        return ""
    kept: List[str] = []
    total = 0
    for idx, line in enumerate(user_text.splitlines()):
        if _LOG_DUMP_LINE_RE.match(line):
            continue
        clean = line
        if idx == 0 and "\t" in clean and len(user_text) > max_chars:
            clean = clean.split("\t", 1)[0]
        clean = clean.strip()
        if not clean:
            continue
        kept.append(clean)
        total += len(clean) + 1
        if total >= max_chars:
            break
    return "\n".join(kept)[:max_chars]


def _extract_salient_recall_text(user_text: str, max_chars: int = MAX_RECALL_USER_CHARS) -> str:
    """Bound giant pasted logs/crash dumps to header + high-signal error lines so mod/env tables don't pollute recall."""
    if not user_text or len(user_text) <= max_chars:
        return user_text
    head_budget = int(max_chars * 0.68)
    tail_budget = max_chars - head_budget - 1
    head = user_text[:head_budget]
    rest = user_text[head_budget:]

    error_lines: List[str] = []
    err_len = 0
    seen_lines: set[str] = set()
    for line in rest.splitlines():
        s = line.strip()
        if not s or not _HIGH_SIGNAL_ERROR_LINE_RE.search(s):
            continue
        clipped = s[:220]
        if clipped in seen_lines:
            continue
        seen_lines.add(clipped)
        if err_len + len(clipped) + 1 > tail_budget:
            break
        error_lines.append(clipped)
        err_len += len(clipped) + 1

    if error_lines:
        return head + "\n" + "\n".join(error_lines)
    return head


def _extract_workspace_paths(payload: Dict[str, Any]) -> Tuple[str, ...]:
    paths: List[str] = []
    for raw in payload.get("workspacePaths") or []:
        if isinstance(raw, str) and raw.strip():
            paths.append(raw.strip())
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip() and cwd.strip() not in paths:
        paths.append(cwd.strip())
    return tuple(paths)


def _detect_project_slugs(workspace_paths: Sequence[str]) -> Tuple[str, ...]:
    slugs: List[str] = []
    for raw in workspace_paths:
        p = Path(raw)
        name = p.name.strip().lower()
        if name and name not in slugs:
            slugs.append(name)
        # Walk up at most 4 levels to catch enclosing git repo root name without spawning git
        cur = p
        for _ in range(4):
            if (cur / ".git").exists():
                repo_name = cur.name.strip().lower()
                if repo_name and repo_name not in slugs:
                    slugs.append(repo_name)
                break
            if cur.parent == cur:
                break
            cur = cur.parent
    return tuple(slugs)


def _is_exempt_file_path(file_path: str) -> bool:
    if not file_path:
        return False
    normalized = file_path.replace("\\", "/").lower()
    if "/.gemini/config/instinct/" in normalized or normalized.startswith(BASE_DIR_NORM + "/"):
        return True
    name = Path(normalized).name
    if name.startswith("test_") and name.endswith(".py"):
        return True
    suffix = Path(normalized).suffix
    if suffix in DOC_AND_META_EXTENSIONS:
        return True
    return False


def _has_nearby_readme(directory: Path) -> bool:
    """Return True if README.md exists in `directory` or its immediate parent."""
    candidates = [directory]
    if directory.parent != directory:
        candidates.append(directory.parent)
    for d in candidates:
        try:
            if not d.is_dir():
                continue
            for name in ("README.md", "readme.md", "Readme.md"):
                if (d / name).is_file():
                    return True
        except OSError:
            continue
    return False


def _is_readme_gate_target(file_path: str) -> bool:
    if not file_path or _is_exempt_file_path(file_path):
        return False
    p = Path(file_path)
    if p.suffix.lower() not in RUNNABLE_SCRIPT_EXTENSIONS:
        return False
    if p.name.lower() in ("conftest.py", "__init__.py"):
        return False
    norm = file_path.replace("\\", "/").lower()
    if "/.gemini/" in norm:
        return False
    near_dirs = {p.parent.name.lower(), p.parent.parent.name.lower()}
    if near_dirs & README_EXEMPT_DIR_SEGMENTS:
        return False
    try:
        return p.is_file()
    except OSError:
        return False


def _ext_matches(file_path: str, guard_ext: str) -> bool:
    exts = _split_csv(guard_ext.lower())
    if not exts or "*" in exts:
        return True
    suffix = Path(file_path).suffix.lower()
    return suffix in exts


def _extract_tool_target(tool_name: str, args: Dict[str, Any]) -> Tuple[str, str]:
    """Return (file_path_or_empty, inspectable_text) for PreToolUse/PostToolUse."""
    if tool_name == "run_command":
        cmd = str(args.get("CommandLine") or args.get("commandLine") or "")
        return "", cmd
    if tool_name == "read_file":
        path = str(args.get("Path") or args.get("path") or "")
        return path, ""
    if tool_name == "write_file":
        path = str(args.get("Path") or args.get("path") or "")
        content = str(args.get("Content") or args.get("content") or "")
        return path, content
    if tool_name == "edit_file":
        path = str(args.get("Path") or args.get("path") or "")
        replacement = str(args.get("Replacement") or args.get("replacement") or "")
        if not replacement:
            edits = args.get("Edits") or args.get("edits") or []
            if isinstance(edits, list):
                replacement = "\n".join(
                    str(e.get("Replacement") or e.get("replacement") or "")
                    for e in edits
                    if isinstance(e, dict)
                )
        return path, replacement
    return "", ""


def _free_disk_gb() -> Optional[int]:
    try:
        return int(shutil.disk_usage(Path.home()).free // (2**30))
    except OSError:
        return None


def detect_machine_error_signal(user_text: str) -> str:
    """Detect objective machine-emitted stacktraces/errors pasted by the user (no human phrasing lists)."""
    if not user_text:
        return ""
    m = MACHINE_TRACEBACK_RE.search(user_text)
    if not m:
        return ""
    start = max(0, m.start() - 20)
    end = min(len(user_text), m.end() + 100)
    return re.sub(r"\s+", " ", user_text[start:end]).strip()


def _active_project_slug(payload: Dict[str, Any], ws_paths: Sequence[str]) -> Tuple[str, str]:
    cwd = str(payload.get("cwd") or "")
    ident = resolve_project_identity(ws_paths, cwd)
    if ident is None:
        return "", ""
    return ident


def handle_session_start(store: InstinctStore, payload: Dict[str, Any]) -> Dict[str, Any]:
    """L2+L3 SessionStart hook: auto-initialize per-project DB and emit compact Memory Map."""
    conv_id = str(payload.get("conversationId") or "")
    ws_paths = _extract_workspace_paths(payload)
    proj_slug, proj_root = _active_project_slug(payload, ws_paths)
    mgr = ProjectMemoryManager(store)

    created = False
    if proj_slug:
        _, created = mgr.ensure_project_db(proj_slug, proj_root)

    if not proj_slug and not mgr.global_domain_catalog():
        return {"injectSteps": []}

    store.mark_session_flag(conv_id, "__memmap_shown__")
    mem_map = mgr.format_memory_map(
        project_slug=proj_slug,
        project_created=created,
        workspace_hint=proj_root,
    )
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": mem_map,
                }
            }
        ]
    }


def handle_pre_invocation(store: InstinctStore, payload: Dict[str, Any]) -> Dict[str, Any]:
    user_text = str(payload.get("lastUserInput") or "")
    conv_id = str(payload.get("conversationId") or "")
    transcript_path = str(payload.get("transcriptPath") or "")
    ws_paths = _extract_workspace_paths(payload)
    projects = _detect_project_slugs(ws_paths)
    proj_slug, proj_root = _active_project_slug(payload, ws_paths)
    mgr = ProjectMemoryManager(store)
    prompt_sig = hashlib.sha256(user_text.strip().encode("utf-8")).hexdigest()[:12] if user_text.strip() else ""

    # Auto-init isolated L2 Project DB on first contact inside any real workspace
    pstore = None
    proj_created = False
    if proj_slug:
        pstore, proj_created = mgr.ensure_project_db(proj_slug, proj_root)

    # Objective machine stacktrace pasted from remote env (Colab/SSH/K8s) -> arm Stop-gate ONCE per prompt
    err_snippet = detect_machine_error_signal(user_text[:8000])
    if err_snippet and conv_id and store.mark_session_flag(conv_id, f"__pending_tb__:{prompt_sig}"):
        store.record_pending_lesson(conv_id, "pasted_traceback", err_snippet)

    # L1 Session Short-Term Memory: store ONLY structured high-specificity domain/tech tokens
    prior_ctx, last_step = store.get_session_context(conv_id) if conv_id else ("", -1)
    prior_token_set = {ln.strip().lower() for ln in prior_ctx.splitlines() if ln.strip()}
    new_asst_text, new_step = (
        read_latest_assistant_after_step(transcript_path, last_step) if transcript_path else ("", last_step)
    )

    # Per-turn gate: Antigravity fires PreInvocation before EVERY LLM call inside a tool loop
    # or Stop-gate continuation with the exact same lastUserInput. Run recall AT MOST ONCE per
    # distinct prompt (never re-trigger mid-turn or during Stop-gate continuation).
    is_new_prompt = (not conv_id) or (
        bool(prompt_sig) and store.mark_session_flag(conv_id, f"__prompt_seen__:{prompt_sig}")
    )
    if not is_new_prompt:
        if conv_id and new_step > last_step:
            store.update_session_context(conv_id, (), last_assistant_step=new_step)
        return {"injectSteps": [], "terminationBehavior": ""}

    asst_tokens = mgr.extract_domain_tokens(new_asst_text) if new_step > last_step else []
    # If the prior assistant reply enumerated many unrelated tech stacks (>=6 tokens, e.g. audit/report),
    # treat it as an overview rather than pivoting the active session into all of those domains.
    if len(asst_tokens) > MAX_ASST_CARRY_TOKENS:
        asst_tokens = []
    novel_asst_tokens = [t for t in asst_tokens if t not in prior_token_set]

    salient_user_text = _extract_salient_recall_text(user_text)
    intent_user_text = _extract_intent_text(user_text)
    user_tokens = mgr.extract_domain_tokens(salient_user_text) if salient_user_text else []
    fresh_tokens = list(dict.fromkeys(user_tokens + novel_asst_tokens))
    # Only inject clean extracted tech tokens from assistant text, keeping salient user text intact
    fresh_text = "\n".join(part for part in (salient_user_text, " ".join(novel_asst_tokens)) if part)

    recalled_global = (
        store.recall(
            user_text=fresh_text,
            session_context=prior_ctx,
            workspace_paths=ws_paths,
            active_projects=projects,
            conversation_id=conv_id,
            top_k=DEFAULT_TOP_K,
            min_confidence=0.45,
            mark_injected=False,
        )
        if fresh_text.strip()
        else []
    )
    recalled_proj = (
        pstore.recall(
            user_text=fresh_text,
            session_context=prior_ctx,
            workspace_paths=ws_paths,
            active_projects=(proj_slug,),
            conversation_id=conv_id,
            top_k=DEFAULT_TOP_K,
            min_confidence=0.45,
            mark_injected=False,
        )
        if pstore is not None and fresh_text.strip()
        else []
    )
    proj_ids = {it.instinct.id for it in recalled_proj}
    combined_by_id = {it.instinct.id: it for it in recalled_proj}
    for it in recalled_global:
        combined_by_id.setdefault(it.instinct.id, it)
    recalled = sorted(
        combined_by_id.values(),
        key=lambda s: (s.score, s.instinct.confidence, s.instinct.hits),
        reverse=True,
    )[:DEFAULT_TOP_K]

    if conv_id and (fresh_tokens or new_step > last_step):
        store.update_session_context(conv_id, fresh_tokens, last_assistant_step=new_step)

    priority_notes: List[str] = []
    advisory_notes: List[str] = []
    # L2 Project DB pre-flight brief pointer (once per conversation when project has accumulated rules;
    # empty newly-initialized DBs are created silently on disk and announced via SessionStart).
    if pstore is not None and is_new_prompt:
        pst = pstore.stats()
        if pst["active"] >= 4 and store.mark_session_flag(conv_id, f"__proj_brief__:{proj_slug}"):
            priority_notes.append(
                f"[INSTINCT BRIEF] L2 Project DB [{proj_slug}] has {pst['active']} rules ({pst['hard_guards']} guards) "
                f"— run: {_cli_invocation()} brief --project {proj_slug}"
            )

    # L3 Global Domain overflow pointer: when active domain(s) exceed Top-3, tell agent to pull full brief
    if fresh_tokens:
        total_dom, hg_dom = store.count_topic_matches(fresh_tokens, scope_filter="global")
        if total_dom >= 4:
            top_toks = ",".join(fresh_tokens[:4])
            dom_sig = hashlib.sha256(top_toks.encode("utf-8")).hexdigest()[:10]
            if store.mark_session_flag(conv_id, f"__dom_brief__:{dom_sig}"):
                priority_notes.append(
                    f"[INSTINCT BRIEF] {total_dom} global rules ({hg_dom} guards) match [{top_toks}] — "
                    f'run: {_cli_invocation()} brief --topics "{top_toks}"'
                )
    if intent_user_text and CONTINUOUS_OPS_RE.search(intent_user_text):
        if store.mark_session_flag(conv_id, f"__pf_ops__:{prompt_sig}"):
            priority_notes.append(
                "[PREFLIGHT: CONTINUOUS-OPS] Unattended/continuous goal: NEVER answer with a one-off manual CLI command. "
                "Deliver an automated loop/schedule/daemon + explicit failure action (alert/auto-heal), and label verified vs unverified long-horizon risks."
            )
    if intent_user_text and NATIVE_FIRST_RE.search(intent_user_text):
        if store.mark_session_flag(conv_id, f"__pf_native__:{prompt_sig}"):
            priority_notes.append(
                "[PREFLIGHT: NATIVE-FIRST] Inspect existing tool source/config and run read-only probes on native endpoints/ports BEFORE building a workaround or second daemon. "
                "Never assert unverified ports, flags, or server behavior as fact."
            )
    if intent_user_text and CORRECTION_INTENT_RE.search(intent_user_text):
        if store.mark_session_flag(conv_id, f"__capture__:{prompt_sig}"):
            if conv_id and not err_snippet:
                store.record_pending_lesson(conv_id, "user_correction", re.sub(r"\s+", " ", intent_user_text).strip()[:160])
            scope_hint = f"--project {proj_slug}" if proj_slug else (f"--scope project:{projects[0]}" if projects else "--scope global")
            priority_notes.append(
                "[INSTINCT CAPTURE] Skip performative apologies; diagnose the mechanism and fix structurally. "
                f"If reusable, save via `{_cli_invocation()} add {scope_hint} ...`."
            )

    if salient_user_text:
        h_rules = load_hookify_rules(ws_paths)
        for hr in match_hookify_rules(h_rules, "prompt", salient_user_text):
            if store.mark_session_flag(conv_id, f"__hookify_p__:{hr.name}:{prompt_sig}"):
                priority_notes.append(f"[HOOKIFY: {hr.name}] {hr.message[:200]}")

    # Surface recurring tool error candidates ONLY on new prompts, strictly scoped to active project
    # (or recent 24h global errors when not in any project), excluding mechanical/cancel noise.
    if is_new_prompt:
        if projects:
            allowed_cand_scopes = {f"project:{p}" for p in projects}
            cand_max_age: Optional[float] = None
        else:
            allowed_cand_scopes = {"global"}
            cand_max_age = CANDIDATE_GLOBAL_MAX_AGE_SECONDS
        for cand in store.recurring_error_candidates(
            min_count=RECURRING_OBS_THRESHOLD,
            exclude_noise=True,
            max_age_seconds=cand_max_age,
        ):
            if str(cand.get("scope") or "").lower() not in allowed_cand_scopes:
                continue
            sig_raw = f"{cand['scope']}|{cand['tool_name']}|{cand['error_sig']}"
            sig_hash = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:12]
            if store.mark_session_flag(conv_id, f"__obs__:{sig_hash}"):
                advisory_notes.append(
                    f"[INSTINCT CANDIDATE] Recurring tool error x{cand['cnt']} "
                    f"({cand['tool_name']}: {str(cand['error_sig'])[:80]}) — if root-caused as a reusable pitfall, "
                    "promote via instinct_cli.py add."
                )
                break

    if not recalled and not priority_notes and not advisory_notes:
        return {"injectSteps": [], "terminationBehavior": ""}

    priority_block = "\n".join(priority_notes)
    recall_budget = MAX_INJECTED_CHARS - (len(priority_block) + (1 if priority_block else 0))

    lines: List[str] = []
    emitted_ids: List[str] = []
    if recalled and recall_budget > 80:
        header = "[INSTINCT RECALL — Prior evidence (verify current state before acting):]"
        lines.append(header)
        total_len = len(header)
        ordered = sorted(
            recalled,
            key=lambda it: (
                1 if (it.instinct.id in proj_ids) else 0,
                it.score,
                1 if (it.instinct.hard_guard and it.instinct.confidence >= 0.85) else 0,
            ),
            reverse=True,
        )
        for item in ordered:
            inst = item.instinct
            guard_tag = " [HARD-GUARD]" if inst.hard_guard and inst.confidence >= 0.85 else ""
            entry = f"- ({inst.id}, conf={inst.confidence:.2f}{guard_tag}) {inst.action}"
            if total_len + len(entry) + 1 > recall_budget:
                continue
            lines.append(entry)
            emitted_ids.append(inst.id)
            total_len += len(entry) + 1
        if len(lines) == 1:
            lines = []
        elif emitted_ids:
            emitted_proj = [i for i in emitted_ids if i in proj_ids]
            emitted_glob = [i for i in emitted_ids if i not in proj_ids]
            if emitted_proj and pstore is not None:
                pstore.mark_injected(conv_id, emitted_proj)
            if emitted_glob:
                store.mark_injected(conv_id, emitted_glob)

    if priority_notes:
        lines.extend(priority_notes)

    cur_len = sum(len(ln) for ln in lines) + max(0, len(lines) - 1)
    for note in advisory_notes:
        added = len(note) + (1 if lines else 0)
        if cur_len + added <= MAX_INJECTED_CHARS:
            lines.append(note)
            cur_len += added

    if not lines:
        return {"injectSteps": [], "terminationBehavior": ""}

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "\n".join(lines),
                }
            }
        ],
        "terminationBehavior": "",
    }


def handle_pre_tool(store: InstinctStore, payload: Dict[str, Any]) -> Dict[str, Any]:
    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}
    if not isinstance(args, dict):
        return {"decision": "allow"}

    file_path, body = _extract_tool_target(tool_name, args)
    if not body and not file_path:
        return {"decision": "allow"}

    conv_id = str(payload.get("conversationId") or "")
    ws_paths = _extract_workspace_paths(payload)
    active_scopes = {f"project:{s}" for s in _detect_project_slugs(ws_paths)}
    path_context = (file_path + " " + " ".join(ws_paths)).lower()
    is_exempt_doc = tool_name in ("write_file", "edit_file") and _is_exempt_file_path(file_path)

    # Stage 1: Instinct hard-guards across active L2 Project DB + L3 Global DB (skip exempt docs/meta/tests).
    if body and not is_exempt_doc:
        proj_slug, _ = _active_project_slug(payload, ws_paths)
        mgr = ProjectMemoryManager(store)
        guards = mgr.list_all_hard_guards(project_slug=proj_slug, tool_name=tool_name, min_confidence=0.85)
        # Also include any legacy project:* guards still in global DB for backward compatibility
        seen_ids = {g.id for g in guards}
        for inst in store.list_hard_guards(tool_name=tool_name, min_confidence=0.85):
            if inst.id not in seen_ids:
                guards.append(inst)
        for inst in guards:
            scope_lower = inst.scope.lower()
            if scope_lower.startswith("project:") and scope_lower not in active_scopes:
                slug = scope_lower.split(":", 1)[1]
                if slug not in path_context:
                    continue

            if tool_name in ("write_file", "edit_file") and not _ext_matches(file_path, inst.guard_ext):
                continue

            try:
                if not re.search(inst.guard_regex, body, re.IGNORECASE | re.MULTILINE):
                    continue
                if inst.guard_allow_regex and re.search(inst.guard_allow_regex, body, re.IGNORECASE | re.MULTILINE):
                    continue
            except re.error:
                continue

            block_num = store.record_guard_block(conv_id, inst.id)
            if file_path:
                mark_path_gated(store, conv_id, file_path)
            reason = (
                f"[INSTINCT REFLEX: {inst.id} (conf={inst.confidence:.2f})] "
                f"{inst.action}"
            )
            # First hit: hard deny so agent immediately self-corrects.
            # Second+ hit in same conversation: ask user instead of trapping in infinite deny loop.
            decision = "deny" if block_num == 1 else "ask"
            return {"decision": decision, "reason": reason}

    # Stage 2: Declarative Hookify rules (bash / file).
    if body and not is_exempt_doc:
        h_event = "bash" if tool_name == "run_command" else "file"
        for hr in match_hookify_rules(load_hookify_rules(ws_paths), h_event, f"{file_path}\n{body}"):
            if hr.action == "block":
                block_num = store.record_guard_block(conv_id, f"hookify:{hr.name}")
                decision = "deny" if block_num == 1 else "ask"
                return {"decision": decision, "reason": f"[HOOKIFY: {hr.name}] {hr.message}"}

    # Stage 3: ECC GateGuard fact-forcing pre-action gate (sensitive paths run even for .json/.yaml/.env).
    if not is_exempt_doc or is_sensitive_path(file_path):
        gg_decision = evaluate_gateguard(store, conv_id, tool_name, file_path, body)
        if gg_decision is not None:
            return gg_decision

    return {"decision": "allow"}


def _normalize_error_sig(error_text: str) -> str:
    clean = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", error_text)
    clean = re.sub(r"\b\d+\b", "N", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:160]


def handle_post_tool(store: InstinctStore, payload: Dict[str, Any]) -> Dict[str, Any]:
    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "unknown")
    args = tool_call.get("args") or {}
    file_path, body = _extract_tool_target(tool_name, args if isinstance(args, dict) else {})
    conv_id = str(payload.get("conversationId") or "")
    error = str(payload.get("error") or "").strip()

    if not error and tool_name in ("read_file", "run_command"):
        record_investigation(store, conv_id, tool_name, file_path, body)
        return {}

    if not error and tool_name in ("write_file", "edit_file") and file_path:
        if Path(file_path).name.lower() == "readme.md" and conv_id:
            store.clear_pending_lesson_if_source(conv_id, "missing_readme")
            return {}
        if not _is_exempt_file_path(file_path):
            edits = store.record_file_touch(conv_id, file_path)
            if edits >= 2 and conv_id:
                store.record_pending_lesson(
                    conv_id,
                    "same_file_rework",
                    f"Modified {Path(file_path).name} {edits}x in this conversation",
                )
            elif tool_name == "write_file" and conv_id and _is_readme_gate_target(file_path):
                parent_dir = Path(file_path).parent
                if not _has_nearby_readme(parent_dir) and not store.check_unresolved_lesson(conv_id):
                    store.record_pending_lesson(conv_id, "missing_readme", str(parent_dir))
            elif conv_id and store.count_distinct_touched_files(conv_id) >= COMPLEX_TASK_FILE_THRESHOLD:
                if not store.check_unresolved_lesson(conv_id):
                    store.record_pending_lesson(
                        conv_id,
                        "complex_task",
                        f"Modified {store.count_distinct_touched_files(conv_id)} distinct code files in this session",
                    )
            return {}
        return {}

    if not error:
        return {}

    ws_paths = _extract_workspace_paths(payload)
    projects = _detect_project_slugs(ws_paths)
    scope = f"project:{projects[0]}" if projects else "global"

    snippet = file_path or body[:120].replace("\n", " ")
    store.record_observation(
        conversation_id=conv_id,
        scope=scope,
        tool_name=tool_name,
        error_sig=_normalize_error_sig(error),
        summary=f"{tool_name}({snippet}) -> {error[:220]}",
    )
    if tool_name == "run_command" and conv_id and "instinct_cli.py" not in body:
        store.record_pending_lesson(conv_id, "run_command_error", f"{snippet} -> {error[:160]}")
    return {}


def handle_stop(store: InstinctStore, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic accountability gate: if this turn hit an error/correction signal
    and no instinct was added/reinforced or explicitly acknowledged, block stop ONCE."""
    if payload.get("continuationActive"):
        # Never loop more than once per turn
        store.clear_pending_lesson(str(payload.get("conversationId") or ""))
        return {"decision": "allow"}

    term_reason = str(payload.get("terminationReason") or "NO_TOOL_CALL")
    if term_reason != "NO_TOOL_CALL":
        return {"decision": "allow"}

    conv_id = str(payload.get("conversationId") or "")
    ws_paths = _extract_workspace_paths(payload)
    active_scopes = {f"project:{s}" for s in _detect_project_slugs(ws_paths)}
    proj_slug, _ = _active_project_slug(payload, ws_paths)
    mgr = ProjectMemoryManager(store)

    # Output Hard-Guard: scan executable fenced code blocks in the current turn's reply
    # across active L2 Project DB + L3 Global DB so scripts pasted in chat cannot bypass guards.
    assistant_text = str(payload.get("_test_assistant_response") or payload.get("lastAssistantMessage") or "")
    if not assistant_text:
        assistant_text = read_current_turn_assistant_text(str(payload.get("transcriptPath") or ""))
    if assistant_text:
        all_guards = mgr.list_all_hard_guards(project_slug=proj_slug, tool_name="*", min_confidence=0.85)
        seen_ids = {g.id for g in all_guards}
        for inst in store.list_hard_guards(tool_name="*", min_confidence=0.85):
            if inst.id not in seen_ids:
                all_guards.append(inst)
        out_guard = evaluate_output_hard_guards(store, conv_id, assistant_text, ws_paths, active_scopes, guards=all_guards)
        if out_guard is not None:
            return out_guard

    # ECC delivery-gate: critical low disk space (<15 GiB) blocks once per conversation.
    disk_gb = payload.get("_test_disk_free_gb")
    if disk_gb is None:
        disk_gb = _free_disk_gb()
    if disk_gb is not None and int(disk_gb) < DISK_CRIT_GB:
        if store.mark_session_flag(conv_id, "__stop_disk_crit__"):
            return {
                "decision": "continue",
                "reason": (
                    f"[DELIVERY STOP-GATE: LOW DISK] Free space on home drive is {int(disk_gb)} GiB "
                    f"(< {DISK_CRIT_GB} GiB critical threshold). Warn the user and avoid writing large artifacts."
                ),
            }

    pending = store.check_unresolved_lesson(conv_id)
    if pending and mgr.has_recent_project_write(float(pending["ts"]), project_slug=proj_slug):
        store.clear_pending_lesson(conv_id)
        pending = None
    if not pending:
        return {"decision": "allow"}

    if pending["signal_source"] == "missing_readme":
        if _has_nearby_readme(Path(pending["snippet"])):
            store.clear_pending_lesson_if_source(conv_id, "missing_readme")
            return {"decision": "allow"}

    # DB-backed single-block guard: even if the host omits continuationActive,
    # never block more than once for the same armed pending_lesson instance.
    pending_key = f"__stop_blocked__:{pending['signal_source']}:{pending['ts']:.6f}"
    if not store.mark_session_flag(conv_id, pending_key):
        store.clear_pending_lesson(conv_id)
        return {"decision": "allow"}

    if pending["signal_source"] == "missing_readme":
        return {
            "decision": "continue",
            "reason": (
                f"[DELIVERY STOP-GATE] You created standalone runnable script(s) in \"{pending['snippet']}\" "
                "with no README.md in that folder or its parent. Before finishing, either:\n"
                f"1. Write a concise README.md in \"{pending['snippet']}\" (usage, flags, gotchas, boundaries), OR\n"
                "2. Log why no README is needed via "
                f'`{_cli_invocation()} ack --conv "{conv_id}" --reason "..."`.'
            ),
        }

    scope_hint = f"--project {proj_slug}" if proj_slug else "--scope global"
    return {
        "decision": "continue",
        "reason": (
            f"[INSTINCT STOP-GATE] This turn had an unresolved {pending['signal_source']} signal "
            f"(\"{pending['snippet']}\"), yet no instinct was saved/updated or explicitly acknowledged. "
            "Before finishing your reply, you MUST either:\n"
            "1. Persist the reusable root-cause lesson via "
            f"`{_cli_invocation()} add {scope_hint} ...` (or `reinforce`), OR\n"
            "2. If it was genuinely one-off/non-reusable, log an auditable reason via "
            f'`{_cli_invocation()} ack --conv "{conv_id}" --reason "..."`.'
        ),
    }
