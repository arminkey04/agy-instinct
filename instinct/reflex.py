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
    is_readonly_command,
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
from project_store import (
    ProjectMemoryManager,
    _is_excluded_path,
    resolve_project_identity,
    sanitize_project_slug,
)
from reranker_client import spawn_daemon_async
from semantic_recall import refine_recall_with_reranker
from store import InstinctStore, _is_noise_error_sig, _split_csv

MAX_INJECTED_CHARS = 900
DEFAULT_TOP_K = 3
RECURRING_OBS_THRESHOLD = 3
DISK_CRIT_GB = 15
SAME_TURN_REWORK_THRESHOLD = 3
DOC_AND_META_EXTENSIONS = {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".lock"}
RUNNABLE_SCRIPT_EXTENSIONS = {".py", ".ps1", ".sh", ".bat", ".cmd", ".js", ".ts", ".go", ".rb"}
README_EXEMPT_DIR_SEGMENTS = {".gemini", "scratch", "tmp", "temp", "tests", "test", "__pycache__", "node_modules", ".venv", "venv"}
REWORK_EXEMPT_DIR_SEGMENTS = {
    ".gemini", "scratch", "tmp", "temp", "teamwork_tmp", "tests", "test", "__tests__", "__pycache__",
}

CORRECTION_INTENT_RE = re.compile(
    r"别再(?!报错|出错|失败|卡)|(?<!要)不要再(?!等|加|改新)"
    r"|下次注意|(?:记录|记住|写进|沉淀|总结).{0,6}踩坑|踩.{0,2}坑了|刚踩的坑"
    r"|教训|记一下(?:这个|这次)?(?:教训|坑|错|规则|别再)|记住这个"
    r"|(?:把|将|请|要|应该|需要|下次|直接).{0,10}写进.{0,8}(?:记忆|instinct)(?!的是不是|的一些|有没有|是否)"
    r"|犯.{0,4}错|错了.{0,12}(?:应该|得|要)"
    r"|(?<!如果)(?<!校验)(?<!格式)(?<!参数)(?<!类型)(?<!值)不对.{0,12}(?:应该|得|要)(?![^。！？\n]{0,20}[?？])"
    r"|don'?t\s+do\s+that\s+again|lesson\s+learned|remember\s+this\s+(?:mistake|lesson|pitfall)|never\s+do\s+that\s+again",
    re.IGNORECASE,
)

# Cross-domain structural pre-flight gates (domain-agnostic, zero-LLM).
CONTINUOUS_OPS_RE = re.compile(
    r"(?:写|做|加|跑|搭|设|配|用|怎么|如何).{0,6}(?:后台|定时|自动|持续|保活)?监控(?!图表|页面|面板|大盘|指标|折线)"
    r"|监控.{0,6}(?:服务|进程|状态|保活|脚本|告警|防|避免)(?!图表|页面|面板|大盘|指标|折线)"
    r"|保活|巡检|定时.{0,6}(?:跑|查|执行|监控|扫)|每(?:小时|天|日|周|分钟|\d+分钟|\d+小时).{0,8}(?:扫|查|跑|执行|同步|编译|检)|每隔\d+.{0,8}(?:扫|查|跑|执行|检)"
    r"|防.{0,4}(?:被杀|杀掉|掉线|断连|断掉|闲置回收|回收)|不被杀|避免.{0,6}(?:被杀|掉线|回收|断连)"
    r"|一直跑(?!不完|不通|不动|不起来|报错|失败)|挂机|无人值守"
    r"|\b(?:watchdog|keepalive|unattended|auto[- ]?heal|auto[- ]?restart)\b"
    r"|\b(?:cron(?:job|\s+job)?|systemd\s+timer)\b"
    r"|\bmonitor(?:ing)?\s+(?:the\s+|this\s+|my\s+|our\s+|a\s+)?(?:service|server|process|job|task|daemon|container|gpu|pod|cluster|runtime|endpoint|health|uptime|logs?|status|app)\b"
    r"|\b(?:service|server|process|health|uptime|continuous|background|system)\s+monitor(?:ing)?\b(?!\s+(?:unit\s+)?test)"
    r"|\bprevent\b.{0,24}\b(?:kill|drop|timeout|die|reclaim)\b",
    re.IGNORECASE,
)

NATIVE_FIRST_RE = re.compile(
    r"(?:怎么|如何).{0,16}(?:在浏览器里?(?:打开|访问|连上|连上去|使用)|连上去|接入.{0,6}(?:容器|运行时|远程|colab|服务)|挂载.{0,6}(?:云盘|远程|drive|gpfs|nfs)|bridge|tunnel)"
    r"|隧道|端口转发|port[- ]?forward|反代|反向代理|proxy\s*bridge"
    r"|\b(?:connect|attach)\s+to\b.{0,24}\b(?:browser|web\s*ui|runtime|container|remote\s+server|colab)\b",
    re.IGNORECASE,
)

MACHINE_TRACEBACK_RE = re.compile(
    r"(Traceback \(most recent call last\)|File \"[^\"]+\", line \d+"
    r"|(?:^|\n)\s*[A-Za-z0-9_.$]*(?:Value|Runtime|Type|Key|Attribute|Import|ModuleNotFound|FileNotFound|Permission|CUDA|OS|Assertion|NullPointer|NoSuchField|OutOfMemory|Syntax|Timeout|JSONDecode|ConnectionRefused)(?:Error|Exception):\s*\S"
    r"|\[ERROR\]\s+\S|Exception during processing|No module named\s+['\"]?\S|CUDA out of memory|error TS\d+:|npm ERR!|panic:\s+\S|Segmentation fault)",
    re.IGNORECASE,
)

ADOPT_PROPOSAL_RE = re.compile(
    r"(?:方案[一二三四五六七八九1-9]|(?:就|按|照|用|选)(?:这个|那个|刚才|上面|第[一二三四五1-9]|方案)"
    r"|写启动脚本|按.*来|照这个|开始实施|就这么干"
    r"|\b(?:option\s*[1-9]|go\s+with\s+(?:that|this|option)|use\s+that\s+plan)\b)",
    re.IGNORECASE,
)

DECLINE_OR_PIVOT_RE = re.compile(
    r"不用了|不需要|算了|先不|取消|跳过|换个话题|另外一[个件]|提交推送|改动提交|git\s+(?:commit|push)",
    re.IGNORECASE,
)

TOPIC_PIVOT_RE = re.compile(
    r"换个话题|另外一[个件]|新问题|无关问题|\bswitch(?:ing)?\s+topics?\b|\bunrelated\s+question\b",
    re.IGNORECASE,
)

# Side-question tangents ('顺便问下', '另外问下') and explicit unrelated competing tools/stacks
# temporarily suppress carried L1 context for this turn without wiping the active conversation stack.
SIDE_TANGENT_RE = re.compile(
    r"顺便问[一下]|顺便帮我|另外问[一下]|对了[，,\s]*问[一下]|\bby the way\b",
    re.IGNORECASE,
)

COMPETING_STACK_RE = re.compile(
    r"(?<![a-z0-9])(?:chrome|firefox|safari|ffmpeg|nginx|postgres|postgresql|mysql|redis|react|vue|angular|rust|maven|spring|fastapi|django|flutter|swift|webpack|vite|express)(?![a-z0-9])",
    re.IGNORECASE,
)

_SECRET_REDACT_RE = re.compile(
    r"((?:\$env:)?[A-Za-z0-9_]*(?:PW|PASS|PASSWORD|SECRET|TOKEN|API_KEY|ACCESS_KEY|BOT_?ID|COOKIE)[A-Za-z0-9_]*\s*=\s*)(?:'[^']*'|\"[^\"]*\"|[^'\"\s;]+)"
    r"|(\"(?:password|passwd|secret|token|api_?key|access_?key|bot_?id)\"\s*:\s*)\"[^\"]*\""
    r"|(\bBearer\s+)[A-Za-z0-9._~+/-]{8,}=*"
    r"|((?:--bot-?id|\bBotID)\s+)(?:'[^']*'|\"[^\"]*\"|[A-Za-z0-9_.-]{6,})"
    r"|([a-z][a-z0-9+.-]*://[^/\s:@]+:)([^/\s@]+)(@)",
    re.IGNORECASE,
)

_LOG_DUMP_LINE_RE = re.compile(
    r"^(?:\t|\s+at\s+\S|\s+\.\.\.\s+\d+\s+more\b|\s+File\s+\"[^\"]+\",\s+line\s+\d+"
    r"|\s*\[\s*\d+\.\d+\]\s+"
    r"|\s*\[?\d{2,4}[-/:]\d{2}[-/:]\d{2}(?:[T\s]\d{2}:\d{2})?"
    r"|\s*Stacktrace:|[^\n]*\|[^\n]*\|[^\n]*\|"
    r"|\s*#\d+\s+\[|\s*[A-Za-z0-9_.-]+==[0-9][^\s]*\s*$)",
    re.IGNORECASE,
)

_ENV_NOISE_LINE_RE = re.compile(
    r"(?:^\s*[A-Za-z0-9_.-]+==[0-9][^\s]*\s*$"
    r"|^\s*Packages:\s*\+\d+"
    r"|^\s*[a-z0-9_.-]+\s+\d+\.\d+\.\d+,\s+[a-z0-9_.-]+\s+\d+\.\d+\.\d+"
    r"|^\s*(?:Labels|Annotations|Namespace|Node|Image|State|Last State|Environment|Operating System|Graphics card|Display #|GL debug messages|Backend library|ModLauncher|Arguments|Loaded plugins|platform |rootdir:|plugins:|cachedir:|shell:|venv:|Python |Runtime config:|collected \d+ items)"
    r"|Manifest:\s*NOSIGNATURE"
    r"|^\s*\[\s*\d+\.\d+\]\s+"
    r"|^\s*\S+::\S+\s+PASSED\b"
    r"|^\s*[A-Z0-9_]{3,}\s*:\s*\S"
    r"|^\s*transforming\s*\(\d+\)"
    r"|^\s*#\d+\s+\[)",
    re.IGNORECASE,
)

_HIGH_SIGNAL_ERROR_LINE_RE = re.compile(
    r"(?:Caused by:|(?:[A-Za-z0-9_.$]+(?:Exception|Error)\s*:)|Registry Object not present"
    r"|FATAL|PANIC|Traceback \(most recent call last\)|Transform failed|ERROR\s*:|\[ERROR\]|OOMKilled|Exit Code:\s*[1-9]|FAILED\s+)",
    re.IGNORECASE,
)

MAX_RECALL_USER_CHARS = 3000
MAX_INTENT_USER_CHARS = 1500
MAX_ASST_CARRY_DOMAINS = 3
CANDIDATE_GLOBAL_MAX_AGE_SECONDS = 86400


def _redact_secrets(text: str) -> str:
    if not text:
        return ""
    def _sub(m: re.Match) -> str:
        if m.group(1) is not None:
            return f"{m.group(1)}<REDACTED>"
        if m.group(2) is not None:
            return f'{m.group(2)}"<REDACTED>"'
        if m.group(3) is not None:
            return f"{m.group(3)}<REDACTED>"
        if m.group(4) is not None:
            return f"{m.group(4)}<REDACTED>"
        return f"{m.group(5)}<REDACTED>{m.group(7)}"
    return _SECRET_REDACT_RE.sub(_sub, text)


def _extract_intent_text(user_text: str, max_chars: int = MAX_INTENT_USER_CHARS) -> str:
    """Return human-written prose portion of user_text for intent regexes (strip pasted log/stack dumps)."""
    if not user_text:
        return ""
    kept: List[str] = []
    total = 0
    lines = user_text.splitlines()
    for idx, line in enumerate(lines):
        if _LOG_DUMP_LINE_RE.match(line) or _ENV_NOISE_LINE_RE.search(line):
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
    # Also inspect last 2 non-log lines in case the user asked their question below a pasted dump
    if len(user_text) > max_chars:
        for line in lines[-4:]:
            if _LOG_DUMP_LINE_RE.match(line) or _ENV_NOISE_LINE_RE.search(line):
                continue
            clean = line.strip()
            if clean and clean not in kept:
                kept.append(clean)
    return "\n".join(kept)[:max_chars]


def _extract_salient_recall_text(user_text: str, max_chars: int = MAX_RECALL_USER_CHARS) -> str:
    """Strip environment/package/mod noise tables from large pasted logs and preserve header + bottom-up errors."""
    if not user_text:
        return ""
    lines = user_text.splitlines()
    looks_like_dump = len(user_text) > 600 and (
        len(lines) >= 10
        and sum(1 for ln in lines if _LOG_DUMP_LINE_RE.match(ln) or _ENV_NOISE_LINE_RE.search(ln)) >= 4
    )
    if len(user_text) <= max_chars and not looks_like_dump:
        return user_text

    # 1. Human header (non-noise lines near top, capped to ~900 chars)
    head_lines: List[str] = []
    head_len = 0
    for idx, line in enumerate(lines[:30]):
        if _ENV_NOISE_LINE_RE.search(line):
            continue
        if idx > 0 and _LOG_DUMP_LINE_RE.match(line) and not _HIGH_SIGNAL_ERROR_LINE_RE.search(line):
            continue
        s = line.strip()
        if not s:
            continue
        if head_len + len(s) + 1 > 950:
            break
        head_lines.append(s)
        head_len += len(s) + 1

    # 2. High-signal error lines scanned BOTTOM-UP (final fatal root cause first)
    err_lines: List[str] = []
    err_len = 0
    seen = set(head_lines)
    for line in reversed(lines):
        if _ENV_NOISE_LINE_RE.search(line):
            continue
        s = line.strip()
        if not s or not _HIGH_SIGNAL_ERROR_LINE_RE.search(s):
            continue
        clipped = s[:260]
        if clipped in seen:
            continue
        seen.add(clipped)
        if err_len + len(clipped) + 1 > 1200:
            break
        err_lines.append(clipped)
        err_len += len(clipped) + 1
    err_lines.reverse()

    # 3. Non-noise tail lines (user follow-up question pasted below log, or final stack lines)
    tail_lines: List[str] = []
    tail_len = 0
    for line in lines[-8:]:
        if _ENV_NOISE_LINE_RE.search(line):
            continue
        s = line.strip()
        if not s or s in seen:
            continue
        if tail_len + len(s) + 1 > 600:
            break
        tail_lines.append(s)
        seen.add(s)
        tail_len += len(s) + 1

    combined = "\n".join(head_lines + err_lines + tail_lines)
    if combined.strip():
        return combined[:max_chars]
    return user_text[:max_chars]


def _extract_workspace_paths(payload: Dict[str, Any]) -> Tuple[str, ...]:
    paths: List[str] = []
    for raw in payload.get("workspacePaths") or []:
        if isinstance(raw, str) and raw.strip():
            paths.append(raw.strip())
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip() and cwd.strip() not in paths:
        paths.append(cwd.strip())
    return tuple(paths)


def _detect_project_slugs(workspace_paths: Sequence[str], cwd: str = "") -> Tuple[str, ...]:
    slugs: List[str] = []
    ident = resolve_project_identity(workspace_paths, cwd)
    if ident is not None and ident[0]:
        slugs.append(ident[0])
    for raw in workspace_paths:
        p = Path(raw)
        if _is_excluded_path(p):
            continue
        slug = sanitize_project_slug(p.name)
        if slug and slug not in slugs:
            slugs.append(slug)
        cur = p
        for _ in range(4):
            if _is_excluded_path(cur):
                break
            try:
                if (cur / ".git").exists():
                    repo_slug = sanitize_project_slug(cur.name)
                    if repo_slug and repo_slug not in slugs:
                        slugs.append(repo_slug)
                    break
            except OSError:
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
    p = Path(normalized)
    name = p.name
    if name in ("license", "license.md", "license.txt", "__init__.py", "conftest.py"):
        return True
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if re.search(r"(?:\.test\.|\.spec\.|_test\.|test\.)[a-z0-9]+$", name):
        return True
    if p.suffix in DOC_AND_META_EXTENSIONS:
        return True
    return False


def _is_rework_exempt_path(file_path: str) -> bool:
    if not file_path or _is_exempt_file_path(file_path):
        return True
    p = Path(file_path.replace("\\", "/").lower())
    # Check immediate enclosing folders (up to 3 levels) so OS Temp root doesn't mask real projects
    near_parents = set(p.parts[-4:-1])
    if near_parents & REWORK_EXEMPT_DIR_SEGMENTS:
        return True
    if p.name.startswith(("probe_", "repro", "tmp_", "scratch_")):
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

    # Non-blocking async warmup of optional local Cross-Encoder sidecar (no-op if disabled)
    spawn_daemon_async(store.db_path.parent)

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
    cwd = str(payload.get("cwd") or "")
    mgr = ProjectMemoryManager(store)
    proj_slug, proj_root = _active_project_slug(payload, ws_paths)
    # If nested non-git subdir (e.g. D:\MINECRAFT\server\mods) didn't match an existing DB,
    # resolve enclosing registered L2 project DB before creating a bogus subfolder DB.
    if not proj_slug or mgr.open_project_db(proj_slug) is None:
        existing_ident = mgr.resolve_existing_project_for_paths(ws_paths, cwd)
        if existing_ident is not None:
            proj_slug, proj_root = existing_ident
    projects = tuple(dict.fromkeys(([proj_slug] if proj_slug else []) + list(_detect_project_slugs(ws_paths, cwd))))
    prompt_sig = hashlib.sha256(user_text.strip().encode("utf-8")).hexdigest()[:12] if user_text.strip() else ""

    # Auto-init isolated L2 Project DB on first contact inside any real workspace
    pstore = None
    proj_created = False
    if proj_slug:
        pstore, proj_created = mgr.ensure_project_db(proj_slug, proj_root)

    # Objective machine stacktrace pasted from remote env (Colab/SSH/K8s) -> arm Stop-gate ONCE per prompt
    tb_sample = user_text[:4000] + ("\n" + user_text[-4000:] if len(user_text) > 8000 else user_text[4000:])
    err_snippet = detect_machine_error_signal(tb_sample)
    if err_snippet and conv_id and store.mark_session_flag(conv_id, f"__pending_tb__:{prompt_sig}"):
        store.record_pending_lesson(conv_id, "pasted_traceback", _redact_secrets(err_snippet))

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

    # Reset per-turn rework counters on every new user turn (prevents 7-day multi-turn edit creep)
    if conv_id:
        store.reset_turn_file_touches(conv_id)

    asst_tokens = mgr.extract_domain_tokens(new_asst_text) if new_step > last_step else []
    # Ignore multi-domain audit/overview replies spanning >3 distinct domain families
    if asst_tokens and mgr.count_distinct_domains_for_tokens(asst_tokens) > MAX_ASST_CARRY_DOMAINS:
        asst_tokens = []
    novel_asst_tokens = [t for t in asst_tokens if t not in prior_token_set]

    salient_user_text = _extract_salient_recall_text(user_text)
    intent_user_text = _extract_intent_text(user_text)
    user_tokens = mgr.extract_domain_tokens(salient_user_text) if salient_user_text else []

    # On explicit topic pivot ('换个话题'), wipe carried L1 session_context so old topics
    # cannot ghost-resurrect 1-2 turns later on weak words like '启动脚本报403'.
    is_topic_pivot = bool(intent_user_text and TOPIC_PIVOT_RE.search(intent_user_text))
    if is_topic_pivot:
        prior_ctx = ""
        novel_asst_tokens = []
        if conv_id:
            store.clear_session_context(conv_id, keep_assistant_step=new_step)

    # On side-question tangents ('顺便问下...') or when the user introduces a competing
    # unrelated stack/app (e.g. Chrome/React/ffmpeg/PostgreSQL not in prior_ctx), suppress
    # carried L1 context for THIS turn so stale ecosystems don't misfire.
    suppress_carry_this_turn = False
    if intent_user_text and not is_topic_pivot:
        if SIDE_TANGENT_RE.search(intent_user_text):
            suppress_carry_this_turn = True
        else:
            comp_matches = [m.group(0).lower() for m in COMPETING_STACK_RE.finditer(intent_user_text)]
            if comp_matches and all(cm not in prior_ctx.lower() for cm in comp_matches):
                suppress_carry_this_turn = True

    # ONLY treat assistant tokens as fresh recall input when the user explicitly adopts
    # the assistant's proposed plan/option (and is not declining or pivoting).
    # Otherwise keep novel_asst_tokens strictly in carried session_context so unrelated
    # turns ('改动提交推送', '好的', '不用了') NEVER fire rules from assistant prose!
    adopt_asst = bool(
        novel_asst_tokens
        and intent_user_text
        and not suppress_carry_this_turn
        and ADOPT_PROPOSAL_RE.search(intent_user_text)
        and not DECLINE_OR_PIVOT_RE.search(intent_user_text)
    )
    active_asst_fresh = novel_asst_tokens if adopt_asst else []
    fresh_tokens = list(dict.fromkeys(user_tokens + active_asst_fresh))
    carried_ctx = "" if suppress_carry_this_turn else "\n".join(part for part in (prior_ctx, "\n".join(novel_asst_tokens)) if part)
    fresh_text = "\n".join(part for part in (salient_user_text, " ".join(active_asst_fresh)) if part)

    recalled_global = (
        store.recall(
            user_text=fresh_text,
            session_context=carried_ctx,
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
            session_context=carried_ctx,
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
    combined_by_id = {it.instinct.id: it for it in recalled_proj}
    for it in recalled_global:
        combined_by_id.setdefault(it.instinct.id, it)
    b0_merged = sorted(
        combined_by_id.values(),
        key=lambda s: (s.score, s.instinct.confidence, s.instinct.hits),
        reverse=True,
    )

    # Optional Stage-2 local Cross-Encoder precision gate & colloquial semantic rescue (fail-open to B0)
    scorer_override = payload.get("_test_reranker_scorer")
    if fresh_text.strip():
        already_glob = store.already_injected_ids(conv_id)
        already_proj = pstore.already_injected_ids(conv_id) if pstore is not None else set()
        proj_pool = (
            [r for r in pstore.list_all(include_archived=False) if r.id not in already_proj and r.confidence >= 0.45]
            if pstore is not None
            else []
        )
        glob_pool = [
            r for r in store.list_all(include_archived=False)
            if r.scope.lower() == "global" and r.id not in already_glob and r.confidence >= 0.45
        ]
        grounded_toks = set(fresh_tokens) | (
            set() if suppress_carry_this_turn else {ln.strip().lower() for ln in carried_ctx.splitlines() if ln.strip()}
        )
        recalled = refine_recall_with_reranker(
            config_dir=store.db_path.parent,
            salient_text=salient_user_text,
            intent_text=intent_user_text,
            b0_items=b0_merged,
            project_rules_pool=proj_pool,
            global_rules_pool=glob_pool,
            grounded_tokens=grounded_toks,
            has_prior_context=bool(prior_ctx.strip() or novel_asst_tokens),
            suppress_carry=suppress_carry_this_turn,
            top_k=DEFAULT_TOP_K,
            scorer_override=scorer_override,
        )
    else:
        recalled = b0_merged[:DEFAULT_TOP_K]
    proj_ids = {it.instinct.id for it in recalled if it.instinct.scope.lower().startswith("project:")}

    ctx_to_save = list(dict.fromkeys(user_tokens + novel_asst_tokens))
    if conv_id and (ctx_to_save or new_step > last_step):
        store.update_session_context(conv_id, ctx_to_save, last_assistant_step=new_step)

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

    # L3 Global Domain overflow pointer: only emit when this turn actually recalled at least 1 rule
    # (prevents spurious [INSTINCT BRIEF] on benign queries like 'PowerShell看最大的10个文件').
    if fresh_tokens and recalled:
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
                store.record_pending_lesson(conv_id, "user_correction", _redact_secrets(re.sub(r"\s+", " ", intent_user_text).strip())[:160])
            scope_hint = f"--project {proj_slug}" if proj_slug else "--scope global"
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
    if recalled and recall_budget > 100:
        header = "[INSTINCT RECALL — Prior evidence (verify current state before acting):]"
        lines.append(header)
        total_len = len(header)
        ordered = sorted(
            recalled,
            key=lambda it: (
                it.score,
                1 if (it.instinct.hard_guard and it.instinct.guard_regex.strip() and it.instinct.confidence >= 0.85) else 0,
            ),
            reverse=True,
        )
        n_items = len(ordered)
        for idx, item in enumerate(ordered):
            inst = item.instinct
            guard_tag = " [HARD-GUARD]" if (inst.hard_guard and inst.guard_regex.strip() and inst.confidence >= 0.85) else ""
            prefix = f"- ({inst.id}, conf={inst.confidence:.2f}{guard_tag}) "
            remaining = recall_budget - total_len - 1
            if remaining <= len(prefix) + 24:
                break
            # Compact long actions gracefully instead of silently dropping Rank #1 matches
            slots_left = max(1, n_items - idx)
            slot_cap = remaining if slots_left == 1 else max(220, remaining // slots_left)
            slot_cap = min(remaining, slot_cap)
            action_text = inst.action
            if len(prefix) + len(action_text) > slot_cap:
                avail = slot_cap - len(prefix) - 1
                action_text = action_text[:avail].rstrip(" ,;:") + "…"
            entry = prefix + action_text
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
    cwd = str(payload.get("cwd") or "")
    active_scopes = {f"project:{s}" for s in _detect_project_slugs(ws_paths, cwd)}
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
        if not _is_rework_exempt_path(file_path):
            edits = store.record_file_touch(conv_id, file_path)
            if edits >= SAME_TURN_REWORK_THRESHOLD and conv_id:
                store.record_pending_lesson(
                    conv_id,
                    "same_file_rework",
                    f"Modified {Path(file_path).name} {edits}x in this turn",
                )
        if tool_name == "write_file" and conv_id and _is_readme_gate_target(file_path):
            parent_dir = Path(file_path).parent
            if not _has_nearby_readme(parent_dir) and not store.check_unresolved_lesson(conv_id):
                store.record_pending_lesson(conv_id, "missing_readme", str(parent_dir))
        return {}

    if not error:
        return {}

    ws_paths = _extract_workspace_paths(payload)
    cwd = str(payload.get("cwd") or "")
    projects = _detect_project_slugs(ws_paths, cwd)
    scope = f"project:{projects[0]}" if projects else "global"

    norm_err = _normalize_error_sig(error)
    raw_snippet = file_path or body[:120].replace("\n", " ")
    safe_snippet = _redact_secrets(raw_snippet)
    safe_error = _redact_secrets(error[:220])
    store.record_observation(
        conversation_id=conv_id,
        scope=scope,
        tool_name=tool_name,
        error_sig=norm_err,
        summary=f"{tool_name}({safe_snippet}) -> {safe_error}",
    )
    if (
        tool_name == "run_command"
        and conv_id
        and "instinct_cli.py" not in body
        and not _is_noise_error_sig(norm_err)
        and not is_readonly_command(body)
    ):
        store.record_pending_lesson(conv_id, "run_command_error", f"{safe_snippet} -> {_redact_secrets(error[:160])}")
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
    cwd = str(payload.get("cwd") or "")
    active_scopes = {f"project:{s}" for s in _detect_project_slugs(ws_paths, cwd)}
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
            f"(\"{pending['snippet']}\"). Only save if this is a genuinely reusable pitfall across future sessions; "
            "skipping one-off/routine edits via `ack` is normal and encouraged:\n"
            "1. Reusable root-cause lesson -> "
            f"`{_cli_invocation()} add {scope_hint} ...` (or `reinforce`), OR\n"
            "2. One-off / routine work -> log a short reason via "
            f'`{_cli_invocation()} ack --conv "{conv_id}" --reason "..."`.'
        ),
    }
