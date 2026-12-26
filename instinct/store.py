"""SQLite + FTS5 storage backend for the Antigravity Native Instinct Engine.

Design invariants:
- Pure Python stdlib (zero third-party deps, fast startup <30ms).
- WAL mode + busy_timeout for safe concurrent access across subagents/hooks.
- Bounded recall (Top-K) + per-conversation deduplication -> O(1) context overhead.
- Ring-buffer observations table (capped at MAX_OBSERVATIONS) -> O(1) disk overhead.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


def resolve_default_db_path() -> Path:
    """Resolve persistent SQLite DB path shared by hooks and CLI across OSes."""
    env_override = os.environ.get("INSTINCT_DB_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".gemini" / "config" / "instinct" / "instincts.db"


DEFAULT_DB_PATH = resolve_default_db_path()
MAX_OBSERVATIONS = 500
SESSION_RETENTION_SECONDS = 7 * 86400
DECAY_HALF_LIFE_DAYS = 90.0
MIN_CONFIDENCE = 0.1
MAX_CONFIDENCE = 1.0

# Tier-1 generic/symptom triggers (weight 0.3; bare numbers 0.2).
# Never fire a domain-specific global rule on their own.
GENERIC_WEAK_TRIGGERS = frozenset(
    {
        # Generic English dev/UI/OS/log words
        "setup", "install", "installer", "build", "debug", "error", "check",
        "test", "tests", "pytest", "script", "edit", "read", "write", "file", "files",
        "code", "path", "paths", "config", "local", "server", "client",
        "model", "models", "prompt", "memory", "plan", "task", "general",
        "workflow", "engineering", "update", "restart", "upgrade",
        "start", "stop", "stopped", "status", "init", "main", "default",
        "global", "project", "ops", "api", "backend", "frontend",
        "architecture", "game", "gpu", "button", "select", "dropdown",
        "filter", "region", "options", "descriptions", "description",
        "overflow", "overlay", "manifest", "launcher", "callback", "target",
        "import", "plugins", "plugin", "prefix", "duplicate", "override",
        "rename", "fixed", "static", "hardcoded", "edge", "overview",
        "fallback", "disappear", "vanish", "unreachable", "drawer", "closest",
        "cache", "timeout", "hang", "deadlock", "fork", "idle", "silent",
        "audio", "font", "alpha", "binary", "compact", "tail", "download",
        "downloader", "windows", "linux", "python", "bash", "ssh", "bat",
        "e2e", "cors", "forbidden", "tunnel", "dashboard", "contrast",
        "review", "refactor", "commit", "pr", "contract", "permissionerror",
        "context canceled", "slow page", "clear field", "missing properties",
        "straight line", "line-by-line", "short flag", "long flag",
        "git clone", "svg", "flex", "contour", "bloat", "hooks", "hook",
        "rule", "rules", "skill", "skills", "session", "json", "yaml", "toml",
        "text", "line", "output", "input", "csv", "log", "logs", "port",
        "host", "network", "request", "response", "data", "table", "list",
        "form", "modal", "page", "view", "component", "style", "layout",
        "color", "theme", "size", "width", "height", "margin", "padding",
        "border", "icon", "image", "video", "sound", "click", "hover",
        "focus", "scroll", "drag", "resize", "search", "sort", "state",
        "props", "event", "handler", "async", "sync", "thread", "process",
        "worker", "queue", "lock", "mutex", "crash", "exception", "warning",
        "info", "trace", "stack", "dump", "patch", "diff", "merge", "branch",
        "push", "pull", "clone", "tag", "release", "version", "package",
        "module", "library", "dependency", "env", "var", "arg", "args",
        "flag", "flags", "option", "setting", "settings", "param", "params",
        "value", "key", "index", "id", "name", "type", "class", "object",
        "method", "function", "return", "null", "none", "empty", "nil",
        "zero", "true", "false", "remote", "safety", "batch", "testing",
        "tooling", "mounts", "porting", "imaging", "auth", "geometry", "pruned",
        # Generic Chinese verbs/nouns/symptom words
        "迁移", "重建", "报错", "脚本", "启动", "启动脚本", "卡住", "无输出",
        "安装", "安装脚本", "安装目录", "构建", "优化", "重装", "修改", "排查",
        "审查", "实现", "多文件", "读代码", "修bug", "重构", "提交", "测试脚本",
        "临时文件", "重启", "部署", "运维", "挂载", "软链",
        "磁盘满", "爆盘", "乱码", "换行", "漏翻", "未翻译", "没有声音",
        "看不到日志", "加载慢", "硬编码", "静态", "新接入", "超出框",
        "溢出", "越界", "对比度", "隧道", "公网", "反向代理", "下载脚本",
        "模型下载", "断点续传", "权重", "远程拉取", "模型链接", "待定", "云上",
        "歧义", "去重", "断连", "同步中", "未送达",
        "编译卡住", "虚拟环境", "内存溢出", "记事本", "定期", "教训", "踩坑",
        "犯错", "沉淀", "记忆", "膨胀", "截断", "锁", "崩溃", "问题", "错误",
        "异常", "修复", "失败", "超时", "日志", "配置", "环境", "路径", "目录",
        "文件", "服务", "接口", "更新", "删除", "新增", "查询", "检查", "测试",
        "验证", "运行", "执行", "下载", "上传", "同步", "备份", "恢复", "清理",
        "打包", "发布", "权限", "密码", "登录", "连接", "断开", "插件", "模块",
        "依赖", "版本", "升级", "降级", "兼容", "冲突", "性能", "慢", "卡",
        "崩", "挂", "卡死", "撤回", "按钮", "单引号", "双引号", "引号", "看日志",
        "控制台", "裁切", "后台服务", "注册服务", "开机自启", "中文乱码", "无声",
        "遮罩", "换行符", "不换行", "颜色改不了", "二进制", "偏移量",
        # Additional generic technical words that must never form standalone anchors
        "service", "runtime", "detail", "side", "inline", "interface", "missing",
        "atomic", "swap", "link", "primary", "google", "drive", "typescript",
        "javascript", "browser", "window", "screen", "console", "socket",
        "packet", "buffer", "header", "footer", "panel", "dialog", "widget",
        "render", "shader", "canvas", "vector", "matrix", "cursor", "stream",
        "subprocess", "stdout", "stderr", "proxy", "iframe", "wire", "format",
        "decode", "decoder", "encode", "encoder", "node", "nodes",
    }
)

# Tier-2 broad ecosystem/context nouns (weight 0.65).
# Cannot fire a global rule alone (0.65 < 1.0) or with a bare HTTP number (0.65 + 0.2 = 0.85 < 1.0),
# but fires cleanly with another Tier-2 noun (1.30), a Tier-1 symptom (1.00), or a Tier-3 anchor (1.85).
ECOSYSTEM_CONTEXT_TRIGGERS = frozenset(
    {
        "colab", "comfyui", "powershell", "venv", "numpy", "gbk", "cp936", "base64", "ones",
        "wolf", "h3", "l4", "transformers", "kafka", "systemd", "dockerfile",
        "makefile", "vitest", "tsc", "asyncio", "websocket", "umount",
        "0xc0000005", "playwright", "screenshot", "qwen", "a100", "cuda",
        "arco", "android", "安卓", "unity", "gameobject", "minimax", "mm2", "gmod",
        "huggingface", "nfs", "symlink", "dark mode", "暗色模式", "拓扑",
        "大区", "生产", "发版", "deploy", "先不用", "等确定", "git diff",
        "subagent", "docker", "tokenizer", "pip cache", "fast_disk=false",
        "keep_model_loaded", "heartbeats", "compositing", "vectorize",
        "bezier", "polyline", "ragdoll", "bodygroup", "vtex", "vta",
        "f32le", "int8", "fp8", "bf16", "5090", "blackwell", "27b",
        "sm_80", "sm_120", "nvfp4", "ptx", "jit", "tpu", "v6e", "gguf",
        "subprocess.run", "subprocess.popen",
    }
)

# Failure-symptom sub-tier (weight 0.55): CANNOT fire solo (0.55 < 1.0),
# but pairs with a carried L1 Tier-2 ecosystem (0.45 + 0.55 = 1.00) so terse
# "you said it's done, I checked and hit symptom X" follow-ups recall accurately,
# while ordinary generic words (linux, windows, script, audio, button = 0.35) do NOT.
SYMPTOM_TRIGGERS = frozenset(
    {
        "没有声音", "无声", "silent", "卡死", "卡住", "加载慢", "看不到日志",
        "换行符", "crlf", "未送达", "单引号", "双引号", "不换行", "溢出", "越界",
        "漏翻", "未翻译", "中文乱码", "乱码", "裁切", "爆盘", "磁盘满", "断连",
        "连线消失", "编译卡住", "内存溢出", "hang", "deadlock", "mojibake",
        "左宽右窄", "超出框", "无输出", "颜色改不了",
    }
)

_BARE_NUMERIC_TRIGGER_RE = re.compile(r"^\d+(?:\.\d+)?[a-z%]?$")

NOISE_ERROR_SIG_RE = re.compile(
    r"(?:^context canceled$|^context deadline exceeded$"
    r"|target content not found in the file"
    r"|no edits were applied"
    r"|^file does not exist$"
    r"|invalid line range:"
    r"|invalid byteoffset"
    r"|cannot read binary file"
    r"|the system cannot find the file specified"
    r"|no such file or directory$)",
    re.IGNORECASE,
)

_FTS_STOPWORDS = frozenset(
    {
        "this", "that", "with", "from", "have", "been", "were", "will", "would",
        "could", "should", "what", "when", "where", "which", "there", "their",
        "about", "into", "over", "after", "before", "between", "under", "again",
        "only", "also", "just", "more", "most", "some", "other", "than", "then",
        "http", "https", "localhost", "java", "lang", "util", "org", "com", "net",
        "line", "info", "warn", "error", "debug", "trace", "true", "false", "null",
        "none", "version", "manifest", "nosignature", "done", "file", "files",
        "name", "type", "node", "nodes", "data", "time", "date", "user", "users",
        "system", "windows", "linux", "amd64", "win32", "python", "build", "test",
        "tests", "main", "start", "stop", "running", "failed", "exit", "code",
        "xml", "html", "css", "sql", "tsx", "jsx", "src", "app", "api", "hub",
        "order", "orders", "item", "items", "row", "rows", "col", "cols",
        "list", "dict", "map", "set", "get", "add", "new", "old", "all", "one",
        "two", "use", "try", "fix", "end", "top", "key", "val", "url", "uri",
        "req", "res", "msg", "cmd", "out", "err", "run", "pkg", "mod", "lib",
        "bin", "doc", "docs", "spec", "mock", "stub", "card", "tab", "box",
        "btn", "img", "txt", "fmt", "cfg", "opt", "opts", "ctx", "job", "jobs",
        "page", "view", "form", "bar", "nav", "cell", "passed", "collected",
        "stream", "subprocess", "stdout", "stderr", "proxy", "iframe", "wire",
        "format", "decode", "decoder", "encode", "encoder", "service", "runtime",
        "detail", "side", "inline", "interface", "missing", "atomic", "swap",
        "link", "primary", "google", "drive", "typescript", "javascript",
        "browser", "window", "screen", "console", "socket", "packet", "buffer",
        "header", "footer", "panel", "dialog", "widget", "render", "shader",
        "canvas", "vector", "matrix", "cursor", "custom", "local", "remote",
        "static", "assets", "nginx", "tcp", "udp", "grpc", "cli", "tool",
    }
)

_FTS_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{2,31}")
_FTS_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


@dataclass(frozen=True)
class Instinct:
    id: str
    scope: str  # "global" or "project:<slug>"
    domain: str
    triggers: str  # comma-separated bilingual triggers (keywords / phrases)
    path_triggers: str  # comma-separated workspace/path substrings
    action: str  # concise imperative behavior (1-2 sentences)
    confidence: float
    hard_guard: bool
    guard_tools: str  # comma-separated tool names e.g. "write_file,edit_file,run_command"
    guard_ext: str  # comma-separated file extensions e.g. ".sh,.ps1,.py" or "*"
    guard_regex: str  # regex that detects a violation in code/command
    guard_allow_regex: str  # optional escape-hatch regex (e.g. explicit opt-in branch)
    evidence: str
    hits: int
    last_triggered: float
    created_at: float
    updated_at: float
    archived: bool


@dataclass(frozen=True)
class ScoredInstinct:
    instinct: Instinct
    score: float
    matched_triggers: Tuple[str, ...]


def _clamp_confidence(value: float) -> float:
    return round(max(MIN_CONFIDENCE, min(MAX_CONFIDENCE, float(value))), 3)


def _split_csv(raw: str) -> Tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _is_ascii_word(token: str) -> bool:
    return all(ord(ch) < 128 for ch in token) and bool(re.fullmatch(r"[A-Za-z0-9_.-]+", token))


def _trigger_tier(trigger: str) -> int:
    """Classify trigger specificity: 1=weak/generic, 2=broad ecosystem noun, 3=unique problem anchor."""
    raw = trigger.strip()
    trig = raw.lower()
    if not trig:
        return 1
    if trig.startswith("re:"):
        return 3
    if trig in GENERIC_WEAK_TRIGGERS or _BARE_NUMERIC_TRIGGER_RE.fullmatch(trig):
        return 1
    if trig in ECOSYSTEM_CONTEXT_TRIGGERS:
        return 2
    # Multi-word ASCII phrase composed ENTIRELY of generic weak words (e.g. 'local runtime',
    # 'inline script', 'link color', 'atomic swap', 'missing node', 'wire format') cannot act
    # as a standalone domain anchor -> classify as Tier-1 (needs real domain/ecosystem grounding).
    if trig.isascii() and " " in trig:
        words = [w for w in re.split(r"[\s_-]+", trig) if w]
        if len(words) >= 2 and all(w in GENERIC_WEAK_TRIGGERS or _BARE_NUMERIC_TRIGGER_RE.fullmatch(w) for w in words):
            return 1
    return 3


def _is_generic_trigger(trigger: str) -> bool:
    return _trigger_tier(trigger) == 1


def _is_noise_error_sig(error_sig: str) -> bool:
    return bool(error_sig and NOISE_ERROR_SIG_RE.search(error_sig.strip()))


def _trigger_matches(text_lower: str, trigger: str, *, is_path: bool = False) -> bool:
    raw = trigger.strip()
    if not raw:
        return False
    if raw[:3].lower() == "re:":
        try:
            # Preserve original regex case so \S, \D, \W, \B escapes stay intact
            return re.search(raw[3:], text_lower, re.IGNORECASE) is not None
        except re.error:
            return False

    trig = raw.lower()
    hay = text_lower.replace("\\", "/") if is_path else text_lower
    if is_path:
        trig = trig.replace("\\", "/")
        if "*" in trig:
            glob_pat = re.escape(trig).replace(r"\*", r"[^/\s]*")
            return re.search(glob_pat, hay) is not None

    left = "(?<![a-z0-9])" if trig[0].isascii() and trig[0].isalnum() else ""
    if trig[-1].isascii() and trig[-1].isalpha():
        right = "(?![a-z])"
    elif trig[-1].isascii() and trig[-1].isdigit():
        right = "(?![a-z0-9])"
    else:
        right = ""

    # Separator flexibility for multi-part ASCII identifiers/phrases (e.g. arco-descriptions <-> Arco Descriptions,
    # chat_template <-> chat template, llama.cpp <-> llama-cpp, satisfying_buttons <-> Satisfying Buttons).
    is_compound_ascii = (
        not is_path
        and trig.isascii()
        and not trig.startswith(("/", ".", "-", "%", "<"))
        and "://" not in trig
        and bool(re.search(r"[a-z0-9][-_. ][a-z0-9]", trig))
        and not re.search(r"\.(?:py|sh|ps1|bat|go|ts|tsx|js|json|yaml|yml|md|ini|dat|env|xml|css|cn|com|io)$", trig)
    )
    if is_compound_ascii:
        parts = [p for p in re.split(r"[-_.\s]+", trig) if p]
        if len(parts) >= 2:
            esc_parts = [re.escape(p) for p in parts]
            body = r"[-_.\s]+".join(esc_parts)
            if parts[-1].isalpha() and len(parts[-1]) >= 4:
                body += "s?"
            if re.search(f"{left}{body}{right}", hay) is not None:
                return True
            # Co-occurrence match ONLY for hyphen/underscore code identifiers (e.g. 'arco-select',
            # 'arco-descriptions', 'chat_template', 'satisfying_buttons') — NEVER split ordinary
            # space-separated English phrases like 'windows service', 'local runtime', 'atomic swap'.
            if (
                ("-" in trig or "_" in trig)
                and len(parts) == 2
                and all(len(p) >= 4 and p.isalnum() for p in parts)
                and any(_trigger_tier(p) >= 2 for p in parts)
                and all(_trigger_matches(hay, p) for p in parts)
            ):
                return True
            return False

    # Single pure-ASCII alpha word >=5 chars: allow optional plural 's'
    if (
        not is_path
        and trig.isascii()
        and trig.isalpha()
        and len(trig) >= 5
    ):
        stem = trig[:-1] if (len(trig) >= 6 and trig.endswith("s") and not trig.endswith(("ss", "us", "is"))) else trig
        return re.search(f"{left}{re.escape(stem)}s?{right}", hay) is not None

    if left or right:
        pattern = f"{left}{re.escape(trig)}{right}"
        return re.search(pattern, hay) is not None
    return trig in hay


def _extract_distinctive_query_tokens(text_lower: str) -> List[str]:
    """Extract distinctive non-weak ASCII tokens from query text for FTS5 rescue & sibling disambiguation."""
    out: List[str] = []
    seen = set()
    for m in _FTS_ASCII_TOKEN_RE.finditer(text_lower):
        raw = m.group(0).strip("._-")
        if not raw or len(raw) < 3:
            continue
        # Emit compound token, its sub-parts, and version-stripped base (e.g. unity5 -> unity, qwen3 -> qwen)
        candidates = [raw]
        if re.search(r"[-_.]", raw):
            candidates.extend(p for p in re.split(r"[-_.]+", raw) if len(p) >= 3)
        if re.fullmatch(r"[a-z]{4,}[1-9]", raw):
            candidates.append(raw[:-1])
        for tok in candidates:
            if (
                tok in seen
                or tok in _FTS_STOPWORDS
                or tok in GENERIC_WEAK_TRIGGERS
                or _BARE_NUMERIC_TRIGGER_RE.fullmatch(tok)
            ):
                continue
            seen.add(tok)
            out.append(tok)
            if len(out) >= 24:
                return out
    return out


def _fts_rescue_candidates(
    conn: sqlite3.Connection,
    query_tokens: Sequence[str],
    min_confidence: float,
    already_injected: set,
) -> Dict[str, Tuple[Instinct, List[str]]]:
    """Use the SQLite FTS5 index to find rules matching >=2 distinctive query tokens."""
    if len(query_tokens) < 2:
        return {}
    # Quote each token safely for FTS5 OR matching
    fts_terms = []
    for tok in query_tokens[:16]:
        clean = re.sub(r'[^a-z0-9_]', '', tok)
        if len(clean) >= 3:
            fts_terms.append(f'"{clean}"')
    if len(fts_terms) < 2:
        return {}
    fts_query = " OR ".join(fts_terms)
    try:
        rows = conn.execute(
            """
            SELECT i.*
            FROM instincts_fts f
            JOIN instincts i ON i.rowid = f.rowid
            WHERE instincts_fts MATCH ?
              AND i.archived = 0
              AND i.confidence >= ?
            ORDER BY bm25(instincts_fts)
            LIMIT 25
            """,
            (fts_query, min_confidence),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}

    hits_map: Dict[str, Tuple[Instinct, List[str]]] = {}
    for r in rows:
        inst = _row_to_instinct(r)
        if inst.id in already_injected:
            continue
        doc_text = f"{inst.id} {inst.domain} {inst.triggers} {inst.action}".lower()
        # Deduplicate plural stems (e.g. 'order' + 'orders' count as 1 token, not 2)
        matched_toks: List[str] = []
        seen_stems = set()
        for tok in query_tokens:
            if not _trigger_matches(doc_text, tok):
                continue
            stem = tok[:-1] if (len(tok) >= 5 and tok.endswith("s") and not tok.endswith(("ss", "us", "is"))) else tok
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            matched_toks.append(tok)
        if len(matched_toks) >= 2:
            hits_map[inst.id] = (inst, matched_toks)
    return hits_map


def _recency_multiplier(last_triggered: float, created_at: float, now: float) -> float:
    ref = last_triggered if last_triggered > 0 else created_at
    age_days = max(0.0, (now - ref) / 86400.0)
    return 0.7 + 0.3 * math.exp(-age_days / DECAY_HALF_LIFE_DAYS)


def _row_to_instinct(row: sqlite3.Row) -> Instinct:
    return Instinct(
        id=row["id"],
        scope=row["scope"],
        domain=row["domain"],
        triggers=row["triggers"],
        path_triggers=row["path_triggers"],
        action=row["action"],
        confidence=float(row["confidence"]),
        hard_guard=bool(row["hard_guard"]),
        guard_tools=row["guard_tools"],
        guard_ext=row["guard_ext"],
        guard_regex=row["guard_regex"],
        guard_allow_regex=row["guard_allow_regex"],
        evidence=row["evidence"],
        hits=int(row["hits"]),
        last_triggered=float(row["last_triggered"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        archived=bool(row["archived"]),
    )


class InstinctStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=1000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS instincts (
                    id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL DEFAULT 'global',
                    domain TEXT NOT NULL DEFAULT 'general',
                    triggers TEXT NOT NULL DEFAULT '',
                    path_triggers TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.7,
                    hard_guard INTEGER NOT NULL DEFAULT 0,
                    guard_tools TEXT NOT NULL DEFAULT '',
                    guard_ext TEXT NOT NULL DEFAULT '',
                    guard_regex TEXT NOT NULL DEFAULT '',
                    guard_allow_regex TEXT NOT NULL DEFAULT '',
                    evidence TEXT NOT NULL DEFAULT '',
                    hits INTEGER NOT NULL DEFAULT 0,
                    last_triggered REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS instincts_fts USING fts5(
                    id UNINDEXED,
                    domain,
                    triggers,
                    action,
                    content='instincts',
                    content_rowid='rowid'
                );

                CREATE TRIGGER IF NOT EXISTS instincts_ai AFTER INSERT ON instincts BEGIN
                    INSERT INTO instincts_fts(rowid, id, domain, triggers, action)
                    VALUES (new.rowid, new.id, new.domain, new.triggers, new.action);
                END;

                CREATE TRIGGER IF NOT EXISTS instincts_ad AFTER DELETE ON instincts BEGIN
                    INSERT INTO instincts_fts(instincts_fts, rowid, id, domain, triggers, action)
                    VALUES ('delete', old.rowid, old.id, old.domain, old.triggers, old.action);
                END;

                CREATE TRIGGER IF NOT EXISTS instincts_au AFTER UPDATE ON instincts BEGIN
                    INSERT INTO instincts_fts(instincts_fts, rowid, id, domain, triggers, action)
                    VALUES ('delete', old.rowid, old.id, old.domain, old.triggers, old.action);
                    INSERT INTO instincts_fts(rowid, id, domain, triggers, action)
                    VALUES (new.rowid, new.id, new.domain, new.triggers, new.action);
                END;

                CREATE TABLE IF NOT EXISTS session_injections (
                    conversation_id TEXT NOT NULL,
                    instinct_id TEXT NOT NULL,
                    injected_at REAL NOT NULL,
                    PRIMARY KEY (conversation_id, instinct_id)
                );

                CREATE TABLE IF NOT EXISTS guard_events (
                    conversation_id TEXT NOT NULL,
                    instinct_id TEXT NOT NULL,
                    block_count INTEGER NOT NULL DEFAULT 0,
                    last_blocked_at REAL NOT NULL,
                    PRIMARY KEY (conversation_id, instinct_id)
                );

                CREATE TABLE IF NOT EXISTS observations (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    conversation_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    error_sig TEXT NOT NULL,
                    summary TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_lessons (
                    conversation_id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    signal_source TEXT NOT NULL,
                    snippet TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lesson_acks (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    conversation_id TEXT NOT NULL,
                    snippet TEXT NOT NULL,
                    reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_touched_files (
                    conversation_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    edit_count INTEGER NOT NULL DEFAULT 1,
                    last_ts REAL NOT NULL,
                    PRIMARY KEY (conversation_id, file_path)
                );

                CREATE TABLE IF NOT EXISTS session_reads (
                    conversation_id TEXT NOT NULL,
                    target TEXT NOT NULL,
                    ts REAL NOT NULL,
                    PRIMARY KEY (conversation_id, target)
                );

                CREATE TABLE IF NOT EXISTS session_context (
                    conversation_id TEXT PRIMARY KEY,
                    context_text TEXT NOT NULL DEFAULT '',
                    last_assistant_step INTEGER NOT NULL DEFAULT -1,
                    updated_at REAL NOT NULL
                );
                """
            )

    def upsert(
        self,
        *,
        instinct_id: str,
        action: str,
        triggers: str,
        scope: str = "global",
        domain: str = "general",
        path_triggers: str = "",
        confidence: float = 0.7,
        hard_guard: bool = False,
        guard_tools: str = "",
        guard_ext: str = "",
        guard_regex: str = "",
        guard_allow_regex: str = "",
        evidence: str = "",
        archived: bool = False,
    ) -> Instinct:
        now = time.time()
        conf = _clamp_confidence(confidence)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT hits, last_triggered, created_at FROM instincts WHERE id = ?",
                (instinct_id,),
            ).fetchone()
            hits = int(existing["hits"]) if existing else 0
            last_triggered = float(existing["last_triggered"]) if existing else 0.0
            created_at = float(existing["created_at"]) if existing else now

            conn.execute(
                """
                INSERT INTO instincts (
                    id, scope, domain, triggers, path_triggers, action,
                    confidence, hard_guard, guard_tools, guard_ext,
                    guard_regex, guard_allow_regex, evidence,
                    hits, last_triggered, created_at, updated_at, archived
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    scope = excluded.scope,
                    domain = excluded.domain,
                    triggers = excluded.triggers,
                    path_triggers = excluded.path_triggers,
                    action = excluded.action,
                    confidence = excluded.confidence,
                    hard_guard = excluded.hard_guard,
                    guard_tools = excluded.guard_tools,
                    guard_ext = excluded.guard_ext,
                    guard_regex = excluded.guard_regex,
                    guard_allow_regex = excluded.guard_allow_regex,
                    evidence = excluded.evidence,
                    updated_at = excluded.updated_at,
                    archived = excluded.archived
                """,
                (
                    instinct_id,
                    scope,
                    domain,
                    triggers,
                    path_triggers,
                    action,
                    conf,
                    1 if hard_guard else 0,
                    guard_tools,
                    guard_ext,
                    guard_regex,
                    guard_allow_regex,
                    evidence,
                    hits,
                    last_triggered,
                    created_at,
                    now,
                    1 if archived else 0,
                ),
            )
            row = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            return _row_to_instinct(row)

    def get(self, instinct_id: str) -> Optional[Instinct]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            return _row_to_instinct(row) if row else None

    def list_all(self, include_archived: bool = False) -> List[Instinct]:
        query = "SELECT * FROM instincts"
        if not include_archived:
            query += " WHERE archived = 0"
        query += " ORDER BY scope ASC, confidence DESC, hits DESC, id ASC"
        with self._connect() as conn:
            return [_row_to_instinct(r) for r in conn.execute(query).fetchall()]

    def adjust_confidence(self, instinct_id: str, delta: float, note: str = "") -> Optional[Instinct]:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            if not row:
                return None
            new_conf = _clamp_confidence(float(row["confidence"]) + delta)
            new_evidence = row["evidence"]
            if note:
                sep = " | " if new_evidence else ""
                new_evidence = f"{new_evidence}{sep}{note}"[-1000:]
            conn.execute(
                "UPDATE instincts SET confidence = ?, evidence = ?, updated_at = ? WHERE id = ?",
                (new_conf, new_evidence, now, instinct_id),
            )
            updated = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            return _row_to_instinct(updated)

    def set_archived(self, instinct_id: str, archived: bool) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE instincts SET archived = ?, updated_at = ? WHERE id = ?",
                (1 if archived else 0, time.time(), instinct_id),
            )
            return cur.rowcount > 0

    def delete(self, instinct_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM instincts WHERE id = ?", (instinct_id,))
            conn.execute("DELETE FROM session_injections WHERE instinct_id = ?", (instinct_id,))
            conn.execute("DELETE FROM guard_events WHERE instinct_id = ?", (instinct_id,))
            return cur.rowcount > 0

    def recall(
        self,
        *,
        user_text: str,
        session_context: str = "",
        workspace_paths: Sequence[str] = (),
        active_projects: Sequence[str] = (),
        conversation_id: str = "",
        top_k: int = 3,
        min_confidence: float = 0.4,
        mark_injected: bool = True,
    ) -> List[ScoredInstinct]:
        now = time.time()
        text_lower = (user_text or "").lower()
        ctx_lower = (session_context or "").lower()
        paths_lower = " ".join(workspace_paths).replace("\\", "/").lower()
        active_scopes = {f"project:{slug.lower()}" for slug in active_projects if slug}
        query_tokens = _extract_distinctive_query_tokens(text_lower)

        with self._connect() as conn:
            already_injected = set()
            if conversation_id:
                rows = conn.execute(
                    "SELECT instinct_id FROM session_injections WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchall()
                already_injected = {r["instinct_id"] for r in rows}

            candidates = [
                _row_to_instinct(r)
                for r in conn.execute(
                    "SELECT * FROM instincts WHERE archived = 0 AND confidence >= ?",
                    (min_confidence,),
                ).fetchall()
            ]
            fts_map = _fts_rescue_candidates(conn, query_tokens, min_confidence, already_injected)

            scored: List[ScoredInstinct] = []
            for inst in candidates:
                if inst.id in already_injected:
                    continue

                # Project-scoped instincts only fire when in matching project OR explicitly named
                scope_lower = inst.scope.lower()
                in_matching_project = scope_lower in active_scopes
                project_slug = scope_lower.split(":", 1)[1] if scope_lower.startswith("project:") else ""
                if scope_lower.startswith("project:") and not in_matching_project:
                    if not _trigger_matches(text_lower, project_slug) and not _trigger_matches(paths_lower, project_slug, is_path=True):
                        continue

                all_trigs = _split_csv(inst.triggers)
                has_non_weak_defs = any(_trigger_tier(t) >= 2 for t in all_trigs)

                fresh_t3: List[str] = []
                fresh_t2: List[str] = []
                fresh_t1: List[str] = []
                carried_t3: List[str] = []
                carried_t2: List[str] = []
                carried_t1: List[str] = []
                for trig in all_trigs:
                    tier = _trigger_tier(trig)
                    if _trigger_matches(text_lower, trig):
                        if tier == 3:
                            fresh_t3.append(trig)
                        elif tier == 2:
                            fresh_t2.append(trig)
                        else:
                            fresh_t1.append(trig)
                    elif ctx_lower and _trigger_matches(ctx_lower, trig):
                        if tier == 3:
                            carried_t3.append(f"ctx:{trig}")
                        elif tier == 2:
                            carried_t2.append(f"ctx:{trig}")
                        else:
                            carried_t1.append(f"ctx:{trig}")

                # Domain-level carried context grounding: if L1 session_context carries this rule's
                # ecosystem domain (e.g. ctx='kafka' for domain='kafka' whose triggers only name
                # internal topics like 'mm2-offset-syncs'), grant 1 carried Tier-2 credit.
                if ctx_lower and not carried_t3 and not carried_t2:
                    dom_clean = inst.domain.lower().strip()
                    if dom_clean and _trigger_tier(dom_clean) >= 2 and _trigger_matches(ctx_lower, dom_clean):
                        carried_t2.append(f"ctx_dom:{dom_clean}")

                # Match path_triggers against actual workspace paths; also allow explicit
                # file-glob path_triggers (e.g. '*.test.tsx', '*mm2*.go') to match filenames
                # mentioned in user text. Never match bare word path_triggers against prose.
                path_matched: List[str] = []
                has_glob_path_hit = False
                for ptrig in _split_csv(inst.path_triggers):
                    pt_clean = ptrig.strip().lower()
                    if pt_clean == project_slug:
                        continue
                    if paths_lower and _trigger_matches(paths_lower, ptrig, is_path=True):
                        path_matched.append(f"path:{ptrig}")
                        if "*" in pt_clean:
                            has_glob_path_hit = True
                    elif "*" in pt_clean and _trigger_matches(text_lower, ptrig, is_path=True):
                        path_matched.append(f"path:{ptrig}")
                        has_glob_path_hit = True

                fresh_all = fresh_t3 + fresh_t2 + fresh_t1
                fts_entry = fts_map.get(inst.id)
                fts_toks = fts_entry[1] if fts_entry else []

                # Compute weighted specificity score with symptom sub-tier:
                # - Concrete failure symptom (SYMPTOM_TRIGGERS): 0.55 (pairs with carried_t2=0.45 -> 1.00)
                # - Ordinary generic Tier-1 word: 0.35 (capped at 0.45 total when relying solely on carried_t2,
                #   so 0.45 + 0.45 = 0.90 < 1.0 prevents cross-turn leaks like ctx=powershell + 'Linux'/'script')
                # - Bare number (404/403/137): 0.20
                def _is_symptom(tok: str) -> bool:
                    return tok.strip().lower() in SYMPTOM_TRIGGERS

                def _t1_weight(tok: str) -> float:
                    tl = tok.strip().lower()
                    if tl in SYMPTOM_TRIGGERS:
                        return 0.55
                    if _BARE_NUMERIC_TRIGGER_RE.fullmatch(tl):
                        return 0.20
                    return 0.35

                fresh_symp_w = sum(0.55 for t in fresh_t1 if _is_symptom(t))
                fresh_gen_w = sum(_t1_weight(t) for t in fresh_t1 if not _is_symptom(t))
                # Cap non-symptom generic Tier-1 contribution when relying ONLY on carried L1 context
                if not fresh_t3 and not fresh_t2 and not fresh_symp_w and (carried_t2 or carried_t3):
                    fresh_gen_w = min(0.45, fresh_gen_w)
                fresh_t1_w = fresh_symp_w + fresh_gen_w
                carried_t1_w = sum(0.15 * _t1_weight(t.split(":", 1)[1]) for t in carried_t1)
                path_bonus = 0.75 if has_glob_path_hit else (0.35 if path_matched else 0.0)
                # Explicit file-glob path match (e.g. '*.test.tsx') corroborated by a trigger sub-token (e.g. 'fixture')
                glob_subtoken_hit = False
                if has_glob_path_hit and not fresh_all and query_tokens:
                    trig_blob = inst.triggers.lower()
                    if any(_trigger_matches(trig_blob, tok) for tok in query_tokens):
                        glob_subtoken_hit = True
                        fresh_t1_w += 0.35
                trigger_weight = (
                    1.20 * len(fresh_t3)
                    + 0.65 * len(fresh_t2)
                    + fresh_t1_w
                    + 0.70 * len(carried_t3)
                    + 0.45 * len(carried_t2)
                    + carried_t1_w
                    + path_bonus
                )

                # FTS5 secondary rescue: catches prose-sentence L2 triggers (e.g. Wails/Phobos)
                # and paraphrased multi-term queries whose terms appear in domain/triggers.
                # For L3 global rules, ONLY check domain + triggers (not generic words in id)
                # and require at least one Tier-3 trigger hit (not two broad Tier-2 nouns like kafka+mm2).
                fts_rescued = False
                if fts_toks:
                    if in_matching_project:
                        header_text = f"{inst.id} {inst.domain} {inst.triggers}".lower()
                        header_hits = [tok for tok in fts_toks if _trigger_matches(header_text, tok)]
                        if len(fts_toks) >= 2 and (len(header_hits) >= 1 or len(fts_toks) >= 3):
                            fts_rescued = True
                    else:
                        trig_dom_text = f"{inst.domain} {inst.triggers}".lower()
                        td_hits = [tok for tok in fts_toks if _trigger_matches(trig_dom_text, tok)]
                        if len(td_hits) >= 2:
                            dom_parts = [
                                p for p in re.split(r"[-_/]+", inst.domain.lower())
                                if len(p) >= 3 and _trigger_tier(p) >= 2
                            ]
                            has_dom_match = (not dom_parts) or any(
                                _trigger_matches(text_lower, dp) for dp in dom_parts
                            )
                            td_tiers = [_trigger_tier(tok) for tok in td_hits]
                            if has_dom_match and any(t == 3 for t in td_tiers):
                                fts_rescued = True

                # Gate: require at least one fresh hit (trigger, FTS rescue, or corroborated file-glob path)
                if not fresh_all and not fts_rescued and not glob_subtoken_hit:
                    continue

                if not fts_rescued:
                    if in_matching_project:
                        # Active L2 project DB: prevent single weak word OR single bare Tier-2 ecosystem
                        # noun (e.g. 'arco' alone with no symptom/cue) from firing prematurely.
                        if has_non_weak_defs:
                            bare_single_t2 = (
                                not fresh_t3 and len(fresh_t2) == 1 and not fresh_t1
                                and not carried_t3 and not carried_t2 and not path_matched
                            )
                            if bare_single_t2:
                                continue
                            if not (fresh_t3 or fresh_t2 or carried_t3 or carried_t2 or path_matched or len(fresh_t1) >= 2):
                                continue
                        elif len(fresh_t1) < 1:
                            continue
                    else:
                        # L3 global DB: require total specificity weight >= 1.0 AND domain grounding
                        if has_non_weak_defs:
                            has_grounding = bool(fresh_t3 or fresh_t2 or carried_t3 or carried_t2 or path_matched)
                            if not has_grounding or trigger_weight < 1.0:
                                continue
                        else:
                            # Pure-workflow rules (no Tier-2/3 triggers): require >=2 distinct fresh hits
                            if len(fresh_t1) < 2 and not path_matched:
                                continue

                # Sibling disambiguation bonus: count extra distinctive query tokens matching this rule's id/action
                disambig_bonus = 0.0
                if query_tokens:
                    rule_doc = f"{inst.id} {inst.domain} {inst.action}".lower()
                    extra_doc_hits = sum(
                        1 for tok in query_tokens
                        if _trigger_matches(rule_doc, tok)
                    )
                    disambig_bonus = min(0.75, 0.2 * extra_doc_hits)
                # Also reward Chinese distinctive phrase matches in action (e.g. 左宽右窄, 未送达, 没有声音, 谷歌云盘)
                for cjk_m in _FTS_CJK_SEQ_RE.finditer(text_lower):
                    seq = cjk_m.group(0)
                    if len(seq) >= 2 and seq not in GENERIC_WEAK_TRIGGERS and seq in inst.action.lower():
                        disambig_bonus = min(0.9, disambig_bonus + 0.15)

                fts_bonus = (0.45 * min(4, len(fts_toks))) if fts_rescued else 0.0
                hard_guard_bonus = (
                    0.25 if (inst.hard_guard and inst.guard_regex.strip() and inst.confidence >= 0.85) else 0.0
                )
                base_hits = trigger_weight + fts_bonus + disambig_bonus + hard_guard_bonus
                if in_matching_project:
                    base_hits *= 1.15
                if base_hits <= 0:
                    continue

                matched = fresh_t3 + fresh_t2 + fresh_t1 + carried_t3 + carried_t2 + carried_t1 + path_matched
                if fts_rescued:
                    matched.extend(f"fts:{t}" for t in fts_toks[:4])

                decay = _recency_multiplier(inst.last_triggered, inst.created_at, now)
                score = base_hits * inst.confidence * decay
                scored.append(ScoredInstinct(instinct=inst, score=score, matched_triggers=tuple(matched)))

            scored.sort(key=lambda s: (s.score, s.instinct.confidence, s.instinct.hits), reverse=True)
            selected = scored[:top_k]

            if mark_injected and selected:
                self._mark_injected_in_conn(conn, conversation_id, [item.instinct.id for item in selected], now)

            return selected

    def domain_catalog(self, scope_filter: str = "") -> List[dict]:
        """Aggregate active rules and hard-guards grouped by domain."""
        query = (
            "SELECT domain, COUNT(*) AS count, "
            "SUM(CASE WHEN hard_guard = 1 AND trim(guard_regex) != '' THEN 1 ELSE 0 END) AS hard_guards "
            "FROM instincts WHERE archived = 0"
        )
        params: List[Any] = []
        if scope_filter:
            query += " AND lower(scope) = ?"
            params.append(scope_filter.lower())
        query += " GROUP BY domain ORDER BY hard_guards DESC, count DESC, domain ASC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def query_by_topics(
        self,
        topics: Sequence[str],
        *,
        scope_filter: str = "",
        limit: int = 30,
    ) -> List[Instinct]:
        """Full-domain / multi-topic pull (no Top-3 cap) for proactive pre-flight briefs."""
        clean_topics = [t.strip().lower() for t in topics if t and t.strip()]
        if not clean_topics:
            return []
        query = "SELECT * FROM instincts WHERE archived = 0"
        params: List[Any] = []
        if scope_filter:
            query += " AND lower(scope) = ?"
            params.append(scope_filter.lower())
        with self._connect() as conn:
            candidates = [_row_to_instinct(r) for r in conn.execute(query, params).fetchall()]

        scored: List[Tuple[int, int, float, int, Instinct]] = []
        for inst in candidates:
            domain_lower = inst.domain.lower()
            id_lower = inst.id.lower()
            trigs = _split_csv(inst.triggers)
            ptrigs = _split_csv(inst.path_triggers)
            hits = 0
            for tok in clean_topics:
                if (
                    _trigger_matches(domain_lower, tok, is_path=True)
                    or _trigger_matches(id_lower, tok, is_path=True)
                    or any(
                        _trigger_matches(tok, t) or _trigger_matches(t.lower(), tok)
                        for t in trigs
                    )
                    or any(_trigger_matches(pt.lower(), tok, is_path=True) for pt in ptrigs)
                ):
                    hits += 1
            if hits > 0:
                scored.append((1 if inst.hard_guard else 0, hits, inst.confidence, inst.hits, inst))

        scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
        return [item[4] for item in scored[:limit]]

    def count_topic_matches(
        self,
        topics: Sequence[str],
        *,
        scope_filter: str = "",
    ) -> Tuple[int, int]:
        """Return (total_rules, hard_guard_count) matching any topic token."""
        matched = self.query_by_topics(topics, scope_filter=scope_filter, limit=500)
        return len(matched), sum(1 for i in matched if i.hard_guard)

    def _mark_injected_in_conn(
        self,
        conn: sqlite3.Connection,
        conversation_id: str,
        instinct_ids: Sequence[str],
        now: float,
    ) -> None:
        cutoff = now - SESSION_RETENTION_SECONDS
        conn.execute("DELETE FROM session_injections WHERE injected_at < ?", (cutoff,))
        for inst_id in instinct_ids:
            conn.execute(
                "UPDATE instincts SET hits = hits + 1, last_triggered = ? WHERE id = ?",
                (now, inst_id),
            )
            if conversation_id:
                conn.execute(
                    "INSERT OR REPLACE INTO session_injections (conversation_id, instinct_id, injected_at) VALUES (?, ?, ?)",
                    (conversation_id, inst_id, now),
                )

    def already_injected_ids(self, conversation_id: str) -> set:
        """Return set of instinct IDs already injected in `conversation_id`."""
        if not conversation_id:
            return set()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT instinct_id FROM session_injections WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
        return {str(r["instinct_id"]) for r in rows}

    def mark_injected(self, conversation_id: str, instinct_ids: Sequence[str]) -> None:
        """Record only instincts that actually fit into the injected prompt budget."""
        if not instinct_ids:
            return
        now = time.time()
        with self._connect() as conn:
            self._mark_injected_in_conn(conn, conversation_id, instinct_ids, now)

    def mark_session_flag(self, conversation_id: str, flag_key: str) -> bool:
        """Record a per-conversation one-shot flag; return True if newly set, False if already set."""
        if not conversation_id:
            return True
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_injections WHERE injected_at < ?",
                (now - SESSION_RETENTION_SECONDS,),
            )
            cur = conn.execute(
                "INSERT OR IGNORE INTO session_injections (conversation_id, instinct_id, injected_at) VALUES (?, ?, ?)",
                (conversation_id, flag_key, now),
            )
            return cur.rowcount > 0

    def clear_session_context(self, conversation_id: str, keep_assistant_step: Optional[int] = None) -> None:
        """Clear carried L1 topic tokens on explicit topic pivot ('换个话题') while preserving step cursor."""
        if not conversation_id:
            return
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_assistant_step FROM session_context WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            prev_step = int(row["last_assistant_step"]) if row else -1
            step_val = max(prev_step, int(keep_assistant_step)) if keep_assistant_step is not None else prev_step
            conn.execute(
                "INSERT OR REPLACE INTO session_context (conversation_id, context_text, last_assistant_step, updated_at) "
                "VALUES (?, '', ?, ?)",
                (conversation_id, step_val, now),
            )

    def get_session_context(self, conversation_id: str) -> Tuple[str, int]:
        """Return (accumulated_context_text, last_assistant_step) for a conversation."""
        if not conversation_id:
            return "", -1
        with self._connect() as conn:
            row = conn.execute(
                "SELECT context_text, last_assistant_step FROM session_context WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if not row:
                return "", -1
            return str(row["context_text"] or ""), int(row["last_assistant_step"])

    def update_session_context(
        self,
        conversation_id: str,
        chunks: Sequence[str],
        last_assistant_step: int = -1,
        max_chars: int = 2400,
    ) -> None:
        """Append unseen text snippets to bounded per-conversation recall context."""
        if not conversation_id:
            return
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_context WHERE updated_at < ?",
                (now - SESSION_RETENTION_SECONDS,),
            )
            row = conn.execute(
                "SELECT context_text, last_assistant_step FROM session_context WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            existing = str(row["context_text"]) if row else ""
            prev_step = int(row["last_assistant_step"]) if row else -1

            combined = existing
            existing_lines = {ln.strip() for ln in combined.splitlines() if ln.strip()}
            for chunk in chunks:
                clean = re.sub(r"\s+", " ", (chunk or "").strip())
                if not clean:
                    continue
                snippet = clean[:600]
                if snippet in existing_lines:
                    continue
                existing_lines.add(snippet)
                combined = f"{combined}\n{snippet}" if combined else snippet

            if len(combined) > max_chars:
                combined = combined[-max_chars:]
            new_step = max(prev_step, int(last_assistant_step))
            conn.execute(
                "INSERT OR REPLACE INTO session_context (conversation_id, context_text, last_assistant_step, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, combined, new_step, now),
            )

    def list_hard_guards(self, tool_name: str = "*", min_confidence: float = 0.85) -> List[Instinct]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM instincts WHERE archived = 0 AND hard_guard = 1 AND confidence >= ? AND guard_regex != ''",
                (min_confidence,),
            ).fetchall()
        matched: List[Instinct] = []
        for row in rows:
            inst = _row_to_instinct(row)
            tools = _split_csv(inst.guard_tools)
            if not tool_name or tool_name == "*" or not tools or "*" in tools or tool_name in tools:
                matched.append(inst)
        return matched

    def record_guard_block(self, conversation_id: str, instinct_id: str) -> int:
        """Increment and return how many times this guard has blocked in this conversation."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM guard_events WHERE last_blocked_at < ?",
                (now - SESSION_RETENTION_SECONDS,),
            )
            conn.execute(
                "UPDATE instincts SET hits = hits + 1, last_triggered = ? WHERE id = ?",
                (now, instinct_id),
            )
            if not conversation_id:
                return 1
            row = conn.execute(
                "SELECT block_count FROM guard_events WHERE conversation_id = ? AND instinct_id = ?",
                (conversation_id, instinct_id),
            ).fetchone()
            new_count = (int(row["block_count"]) + 1) if row else 1
            conn.execute(
                "INSERT OR REPLACE INTO guard_events (conversation_id, instinct_id, block_count, last_blocked_at) VALUES (?, ?, ?, ?)",
                (conversation_id, instinct_id, new_count, now),
            )
            return new_count

    def record_observation(
        self,
        *,
        conversation_id: str,
        scope: str,
        tool_name: str,
        error_sig: str,
        summary: str,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO observations (ts, conversation_id, scope, tool_name, error_sig, summary) VALUES (?, ?, ?, ?, ?, ?)",
                (now, conversation_id, scope, tool_name, error_sig[:200], summary[:400]),
            )
            # Ring buffer cap: keep only latest MAX_OBSERVATIONS rows
            conn.execute(
                """
                DELETE FROM observations
                WHERE seq NOT IN (
                    SELECT seq FROM observations ORDER BY seq DESC LIMIT ?
                )
                """,
                (MAX_OBSERVATIONS,),
            )

    def recent_observations(self, limit: int = 20) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, ts, conversation_id, scope, tool_name, error_sig, summary FROM observations ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def recurring_error_candidates(
        self,
        min_count: int = 2,
        *,
        exclude_noise: bool = True,
        max_age_seconds: Optional[float] = None,
    ) -> List[dict]:
        query = (
            "SELECT scope, tool_name, error_sig, COUNT(*) AS cnt, MAX(ts) AS last_ts, MAX(summary) AS sample "
            "FROM observations "
        )
        params: List[Any] = []
        if max_age_seconds is not None:
            query += "WHERE ts >= ? "
            params.append(time.time() - float(max_age_seconds))
        query += (
            "GROUP BY scope, tool_name, error_sig "
            "HAVING COUNT(*) >= ? "
            "ORDER BY cnt DESC, last_ts DESC "
            "LIMIT 30"
        )
        params.append(min_count)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out = [dict(r) for r in rows]
        if exclude_noise:
            out = [r for r in out if not _is_noise_error_sig(str(r.get("error_sig") or ""))]
        return out[:15]

    def prune_stale(self, max_age_days: int = 90, below_confidence: float = 0.45) -> int:
        cutoff = time.time() - max_age_days * 86400
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE instincts
                SET archived = 1, updated_at = ?
                WHERE archived = 0
                  AND confidence < ?
                  AND ((last_triggered > 0 AND last_triggered < ?) OR (last_triggered = 0 AND created_at < ?))
                """,
                (time.time(), below_confidence, cutoff, cutoff),
            )
            return cur.rowcount

    def reset_turn_file_touches(self, conversation_id: str) -> None:
        """Reset per-turn file edit counters at the start of a new user turn."""
        if not conversation_id:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_touched_files WHERE conversation_id = ?",
                (conversation_id,),
            )

    def record_file_touch(self, conversation_id: str, file_path: str) -> int:
        """Track how many times the same file is written/edited in one conversation.
        Returns updated edit_count (>=2 indicates rework/bugfix regardless of user phrasing)."""
        if not conversation_id or not file_path:
            return 1
        now = time.time()
        norm = file_path.replace("\\", "/").lower()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_touched_files WHERE last_ts < ?",
                (now - SESSION_RETENTION_SECONDS,),
            )
            row = conn.execute(
                "SELECT edit_count FROM session_touched_files WHERE conversation_id = ? AND file_path = ?",
                (conversation_id, norm),
            ).fetchone()
            new_count = (int(row["edit_count"]) + 1) if row else 1
            conn.execute(
                "INSERT OR REPLACE INTO session_touched_files (conversation_id, file_path, edit_count, last_ts) VALUES (?, ?, ?, ?)",
                (conversation_id, norm, new_count, now),
            )
            return new_count

    def record_pending_lesson(self, conversation_id: str, signal_source: str, snippet: str) -> None:
        if not conversation_id:
            return
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM pending_lessons WHERE ts < ?",
                (now - SESSION_RETENTION_SECONDS,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO pending_lessons (conversation_id, ts, signal_source, snippet) VALUES (?, ?, ?, ?)",
                (conversation_id, now, signal_source[:40], snippet[:240]),
            )

    def clear_pending_lesson(self, conversation_id: str) -> None:
        if not conversation_id:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM pending_lessons WHERE conversation_id = ?", (conversation_id,))

    def clear_pending_lesson_if_source(self, conversation_id: str, signal_source: str) -> None:
        if not conversation_id or not signal_source:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM pending_lessons WHERE conversation_id = ? AND signal_source = ?",
                (conversation_id, signal_source),
            )

    def ack_pending_lesson(self, conversation_id: str, reason: str) -> bool:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT snippet FROM pending_lessons WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            snippet = row["snippet"] if row else "(manual ack)"
            conn.execute(
                "INSERT INTO lesson_acks (ts, conversation_id, snippet, reason) VALUES (?, ?, ?, ?)",
                (now, conversation_id or "global", snippet[:240], reason[:300]),
            )
            conn.execute(
                """
                DELETE FROM lesson_acks
                WHERE seq NOT IN (SELECT seq FROM lesson_acks ORDER BY seq DESC LIMIT ?)
                """,
                (MAX_OBSERVATIONS,),
            )
            if conversation_id:
                conn.execute("DELETE FROM pending_lessons WHERE conversation_id = ?", (conversation_id,))
        return True

    def check_unresolved_lesson(self, conversation_id: str) -> Optional[dict]:
        """Return pending lesson dict if an error/correction signal occurred and neither
        an instinct write nor an explicit ack happened afterwards."""
        if not conversation_id:
            return None
        with self._connect() as conn:
            pending = conn.execute(
                "SELECT conversation_id, ts, signal_source, snippet FROM pending_lessons WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if not pending:
                return None

            pending_ts = float(pending["ts"])
            latest_inst = conn.execute("SELECT MAX(updated_at) FROM instincts").fetchone()[0]
            if latest_inst is not None and float(latest_inst) >= pending_ts:
                conn.execute("DELETE FROM pending_lessons WHERE conversation_id = ?", (conversation_id,))
                return None

            latest_ack = conn.execute(
                "SELECT MAX(ts) FROM lesson_acks WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
            if latest_ack is not None and float(latest_ack) >= pending_ts:
                conn.execute("DELETE FROM pending_lessons WHERE conversation_id = ?", (conversation_id,))
                return None

            return dict(pending)

    def recent_acks(self, limit: int = 20) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, ts, conversation_id, snippet, reason FROM lesson_acks ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def promote(self, instinct_id: str, note: str = "") -> Optional[Instinct]:
        """Promote a project-scoped instinct to global scope (ECC continuous-learning-v2)."""
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            if not row:
                return None
            old_scope = str(row["scope"])
            if old_scope == "global":
                return _row_to_instinct(row)
            ev = str(row["evidence"] or "")
            tag = note or f"promoted from {old_scope}"
            new_ev = f"{ev} | {tag}"[-1000:] if ev else tag
            conn.execute(
                "UPDATE instincts SET scope = 'global', evidence = ?, updated_at = ? WHERE id = ?",
                (new_ev, now, instinct_id),
            )
            updated = conn.execute("SELECT * FROM instincts WHERE id = ?", (instinct_id,)).fetchone()
            return _row_to_instinct(updated)

    def promotion_candidates(self, min_confidence: float = 0.85, min_hits: int = 2) -> List[Instinct]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM instincts
                WHERE archived = 0 AND scope LIKE 'project:%'
                  AND confidence >= ? AND hits >= ?
                ORDER BY confidence DESC, hits DESC, id ASC
                """,
                (min_confidence, min_hits),
            ).fetchall()
        return [_row_to_instinct(r) for r in rows]

    def list_project_summary(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT scope,
                       COUNT(*) AS active_count,
                       SUM(CASE WHEN hard_guard = 1 THEN 1 ELSE 0 END) AS hard_guards,
                       ROUND(AVG(confidence), 2) AS avg_confidence,
                       SUM(hits) AS total_hits
                FROM instincts
                WHERE archived = 0
                GROUP BY scope
                ORDER BY CASE WHEN scope = 'global' THEN 0 ELSE 1 END, active_count DESC, scope ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def record_read(self, conversation_id: str, target: str) -> None:
        """Record a read_file target or investigation marker for GateGuard prior-read credit."""
        if not conversation_id or not target:
            return
        now = time.time()
        norm = target.replace("\\", "/").lower()
        with self._connect() as conn:
            conn.execute("DELETE FROM session_reads WHERE ts < ?", (now - SESSION_RETENTION_SECONDS,))
            conn.execute(
                "INSERT OR REPLACE INTO session_reads (conversation_id, target, ts) VALUES (?, ?, ?)",
                (conversation_id, norm, now),
            )

    def has_read(self, conversation_id: str, target: str) -> bool:
        if not conversation_id or not target:
            return False
        norm = target.replace("\\", "/").lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM session_reads WHERE conversation_id = ? AND target = ?",
                (conversation_id, norm),
            ).fetchone()
            return row is not None

    def count_distinct_touched_files(self, conversation_id: str) -> int:
        if not conversation_id:
            return 0
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM session_touched_files WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    def doctor(self) -> dict:
        """Audit DB integrity, FTS5 sync, and guard regex validity (ECC unified-memory doctor)."""
        issues: List[str] = []
        with self._connect() as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            if str(integrity).lower() != "ok":
                issues.append(f"SQLite integrity_check failed: {integrity}")
            inst_cnt = int(conn.execute("SELECT COUNT(*) FROM instincts").fetchone()[0])
            fts_cnt = int(conn.execute("SELECT COUNT(*) FROM instincts_fts").fetchone()[0])
            if inst_cnt != fts_cnt:
                issues.append(f"FTS5 out of sync: instincts={inst_cnt} vs instincts_fts={fts_cnt}")
            rows = conn.execute(
                "SELECT id, guard_regex, guard_allow_regex FROM instincts WHERE archived = 0 AND hard_guard = 1"
            ).fetchall()
            trigger_warnings: List[str] = []
            for r in rows:
                if not str(r["guard_regex"] or "").strip():
                    trigger_warnings.append(
                        f"Fake hard_guard in {r['id']}: hard_guard=1 with empty guard_regex"
                    )
                for col in ("guard_regex", "guard_allow_regex"):
                    pat = str(r[col] or "").strip()
                    if not pat:
                        continue
                    try:
                        re.compile(pat)
                    except re.error as exc:
                        issues.append(f"Invalid regex in {r['id']}.{col}: {exc}")
            # Audit trigger hygiene (informational warnings returned separately)
            active_rows = conn.execute(
                "SELECT id, scope, triggers FROM instincts WHERE archived = 0"
            ).fetchall()
            for ar in active_rows:
                raw_tr = str(ar["triggers"] or "").strip()
                if not raw_tr:
                    continue
                if "," not in raw_tr and " " in raw_tr and len(raw_tr) > 24:
                    trigger_warnings.append(
                        f"Malformed non-CSV triggers in {ar['id']}: {raw_tr[:60]!r}"
                    )
                elif str(ar["scope"]).lower() == "global":
                    parts = _split_csv(raw_tr)
                    if parts and all(_is_generic_trigger(p) for p in parts):
                        trigger_warnings.append(
                            f"Global rule {ar['id']} has only generic triggers ({raw_tr[:60]})"
                        )
        return {
            "ok": not issues,
            "issues": issues,
            "warnings": trigger_warnings,
            "stats": self.stats(),
        }

    def import_records(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        scope_filter: str = "",
        skip_existing: bool = False,
    ) -> Dict[str, int]:
        """Bulk-import exported instinct records into this store."""
        added = updated = skipped = invalid = 0
        scope_want = scope_filter.strip().lower()
        for raw in records:
            if not isinstance(raw, dict):
                invalid += 1
                continue
            inst_id = str(raw.get("id") or "").strip()
            action = str(raw.get("action") or "").strip()
            if not inst_id or not action:
                invalid += 1
                continue
            scope = str(raw.get("scope") or "global").strip() or "global"
            if scope_want and scope.lower() != scope_want:
                skipped += 1
                continue
            existing = self.get(inst_id)
            if existing is not None and skip_existing:
                skipped += 1
                continue
            self.upsert(
                instinct_id=inst_id,
                scope=scope,
                domain=str(raw.get("domain") or "general"),
                triggers=str(raw.get("triggers") or ""),
                path_triggers=str(raw.get("path_triggers") or ""),
                action=action,
                confidence=float(raw.get("confidence", 0.75)),
                hard_guard=bool(raw.get("hard_guard", False)),
                guard_tools=str(raw.get("guard_tools") or ""),
                guard_ext=str(raw.get("guard_ext") or ""),
                guard_regex=str(raw.get("guard_regex") or ""),
                guard_allow_regex=str(raw.get("guard_allow_regex") or ""),
                evidence=str(raw.get("evidence") or ""),
                archived=bool(raw.get("archived", False)),
            )
            if existing is None:
                added += 1
            else:
                updated += 1
        return {"added": added, "updated": updated, "skipped": skipped, "invalid": invalid}

    def stats(self) -> dict:
        with self._connect() as conn:
            active = conn.execute("SELECT COUNT(*) FROM instincts WHERE archived = 0").fetchone()[0]
            archived = conn.execute("SELECT COUNT(*) FROM instincts WHERE archived = 1").fetchone()[0]
            guards = conn.execute(
                "SELECT COUNT(*) FROM instincts WHERE archived = 0 AND hard_guard = 1 AND trim(guard_regex) != ''"
            ).fetchone()[0]
            obs = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        return {
            "active": active,
            "archived": archived,
            "hard_guards": guards,
            "observations": obs,
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }
