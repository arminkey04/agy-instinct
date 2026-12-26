"""Two-stage hybrid retrieval (`C3v2_lean`) for AGY Instinct PreInvocation recall.

Pure-stdlib orchestration (never imports onnxruntime/numpy directly!):
- Stage 1 (zero-ML candidate recall):
  1. Preserves deterministic `B0` lexical matches (separating hard Tier-3 / `re:` anchors
     from soft Tier-2/1 matches).
  2. Active L2 project rules: bypasses BM25 completely for compact projects (<=12 rules,
     eliminating English-rule starvation on Chinese queries); uses CJK char-bigram + English
     stem BM25 + engineering symptom archetypes for large project DBs (e.g. 71-rule `gpfs`).
  3. Grounded L3 domain rules: bypasses BM25 when <=6 rules; BM25/archetype Top-6 otherwise.
  4. Ungrounded L3 fallback: BM25/archetype Top-5 with strict global threshold.
- Stage 2 (optional local Cross-Encoder precision gate via `reranker_client`):
  - Scores <=12 compact `(query, [domain] action | triggers)` pairs via warm localhost daemon.
  - Strictly fail-open: if daemon is disabled/cold/slow, returns `B0` hits unchanged!
  - Implements all 6 adversarial-review invariants:
    (1) Never kills valid `B0` hits on substrings like `跳过`/`取消`/`提交推送`.
    (2) Never vetoes deterministic `B0` Tier-3 / `re:` hits and pins them above semantic rank.
    (3) Giant-log query builder preserves both header and bottom-up error lines.
    (4) Small L2 project DBs (<=12 rules) bypass BM25 starvation; zero `[proj_slug]` prefix echo.
    (5) Respects CJK-safe competing-stack / topic-pivot / side-tangent carry suppression.
    (6) Gates Turn-0 broad setup prompts without issue/risk cues at stricter threshold (0.90).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from reranker_client import load_reranker_config, score_pairs_fail_open
from store import (
    GENERIC_WEAK_TRIGGERS,
    Instinct,
    ScoredInstinct,
    _split_csv,
    _trigger_matches,
    _trigger_tier,
)

# Exact full-line trivial acknowledgements / routine git push commands that need no semantic rescue.
TRIVIAL_ACK_ONLY_RE = re.compile(
    r"^(?:好的|好吧|行|行吧|可以|确认|继续|收到|明白|知道了|谢谢|没问题|就这样"
    r"|提交|提交推送|改动提交推送|看看|帮我看下|先这样|先这样吧|不用改了|不用了"
    r"|ok|okay|yes|sure|thanks|thank you|lgtm|done|git\s+push)[\s！!。,.，?？]*$",
    re.IGNORECASE,
)

SHORT_DECLINE_PREFIX_RE = re.compile(
    r"^(?:不用了|不需要|算了|先不用|没关系|不用麻烦)(?:[，,。\s!！]|$)",
    re.IGNORECASE,
)

# Signals that the user is troubleshooting, asking how to avoid/fix a pitfall, or questioning behavior
# (used to distinguish Turn-0 broad setup requests from active troubleshooting/questions).
ISSUE_OR_RISK_CUE_RE = re.compile(
    r"不行|不对|报错|出错|失败|卡住|卡死|卡了|好慢|很慢|太慢|没反应|不生效|没生效"
    r"|炸了|崩了|崩溃|闪退|丢了|找不到|查不到|看不到|漏|出问题|有问题|怎么回事|打不开|进不去"
    r"|没声|静音|无声|黑屏|空白|白屏|乱码|方框|被吞|吞了|溢出|撑出|越界|挂了|挂在那|不换行|遮住|裁切"
    r"|转圈|一直转|不吐字|没输出|啥都没|爆盘|盘满|爆显存|显存|连不上|断连|冲突|重复|重置|覆盖|错位|歪了|发黑|过曝|花屏"
    r"|怎么|如何|为啥|为什么|咋|注意|踩坑|别|避免|防止|检查|排查|修复|解决|兼容|404|403|401|500|409|oom|timeout|error|fail|crash|hang|stuck|bug|fix|issue|why|how|\?|？",
    re.IGNORECASE,
)

_HIGH_SIGNAL_ERR_RE = re.compile(
    r"(?:Caused by:|(?:[A-Za-z0-9_.$]+(?:Exception|Error)\s*:)|Registry Object not present"
    r"|FATAL|PANIC|Traceback \(most recent call last\)|ERROR\s*:|\[ERROR\]|OOMKilled|Exit Code:\s*[1-9]|FAILED\s+)",
    re.IGNORECASE,
)

# Domain-agnostic engineering failure archetype ontology for Stage-1 candidate generation.
SYMPTOM_ARCHETYPES: Tuple[Tuple[str, re.Pattern, re.Pattern], ...] = (
    ("AUDIO_SILENT",
     re.compile(r"audio|sound|wav|pcm|fmod|fsb|clip|声音|静音|无声|音频", re.I),
     re.compile(r"没声|静音|无声|不出声|听不到|没声音|声音不对|哑巴|silent|no sound|muted", re.I)),
    ("HANG_SPIN_DEADLOCK",
     re.compile(r"hang|deadlock|freeze|卡死|卡住|死锁|阻塞|lock|preexec|fork|slow|加载慢|耗时|timeout", re.I),
     re.compile(r"卡死|卡住|转圈|一直转|半天进不去|没响应|挂在那|僵死|死锁|假死|不动了|卡爆|hang|freeze|stuck|deadlock", re.I)),
    ("NO_STDOUT_BUFFER",
     re.compile(r"stdout|stderr|unbuffer|flush|实时|日志|看不到日志|subprocess|popen|print", re.I),
     re.compile(r"不吐字|啥输出都没|没输出|看不到日志|日志不刷|黑屏等|缓冲|stdout|无日志|日志出不来|打印信息", re.I)),
    ("QUOTE_ESCAPE",
     re.compile(r"quote|single[- ]?quote|here-?string|powershell|单引号|双引号|引号|转义", re.I),
     re.compile(r"引号|单引号|双引号|被吞|吞掉|转义不对|quote|strip", re.I)),
    ("CRLF_LINE_END",
     re.compile(r"crlf|lf\b|\\r|line[- ]?ending|换行符|dos2unix", re.I),
     re.compile(r"\\r|\$'\\r'|crlf|换行符|回车符|行尾|bad interpreter", re.I)),
    ("LAYOUT_OVERFLOW",
     re.compile(r"overflow|clip|truncate|wrap|width|resize|shrink|flex|grid|排版|溢出|撑出|裁切|左宽右窄|不换行|遮挡|越界|css|layout", re.I),
     re.compile(r"排版|撑出|撑破|出框|溢出|挤爆|挤在一起|挤成|显示不全|被裁|截断|歪了|错位|宽窄|拖不动|拉不窄|不换行|折行|遮住|挡住|盖到|overflow|clip|layout", re.I)),
    ("STYLE_COLOR_OVERRIDE",
     re.compile(r"color|css|theme|dark[- ]?mode|contrast|style|token|tint|颜色|暗色|对比度|样式", re.I),
     re.compile(r"改色|底色|背景色|颜色改不了|还是原来的颜色|样式不生效|暗色.*看不清|对比度|太暗|发白|过曝|color|contrast", re.I)),
    ("ENCODING_MOJIBAKE",
     re.compile(r"gbk|gb2312|cp936|utf-?8|sjis|shift[-_]?jis|encoding|font|glyph|mojibake|乱码|字库|字体|checkdoublechar", re.I),
     re.compile(r"乱码|方框|豆腐块|问号|中文显示不出来|字体|编码不对|mojibake|garbled", re.I)),
    ("DISK_DUP_CACHE",
     re.compile(r"disk|space|duplicate|cache|gdrive|drive|symlink|storage|爆盘|磁盘满|重复|两份|空间", re.I),
     re.compile(r"盘满|爆盘|空间不够|存了两份|存了一份|占了两倍|重复下载|缓存太大|no space|disk full|duplicate", re.I)),
    ("VRAM_GPU_PRECISION",
     re.compile(r"vram|oom|cuda|bf16|fp8|fp16|int8|nvfp4|sm_\d+|tpu|xla|gpu|arch|blackwell|precision|显存", re.I),
     re.compile(r"爆显存|显存|oom|精度|量化|显卡|黑图|nan|算力|tpu|vram", re.I)),
    ("PROXY_PORT_CONNECT",
     re.compile(r"404|proxy|iframe|tunnel|bridge|port|websocket|ws\b|kernel|connect|cors|隧道|端口|反代|连不上", re.I),
     re.compile(r"404|打不开|连不上|进不去|访问不了|被拒|隧道|穿透|端口|ws|白页|unreachable|connection refused", re.I)),
    ("DATA_SYNC_MISSING",
     re.compile(r"sync|offset|mm2|mirrormaker|topic|consumer|lag|record|未送达|同步|丢|查不到", re.I),
     re.compile(r"查不到|同步|数据丢|没同步|未送达|漏掉|消息丢|消费不到|积压|lag|offset", re.I)),
    ("MOUNT_SUBMOUNT",
     re.compile(r"mount|umount|mountinfo|findmnt|submount|nfs|gpfs|挂载|卸载|子挂载", re.I),
     re.compile(r"挂载|卸载|设备正忙|target is busy|mount|umount|挂不上|子挂载", re.I)),
    ("CLI_ARG_LIMIT",
     re.compile(r"32k|command line|argv|stdin|arg.*limit|太长|截断|createprocess", re.I),
     re.compile(r"命令行太长|参数太长|被截断|too long|winerror 206", re.I)),
    ("I18N_UNTRANSLATED",
     re.compile(r"i18n|locale|translat|漏翻|未翻译|中文|英文|语言|汉化", re.I),
     re.compile(r"还是英文|还是日文|没翻|漏翻|未翻译|中英混杂|没汉化|串台|untranslated", re.I)),
    ("CRASH_SEGFAULT_ACCESS",
     re.compile(r"0xc0000005|segfault|access violation|crash|闪退|崩溃|binary|offset|scatter|relocat", re.I),
     re.compile(r"闪退|秒退|直接崩|一启动就崩|崩溃|0xc0000005|segfault|crash", re.I)),
    ("IMAGE_ALPHA_BLEND",
     re.compile(r"alpha|premultipl|transparent|png|svg|raster|pixmap|透明|黑边|半透明", re.I),
     re.compile(r"黑边|灰黑边|发黑|透明|半透明|alpha|premultipl", re.I)),
    ("AUTH_PERM_401_403",
     re.compile(r"auth|token|401|403|forbidden|permission|rbac|secret|cookie|login|oidc|sso|鉴权|权限|认证", re.I),
     re.compile(r"401|403|没权限|无权限|认证失败|鉴权|单点登录|登录不上|token|forbidden|unauthorized|permission", re.I)),
    ("MOD_LINKAGE_REGISTRY",
     re.compile(r"arclight|forge|bukkit|paper|mixin|srg|registry|mod|plugin|bettermodel|bbmodel|resourcepack|nosuchmethod|nosuchfield", re.I),
     re.compile(r"进服|混端|插件|碰撞箱|找不到方法|找不到字段|模型|材质|mod|bbmodel|arclight|forge", re.I)),
    ("CONFIG_PERSIST_RESET",
     re.compile(r"persist|reload|restart|reset|config|overwrite|helm|values|持久化|重启.*丢|重置|覆盖", re.I),
     re.compile(r"重启.*没了|改完.*被还原|配置丢|没保存|重置|覆盖|默认值|迁|reset", re.I)),
    ("INSTALL_COMPILE_SLOW",
     re.compile(r"compile|build|llama-cpp|pip|venv|wheel|ensurepip|install|编译|安装|源码", re.I),
     re.compile(r"编译|安装.*卡|装不上|pip|wheel|ensurepip|venv|虚拟环境", re.I)),
    ("VERIFY_HEAD_RANGE",
     re.compile(r"head\b|range|403|presign|download|resume|sha256|verify|aria2|断点续传|下载|校验", re.I),
     re.compile(r"下不下来|下载.*403|断点续传|校验|aria2|权重清单|字节数", re.I)),
    ("VECTOR_GEOMETRY",
     re.compile(r"polyline|bezier|contour|svg|vector|tls|straight|线段|曲线|矢量|折线|弯", re.I),
     re.compile(r"直线|折线|矢量|轮廓|圆角|拉平|拟合|曲线|细线", re.I)),
    ("ASYNC_DEDUP_CONCUR",
     re.compile(r"asyncio|in-flight|dedup|await|race|concurrent|singleflight|coalesce|duplicate|并发|竞态|重复请求", re.I),
     re.compile(r"发了两次|重复回复|发重了两遍|重复请求|并发|竞态|请求合并|取消.*断", re.I)),
)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z][a-z0-9_.-]{1,31}")

SMALL_PROJECT_BYPASS_LIMIT = 12
SMALL_DOMAIN_BYPASS_LIMIT = 6
MAX_RERANK_CANDIDATES = 12


def _extract_ir_tokens(text: str) -> List[str]:
    low = (text or "").lower()
    toks: List[str] = []
    for m in _CJK_RUN_RE.finditer(low):
        s = m.group(0)
        if len(s) == 1:
            toks.append(s)
        else:
            for i in range(len(s) - 1):
                toks.append(s[i : i + 2])
    for m in _ASCII_WORD_RE.finditer(low):
        w = m.group(0).strip("._-")
        if len(w) >= 2:
            toks.append(w)
            if len(w) >= 5 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
                toks.append(w[:-1])
    return toks


def _bm25_arch_topk(query: str, pool: Sequence[Instinct], k: int) -> List[Instinct]:
    if not pool:
        return []
    if len(pool) <= k:
        return list(pool)
    q_toks = list(dict.fromkeys(t for t in _extract_ir_tokens(query) if t not in GENERIC_WEAK_TRIGGERS))
    q_archs = {name for name, _a, q_re in SYMPTOM_ARCHETYPES if q_re.search(query)}

    docs_tf: List[Counter] = []
    doc_lens: List[int] = []
    df: Counter = Counter()
    r_archs: List[Set[str]] = []
    for r in pool:
        blob = f"{r.domain} {r.triggers} {r.action}"
        toks = _extract_ir_tokens(blob)
        c = Counter(toks)
        docs_tf.append(c)
        doc_lens.append(len(toks))
        for t in c:
            df[t] += 1
        r_archs.append({name for name, a_re, _q in SYMPTOM_ARCHETYPES if a_re.search(blob)})

    N = len(pool)
    avgdl = sum(doc_lens) / max(1, N)
    scored: List[Tuple[float, int]] = []
    for i in range(N):
        tf_m = docs_tf[i]
        dl = doc_lens[i]
        s = 0.0
        for qt in q_toks:
            tf = tf_m.get(qt, 0)
            if tf > 0:
                idf = math.log(1.0 + (N - df[qt] + 0.5) / (df[qt] + 0.5))
                s += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dl / max(1.0, avgdl)))
        s += 4.0 * len(q_archs & r_archs[i])
        scored.append((s, i))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [pool[i] for sc, i in scored[:k] if sc > 0]


def _filter_l3_by_grounding(rules: Sequence[Instinct], grounded_tokens: Set[str]) -> List[Instinct]:
    if not grounded_tokens:
        return []
    tok_blob = " ".join(grounded_tokens).lower()
    matched: List[Instinct] = []
    for inst in rules:
        dom = inst.domain.lower()
        trigs = _split_csv(inst.triggers)
        if (
            (_trigger_tier(dom) >= 2 and _trigger_matches(tok_blob, dom))
            or any(_trigger_tier(t) >= 2 and _trigger_matches(tok_blob, t) for t in trigs)
            or any(
                dp in grounded_tokens
                for dp in re.split(r"[-_/]+", dom)
                if len(dp) >= 3 and dp not in GENERIC_WEAK_TRIGGERS
            )
        ):
            matched.append(inst)
    return matched


def _is_regex_only_rule(inst: Instinct) -> bool:
    trigs = _split_csv(inst.triggers)
    return bool(trigs) and all(t[:3].lower() == "re:" for t in trigs)


def _is_hard_b0_hit(item: ScoredInstinct, salient_text: str) -> bool:
    """Return True if B0 matched via a deterministic fresh Tier-3 anchor or `re:` trigger."""
    low = (salient_text or "").lower()
    for mt in item.matched_triggers:
        if mt.startswith(("ctx:", "ctx_dom:", "path:", "fts:")):
            continue
        if mt[:3].lower() == "re:":
            return True
        if _trigger_tier(mt) == 3 and _trigger_matches(low, mt):
            return True
    return False


def _build_reranker_query(
    salient_text: str,
    grounded_tokens: Set[str],
    *,
    suppress_carry: bool,
) -> str:
    """Build compact <=360-char query preserving both header and crash error lines (Fix 3).

    NEVER echoes project_slug into query; only prepends missing L1 tech stack tokens on
    short/implicit follow-ups (<=45 chars).
    """
    text = (salient_text or "").strip()
    if len(text) <= 320:
        q_raw = text
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        head = lines[0][:140] if lines else text[:140]
        err_parts: List[str] = []
        err_len = 0
        for ln in reversed(lines):
            if _HIGH_SIGNAL_ERR_RE.search(ln) and ln != head:
                clip = ln[:120]
                if err_len + len(clip) + 1 > 180:
                    break
                err_parts.append(clip)
                err_len += len(clip) + 1
        err_parts.reverse()
        if err_parts:
            q_raw = f"{head}\n" + "\n".join(err_parts)
        else:
            q_raw = text[:240] + " ... " + text[-80:]

    q_low = q_raw.lower()
    missing_ctx = [t for t in sorted(grounded_tokens) if t not in q_low] if (grounded_tokens and not suppress_carry) else []
    if missing_ctx and len(q_raw) <= 45:
        return f"({', '.join(missing_ctx[:4])}) {q_raw}"[:360]
    return q_raw[:360]


def _format_reranker_doc(inst: Instinct) -> str:
    """No project-slug echo — strictly `[domain] action | triggers`."""
    return f"[{inst.domain}] {inst.action[:300]} | {inst.triggers[:120]}"


def refine_recall_with_reranker(
    *,
    config_dir: Path,
    salient_text: str,
    intent_text: str,
    b0_items: Sequence[ScoredInstinct],
    project_rules_pool: Sequence[Instinct],
    global_rules_pool: Sequence[Instinct],
    grounded_tokens: Set[str],
    has_prior_context: bool,
    suppress_carry: bool,
    top_k: int = 3,
    scorer_override: Optional[Callable[[str, Sequence[str], int], Optional[List[float]]]] = None,
) -> List[ScoredInstinct]:
    """Refine `b0_items` via Stage-1 candidate expansion + Stage-2 Cross-Encoder gate.

    Strictly fail-open: if reranker is disabled, unconfigured, cold, or times out,
    returns `list(b0_items)[:top_k]` completely unchanged!
    """
    cfg = load_reranker_config(config_dir) if scorer_override is None else {
        "p_scoped": 0.55,
        "p_global": 0.72,
        "p_b0_soft": 0.30,
        "p_proactive": 0.90,
    }
    if cfg is None:
        return list(b0_items)[:top_k]

    clean_user = (intent_text or salient_text or "").strip()
    if len(clean_user) < 4 or TRIVIAL_ACK_ONLY_RE.match(clean_user):
        return list(b0_items)[:top_k]
    if len(clean_user) <= 24 and SHORT_DECLINE_PREFIX_RE.match(clean_user):
        return list(b0_items)[:top_k]

    q_for_rr = _build_reranker_query(salient_text, grounded_tokens, suppress_carry=suppress_carry)
    has_issue_cue = bool(ISSUE_OR_RISK_CUE_RE.search(clean_user))
    # Fix 6: on Turn-0 broad setup prompts with no issue/question/risk cue and no prior context,
    # require high proactive certainty (0.90) so benign setup turns don't eagerly fire symptom rules.
    is_broad_turn0_setup = (not has_prior_context) and (not has_issue_cue) and (len(clean_user) <= 40)

    b0_by_id: Dict[str, ScoredInstinct] = {it.instinct.id: it for it in b0_items}
    # Priority-ordered candidate map: id -> (instinct, tier)
    # Tiers: "b0_hard" | "b0_soft" | "scoped" | "global"
    cand_map: Dict[str, Tuple[Instinct, str]] = {}

    # 1. Always keep every B0 hit first (hard T3 / re: separated from soft T2/T1)
    for it in b0_items:
        tier = "b0_hard" if _is_hard_b0_hit(it, salient_text) else "b0_soft"
        cand_map[it.instinct.id] = (it.instinct, tier)

    # Filter pure re:-only deterministic rules out of semantic rescue pools (must only fire via regex)
    sem_proj_pool = [r for r in project_rules_pool if not _is_regex_only_rule(r)]
    sem_glob_pool = [r for r in global_rules_pool if not _is_regex_only_rule(r)]

    # 2. Active L2 project candidates (Fix 4: bypass BM25 for small projects <= 12 rules!)
    if sem_proj_pool:
        if len(sem_proj_pool) <= SMALL_PROJECT_BYPASS_LIMIT:
            for r in sem_proj_pool:
                cand_map.setdefault(r.id, (r, "scoped"))
        else:
            for r in _bm25_arch_topk(q_for_rr, sem_proj_pool, 8):
                cand_map.setdefault(r.id, (r, "scoped"))

    # 3. Grounded L3 domain candidates
    if grounded_tokens and not suppress_carry and sem_glob_pool:
        g_dom = _filter_l3_by_grounding(sem_glob_pool, grounded_tokens)
        if len(g_dom) <= SMALL_DOMAIN_BYPASS_LIMIT:
            for r in g_dom:
                cand_map.setdefault(r.id, (r, "scoped"))
        else:
            for r in _bm25_arch_topk(q_for_rr, g_dom, 6):
                cand_map.setdefault(r.id, (r, "scoped"))

    # 4. Ungrounded L3 global candidates (strict global threshold)
    if not suppress_carry and sem_glob_pool:
        for r in _bm25_arch_topk(q_for_rr, sem_glob_pool, 5):
            cand_map.setdefault(r.id, (r, "global"))

    if not cand_map:
        return list(b0_items)[:top_k]

    # Ensure all b0_hard items are guaranteed slots even if project has 12 rules
    hard_entries = [(r, t) for r, t in cand_map.values() if t == "b0_hard"]
    other_entries = [(r, t) for r, t in cand_map.values() if t != "b0_hard"]
    max_total = max(MAX_RERANK_CANDIDATES, len(hard_entries) + 6)
    cand_list = (hard_entries + other_entries)[:max_total]

    docs = [_format_reranker_doc(r) for r, _ in cand_list]
    if scorer_override is not None:
        probs = scorer_override(q_for_rr, docs, 160)
    else:
        probs = score_pairs_fail_open(config_dir, q_for_rr, docs, max_len=160, cfg=cfg)

    if probs is None or len(probs) != len(cand_list):
        # Strictly fail-open: daemon cold/unreachable/timed-out -> preserve B0 untouched
        return list(b0_items)[:top_k]

    p_b0_soft = float(cfg["p_b0_soft"])
    p_scoped = float(cfg["p_proactive"]) if is_broad_turn0_setup else float(cfg["p_scoped"])
    p_global = float(cfg["p_proactive"]) if is_broad_turn0_setup else float(cfg["p_global"])

    # Rank tuples: (priority_band, rank_score, confidence, hits, ScoredInstinct)
    # priority_band=1 for deterministic b0_hard hits so semantic rescues NEVER evict them!
    ranked: List[Tuple[int, float, float, int, ScoredInstinct]] = []
    for (inst, tier), prob in zip(cand_list, probs):
        if tier == "b0_hard":
            orig = b0_by_id[inst.id]
            ranked.append((1, orig.score + prob, inst.confidence, inst.hits, orig))
        elif tier == "b0_soft":
            if prob >= p_b0_soft:
                orig = b0_by_id[inst.id]
                ranked.append((0, prob + 0.08, inst.confidence, inst.hits, orig))
        elif tier == "scoped":
            if prob >= p_scoped:
                si = ScoredInstinct(
                    instinct=inst,
                    score=round(prob * inst.confidence, 4),
                    matched_triggers=(f"rerank:{prob:.2f}",),
                )
                ranked.append((0, prob, inst.confidence, inst.hits, si))
        else:
            if prob >= p_global:
                si = ScoredInstinct(
                    instinct=inst,
                    score=round(prob * inst.confidence, 4),
                    matched_triggers=(f"rerank_g:{prob:.2f}",),
                )
                ranked.append((0, prob, inst.confidence, inst.hits, si))

    ranked.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    return [entry[4] for entry in ranked[:top_k]]
