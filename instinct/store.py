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


def _trigger_matches(text_lower: str, trigger: str) -> bool:
    trig = trigger.strip().lower()
    if not trig:
        return False
    if trig.startswith("re:"):
        try:
            return re.search(trig[3:], text_lower, re.IGNORECASE) is not None
        except re.error:
            return False
    if _is_ascii_word(trig) and len(trig) <= 4:
        pattern = rf"(?<![a-z0-9_]){re.escape(trig)}(?![a-z0-9_])"
        return re.search(pattern, text_lower) is not None
    return trig in text_lower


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
        paths_lower = " ".join(workspace_paths).lower()
        active_scopes = {f"project:{slug.lower()}" for slug in active_projects if slug}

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

            scored: List[ScoredInstinct] = []
            for inst in candidates:
                if inst.id in already_injected:
                    continue

                # Project-scoped instincts only fire when in matching project OR explicitly named
                scope_lower = inst.scope.lower()
                in_matching_project = scope_lower in active_scopes
                if scope_lower.startswith("project:") and not in_matching_project:
                    project_slug = scope_lower.split(":", 1)[1]
                    if project_slug not in text_lower and project_slug not in paths_lower:
                        continue

                fresh_matched: List[str] = []
                carried_matched: List[str] = []
                for trig in _split_csv(inst.triggers):
                    if _trigger_matches(text_lower, trig):
                        fresh_matched.append(trig)
                    elif ctx_lower and _trigger_matches(ctx_lower, trig):
                        carried_matched.append(f"ctx:{trig}")

                path_matched: List[str] = []
                for ptrig in _split_csv(inst.path_triggers):
                    if _trigger_matches(paths_lower, ptrig) or _trigger_matches(text_lower, ptrig):
                        path_matched.append(f"path:{ptrig}")

                # Require at least one fresh topic hit (prevents trickle on unrelated follow-ups)
                if _split_csv(inst.triggers) and not fresh_matched:
                    continue
                matched = fresh_matched + carried_matched + path_matched
                if not matched:
                    continue

                hard_guard_bonus = 0.35 if (inst.hard_guard and inst.confidence >= 0.85) else 0.0
                base_hits = (
                    len(fresh_matched)
                    + 0.6 * len(carried_matched)
                    + (1.5 if in_matching_project else 0.0)
                    + (0.5 if path_matched else 0.0)
                    + hard_guard_bonus
                )
                if base_hits <= 0:
                    continue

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
            "SUM(CASE WHEN hard_guard = 1 THEN 1 ELSE 0 END) AS hard_guards "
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
            haystack = f"{inst.id} {inst.domain} {inst.triggers} {inst.path_triggers}".lower()
            trigs = _split_csv(inst.triggers)
            hits = 0
            for tok in clean_topics:
                if (
                    tok in inst.domain.lower()
                    or tok in inst.id.lower()
                    or any(_trigger_matches(tok, t) or _trigger_matches(t.lower(), tok) for t in trigs)
                    or _trigger_matches(haystack, tok)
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
            for chunk in chunks:
                clean = re.sub(r"\s+", " ", (chunk or "").strip())
                if not clean:
                    continue
                snippet = clean[:600]
                if snippet in combined:
                    continue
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

    def recurring_error_candidates(self, min_count: int = 2) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT scope, tool_name, error_sig, COUNT(*) AS cnt, MAX(ts) AS last_ts, MAX(summary) AS sample
                FROM observations
                GROUP BY scope, tool_name, error_sig
                HAVING COUNT(*) >= ?
                ORDER BY cnt DESC, last_ts DESC
                LIMIT 15
                """,
                (min_count,),
            ).fetchall()
        return [dict(r) for r in rows]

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
            for r in rows:
                for col in ("guard_regex", "guard_allow_regex"):
                    pat = str(r[col] or "").strip()
                    if not pat:
                        continue
                    try:
                        re.compile(pat)
                    except re.error as exc:
                        issues.append(f"Invalid regex in {r['id']}.{col}: {exc}")
        return {"ok": not issues, "issues": issues, "stats": self.stats()}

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
            guards = conn.execute("SELECT COUNT(*) FROM instincts WHERE archived = 0 AND hard_guard = 1").fetchone()[0]
            obs = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        return {
            "active": active,
            "archived": archived,
            "hard_guards": guards,
            "observations": obs,
            "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
        }
