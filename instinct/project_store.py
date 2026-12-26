"""Multi-database 4-layer memory router for the Antigravity Native Instinct Engine.

Memory Layers (all SQLite — zero Markdown playbook bloat):
- L0 Runtime: ephemeral per-turn tables (reads, touched files, pending lessons, guard events)
- L1 Session: per-conversation structured topic tokens (7-day TTL, no raw prose dumps)
- L2 Project: isolated SQLite DB per project at ``<instinct_dir>/projects/<slug>.db``
              (auto-created on SessionStart / first PreInvocation in any real project)
- L3 Global:  cross-project domain-indexed SQLite DB at ``<instinct_dir>/instincts.db``
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from store import (
    Instinct,
    InstinctStore,
    ScoredInstinct,
    _is_generic_trigger,
    _split_csv,
    _trigger_matches,
    _trigger_tier,
)

PROJECTS_SUBDIR = "projects"
CLI_PATH = (Path(__file__).resolve().parent / "instinct_cli.py").as_posix()
PYTHON_CMD = "python" if os.name == "nt" else "python3"


def _cli_invocation() -> str:
    return f'{PYTHON_CMD} -X utf8 "{CLI_PATH}"'

NON_PROJECT_DIR_NAMES = {
    "",
    "scratch",
    "tmp",
    "temp",
    ".gemini",
    "antigravity",
    "brain",
    "users",
    "desktop",
    "downloads",
    "documents",
    "appdata",
    "local",
    "roaming",
    "system32",
    "windows",
    "program files",
    "program files (x86)",
    "home",
    "root",
}

PROJECT_MARKERS = (
    ".git",
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "Makefile",
    "CMakeLists.txt",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
)

GENERIC_STOP_TOKENS = {
    "setup",
    "install",
    "build",
    "error",
    "check",
    "test",
    "tests",
    "script",
    "edit",
    "read",
    "write",
    "file",
    "files",
    "code",
    "path",
    "paths",
    "config",
    "local",
    "server",
    "client",
    "model",
    "models",
    "prompt",
    "memory",
    "hook",
    "hooks",
    "rule",
    "rules",
    "skill",
    "skills",
    "plan",
    "task",
    "general",
    "workflow",
    "engineering",
    "deploy",
    "debug",
    "update",
    "restart",
    "upgrade",
    "main",
    "init",
    "status",
    "start",
    "stop",
    "json",
    "yaml",
    "toml",
    "text",
    "line",
    "output",
    "input",
    "default",
    "global",
    "project",
    "ops",
    "instinct",
    "instincts",
    "session",
}

_ASCII_TOKEN_RE = re.compile(r"[a-z][a-z0-9_.-]{2,31}")

# Non-ambiguous Tier-2 tech ecosystems that MUST persist in L1 session_context
# so terse Turn-2 symptom follow-ups (e.g. '没有声音啊', '跑起来卡死了', '换行符不对')
# still recall the active stack without needing the user to repeat tool names.
CARRYABLE_ECOSYSTEM_TOKENS = frozenset(
    {
        "colab", "comfyui", "powershell", "kafka", "mm2", "huggingface",
        "arco", "android", "unity", "minimax", "qwen", "docker", "systemd",
        "playwright", "vitest", "asyncio", "websocket", "gmod", "svg",
        "wolf", "pymupdf",
    }
)


def sanitize_project_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", (raw or "").strip().lower()).strip("-_")
    return slug[:48]


def _is_excluded_path(path: Path) -> bool:
    norm = str(path).replace("\\", "/").lower()
    if "/.gemini/" in norm or norm.endswith("/.gemini") or "/brain/" in norm:
        return True
    name = path.name.strip().lower()
    if not name or name in NON_PROJECT_DIR_NAMES:
        return True
    # Drive roots like C:\ or /
    if path.parent == path:
        return True
    try:
        if path.resolve() == Path.home().resolve():
            return True
    except OSError:
        pass
    return False


def _find_project_root(path: Path) -> Tuple[Path, bool]:
    """Walk up <=5 levels for .git or build markers. Return (root_path, has_marker)."""
    cur = path
    marker_hit: Optional[Path] = None
    for _ in range(6):
        if _is_excluded_path(cur):
            break
        try:
            if (cur / ".git").exists():
                return cur, True
            if marker_hit is None and any((cur / m).exists() for m in PROJECT_MARKERS[1:]):
                marker_hit = cur
        except OSError:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    if marker_hit is not None:
        return marker_hit, True
    return path, False


def resolve_project_identity(
    workspace_paths: Sequence[str] = (),
    cwd: str = "",
) -> Optional[Tuple[str, str]]:
    """Resolve (project_slug, root_path) for a real workspace, or None for scratch/home."""
    # Explicit workspace paths always qualify unless inside excluded system/scratch dirs.
    for raw in workspace_paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        p = Path(raw.strip())
        if _is_excluded_path(p):
            continue
        root, _ = _find_project_root(p)
        if _is_excluded_path(root):
            continue
        slug = sanitize_project_slug(root.name)
        if slug:
            return slug, str(root)

    # Fallback to cwd only when anchored to a real project marker (avoids bogus scratch DBs).
    if isinstance(cwd, str) and cwd.strip():
        p = Path(cwd.strip())
        if not _is_excluded_path(p):
            root, has_marker = _find_project_root(p)
            if has_marker and not _is_excluded_path(root):
                slug = sanitize_project_slug(root.name)
                if slug:
                    return slug, str(root)
    return None


def _ensure_project_meta(store: InstinctStore, slug: str, root_path: str) -> None:
    now = time.time()
    with store._connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS project_meta (
                slug TEXT PRIMARY KEY,
                root_path TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                last_seen_at REAL NOT NULL
            )
            """
        )
        row = conn.execute("SELECT created_at, root_path FROM project_meta WHERE slug = ?", (slug,)).fetchone()
        created_at = float(row["created_at"]) if row else now
        kept_root = root_path or (str(row["root_path"]) if row else "")
        conn.execute(
            "INSERT OR REPLACE INTO project_meta (slug, root_path, created_at, last_seen_at) VALUES (?, ?, ?, ?)",
            (slug, kept_root, created_at, now),
        )


def _read_project_meta(store: InstinctStore) -> Dict[str, Any]:
    with store._connect() as conn:
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='project_meta'"
        ).fetchone()
        if not tbl:
            return {}
        row = conn.execute("SELECT slug, root_path, created_at, last_seen_at FROM project_meta LIMIT 1").fetchone()
        return dict(row) if row else {}


class ProjectMemoryManager:
    """Coordinates L2 isolated per-project SQLite DBs alongside L3 global DB."""

    def __init__(self, global_store: InstinctStore) -> None:
        self.global_store = global_store
        self.projects_dir = global_store.db_path.parent / PROJECTS_SUBDIR

    def project_db_path(self, slug: str) -> Path:
        clean = sanitize_project_slug(slug)
        if not clean:
            raise ValueError(f"Invalid project slug: {slug!r}")
        return self.projects_dir / f"{clean}.db"

    def ensure_project_db(self, slug: str, root_path: str = "") -> Tuple[InstinctStore, bool]:
        """Auto-initialize an isolated SQLite DB for ``slug``; return (store, newly_created)."""
        clean = sanitize_project_slug(slug)
        if not clean:
            raise ValueError(f"Invalid project slug: {slug!r}")
        path = self.projects_dir / f"{clean}.db"
        existed = path.is_file()
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        pstore = InstinctStore(path)
        _ensure_project_meta(pstore, clean, root_path)
        return pstore, (not existed)

    def open_project_db(self, slug: str) -> Optional[InstinctStore]:
        clean = sanitize_project_slug(slug)
        if not clean:
            return None
        path = self.projects_dir / f"{clean}.db"
        if not path.is_file():
            return None
        return InstinctStore(path)

    def resolve_existing_project_for_paths(
        self,
        workspace_paths: Sequence[str] = (),
        cwd: str = "",
    ) -> Optional[Tuple[str, str]]:
        """Match nested non-git paths (e.g. D:\\MINECRAFT\\server\\mods) against existing L2 project DBs."""
        if not self.projects_dir.is_dir():
            return None
        candidates = [p for p in list(workspace_paths) + ([cwd] if cwd else []) if isinstance(p, str) and p.strip()]
        if not candidates:
            return None

        existing_slugs = {f.stem.lower(): f for f in self.projects_dir.glob("*.db")}
        if not existing_slugs:
            return None

        # 1. Exact/descendant match against registered project_meta.root_path (longest prefix wins)
        best_match: Optional[Tuple[int, str, str]] = None
        for slug_lower, db_file in existing_slugs.items():
            meta = _read_project_meta(InstinctStore(db_file))
            root_raw = str(meta.get("root_path") or "").strip()
            if not root_raw:
                continue
            root_norm = root_raw.replace("\\", "/").rstrip("/").lower()
            for raw in candidates:
                cand_norm = raw.strip().replace("\\", "/").rstrip("/").lower()
                if cand_norm == root_norm or cand_norm.startswith(root_norm + "/"):
                    if best_match is None or len(root_norm) > best_match[0]:
                        best_match = (len(root_norm), db_file.stem, root_raw)
        if best_match is not None:
            return best_match[1], best_match[2]

        # 2. Ancestor directory segment match (walks up nested path like D:\MINECRAFT\server\mods -> minecraft)
        for raw in candidates:
            p = Path(raw.strip())
            if _is_excluded_path(p):
                continue
            cur = p
            for _ in range(6):
                seg_slug = sanitize_project_slug(cur.name)
                if seg_slug and seg_slug in existing_slugs:
                    return existing_slugs[seg_slug].stem, str(cur)
                if cur.parent == cur:
                    break
                cur = cur.parent
        return None

    def list_project_dbs(self) -> List[Dict[str, Any]]:
        if not self.projects_dir.is_dir():
            return []
        out: List[Dict[str, Any]] = []
        for db_file in sorted(self.projects_dir.glob("*.db")):
            slug = db_file.stem
            pstore = InstinctStore(db_file)
            st = pstore.stats()
            meta = _read_project_meta(pstore)
            out.append(
                {
                    "slug": slug,
                    "db_path": str(db_file),
                    "root_path": meta.get("root_path", ""),
                    "active": st["active"],
                    "hard_guards": st["hard_guards"],
                    "archived": st["archived"],
                    "db_bytes": st["db_bytes"],
                }
            )
        out.sort(key=lambda r: (-r["active"], r["slug"]))
        return out

    def migrate_legacy_project_scopes(self) -> Dict[str, int]:
        """Move legacy ``scope='project:<slug>'`` rows out of global DB into ``projects/<slug>.db``."""
        moved: Dict[str, int] = {}
        with self.global_store._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM instincts WHERE lower(scope) LIKE 'project:%'"
            ).fetchall()
        if not rows:
            return moved

        by_slug: Dict[str, List[Any]] = {}
        for row in rows:
            raw_slug = str(row["scope"]).split(":", 1)[1]
            slug = sanitize_project_slug(raw_slug)
            if not slug:
                continue
            by_slug.setdefault(slug, []).append(row)

        for slug, group in by_slug.items():
            pstore, _ = self.ensure_project_db(slug)
            with pstore._connect() as pconn:
                for row in group:
                    pconn.execute(
                        """
                        INSERT OR REPLACE INTO instincts (
                            id, scope, domain, triggers, path_triggers, action,
                            confidence, hard_guard, guard_tools, guard_ext,
                            guard_regex, guard_allow_regex, evidence,
                            hits, last_triggered, created_at, updated_at, archived
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["id"],
                            f"project:{slug}",
                            row["domain"],
                            row["triggers"],
                            row["path_triggers"],
                            row["action"],
                            float(row["confidence"]),
                            int(row["hard_guard"]),
                            row["guard_tools"],
                            row["guard_ext"],
                            row["guard_regex"],
                            row["guard_allow_regex"],
                            row["evidence"],
                            int(row["hits"]),
                            float(row["last_triggered"]),
                            float(row["created_at"]),
                            float(row["updated_at"]),
                            int(row["archived"]),
                        ),
                    )
            doc = pstore.doctor()
            if not doc["ok"]:
                raise RuntimeError(f"Migration verification failed for {slug}: {doc['issues']}")
            moved[slug] = len(group)

        with self.global_store._connect() as conn:
            for slug, group in by_slug.items():
                if slug not in moved:
                    continue
                for row in group:
                    conn.execute("DELETE FROM instincts WHERE id = ?", (row["id"],))
        return moved

    def global_domain_catalog(self) -> List[Dict[str, Any]]:
        """Return global active domains with rule & hard-guard counts."""
        return self.global_store.domain_catalog(scope_filter="global")

    def extract_domain_tokens(self, text: str) -> List[str]:
        """Extract high-specificity global domain & Tier-3 anchor tech tokens from text."""
        if not text:
            return []
        lower = text.lower()
        vocab: Set[str] = set(CARRYABLE_ECOSYSTEM_TOKENS)
        for row in self.global_domain_catalog():
            dom = row["domain"].lower().strip()
            if len(dom) >= 3 and dom not in GENERIC_STOP_TOKENS and _trigger_tier(dom) >= 2:
                vocab.add(dom)
        # Include Tier-3 anchors + non-ambiguous carryable Tier-2 ecosystems from active global rules
        with self.global_store._connect() as conn:
            for r in conn.execute(
                "SELECT triggers FROM instincts WHERE archived = 0 AND scope = 'global'"
            ).fetchall():
                for trig in _split_csv(str(r["triggers"] or "")):
                    tl = trig.lower()
                    if (
                        len(tl) >= 3
                        and tl not in GENERIC_STOP_TOKENS
                        and (_trigger_tier(tl) == 3 or tl in CARRYABLE_ECOSYSTEM_TOKENS)
                        and _ASCII_TOKEN_RE.fullmatch(tl)
                    ):
                        vocab.add(tl)

        found: List[str] = []
        for tok in sorted(vocab):
            if _trigger_matches(lower, tok):
                found.append(tok)
        return found

    def count_distinct_domains_for_tokens(self, tokens: Sequence[str]) -> int:
        """Return number of distinct global domains matched by ``tokens`` (detects multi-domain audits/overviews)."""
        if not tokens:
            return 0
        matched = self.global_store.query_by_topics(tokens, scope_filter="global", limit=50)
        # Group related domains like colab + colab-comfyui + comfyui + gpu-deploy into coarse families
        families: Set[str] = set()
        for inst in matched:
            dom = inst.domain.lower()
            if any(k in dom for k in ("colab", "comfyui", "gpu")):
                families.add("colab-gpu-comfyui")
            elif dom.startswith("windows"):
                families.add("windows")
            elif dom.startswith("frontend"):
                families.add("frontend")
            elif dom.startswith("linux"):
                families.add("linux")
            else:
                families.add(dom)
        return len(families)

    def list_all_hard_guards(
        self,
        *,
        project_slug: str = "",
        tool_name: str = "*",
        min_confidence: float = 0.85,
    ) -> List[Instinct]:
        """Return active hard-guards from active project DB (if any) + global DB."""
        seen: Set[str] = set()
        combined: List[Instinct] = []
        if project_slug:
            pstore = self.open_project_db(project_slug)
            if pstore is not None:
                for inst in pstore.list_hard_guards(tool_name=tool_name, min_confidence=min_confidence):
                    if inst.id not in seen:
                        seen.add(inst.id)
                        combined.append(inst)
        for inst in self.global_store.list_hard_guards(tool_name=tool_name, min_confidence=min_confidence):
            if inst.scope.lower() != "global":
                continue
            if inst.id not in seen:
                seen.add(inst.id)
                combined.append(inst)
        return combined

    def format_memory_map(
        self,
        *,
        project_slug: str = "",
        project_created: bool = False,
        workspace_hint: str = "",
    ) -> str:
        """Compact constant-size (~280 char) L2+L3 live memory index for SessionStart."""
        parts: List[str] = ["[INSTINCT MEMORY MAP — 4-Layer SQLite (zero Markdown bloat)]"]
        if project_slug:
            pstore = self.open_project_db(project_slug)
            if pstore is not None:
                st = pstore.stats()
                state_tag = "NEW DB initialized" if project_created else f"{st['active']} rules, {st['hard_guards']} hard-guards"
                parts.append(f"- L2 Project DB [{project_slug}]: {state_tag}")
        catalog = self.global_domain_catalog()
        if catalog:
            top_doms = ", ".join(
                f"{r['domain']}({r['count']}" + (f"/{r['hard_guards']}hg)" if r["hard_guards"] else ")")
                for r in catalog[:10]
            )
            parts.append(f"- L3 Global Domains: {top_doms}")
        ws_arg = f' --workspace "{workspace_hint}"' if workspace_hint else ""
        parts.append(
            f"- Pre-flight (skill 'instinct'): before planning/coding/writing scripts, run: "
            f'`{_cli_invocation()} brief{ws_arg} --topics "<domains>"`'
        )
        return "\n".join(parts)

    def build_brief(
        self,
        *,
        project_slug: str = "",
        workspace_paths: Sequence[str] = (),
        cwd: str = "",
        topics: Sequence[str] = (),
        limit: int = 30,
        auto_init_project: bool = True,
    ) -> Dict[str, Any]:
        """Pull full L2 Project DB + L3 Global domain rules for proactive pre-flight briefing."""
        resolved_slug = sanitize_project_slug(project_slug)
        resolved_root = ""
        if not resolved_slug:
            ident = resolve_project_identity(workspace_paths, cwd)
            if ident is not None:
                resolved_slug, resolved_root = ident

        project_created = False
        project_rules: List[Instinct] = []
        project_total = 0
        if resolved_slug:
            if auto_init_project and resolved_root:
                pstore, project_created = self.ensure_project_db(resolved_slug, resolved_root)
            else:
                pstore = self.open_project_db(resolved_slug)
            if pstore is not None:
                all_proj = pstore.list_all(include_archived=False)
                project_total = len(all_proj)
                if topics:
                    matched_proj = pstore.query_by_topics(topics, limit=limit)
                    # Always include project hard-guards even if not matched by narrow topic
                    hg_proj = [i for i in all_proj if i.hard_guard]
                    by_id = {i.id: i for i in hg_proj}
                    for i in matched_proj:
                        by_id.setdefault(i.id, i)
                    # If project is compact (<= limit), include remaining high-confidence mistakes too
                    if len(all_proj) <= limit:
                        for i in all_proj:
                            by_id.setdefault(i.id, i)
                    project_rules = sorted(
                        by_id.values(),
                        key=lambda i: (1 if i.hard_guard else 0, i.confidence, i.hits),
                        reverse=True,
                    )[:limit]
                else:
                    project_rules = sorted(
                        all_proj,
                        key=lambda i: (1 if i.hard_guard else 0, i.confidence, i.hits),
                        reverse=True,
                    )[:limit]

        global_rules: List[Instinct] = []
        if topics:
            global_rules = self.global_store.query_by_topics(topics, scope_filter="global", limit=limit)
        else:
            # No topics specified -> still surface global hard-guards? Keep brief tight: show catalog only
            global_rules = []

        return {
            "project_slug": resolved_slug,
            "project_root": resolved_root,
            "project_created": project_created,
            "project_total": project_total,
            "project_rules": project_rules,
            "topics": [t.strip() for t in topics if t.strip()],
            "global_rules": global_rules,
            "global_domains": self.global_domain_catalog(),
        }

    def promote_from_project(self, project_slug: str, instinct_id: str, note: str = "") -> Optional[Instinct]:
        """Promote a proven instinct from ``projects/<slug>.db`` to global ``instincts.db``."""
        pstore = self.open_project_db(project_slug)
        if pstore is None:
            return None
        src = pstore.get(instinct_id)
        if src is None:
            return None
        tag = note or f"promoted from project:{sanitize_project_slug(project_slug)}"
        new_ev = f"{src.evidence} | {tag}"[-1000:] if src.evidence else tag
        promoted = self.global_store.upsert(
            instinct_id=src.id,
            scope="global",
            domain=src.domain,
            triggers=src.triggers,
            path_triggers=src.path_triggers,
            action=src.action,
            confidence=src.confidence,
            hard_guard=src.hard_guard,
            guard_tools=src.guard_tools,
            guard_ext=src.guard_ext,
            guard_regex=src.guard_regex,
            guard_allow_regex=src.guard_allow_regex,
            evidence=new_ev,
        )
        pstore.set_archived(instinct_id, True)
        return promoted

    def has_recent_project_write(self, since_ts: float, project_slug: str = "") -> bool:
        """Return True if the active project DB (or any recently-modified L2 project DB) had an instinct upsert >= since_ts."""
        candidates: List[Path] = []
        if project_slug:
            clean = sanitize_project_slug(project_slug)
            if clean:
                p = self.projects_dir / f"{clean}.db"
                if p.is_file():
                    candidates.append(p)
        elif self.projects_dir.is_dir():
            for db_file in self.projects_dir.glob("*.db"):
                try:
                    # Check main db or WAL file mtime to avoid opening untouched project DBs
                    wal_file = db_file.with_name(db_file.name + "-wal")
                    latest_mtime = db_file.stat().st_mtime
                    if wal_file.is_file():
                        latest_mtime = max(latest_mtime, wal_file.stat().st_mtime)
                    if latest_mtime >= since_ts - 2.0:
                        candidates.append(db_file)
                except OSError:
                    continue

        for db_file in candidates:
            try:
                pstore = InstinctStore(db_file)
                with pstore._connect() as pconn:
                    latest_p = pconn.execute("SELECT MAX(updated_at) FROM instincts").fetchone()[0]
                if latest_p is not None and float(latest_p) >= float(since_ts):
                    return True
            except Exception:
                continue
        return False

    def doctor_all(self) -> Dict[str, Any]:
        """Audit global DB + every isolated per-project DB."""
        report = self.global_store.doctor()
        project_reports: List[Dict[str, Any]] = []
        for info in self.list_project_dbs():
            pstore = InstinctStore(Path(info["db_path"]))
            pdoc = pstore.doctor()
            project_reports.append(
                {
                    "slug": info["slug"],
                    "ok": pdoc["ok"],
                    "stats": pdoc["stats"],
                    "issues": pdoc["issues"],
                    "warnings": pdoc.get("warnings", []),
                }
            )
            if not pdoc["ok"]:
                report["ok"] = False
                for iss in pdoc["issues"]:
                    report["issues"].append(f"[project:{info['slug']}] {iss}")
            for warn in pdoc.get("warnings") or []:
                report.setdefault("warnings", []).append(f"[project:{info['slug']}] {warn}")
        report["projects"] = project_reports
        return report
