"""Lightweight zero-dependency ECC Hookify declarative rule loader.

Loads Markdown rule files matching `hookify.*.local.md` from:
  - ~/.gemini/config/hookify/
  - <workspace>/.gemini/
  - <workspace>/.claude/

Rule format (identical to ECC /hookify):
---
name: block-force-push
enabled: true
event: bash|file|stop|prompt|all
action: block|warn
pattern: "git push.*--force"
---
Message shown when rule triggers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

GLOBAL_HOOKIFY_DIR = Path.home() / ".gemini" / "config" / "hookify"


@dataclass(frozen=True)
class HookifyRule:
    name: str
    event: str  # prompt | bash | file | stop | all
    action: str  # block | warn
    pattern: str
    message: str
    source: str


def _parse_rule_file(path: Path) -> HookifyRule | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    m = re.match(r"^\s*---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", raw, re.DOTALL)
    if not m:
        return None

    fm_text, body = m.group(1), m.group(2).strip()
    meta: dict[str, str] = {}
    for line in fm_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        meta[k.strip().lower()] = val

    if meta.get("enabled", "true").lower() in ("false", "0", "no", "off"):
        return None

    pattern = meta.get("pattern", "").strip()
    if not pattern:
        return None
    try:
        re.compile(pattern)
    except re.error:
        return None

    event = meta.get("event", "all").lower()
    if event not in ("prompt", "bash", "file", "stop", "all"):
        event = "all"
    action = meta.get("action", "warn").lower()
    if action not in ("block", "warn"):
        action = "warn"

    name = meta.get("name") or path.stem
    return HookifyRule(
        name=name,
        event=event,
        action=action,
        pattern=pattern,
        message=body or f"Matched hookify rule '{name}'.",
        source=str(path),
    )


def load_hookify_rules(
    workspace_paths: Sequence[str],
    global_dir: Path | None = None,
) -> List[HookifyRule]:
    dirs: List[Path] = []
    gdir = global_dir if global_dir is not None else GLOBAL_HOOKIFY_DIR
    if gdir.is_dir():
        dirs.append(gdir)

    seen_dirs = {str(d).lower() for d in dirs}
    for raw_ws in workspace_paths:
        ws = Path(raw_ws)
        for sub in (".gemini", ".claude"):
            cand = ws / sub
            key = str(cand).lower()
            if key not in seen_dirs and cand.is_dir():
                seen_dirs.add(key)
                dirs.append(cand)

    rules: List[HookifyRule] = []
    for d in dirs:
        try:
            for fp in sorted(d.glob("hookify.*.local.md")):
                rule = _parse_rule_file(fp)
                if rule is not None:
                    rules.append(rule)
        except OSError:
            continue
    return rules


def match_hookify_rules(rules: Sequence[HookifyRule], event: str, text: str) -> List[HookifyRule]:
    if not rules or not text:
        return []
    matched: List[HookifyRule] = []
    for r in rules:
        if r.event != "all" and r.event != event:
            continue
        try:
            if re.search(r.pattern, text, re.IGNORECASE | re.MULTILINE):
                matched.append(r)
        except re.error:
            continue
    return matched
