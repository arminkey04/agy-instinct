"""Transcript inspection and fenced code-block hard-guard evaluator.

Closes two structural blind spots in the Antigravity Native Instinct Engine:
1. Supplies newly emitted assistant text from ``transcriptPath`` to
   ``PreInvocation`` so cross-turn tech-stack keywords introduced by the
   assistant (e.g. ComfyUI, cloudflared) participate in recall.
2. Scans executable fenced code blocks in the assistant's current-turn reply
   during ``Stop`` against active ``hard_guard`` regexes so scripts pasted in
   chat replies cannot bypass ``PreToolUse`` guards.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from store import Instinct, InstinctStore, _split_csv

TAIL_READ_BYTES = 512 * 1024
ASSISTANT_SNIPPET_LIMIT = 1500
BLOCK_SEPARATOR = "\n\x1e\n"

NON_CODE_FENCE_LANGS = {
    "text",
    "txt",
    "plain",
    "plaintext",
    "markdown",
    "md",
    "diff",
    "patch",
    "log",
    "output",
    "mermaid",
    "csv",
}

FENCE_LANG_TO_EXT = {
    "bash": ".sh",
    "sh": ".sh",
    "zsh": ".sh",
    "shell": ".sh",
    "shellsession": ".sh",
    "console": ".sh",
    "python": ".py",
    "py": ".py",
    "python3": ".py",
    "powershell": ".ps1",
    "ps1": ".ps1",
    "pwsh": ".ps1",
    "cmd": ".bat",
    "bat": ".bat",
    "batch": ".bat",
    "yaml": ".yaml",
    "yml": ".yaml",
    "json": ".json",
    "toml": ".toml",
    "ini": ".ini",
    "dockerfile": ".dockerfile",
    "docker": ".dockerfile",
}

_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\r\n]*)$")


def _resolve_transcript_file(transcript_path: str) -> Optional[Path]:
    if not transcript_path:
        return None
    p = Path(transcript_path)
    full_sibling = p.parent / "transcript_full.jsonl"
    try:
        if full_sibling.is_file():
            return full_sibling
        if p.is_file():
            return p
    except OSError:
        return None
    return None


def _tail_jsonl_records(path: Path, max_bytes: int = TAIL_READ_BYTES) -> List[Dict[str, Any]]:
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            offset = max(0, size - max_bytes)
            if offset > 0:
                fh.seek(offset)
            raw = fh.read()
    except OSError:
        return []

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]

    records: List[Dict[str, Any]] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def read_latest_assistant_after_step(transcript_path: str, after_step: int) -> Tuple[str, int]:
    """Return (latest_assistant_content_snippet, step_index) strictly after ``after_step``."""
    target = _resolve_transcript_file(transcript_path)
    if target is None:
        return "", after_step

    records = _tail_jsonl_records(target)
    for rec in reversed(records):
        if rec.get("type") != "PLANNER_RESPONSE":
            continue
        content = rec.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        step_idx = rec.get("step_index")
        try:
            step_num = int(step_idx)
        except (TypeError, ValueError):
            step_num = after_step + 1
        if step_num <= after_step:
            return "", after_step
        return content.strip()[:ASSISTANT_SNIPPET_LIMIT], step_num
    return "", after_step


def read_current_turn_assistant_text(transcript_path: str) -> str:
    """Return the latest PLANNER_RESPONSE content emitted after the last USER_INPUT."""
    target = _resolve_transcript_file(transcript_path)
    if target is None:
        return ""

    records = _tail_jsonl_records(target)
    for rec in reversed(records):
        rec_type = rec.get("type")
        if rec_type == "USER_INPUT":
            break
        if rec_type == "PLANNER_RESPONSE":
            content = rec.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


def extract_fenced_code_blocks(markdown_text: str) -> List[Tuple[str, str]]:
    """Extract executable fenced code blocks as (normalized_lang, body) pairs."""
    if not markdown_text:
        return []

    blocks: List[Tuple[str, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    buf: List[str] = []

    for line in markdown_text.splitlines():
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                marker, info = m.group(1), m.group(2).strip()
                if marker[0] == "`" and "`" in info:
                    continue
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_lang = info.split()[0].lower() if info else ""
                buf = []
        else:
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            ):
                if fence_lang not in NON_CODE_FENCE_LANGS:
                    body = "\n".join(buf)
                    if body.strip():
                        blocks.append((fence_lang, body))
                in_fence = False
                buf = []
            else:
                buf.append(line)

    return blocks


def _fence_ext_matches(fence_lang: str, guard_ext: str) -> bool:
    exts = _split_csv(guard_ext.lower())
    if not exts or "*" in exts:
        return True
    if not fence_lang:
        return True
    mapped = FENCE_LANG_TO_EXT.get(fence_lang, f".{fence_lang}")
    return mapped in exts


def evaluate_output_hard_guards(
    store: InstinctStore,
    conv_id: str,
    markdown_text: str,
    ws_paths: Sequence[str],
    active_scopes: Set[str],
    guards: Optional[Sequence[Instinct]] = None,
) -> Optional[Dict[str, Any]]:
    """Scan executable fenced code blocks in assistant output against hard-guards.

    Returns a Stop-hook ``continue`` decision dict on the first unmitigated
    violation (one-shot per conversation + violation signature), or ``None``.
    """
    blocks = extract_fenced_code_blocks(markdown_text)
    if not blocks:
        return None

    active_guards = list(guards) if guards is not None else store.list_hard_guards(tool_name="*", min_confidence=0.85)
    if not active_guards:
        return None

    ws_lower = " ".join(ws_paths).lower()
    violations = []
    for inst in active_guards:
        scope_lower = inst.scope.lower()
        if scope_lower.startswith("project:") and scope_lower not in active_scopes:
            slug = scope_lower.split(":", 1)[1]
            if slug not in ws_lower:
                continue

        matching_bodies = [body for lang, body in blocks if _fence_ext_matches(lang, inst.guard_ext)]
        if not matching_bodies:
            continue

        joined = BLOCK_SEPARATOR.join(matching_bodies)
        try:
            # If the reply itself includes an allowed/fixed pattern in matching code blocks,
            # respect the escape hatch (avoids false positives on before/after explanations).
            if inst.guard_allow_regex and re.search(inst.guard_allow_regex, joined, re.IGNORECASE | re.MULTILINE):
                continue

            violating_body = ""
            for body in matching_bodies:
                if re.search(inst.guard_regex, body, re.IGNORECASE | re.MULTILINE):
                    violating_body = body
                    break
            if not violating_body and len(matching_bodies) > 1:
                if re.search(inst.guard_regex, joined, re.IGNORECASE | re.MULTILINE):
                    violating_body = joined
        except re.error:
            continue

        if violating_body:
            violations.append(inst)

    if not violations:
        return None

    reply_sig = hashlib.sha256(markdown_text[:4000].encode("utf-8")).hexdigest()[:12]
    if not store.mark_session_flag(conv_id, f"__stop_outguard__:{reply_sig}"):
        return None

    lines = []
    for inst in violations:
        store.record_guard_block(conv_id, inst.id)
        lines.append(f"- [{inst.id} (conf={inst.confidence:.2f})] {inst.action}")

    return {
        "decision": "continue",
        "reason": (
            "[INSTINCT OUTPUT-GUARD] Executable fenced code block(s) in your reply violated "
            f"{len(violations)} hard-guard rule(s):\n"
            + "\n".join(lines)
            + "\nImmediately emit a corrected code block fixing every violation above before finishing."
        ),
    }
