#!/usr/bin/env python3
"""Fail-open Antigravity lifecycle hook entrypoint for the Native Instinct Engine.

Invoked by ~/.gemini/config/hooks.json via:
  python -X utf8 instinct/instinct_hook.py pre-invocation|pre-tool|post-tool
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from reflex import (  # noqa: E402
    handle_post_tool,
    handle_pre_invocation,
    handle_pre_tool,
    handle_session_start,
    handle_stop,
)
from store import DEFAULT_DB_PATH, InstinctStore  # noqa: E402

ERROR_LOG = DEFAULT_DB_PATH.parent / "instinct_errors.log"


def _safe_fallback(event: str) -> dict:
    if event in ("pre-tool", "stop"):
        return {"decision": "allow"}
    if event == "session-start":
        return {"injectSteps": []}
    if event == "pre-invocation":
        return {"injectSteps": [], "terminationBehavior": ""}
    return {}


def _log_error(event: str, exc: BaseException) -> None:
    try:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ERROR_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"=== hook={event} error={exc!r} ===\n")
            fh.write(traceback.format_exc() + "\n")
    except OSError:
        pass


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    event = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}

        store = InstinctStore(DEFAULT_DB_PATH)
        if event == "session-start":
            out = handle_session_start(store, payload)
        elif event == "pre-invocation":
            out = handle_pre_invocation(store, payload)
        elif event == "pre-tool":
            out = handle_pre_tool(store, payload)
        elif event == "post-tool":
            out = handle_post_tool(store, payload)
        elif event == "stop":
            out = handle_stop(store, payload)
        else:
            out = _safe_fallback(event)
    except Exception as exc:
        _log_error(event, exc)
        out = _safe_fallback(event)

    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
