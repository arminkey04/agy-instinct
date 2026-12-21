"""ECC-inspired GateGuard fact-forcing PreToolUse gate for Antigravity.

Core principle (from ECC GateGuard):
- LLM self-evaluation ("are you sure?") does not work.
- Denying the first uninvestigated edit/write/side-effecting command and
  demanding concrete facts forces real inspection before mutation.
- Prior read_file / read-only command probes grant investigation credit so
  well-researched turns incur zero friction (except sensitive targets &
  destructive commands, which are never exempted).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional

from store import InstinctStore

INVESTIGATED_MARKER = "__investigated__"
BASE_DIR_NORM = Path(__file__).resolve().parent.as_posix().lower().rstrip("/")

CODE_AND_CONFIG_EXTS = frozenset(
    {
        ".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
        ".go", ".rs", ".java", ".kt", ".cs", ".c", ".h", ".cpp", ".hpp",
        ".sh", ".bash", ".zsh", ".ps1", ".psm1", ".bat", ".cmd", ".rb",
        ".json", ".yaml", ".yml", ".toml", ".ini", ".env",
    }
)

SENSITIVE_SEGMENTS = frozenset(
    {
        "auth", "authn", "authz", "security", "secrets",
        "payment", "payments", "billing", "migrations",
    }
)

SENSITIVE_BASENAME_RE = re.compile(
    r"^(?:\.env(?:\..+)?|\.netrc|\.pgpass|id_rsa.*|id_ed25519.*|id_ecdsa.*|id_dsa.*|credentials.*|secrets\..+)$"
    r"|\.(?:pem|key|p12|pfx)$",
    re.IGNORECASE,
)

DESTRUCTIVE_CMD_RE = re.compile(
    r"\brm\s+-[a-z]*r[a-z]*f\b|\brm\s+-[a-z]*f[a-z]*r\b"
    r"|\bRemove-Item\b[^\n;]*(?:-Recurse[^\n;]*-Force|-Force[^\n;]*-Recurse)"
    r"|\bgit\s+reset\s+--hard\b|\bgit\s+push\b[^\n;]*(?:--force\b|-f\b)"
    r"|\bgit\s+clean\s+-[a-z]*f"
    r"|\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA)|TRUNCATE\s+TABLE)\b"
    r"|\bFormat-Volume\b|\bcolab(?:\.exe)?\s+stop\s+--all\b|\bicacls\b[^\n;]*/reset\b"
    r"|\b(?:del|erase)\s+/[a-z]*[sqf]|\brd\s+/s\s+/q\b",
    re.IGNORECASE,
)

# Conservative mutation markers that disqualify a command from read-only credit.
MUTATION_SIGNAL_RE = re.compile(
    r"(?:^|[^2])>>?(?!\s*(?:/dev/null|\$null|nul\b|&1))"
    r"|\b(?:tee|Set-Content|Add-Content|Out-File|Remove-Item|New-Item|Copy-Item|Move-Item|Rename-Item|mkdir|md|rm|mv|cp|chmod|chown|touch)\b"
    r"|\b(?:pip|pip3|uv\s+tool|uv\s+pip|npm|pnpm|yarn|winget|choco|scoop|apt|apt-get|brew|cargo)\s+(?:install|uninstall|add|remove|upgrade|update)\b"
    r"|\bgit\s+(?:commit|push|pull|merge|rebase|reset|checkout|switch|clean|tag|cherry-pick)\b"
    r"|\b(?:colab(?:\.exe)?)\s+(?:new|stop|restart-kernel|upload|rm|install|logout)\b"
    r"|\b(?:nohup|Start-Process|docker\s+(?:run|rm|stop|kill)|kubectl\s+(?:apply|delete|patch)|sudo)\b"
    r"|\bfind\b[^\n;]*(?:-exec\b|-delete\b)",
    re.IGNORECASE,
)

READONLY_HEAD_RE = re.compile(
    r"^\s*(?:Get-ChildItem|Get-Content|Select-String|Get-Location|Get-Command|Get-ItemProperty|Get-Item|Test-Path|Format-Table|Format-List|Write-Host"
    r"|ls|dir|pwd|cat|type|head|tail|wc|grep|rg|find|fd|tree|stat|file|which|where(?:\.exe)?"
    r"|git\s+(?:status|log|diff|show|branch|rev-parse|ls-files|remote)"
    r"|colab(?:\.exe)?\s+(?:sessions|status|usage|version|help|readme|skill|whoami|url)"
    r"|python(?:3)?(?:\.exe)?\s+(?:-X\s+utf8\s+)?(?:-m\s+py_compile|[^\n;]*instinct_cli\.py\s+(?:status|brief|domains|recall|observations|acks|doctor|projects|test-guard)))\b",
    re.IGNORECASE,
)


def is_sensitive_path(file_path: str) -> bool:
    if not file_path:
        return False
    norm = file_path.replace("\\", "/").lower()
    if "/.github/workflows/" in norm:
        return True
    p = Path(norm)
    if SENSITIVE_BASENAME_RE.search(p.name):
        return True
    parent_segments = {part.lower() for part in p.parts[:-1]}
    return bool(parent_segments & SENSITIVE_SEGMENTS)


def is_destructive_command(cmd: str) -> bool:
    return bool(cmd and DESTRUCTIVE_CMD_RE.search(cmd))


def is_readonly_command(cmd: str) -> bool:
    if not cmd or not cmd.strip():
        return True
    if is_destructive_command(cmd) or MUTATION_SIGNAL_RE.search(cmd):
        return False
    segments = [seg.strip() for seg in re.split(r"[;&|]+", cmd) if seg.strip()]
    if not segments:
        return False
    return any(READONLY_HEAD_RE.search(seg) for seg in segments)


def _is_engine_self_call(tool_name: str, file_path: str, body: str) -> bool:
    norm = file_path.replace("\\", "/").lower()
    if "/.gemini/config/instinct/" in norm or norm.startswith(BASE_DIR_NORM + "/"):
        return True
    if tool_name == "run_command" and "instinct_cli.py" in body:
        return True
    return False


def _path_gate_key(prefix: str, file_path: str) -> str:
    norm = file_path.replace("\\", "/").lower()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    return f"__gg_{prefix}__:{digest}"


def mark_path_gated(store: InstinctStore, conv_id: str, file_path: str) -> None:
    if not conv_id or not file_path:
        return
    store.mark_session_flag(conv_id, _path_gate_key("path", file_path))


def record_investigation(store: InstinctStore, conv_id: str, tool_name: str, file_path: str, body: str) -> None:
    if not conv_id:
        return
    if tool_name == "read_file" and file_path:
        store.record_read(conv_id, f"file:{file_path}")
        store.record_read(conv_id, INVESTIGATED_MARKER)
    elif tool_name == "run_command" and is_readonly_command(body):
        store.record_read(conv_id, INVESTIGATED_MARKER)


def evaluate_gateguard(
    store: InstinctStore,
    conv_id: str,
    tool_name: str,
    file_path: str,
    body: str,
) -> Optional[Dict[str, Any]]:
    """Evaluate ECC GateGuard rules. Returns a deny/ask dict or None (allow)."""
    if not conv_id or _is_engine_self_call(tool_name, file_path, body):
        return None

    # 1. Destructive command gate (NEVER exempted by prior reads).
    if tool_name == "run_command" and is_destructive_command(body):
        cmd_sig = hashlib.sha256(re.sub(r"\s+", " ", body.strip()).encode("utf-8")).hexdigest()[:12]
        block_num = store.record_guard_block(conv_id, f"gg:destructive:{cmd_sig}")
        decision = "deny" if block_num == 1 else "ask"
        return {
            "decision": decision,
            "reason": (
                "[GATEGUARD: DESTRUCTIVE COMMAND] Before running this destructive command, present:\n"
                "1. Exact files/resources it modifies or deletes;\n"
                "2. A 1-line rollback procedure;\n"
                "3. Confirmation against the user's verbatim instruction."
            ),
        }

    # 2. Sensitive target gate (NEVER exempted by prior reads).
    if tool_name in ("write_file", "edit_file") and is_sensitive_path(file_path):
        key = _path_gate_key("sensitive", file_path)
        if store.mark_session_flag(conv_id, key):
            mark_path_gated(store, conv_id, file_path)
            return {
                "decision": "deny",
                "reason": (
                    f"[GATEGUARD: SENSITIVE TARGET] '{Path(file_path).name}' is a security/billing/credential target "
                    "(prior-read credit does NOT apply). Present:\n"
                    "1. All callers/importers and exact security impact;\n"
                    "2. Confirmation no plaintext secrets/tokens are written;\n"
                    "3. User's verbatim instruction, then retry."
                ),
            }
        return None

    # 3. Unread edit_file gate (code/config files must be read_file'd before editing).
    if tool_name == "edit_file" and file_path:
        suffix = Path(file_path).suffix.lower()
        name = Path(file_path).name.lower()
        if suffix in CODE_AND_CONFIG_EXTS and not (name.startswith("test_") and suffix == ".py"):
            if not store.has_read(conv_id, f"file:{file_path}"):
                if store.mark_session_flag(conv_id, _path_gate_key("path", file_path)):
                    return {
                        "decision": "deny",
                        "reason": (
                            f"[GATEGUARD: READ-BEFORE-EDIT] Read '{Path(file_path).name}' via read_file before editing it, "
                            "verify callers/affected public APIs, and retry."
                        ),
                    }
        return None

    # 4. Unprobed write_file gate (creating new code before any read/probe in this session).
    if tool_name == "write_file" and file_path:
        suffix = Path(file_path).suffix.lower()
        name = Path(file_path).name.lower()
        if suffix in CODE_AND_CONFIG_EXTS and not (name.startswith("test_") and suffix == ".py"):
            if not store.has_read(conv_id, INVESTIGATED_MARKER):
                if store.mark_session_flag(conv_id, _path_gate_key("path", file_path)):
                    return {
                        "decision": "deny",
                        "reason": (
                            f"[GATEGUARD: PROBE-BEFORE-WRITE] No prior read/probe in this session before creating '{Path(file_path).name}'. "
                            "Check existing files / REGISTRY.md / native paths first to confirm no duplicate or native solution exists, then retry."
                        ),
                    }
        return None

    # 5. First non-read-only command gate (once per session when zero prior investigation).
    if tool_name == "run_command" and not is_readonly_command(body):
        if not store.has_read(conv_id, INVESTIGATED_MARKER):
            if store.mark_session_flag(conv_id, "__gg_routine_bash__"):
                return {
                    "decision": "deny",
                    "reason": (
                        "[GATEGUARD: PROBE-BEFORE-ACT] First side-effecting command with zero prior read/probe in this session. "
                        "Inspect local configs/tools/endpoints first and state what this command mutates or verifies, then retry."
                    ),
                }
        return None

    return None
