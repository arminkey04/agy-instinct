#!/usr/bin/env python3
"""Cross-platform installer for the Antigravity `agy-instinct` v0.2.0 plugin.

Supports Windows, macOS, and Linux using Python 3.8+ standard library only.
- Installs the native Antigravity plugin into ~/.gemini/config/plugins/agy-instinct/
- Initializes persistent 4-layer SQLite storage under ~/.gemini/config/instinct/
  (global instincts.db + isolated projects/ directory) without overwriting user data
- Pins the verified host Python command in hooks.json (all 5 lifecycle hooks)
- Optionally migrates legacy project:* rows into isolated projects/<slug>.db files
- Runs full unit tests + live 5-hook shell smoke tests before finishing
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VERSION = "0.2.0"
MIN_PYTHON = (3, 8)
PLUGIN_DIR_NAME = "agy-instinct"
HOOK_GROUP_NAME = "native-instinct-engine"

BUNDLE_ENTRIES = (
    "plugin.json",
    "hooks.json",
    "LICENSE",
    "README.md",
    "README.zh-CN.md",
    "assets",
    "rules",
    "skills",
    "instinct",
)


def _check_environment() -> None:
    if sys.version_info < MIN_PYTHON:
        raise SystemExit(
            f"[ERR] Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required "
            f"(found {sys.version_info.major}.{sys.version_info.minor})."
        )
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts5_check USING fts5(content);")
    except sqlite3.OperationalError as exc:
        raise SystemExit(f"[ERR] Python sqlite3 lacks FTS5 support: {exc}") from exc
    finally:
        conn.close()


def _probe_python_cmd(cmd: str) -> bool:
    """Return True iff `cmd` invokes a real Python >= 3.8 (filters Windows Store stubs & Python 2)."""
    try:
        proc = subprocess.run(
            [cmd, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return False
        parts = proc.stdout.strip().split(".")
        if len(parts) < 2:
            return False
        return (int(parts[0]), int(parts[1])) >= MIN_PYTHON
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _resolve_hook_python_prefix(portable_hooks: bool) -> Tuple[str, str]:
    if portable_hooks:
        return ("portable-fallback", "")

    candidates = ("python", "python3") if os.name == "nt" else ("python3", "python")
    for cand in candidates:
        if _probe_python_cmd(cand):
            return (f"PATH:{cand}", cand)

    exe = str(Path(sys.executable).resolve())
    quoted = f'"{exe}"' if os.name == "nt" else shlex.quote(exe)
    return (f"abs:{exe}", quoted)


def _build_hooks_json(python_prefix: str) -> Dict[str, object]:
    def _cmd(event: str) -> str:
        if not python_prefix:
            return (
                f"python -X utf8 instinct/instinct_hook.py {event} || "
                f"python3 -X utf8 instinct/instinct_hook.py {event}"
            )
        return f"{python_prefix} -X utf8 instinct/instinct_hook.py {event}"

    return {
        HOOK_GROUP_NAME: {
            "enabled": True,
            "SessionStart": [
                {"type": "command", "command": _cmd("session-start"), "timeout": 5}
            ],
            "PreInvocation": [
                {"type": "command", "command": _cmd("pre-invocation"), "timeout": 5}
            ],
            "PreToolUse": [
                {
                    "matcher": "write_file|edit_file|run_command",
                    "hooks": [{"type": "command", "command": _cmd("pre-tool"), "timeout": 5}],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": "read_file|write_file|edit_file|run_command",
                    "hooks": [{"type": "command", "command": _cmd("post-tool"), "timeout": 5}],
                }
            ],
            "Stop": [
                {"type": "command", "command": _cmd("stop"), "timeout": 5}
            ],
        }
    }


def _ignore_copy(_dir: str, names: List[str]) -> List[str]:
    ignored: List[str] = []
    for name in names:
        if name in ("__pycache__", ".DS_Store", "Thumbs.db", ".git", "projects"):
            ignored.append(name)
        elif name.endswith((".pyc", ".pyo", ".db", ".db-wal", ".db-shm", ".log", ".zip")):
            ignored.append(name)
    return ignored


def _copy_plugin_bundle(src_root: Path, plugin_dest: Path) -> None:
    plugin_dest.parent.mkdir(parents=True, exist_ok=True)
    if plugin_dest.exists():
        try:
            shutil.rmtree(plugin_dest)
        except PermissionError:
            # Windows IDE file watchers may lock the top-level plugin dir -> sync files in-place
            pass
    plugin_dest.mkdir(parents=True, exist_ok=True)
    for entry in BUNDLE_ENTRIES:
        src = src_root / entry
        dst = plugin_dest / entry
        if not src.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, ignore=_ignore_copy, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _check_standalone_hook_conflict(config_dir: Path) -> Optional[Path]:
    hooks_file = config_dir / "hooks.json"
    if not hooks_file.exists():
        return None
    try:
        data = json.loads(hooks_file.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and HOOK_GROUP_NAME in data:
        hook_cfg = data[HOOK_GROUP_NAME]
        if not isinstance(hook_cfg, dict) or hook_cfg.get("enabled", True) is not False:
            return hooks_file
    return None


def _run_hook_smoke_tests(plugin_dest: Path) -> None:
    hooks_cfg = json.loads((plugin_dest / "hooks.json").read_text(encoding="utf-8"))
    group = hooks_cfg[HOOK_GROUP_NAME]

    cmd_map = {
        "session-start": (
            group["SessionStart"][0]["command"],
            {"conversationId": "smoke-1", "workspacePaths": [], "cwd": ""},
            "injectSteps",
        ),
        "pre-invocation": (
            group["PreInvocation"][0]["command"],
            {"conversationId": "smoke-1", "lastUserInput": "hello"},
            "injectSteps",
        ),
        "pre-tool": (
            group["PreToolUse"][0]["hooks"][0]["command"],
            {
                "conversationId": "smoke-1",
                "toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}},
            },
            "decision",
        ),
        "post-tool": (
            group["PostToolUse"][0]["hooks"][0]["command"],
            {
                "conversationId": "smoke-1",
                "toolCall": {"name": "read_file", "args": {"Path": "README.md"}},
                "error": "",
            },
            None,
        ),
        "stop": (
            group["Stop"][0]["command"],
            {"conversationId": "smoke-1", "terminationReason": "NO_TOOL_CALL"},
            "decision",
        ),
    }

    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ)
        env["INSTINCT_DB_PATH"] = str(Path(td) / "smoke.db")
        for event, (cmd_str, payload, expected_key) in cmd_map.items():
            shell_argv = ["cmd", "/c", cmd_str] if os.name == "nt" else ["sh", "-c", cmd_str]
            proc = subprocess.run(
                shell_argv,
                cwd=str(plugin_dest),
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=10,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Hook smoke test failed for {event} (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Hook {event} emitted invalid JSON: {proc.stdout!r} (stderr={proc.stderr!r})"
                ) from exc
            if expected_key and expected_key not in parsed:
                raise RuntimeError(f"Hook {event} missing key {expected_key!r}: {parsed}")
    print("[VERIFY] All 5 hooks.json lifecycle commands passed live shell smoke tests.")


def _do_uninstall(config_dir: Path, dry_run: bool) -> int:
    plugin_dest = config_dir / "plugins" / PLUGIN_DIR_NAME
    if not plugin_dest.exists():
        print(f"[INFO] Plugin not installed at {plugin_dest}")
        return 0
    if dry_run:
        print(f"[DRY-RUN] Would remove plugin directory: {plugin_dest}")
        print(f"[DRY-RUN] Would preserve persistent DBs in {config_dir / 'instinct'}")
        return 0
    shutil.rmtree(plugin_dest)
    print(f"[UNINSTALLED] Removed {plugin_dest}")
    print(f"[PRESERVED] Your SQLite DBs under {config_dir / 'instinct'} were kept intact.")
    return 0


def _do_install(args: argparse.Namespace) -> int:
    _check_environment()
    src_root = Path(__file__).resolve().parent
    if not (src_root / "plugin.json").exists():
        raise SystemExit(f"[ERR] plugin.json not found next to install.py: {src_root}")

    config_dir = Path(args.config_dir).expanduser().resolve()
    plugin_dest = config_dir / "plugins" / PLUGIN_DIR_NAME
    instinct_data_dir = config_dir / "instinct"
    projects_data_dir = instinct_data_dir / "projects"
    db_path = instinct_data_dir / "instincts.db"

    py_label, py_prefix = _resolve_hook_python_prefix(args.portable_hooks)
    conflict = _check_standalone_hook_conflict(config_dir)

    print("=" * 64)
    print(f" AGY Instinct v{VERSION} Installer")
    print("=" * 64)
    print(f"  Config root  : {config_dir}")
    print(f"  Plugin dest  : {plugin_dest}")
    print(f"  L3 Global DB : {db_path}")
    print(f"  L2 Projects  : {projects_data_dir}")
    print(f"  Hook Python  : {py_label}")

    if args.dry_run:
        print("\n[DRY-RUN] No files were modified.")
        if conflict:
            print(f"[WARN] Standalone '{HOOK_GROUP_NAME}' hook also detected in {conflict}.")
        return 0

    _copy_plugin_bundle(src_root, plugin_dest)

    hooks_payload = _build_hooks_json(py_prefix)
    (plugin_dest / "hooks.json").write_text(
        json.dumps(hooks_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    instinct_data_dir.mkdir(parents=True, exist_ok=True)
    projects_data_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(plugin_dest / "instinct"))
    from project_store import ProjectMemoryManager  # noqa: E402
    from store import InstinctStore  # noqa: E402

    store = InstinctStore(db_path)
    mgr = ProjectMemoryManager(store)
    st_before = store.stats()
    print(f"\n[OK] Installed plugin -> {plugin_dest}")
    print(f"[OK] Ready SQLite DB  -> {db_path} (global active: {st_before['active']}, project DBs: {len(mgr.list_project_dbs())})")

    if args.migrate_projects:
        moved = mgr.migrate_legacy_project_scopes()
        if moved:
            for slug, cnt in sorted(moved.items()):
                print(f"[MIGRATED] project:{slug} -> projects/{slug}.db ({cnt} rows)")

    if args.import_file:
        cli_script = plugin_dest / "instinct" / "instinct_cli.py"
        cmd = [sys.executable, "-X", "utf8", str(cli_script), "--db", str(db_path), "import", args.import_file]
        if args.import_scope:
            cmd.extend(["--scope", args.import_scope])
        if args.skip_existing:
            cmd.append("--skip-existing")
        subprocess.run(cmd, check=True)

    if not args.skip_verify:
        test_script = plugin_dest / "instinct" / "test_instinct.py"
        print("\n[VERIFY] Running instinct engine unit tests...")
        subprocess.run([sys.executable, "-X", "utf8", str(test_script)], check=True)
        _run_hook_smoke_tests(plugin_dest)

    if conflict:
        print(
            f"\n[WARN] Detected an active standalone '{HOOK_GROUP_NAME}' entry in {conflict}.\n"
            "       To prevent hooks from firing twice, disable or remove that standalone block "
            "from ~/.gemini/config/hooks.json (the plugin now owns it)."
        )

    cli_path = (plugin_dest / "instinct" / "instinct_cli.py").as_posix()
    py_hint = "python" if os.name == "nt" else "python3"
    print("\n" + "=" * 64)
    print(f" AGY Instinct v{VERSION} Installation Complete!")
    print("=" * 64)
    print("Quick verification commands:")
    print(f'  {py_hint} -X utf8 "{cli_path}" doctor')
    print(f'  {py_hint} -X utf8 "{cli_path}" domains')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Install or uninstall the Antigravity `agy-instinct` v{VERSION} plugin."
    )
    parser.add_argument(
        "--config-dir",
        default=str(Path.home() / ".gemini" / "config"),
        help="Antigravity global config directory (default: ~/.gemini/config)",
    )
    parser.add_argument(
        "--portable-hooks",
        action="store_true",
        help="Keep dual 'python || python3' fallback in hooks.json instead of pinning verified host Python",
    )
    parser.add_argument(
        "--migrate-projects",
        action="store_true",
        help="Migrate legacy project:* rows in global instincts.db into isolated projects/<slug>.db files",
    )
    parser.add_argument(
        "--import",
        dest="import_file",
        default="",
        help="Optional path to an instincts JSON export file to import after install",
    )
    parser.add_argument(
        "--import-scope",
        default="",
        help="Optional scope filter when using --import (e.g. 'global')",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="When using --import, do not overwrite existing instinct IDs",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip running post-install unit & 5-hook smoke tests",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the installed plugin while preserving ~/.gemini/config/instinct/ DBs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview target paths without modifying any files",
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.uninstall:
        return _do_uninstall(Path(args.config_dir).expanduser().resolve(), args.dry_run)
    return _do_install(args)


if __name__ == "__main__":
    raise SystemExit(main())
