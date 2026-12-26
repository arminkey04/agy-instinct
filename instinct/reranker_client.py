"""Pure-stdlib fail-open IPC client and lifecycle manager for the optional reranker sidecar.

Design invariants:
- ZERO third-party imports (`onnxruntime`/`numpy` are NEVER imported in hooks!).
- Strictly fail-open: if config is missing/disabled, model files are absent, or daemon
  is cold/unreachable/slow, returns `None` within milliseconds so `B0` lexical recall
  proceeds uninterrupted.
- Single-instance debounced async spawn on SessionStart / PreInvocation.
- Cryptographic SHA-256 verification for opt-in model downloads (`instinct_cli.py reranker setup`).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

BASE_DIR = Path(__file__).resolve().parent
DAEMON_SCRIPT = BASE_DIR / "reranker_daemon.py"

CONFIG_FILENAME = "reranker.json"
STATE_FILENAME = "reranker_daemon.json"
SPAWN_LOCK_FILENAME = ".reranker_spawn.ts"

DEFAULT_IDLE_TIMEOUT_SEC = 900
DEFAULT_THREADS = 4
DEFAULT_CONNECT_TIMEOUT_MS = 60
DEFAULT_RPC_TIMEOUT_MS = 500
SPAWN_DEBOUNCE_SEC = 8.0

# Pinned Xenova/bge-reranker-base int8 ONNX artifacts (~282.2 MB total)
RERANKER_REPO = "Xenova/bge-reranker-base"
PINNED_MODEL_FILES = (
    (
        "onnx/model_int8.onnx",
        "model_int8.onnx",
        "2059d8ef0b6e935b4845e11b38c9af9e9e2e7b91f69fc99efe03254e0a7da8d3",
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    ),
    (
        "config.json",
        "config.json",
        "b6575b9d5be20d6747417c8e20c5a0db1636356e0b6d422d7244c628423c4d4c",
    ),
)


def load_reranker_config(config_dir: Path) -> Optional[Dict[str, Any]]:
    """Return active reranker config dict if enabled and model files exist, else None."""
    if os.environ.get("INSTINCT_RERANKER_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return None

    cfg_path = config_dir / CONFIG_FILENAME
    cfg: Dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = raw
        except (OSError, json.JSONDecodeError):
            return None

    env_dir = os.environ.get("INSTINCT_RERANKER_DIR", "").strip()
    if env_dir:
        cfg.setdefault("enabled", True)
        cfg["model_dir"] = env_dir

    if not cfg.get("enabled"):
        return None

    model_dir_raw = str(cfg.get("model_dir") or "").strip()
    if not model_dir_raw:
        model_dir = config_dir / "models" / "bge-reranker-base"
    else:
        model_dir = Path(model_dir_raw).expanduser()

    has_model = (model_dir / "model_int8.onnx").is_file() or (model_dir / "model_quantized.onnx").is_file()
    has_tok = (model_dir / "tokenizer.json").is_file()
    if not (has_model and has_tok):
        return None

    return {
        "enabled": True,
        "model_dir": str(model_dir),
        "idle_timeout_sec": int(cfg.get("idle_timeout_sec") or DEFAULT_IDLE_TIMEOUT_SEC),
        "threads": max(1, min(8, int(cfg.get("threads") or DEFAULT_THREADS))),
        "rpc_timeout_ms": max(100, min(2000, int(cfg.get("rpc_timeout_ms") or DEFAULT_RPC_TIMEOUT_MS))),
        "p_scoped": float(cfg.get("p_scoped") if cfg.get("p_scoped") is not None else 0.55),
        "p_global": float(cfg.get("p_global") if cfg.get("p_global") is not None else 0.72),
        "p_b0_soft": float(cfg.get("p_b0_soft") if cfg.get("p_b0_soft") is not None else 0.30),
        "p_proactive": float(cfg.get("p_proactive") if cfg.get("p_proactive") is not None else 0.90),
    }


def save_reranker_config(config_dir: Path, cfg: Dict[str, Any]) -> Path:
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_dir / CONFIG_FILENAME
    tmp = cfg_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, cfg_path)
    return cfg_path


def _read_daemon_state(config_dir: Path) -> Optional[Dict[str, Any]]:
    st_path = config_dir / STATE_FILENAME
    if not st_path.is_file():
        return None
    try:
        data = json.loads(st_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("port") and data.get("token"):
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _http_json(
    port: int,
    token: str,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    *,
    timeout_sec: float = 0.35,
) -> Optional[Dict[str, Any]]:
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout_sec)
        headers = {"X-Instinct-Token": str(token)}
        raw = None
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def ping_daemon(config_dir: Path, timeout_sec: float = 0.12) -> Optional[Dict[str, Any]]:
    state = _read_daemon_state(config_dir)
    if not state:
        return None
    res = _http_json(int(state["port"]), str(state["token"]), "GET", "/health", timeout_sec=timeout_sec)
    if res and res.get("ok"):
        res["port"] = int(state["port"])
        return res
    return None


def spawn_daemon_async(config_dir: Path, cfg: Optional[Dict[str, Any]] = None) -> bool:
    """Spawn the reranker sidecar in the background without blocking the hook."""
    active_cfg = cfg or load_reranker_config(config_dir)
    if not active_cfg or not DAEMON_SCRIPT.is_file():
        return False

    # Debounce rapid spawns while an instance is still loading its ONNX graph
    lock_file = config_dir / SPAWN_LOCK_FILENAME
    now = time.time()
    try:
        if lock_file.is_file():
            last_spawn = float(lock_file.read_text(encoding="utf-8").strip() or "0")
            if (now - last_spawn) < SPAWN_DEBOUNCE_SEC:
                return False
        config_dir.mkdir(parents=True, exist_ok=True)
        lock_file.write_text(f"{now:.3f}", encoding="utf-8")
    except OSError:
        pass

    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(DAEMON_SCRIPT),
        "--model-dir",
        str(active_cfg["model_dir"]),
        "--state-dir",
        str(config_dir),
        "--idle-timeout",
        str(active_cfg["idle_timeout_sec"]),
        "--threads",
        str(active_cfg["threads"]),
    ]
    kwargs: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        CREATE_NO_WINDOW = 0x08000000
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        kwargs["creationflags"] = CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **kwargs)
        return True
    except OSError:
        return False


def stop_daemon(config_dir: Path) -> bool:
    state = _read_daemon_state(config_dir)
    if not state:
        return False
    res = _http_json(int(state["port"]), str(state["token"]), "POST", "/shutdown", body={}, timeout_sec=0.5)
    if res and res.get("ok"):
        return True
    # Clean stale state file if process is already gone
    try:
        (config_dir / STATE_FILENAME).unlink(missing_ok=True)
    except OSError:
        pass
    return False


def score_pairs_fail_open(
    config_dir: Path,
    query: str,
    docs: Sequence[str],
    *,
    max_len: int = 160,
    cfg: Optional[Dict[str, Any]] = None,
) -> Optional[List[float]]:
    """Query the warm reranker sidecar; fail-open returning None on any error/timeout/cold-start."""
    if not docs:
        return []
    active_cfg = cfg or load_reranker_config(config_dir)
    if not active_cfg:
        return None

    state = _read_daemon_state(config_dir)
    if not state:
        # Cold start: kick off async warmup so next turn is warm, return None immediately!
        spawn_daemon_async(config_dir, active_cfg)
        return None

    timeout_sec = float(active_cfg["rpc_timeout_ms"]) / 1000.0
    res = _http_json(
        int(state["port"]),
        str(state["token"]),
        "POST",
        "/rerank",
        body={"query": query, "docs": list(docs), "max_len": int(max_len)},
        timeout_sec=timeout_sec,
    )
    if res is None:
        # Daemon likely exited after idle timeout -> kick off async respawn and fail open now
        spawn_daemon_async(config_dir, active_cfg)
        return None

    probs = res.get("probs")
    if not isinstance(probs, list) or len(probs) != len(docs):
        return None
    try:
        return [float(x) for x in probs]
    except (TypeError, ValueError):
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_model_dir(model_dir: Path) -> Dict[str, Any]:
    """Verify required files and pinned SHA-256 hashes inside `model_dir`."""
    results: Dict[str, Any] = {"ok": True, "model_dir": str(model_dir), "files": {}}
    for _remote, local_name, expected_sha in PINNED_MODEL_FILES:
        p = model_dir / local_name
        if not p.is_file():
            results["ok"] = False
            results["files"][local_name] = {"present": False}
            continue
        actual = _sha256_file(p)
        matched = actual.lower() == expected_sha.lower()
        if not matched:
            results["ok"] = False
        results["files"][local_name] = {
            "present": True,
            "bytes": p.stat().st_size,
            "sha256_ok": matched,
        }
    return results


def download_and_setup_model(
    config_dir: Path,
    model_dir: Path,
    *,
    mirror: str = "hf-mirror",
    idle_timeout_sec: int = DEFAULT_IDLE_TIMEOUT_SEC,
    threads: int = DEFAULT_THREADS,
) -> Dict[str, Any]:
    """Download pinned bge-reranker-base int8 ONNX files with SHA-256 verification and enable config."""
    model_dir = model_dir.expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    base_host = "https://hf-mirror.com" if mirror == "hf-mirror" else "https://huggingface.co"

    downloaded: List[str] = []
    skipped: List[str] = []
    for remote_fn, local_name, expected_sha in PINNED_MODEL_FILES:
        dst = model_dir / local_name
        if dst.is_file() and _sha256_file(dst).lower() == expected_sha.lower():
            skipped.append(local_name)
            continue
        part = dst.with_suffix(dst.suffix + ".part")
        url = f"{base_host}/{RERANKER_REPO}/resolve/main/{remote_fn}"
        req = urllib.request.Request(url, headers={"User-Agent": "agy-instinct/0.3"})
        with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out.write(buf)
        got_sha = _sha256_file(part)
        if got_sha.lower() != expected_sha.lower():
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {local_name}: got {got_sha}, expected {expected_sha}")
        os.replace(part, dst)
        downloaded.append(local_name)

    cfg = {
        "enabled": True,
        "model_dir": str(model_dir),
        "idle_timeout_sec": int(idle_timeout_sec),
        "threads": max(1, min(8, int(threads))),
        "rpc_timeout_ms": DEFAULT_RPC_TIMEOUT_MS,
    }
    cfg_path = save_reranker_config(config_dir, cfg)
    return {
        "config_path": str(cfg_path),
        "model_dir": str(model_dir),
        "downloaded": downloaded,
        "skipped_verified": skipped,
    }
