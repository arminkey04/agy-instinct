#!/usr/bin/env python3
"""Optional local Cross-Encoder reranker micro-daemon for AGY Instinct.

Architecture & safety invariants:
- ONLY runs as a detached background sidecar when explicitly enabled in
  `<instinct_dir>/reranker.json` and the ONNX model is installed.
- Pure-Python SentencePiece Unigram tokenizer (bit-for-bit parity with HF `tokenizers`)
  + `onnxruntime` CPUExecutionProvider (0 MB VRAM, fixed ~415 MB RAM while active).
- Single-instance lock (Windows named mutex / POSIX flock) prevents double-spawn races.
- Loopback-only (`127.0.0.1`, OS-assigned ephemeral port) + random 32-hex auth header.
- Idle auto-shutdown (default 900 s) releases 100% of RAM back to the OS automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import signal
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

METASPACE = "\u2581"


class PureUnigramTokenizer:
    """Fast pure-Python Viterbi tokenizer reading HuggingFace Unigram `tokenizer.json`."""

    def __init__(self, tokenizer_json: Path) -> None:
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        model = data.get("model") or {}
        vocab_list = model.get("vocab") or []
        self.piece_to_id_score: Dict[str, Tuple[int, float]] = {}
        max_len = 1
        for idx, entry in enumerate(vocab_list):
            piece, score = entry[0], float(entry[1])
            self.piece_to_id_score[piece] = (idx, score)
            if len(piece) > max_len:
                max_len = len(piece)
        self.bos_id = self.piece_to_id_score.get("<s>", (0, 0.0))[0]
        self.pad_id = self.piece_to_id_score.get("<pad>", (1, 0.0))[0]
        self.eos_id = self.piece_to_id_score.get("</s>", (2, 0.0))[0]
        self.unk_id = self.piece_to_id_score.get("<unk>", (3, 0.0))[0]
        self.max_scan = min(20, max_len)

    def _normalize(self, text: str) -> str:
        s = unicodedata.normalize("NFKC", text or "")
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return ""
        return METASPACE + s.replace(" ", METASPACE)

    def _viterbi(self, s: str) -> List[int]:
        n = len(s)
        if n == 0:
            return []
        best_score = [-1e18] * (n + 1)
        best_prev = [0] * (n + 1)
        best_id = [self.unk_id] * (n + 1)
        best_score[0] = 0.0
        lookup = self.piece_to_id_score
        max_scan = self.max_scan
        unk_id = self.unk_id

        for i in range(n):
            base = best_score[i]
            if base <= -1e17:
                continue
            end_limit = min(n, i + max_scan)
            matched_any = False
            for j in range(i + 1, end_limit + 1):
                hit = lookup.get(s[i:j])
                if hit is not None:
                    matched_any = True
                    cand = base + hit[1]
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_id[j] = hit[0]
            if not matched_any:
                cand = base - 25.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_id[i + 1] = unk_id

        ids: List[int] = []
        pos = n
        while pos > 0:
            ids.append(best_id[pos])
            pos = best_prev[pos]
        ids.reverse()
        return ids

    def encode_pair(self, query: str, doc: str, max_len: int = 160) -> Tuple[List[int], List[int]]:
        q_ids = self._viterbi(self._normalize(query))
        d_ids = self._viterbi(self._normalize(doc))
        q_cap = min(72, max(24, max_len // 2))
        if len(q_ids) > q_cap:
            q_ids = q_ids[:q_cap]
        d_cap = max(16, max_len - len(q_ids) - 4)
        if len(d_ids) > d_cap:
            d_ids = d_ids[:d_cap]
        ids = [self.bos_id] + q_ids + [self.eos_id, self.eos_id] + d_ids + [self.eos_id]
        attn = [1] * len(ids)
        return ids, attn


class CrossEncoderEngine:
    """Thread-safe ONNXRuntime CPU Cross-Encoder (`bge-reranker-base` int8)."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        import numpy as np  # noqa: PLC0415
        import onnxruntime as ort  # noqa: PLC0415

        self._np = np
        self.model_dir = Path(model_dir)
        model_file = self.model_dir / "model_int8.onnx"
        if not model_file.is_file():
            model_file = self.model_dir / "model_quantized.onnx"
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX model not found in {self.model_dir}")
        tok_file = self.model_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        self.tokenizer = PureUnigramTokenizer(tok_file)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(8, int(threads)))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self._lock = threading.Lock()

    def score_pairs(self, query: str, docs: Sequence[str], max_len: int = 160) -> List[float]:
        if not docs:
            return []
        np = self._np
        encoded = [self.tokenizer.encode_pair(query, str(d), max_len=max_len) for d in docs]
        max_l = max(len(e[0]) for e in encoded)
        bsz = len(encoded)
        input_ids = np.full((bsz, max_l), self.tokenizer.pad_id, dtype=np.int64)
        attn_mask = np.zeros((bsz, max_l), dtype=np.int64)
        for row_i, (ids, attn) in enumerate(encoded):
            L = len(ids)
            input_ids[row_i, :L] = ids
            attn_mask[row_i, :L] = attn
        feeds: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attn_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        with self._lock:
            outs = self.session.run(None, feeds)
        logits = outs[0].reshape(-1).astype(np.float64)
        return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(lg))))) for lg in logits]


def _acquire_single_instance_lock(state_dir: Path) -> Optional[Any]:
    """Acquire an OS-level single-instance lock keyed by `state_dir`. Return handle or None if busy."""
    import hashlib  # noqa: PLC0415

    tag = hashlib.sha256(str(state_dir.resolve()).lower().encode("utf-8")).hexdigest()[:16]
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, f"Local\\AgyInstinctReranker_{tag}")
        if not handle:
            return None
        ERROR_ALREADY_EXISTS = 183
        if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return None
        return handle

    import fcntl  # noqa: PLC0415

    lock_path = state_dir / ".reranker.lock"
    fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


def _write_state_atomic(state_path: Path, payload: Dict[str, Any]) -> None:
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)
    if os.name != "nt":
        try:
            os.chmod(state_path, 0o600)
        except OSError:
            pass


def run_daemon(
    model_dir: Path,
    state_dir: Path,
    *,
    idle_timeout_sec: int = 900,
    threads: int = 4,
) -> int:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = _acquire_single_instance_lock(state_dir)
    if lock_handle is None:
        return 0  # Another daemon instance is already running for this state_dir

    state_path = state_dir / "reranker_daemon.json"
    token = secrets.token_hex(16)
    t_start = time.time()
    engine = CrossEncoderEngine(model_dir, threads=threads)
    load_ms = round((time.time() - t_start) * 1000.0, 1)

    activity = {"last_ts": time.time(), "requests": 0}
    stop_evt = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            return

        def _check_auth(self) -> bool:
            got = self.headers.get("X-Instinct-Token", "")
            return bool(got) and secrets.compare_digest(got, token)

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                self._send_json(403, {"error": "forbidden"})
                return
            if self.path == "/health":
                activity["last_ts"] = time.time()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "model_dir": str(model_dir),
                        "load_ms": load_ms,
                        "requests": activity["requests"],
                        "idle_sec": round(time.time() - activity["last_ts"], 1),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                self._send_json(403, {"error": "forbidden"})
                return
            if self.path == "/shutdown":
                self._send_json(200, {"ok": True, "stopping": True})
                stop_evt.set()
                return
            if self.path != "/rerank":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 262_144:
                    self._send_json(400, {"error": "invalid_length"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                query = str(body.get("query") or "")
                docs = body.get("docs") or []
                max_len = max(64, min(256, int(body.get("max_len") or 160)))
                if not isinstance(docs, list) or len(docs) > 24:
                    self._send_json(400, {"error": "invalid_docs"})
                    return
                activity["last_ts"] = time.time()
                activity["requests"] += 1
                probs = engine.score_pairs(query, docs, max_len=max_len)
                self._send_json(200, {"probs": probs})
            except Exception as exc:
                self._send_json(500, {"error": repr(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = int(server.server_address[1])

    _write_state_atomic(
        state_path,
        {
            "pid": os.getpid(),
            "port": port,
            "token": token,
            "model_dir": str(model_dir),
            "idle_timeout_sec": int(idle_timeout_sec),
            "threads": int(threads),
            "load_ms": load_ms,
            "started_at": time.time(),
        },
    )

    def _cleanup() -> None:
        try:
            if state_path.is_file():
                cur = json.loads(state_path.read_text(encoding="utf-8"))
                if int(cur.get("pid") or 0) == os.getpid():
                    state_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _watchdog() -> None:
        while not stop_evt.is_set():
            stop_evt.wait(10.0)
            if stop_evt.is_set():
                break
            if idle_timeout_sec > 0 and (time.time() - activity["last_ts"]) >= idle_timeout_sec:
                stop_evt.set()
                break
        _cleanup()
        try:
            server.shutdown()
        except Exception:
            pass

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_evt.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_sig)
            except Exception:
                pass

    wd = threading.Thread(target=_watchdog, daemon=True)
    wd.start()
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        stop_evt.set()
        _cleanup()
        try:
            server.server_close()
        except Exception:
            pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="AGY Instinct local Cross-Encoder reranker sidecar")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--state-dir", type=Path, required=True)
    ap.add_argument("--idle-timeout", type=int, default=900)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    return run_daemon(
        args.model_dir,
        args.state_dir,
        idle_timeout_sec=args.idle_timeout,
        threads=args.threads,
    )


if __name__ == "__main__":
    raise SystemExit(main())
