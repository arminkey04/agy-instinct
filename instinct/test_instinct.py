#!/usr/bin/env python3
"""Unit & hook-contract test suite for the Antigravity Native Instinct Engine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from project_store import ProjectMemoryManager, resolve_project_identity  # noqa: E402
from reflex import (  # noqa: E402
    handle_post_tool,
    handle_pre_invocation,
    handle_pre_tool,
    handle_session_start,
    handle_stop,
)
from store import MAX_OBSERVATIONS, InstinctStore  # noqa: E402


def _seed_sample_instincts(db_path: Path) -> None:
    store = InstinctStore(db_path)
    samples = (
        dict(
            instinct_id="no-unconditional-llama-cpp-build",
            scope="global",
            domain="gpu-deploy",
            triggers="llama-cpp-python,llama.cpp,setup,install,colab,comfyui,安装脚本,编译卡住",
            path_triggers="comfyui,colab",
            action="NEVER leave slow source compilation (pip install llama-cpp-python) in a default install path.",
            confidence=0.95,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.ps1,.py,.bash",
            guard_regex=r"pip\s+install[^\n]*llama-cpp-python",
            guard_allow_regex=r"(INSTALL_LLAMA_CPP|WithLlamaCpp|--with-llama-cpp|-WithLlamaCpp)",
        ),
        dict(
            instinct_id="no-venv-or-cache-on-gdrive-fuse",
            scope="global",
            domain="remote-fs",
            triggers="google drive,/content/drive,colab,venv,pip cache,fuse,挂载,虚拟环境,No module named pip",
            path_triggers="colab,comfyui",
            action="NEVER place Python .venv, PIP_CACHE_DIR, or TMPDIR inside /content/drive/*.",
            confidence=0.95,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.py,.bash",
            guard_regex=r"(-m\s+venv\s+[^\n]*\/content\/drive\/|(PIP_CACHE_DIR|TMPDIR)\s*=\s*['\"]?\/content\/drive\/)",
            guard_allow_regex=r"(\[WARN\]|--copies)",
        ),
        dict(
            instinct_id="no-hf-duplicate-cache-on-gdrive",
            scope="global",
            domain="remote-fs",
            triggers="huggingface,snapshot_download,download_models,cache_dir,google drive,colab,爆盘,磁盘满,磁盘上涨",
            path_triggers="colab,comfyui",
            action="Do not pass separate local --cache-dir when downloading large models directly to remote mounts.",
            confidence=0.92,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.py,.bash",
            guard_regex=r"download_models\.py[^\n]*--models-dir\s+['\"]?\/content\/drive\/[^\n]*--cache-dir\s+['\"]?\/content\/",
            guard_allow_regex="",
        ),
        dict(
            instinct_id="delete-confirmed-unnecessary-steps",
            scope="global",
            domain="engineering",
            triggers="setup,install,build,dockerfile,makefile,脚本,安装,构建,优化",
            path_triggers="",
            action="Delete confirmed unnecessary build/dependency steps instead of masking them behind '|| echo'.",
            confidence=0.95,
        ),
    )
    for spec in samples:
        store.upsert(**spec)


def test_bilingual_recall_and_session_dedup() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        _seed_sample_instincts(db)
        store = InstinctStore(db)

        # 1. Irrelevant input -> 0 tokens injected
        out0 = handle_pre_invocation(
            store,
            {"conversationId": "c1", "lastUserInput": "帮我写一首关于春天的五言绝句", "workspacePaths": []},
        )
        assert out0["injectSteps"] == [], f"Expected 0 recall on irrelevant prompt, got {out0}"

        # 2. Chinese + English trigger -> Top-K capped at <= 3 and <= 900 chars
        out1 = handle_pre_invocation(
            store,
            {
                "conversationId": "c1",
                "lastUserInput": "我在 Colab 上挂载 Google Drive 下载 ComfyUI 模型结果磁盘爆盘了",
                "workspacePaths": [],
            },
        )
        assert len(out1["injectSteps"]) == 1
        msg = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[INSTINCT RECALL" in msg
        assert len(msg) <= 900
        bullet_lines = [ln for ln in msg.splitlines() if ln.startswith("- (")]
        assert 1 <= len(bullet_lines) <= 3

        # 3. Same conversationId + same query -> deduplicated (0 repeat injection!)
        out2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c1",
                "lastUserInput": "我在 Colab 上挂载 Google Drive 怎么又报错了",
                "workspacePaths": [],
            },
        )
        # Previously injected IDs must NOT appear again in c1
        if out2["injectSteps"]:
            msg2 = out2["injectSteps"][0]["systemMessage"]["systemMessage"]
            for ln in bullet_lines:
                inst_id = ln.split("(", 1)[1].split(",", 1)[0]
                assert inst_id not in msg2, f"Duplicate injection of {inst_id} in same conversation!"


def test_project_scope_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)
        store.upsert(
            instinct_id="alpha-lock-order",
            scope="project:proj-alpha",
            domain="storage",
            triggers="lock,mutex,锁",
            action="Always acquire inode lock before stripe lock in proj-alpha.",
            confidence=0.9,
        )

        # Unrelated workspace mentioning 'lock' -> MUST NOT fire project:proj-alpha instinct
        out_other = handle_pre_invocation(
            store,
            {"conversationId": "c_other", "lastUserInput": "fix lock bug", "workspacePaths": ["D:/work/web-app"]},
        )
        assert out_other["injectSteps"] == [], "Project instinct leaked into unrelated workspace!"

        # Matching workspace -> MUST fire
        out_alpha = handle_pre_invocation(
            store,
            {"conversationId": "c_alpha", "lastUserInput": "fix lock bug", "workspacePaths": ["D:/work/proj-alpha"]},
        )
        assert len(out_alpha["injectSteps"]) == 1
        assert "alpha-lock-order" in out_alpha["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_pre_tool_spinal_reflex_and_anti_loop() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        _seed_sample_instincts(db)
        store = InstinctStore(db)

        # 1. Unconditional llama-cpp-python build in setup.sh -> DENY on 1st hit
        res1 = handle_pre_tool(
            store,
            {
                "conversationId": "c_guard",
                "toolCall": {
                    "name": "write_file",
                    "args": {
                        "Path": "D:/proj/setup.sh",
                        "Content": "#!/bin/bash\npip install --upgrade llama-cpp-python\n",
                    },
                },
            },
        )
        assert res1["decision"] == "deny", res1
        assert "no-unconditional-llama-cpp-build" in res1["reason"]

        # 2. Properly gated opt-in flag -> ALLOW
        res_ok = handle_pre_tool(
            store,
            {
                "conversationId": "c_guard",
                "toolCall": {
                    "name": "write_file",
                    "args": {
                        "Path": "D:/proj/setup.sh",
                        "Content": 'if [ "$INSTALL_LLAMA_CPP" -eq 1 ]; then pip install llama-cpp-python; fi\n',
                    },
                },
            },
        )
        assert res_ok["decision"] == "allow", res_ok

        # 3. Markdown documentation mentioning the command -> EXEMPT (ALLOW)
        res_md = handle_pre_tool(
            store,
            {
                "conversationId": "c_guard",
                "toolCall": {
                    "name": "write_file",
                    "args": {
                        "Path": "D:/proj/README.md",
                        "Content": "Do not run `pip install llama-cpp-python` by default.\n",
                    },
                },
            },
        )
        assert res_md["decision"] == "allow", res_md

        # 4. 2nd hit of same guard in same conversation -> escalates from deny to ask (no infinite loop!)
        res2 = handle_pre_tool(
            store,
            {
                "conversationId": "c_guard",
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "pip install llama-cpp-python"},
                },
            },
        )
        assert res2["decision"] == "ask", res2

        # 5. Creating venv inside /content/drive/ -> DENY
        res_venv = handle_pre_tool(
            store,
            {
                "conversationId": "c_drive",
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "python3 -m venv /content/drive/MyDrive/ComfyUI/.venv"},
                },
            },
        )
        assert res_venv["decision"] == "deny", res_venv
        assert "no-venv-or-cache-on-gdrive-fuse" in res_venv["reason"]


def test_post_tool_ring_buffer_and_candidates() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # Success (no error) -> ignored
        handle_post_tool(store, {"toolCall": {"name": "run_command", "args": {"CommandLine": "ls"}}, "error": ""})
        assert store.stats()["observations"] == 0

        # Repeated error -> surfaced as recurring candidate
        for i in range(3):
            handle_post_tool(
                store,
                {
                    "conversationId": f"c{i}",
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest"}},
                    "error": f"exit status 1 on line {10 + i}",
                },
            )
        cands = store.recurring_error_candidates(min_count=2)
        assert len(cands) == 1 and cands[0]["cnt"] == 3, cands


def test_correction_capture_and_recurring_candidate_dedup() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. User correction triggers one-shot [INSTINCT CAPTURE] with project scope hint
        out1 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_cap",
                "lastUserInput": "别再把踩坑教训写进 AGENTS.md 了，下次注意写进 instinct 记忆",
                "workspacePaths": ["D:/work/demo-proj"],
            },
        )
        assert len(out1["injectSteps"]) == 1
        msg1 = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[INSTINCT CAPTURE]" in msg1
        assert "--project demo-proj" in msg1 or "--scope project:demo-proj" in msg1

        # Repeating same prompt in same conversation does NOT spam
        out2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_cap",
                "lastUserInput": "别再把踩坑教训写进 AGENTS.md 了，下次注意写进 instinct 记忆",
                "workspacePaths": ["D:/work/demo-proj"],
            },
        )
        assert out2["injectSteps"] == []

        # 2. Recurring tool errors (>=3) surface [INSTINCT CANDIDATE] only in matching scope, once
        for i in range(3):
            handle_post_tool(
                store,
                {
                    "conversationId": f"err-{i}",
                    "workspacePaths": ["D:/work/demo-proj"],
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "make build"}},
                    "error": f"fatal: missing header at line {20 + i}",
                },
            )

        # Unrelated project must NOT see demo-proj candidate
        out_other = handle_pre_invocation(
            store,
            {"conversationId": "c_other_obs", "lastUserInput": "hello", "workspacePaths": ["D:/work/unrelated"]},
        )
        assert out_other["injectSteps"] == []

        # Matching project sees candidate ONCE
        out_match = handle_pre_invocation(
            store,
            {"conversationId": "c_match_obs", "lastUserInput": "hello", "workspacePaths": ["D:/work/demo-proj"]},
        )
        assert len(out_match["injectSteps"]) == 1
        msg_cand = out_match["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[INSTINCT CANDIDATE]" in msg_cand
        assert "x3" in msg_cand

        out_match2 = handle_pre_invocation(
            store,
            {"conversationId": "c_match_obs", "lastUserInput": "another question", "workspacePaths": ["D:/work/demo-proj"]},
        )
        assert out_match2["injectSteps"] == []


def test_hook_entrypoint_fail_open_and_latency() -> None:
    hook = BASE_DIR / "instinct_hook.py"

    # Malformed stdin -> must fail-open with valid JSON & exit 0
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(hook), "pre-tool"],
        input="{not valid json",
        text=True,
        capture_output=True,
        check=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    data = json.loads(proc.stdout)
    assert data == {"decision": "allow"}, data
    print(f"  [OK] Fail-open hook roundtrip: {elapsed_ms:.1f} ms")


def test_stop_gate_prevents_silent_skipping() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. Normal chat turn (no error/correction signal) -> Stop allows silently
        handle_pre_invocation(store, {"conversationId": "c_ok", "lastUserInput": "帮我看看架构图", "workspacePaths": []})
        s_ok = handle_stop(store, {"conversationId": "c_ok", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})
        assert s_ok["decision"] == "allow", s_ok

        # 2. Machine traceback pasted by user -> Stop blocks with 'continue' if agent tries to skip recording
        handle_pre_invocation(
            store,
            {
                "conversationId": "c_err",
                "lastUserInput": "ValueError: processor does not have a chat template",
                "workspacePaths": [],
            },
        )
        s_block = handle_stop(store, {"conversationId": "c_err", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})
        assert s_block["decision"] == "continue", s_block
        assert "INSTINCT STOP-GATE" in s_block["reason"]

        # 3. Once agent persists an instinct -> Stop allows cleanly
        store.upsert(instinct_id="new-lesson", action="Include *.jinja", triggers="jinja", confidence=0.9)
        s_after = handle_stop(store, {"conversationId": "c_err", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})
        assert s_after["decision"] == "allow", s_after

        # 4. Structural same-file rework (3rd edit to same prod script within one turn) -> Stop blocks until ack/add
        handle_post_tool(store, {"conversationId": "c_rw", "toolCall": {"name": "write_file", "args": {"Path": "D:/setup.sh", "Content": "v1"}}, "error": ""})
        assert handle_stop(store, {"conversationId": "c_rw", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})["decision"] == "allow"
        handle_post_tool(store, {"conversationId": "c_rw", "toolCall": {"name": "edit_file", "args": {"Path": "D:/setup.sh", "Replacement": "v2"}}, "error": ""})
        assert handle_stop(store, {"conversationId": "c_rw", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})["decision"] == "allow"
        handle_post_tool(store, {"conversationId": "c_rw", "toolCall": {"name": "edit_file", "args": {"Path": "D:/setup.sh", "Replacement": "v3"}}, "error": ""})
        assert handle_stop(store, {"conversationId": "c_rw", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})["decision"] == "continue"
        store.ack_pending_lesson("c_rw", "Iterative refactor, no bug root cause")
        assert handle_stop(store, {"conversationId": "c_rw", "terminationReason": "NO_TOOL_CALL", "continuationActive": False})["decision"] == "allow"
        assert len(store.recent_acks()) == 1

        # 5. continuationActive=True -> MUST NEVER loop
        handle_pre_invocation(store, {"conversationId": "c_loop", "lastUserInput": "[ERROR] CUDA out of memory", "workspacePaths": []})
        s_noloop = handle_stop(store, {"conversationId": "c_loop", "terminationReason": "NO_TOOL_CALL", "continuationActive": True})
        assert s_noloop["decision"] == "allow", s_noloop


def test_stop_gate_anti_loop_and_regex_precision() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. Question phrasing '要不要再...' must NOT false-trigger user_correction, while '不要再...' still does
        q_out = handle_pre_invocation(
            store,
            {
                "conversationId": "c_question",
                "lastUserInput": "暗色模式下这个蓝字要不要再浅一点，现在对比度有点低",
                "workspacePaths": [],
            },
        )
        assert q_out["injectSteps"] == [], q_out
        assert handle_stop(store, {"conversationId": "c_question", "terminationReason": "NO_TOOL_CALL"})["decision"] == "allow"

        # 2. Repeated PreInvocation after add/ack with same lastUserInput MUST NOT re-arm pending_lesson
        corr_payload = {
            "conversationId": "c_reentry_corr",
            "lastUserInput": "以后不要再把密钥硬编码进配置里了",
            "workspacePaths": [],
        }
        out_first = handle_pre_invocation(store, corr_payload)
        assert any("[INSTINCT CAPTURE]" in s["systemMessage"]["systemMessage"] for s in out_first["injectSteps"])
        assert handle_stop(store, {"conversationId": "c_reentry_corr", "terminationReason": "NO_TOOL_CALL"})["decision"] == "continue"

        # Agent persists instinct, then tool-return triggers PreInvocation with the SAME lastUserInput
        store.upsert(instinct_id="no-hardcoded-secret", action="Use env vars", triggers="密钥,secret", confidence=0.8)
        handle_pre_invocation(store, corr_payload)
        s_after_reentry = handle_stop(store, {"conversationId": "c_reentry_corr", "terminationReason": "NO_TOOL_CALL"})
        assert s_after_reentry["decision"] == "allow", f"Stop-gate re-armed after upsert + PreInvocation: {s_after_reentry}"

        # 3. Same anti-rearm guarantee for pasted_traceback after ack
        tb_payload = {
            "conversationId": "c_reentry_tb",
            "lastUserInput": "RuntimeError: CUDA error: device-side assert triggered",
            "workspacePaths": [],
        }
        handle_pre_invocation(store, tb_payload)
        assert handle_stop(store, {"conversationId": "c_reentry_tb", "terminationReason": "NO_TOOL_CALL"})["decision"] == "continue"
        store.ack_pending_lesson("c_reentry_tb", "Transient GPU state")
        handle_pre_invocation(store, tb_payload)
        s_tb_after = handle_stop(store, {"conversationId": "c_reentry_tb", "terminationReason": "NO_TOOL_CALL"})
        assert s_tb_after["decision"] == "allow", f"Stop-gate re-armed after ack + PreInvocation: {s_tb_after}"

        # 4. Even if host omits continuationActive, Stop MUST block at most ONCE for the same pending lesson
        handle_pre_invocation(
            store,
            {"conversationId": "c_no_cont", "lastUserInput": "别再忘记跑单测了", "workspacePaths": []},
        )
        s1 = handle_stop(store, {"conversationId": "c_no_cont", "terminationReason": "NO_TOOL_CALL"})
        assert s1["decision"] == "continue", s1
        s2 = handle_stop(store, {"conversationId": "c_no_cont", "terminationReason": "NO_TOOL_CALL"})
        assert s2["decision"] == "allow", f"Stop-gate looped when continuationActive was omitted: {s2}"


def test_cross_domain_preflight_continuous_ops_and_native_first() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. Continuous / unattended ops goal -> injects [PREFLIGHT: CONTINUOUS-OPS]
        out_ops = handle_pre_invocation(
            store,
            {
                "conversationId": "c_ops",
                "lastUserInput": "我把网页关了，怎么监控这个服务避免它被杀掉",
                "workspacePaths": [],
            },
        )
        assert len(out_ops["injectSteps"]) == 1, out_ops
        msg_ops = out_ops["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[PREFLIGHT: CONTINUOUS-OPS]" in msg_ops, msg_ops
        assert len(msg_ops) <= 900

        # Same prompt re-entry -> deduped (0 duplicate injection)
        out_ops2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_ops",
                "lastUserInput": "我把网页关了，怎么监控这个服务避免它被杀掉",
                "workspacePaths": [],
            },
        )
        assert out_ops2["injectSteps"] == [], out_ops2

        # 2. Native-first access/integration/tunnel prompt -> injects [PREFLIGHT: NATIVE-FIRST]
        out_int = handle_pre_invocation(
            store,
            {
                "conversationId": "c_int",
                "lastUserInput": "CLI 创建的容器如何在浏览器里连上去使用",
                "workspacePaths": [],
            },
        )
        assert len(out_int["injectSteps"]) == 1, out_int
        msg_int = out_int["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[PREFLIGHT: NATIVE-FIRST]" in msg_int, msg_int
        assert len(msg_int) <= 900

        # 3. Normal unrelated prompt -> 0 preflight noise
        out_plain = handle_pre_invocation(
            store,
            {
                "conversationId": "c_plain",
                "lastUserInput": "帮我把这个函数改成异步实现",
                "workspacePaths": [],
            },
        )
        assert out_plain["injectSteps"] == [], out_plain


def test_missing_readme_delivery_stop_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "test.db"
        store = InstinctStore(db)

        # 1. Standalone tool dir with NO README.md -> Stop blocks with [DELIVERY STOP-GATE]
        tool_dir = root / "mytool"
        tool_dir.mkdir()
        script = tool_dir / "bridge.py"
        script.write_text("print('hi')\n", encoding="utf-8")

        handle_post_tool(
            store,
            {
                "conversationId": "c_doc",
                "toolCall": {"name": "write_file", "args": {"Path": str(script), "Content": "print('hi')\n"}},
                "error": "",
            },
        )
        s_block = handle_stop(store, {"conversationId": "c_doc", "terminationReason": "NO_TOOL_CALL"})
        assert s_block["decision"] == "continue", s_block
        assert "DELIVERY STOP-GATE" in s_block["reason"], s_block

        # 2. Creating README.md in the same dir clears the gate cleanly
        readme = tool_dir / "README.md"
        readme.write_text("# mytool\n", encoding="utf-8")
        handle_post_tool(
            store,
            {
                "conversationId": "c_doc",
                "toolCall": {"name": "write_file", "args": {"Path": str(readme), "Content": "# mytool\n"}},
                "error": "",
            },
        )
        s_ok = handle_stop(store, {"conversationId": "c_doc", "terminationReason": "NO_TOOL_CALL"})
        assert s_ok["decision"] == "allow", s_ok

        # 3. Subdirectory inside a repo that ALREADY has a root README.md -> zero false block
        repo = root / "existing_repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "README.md").write_text("# repo\n", encoding="utf-8")
        sub_script = repo / "scripts" / "helper.py"
        sub_script.write_text("print(1)\n", encoding="utf-8")
        handle_post_tool(
            store,
            {
                "conversationId": "c_repo",
                "toolCall": {"name": "write_file", "args": {"Path": str(sub_script), "Content": "print(1)\n"}},
                "error": "",
            },
        )
        assert handle_stop(store, {"conversationId": "c_repo", "terminationReason": "NO_TOOL_CALL"})["decision"] == "allow"

        # 4. Scratch dir is exempt
        scratch_dir = root / "scratch" / "exp"
        scratch_dir.mkdir(parents=True)
        tmp_script = scratch_dir / "quick.py"
        tmp_script.write_text("print(2)\n", encoding="utf-8")
        handle_post_tool(
            store,
            {
                "conversationId": "c_scratch",
                "toolCall": {"name": "write_file", "args": {"Path": str(tmp_script), "Content": "print(2)\n"}},
                "error": "",
            },
        )
        assert handle_stop(store, {"conversationId": "c_scratch", "terminationReason": "NO_TOOL_CALL"})["decision"] == "allow"


def test_gateguard_fact_forcing_and_prior_read_credit() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. Destructive command -> 1st hit deny, 2nd hit ask
        d1 = handle_pre_tool(
            store,
            {"conversationId": "c_gg1", "toolCall": {"name": "run_command", "args": {"CommandLine": "git reset --hard HEAD~1"}}},
        )
        assert d1["decision"] == "deny" and "DESTRUCTIVE COMMAND" in d1["reason"], d1
        d2 = handle_pre_tool(
            store,
            {"conversationId": "c_gg1", "toolCall": {"name": "run_command", "args": {"CommandLine": "git reset --hard HEAD~1"}}},
        )
        assert d2["decision"] == "ask", d2

        # 2. Sensitive target -> denied EVEN AFTER read_file, allowed on retry
        handle_post_tool(
            store,
            {"conversationId": "c_gg2", "toolCall": {"name": "read_file", "args": {"Path": "D:/app/src/auth/token.py"}}, "error": ""},
        )
        s1 = handle_pre_tool(
            store,
            {"conversationId": "c_gg2", "toolCall": {"name": "edit_file", "args": {"Path": "D:/app/src/auth/token.py", "Replacement": "x=1"}}},
        )
        assert s1["decision"] == "deny" and "SENSITIVE TARGET" in s1["reason"], s1
        s2 = handle_pre_tool(
            store,
            {"conversationId": "c_gg2", "toolCall": {"name": "edit_file", "args": {"Path": "D:/app/src/auth/token.py", "Replacement": "x=1"}}},
        )
        assert s2["decision"] == "allow", s2

        # Sensitive .env file is NOT exempted by DOC_AND_META_EXTENSIONS
        env1 = handle_pre_tool(
            store,
            {"conversationId": "c_gg2", "toolCall": {"name": "write_file", "args": {"Path": "D:/app/.env", "Content": "A=1"}}},
        )
        assert env1["decision"] == "deny" and "SENSITIVE TARGET" in env1["reason"], env1

        # 3. Unread edit_file -> deny; read_file first -> prior-read credit -> immediate allow
        e1 = handle_pre_tool(
            store,
            {"conversationId": "c_gg3", "toolCall": {"name": "edit_file", "args": {"Path": "D:/app/main.py", "Replacement": "pass"}}},
        )
        assert e1["decision"] == "deny" and "READ-BEFORE-EDIT" in e1["reason"], e1
        handle_post_tool(
            store,
            {"conversationId": "c_gg3", "toolCall": {"name": "read_file", "args": {"Path": "D:/app/other.py"}}, "error": ""},
        )
        e_ok = handle_pre_tool(
            store,
            {"conversationId": "c_gg3", "toolCall": {"name": "edit_file", "args": {"Path": "D:/app/other.py", "Replacement": "pass"}}},
        )
        assert e_ok["decision"] == "allow", e_ok

        # 4. Read-only command passes and grants probe credit for subsequent side-effecting commands
        ro = handle_pre_tool(
            store,
            {"conversationId": "c_gg4", "toolCall": {"name": "run_command", "args": {"CommandLine": "Get-ChildItem D:/app"}}},
        )
        assert ro["decision"] == "allow", ro
        handle_post_tool(
            store,
            {"conversationId": "c_gg4", "toolCall": {"name": "run_command", "args": {"CommandLine": "Get-ChildItem D:/app"}}, "error": ""},
        )
        mut_after_probe = handle_pre_tool(
            store,
            {"conversationId": "c_gg4", "toolCall": {"name": "run_command", "args": {"CommandLine": "pip install requests"}}},
        )
        assert mut_after_probe["decision"] == "allow", mut_after_probe

        # Without prior probe -> first side-effecting command denied once, allowed on retry
        mut_cold = handle_pre_tool(
            store,
            {"conversationId": "c_gg5", "toolCall": {"name": "run_command", "args": {"CommandLine": "pip install requests"}}},
        )
        assert mut_cold["decision"] == "deny" and "PROBE-BEFORE-ACT" in mut_cold["reason"], mut_cold
        mut_retry = handle_pre_tool(
            store,
            {"conversationId": "c_gg5", "toolCall": {"name": "run_command", "args": {"CommandLine": "pip install requests"}}},
        )
        assert mut_retry["decision"] == "allow", mut_retry


def test_hookify_declarative_rules() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "test.db"
        store = InstinctStore(db)
        ws = root / "repo"
        (ws / ".gemini").mkdir(parents=True)
        (ws / ".claude").mkdir(parents=True)

        (ws / ".gemini" / "hookify.no-prod.local.md").write_text(
            "---\nname: no-prod-deploy\nenabled: true\nevent: bash\naction: block\npattern: \"deploy --prod\"\n---\nNever deploy directly to prod without staging.\n",
            encoding="utf-8",
        )
        (ws / ".claude" / "hookify.db-warn.local.md").write_text(
            "---\nname: db-migrate-warn\nenabled: true\nevent: prompt\naction: warn\npattern: \"migrate db\"\n---\nAlways dump a backup before migrating.\n",
            encoding="utf-8",
        )

        # Prompt rule fires on PreInvocation
        p_out = handle_pre_invocation(
            store,
            {"conversationId": "c_hk", "lastUserInput": "please migrate db now", "workspacePaths": [str(ws)]},
        )
        assert len(p_out["injectSteps"]) == 1
        assert "[HOOKIFY: db-migrate-warn]" in p_out["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Bash block rule denies 1st, asks 2nd
        b1 = handle_pre_tool(
            store,
            {"conversationId": "c_hk", "workspacePaths": [str(ws)], "toolCall": {"name": "run_command", "args": {"CommandLine": "deploy --prod"}}},
        )
        assert b1["decision"] == "deny" and "no-prod-deploy" in b1["reason"], b1
        b2 = handle_pre_tool(
            store,
            {"conversationId": "c_hk", "workspacePaths": [str(ws)], "toolCall": {"name": "run_command", "args": {"CommandLine": "deploy --prod"}}},
        )
        assert b2["decision"] == "ask", b2


def test_delivery_gate_disk_complex_task_and_promote_doctor() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "test.db"
        store = InstinctStore(db)

        # 1. Critical disk space blocks ONCE then allows
        s1 = handle_stop(store, {"conversationId": "c_disk", "terminationReason": "NO_TOOL_CALL", "_test_disk_free_gb": 10})
        assert s1["decision"] == "continue" and "LOW DISK" in s1["reason"], s1
        s2 = handle_stop(store, {"conversationId": "c_disk", "terminationReason": "NO_TOOL_CALL", "_test_disk_free_gb": 10})
        assert s2["decision"] == "allow", s2

        # 2. Clean 4-file feature with zero errors MUST NOT falsely trigger complex_task Stop-gate
        for i in range(4):
            handle_post_tool(
                store,
                {"conversationId": "c_cplx", "toolCall": {"name": "edit_file", "args": {"Path": f"D:/proj/m{i}.py", "Replacement": "x=1"}}, "error": ""},
            )
        sc = handle_stop(store, {"conversationId": "c_cplx", "terminationReason": "NO_TOOL_CALL", "_test_disk_free_gb": 100})
        assert sc["decision"] == "allow", sc

        # 2b. Secret redaction in run_command_error observations & pending_lessons
        handle_post_tool(
            store,
            {
                "conversationId": "c_sec",
                "toolCall": {"name": "run_command", "args": {"CommandLine": "$env:SHD02_PW = 'SuperSecret123'; deploy.exe"}},
                "error": "Command exited with code 1: auth failed for https://admin:TopSecret@host.local",
            },
        )
        obs = store.recent_observations(limit=1)
        assert obs and "SuperSecret123" not in obs[0]["summary"] and "TopSecret" not in obs[0]["summary"], obs
        pend = store.check_unresolved_lesson("c_sec")
        assert pend and "SuperSecret123" not in pend["snippet"] and "<REDACTED>" in pend["snippet"], pend

        # 3. Promote + projects summary + doctor audit
        store.upsert(instinct_id="proj-rule", scope="project:demo", domain="py", triggers="foo", action="Do bar", confidence=0.9)
        store.record_guard_block("c1", "proj-rule")
        store.record_guard_block("c2", "proj-rule")
        cands = store.promotion_candidates(min_confidence=0.85, min_hits=2)
        assert len(cands) == 1 and cands[0].id == "proj-rule", cands
        promoted = store.promote("proj-rule")
        assert promoted is not None and promoted.scope == "global"
        summary = store.list_project_summary()
        assert any(r["scope"] == "global" and r["active_count"] == 1 for r in summary), summary
        doc = store.doctor()
        assert doc["ok"] is True and doc["issues"] == [], doc


def test_cross_turn_session_recall_and_no_trickle() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "test.db"
        store = InstinctStore(db)
        store.upsert(
            instinct_id="comfyui-cors-guard",
            scope="global",
            domain="comfyui",
            triggers="ComfyUI,colab,cloudflared,tunnel",
            action="Always pass --enable-cors-header behind tunnels.",
            confidence=0.96,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.py,.bash",
            guard_regex=r"(?s)(?:cloudflared[\s\"',]+tunnel.{0,4000}main\.py|main\.py.{0,4000}cloudflared[\s\"',]+tunnel)",
            guard_allow_regex=r"--enable-cors-header",
        )
        # Add 3 competing soft colab instincts so Turn 1 single-word 'colab' fills Top-3
        for idx in range(3):
            store.upsert(
                instinct_id=f"colab-soft-{idx}",
                scope="global",
                domain="colab",
                triggers=f"colab,g4,extra{idx}",
                action=f"Soft colab tip {idx}.",
                confidence=0.95,
            )

        transcript = root / "transcript.jsonl"
        transcript.write_text(
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "colab G4 实例能跑"}) + "\n",
            encoding="utf-8",
        )

        # Turn 1: mentions 'colab' + 'g4' -> soft rules hit 2 triggers, hard-guard hits 1 ('colab')
        out1 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_multi",
                "lastUserInput": "colab G4 实例能跑",
                "transcriptPath": str(transcript),
                "workspacePaths": [],
            },
        )
        assert len(out1["injectSteps"]) == 1

        # Assistant reply introduces 'ComfyUI' at step 1, then Turn 2 user says only '方案三'
        with transcript.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "content": "推荐用 ComfyUI 跑方案三。",
                    }
                )
                + "\n"
            )
            fh.write(json.dumps({"step_index": 2, "type": "USER_INPUT", "content": "方案三"}) + "\n")

        out2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_multi",
                "lastUserInput": "方案三",
                "transcriptPath": str(transcript),
                "workspacePaths": [],
            },
        )
        assert len(out2["injectSteps"]) == 1, out2
        msg2 = out2["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "comfyui-cors-guard" in msg2, msg2

        # Turn 3: unrelated follow-up with no new triggers -> MUST NOT trickle old colab items
        with transcript.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"step_index": 3, "type": "PLANNER_RESPONSE", "content": "好的，搞定。"}) + "\n"
            )
            fh.write(json.dumps({"step_index": 4, "type": "USER_INPUT", "content": "帮我算 1+1"}) + "\n")

        out3 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_multi",
                "lastUserInput": "帮我算 1+1",
                "transcriptPath": str(transcript),
                "workspacePaths": [],
            },
        )
        assert out3["injectSteps"] == [], f"Unexpected trickle on unrelated turn: {out3}"


def test_stop_output_hard_guard_on_chat_code_blocks() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "test.db"
        store = InstinctStore(db)
        tunnel_tok = r"(?:cloudflared[\s\"',]+tunnel|trycloudflare)"
        store.upsert(
            instinct_id="comfyui-tunnel-requires-enable-cors-header",
            scope="global",
            domain="comfyui",
            triggers="ComfyUI,cloudflared,colab",
            action="Always pass --enable-cors-header when launching ComfyUI behind a tunnel.",
            confidence=0.98,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.ps1,.py,.bash",
            guard_regex=rf"(?s)(?:{tunnel_tok}.{{0,4000}}main\.py|main\.py.{{0,4000}}{tunnel_tok})",
            guard_allow_regex=r"--enable-cors-header",
        )
        store.upsert(
            instinct_id="colab-no-bash-magic-for-background-daemons",
            scope="global",
            domain="colab",
            triggers="colab,%%bash,cloudflared",
            action="Never use %%bash for background daemons + cloudflared in Colab.",
            confidence=0.92,
            hard_guard=True,
            guard_tools="write_file,edit_file,run_command",
            guard_ext=".sh,.bash",
            guard_regex=r"(?s)%%bash[^\x1e]{0,4000}(?:cloudflared[\s\"',]+tunnel|trycloudflare|main\.py[^\n\x1e]*&)",
            guard_allow_regex=r"start_new_session\s*=\s*True",
        )

        # 1. Broken chat reply (main.py BEFORE cloudflared, missing --enable-cors-header) via transcript_full.jsonl
        t_compact = root / "transcript.jsonl"
        t_full = root / "transcript_full.jsonl"
        broken_reply = (
            "直接粘贴运行：\n```bash\n%%bash\n"
            "python3 main.py --listen 127.0.0.1 --port 8188 > /content/comfyui.log 2>&1 &\n"
            "/content/cloudflared tunnel --url http://127.0.0.1:8188\n```\n"
        )
        t_compact.write_text(
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "给我启动脚本"}) + "\n"
            + json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": "truncated...", "truncated_fields": ["content"]}) + "\n",
            encoding="utf-8",
        )
        t_full.write_text(
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "给我启动脚本"}) + "\n"
            + json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": broken_reply}) + "\n",
            encoding="utf-8",
        )

        s_bad = handle_stop(
            store,
            {
                "conversationId": "c_out1",
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": str(t_compact),
                "_test_disk_free_gb": 100,
            },
        )
        assert s_bad["decision"] == "continue", s_bad
        assert "INSTINCT OUTPUT-GUARD" in s_bad["reason"], s_bad

        # Same exact violation without continuationActive must NOT loop
        s_bad2 = handle_stop(
            store,
            {
                "conversationId": "c_out1",
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": str(t_compact),
                "_test_disk_free_gb": 100,
            },
        )
        assert s_bad2["decision"] == "allow", s_bad2

        # 2. Split-cell Python reply (main.py in Cell 1, cloudflared in Cell 2, missing --enable-cors-header) -> BLOCKED
        split_bad = (
            "Cell 1:\n```python\nsubprocess.Popen(['python3', 'main.py', '--port', '8188'])\n```\n"
            "Cell 2:\n```python\nsubprocess.Popen(['/content/cloudflared', 'tunnel', '--url', 'http://127.0.0.1:8188'])\n```\n"
        )
        s_split = handle_stop(
            store,
            {
                "conversationId": "c_out_split",
                "terminationReason": "NO_TOOL_CALL",
                "_test_assistant_response": split_bad,
                "_test_disk_free_gb": 100,
            },
        )
        assert s_split["decision"] == "continue", s_split
        assert "comfyui-tunnel-requires-enable-cors-header" in s_split["reason"], s_split

        # 3. Clean reply: %%bash install cell + Python Popen launcher with --enable-cors-header -> ALLOWED (zero false positive!)
        clean_reply = (
            "Cell 1:\n```bash\n%%bash\npip install -q -r requirements.txt\n```\n"
            "Cell 2:\n```python\n"
            "subprocess.Popen(['python3', 'main.py', '--enable-cors-header', '*'], start_new_session=True)\n"
            "subprocess.Popen(['/content/cloudflared', 'tunnel', '--url', 'http://127.0.0.1:8188'], start_new_session=True)\n"
            "```\n"
        )
        s_clean = handle_stop(
            store,
            {
                "conversationId": "c_out_clean",
                "terminationReason": "NO_TOOL_CALL",
                "_test_assistant_response": clean_reply,
                "_test_disk_free_gb": 100,
            },
        )
        assert s_clean["decision"] == "allow", s_clean

        # 4. Prose / text fence explaining the bug must NOT false-positive
        prose_reply = (
            "注意不要同时运行 `python3 main.py` 和 `cloudflared tunnel` 而不加 CORS。\n"
            "```text\npython3 main.py & cloudflared tunnel\n```\n"
        )
        s_prose = handle_stop(
            store,
            {
                "conversationId": "c_out_prose",
                "terminationReason": "NO_TOOL_CALL",
                "_test_assistant_response": prose_reply,
                "_test_disk_free_gb": 100,
            },
        )
        assert s_prose["decision"] == "allow", s_prose


def test_per_project_isolated_db_session_start_and_brief() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "instincts.db"
        store = InstinctStore(db)
        mgr = ProjectMemoryManager(store)

        # Seed 5 global colab/comfyui rules (exceeds Top-3!) + 1 legacy project:proj-alpha rule
        for i in range(5):
            store.upsert(
                instinct_id=f"colab-rule-{i}",
                scope="global",
                domain="colab" if i % 2 == 0 else "comfyui",
                triggers="colab,comfyui,cloudflared",
                action=f"Colab/ComfyUI rule {i} (including 403 CORS guard).",
                confidence=0.95 - i * 0.01,
                hard_guard=(i == 0),
                guard_tools="write_file,edit_file,run_command" if i == 0 else "",
                guard_ext=".sh,.py" if i == 0 else "",
                guard_regex=r"main\.py.*cloudflared" if i == 0 else "",
                guard_allow_regex=r"--enable-cors-header" if i == 0 else "",
            )
        store.upsert(
            instinct_id="alpha-only-mistake",
            scope="project:proj-alpha",
            domain="storage",
            triggers="celery,beat,定期",
            action="Never use celery beat in proj-alpha.",
            confidence=0.95,
            hard_guard=True,
            guard_tools="write_file,edit_file",
            guard_ext=".py",
            guard_regex=r"beat_schedule",
        )

        # 1. Migrate legacy project:* rows into isolated projects/proj-alpha.db
        moved = mgr.migrate_legacy_project_scopes()
        assert moved == {"proj-alpha": 1}, moved
        assert store.get("alpha-only-mistake") is None, "Legacy project row must leave global DB"
        alpha_db = mgr.open_project_db("proj-alpha")
        assert alpha_db is not None and alpha_db.get("alpha-only-mistake") is not None

        # 2. Brand-new project workspace -> SessionStart auto-creates projects/my-new-app.db
        new_proj = root / "my-new-app"
        new_proj.mkdir()
        (new_proj / ".git").mkdir()
        ss = handle_session_start(
            store,
            {"conversationId": "c_new", "workspacePaths": [str(new_proj)], "cwd": str(new_proj)},
        )
        assert len(ss["injectSteps"]) == 1, ss
        ss_msg = ss["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "L2 Project DB [my-new-app]: NEW DB initialized" in ss_msg, ss_msg
        assert (root / "projects" / "my-new-app.db").is_file()

        # Scratch dir MUST NOT create a project DB
        scratch_dir = root / "scratch"
        scratch_dir.mkdir()
        assert resolve_project_identity([str(scratch_dir)], str(scratch_dir)) is None

        # 3. Record a mistake inside my-new-app -> physically isolated from proj-alpha & other workspaces
        pstore, _ = mgr.ensure_project_db("my-new-app", str(new_proj))
        pstore.upsert(
            instinct_id="newapp-port-trap",
            scope="project:my-new-app",
            domain="backend",
            triggers="port,server",
            action="Always bind 8081 in my-new-app.",
            confidence=0.90,
            hard_guard=True,
            guard_tools="write_file,edit_file",
            guard_ext=".py",
            guard_regex=r"port\s*=\s*8080",
            guard_allow_regex=r"8081",
        )

        # Unrelated workspace MUST NOT see newapp-port-trap or alpha-only-mistake in PreToolUse
        res_other = handle_pre_tool(
            store,
            {
                "conversationId": "c_other",
                "workspacePaths": [str(root / "unrelated")],
                "toolCall": {"name": "write_file", "args": {"Path": "D:/unrelated/app.py", "Content": "port = 8080\n"}},
            },
        )
        assert "newapp-port-trap" not in res_other.get("reason", ""), res_other

        # Inside my-new-app -> L2 project hard-guard fires deterministically!
        res_mine = handle_pre_tool(
            store,
            {
                "conversationId": "c_mine",
                "workspacePaths": [str(new_proj)],
                "toolCall": {"name": "write_file", "args": {"Path": str(new_proj / "app.py"), "Content": "port = 8080\n"}},
            },
        )
        assert res_mine["decision"] == "deny" and "newapp-port-trap" in res_mine["reason"], res_mine

        # 4. PreInvocation with 'colab comfyui' emits [INSTINCT BRIEF] pointer because 5 rules > Top-3
        out_ov = handle_pre_invocation(
            store,
            {
                "conversationId": "c_ov",
                "lastUserInput": "我要在 Colab 跑 ComfyUI",
                "workspacePaths": [],
            },
        )
        assert len(out_ov["injectSteps"]) == 1, out_ov
        ov_msg = out_ov["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "[INSTINCT BRIEF]" in ov_msg and "brief --topics" in ov_msg, ov_msg
        assert len(ov_msg) <= 900

        # 5. Full pre-flight brief pulls ALL 5 colab/comfyui rules + project rules (no Top-3 lottery!)
        br = mgr.build_brief(workspace_paths=[str(new_proj)], topics=["colab", "comfyui"], limit=30)
        assert br["project_slug"] == "my-new-app"
        assert len(br["project_rules"]) == 1 and br["project_rules"][0].id == "newapp-port-trap"
        assert len(br["global_rules"]) == 5, f"Expected all 5 rules, got {len(br['global_rules'])}"
        assert br["global_rules"][0].id == "colab-rule-0"  # hard-guard ranked first

        # 6. Writing to L2 project DB resolves Stop-gate pending_lesson cleanly
        handle_pre_invocation(
            store,
            {
                "conversationId": "c_proj_fix",
                "lastUserInput": "以后别再把端口写死 8080 了",
                "workspacePaths": [str(new_proj)],
            },
        )
        pstore.upsert(
            instinct_id="newapp-env-port",
            scope="project:my-new-app",
            domain="backend",
            triggers="port",
            action="Read PORT from env.",
            confidence=0.85,
        )
        st_after = handle_stop(
            store,
            {
                "conversationId": "c_proj_fix",
                "workspacePaths": [str(new_proj)],
                "terminationReason": "NO_TOOL_CALL",
                "_test_disk_free_gb": 100,
            },
        )
        assert st_after["decision"] == "allow", st_after

        # 7. Promote from L2 project DB -> L3 global DB + doctor_all healthy + import_records
        promoted = mgr.promote_from_project("my-new-app", "newapp-env-port")
        assert promoted is not None and promoted.scope == "global"
        assert store.get("newapp-env-port") is not None
        imp_res = store.import_records(
            [{"id": "imported-rule", "scope": "global", "domain": "ops", "triggers": "docker", "action": "Pin image digest."}],
            skip_existing=True,
        )
        assert imp_res["added"] == 1, imp_res
        doc = mgr.doctor_all()
        assert doc["ok"] is True and len(doc["projects"]) == 2, doc


def test_recall_precision_word_boundaries_anchor_gating_and_no_tool_loop_drain() -> None:
    """Regression test for Minecraft crash-log false positives & tool-loop draining."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "instincts.db"
        store = InstinctStore(db)
        mgr = ProjectMemoryManager(store)

        # Seed realistic global rules across unrelated domains (including noisy generic triggers)
        unrelated_rules = (
            dict(
                instinct_id="comfyui-migrate-nodes",
                domain="comfyui",
                triggers="ComfyUI,custom_nodes,迁移,重建,colab",
                action="Diff ComfyUI custom nodes against upstream main.",
                confidence=0.90,
            ),
            dict(
                instinct_id="android-material-button",
                domain="android",
                triggers="MaterialComponents,Button,activity_main.xml,backgroundTintList",
                action="Set backgroundTintList on MaterialButton.",
                confidence=0.85,
            ),
            dict(
                instinct_id="arco-descriptions-overflow",
                domain="frontend",
                triggers="arco,Descriptions,tableLayout,overflow,drawer",
                action="Set tableLayout=fixed on Arco Descriptions.",
                confidence=0.85,
            ),
            dict(
                instinct_id="filter-dropdown-unfiltered",
                domain="frontend",
                triggers="Select,dropdown,filter,region,options,arco-select",
                action="Derive dropdown options from unfiltered dataset.",
                confidence=0.80,
            ),
            dict(
                instinct_id="hf-manifest-verify",
                domain="gpu-deploy",
                triggers="huggingface,hf-mirror,manifest,404,colab",
                action="Live-verify HuggingFace weight manifests.",
                confidence=0.95,
            ),
            dict(
                instinct_id="hf-jinja-transformers",
                domain="gpu-deploy",
                triggers="snapshot_download,allow_patterns,qwen,transformers,chat_template",
                action="Include *.jinja in allow_patterns.",
                confidence=0.92,
            ),
            dict(
                instinct_id="unity-typetree-pair",
                domain="unity-re",
                triggers="UnityPy,unity,m_Component,read_typetree",
                action="Handle Unity 5.x m_Component tuples.",
                confidence=0.85,
            ),
            dict(
                instinct_id="ps51-ssh-crlf",
                domain="windows",
                triggers="ssh,bash,powershell,here-string,crlf,linux,windows",
                action="Strip CR before piping PowerShell here-strings to Linux ssh.",
                confidence=0.90,
            ),
            dict(
                instinct_id="edit-file-target-unique",
                domain="tooling",
                triggers="edit_file,import,duplicate,Target,prefix",
                action="Include surrounding lines in edit_file Target.",
                confidence=0.90,
            ),
        )
        for spec in unrelated_rules:
            store.upsert(scope="global", **spec)

        # Seed noisy mechanical tool errors that must NEVER spam [INSTINCT CANDIDATE]
        for i in range(5):
            handle_post_tool(
                store,
                {
                    "conversationId": f"old-{i}",
                    "workspacePaths": [],
                    "toolCall": {"name": "edit_file", "args": {"Path": "foo.py", "Replacement": "x"}},
                    "error": "target content not found in the file; the Target must exactly match existing file text",
                },
            )
            handle_post_tool(
                store,
                {
                    "conversationId": f"old-{i}",
                    "workspacePaths": [],
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "ssh box"}},
                    "error": "context canceled",
                },
            )

        # Create active L2 Minecraft project DB with one relevant rule
        mc_dir = root / "minecraft"
        mc_dir.mkdir()
        (mc_dir / ".git").mkdir()
        mc_store, _ = mgr.ensure_project_db("minecraft", str(mc_dir))
        mc_store.upsert(
            instinct_id="forge-keep-registry-mods",
            scope="project:minecraft",
            domain="general",
            triggers="forge,arclight,RegistryObject,satisfying_buttons",
            action="Scan excluded client Forge mods for DeferredRegister bytecode.",
            confidence=0.95,
        )

        # 1. Word-boundary check: 'community' must NOT match 'unity', 'important' must NOT match 'import'
        out_wb = handle_pre_invocation(
            store,
            {
                "conversationId": "c_wb",
                "lastUserInput": "This community note is important for our modpack.",
                "workspacePaths": [str(mc_dir)],
            },
        )
        assert out_wb["injectSteps"] == [], f"Word-boundary false positive: {out_wb}"

        # 2. Generic Chinese/English trigger ('迁移', 'Linux') must NOT fire ComfyUI or PowerShell rules
        out_mig = handle_pre_invocation(
            store,
            {
                "conversationId": "c_mc_real",
                "lastUserInput": "把服务端迁移到192.168.0.127这台Linux上，应该配了免密",
                "workspacePaths": [str(mc_dir)],
            },
        )
        assert out_mig["injectSteps"] == [], f"Generic trigger leaked unrelated rules: {out_mig}"

        # 3. Massive 25KB Minecraft crash log with Meta Virtual Monitor + mod jar names + system specs
        crash_head = (
            "进服崩溃了\tSatisfying Buttons (satisfying_buttons), Version: 1.1.2\n"
            "\tMixin class: toni.satisfyingbuttons.mixin.AbstractButtonMixin\n"
            "\tTarget: net.minecraft.client.gui.components.AbstractButton\n"
            "Stacktrace:\n"
            "\tat net.minecraftforge.registries.RegistryObject.get(RegistryObject.java:572)\n"
        )
        crash_body = (
            "\tGraphics card #1 name: Meta Virtual Monitor\n"
            "\tOperating System: Windows 11 (amd64) version 10.0\n"
            "\tGL debug messages:\n"
            "\tLWJGL version 3.3.1 build 7\n"
            "\tRegion: (0,0; contains chunks 0,0 to 31,31)\n"
            "\taccesstransformers-8.0.4.jar accesstransformer PLUGINSERVICE\n"
            "\tEnchantmentDescriptions-Forge-1.20.1.jar |DONE |Manifest: NOSIGNATURE\n"
            "\tOverflowingBars-v8.0.1.jar |DONE |Manifest: NOSIGNATURE\n"
            "\tl2itemselector-0.1.7.jar |DONE |Manifest: NOSIGNATURE\n"
            "\titem-filters-forge.jar |DONE |Manifest: NOSIGNATURE\n"
            "\tDrawViewfinderOverlayMixin UIManager$HostCallbacks mStopped=false\n"
            "\t-XX:+UnlockExperimentalVMOptions cpw.mods.modlauncher.Launcher\n"
        )
        big_crash = crash_head + ("\tfiller line padding for realistic crash dump\n" * 400) + crash_body

        # First PreInvocation for this turn: ONLY the matching minecraft L2 rule fires!
        out_crash_1 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_mc_real",
                "lastUserInput": big_crash,
                "workspacePaths": [str(mc_dir)],
            },
        )
        assert len(out_crash_1["injectSteps"]) == 1, out_crash_1
        msg_1 = out_crash_1["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "forge-keep-registry-mods" in msg_1, msg_1
        for bad_id in (
            "comfyui-migrate-nodes",
            "android-material-button",
            "arco-descriptions-overflow",
            "filter-dropdown-unfiltered",
            "hf-manifest-verify",
            "hf-jinja-transformers",
            "ps51-ssh-crlf",
            "edit-file-target-unique",
            "CONTINUOUS-OPS",
            "INSTINCT BRIEF",
            "INSTINCT CANDIDATE",
        ):
            assert bad_id not in msg_1, f"Unexpected false positive {bad_id!r} in:\n{msg_1}"

        # Subsequent tool-loop PreInvocation calls with SAME lastUserInput -> MUST return [] (no drain!)
        for loop_i in range(4):
            out_loop = handle_pre_invocation(
                store,
                {
                    "conversationId": "c_mc_real",
                    "lastUserInput": big_crash,
                    "workspacePaths": [str(mc_dir)],
                },
            )
            assert out_loop["injectSteps"] == [], f"Tool-loop step {loop_i + 2} drained extra output: {out_loop}"

        # 4. Carried session anchor + fresh weak trigger STILL recalls properly!
        out_comfy_1 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_comfy_flow",
                "lastUserInput": "我在搞 ComfyUI custom_nodes",
                "workspacePaths": [],
            },
        )
        assert len(out_comfy_1["injectSteps"]) == 1 and "comfyui-migrate-nodes" in out_comfy_1["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Add a second ComfyUI rule and verify carried 'comfyui' anchor + single terse symptom recalls it
        store.upsert(
            instinct_id="comfyui-second-rule",
            scope="global",
            domain="comfyui",
            triggers="ComfyUI,没有声音",
            action="Disable --fp16-intermediates on audio workflows.",
            confidence=0.90,
        )
        out_comfy_2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_comfy_flow",
                "lastUserInput": "生成的视频没有声音啊",
                "workspacePaths": [],
            },
        )
        assert len(out_comfy_2["injectSteps"]) == 1 and "comfyui-second-rule" in out_comfy_2["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Verify Tier-2 ecosystem ('powershell') persists across turns for terse symptom follow-ups
        store.upsert(
            instinct_id="ps-hang-rule",
            scope="global",
            domain="windows-powershell",
            triggers="PowerShell,Start-Process,卡死",
            action="Redirect stdout/stderr to files instead of pipes.",
            confidence=0.88,
        )
        out_ps1 = handle_pre_invocation(
            store,
            {"conversationId": "c_ps_flow", "lastUserInput": "用PowerShell帮我写个后台脚本", "workspacePaths": []},
        )
        assert out_ps1["injectSteps"] == [], f"Broad Turn 1 should not prematurely fire: {out_ps1}"
        out_ps2 = handle_pre_invocation(
            store,
            {"conversationId": "c_ps_flow", "lastUserInput": "跑起来直接卡死了", "workspacePaths": []},
        )
        assert len(out_ps2["injectSteps"]) == 1 and "ps-hang-rule" in out_ps2["injectSteps"][0]["systemMessage"]["systemMessage"], out_ps2

        # 5. Doctor flags malformed non-CSV sentence triggers as warnings (without failing DB integrity)
        store.upsert(
            instinct_id="bad-sentence-trigger",
            scope="global",
            domain="general",
            triggers="styling scrollable flex containers with outlined active buttons",
            action="Add padding.",
            confidence=0.80,
        )
        doc = store.doctor()
        assert doc["ok"] is True, doc
        assert any("bad-sentence-trigger" in w for w in doc.get("warnings", [])), doc

        # 6. Same-turn Stop-gate continuation + multi-domain overview assistant reply must NOT cause false recall
        tr_file = root / "overview_transcript.jsonl"
        tr_file.write_text(
            json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "修复钩子误召回"}) + "\n",
            encoding="utf-8",
        )
        handle_pre_invocation(
            store,
            {"conversationId": "c_ov_asst", "lastUserInput": "修复钩子误召回", "transcriptPath": str(tr_file), "workspacePaths": []},
        )
        # Assistant outputs a summary mentioning 6+ unrelated domains (like an audit report)
        with tr_file.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "content": "已修复误召回 ComfyUI、MaterialComponents、arco、huggingface、UnityPy、powershell 的问题。",
                    }
                )
                + "\n"
            )
        # Stop-gate continuation with SAME lastUserInput -> MUST return []
        out_cont = handle_pre_invocation(
            store,
            {"conversationId": "c_ov_asst", "lastUserInput": "修复钩子误召回", "transcriptPath": str(tr_file), "workspacePaths": []},
        )
        assert out_cont["injectSteps"] == [], f"Stop-gate continuation leaked assistant overview tokens: {out_cont}"

        # Next real turn ("好的提交吧") after that multi-domain summary -> MUST also return []
        out_next = handle_pre_invocation(
            store,
            {"conversationId": "c_ov_asst", "lastUserInput": "好的提交吧", "transcriptPath": str(tr_file), "workspacePaths": []},
        )
        assert out_next["injectSteps"] == [], f"Multi-domain assistant summary poisoned next turn: {out_next}"

        # 7. Writing to an L2 project DB resolves Stop-gate even when workspacePaths is empty
        handle_post_tool(store, {"conversationId": "c_nows_l2", "toolCall": {"name": "edit_file", "args": {"Path": "D:/x/a.py", "Replacement": "1"}}, "error": ""})
        handle_post_tool(store, {"conversationId": "c_nows_l2", "toolCall": {"name": "edit_file", "args": {"Path": "D:/x/a.py", "Replacement": "2"}}, "error": ""})
        handle_post_tool(store, {"conversationId": "c_nows_l2", "toolCall": {"name": "edit_file", "args": {"Path": "D:/x/a.py", "Replacement": "3"}}, "error": ""})
        other_proj, _ = mgr.ensure_project_db("agy-instinct")
        other_proj.upsert(instinct_id="l2-fix", scope="project:agy-instinct", domain="recall", triggers="PreInvocation", action="Keep gate tight.", confidence=0.9)
        st_l2 = handle_stop(store, {"conversationId": "c_nows_l2", "workspacePaths": [], "terminationReason": "NO_TOOL_CALL", "_test_disk_free_gb": 100})
        assert st_l2["decision"] == "allow", f"L2 project DB write should clear Stop-gate without workspacePaths: {st_l2}"

        # 8. Red-team regression: re: uppercase escapes (\S), explicit topic pivot clearing L1,
        # nested non-git subdir resolving enclosing L2 DB, and Bearer/BotID/quoted-space secret redaction
        store.upsert(
            instinct_id="re-nonspace-check",
            scope="global",
            domain="regex-edge",
            triggers=r"re:err_\S+_fatal",
            action="Handle non-empty err token.",
            confidence=0.9,
        )
        assert handle_pre_invocation(store, {"conversationId": "c_re1", "lastUserInput": "err_ _fatal", "workspacePaths": []})["injectSteps"] == []
        out_re = handle_pre_invocation(store, {"conversationId": "c_re2", "lastUserInput": "err_disk0_fatal", "workspacePaths": []})
        assert out_re["injectSteps"] and "re-nonspace-check" in out_re["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Topic pivot clears carried L1 session context so weak words don't ghost-resurrect old stack
        handle_pre_invocation(store, {"conversationId": "c_piv", "lastUserInput": "我在Colab上跑ComfyUI custom_nodes", "workspacePaths": []})
        handle_pre_invocation(store, {"conversationId": "c_piv", "lastUserInput": "换个话题，写一个Rust命令行工具", "workspacePaths": []})
        out_piv = handle_pre_invocation(store, {"conversationId": "c_piv", "lastUserInput": "把脚本迁移重建到另一台机器", "workspacePaths": []})
        assert out_piv["injectSteps"] == [], f"Stale session context leaked after topic pivot: {out_piv}"

        # Nested non-git subdir resolves enclosing registered L2 DB (e.g. D:/mc/server/mods -> minecraft)
        nested_mods = mc_dir / "server" / "mods"
        out_nested = handle_pre_invocation(
            store,
            {"conversationId": "c_nested", "lastUserInput": "satisfying_buttons RegistryObject crash", "workspacePaths": [str(nested_mods)]},
        )
        assert out_nested["injectSteps"] and "forge-keep-registry-mods" in out_nested["injectSteps"][0]["systemMessage"]["systemMessage"]

        # Secret redaction covers Bearer JWT, space-delimited BotID, JSON password, and quoted spaces
        handle_post_tool(
            store,
            {
                "conversationId": "c_sec2",
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "$env:SHD02_PW = 'My Secret Pass 123'; curl -H 'Authorization: Bearer SecretJWT999' --bot-id BotTokenABC123"},
                },
                "error": 'Command exited with code 22: {"password": "JsonPass777"} BotID BotTokenABC123',
            },
        )
        pend2 = store.check_unresolved_lesson("c_sec2")
        assert pend2 is not None
        for leaked in ("My Secret Pass 123", "SecretJWT999", "BotTokenABC123", "JsonPass777"):
            assert leaked not in pend2["snippet"], f"Secret {leaked!r} leaked into pending_lesson: {pend2}"


def test_semantic_reranker_sidecar_and_six_invariants() -> None:
    """Verify all 6 adversarial-review invariants + fail-open behavior for C3v2_lean."""
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "instincts.db"
        store = InstinctStore(db)
        mgr = ProjectMemoryManager(store)

        # Seed global rules (hard T3, re:, soft T2, GMod Tier-2)
        store.upsert(
            instinct_id="go-singleflight-detach",
            scope="global",
            domain="go-backend",
            triggers="singleflight,coalesce,WithoutCancel,context canceled",
            action="Detach from first caller context in Go singleflight probes.",
            confidence=0.92,
        )
        store.upsert(
            instinct_id="re-disk-fatal",
            scope="global",
            domain="ops",
            triggers=r"re:err_\S+_fatal",
            action="Check disk mount on err_*_fatal.",
            confidence=0.90,
        )
        store.upsert(
            instinct_id="comfyui-fp16-silent-audio",
            scope="global",
            domain="colab-comfyui",
            triggers="ComfyUI,VHS,fp16,没有声音",
            action="Keep ComfyUI VHS audio pipeline in fp32 to prevent silent output.",
            confidence=0.92,
        )
        store.upsert(
            instinct_id="gmod-lightwarp-polish",
            scope="global",
            domain="gmod-porting",
            triggers="gmod,lightwarptexture,studiomdl,vta",
            action="Avoid bright lightwarp values in GMod Source models.",
            confidence=0.88,
        )
        # Seed compact L2 project (<=12 pure-English rules -> must bypass BM25 starvation!)
        pstore, _ = mgr.ensure_project_db("mini-app", str(Path(td) / "mini-app"))
        pstore.upsert(
            instinct_id="mini-app-icon-id3",
            scope="project:mini-app",
            domain="desktop",
            triggers="Wails,icon,resource id 3,winres",
            action="Use Windows icon resource ID 3 so taskbar and titlebar icons match Explorer.",
            confidence=0.90,
        )

        # Invariant 1 & 2: NEVER kill B0 hard T3 hits on substrings like '取消'/'跳过'/'提交推送',
        # and NEVER allow Cross-Encoder to veto deterministic T3 or re: hits (even if prob=0.001!).
        def low_scorer(q: str, docs: list, max_len: int) -> list:
            return [0.001] * len(docs)

        out_t3 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_t3",
                "lastUserInput": "Go里用singleflight合并请求，第一个浏览器取消了导致全断了",
                "workspacePaths": [],
                "_test_reranker_scorer": low_scorer,
            },
        )
        assert out_t3["injectSteps"] and "go-singleflight-detach" in out_t3["injectSteps"][0]["systemMessage"]["systemMessage"], out_t3

        out_re = handle_pre_invocation(
            store,
            {
                "conversationId": "c_re",
                "lastUserInput": "日志里出现 err_disk0_fatal 直接退出了",
                "workspacePaths": [],
                "_test_reranker_scorer": low_scorer,
            },
        )
        assert out_re["injectSteps"] and "re-disk-fatal" in out_re["injectSteps"][0]["systemMessage"]["systemMessage"], out_re

        # Invariant 2b: GMod moved to Tier-2 -> bare benign GMod Workshop question does NOT fire B0!
        out_gmod_neg = handle_pre_invocation(
            store,
            {
                "conversationId": "c_gmod",
                "lastUserInput": "GMod创意工坊封面图分辨率官方推荐多少乘多少",
                "workspacePaths": [],
                "_test_reranker_scorer": low_scorer,
            },
        )
        assert out_gmod_neg["injectSteps"] == [], f"Benign GMod query should not fire: {out_gmod_neg}"

        # Invariant 4: Compact L2 project (<=12 pure-English rules) bypasses BM25 starvation on pure-Chinese query!
        seen_docs = []

        def high_on_icon(q: str, docs: list, max_len: int) -> list:
            seen_docs.extend(docs)
            return [0.91 if "resource ID 3" in d else 0.02 for d in docs]

        out_small_l2 = handle_pre_invocation(
            store,
            {
                "conversationId": "c_l2",
                "lastUserInput": "打出来的程序桌面图标换了但窗口左上角还是默认图标怎么回事",
                "workspacePaths": [str(Path(td) / "mini-app")],
                "_test_reranker_scorer": high_on_icon,
            },
        )
        assert any("resource ID 3" in d for d in seen_docs), f"Small L2 rule starved before reranker: {seen_docs}"
        assert out_small_l2["injectSteps"] and "mini-app-icon-id3" in out_small_l2["injectSteps"][0]["systemMessage"]["systemMessage"]
        # Ensure project slug is NOT echoed into doc prefix
        assert all(not d.startswith("[mini-app") for d in seen_docs), f"Project slug echoed into doc: {seen_docs}"

        # Invariant 5: COMPETING_STACK_RE matches ASCII stacks adjacent to Chinese characters ('用ffmpeg把')
        handle_pre_invocation(
            store,
            {"conversationId": "c_cjk_stack", "lastUserInput": "在Colab上跑ComfyUI", "workspacePaths": []},
        )
        out_ffmpeg = handle_pre_invocation(
            store,
            {
                "conversationId": "c_cjk_stack",
                "lastUserInput": "怎么用ffmpeg把本地mp4提取成audio文件",
                "workspacePaths": [],
                "_test_reranker_scorer": lambda q, docs, ml: [0.02] * len(docs),
            },
        )
        assert out_ffmpeg["injectSteps"] == [], f"CJK-adjacent ffmpeg failed to suppress comfyui carry: {out_ffmpeg}"

        # Invariant 6: Turn-0 broad setup prompt without issue/risk cue requires proactive >= 0.90 (0.80 stays silent)
        out_t0_setup = handle_pre_invocation(
            store,
            {
                "conversationId": "c_t0_broad",
                "lastUserInput": "帮我在Colab上跑ComfyUI视频生成",
                "workspacePaths": [],
                "_test_reranker_scorer": lambda q, docs, ml: [0.80] * len(docs),
            },
        )
        assert out_t0_setup["injectSteps"] == [], f"Broad Turn-0 setup fired prematurely at 0.80: {out_t0_setup}"

        # Fail-open invariant: scorer returning None preserves B0 hits untouched with 0 errors
        out_failopen = handle_pre_invocation(
            store,
            {
                "conversationId": "c_fo",
                "lastUserInput": "ComfyUI 生成的视频没有声音",
                "workspacePaths": [],
                "_test_reranker_scorer": lambda q, docs, ml: None,
            },
        )
        assert out_failopen["injectSteps"] and "comfyui-fp16-silent-audio" in out_failopen["injectSteps"][0]["systemMessage"]["systemMessage"]


def main() -> int:
    tests = (
        test_bilingual_recall_and_session_dedup,
        test_project_scope_isolation,
        test_pre_tool_spinal_reflex_and_anti_loop,
        test_post_tool_ring_buffer_and_candidates,
        test_correction_capture_and_recurring_candidate_dedup,
        test_stop_gate_prevents_silent_skipping,
        test_stop_gate_anti_loop_and_regex_precision,
        test_cross_domain_preflight_continuous_ops_and_native_first,
        test_missing_readme_delivery_stop_gate,
        test_gateguard_fact_forcing_and_prior_read_credit,
        test_hookify_declarative_rules,
        test_delivery_gate_disk_complex_task_and_promote_doctor,
        test_cross_turn_session_recall_and_no_trickle,
        test_stop_output_hard_guard_on_chat_code_blocks,
        test_per_project_isolated_db_session_start_and_brief,
        test_recall_precision_word_boundaries_anchor_gating_and_no_tool_loop_drain,
        test_hook_entrypoint_fail_open_and_latency,
        test_semantic_reranker_sidecar_and_six_invariants,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nALL INSTINCT ENGINE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
