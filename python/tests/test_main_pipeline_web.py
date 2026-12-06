"""End-to-end offline tests verifying graph_v3 as the unified CLI + Web main pipeline."""

import json
import re
import threading
import time
import urllib.request
from uuid import uuid4

import pytest
from test_graph_answer import answer, read, tool
from test_graph_v3 import PYTHON, commit

from repoagent.cli import main as repoagent_main
from repoagent.graph_v3.memory import MemoryConfig
from repoagent.graph_v3.source import git
from repoagent.snapshots.repository import build_snapshot
from repoagent.web.errors import ServiceError
from repoagent.web.server import create_server
from repoagent.web.service import ChatService


def _make_git_repo(tmp_path, name="repo"):
    repo = tmp_path / name
    repo.mkdir()
    git(repo, "init", "--quiet")
    version = commit(repo, PYTHON)
    return repo, version


def _wait_for_task(service: ChatService, task_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = service.get(task_id)
        if job["state"] == "finished":
            return job
        time.sleep(0.05)
    raise AssertionError(f"Task {task_id} did not finish within {timeout}s")


def test_repoagent_cli_delegates_to_graph_v3(tmp_path, capsys):
    repo, _ = _make_git_repo(tmp_path)
    data = tmp_path / "data"

    assert repoagent_main(["--data", str(data), "prepare", str(repo)]) == 0
    prep = json.loads(capsys.readouterr().out)
    snap = prep["snapshot_id"]

    assert repoagent_main(["--data", str(data), "build", snap]) == 0
    capsys.readouterr()

    script_file = tmp_path / "script.json"
    script_file.write_text(
        json.dumps([tool("f1", "find_text", text="库存不足"), read("r1", "checkout.py", 5, 7), answer("E1")]),
        encoding="utf-8",
    )
    assert (
        repoagent_main(
            [
                "--data",
                str(data),
                "ask",
                snap,
                "库存不足异常在哪里抛出？",
                "--session",
                "main-cli",
                "--script",
                str(script_file),
            ]
        )
        == 0
    )
    ask_out = json.loads(capsys.readouterr().out)
    assert ask_out["execution_status"] == "SUCCEEDED"
    assert ask_out["contract"] == "graph-answer-v3"
    assert len(ask_out["citations"]) == 1

    assert repoagent_main(["--data", str(data), "memory", "list"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0


def test_web_service_graph_v3_git_repo_multiturn_citation_source_and_memp(tmp_path):
    repo1, version1 = _make_git_repo(tmp_path, "repo1")
    repo2, _ = _make_git_repo(tmp_path, "repo2")
    out_dir = tmp_path / "web-out"
    mem_db = tmp_path / "web-mem.sqlite3"

    service = ChatService(
        {},
        out_dir,
        repos={"demo": (repo1, "HEAD"), "other": (repo2, "HEAD")},
        memory_config=MemoryConfig(
            mode="proceduralization",
            scope="global",
            top_k=2,
            update="validation",
        ),
        memory_db=mem_db,
        mock_responses=[
            tool("f1", "find_text", text="库存不足"),
            read("r1", "checkout.py", 5, 7),
            answer("E1", "在 checkout.py 中检测到库存不足并抛出异常。"),
        ],
    )

    cfg = service.configuration()
    assert cfg["engine"] == "graph_v3"
    assert cfg["max_workspace_repositories"] == 1
    assert cfg["memory"]["mode"] == "proceduralization"
    assert {r["id"] for r in cfg["repositories"]} == {"demo", "other"}

    # Multi-repository selection is cleanly rejected for graph_v3.
    with pytest.raises(ServiceError) as exc_info:
        service.create_session({"request_id": uuid4().hex, "repositories": ["demo", "other"]})
    assert exc_info.value.code == "graph_v3_single_repository_only"

    sess_id = uuid4().hex
    session = service.create_session({"request_id": sess_id, "repositories": ["demo"]})
    ws_version = session["workspace"]["version"]

    # Turn 1: builds procedural memory + produces rebound citation & trace.
    turn1_id = uuid4().hex
    service.submit(
        {
            "request_id": turn1_id,
            "repository": "demo",
            "mode": "agent",
            "question": "库存不足异常在哪里抛出？",
            "log_text": "ValueError: 库存不足",
            "session_id": sess_id,
            "workspace_version": ws_version,
            "parent_turn_id": None,
        }
    )
    job1 = _wait_for_task(service, turn1_id)
    res1 = job1["result"]
    assert res1["execution_status"] == "SUCCEEDED", job1
    assert res1["engine"] == "graph_v3"
    assert res1["citations"][0]["repo_id"] == "demo"
    assert res1["citations"][0]["commit"] == version1
    assert any(item["event"] == "tool_call" and item["name"] == "read_lines" for item in res1["trace"])
    assert res1["memory"]["update"]["actions"][0]["action"] == "add"

    # Clicking the citation card in the Web Inspector reads exact source lines from graph_v3!
    src = service.source(turn1_id, 0)
    assert src["repo_id"] == "demo"
    assert src["path"] == "checkout.py"
    assert "submit" in src["text"]

    # Turn 2: follow-up turn recalls the procedural memory built in Turn 1!
    service.mock_responses = [
        read("r2", "auth.py", 1, 3),
        answer("E2", "复核 auth.py 确认库存不足异常。"),
    ]
    turn2_id = uuid4().hex
    service.submit(
        {
            "request_id": turn2_id,
            "repository": "demo",
            "mode": "agent",
            "question": "库存不足异常如何处理？",
            "session_id": sess_id,
            "workspace_version": ws_version,
            "parent_turn_id": turn1_id,
        }
    )
    job2 = _wait_for_task(service, turn2_id)
    res2 = job2["result"]
    assert res2["execution_status"] == "SUCCEEDED", job2
    assert len(res2["memory"]["recalled"]) == 1


def test_web_service_supports_legacy_snapshot_dir_and_http_server(tmp_path):
    repo, _ = _make_git_repo(tmp_path, "src-repo")
    legacy_snap = tmp_path / "legacy-snap"
    build_snapshot(repo, legacy_snap, ref="HEAD")

    service = ChatService(
        {"legacy": legacy_snap},
        tmp_path / "web-http-out",
        mock_responses=[read("r1", "auth.py", 1, 3), answer("E1", "auth.py 定义了认证入口。")],
    )
    server = create_server(service, port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
        match = re.search(r'name="session-token"\s+content="([a-f0-9]+)"', html)
        assert match is not None
        token = match.group(1)

        def call_api(path, body=None):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"X-RepoAgent-Token": token}
            if data is not None:
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(f"{base}{path}", data=data, headers=headers)
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode("utf-8"))

        cfg = call_api("/api/config")
        assert cfg["engine"] == "graph_v3"
        assert cfg["repositories"][0]["id"] == "legacy"

        sess_id = uuid4().hex
        sess = call_api("/api/sessions", {"request_id": sess_id, "repositories": ["legacy"]})
        task_id = uuid4().hex
        call_api(
            "/api/tasks",
            {
                "request_id": task_id,
                "repository": "legacy",
                "mode": "agent",
                "question": "Where is auth defined?",
                "session_id": sess_id,
                "workspace_version": sess["workspace"]["version"],
                "parent_turn_id": None,
            },
        )
        job = _wait_for_task(service, task_id)
        assert job["result"]["execution_status"] == "SUCCEEDED"

        source_payload = call_api(f"/api/tasks/{task_id}/source/0")
        assert source_payload["path"] == "auth.py"
        assert "def " in source_payload["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_stream_sanitize_draft_strips_section_tags_and_preserves_code_fences():
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    stream_js = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "repoagent"
        / "web"
        / "static"
        / "stream.js"
    )
    script = f"""
const fs = require('fs');
eval(fs.readFileSync({json.dumps(str(stream_js))}, 'utf8'));
const s = globalThis.RepoStream.sanitizeDraft;
const assert = require('assert');

// 1. Strips complete section/limitations envelope tags while keeping Markdown body.
const full = '<section id="P1" evidence="E1">\\n## Summary\\nUses `Sanic.run()`.\\n</section>\\n<limitations>\\nNone.\\n</limitations>';
const out1 = s(full);
assert(!out1.includes('<section'), out1);
assert(!out1.includes('</section>'), out1);
assert(!out1.includes('<limitations>'), out1);
assert(out1.includes('## Summary') && out1.includes('Uses `Sanic.run()`.') && out1.includes('None.'), out1);

// 2. Preserves XML tags inside fenced code blocks verbatim.
const fenced = '<section id="P1" evidence="E1">\\nExample:\\n```xml\\n<section id="demo">keep</section>\\n```\\n</section>';
const out2 = s(fenced);
assert(out2.includes('<section id="demo">keep</section>'), out2);
assert(!out2.startsWith('<section id="P1"'), out2);

// 3. Hides half-streamed trailing envelope tags without eating normal prose.
assert.strictEqual(s('<section id="P1" ev'), '');
assert.strictEqual(s('<section id="P1" evidence="E1">Hello</sec'), 'Hello');
assert.strictEqual(s('<section id="P1" evidence="E1">Compare a < b'), 'Compare a < b');
console.log('JS_SANITIZE_OK');
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    assert "JS_SANITIZE_OK" in proc.stdout

