"""Offline tests for graph_v3 procedural memory (MemP)."""

import json
import math
import struct
from contextlib import closing

import pytest
from model_fixtures import model_config, response
from openai.types.chat import ChatCompletion
from test_graph_answer import answer, read, reply, tool
from test_graph_v3 import PYTHON, commit

from repoagent.execution.contracts import ModelRequest, Query, Workspace
from repoagent.execution.model_session import ModelSession
from repoagent.execution.usage_store import UsageStore
from repoagent.graph_v3.answer import GraphAnswers
from repoagent.graph_v3.cli import main
from repoagent.graph_v3.index import build
from repoagent.graph_v3.memory import (
    MemoryBuilder,
    MemoryConfig,
    MemoryEntry,
    MemoryRetriever,
    MemoryStore,
    MemoryUpdater,
    ProceduralMemoryService,
    ScriptedMemoryLLM,
    ToolStepSummary,
    TrajectoryStep,
    TurnTrajectory,
    avefact_similarity,
    compact_trajectory,
    desensitize_entry,
)
from repoagent.graph_v3.session import InvestigationSession
from repoagent.graph_v3.source import git, prepare
from repoagent.graph_v3.tools import Investigation
from repoagent.models.chat_completions import ChatCompletionsAdapter
from repoagent.models.mock import ScriptedModel


class FakeEmbedder:
    """Deterministic normalized 4D embedder matching LocalE5's interface."""

    dimension = 4
    identity = "fake-e5-4d-v1"

    def embed(self, texts, *, query=False):
        out = []
        for text in texts:
            low = text.lower()
            vec = [
                1.0 if any(k in low for k in ("异常", "错误", "error", "exception", "库存")) else 0.05,
                1.0 if any(k in low for k in ("流程", "调用", "flow", "trace", "submit")) else 0.05,
                1.0 if any(k in low for k in ("定义", "定位", "where", "location", "auth")) else 0.05,
                1.0 if any(k in low for k in ("跨层", "字段", "contract", "frontend")) else 0.05,
            ]
            norm = math.sqrt(sum(v * v for v in vec))
            out.append(struct.pack("<4f", *(v / norm for v in vec)))
        return out


@pytest.fixture
def prepared_graph(tmp_path):
    repo, root = tmp_path / "repo", tmp_path / "graph"
    repo.mkdir()
    git(repo, "init", "--quiet")
    extra = {
        "api/handler.py": "from service.order import submit\n\ndef handle(req):\n    return submit(req)\n",
        "service/order.py": "def submit(req):\n    if not req:\n        raise ValueError('empty')\n    return {'ok': True}\n",
    }
    version = commit(repo, PYTHON | extra)
    snapshot = prepare(root, repo, version)
    build(root, snapshot)
    return root, snapshot, version


def test_desensitization_global_vs_repo():
    sha = "a" * 64
    raw_global = MemoryEntry(
        memory_id="mem_g1",
        scope="global",
        repo_key="myrepo",
        task_type="exception",
        title="检查 checkout.py:12-20 中 '库存不足' 的 E1 异常",
        key_facts=[f"追踪 {sha} 与 auth.py:5"],
        script=[f"读取 src/checkout.py:10-20，避免引用 E2 和 {sha}"],
        trajectory_exemplar=[
            TrajectoryStep(
                step=1,
                tool="query_relations",
                args_template={"symbol_id": sha, "direction": "out", "kinds": ["CALLS"]},
                goal="沿 checkout.py 追调用",
            ),
            TrajectoryStep(
                step=2,
                tool="read_lines",
                args_template={"ranges": [{"path": "src/checkout.py", "start_line": 10, "end_line": 20}]},
                goal="核对 E1 原文",
            ),
        ],
        anti_patterns=[f"不要写死 E3 或 {sha}"],
    )
    cleaned_g = desensitize_entry(raw_global)
    assert cleaned_g.repo_key is None
    assert sha not in cleaned_g.model_dump_json()
    assert "checkout.py" not in cleaned_g.model_dump_json()
    assert "E1" not in cleaned_g.model_dump_json()
    assert "E2" not in cleaned_g.model_dump_json()
    assert "<symbol_id>" in cleaned_g.trajectory_exemplar[0].args_template["symbol_id"]
    assert cleaned_g.trajectory_exemplar[0].args_template["kinds"] == ["CALLS"]
    assert cleaned_g.trajectory_exemplar[1].args_template["ranges"][0]["path"] == "<source_file>"

    raw_repo = raw_global.model_copy(update={"memory_id": "mem_r1", "scope": "repo", "repo_key": "demo/repo"})
    cleaned_r = desensitize_entry(raw_repo)
    assert cleaned_r.repo_key == "demo/repo"
    assert sha not in cleaned_r.model_dump_json()
    assert "E1" not in cleaned_r.model_dump_json()
    assert cleaned_r.trajectory_exemplar[1].args_template["ranges"][0]["path"] == "src/checkout.py"


def test_avefact_hybrid_retrieval_bm25_fallback_and_modes(tmp_path):
    store = MemoryStore(tmp_path / "mem.sqlite3")
    embedder = FakeEmbedder()
    try:
        entries = [
            MemoryEntry(
                memory_id="mem_exc_global",
                scope="global",
                task_type="exception",
                title="排查异常处理与错误返回路径",
                key_facts=["核对异常处理错误路径与边界条件", "库存校验失败异常"],
                script=["先 find_text 找错误文案", "再 read_lines 核对 raise/catch 分支"],
                trajectory_exemplar=[
                    TrajectoryStep(step=1, tool="find_text", args_template={"text": "<literal>"}, goal="找异常"),
                ],
                anti_patterns=["不要漏查兜底分支"],
            ),
            MemoryEntry(
                memory_id="mem_exc_repo",
                scope="repo",
                repo_key="demo",
                task_type="exception",
                title="仓库专属异常排查路径",
                key_facts=["核对异常处理错误路径与边界条件", "库存校验失败异常"],
                script=["先查 service 目录异常处理"],
                trajectory_exemplar=[
                    TrajectoryStep(step=1, tool="read_lines", args_template={"ranges": []}, goal="读异常"),
                ],
            ),
            MemoryEntry(
                memory_id="mem_loc_global",
                scope="global",
                task_type="location",
                title="快速定位符号定义位置",
                key_facts=["定位符号定义与源码位置", "auth 函数定义"],
                script=["调用 find_definitions 定位定义后 read_lines 核对"],
            ),
        ]
        for entry in entries:
            store.save_entry(entry)

        # Verify AveFact math directly.
        q_vecs = embedder.embed(["异常处理错误路径"], query=True)
        e_exc = embedder.embed(["核对异常处理错误路径与边界条件"], query=False)
        e_loc = embedder.embed(["定位符号定义与源码位置"], query=False)
        assert avefact_similarity(q_vecs, e_exc) > avefact_similarity(q_vecs, e_loc)

        # Hybrid retrieval with FakeEmbedder in layered scope.
        retriever = MemoryRetriever(store, embedder=embedder)
        recalled, meta = retriever.retrieve(
            "库存校验失败时异常在哪里抛出？",
            repo_key="demo",
            config=MemoryConfig(mode="proceduralization", scope="layered", top_k=2),
        )
        assert meta["backend"] in {"sqlite_vec_avefact_bm25", "avefact_bm25_hybrid"}
        assert len(recalled) == 2
        assert recalled[0].entry.memory_id == "mem_exc_repo"
        assert recalled[1].entry.memory_id == "mem_exc_global"
        assert recalled[0].avefact_score is not None

        # Graceful BM25 fallback when embedder is None.
        bm25_retriever = MemoryRetriever(store, embedder=None)
        recalled_fb, meta_fb = bm25_retriever.retrieve(
            "库存校验失败异常在哪里处理？",
            repo_key="demo",
            config=MemoryConfig(mode="script", scope="global", top_k=1),
        )
        assert meta_fb["backend"] == "bm25_only"
        assert len(recalled_fb) == 1
        assert recalled_fb[0].entry.memory_id == "mem_exc_global"

        # Verify prompt formatting across modes and byte cap.
        from repoagent.graph_v3.memory.retrieve import pack_prompt_entries

        script_entries, _ = pack_prompt_entries(recalled, mode="script", max_prompt_bytes=4096)
        assert "script" in script_entries[0] and "trajectory_exemplar" not in script_entries[0]

        traj_entries, _ = pack_prompt_entries(recalled, mode="trajectory", max_prompt_bytes=4096)
        assert "trajectory_exemplar" in traj_entries[0] and "script" not in traj_entries[0]

        proc_entries, size = pack_prompt_entries(recalled, mode="proceduralization", max_prompt_bytes=4096)
        assert "script" in proc_entries[0] and "trajectory_exemplar" in proc_entries[0]
        assert size > 0

        tight_entries, tight_size = pack_prompt_entries(recalled, mode="proceduralization", max_prompt_bytes=300)
        assert len(tight_entries) <= 1 and tight_size <= 300
    finally:
        store.close()


def test_prompt_injection_preserves_kv_cache_and_zero_regression_when_off(prepared_graph, monkeypatch):
    root, snapshot, _ = prepared_graph
    # Confirm ModelRequest omits procedural_memory when empty.
    empty_req = ModelRequest(
        stage="act",
        instruction="test",
        query=Query(
            workspace=Workspace.bind({"source": type("S", (), {"commit": "a" * 40, "source_kind": "local_snapshot", "snapshot_id": snapshot})()}),
            question="hi",
        ),
    )
    assert "procedural_memory" not in empty_req.model_dump()

    wires = []

    class InlineTransport:
        def run(self, coroutine):
            try:
                coroutine.send(None)
            except StopIteration as done:
                return done.value
            finally:
                coroutine.close()
            raise AssertionError("Stub must complete synchronously")

        def close(self):
            pass

    def begin(adapter):
        adapter._transport = InlineTransport()

    async def send(adapter, payload, timeout, cancelled, on_delta=None):
        wires.append(payload)
        if len(wires) <= 2:
            provider = response(
                calls=[{
                    "id": f"r-{len(wires)}",
                    "type": "function",
                    "function": {
                        "name": "read_lines",
                        "arguments": json.dumps({"ranges": [{"path": "auth.py", "start_line": 2, "end_line": 2}]}),
                    },
                }],
                finish="tool_calls",
            )
        else:
            provider = response(json.dumps(reply("E1")))
        completion = provider.json()
        completion["id"] = f"mem-wire-{len(wires)}"
        return ChatCompletion.model_validate(completion)

    monkeypatch.setattr(ChatCompletionsAdapter, "begin_transport", begin)
    monkeypatch.setattr(ChatCompletionsAdapter, "_send", send)

    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "kv-cache")) as session,
        ProceduralMemoryService.for_data_root(
            root,
            config=MemoryConfig(mode="proceduralization", scope="global", top_k=2, update="off"),
            embedder=FakeEmbedder(),
        ) as mem,
    ):
        mem.store.save_entry(
            MemoryEntry(
                memory_id="mem_cached",
                scope="global",
                task_type="exception",
                title="核对异常分支与错误返回",
                key_facts=["核对异常处理错误路径与边界条件", "error"],
                script=["调用 read_lines 核对关键异常分支后作答"],
            )
        )
        model = ModelSession(
            ChatCompletionsAdapter(model_config(), api_key="offline-key"),
            UsageStore(root / "usage-mem.sqlite3"),
        )
        result = GraphAnswers(session, memory=mem).ask("What happens on error?", model)
        assert result["execution_status"] == "SUCCEEDED"
        assert len(result["memory"]["recalled"]) == 1

    assert len(wires) == 3
    query_frame = json.loads(wires[0]["messages"][1]["content"])
    assert "procedural_memory_guidance_not_source_evidence" in query_frame
    assert "usage_note" in query_frame["procedural_memory_guidance_not_source_evidence"]
    # Prefix cache invariant across all rounds in the turn!
    for before, after in zip(wires, wires[1:]):
        assert after["messages"][: len(before["messages"])] == before["messages"]


def test_build_compaction_layered_write_and_dedup(tmp_path):
    store = MemoryStore(tmp_path / "build.sqlite3")
    embedder = FakeEmbedder()
    try:
        builder = MemoryBuilder(store, embedder=embedder)
        traj = TurnTrajectory(
            session_id="s1",
            turn_id="t1",
            repo_key="demo",
            snapshot_id="snap1",
            commit="b" * 40,
            question="请求从 api 到 service 的调用流程是什么？",
            model_id="strong-model",
            steps=[
                ToolStepSummary(call_id="c1", name="find_text", arguments={"text": "nope"}, ok=False, error_code="not_found"),
                ToolStepSummary(call_id="c2", name="explore_behavior", arguments={"question": "submit", "path": "api"}, ok=True, hit_count=2, evidence_ids=["E1"]),
                ToolStepSummary(call_id="c3", name="explore_behavior", arguments={"question": "submit", "path": "api"}, ok=True, hit_count=2, evidence_ids=["E1"]),
                ToolStepSummary(call_id="c4", name="read_lines", arguments={"ranges": [{"path": "service/order.py", "start_line": 1, "end_line": 4}]}, ok=True, hit_count=1, evidence_ids=["E2"]),
            ],
            execution_status="SUCCEEDED",
            answer_status="answered",
            citation_validation="complete",
            cited_evidence_ids=["E1", "E2"],
            cited_snippets=[{"path": "api/handler.py"}, {"path": "service/order.py"}],
            tool_calls=4,
            task_type="flow",
        )
        compacted = compact_trajectory(traj)
        assert [step.call_id for step in compacted] == ["c2", "c4"]

        # D-09 layered write: multi-directory trajectory writes both global and repo!
        cfg = MemoryConfig(mode="proceduralization", scope="layered", update="validation")
        first = builder.build_and_upsert(traj, config=cfg)
        assert {item["scope"] for item in first} == {"global", "repo"}
        assert all(item["action"] == "add" for item in first)

        # Dedup merge on near-identical second trajectory.
        second = builder.build_and_upsert(traj.model_copy(update={"turn_id": "t2"}), config=cfg)
        assert all(item["action"] == "merge" for item in second)
        assert all(item["version"] == 2 for item in second)
        revs = store.get_revisions(first[0]["memory_id"])
        assert [r["action"] for r in revs] == ["add", "merge"]
    finally:
        store.close()


def test_validation_judge_credit_assignment_and_pruning(tmp_path):
    store = MemoryStore(tmp_path / "update.sqlite3")
    embedder = FakeEmbedder()
    try:
        # 1. D-11: deterministic mode skips insufficient_evidence.
        updater_det = MemoryUpdater(store, embedder=embedder)
        unans_traj = TurnTrajectory(
            session_id="s1",
            turn_id="t_unans_1",
            repo_key="demo",
            snapshot_id="snap1",
            commit="c" * 40,
            question="是否支持 GraphQL 订阅？",
            model_id="m1",
            execution_status="SUCCEEDED",
            answer_status="insufficient_evidence",
            citation_validation="none",
            tool_calls=2,
            task_type="unanswerable",
        )
        out_det = updater_det.process_trajectory(
            unans_traj,
            config=MemoryConfig(mode="proceduralization", scope="global", update="validation"),
        )
        assert out_det["grade"] == "FAIL"
        assert store.list_entries() == []

        # 2. D-11 with judge confirming genuine unanswerable -> builds unanswerable memory.
        judge_llm = ScriptedMemoryLLM(
            [
                {
                    "completeness": 5,
                    "groundedness": 5,
                    "efficiency": 5,
                    "verdict": "pass",
                    "critique": "已充分检索确认无实现",
                    "confirmed_unanswerable": True,
                },
                {
                    "title": "确认仓库无对应实现并规范说明缺口",
                    "task_type": "unanswerable",
                    "key_facts": ["确认无实现", "规范拒答"],
                    "script": ["多路检索确认无定义或关键词命中", "返回 insufficient_evidence 并列出检索范围"],
                    "trajectory_exemplar": [
                        {"step": 1, "tool": "find_text", "args_template": {"text": "<keyword>"}, "goal": "确认文本不存在"}
                    ],
                },
            ],
            model_id="strong-teacher",
        )
        updater_judge = MemoryUpdater(store, embedder=embedder, llm=judge_llm)
        out_unans = updater_judge.process_trajectory(
            unans_traj.model_copy(update={"turn_id": "t_unans_2"}),
            config=MemoryConfig(
                mode="proceduralization", scope="global", update="validation", use_judge=True
            ),
        )
        assert out_unans["grade"] == "PASS_HIGH_QUALITY"
        assert out_unans["actions"][0]["action"] == "add"
        built_entry = store.get_entry(out_unans["actions"][0]["memory_id"])
        assert built_entry is not None and built_entry.task_type == "unanswerable"
        assert built_entry.source_model == "strong-teacher"

        # 3. D-10 credit-assigned Adjustment: 2 recalled memories, only mem_b blamed!
        mem_a = store.save_entry(
            MemoryEntry(
                memory_id="mem_innocent",
                scope="global",
                task_type="flow",
                title="无辜参考记忆",
                key_facts=["流程追踪"],
                script=["保持原有步骤"],
            )
        )
        mem_b = store.save_entry(
            MemoryEntry(
                memory_id="mem_culprit",
                scope="global",
                task_type="flow",
                title="容易漏引用的流程记忆",
                key_facts=["流程追踪"],
                script=["快速跳过读源码直接总结"],
            )
        )
        adjust_llm = ScriptedMemoryLLM(
            [
                {
                    "revisions": [
                        {
                            "memory_id": "mem_culprit",
                            "reason": "引导过早跳过 read_lines 导致引用缺失",
                            "script": ["先 explore_behavior 找入口", "务必 read_lines 核对原文后再交卷"],
                            "add_anti_pattern": "未通过 read_lines 取得证据 ID 前禁止提交结论段落",
                        }
                    ]
                }
            ],
            model_id="strong-reflector",
        )
        updater_adj = MemoryUpdater(store, embedder=embedder, llm=adjust_llm)
        friction_traj = TurnTrajectory(
            session_id="s2",
            turn_id="t_fric",
            repo_key="demo",
            snapshot_id="snap1",
            commit="c" * 40,
            question="追踪下单流程",
            model_id="weak-student",
            recalled_memories=[
                {"memory_id": mem_a.memory_id, "score": 0.85, "version": 1, "scope": "global"},
                {"memory_id": mem_b.memory_id, "score": 0.78, "version": 1, "scope": "global"},
            ],
            execution_status="SUCCEEDED",
            answer_status="answered",
            citation_validation="complete",
            repair_rounds=1,
            initial_issues={"P1": "unknown_evidence_id"},
            tool_calls=3,
            task_type="flow",
        )
        adj_out = updater_adj.process_trajectory(
            friction_traj,
            config=MemoryConfig(mode="proceduralization", scope="global", update="adjustment"),
        )
        assert adj_out["grade"] == "PASS_WITH_FRICTION"
        assert [a["memory_id"] for a in adj_out["actions"]] == ["mem_culprit"]
        assert store.get_entry("mem_innocent").version == 1
        revised_b = store.get_entry("mem_culprit")
        assert revised_b.version == 2
        assert "read_lines" in revised_b.anti_patterns[0]
        assert store.get_revisions("mem_culprit")[-1]["action"] == "adjust"

        # 4. Automatic pruning after repeated failures.
        prune_cfg = MemoryConfig(
            mode="proceduralization",
            scope="global",
            update="stats",
            prune_min_hits=3,
            prune_max_fail_rate=0.6,
        )
        fail_traj = TurnTrajectory(
            session_id="s2",
            turn_id="t_fail_1",
            repo_key="demo",
            snapshot_id="snap1",
            commit="c" * 40,
            question="追踪流程",
            model_id="weak-student",
            recalled_memories=[{"memory_id": "mem_culprit", "score": 0.8, "version": 2, "scope": "global"}],
            execution_status="FAILED",
            error="request_timeout",
            tool_calls=2,
            task_type="flow",
        )
        updater_det.process_trajectory(fail_traj, config=prune_cfg)
        final_prune = updater_det.process_trajectory(
            fail_traj.model_copy(update={"turn_id": "t_fail_2"}), config=prune_cfg
        )
        assert "mem_culprit" in final_prune["pruned"]
        assert store.get_entry("mem_culprit").status == "deprecated"
    finally:
        store.close()


def test_end_to_end_ask_error_isolation_and_cross_model_transfer(prepared_graph):
    root, snapshot, _ = prepared_graph
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "teacher")) as teacher_sess,
    ):
        # Default GraphAnswers without memory returns no 'memory' key.
        plain = GraphAnswers(teacher_sess).ask(
            "Where is auth defined?",
            ScriptedModel([read("r0", "auth.py", 1, 3), answer("E1")]),
        )
        assert "memory" not in plain

        # Online error isolation: broken MemoryLLM must NOT break ask() result!
        broken_llm = ScriptedMemoryLLM([RuntimeError("simulated_llm_crash")])
        with ProceduralMemoryService.for_data_root(
            root,
            db_path=root / "teacher-mem.sqlite3",
            config=MemoryConfig(mode="proceduralization", scope="global", update="validation"),
            embedder=FakeEmbedder(),
            llm=broken_llm,
        ) as teacher_mem:
            # Make updater raise by forcing store failure inside finish_turn test.
            res = GraphAnswers(teacher_sess, memory=teacher_mem).ask(
                "库存不足异常在哪里抛出？",
                ScriptedModel([
                    tool("f1", "find_text", text="库存不足"),
                    read("r1", "checkout.py", 5, 7),
                    answer("E2", "在 checkout 中抛出库存不足异常。"),
                ]),
            )
            assert res["execution_status"] == "SUCCEEDED"
            assert res["memory"]["update"]["update_status"] == "processed"
            # Even when LLM distillation raised, deterministic fallback built & saved cleanly!
            entries = teacher_mem.list_entries(scope="global")
            assert len(entries) == 1
            exported = teacher_mem.store.export_entries(scope="global")
            assert exported["count"] == 1

    # Strong -> weak transfer via export/import into fresh student DB.
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "student")) as student_sess,
        ProceduralMemoryService.for_data_root(
            root,
            db_path=root / "student-mem.sqlite3",
            config=MemoryConfig(mode="proceduralization", scope="global", top_k=3, update="off"),
            embedder=FakeEmbedder(),
        ) as student_mem,
    ):
        imp = student_mem.store.import_entries(exported)
        assert imp == {"imported": 1, "updated": 0, "skipped": 0}
        student_model = ScriptedModel([read("r1", "checkout.py", 5, 7), answer("E3")])
        student_res = GraphAnswers(student_sess, memory=student_mem).ask(
            "库存不足异常如何处理？", student_model
        )
        assert student_res["execution_status"] == "SUCCEEDED", student_res
        assert len(student_res["memory"]["recalled"]) == 1
        assert student_model.requests[0].procedural_memory
        assert student_res["memory"]["update"]["update_status"] == "pending"


def test_cli_memory_train_resume_stats_and_management(prepared_graph, capsys, tmp_path):
    root, snapshot, _ = prepared_graph
    mem_db = tmp_path / "cli-mem.sqlite3"
    export_path = tmp_path / "memp-v1.json"

    # 1. Run baseline ask without memory flags, then backfill with `memory build`.
    script_one = tmp_path / "one.json"
    script_one.write_text(
        json.dumps([tool("f1", "find_text", text="库存不足"), read("r1", "checkout.py", 5, 7), answer("E1")]),
        encoding="utf-8",
    )
    assert main([
        "--data", str(root), "ask", snapshot, "库存不足错误在哪抛出？",
        "--session", "legacy-sess", "--script", str(script_one),
    ]) == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert "memory" not in ask_out

    assert main([
        "--data", str(root), "memory", "build", snapshot,
        "--session", "legacy-sess", "--scope", "global",
        "--memory-db", str(mem_db), "--dry-run",
    ]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True and dry_out["processed_count"] == 1

    assert main([
        "--data", str(root), "memory", "build", snapshot,
        "--session", "legacy-sess", "--scope", "global",
        "--memory-db", str(mem_db),
    ]) == 0
    build_out = json.loads(capsys.readouterr().out)
    assert build_out["processed_count"] == 1
    assert build_out["results"][0]["actions"][0]["action"] == "add"
    mem_id = build_out["results"][0]["actions"][0]["memory_id"]

    # 2. List, inspect, retrieve, export, import.
    assert main(["--data", str(root), "memory", "list", "--memory-db", str(mem_db)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1

    assert main(["--data", str(root), "memory", "inspect", mem_id, "--memory-db", str(mem_db)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["entry"]["memory_id"] == mem_id and len(inspected["revisions"]) == 1

    assert main([
        "--data", str(root), "memory", "retrieve", "库存不足异常在哪里处理？",
        "--memory-db", str(mem_db),
    ]) == 0
    retrieved = json.loads(capsys.readouterr().out)
    assert len(retrieved["recalled"]) == 1

    assert main([
        "--data", str(root), "memory", "export", "--output", str(export_path),
        "--memory-db", str(mem_db),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1

    # 3. `memory train` over JSONL questions + resume verification.
    q_file = tmp_path / "train.jsonl"
    q_file.write_text(
        "\n".join([
            json.dumps({"id": "t1", "question": "api 到 service 的调用流程是什么？", "task_type": "flow"}, ensure_ascii=False),
            json.dumps({"id": "t2", "question": "auth 模块在哪里定义？", "task_type": "location"}, ensure_ascii=False),
        ]),
        encoding="utf-8",
    )
    train_script = tmp_path / "train_script.json"
    train_script.write_text(
        json.dumps([
            [read("tr1", "api/handler.py", 1, 4), read("tr2", "service/order.py", 1, 4), answer("E2")],
            [read("tr3", "auth.py", 1, 3), answer("E4")],
        ]),
        encoding="utf-8",
    )
    assert main([
        "--data", str(root), "memory", "train", snapshot, str(q_file),
        "--session", "train-sess", "--script", str(train_script),
        "--memory-db", str(mem_db),
    ]) == 0
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["executed_count"] == 2 and train_out["skipped_count"] == 0

    # Re-run with default resume -> both questions skipped!
    assert main([
        "--data", str(root), "memory", "train", snapshot, str(q_file),
        "--session", "train-sess", "--script", str(train_script),
        "--memory-db", str(mem_db),
    ]) == 0
    resumed_out = json.loads(capsys.readouterr().out)
    assert resumed_out["executed_count"] == 0 and resumed_out["skipped_count"] == 2

    # 4. `memory stats`, `prune`, `import`, `delete`.
    assert main(["--data", str(root), "memory", "stats", "--memory-db", str(mem_db)]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["overall"]["turns"] >= 3
    assert "proceduralization" in stats_out["by_mode"]

    assert main(["--data", str(root), "memory", "prune", "--dry-run", "--memory-db", str(mem_db)]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True

    mem_db2 = tmp_path / "cli-mem-2.sqlite3"
    assert main(["--data", str(root), "memory", "import", str(export_path), "--memory-db", str(mem_db2)]) == 0
    assert json.loads(capsys.readouterr().out)["imported"] == 1

    assert main(["--data", str(root), "memory", "delete", mem_id, "--memory-db", str(mem_db2)]) == 0
    assert json.loads(capsys.readouterr().out)["deleted"] is True


def test_backward_causal_slicing_prunes_noisy_detours_and_preserves_chain():
    sym_mgr = "1" * 64
    sym_srv = "2" * 64
    sym_noise = "9" * 64
    traj = TurnTrajectory(
        session_id="s-slice",
        turn_id="t-slice",
        repo_key="sanic",
        snapshot_id="snap",
        commit="a" * 40,
        question="How does WorkerManager trigger AsyncioServer shutdown?",
        model_id="m1",
        steps=[
            # Noisy detours that have hit_count > 0 but zero causal link to final answer!
            ToolStepSummary(
                call_id="n1",
                name="list_files",
                arguments={"path": "docs"},
                ok=True,
                output_paths=["docs/intro.md", "docs/faq.md"],
                hit_count=2,
            ),
            ToolStepSummary(
                call_id="n2",
                name="find_text",
                arguments={"text": "init"},
                ok=True,
                output_paths=["tests/test_app.py", "examples/simple.py"],
                hit_count=20,
            ),
            ToolStepSummary(
                call_id="n3",
                name="find_definitions",
                arguments={"name": "Unrelated"},
                ok=True,
                output_paths=["sanic/unrelated.py"],
                output_symbol_ids=[sym_noise],
                hit_count=1,
            ),
            ToolStepSummary(
                call_id="n4",
                name="read_lines",
                arguments={"ranges": [{"path": "sanic/unrelated.py", "start_line": 1, "end_line": 10}]},
                ok=True,
                evidence_ids=["E1"],
                output_paths=["sanic/unrelated.py"],
                hit_count=1,
            ),
            # True causal chain: find_definitions(WorkerManager) -> query_relations(S1 -> S2) -> 2x read_lines(server.py)!
            ToolStepSummary(
                call_id="g1",
                name="find_definitions",
                arguments={"name": "WorkerManager"},
                ok=True,
                output_paths=["sanic/worker/manager.py"],
                output_symbol_ids=[sym_mgr],
                hit_count=1,
            ),
            ToolStepSummary(
                call_id="g2",
                name="query_relations",
                arguments={"symbol_id": sym_mgr, "direction": "out", "kinds": ["CALLS"]},
                ok=True,
                output_paths=["sanic/server/asyncio.py"],
                output_symbol_ids=[sym_mgr, sym_srv],
                hit_count=1,
            ),
            ToolStepSummary(
                call_id="g3",
                name="read_lines",
                arguments={"ranges": [{"path": "sanic/server/asyncio.py", "start_line": 1, "end_line": 40}]},
                ok=True,
                evidence_ids=["E2"],
                output_paths=["sanic/server/asyncio.py"],
                hit_count=1,
            ),
            ToolStepSummary(
                call_id="g4",
                name="read_lines",
                arguments={"ranges": [{"path": "sanic/server/asyncio.py", "start_line": 41, "end_line": 80}]},
                ok=True,
                evidence_ids=["E3"],
                output_paths=["sanic/server/asyncio.py"],
                hit_count=1,
            ),
        ],
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E2", "E3"],
        cited_snippets=[{"path": "sanic/server/asyncio.py"}],
        tool_calls=8,
        task_type="flow",
    )
    compacted = compact_trajectory(traj)
    # All 4 noisy detours dropped, g1 -> g2 -> g3 preserved, consecutive same-file read g4 folded!
    assert [step.call_id for step in compacted] == ["g1", "g2", "g3"]


def test_prompt_and_tool_schema_upgrades_preserve_contracts():
    from repoagent.graph_v3.answer import INSTRUCTION, MODEL_TOOL_DESCRIPTIONS
    from repoagent.graph_v3.session import SCHEMAS
    from repoagent.models.chat_payload import build_payload

    assert "explore_behavior" in INSTRUCTION
    assert "query_relations" in INSTRUCTION
    assert "procedural_memory_guidance_not_source_evidence" in INSTRUCTION
    assert "docs" in INSTRUCTION

    key_params = {
        "find_text": ("text", "path"),
        "find_definitions": ("name", "path", "line"),
        "query_relations": ("symbol_id", "target_id", "direction", "max_depth"),
        "read_lines": ("ranges",),
        "explore_behavior": ("question", "keywords", "symbol_ids", "path"),
    }
    for tool_name, (_, schema) in SCHEMAS.items():
        desc = MODEL_TOOL_DESCRIPTIONS[tool_name]
        assert set(desc) == {"functionality", "use_when"}
        for prop_name in key_params.get(tool_name, ()):
            assert schema["properties"][prop_name].get("description"), (
                f"missing description for {tool_name}.{prop_name}"
            )

    assert "no symbol_id needed first" in MODEL_TOOL_DESCRIPTIONS["explore_behavior"]["use_when"]
    assert "related_files" in SCHEMAS["explore_behavior"][0]
    assert "path+line" in MODEL_TOOL_DESCRIPTIONS["find_definitions"]["functionality"]
    assert "target_id" in MODEL_TOOL_DESCRIPTIONS["query_relations"]["functionality"]
    assert "up to 8" in MODEL_TOOL_DESCRIPTIONS["read_lines"]["functionality"]

    ws = Workspace.bind(
        {"source": type("S", (), {"commit": "a" * 40, "source_kind": "local_snapshot", "snapshot_id": "snap1"})()}
    )
    req_with_mem = ModelRequest(
        stage="act",
        instruction=INSTRUCTION,
        query=Query(workspace=ws, question="How does routing work?"),
        cite_by_id=True,
        procedural_memory=[{"memory_id": "m1", "script": ["先 explore_behavior"]}],
    )
    payload = build_payload(req_with_mem, model_config(), max_tokens=512)
    user_body = json.loads(payload["messages"][1]["content"])
    note = user_body["procedural_memory_guidance_not_source_evidence"]["usage_note"]
    assert "1)" in note and "4)" in note and "anti_patterns" in note


def test_real_trace_hygiene_run_length_folding_efficiency_gate_and_repo_stripping():
    from repoagent.graph_v3.memory.desensitize import extract_heuristic_factors
    from repoagent.graph_v3.memory.updater import grade_trajectory

    # 1. Run-length collapsing + terminal read_lines preservation (sanic q018 pattern).
    steps = [
        ToolStepSummary(
            call_id="r1",
            name="read_lines",
            arguments={"ranges": [{"path": "sanic/http/http1.py", "start_line": 1, "end_line": 40}]},
            ok=True,
            evidence_ids=["E1"],
            output_paths=["sanic/http/http1.py"],
            hit_count=1,
        ),
        *[
            ToolStepSummary(
                call_id=f"f{i}",
                name="find_text",
                arguments={"text": f"token_{i}"},
                ok=True,
                output_paths=["sanic/http/http1.py"],
                hit_count=2,
            )
            for i in range(1, 8)
        ],
    ]
    q018_like = TurnTrajectory(
        session_id="s-q018",
        turn_id="t-q018",
        repo_key="github.com/sanic-org/sanic",
        snapshot_id="snap",
        commit="a" * 40,
        question="Why is Sanic rejecting HTTP/1.1 requests with duplicate headers?",
        model_id="m1",
        steps=steps,
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E1"],
        cited_snippets=[{"path": "sanic/http/http1.py"}],
        tool_calls=8,
        task_type="flow",
    )
    compacted = compact_trajectory(q018_like)
    assert any(step.call_id == "r1" for step in compacted)
    assert len(compacted) == 2  # r1 + collapsed single find_text!

    # 2. Absolute efficiency friction gate when max_tool_calls is None.
    brute = q018_like.model_copy(update={"tool_calls": 25, "max_tool_calls": None})
    grade_brute, reasons_brute = grade_trajectory(brute)
    assert grade_brute == "PASS_WITH_FRICTION"
    assert any(r.startswith("excessive_tool_calls:") for r in reasons_brute)

    # 3. High uncited read_lines ratio triggers friction even under 20 tool calls.
    uncited_steps = [
        ToolStepSummary(
            call_id="r_good",
            name="read_lines",
            arguments={"ranges": [{"path": "a.py", "start_line": 1, "end_line": 10}]},
            ok=True,
            evidence_ids=["E1"],
            hit_count=1,
        ),
        *[
            ToolStepSummary(
                call_id=f"r_bad_{i}",
                name="read_lines",
                arguments={"ranges": [{"path": f"noise_{i}.py", "start_line": 1, "end_line": 10}]},
                ok=True,
                evidence_ids=[f"E{i+10}"],
                hit_count=1,
            )
            for i in range(6)
        ],
    ]
    wasteful = q018_like.model_copy(update={"steps": uncited_steps, "tool_calls": 7})
    grade_waste, reasons_waste = grade_trajectory(wasteful)
    assert grade_waste == "PASS_WITH_FRICTION"
    assert any(r.startswith("high_uncited_read_ratio:") for r in reasons_waste)

    # 4. English stopwords + repo name stripping for global memories.
    factors = extract_heuristic_factors(
        "Why is Sanic rejecting HTTP/1.1 requests with duplicate headers?",
        "flow",
        exclude_repo_key="github.com/sanic-org/sanic",
    )
    lowered_factors = {f.lower() for f in factors}
    assert "why" not in lowered_factors
    assert "is" not in lowered_factors
    assert "sanic" not in lowered_factors

    raw_global = MemoryEntry(
        memory_id="mem_global_test",
        scope="global",
        repo_key=None,
        task_type="flow",
        title="排查 Sanic 请求头校验逻辑",
        key_facts=["Sanic", "duplicate headers", "HTTP/1.1"],
        script=["不要在 Sanic 文档目录中泛读"],
    )
    cleaned = desensitize_entry(raw_global, source_repo_key="github.com/sanic-org/sanic")
    assert "sanic" not in cleaned.model_dump_json().lower()
    assert "Sanic" not in cleaned.key_facts
    assert "HTTP/1.1" in cleaned.key_facts


def test_prompt_profile_legacy_vs_v2_wire_isolation(prepared_graph, capsys, tmp_path):
    from repoagent.graph_v3.answer import (
        INSTRUCTION,
        LEGACY_INSTRUCTION,
        LEGACY_MODEL_TOOL_DESCRIPTIONS,
        MODEL_TOOL_DESCRIPTIONS,
    )
    from repoagent.graph_v3.index import json_text

    root, snapshot, _ = prepared_graph
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "prof-legacy", prompt_profile="legacy")) as s_leg,
        closing(InvestigationSession(root, inv, "prof-v2", prompt_profile="v2")) as s_v2,
    ):
        assert s_leg.registry.fingerprint != s_v2.registry.fingerprint

        m_leg = ScriptedModel([read("r1", "auth.py", 1, 2), answer("E1")])
        res_leg = GraphAnswers(s_leg).ask("Where is auth?", m_leg)
        assert res_leg["execution_status"] == "SUCCEEDED"
        req_leg = m_leg.requests[0]
        assert req_leg.instruction == LEGACY_INSTRUCTION
        leg_tools = {t["name"]: t for t in req_leg.available_tools}
        assert leg_tools["explore_behavior"]["description"] == json_text(
            LEGACY_MODEL_TOOL_DESCRIPTIONS["explore_behavior"]
        )
        assert "description" not in leg_tools["explore_behavior"]["parameters"]["properties"]["symbol_ids"]

        m_v2 = ScriptedModel([read("r2", "auth.py", 1, 2), answer("E2")])
        res_v2 = GraphAnswers(s_v2).ask("Where is auth?", m_v2)
        assert res_v2["execution_status"] == "SUCCEEDED"
        req_v2 = m_v2.requests[0]
        assert req_v2.instruction == INSTRUCTION
        v2_tools = {t["name"]: t for t in req_v2.available_tools}
        assert v2_tools["explore_behavior"]["description"] == json_text(
            MODEL_TOOL_DESCRIPTIONS["explore_behavior"]
        )
        assert "description" in v2_tools["explore_behavior"]["parameters"]["properties"]["symbol_ids"]

    # CLI flag `--prompt-profile legacy` works end-to-end.
    script_file = tmp_path / "leg.json"
    script_file.write_text(
        json.dumps([read("c1", "auth.py", 1, 2), answer("E3")]),
        encoding="utf-8",
    )
    assert main([
        "--data", str(root), "ask", snapshot, "Where is auth?",
        "--session", "cli-legacy", "--prompt-profile", "legacy", "--script", str(script_file),
    ]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["execution_status"] == "SUCCEEDED"


def test_complete_json_disables_deepseek_thinking():
    from pathlib import Path
    from types import SimpleNamespace

    from repoagent.models.chat_completions import ChatCompletionsAdapter
    from repoagent.models.config import ModelConfig

    cfg_path = Path(__file__).resolve().parents[2] / "config" / "deepseek-model.example.json"
    cfg = ModelConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
    captured = {}

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
            )

    class _FakeClient:
        chat = SimpleNamespace(completions=_FakeCompletions())

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    adapter = ChatCompletionsAdapter(
        cfg,
        api_key="dummy-key",
        native_thinking="high",
        client_factory=lambda _timeout: _FakeClient(),
    )
    out = adapter.complete_json("sys", "usr", max_tokens=256)
    assert out == {"ok": True}
    assert captured["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in captured["extra_body"]
    assert captured["max_tokens"] == 256


def test_english_memp_prompts_query_relations_handoff_and_global_symbol_scrubbing():
    import re

    from repoagent.execution.prompt_spec import CITATION_BOUNDARY, STABLE_SYSTEM
    from repoagent.graph_v3.answer import (
        FORMAT_INSTRUCTION,
        INSTRUCTION,
        LEGACY_INSTRUCTION,
        MODEL_TOOL_DESCRIPTIONS,
        NO_TOOLS_INSTRUCTION,
        REPAIR_INSTRUCTION,
    )
    from repoagent.graph_v3.memory.builder import BUILD_SYSTEM, TOOL_GOAL_DEFAULTS
    from repoagent.graph_v3.memory.desensitize import (
        TASK_FACT_LABELS,
        extract_trajectory_identifiers,
    )
    from repoagent.graph_v3.memory.judge import JUDGE_SYSTEM
    from repoagent.graph_v3.memory.retrieve import KEYWORD_SYSTEM
    from repoagent.graph_v3.memory.updater import ADJUST_SYSTEM
    from repoagent.graph_v3.session import SCHEMAS

    cjk = re.compile(r"[\u4e00-\u9fff]")
    # 1. All active v2 prompts, tool schemas, and MemP prompts/labels are unified in English.
    all_schema_texts = []
    for desc, schema in SCHEMAS.values():
        all_schema_texts.append(desc)
        for prop in schema["properties"].values():
            if prop.get("description"):
                all_schema_texts.append(prop["description"])
    for text in (
        STABLE_SYSTEM,
        CITATION_BOUNDARY,
        INSTRUCTION,
        REPAIR_INSTRUCTION,
        FORMAT_INSTRUCTION,
        NO_TOOLS_INSTRUCTION,
        *(v for d in MODEL_TOOL_DESCRIPTIONS.values() for v in d.values()),
        *all_schema_texts,
        BUILD_SYSTEM,
        KEYWORD_SYSTEM,
        ADJUST_SYSTEM,
        JUDGE_SYSTEM,
        *TASK_FACT_LABELS.values(),
        *TOOL_GOAL_DEFAULTS.values(),
    ):
        assert not cjk.search(text), f"unexpected CJK in unified English prompt/label: {text[:80]}"

    # 2. Explicit find_definitions -> query_relations transition cues in v2 only (LEGACY stays frozen).
    assert "out=callees/base classes" in INSTRUCTION and "in=callers/subclasses" in INSTRUCTION
    assert "out=callees/base classes" not in LEGACY_INSTRUCTION
    assert "query_relations" in MODEL_TOOL_DESCRIPTIONS["find_definitions"]["use_when"]
    assert "INHERITS" in MODEL_TOOL_DESCRIPTIONS["query_relations"]["use_when"]
    assert "bases" in SCHEMAS["query_relations"][1]["properties"]["direction"]["description"]

    # 3. Global scope scrubs repo-specific symbols while preserving tools/stdlib/protocols.
    traj = TurnTrajectory(
        session_id="s-abs",
        turn_id="t-abs",
        repo_key="github.com/getsentry/responses",
        snapshot_id="snap",
        commit="a" * 40,
        question="How does AsyncioServer interact with WorkerManager and assert_all_requests_are_fired?",
        model_id="m1",
        steps=[
            ToolStepSummary(
                call_id="c1",
                name="find_definitions",
                arguments={"name": "add_callback"},
                ok=True,
                hit_count=1,
            ),
            ToolStepSummary(
                call_id="c2",
                name="find_text",
                arguments={"text": "add_passthru", "path": "responses"},
                ok=True,
                hit_count=2,
            ),
        ],
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        tool_calls=2,
        task_type="flow",
    )
    idents = extract_trajectory_identifiers(traj)
    assert {"add_callback", "add_passthru", "AsyncioServer", "WorkerManager", "assert_all_requests_are_fired"} <= idents

    raw_entry = MemoryEntry(
        memory_id="mem_abs_1",
        scope="global",
        repo_key=None,
        task_type="flow",
        title="Trace AsyncioServer and add_callback registration",
        key_facts=["AsyncioServer lifecycle", "assert_all_requests_are_fired default", "HTTP/1.1 handling"],
        script=[
            "Use find_definitions to locate add_callback and check __init__ with max_depth=2.",
            "Call query_relations from WorkerManager before batched read_lines.",
            "Avoid reading add_passthru by guessing fixed line ranges; preserve functools.wraps.",
        ],
        anti_patterns=[
            "Do not blindly read around add_callback or assert_all_requests_are_fired without anchoring line numbers."
        ],
    )
    cleaned_global = desensitize_entry(
        raw_entry,
        source_repo_key=traj.repo_key,
        extra_identifiers=idents,
    )
    dumped = cleaned_global.model_dump_json()
    for leaked in ("add_callback", "add_passthru", "AsyncioServer", "WorkerManager", "assert_all_requests_are_fired"):
        assert leaked not in dumped, f"leaked repo-specific symbol in global memory: {leaked}"
    for kept in ("find_definitions", "query_relations", "read_lines", "max_depth", "__init__", "functools.wraps", "HTTP/1.1"):
        assert kept in dumped, f"over-scrubbed technical term: {kept}"

    # Repo-scoped entry preserves repo-specific identifiers.
    repo_entry = raw_entry.model_copy(update={"scope": "repo", "repo_key": traj.repo_key})
    cleaned_repo = desensitize_entry(repo_entry, source_repo_key=traj.repo_key, extra_identifiers=idents)
    assert "add_callback" in cleaned_repo.model_dump_json()


def test_sqlite_vec_memp_vector_index_sync_and_retrieval(tmp_path):
    pytest.importorskip("sqlite_vec")

    def _unit(vals):
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return struct.pack(f"<{len(vals)}f", *(v / norm for v in vals))

    class _DimEmbedder:
        identity = "test-vec0-4d"

        def embed(self, texts, *, query=False):
            vecs = []
            for text in texts:
                low = text.lower()
                if "signal" in low or "unix" in low or "windows" in low:
                    vecs.append(_unit([1.0, 0.1, 0.0, 0.0]))
                elif "version" in low or "package" in low:
                    vecs.append(_unit([0.0, 0.0, 1.0, 0.1]))
                else:
                    vecs.append(_unit([0.1, 1.0, 0.0, 0.0]))
            return vecs

    db_path = tmp_path / "vec_mem.sqlite3"
    embedder = _DimEmbedder()
    with MemoryStore(db_path) as store:
        assert store.vec_enabled is True
        e_sig = MemoryEntry(
            memory_id="mem_sig",
            scope="global",
            task_type="cross_layer",
            title="Cross-platform signal handling",
            key_facts=["windows vs unix signal handling", "graceful shutdown hooks"],
            script=["Use explore_behavior then read_lines."],
        )
        e_ver = MemoryEntry(
            memory_id="mem_ver",
            scope="global",
            task_type="location",
            title="Locate package version",
            key_facts=["package version constant"],
            script=["Use list_files then find_text."],
        )
        store.save_entry(e_sig, fact_vectors=embedder.embed(e_sig.key_facts), embedder_id=embedder.identity)
        store.save_entry(e_ver, fact_vectors=embedder.embed(e_ver.key_facts), embedder_id=embedder.identity)

        retriever = MemoryRetriever(store, embedder=embedder)
        cfg = MemoryConfig(mode="proceduralization", scope="global", top_k=2, min_score=0.1)
        recalled, meta = retriever.retrieve(
            "Why does server lifecycle use different signal handling on Windows vs Unix?",
            repo_key=None,
            config=cfg,
        )
        assert meta["backend"] == "sqlite_vec_avefact_bm25"
        assert recalled and recalled[0].entry.memory_id == "mem_sig"
        assert recalled[0].avefact_score is not None and recalled[0].avefact_score > 0.7

        # Deprecating an entry removes its rows from memory_fact_vec_map / memory_fact_vec.
        store.set_status("mem_sig", "deprecated", reason="test")
        cnt = store.db.execute(
            "SELECT COUNT(*) FROM memory_fact_vec_map WHERE memory_id='mem_sig'"
        ).fetchone()[0]
        assert cnt == 0
        recalled_after, _ = retriever.retrieve(
            "Windows vs Unix signal handling",
            repo_key=None,
            config=cfg,
        )
        assert all(item.entry.memory_id != "mem_sig" for item in recalled_after)


def test_memory_model_dir_decouples_memp_vectors_from_repo_vectors(
    prepared_graph, monkeypatch, capsys, tmp_path
):
    from pathlib import Path

    pytest.importorskip("sqlite_vec")
    root, snapshot, _ = prepared_graph
    fake_model_dir = tmp_path / "fake-e5"
    fake_model_dir.mkdir()
    created_dirs = []

    class _FakeE5:
        identity = "fake-e5-4d"

        def __init__(self, directory):
            created_dirs.append(Path(directory))

        def embed(self, texts, *, query=False):
            return [struct.pack("<4f", 1.0, 0.0, 0.0, 0.0) for _ in texts]

    def _fake_resolver(*, model_dir=None, embed_config=None, embed_env_file=None):
        assert model_dir is not None and embed_config is None
        return _FakeE5(model_dir)

    monkeypatch.setattr("repoagent.graph_v3.cli.resolve_memory_embedder", _fake_resolver)

    # Seed one active global memory in a separate DB.
    mem_db = tmp_path / "mem_only.sqlite3"
    with MemoryStore(mem_db) as store:
        store.save_entry(
            MemoryEntry(
                memory_id="mem_decoupled",
                scope="global",
                task_type="location",
                title="Decoupled MemP vector test",
                key_facts=["locate authentication definition"],
                script=["Use find_definitions then read_lines."],
            )
        )

    # 1. `status` with --memory-model-dir keeps repo vector_state disabled!
    assert main([
        "--data", str(root), "--memory-model-dir", str(fake_model_dir), "status", snapshot,
    ]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["vector_state"] == "disabled"

    # 2. `ask` with --memory-model-dir activates sqlite_vec_avefact_bm25 for MemP without repo vectors!
    script_file = tmp_path / "ask_script.json"
    script_file.write_text(
        json.dumps([read("d1", "auth.py", 1, 2), answer("E1")]),
        encoding="utf-8",
    )
    assert main([
        "--data", str(root), "ask", snapshot, "Where is auth?",
        "--session", "decoupled-s1",
        "--script", str(script_file),
        "--memory-mode", "proceduralization",
        "--memory-scope", "global",
        "--memory-db", str(mem_db),
        "--memory-model-dir", str(fake_model_dir),
    ]) == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert ask_out["execution_status"] == "SUCCEEDED"
    assert ask_out["memory"]["backend"] == "sqlite_vec_avefact_bm25"
    assert ask_out["memory"]["recalled"][0]["memory_id"] == "mem_decoupled"
    assert not (root / "vectors").exists()
    assert created_dirs and all(d == fake_model_dir for d in created_dirs)


def test_online_embedder_interface_and_anti_collapse_gating(tmp_path):
    from repoagent.graph_v3.memory.embedder import (
        LocalOnnxEmbedder,
        OnlineEmbedderConfig,
        OpenAICompatibleEmbedder,
    )

    # 1. Online OpenAI-compatible embedder loads config/env cleanly, batches, and normalizes.
    cfg_path = tmp_path / "embed.json"
    cfg_path.write_text(
        OnlineEmbedderConfig(
            model="text-embedding-3-small",
            base_url="https://embed.example/v1",
            api_key_env="TEST_EMBED_KEY",
            dimensions=16,
            batch_size=2,
            query_prefix="q: ",
            passage_prefix="p: ",
        ).model_dump_json(),
        encoding="utf-8",
    )
    calls = []

    def fake_transport(base_url, api_key, payload, timeout):
        calls.append((base_url, payload))
        data = []
        for idx, text in enumerate(payload["input"]):
            low = text.lower()
            if "signal" in low:
                vec = [3.0, 4.0] + [0.0] * 14
            elif "packaging" in low:
                vec = [0.0, 0.0, 5.0] + [0.0] * 13
            else:
                vec = [0.0, 0.0, 0.0, 1.0] + [0.0] * 12
            data.append({"index": idx, "embedding": vec})
        return {"data": data}

    online = OpenAICompatibleEmbedder.from_file(cfg_path, transport=fake_transport)
    vecs = online.embed(["signal handling", "packaging config", "signal shutdown"], query=True)
    assert len(vecs) == 3 and len(calls) == 2
    assert calls[0][1]["input"] == ["q: signal handling", "q: packaging config"]
    assert online.dimension == 16
    v0 = struct.unpack("<16f", vecs[0])
    assert abs(v0[0] - 0.6) < 1e-5 and abs(v0[1] - 0.8) < 1e-5

    # 2. LocalOnnxEmbedder auto-detects Qwen3-Embedding config without loading weights.
    qdir = tmp_path / "qwen3-embedding-0.6b-onnx"
    qdir.mkdir()
    (qdir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "hidden_size": 1024, "eos_token_id": 151643}),
        encoding="utf-8",
    )
    (qdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (qdir / "model.onnx").write_bytes(b"fake-onnx")
    local = LocalOnnxEmbedder(qdir)
    assert local.config.pooling == "last_token"
    assert local.config.append_eos is True
    assert local.dimension == 1024

    # 3. vector_min_score blocks off-topic recall; updater builds on task_type mismatch and skips off-topic adjust.
    db_path = tmp_path / "gating.sqlite3"
    with MemoryStore(db_path) as store:
        pkg = MemoryEntry(
            memory_id="mem_pkg",
            scope="global",
            task_type="exception",
            title="Diagnose build config dependency bottleneck",
            key_facts=["packaging config"],
            script=["Check build config."],
        )
        store.save_entry(pkg, fact_vectors=online.embed(pkg.key_facts), embedder_id=online.identity)
        retriever = MemoryRetriever(store, embedder=online)
        cfg = MemoryConfig(mode="proceduralization", scope="global", top_k=2)
        assert cfg.max_anti_patterns == 3
        assert cfg.vector_min_score == 0.48
        assert cfg.second_entry_min_score == 0.58

        # Orthogonal topic ("signal handling") gets avefact=0.0 -> blocked cleanly (0 recalled!).
        recalled, _ = retriever.retrieve("How does signal handling work?", repo_key=None, config=cfg)
        assert recalled == []

        # Anti-collapse: even if recalled top_score >= 0.72, different task_type still builds a new entry.
        updater = MemoryUpdater(store, embedder=online)
        traj = TurnTrajectory(
            session_id="s-grow",
            turn_id="t-grow",
            repo_key="github.com/org/repo",
            snapshot_id="snap",
            commit="a" * 40,
            question="How does signal handling propagate across layers?",
            model_id="m1",
            recalled_memories=[{"memory_id": "mem_pkg", "score": 0.78}],
            steps=[
                ToolStepSummary(
                    call_id="c1",
                    name="explore_behavior",
                    arguments={"question": "signal"},
                    ok=True,
                    evidence_ids=["E1"],
                    hit_count=1,
                )
            ],
            execution_status="SUCCEEDED",
            answer_status="answered",
            citation_validation="complete",
            cited_evidence_ids=["E1"],
            tool_calls=1,
            task_type="cross_layer",
        )
        out = updater.process_trajectory(
            traj, config=MemoryConfig(mode="proceduralization", scope="global", update="adjustment")
        )
        assert any(a.get("action") == "add" for a in out["actions"])

        # Off-topic friction (recalled score < vector_min_score) must NOT trigger adjust on mem_pkg.
        traj_friction = traj.model_copy(
            update={
                "turn_id": "t-fric",
                "recalled_memories": [{"memory_id": "mem_pkg", "score": 0.30}],
                "repair_rounds": 1,
            }
        )
        out_fric = updater.process_trajectory(
            traj_friction,
            config=MemoryConfig(mode="proceduralization", scope="global", update="adjustment"),
        )
        assert out_fric["actions"] == []


def test_full_and_head_tail_diagnostic_trace_budget_gate_and_cli_max_tool_calls(
    prepared_graph, capsys, tmp_path
):
    from repoagent.graph_v3.memory.desensitize import format_tool_trace
    from repoagent.graph_v3.memory.updater import grade_trajectory

    # 1. <= 30 steps: preserves ALL 20 steps (including tail steps 16-20!) with lightweight diagnostic tags.
    steps_20 = [
        ToolStepSummary(
            call_id=f"f{i}",
            name="find_text",
            arguments={"text": f"tok_{i}", **({"path": "pkg"} if i % 2 == 0 else {})},
            ok=True,
            hit_count=3,
        )
        for i in range(1, 18)
    ] + [
        ToolStepSummary(
            call_id="r18",
            name="read_lines",
            arguments={"ranges": [{"path": "a.py", "start_line": 1, "end_line": 20}, {"path": "b.py", "start_line": 1, "end_line": 10}]},
            ok=True,
            evidence_ids=["E1"],
            hit_count=2,
            truncated=True,
        ),
        ToolStepSummary(
            call_id="r19",
            name="read_lines",
            arguments={"ranges": [{"path": "c.py", "start_line": 1, "end_line": 10}]},
            ok=True,
            evidence_ids=["E2"],
            hit_count=1,
        ),
        ToolStepSummary(
            call_id="q20",
            name="query_relations",
            arguments={"symbol_id": "a" * 64, "direction": "out"},
            ok=True,
            hit_count=2,
        ),
    ]
    traj20 = TurnTrajectory(
        session_id="s-trace",
        turn_id="t-trace",
        repo_key="github.com/org/repo",
        snapshot_id="snap",
        commit="a" * 40,
        question="Trace complex architecture",
        model_id="m1",
        steps=steps_20,
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E1"],
        tool_calls=20,
        max_tool_calls=20,
        task_type="flow",
    )
    trace20 = format_tool_trace(traj20)
    assert len(trace20) == 20
    assert trace20[0]["step"] == 1 and trace20[0]["scoped"] is False
    assert trace20[1]["step"] == 2 and trace20[1]["scoped"] is True
    assert trace20[17]["step"] == 18 and trace20[17]["ranges"] == 2 and trace20[17]["cited"] is True and trace20[17]["truncated"] is True
    assert trace20[18]["step"] == 19 and trace20[18]["ranges"] == 1 and trace20[18]["cited"] is False
    assert trace20[19]["step"] == 20 and trace20[19]["tool"] == "query_relations"

    # 2. > 30 steps: preserves head 10 + omitted_steps marker + tail 20.
    steps_35 = [
        ToolStepSummary(call_id=f"c{i}", name="find_text", arguments={"text": "x", "path": "p"}, ok=True, hit_count=1)
        for i in range(1, 36)
    ]
    trace35 = format_tool_trace(traj20.model_copy(update={"steps": steps_35, "tool_calls": 35}))
    assert len(trace35) == 31
    assert trace35[9]["step"] == 10
    assert trace35[10] == {"omitted_steps": 5}
    assert trace35[11]["step"] == 16 and trace35[-1]["step"] == 35

    # 3. tool_budget_pressure triggers only when reaching max_tool_calls (18/20 is PASS_HIGH_QUALITY, 20/20 is PASS_WITH_FRICTION).
    traj18 = traj20.model_copy(update={"steps": steps_20[:18], "tool_calls": 18, "max_tool_calls": 20})
    grade18, reasons18 = grade_trajectory(traj18)
    assert grade18 == "PASS_HIGH_QUALITY" and reasons18 == []
    grade20, reasons20 = grade_trajectory(traj20)
    assert grade20 == "PASS_WITH_FRICTION" and "tool_budget_pressure" in reasons20

    # 4. CLI --max-tool-calls passes custom Limits cleanly without breaking default=20.
    root, snapshot, _ = prepared_graph
    script_file = tmp_path / "cap_script.json"
    script_file.write_text(
        json.dumps([read("c1", "auth.py", 1, 2), answer("E1")]),
        encoding="utf-8",
    )
    assert main([
        "--data", str(root), "ask", snapshot, "Where is auth?",
        "--session", "cli-cap", "--max-tool-calls", "30", "--script", str(script_file),
    ]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["execution_status"] == "SUCCEEDED"


def test_layered_repo_landmarks_single_root_and_scope_split(tmp_path):
    """Layered mode builds repo memories on single-root Python repos and keeps real repo landmarks."""
    from repoagent.graph_v3.memory.desensitize import (
        desensitize_arguments,
        has_repo_specific_structure,
    )

    # 1. Single top-level package repo (e.g. docker/transport/..., sanic/worker/...) still triggers repo memory.
    traj = TurnTrajectory(
        session_id="s-layered",
        turn_id="t-layered-1",
        repo_key="docker--docker-py",
        snapshot_id="snap-docker",
        commit="d" * 40,
        question="How does SSHHTTPAdapter configure its connection pool?",
        model_id="m1",
        steps=[
            ToolStepSummary(
                call_id="c1",
                name="find_definitions",
                arguments={"name": "SSHHTTPAdapter", "path": "docker/transport/sshadapter.py"},
                ok=True,
                hit_count=1,
                output_paths=["docker/transport/sshadapter.py"],
            ),
            ToolStepSummary(
                call_id="c2",
                name="read_lines",
                arguments={
                    "ranges": [
                        {"path": "docker/transport/sshadapter.py", "start_line": 10, "end_line": 40}
                    ]
                },
                ok=True,
                hit_count=1,
                evidence_ids=["E1"],
                output_paths=["docker/transport/sshadapter.py"],
            ),
        ],
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E1"],
        cited_snippets=[{"path": "docker/transport/sshadapter.py", "start_line": 10, "end_line": 40}],
        tool_calls=2,
        max_tool_calls=20,
        task_type="flow",
    )
    assert has_repo_specific_structure(traj) is True

    # 2. repo scope preserves concrete relative paths & symbol names while stripping line numbers; global strips both.
    repo_def_args = desensitize_arguments("find_definitions", {"name": "SSHHTTPAdapter", "path": "docker/transport/sshadapter.py", "line": 12}, scope="repo")
    assert repo_def_args == {"name": "SSHHTTPAdapter", "path": "docker/transport/sshadapter.py", "line": "<target_line>"}
    global_def_args = desensitize_arguments("find_definitions", {"name": "SSHHTTPAdapter", "path": "docker/transport/sshadapter.py", "line": 12}, scope="global")
    assert global_def_args == {"name": "<target_symbol>", "path": "<source_file>", "line": "<target_line>"}

    # 3. Layered updater builds missing repo memory even when a global memory already strongly matched (>= 0.72).
    store = MemoryStore(tmp_path / "layered.sqlite3")
    embedder = FakeEmbedder()
    try:
        global_mem = MemoryEntry(
            memory_id="mem_g_flow",
            scope="global",
            task_type="flow",
            title="Trace adapter initialization flow",
            key_facts=["trace cross-function call flow and state transitions", "adapter"],
            script=["Use find_definitions and read_lines"],
        )
        store.save_entry(global_mem)
        traj_with_global_hit = traj.model_copy(
            update={
                "recalled_memories": [
                    {"memory_id": "mem_g_flow", "scope": "global", "score": 0.82}
                ]
            }
        )
        updater = MemoryUpdater(store, embedder=embedder)
        cfg = MemoryConfig(mode="proceduralization", scope="layered", update="adjustment")
        outcome = updater.process_trajectory(traj_with_global_hit, config=cfg)
        added_scopes = [a.get("scope") for a in outcome["actions"] if a.get("action") == "add"]
        assert added_scopes == ["repo"]
        repo_entries = store.list_entries(scope="repo", repo_key="docker--docker-py", status="active")
        assert len(repo_entries) == 1
        assert "docker/transport/sshadapter.py" in repo_entries[0].model_dump_json()
        assert "SSHHTTPAdapter" in repo_entries[0].model_dump_json()
    finally:
        store.close()


def test_evidence_guided_memp_update_and_second_entry_gate(tmp_path, prepared_graph, capsys):
    """EvidenceBench feedback gates MemP build/adjust anonymously, and second_entry_min_score prunes 2nd hits."""
    from repoagent.graph_v3.memory.evidence_eval import evaluate_trajectory_evidence
    from repoagent.graph_v3.memory.updater import grade_trajectory

    refs = [
        {"path": "api/handler.py", "start_line": 1, "end_line": 4, "tier": "primary", "weight": 1.0},
        {"path": "service/order.py", "start_line": 1, "end_line": 4, "tier": "primary", "weight": 1.0},
    ]

    # 1. Trajectory that misses core file service/order.py -> FAIL even with complete citations.
    shallow = TurnTrajectory(
        session_id="s-ev",
        turn_id="t-ev-1",
        repo_key="demo",
        snapshot_id="snap",
        commit="a" * 40,
        question="How does handle call submit?",
        model_id="m1",
        steps=[
            ToolStepSummary(
                call_id="c1",
                name="read_lines",
                arguments={"ranges": [{"path": "api/handler.py", "start_line": 1, "end_line": 4}]},
                ok=True,
                hit_count=1,
                evidence_ids=["E1"],
                read_spans=[{"path": "api/handler.py", "start_line": 1, "end_line": 4}],
            )
        ],
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E1"],
        cited_snippets=[{"path": "api/handler.py", "start_line": 1, "end_line": 4}],
        tool_calls=1,
        max_tool_calls=20,
        task_type="flow",
    )
    fb_shallow = evaluate_trajectory_evidence(shallow, refs)
    assert fb_shallow is not None
    assert "missed_core_evidence" in fb_shallow["diagnosis"]
    # Anonymized: no file paths or symbol names leak into evidence_feedback!
    assert "api/handler.py" not in json.dumps(fb_shallow)
    assert "service/order.py" not in json.dumps(fb_shallow)
    grade_s, reasons_s = grade_trajectory(shallow.model_copy(update={"evidence_feedback": fb_shallow}))
    assert grade_s == "FAIL" and "evidence:missed_core_evidence" in reasons_s

    # 2. Clean trajectory covering both core spans with high precision -> PASS_HIGH_QUALITY.
    clean = shallow.model_copy(
        update={
            "steps": [
                ToolStepSummary(
                    call_id="c1",
                    name="read_lines",
                    arguments={"ranges": []},
                    ok=True,
                    hit_count=2,
                    evidence_ids=["E1", "E2"],
                    read_spans=[
                        {"path": "api/handler.py", "start_line": 1, "end_line": 4},
                        {"path": "service/order.py", "start_line": 1, "end_line": 4},
                    ],
                )
            ],
            "cited_evidence_ids": ["E1", "E2"],
            "cited_snippets": [
                {"path": "api/handler.py", "start_line": 1, "end_line": 4},
                {"path": "service/order.py", "start_line": 1, "end_line": 4},
            ],
        }
    )
    fb_clean = evaluate_trajectory_evidence(clean, refs)
    assert fb_clean is not None and fb_clean["diagnosis"] == []
    grade_c, reasons_c = grade_trajectory(clean.model_copy(update={"evidence_feedback": fb_clean}))
    assert grade_c == "PASS_HIGH_QUALITY" and reasons_c == []

    # 3. second_entry_min_score filters out weak 2nd entry while preserving Rank-1 and ultra-strong Rank-2.
    class ControlledEmbedder:
        dimension = 2
        identity = "ctrl-2d"

        def embed(self, texts, *, query=False):
            out = []
            for t in texts:
                low = t.lower()
                if query:
                    v = (1.0, 0.0)
                elif "strong2" in low:
                    v = (0.65, math.sqrt(1 - 0.65**2))
                elif "weak2" in low:
                    v = (0.50, math.sqrt(1 - 0.50**2))
                else:
                    v = (0.52, math.sqrt(1 - 0.52**2))
                out.append(struct.pack("<2f", *v))
            return out

    store = MemoryStore(tmp_path / "gate2.sqlite3")
    try:
        store.save_entry(MemoryEntry(memory_id="m1", scope="global", task_type="flow", title="Rank1", key_facts=["trace flow rank1"], script=["s1"]))
        store.save_entry(MemoryEntry(memory_id="m_weak2", scope="global", task_type="flow", title="Weak2", key_facts=["trace flow weak2"], script=["s2"]))
        retriever = MemoryRetriever(store, embedder=ControlledEmbedder())
        cfg = MemoryConfig(mode="proceduralization", scope="global", top_k=3, vector_min_score=0.48, second_entry_min_score=0.58)
        recalled, _ = retriever.retrieve("trace flow", repo_key="demo", config=cfg)
        assert [r.entry.memory_id for r in recalled] == ["m1"]

        store.save_entry(MemoryEntry(memory_id="m_strong2", scope="global", task_type="flow", title="Strong2", key_facts=["trace flow strong2"], script=["s3"]))
        recalled2, _ = retriever.retrieve("trace flow", repo_key="demo", config=cfg)
        assert [r.entry.memory_id for r in recalled2] == ["m_strong2"]

        # With second_entry_min_score=0.50, all >= 0.50 entries are admitted.
        cfg_open = cfg.model_copy(update={"second_entry_min_score": 0.50})
        recalled3, _ = retriever.retrieve("trace flow", repo_key="demo", config=cfg_open)
        assert [r.entry.memory_id for r in recalled3] == ["m_strong2", "m1", "m_weak2"]
    finally:
        store.close()

    # 4. End-to-end CLI memory train --reference-evidence blocks building a memory when core evidence is missed.
    root, snapshot, _ = prepared_graph
    qfile = tmp_path / "train_ev.jsonl"
    qfile.write_text(json.dumps({"id": "t1", "question": "How does handle call submit?"}) + "\n", encoding="utf-8")
    ref_file = tmp_path / "ref_ev.json"
    ref_file.write_text(
        json.dumps({"tasks": {"t1": {"spans": refs}}}),
        encoding="utf-8",
    )
    script_file = tmp_path / "train_ev_script.json"
    script_file.write_text(
        json.dumps([[read("c1", "api/handler.py", 1, 4), answer("E1")]]),
        encoding="utf-8",
    )
    mem_db = tmp_path / "train_ev_mem.sqlite3"
    assert (
        main(
            [
                "--data", str(root),
                "memory", "train", snapshot, str(qfile),
                "--session", "tr-ev",
                "--script", str(script_file),
                "--memory-scope", "global",
                "--memory-update", "adjustment",
                "--memory-db", str(mem_db),
                "--reference-evidence", str(ref_file),
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    item0 = out["items"][0]
    assert item0["update"]["grade"] == "FAIL"
    assert "missed_core_evidence" in item0["update"]["evidence_feedback"]["diagnosis"]
    with MemoryStore(mem_db) as check_store:
        assert check_store.list_entries(scope="global", status="active") == []

    # 5. Single recovered format_retry does not block clean trajectory; high-Trace unseen friction still builds via compaction.
    clean_fmt1 = clean.model_copy(update={"format_retries": 1, "evidence_feedback": fb_clean})
    g_fmt1, r_fmt1 = grade_trajectory(clean_fmt1)
    assert g_fmt1 == "PASS_HIGH_QUALITY" and r_fmt1 == []

    high_ev_friction = clean.model_copy(
        update={
            "turn_id": "t-ev-hi-fric",
            "tool_calls": 20,
            "max_tool_calls": 20,
            "evidence_feedback": {
                "weighted_recall_read": 0.95,
                "primary_hit_rate": 1.0,
                "evidence_precision_read": 0.35,
                "file_precision": 0.5,
                "ttfh": 3,
                "wasted_call_rate": 0.1,
                "trace_score": 75.0,
                "diagnosis": [],
            },
        }
    )
    with MemoryStore(tmp_path / "hi_fric.sqlite3") as hf_store:
        hf_updater = MemoryUpdater(hf_store, embedder=FakeEmbedder())
        hf_out = hf_updater.process_trajectory(
            high_ev_friction,
            config=MemoryConfig(mode="proceduralization", scope="global", update="adjustment"),
        )
        assert hf_out["grade"] == "PASS_WITH_FRICTION"
        assert any(a.get("action") == "add" for a in hf_out["actions"])



def test_v6_anti_drift_adjust_gate_and_dedomain_prompts(tmp_path):
    from repoagent.graph_v3.memory.builder import BUILD_SYSTEM
    from repoagent.graph_v3.memory.updater import ADJUST_SYSTEM

    cfg = MemoryConfig(mode="proceduralization", scope="global", update="adjustment")
    assert cfg.adjust_min_score == 0.56
    assert cfg.dedup_threshold == 0.74
    assert "de-domainization" in BUILD_SYSTEM
    assert "confirm no X exists" in BUILD_SYSTEM
    assert "anti-drift" in ADJUST_SYSTEM

    with MemoryStore(tmp_path / "v6_guard.sqlite3") as store:
        orig_script = [
            "Open with explore_behavior on packaging metadata to locate dependency declarations.",
            "Batch read_lines over manifest and build config files to verify version bounds.",
        ]
        g_entry = store.save_entry(
            MemoryEntry(
                memory_id="mem_dep_global",
                scope="global",
                task_type="location",
                title="Locating conditional dependency and packaging metadata rules",
                key_facts=["dependency rules", "packaging metadata"],
                script=orig_script,
            )
        )
        r_entry = store.save_entry(
            MemoryEntry(
                memory_id="mem_dep_repo",
                scope="repo",
                repo_key="org/demo",
                task_type="location",
                title="Repo packaging layout",
                key_facts=["packaging layout"],
                script=["Read pyproject.toml"],
            )
        )

        # 1. Borderline recall (avefact=0.49 < 0.56 even when blended score=0.69) must NOT trigger adjust.
        drifting_llm = ScriptedMemoryLLM(
            [
                {
                    "revisions": [
                        {
                            "memory_id": g_entry.memory_id,
                            "reason": "drifted into cache-clear domain",
                            "script": ["Inspect cache-clear metadata invalidation in package manager."],
                            "add_anti_pattern": "Scope find_text to <module_dir> before reading lines.",
                        }
                    ]
                }
            ],
            model_id="reflector-v6",
        )
        updater = MemoryUpdater(store, embedder=FakeEmbedder(), llm=drifting_llm)
        borderline_traj = TurnTrajectory(
            session_id="s-v6",
            turn_id="t-borderline",
            repo_key="org/other",
            snapshot_id="snap",
            commit="a" * 40,
            question="Why does package manager clear cache conditionally?",
            model_id="m1",
            recalled_memories=[
                {
                    "memory_id": g_entry.memory_id,
                    "score": 0.69,
                    "avefact_score": 0.49,
                    "scope": "global",
                }
            ],
            execution_status="SUCCEEDED",
            answer_status="answered",
            citation_validation="complete",
            repair_rounds=1,
            tool_calls=6,
            task_type="exception",
        )
        out_border = updater.process_trajectory(borderline_traj, config=cfg)
        assert out_border["actions"] == []
        still_v1 = store.get_entry(g_entry.memory_id)
        assert still_v1 is not None and still_v1.version == 1
        assert still_v1.stats.hits == 1
        assert still_v1.script == orig_script

        # 2. High-match recall (avefact=0.60 >= 0.56) triggers adjust on global entry,
        #    MUST preserve original script immutably and ONLY append clean anti_pattern!
        high_match_traj = borderline_traj.model_copy(
            update={
                "turn_id": "t-highmatch",
                "recalled_memories": [
                    {
                        "memory_id": g_entry.memory_id,
                        "score": 0.75,
                        "avefact_score": 0.60,
                        "scope": "global",
                    }
                ],
            }
        )
        out_high = updater.process_trajectory(high_match_traj, config=cfg)
        assert len(out_high["actions"]) == 1
        assert out_high["actions"][0]["action"] == "adjust"
        revised_g = store.get_entry(g_entry.memory_id)
        assert revised_g is not None and revised_g.version == 2
        assert revised_g.script == orig_script
        assert revised_g.anti_patterns == ["Scope find_text to <module_dir> before reading lines."]

        # 3. Same-repo entry still allows concrete script refinement on high-match adjust.
        repo_llm = ScriptedMemoryLLM(
            [
                {
                    "revisions": [
                        {
                            "memory_id": r_entry.memory_id,
                            "reason": "add setup.cfg step",
                            "script": ["Read pyproject.toml and setup.cfg"],
                            "add_anti_pattern": "Batch read both packaging manifests together.",
                        }
                    ]
                }
            ],
            model_id="reflector-v6",
        )
        repo_updater = MemoryUpdater(store, embedder=FakeEmbedder(), llm=repo_llm)
        repo_traj = borderline_traj.model_copy(
            update={
                "turn_id": "t-repo",
                "repo_key": "org/demo",
                "recalled_memories": [
                    {
                        "memory_id": r_entry.memory_id,
                        "score": 0.80,
                        "avefact_score": 0.65,
                        "scope": "repo",
                    }
                ],
            }
        )
        repo_updater.process_trajectory(
            repo_traj,
            config=MemoryConfig(mode="proceduralization", scope="repo", update="adjustment"),
        )
        revised_r = store.get_entry(r_entry.memory_id)
        assert revised_r is not None and revised_r.version == 2
        assert revised_r.script == ["Read pyproject.toml and setup.cfg"]


def test_v130_memp_prompts_and_grade_trajectory_align_with_p0c_tools():
    from repoagent.graph_v3.memory.builder import BUILD_SYSTEM, TOOL_GOAL_DEFAULTS
    from repoagent.graph_v3.memory.judge import JUDGE_SYSTEM
    from repoagent.graph_v3.memory.updater import ADJUST_SYSTEM, grade_trajectory

    for prompt in (BUILD_SYSTEM, ADJUST_SYSTEM, JUDGE_SYSTEM):
        assert "include_source=true" in prompt
        assert "omitted_symbols" in prompt
        assert "related_files" not in prompt

    assert "sibling components" in BUILD_SYSTEM
    assert "sibling components" in JUDGE_SYSTEM
    assert "include_source=true" in TOOL_GOAL_DEFAULTS["find_definitions"]
    assert "omitted_symbols" in TOOL_GOAL_DEFAULTS["read_lines"]
    assert "omitted_symbols" in TOOL_GOAL_DEFAULTS["explore_behavior"]

    # grade_trajectory symmetrically counts find_definitions(include_source=true) steps with evidence_ids.
    steps = [
        ToolStepSummary(
            call_id="fd_good",
            name="find_definitions",
            arguments={"name": "Core", "include_source": True},
            ok=True,
            evidence_ids=["E1"],
            hit_count=1,
        ),
        *[
            ToolStepSummary(
                call_id=f"fd_uncited_{i}",
                name="find_definitions",
                arguments={"name": f"Noise{i}", "include_source": True},
                ok=True,
                evidence_ids=[f"E{i+10}"],
                hit_count=1,
            )
            for i in range(5)
        ],
    ]
    traj = TurnTrajectory(
        session_id="s-v130",
        turn_id="t-v130",
        repo_key="org/demo",
        snapshot_id="snap",
        commit="a" * 40,
        question="What are the core components?",
        model_id="m1",
        steps=steps,
        execution_status="SUCCEEDED",
        answer_status="answered",
        citation_validation="complete",
        cited_evidence_ids=["E1"],
        cited_snippets=[{"path": "core.py"}],
        tool_calls=6,
        task_type="cross_layer",
    )
    grade, reasons = grade_trajectory(traj)
    assert grade == "PASS_WITH_FRICTION"
    assert any(r == "high_uncited_read_ratio:5/6" for r in reasons)

