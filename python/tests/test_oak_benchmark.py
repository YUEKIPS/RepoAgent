import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from repoagent.execution.agent import run_agent
from repoagent.execution.limits import Limits
from repoagent.models.mock import ScriptedModel
from repoagent.repositories.sources import descriptor


@pytest.fixture
def agentbench_root():
    configured = os.environ.get("REPOAGENT_AGENTBENCH_ROOT")
    repo = Path(__file__).resolve().parents[2]
    root = Path(configured) if configured else repo.parent.parent / "AgentBench"
    if not (root / "runner/workflow.py").is_file() or not (root / "standards/active.json").is_file():
        pytest.skip("Set REPOAGENT_AGENTBENCH_ROOT for the optional AgentBench integration")
    return root


@pytest.mark.parametrize("route", [None, "integration", "integration_prompt"])
def test_paired_benchmark_to_blind_grade(sdk_case, tmp_path, monkeypatch, route, agentbench_root):
    integration = route is not None
    prompt_comparison = route == "integration_prompt"
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "scripts" / "oak"))
    from benchmark import collect_grades, compare_pairs, prepare_grading, use_agentbench, write_new
    from construction_judging import judge
    from model_api import load_profiles
    from kernel import build_graph
    from paired import main, prepare_run, run_pairs
    from prepare import digest
    from react_adapter import OAK_FIRST_GUIDANCE, run_oak
    from refinement import apply, prepare_diagnosis
    from test_oak import DRAFT

    workflow = use_agentbench(agentbench_root)
    from parallel_results import normalize

    bench_root = tmp_path / "bench"
    for name in ("protocol", "standards"):
        shutil.copytree(workflow.ROOT / name, bench_root / name)
    document = workflow.ROOT / "docs" / "evaluation-package-standard.md"
    (bench_root / "docs").mkdir()
    shutil.copy2(document, bench_root / "docs" / document.name)
    monkeypatch.setattr(workflow, "ROOT", bench_root)

    snapshot, query, plan, answer = sdk_case
    path = "src/OrderService.java"
    commit = descriptor(snapshot).commit
    case = {"question_id": "Q001", "repo": "fixture/example", "commit": commit,
            "excerpts": [{"path": path, "start_line": 10, "end_line": 10}]}
    evidence = [[path, 10, 10]]
    chunks = [{"repo": case["repo"], "commit": commit,
               "entities": [{"type": "Setting", "properties": {"key": key}, "evidence": evidence}
                            for key in ("env", "default")],
               "relations": [{"type": "overrides", "source_id": "env", "target_id": "default",
                              "condition": "if supplied", "evidence": evidence}]}]
    function = {"relation": "overrides", "direction": "out"}
    entry = {**{k: case[k] for k in ("question_id", "repo", "commit")},
             "snapshot": str(snapshot), "question": query.question,
             "graph_case": case, "function": function, "chunks": chunks}
    limits = Limits(content_review_enabled=False, max_tool_calls=3 if prompt_comparison else 20)

    def baseline(current, root):
        scripted = ScriptedModel([plan,
            {"kind": "tool_calls", "tool_calls": [{"name": "read_file", "call_id": "a",
                "arguments": {"repo_id": "fixture", "path": path, "start_line": 10, "end_line": 10}}]},
            answer])
        return run_agent({"fixture": root}, query, scripted, limits)

    def oak(current, root):
        alternate = copy.deepcopy(answer)
        alternate["answer"]["citations"][0]["repo_id"] = "oak"
        scripted = ScriptedModel([
            {"kind": "tool_calls", "tool_calls": [{"name": "oak_lookup", "call_id": "b",
                                                   "arguments": {"entity_id": "env"}}]},
            alternate])
        return run_oak(root, current["question"], scripted, limits, build_graph(DRAFT, case, chunks),
                       DRAFT, function)

    batch, export, prepared, grades = (tmp_path / name for name in ("batch", "export", "prepared", "grades"))
    if integration:
        draft = copy.deepcopy(DRAFT)
        for span in draft["design_evidence"]:
            span.update(path=path, start_line=10, end_line=10)
        source = tmp_path / "source.json"
        write_new(source, {"draft": draft, "draft_request": {"messages": [{},
                           {"content": json.dumps({"examples": [case]})}]},
                           "cases": [entry], "limits": limits.model_dump(), "model_config": {}})
        base_bytes = source.read_bytes()
        run_manifest = tmp_path / "integration.json"
        monkeypatch.setattr(sys, "argv", ["paired", str(source), str(run_manifest),
                                         "--prepare-run", route])
        main()
        assert source.read_bytes() == base_bytes
        run = workflow.read(run_manifest)
        assert run["source_manifest_sha256"] == digest(base_bytes)
        assert run["cases"] == [entry]
        control = "oak_with_source_control" if prompt_comparison else "oak"
        expected_modes = [control, "oak_with_source"]
        assert run["answer_modes"] == expected_modes
        assert run.get("oak_first", False) is prompt_comparison
        if prompt_comparison:
            single = tmp_path / "single.json"
            prepare_run(base_bytes, "oak_with_source", single, oak_first=True)
            disabled = tmp_path / "disabled.json"
            prepare_run(single.read_bytes(), "oak_with_source", disabled)
            assert workflow.read(single)["oak_first"] is True
            assert "oak_first" not in workflow.read(disabled)
            with pytest.raises(ValueError, match="requires source-assisted OaK"):
                prepare_run(base_bytes, "construction", tmp_path / "invalid.json", oak_first=True)
        alternate = copy.deepcopy(answer)
        alternate["answer"]["citations"][0]["repo_id"] = "oak"
        lookup = {"kind": "tool_calls", "tool_calls": [
            {"name": "oak_lookup", "call_id": "a", "arguments": {"entity_id": "env"}}]}
        read = {"kind": "tool_calls", "tool_calls": [
            {"name": "read_file", "call_id": "b",
             "arguments": {"repo_id": "oak", "path": path, "start_line": 9, "end_line": 9}}]}
        search = {"kind": "tool_calls", "tool_calls": [
            {"name": "search_code", "call_id": "c", "arguments": {"queries": ["createOrder"]}}]}
        mocks = tmp_path / "mocks.json"
        hybrid_responses = [lookup, read, search, alternate]
        write_new(mocks, {"Q001": {
            control: hybrid_responses if prompt_comparison else [lookup, read, alternate],
            "oak_with_source": hybrid_responses,
        }})
        captured = []

        def capture(responses):
            model = ScriptedModel(responses)
            captured.append(model)
            return model

        monkeypatch.setattr("repoagent.models.mock.ScriptedModel", capture)
        monkeypatch.setattr(sys, "argv", ["paired", str(run_manifest), str(batch),
                                         "--mock-responses", str(mocks)])
        main()
        summary = workflow.read(batch / "summary.final.json")
        assert summary.get("oak_first", False) is prompt_comparison
        rows = summary["results"]
        control_result, hybrid = [workflow.read(batch / "cases" / row["case_id"] / "stdout.sanitized")
                                  for row in rows]
        assert len(captured) == 2
        before, after = (model.requests for model in captured)
        assert all(OAK_FIRST_GUIDANCE not in request.instruction for request in before)
        if prompt_comparison:
            from repoagent.models.chat_payload import build_payload
            from repoagent.models.config import ModelConfig

            config = ModelConfig.model_validate(workflow.read(repo / "config" / "deepseek-model.example.json"))
            before_wire, after_wire = [build_payload(requests[0], config, None) for requests in (before, after)]
            assert before_wire["tools"] == after_wire["tools"]
            before_system = before_wire["messages"][0]
            after_system = after_wire["messages"][0]
            assert before_system["role"] == after_system["role"] == "system"
            assert after_system["content"].replace("\n\n" + OAK_FIRST_GUIDANCE, "", 1) == before_system["content"]
            assert len(before) == len(after) == 4
            assert all(a.available_tools == b.available_tools for a, b in zip(before, after))
            assert [x["name"] for x in before[0].available_tools] == ["search_code", "read_file", "oak_lookup"]
            assert all(a.instruction == b.instruction + "\n\n" + OAK_FIRST_GUIDANCE
                       for a, b in zip(after[:3], before[:3]))
            assert not after[-1].available_tools and after[-1].instruction == before[-1].instruction
        else:
            assert all(OAK_FIRST_GUIDANCE not in request.instruction for request in after)
            assert any(x.get("name") == "read_file" and x.get("error") is not None
                       for x in control_result["trace"] if x["event"] == "tool_result")
        assert {x["name"] for x in hybrid["trace"] if x["event"] == "tool_result" and x["ok"]} == {
            "oak_lookup", "read_file", "search_code",
        }
        assert all(r["answer_status"] == "answered" for r in (control_result, hybrid))
    else:
        rows = run_pairs([entry], batch, normalize, baseline, oak)
    assert [row["status"] for row in rows] == ["completed", "completed"]
    refs = tmp_path / "refs.json"
    write_new(refs, [{"local_id": "Q001", "repo": case["repo"], "commit_id": commit,
                      "question": query.question, "question_zh": "createOrder 在哪里？",
                      "reference_answer": "See src/OrderService.java."}])
    if integration:
        grading = tmp_path / "grading"
        profile = load_profiles()["judge"]
        with pytest.raises(ValueError, match="does not match the run manifest"):
            judge(source, refs, batch, tmp_path / "wrong-branch", agentbench_root, profile)
        judge(run_manifest, refs, batch, grading, agentbench_root, profile)
        export, prepared = grading / "export", grading / "requests"
        plan = workflow.read(prepared / "plan.json")
        package = export / "judge-package.zip"
    else:
        workflow.build_package(batch, refs, export)
        package = export / "judge-package.zip"
        with pytest.raises(ValueError, match="omits a cited file"):
            prepare_grading(workflow, package, {"Q001": ["README.md"]}, tmp_path / "bad-scope")
        plan = prepare_grading(workflow, package, {"Q001": [path]}, prepared)
    assert plan["request_count"] == 2
    for item in plan["requests"]:
        aid = item["answer_id"]
        request = workflow.read(prepared / f"{aid}.request.json")
        user = json.loads(request["messages"][1]["content"])
        assert set(user) == {"question", "candidate", "source_files", "full_source_scope"}
        assert user["candidate"]["answer_id"] == aid
        result = {"answer_id": aid, "status": "scored", "scores": dict.fromkeys(workflow.AXES, 7),
                  "rationale": dict.fromkeys(workflow.AXES, "Synthetic fixture only."), "citation_notes": []}
        write_new(prepared / f"{aid}.attempt.json", item)
        write_new(prepared / f"{aid}.response.json", {
            "model": "scripted-mock", "usage": None, "choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps({"result": result, "review_notes": []})}}]})
    assert collect_grades(workflow, package, prepared, grades)["accepted"] == 2
    report = grades / "paired-report.json"
    compare_pairs(workflow, grades / "agentbench-receipt", report)
    comparison = workflow.read(report)
    assert comparison["counts"] == {"improved": 0, "regressed": 0, "tied": 1, "unscorable": 0}
    if integration:
        assert comparison["answer_modes"] == expected_modes
        assert comparison.get("oak_first", False) is prompt_comparison
        assert set(expected_modes) <= comparison["pairs"]["Q001"].keys()
        output = tmp_path / "diagnosis"
        prepare_diagnosis(run_manifest, batch, grades / "agentbench-receipt", package,
                          workflow, profile, output)
        assert workflow.read(output / "plan.json")["role"] == "integration-diagnosis"
        prepared_diagnosis = workflow.read(output / "request.json")
        cases = json.loads(prepared_diagnosis["messages"][1]["content"])["cases"]
        assert {row["arm"] for row in cases[0]["answers"]} == set(expected_modes)
        assert ("Both arms have identical OaK" in prepared_diagnosis["messages"][0]["content"]) is prompt_comparison
        with pytest.raises(ValueError, match="Revisions require a construction run"):
            apply(run_manifest, {}, tmp_path / "wrong-revision", load_profiles()["extraction"])


def test_pure_oak_scores_and_diagnoses_without_baseline(sdk_case, tmp_path, monkeypatch, agentbench_root):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "scripts" / "oak"))
    from benchmark import use_agentbench, write_new
    import construction_judging
    from model_api import load_profiles
    import paired
    from prepare import digest
    from refinement import prepare_diagnosis
    from test_oak import DRAFT

    workflow = use_agentbench(agentbench_root)
    bench_root = tmp_path / "bench"
    for name in ("protocol", "standards"):
        shutil.copytree(workflow.ROOT / name, bench_root / name)
    (bench_root / "docs").mkdir()
    shutil.copy2(workflow.ROOT / "docs" / "evaluation-package-standard.md", bench_root / "docs")
    monkeypatch.setattr(workflow, "ROOT", bench_root)
    snapshot, query, _, answer = sdk_case
    path = "src/OrderService.java"
    commit = descriptor(snapshot).commit
    case = {"question_id": "Q001", "repo": "fixture/example", "commit": commit,
            "excerpts": [{"path": path, "start_line": 10, "end_line": 10}]}
    evidence = [[path, 10, 10]]
    chunks = [{"repo": case["repo"], "commit": commit,
               "entities": [{"type": "Setting", "properties": {"key": key}, "evidence": evidence}
                            for key in ("env", "default")],
               "relations": [{"type": "overrides", "source_id": "env", "target_id": "default",
                              "condition": "if supplied", "evidence": evidence}]}]
    entry = {**{k: case[k] for k in ("question_id", "repo", "commit")},
             "snapshot": str(snapshot), "question": query.question, "graph_case": case,
             "function": {"relation": "overrides", "direction": "out"}, "chunks": chunks}
    draft = copy.deepcopy(DRAFT)
    for span in draft["design_evidence"]:
        span.update(path=path, start_line=10, end_line=10)
    run = tmp_path / "run.json"
    write_new(run, {"answer_modes": ["oak"], "model_config": {}, "cases": [entry], "draft": draft,
                    "limits": Limits(content_review_enabled=False).model_dump(),
                    "draft_request": {"messages": [{}, {"content": json.dumps({"examples": [case]})}]}})
    alternate = copy.deepcopy(answer)
    alternate["answer"]["citations"][0]["repo_id"] = "oak"
    mocks = tmp_path / "mocks.json"
    write_new(mocks, {"Q001": {"oak": [{"kind": "tool_calls", "tool_calls": [
        {"name": "oak_lookup", "call_id": "b", "arguments": {"entity_id": "env"}}]}, alternate]}})
    batch = tmp_path / "batch"
    monkeypatch.setattr(sys, "argv", ["paired", str(run), str(batch), "--mock-responses", str(mocks)])
    monkeypatch.setattr(paired, "live_answer_configs", lambda *_a, **_k: pytest.fail("Unexpected live answer"))
    paired.main()
    assert [x["case_id"] for x in workflow.read(batch / "summary.final.json")["results"]] == ["q001-repoagent-r1"]

    def canned_judge(requests, approved, **_):
        plan = workflow.read(requests / "plan.json")
        assert approved == digest((requests / "plan.json").read_bytes())
        assert plan["request_count"] == 1
        [item] = plan["requests"]
        aid = item["answer_id"]
        write_new(requests / f"{aid}.attempt.json", item)
        response = {"answer_id": aid, "status": "scored", "scores": dict.fromkeys(workflow.AXES, 9),
                    "rationale": dict.fromkeys(workflow.AXES, "Synthetic fixture."), "citation_notes": []}
        write_new(requests / f"{aid}.response.json", {"usage": None, "choices": [{"finish_reason": "stop",
            "message": {"content": json.dumps({"result": response, "review_notes": []})}}]})
        return [{"answer_id": aid, "status": "received"}]

    monkeypatch.setattr(construction_judging, "send_once", canned_judge)
    refs = tmp_path / "refs.json"
    write_new(refs, [{"local_id": "Q001", "repo": case["repo"], "commit_id": commit,
                      "question": query.question, "question_zh": "createOrder 在哪里？",
                      "reference_answer": "See src/OrderService.java."}])
    grading = tmp_path / "grading"
    profile = load_profiles()["judge"]
    construction_judging.judge(run, refs, batch, grading, agentbench_root, profile, send=True)
    report = workflow.read(grading / "oak-report.json")
    assert report["mean_total"] == 45 and report["historical_reference_out_of_50"] == pytest.approx(1449 / 31)
    assert report["historical_reference_answer_cost_off_peak_usd"] == pytest.approx(0.35842095 / 31)
    assert report["difference_vs_historical_reference"] == pytest.approx(45 - 1449 / 31)
    assert report["answer_modes"] == ["oak"] and set(report["cases"]) == {"Q001"}
    assert not (grading / "paired-report.json").exists()
    diagnosis = tmp_path / "diagnosis"
    prepare_diagnosis(run, batch, grading / "grades/agentbench-receipt", grading / "export/judge-package.zip",
                      workflow, profile, diagnosis)
    assert workflow.read(diagnosis / "plan.json")["role"] == "refinement"
    q = workflow.read(diagnosis / "request.json")
    assert "historical reference" in q["messages"][0]["content"]
    assert [x["arm"] for x in json.loads(q["messages"][1]["content"])["cases"][0]["answers"]] == ["oak"]


def test_baseline_only_run_uses_no_graph(sdk_case, tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "scripts" / "oak"))
    import paired
    from benchmark import write_new
    from prepare import read_json

    snapshot, query, plan, answer = sdk_case
    manifest = tmp_path / "native.json"
    write_new(manifest, {"cases": [{"question_id": "Q001", "repo": "fixture/example",
                                  "commit": query.commit, "question": query.question,
                                  "snapshot": str(snapshot)}],
                         "answer_modes": ["baseline"], "model_config": {},
                         "limits": Limits(content_review_enabled=False).model_dump()})
    alternate = copy.deepcopy(answer)
    alternate["answer"]["citations"][0]["repo_id"] = "oak"
    read = {"kind": "tool_calls", "tool_calls": [
        {"name": "read_file", "call_id": "a",
         "arguments": {"repo_id": "oak", "path": "src/OrderService.java",
                       "start_line": 10, "end_line": 10}}]}
    mocks = tmp_path / "mocks.json"
    write_new(mocks, {"Q001": {"baseline": [plan, read, alternate]}})
    batch = tmp_path / "native"
    monkeypatch.setattr(sys, "argv", ["paired", str(manifest), str(batch),
                                     "--mock-responses", str(mocks)])

    def unexpected_graph(*args):
        pytest.fail("Baseline-only execution attempted to build a graph")

    monkeypatch.setattr(paired, "build_graph", unexpected_graph)
    paired.main()
    summary = read_json(batch / "summary.final.json")
    assert summary["answer_modes"] == ["baseline"]
    assert len(summary["results"]) == 1 and summary["results"][0]["answer_status"] == "answered"


def test_paired_frozen_answer_accounts_use_their_own_key_files(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts" / "oak"))
    from model_api import answer_config_fields, load_profiles
    from paired import live_answer_configs

    profiles = load_profiles(root / "config" / "oak-models.example.json")
    template = json.loads((root / "config" / "deepseek-model.example.json").read_bytes())
    frozen = answer_config_fields(template, profiles)
    oa, ba = profiles["answer"]["key_env"], profiles["baseline_answer"]["key_env"]
    monkeypatch.delenv(oa, raising=False)
    monkeypatch.delenv(ba, raising=False)
    oak_keys = tmp_path / "oak.env"
    baseline_keys = tmp_path / "baseline.env"
    oak_keys.write_text(f"{oa}=synthetic-oak\n", encoding="utf-8")
    baseline_keys.write_text(f"{ba}=synthetic-baseline\n", encoding="utf-8")

    pair = live_answer_configs(frozen, profiles, oak_keys, baseline_keys)
    assert pair["baseline"][1] == "synthetic-baseline"
    assert pair["oak"][1] == "synthetic-oak"
    assert pair["baseline"][0].model == pair["oak"][0].model == "deepseek-flash"
    assert pair["baseline"][0].account_scope != pair["oak"][0].account_scope

    integrated = live_answer_configs(frozen, profiles, oak_keys, tmp_path / "absent.env",
                                     modes=("oak", "oak_with_source"))
    assert integrated["oak"] == integrated["oak_with_source"] == pair["oak"]
    native = live_answer_configs(frozen, profiles, tmp_path / "absent.env", baseline_keys,
                                 modes=("baseline",))
    assert native == {"baseline": pair["baseline"]}

    legacy = live_answer_configs({"model_config": frozen["model_config"]}, profiles, oak_keys, baseline_keys)
    assert legacy["baseline"] == legacy["oak"]
    frozen["baseline_model_config"]["generation"] = {"temperature": 0.5}
    with pytest.raises(ValueError, match="identical answer settings"):
        live_answer_configs(frozen, profiles, oak_keys, baseline_keys)
