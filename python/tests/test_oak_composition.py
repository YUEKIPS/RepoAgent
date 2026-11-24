"""Check composed paths, verified manifests and the normal ReAct evidence path."""

import json
from pathlib import Path

import pytest
from repoagent.execution.limits import Limits
from repoagent.models.mock import ScriptedModel
from repoagent.repositories.sources import descriptor


@pytest.mark.parametrize("oak_navigation,hybrid_navigation", [(False, False), (True, False), (True, True)])
def test_reviewed_composed_catalog_on_react_path(sdk_case, tmp_path, monkeypatch, oak_navigation, hybrid_navigation):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "oak"))
    import compose
    from benchmark import encoded
    from composed_tools import compile_functions, validate_functions
    from kernel import build_graph
    from paired import prepare_run
    from prepare import digest, extract_windows
    from refinement import compact_trace
    from react_adapter import run_oak

    snapshot, _, _, answer = sdk_case
    source = "src/OrderService.java"
    span = [source, 10, 10]
    commit = descriptor(snapshot).commit
    graph_case = {
        "question_id": "Q001", "repo": "fixture", "commit": commit,
        "excerpts": extract_windows(snapshot, commit, [span]),
    }
    kinds = ("Setting", "Rule", "Operation", "Failure", "Fallback")
    relations = (
        ("Higher", "Rule", "Setting", False),
        ("Lower", "Rule", "Setting", False),
        ("Raises", "Operation", "Failure", True),
        ("RecoversWith", "Failure", "Fallback", True),
    )
    draft = {
        "requirements": ["Find precedence and fallback"], "gaps": [],
        "entities": [{"name": name, "identity": "key", "properties": [{"name": "key", "type": "string"}]}
                     for name in kinds],
        "relations": [{"name": name, "source": start, "target": end, "conditional": conditional}
                      for name, start, end, conditional in relations],
        "design_evidence": [{"element": name, "question_id": "Q001", "path": source,
                             "start_line": 10, "end_line": 10}
                            for name in [*kinds, *(item[0] for item in relations)]],
    }
    chunk = {
        "repo": "fixture", "commit": commit,
        "entities": [{"type": kind, "properties": {"key": key}, "evidence": [span]}
                     for kind, key in (
                         ("Setting", "env"), ("Setting", "default"), ("Rule", "priority"),
                         ("Operation", "load"), ("Operation", "save"),
                         ("Failure", "load-failed"), ("Failure", "save-failed"), ("Fallback", "use-default"),
                     )],
        "relations": [{"type": kind, "source_id": start, "target_id": end,
                       "condition": condition, "evidence": [span]}
                      for kind, start, end, condition in (
                          ("Higher", "priority", "env", None),
                          ("Lower", "priority", "default", None),
                          ("Raises", "load", "load-failed", "file missing"),
                          ("Raises", "save", "save-failed", "disk full"),
                          ("RecoversWith", "load-failed", "use-default", "default configured"),
                      )],
    }
    case = {
        "question_id": "Q001", "repo": "fixture", "commit": commit, "question": "How does load recover?",
        "snapshot": str(snapshot), "graph_case": graph_case, "chunks": [chunk],
        "function": {"kind": "configuration_trace"},
    }
    original = {
        "cases": [case], "draft": draft,
        "draft_request": {"messages": [{}, {"content": json.dumps({"examples": [graph_case]})}]},
        "limits": {}, "model_config": {},
    }
    manifest = tmp_path / "manifest.json"
    raw = encoded(original)
    manifest.write_bytes(raw)
    functions = [
        {"name": "oak_precedence", "description": (
            "Use when checking the priority of a setting.\n"
            "Query accepts the name, keyword, or graph ID of a setting. "
            "Replace `<setting-name-or-id>` with its actual name or ID.\n"
            "Returns settings that the named setting overrides.\n"
            "Use a different tool when checking operation failure and recovery."
        ),
         "entity_type": "Setting",
         "steps": [{"relation": "Higher", "direction": "in"}, {"relation": "Lower", "direction": "out"}]},
        {"name": "oak_fallback", "description": (
            "Use when tracing operation failure and recovery.\n"
            "Query accepts the name, keyword, or graph ID of an operation. "
            "Replace `<operation-name-or-id>` with its actual name or ID.\n"
            "Returns failure conditions and the configured fallback.\n"
            "Use a different tool when checking setting priority."
        ),
         "entity_type": "Operation",
         "steps": [{"relation": "Raises", "direction": "out"}, {"relation": "RecoversWith", "direction": "out"}]},
    ]
    reversed_step = {**functions[1], "steps": [{"relation": "Raises", "direction": "in"}]}
    with pytest.raises(ValueError, match="type mismatch"):
        validate_functions([reversed_step], draft)

    profile = {"model": "deepseek-flash", "base_url": "https://example.invalid", "key_env": "COMPOSE_TEST_KEY"}
    request_dir = tmp_path / "composition"
    approval = compose.prepare(manifest, request_dir, profile, ["Preserve failure conditions."])
    request = json.loads((request_dir / "request.json").read_bytes())
    assert str(snapshot) not in request["messages"][1]["content"]
    assert "Preserve failure conditions." in request["messages"][1]["content"]
    assert "Query accepts" in request["messages"][0]["content"]
    with pytest.raises(ValueError, match="Invalid usage"):
        compose.validate_description("oak_fallback", "Trace a fallback.")
    with pytest.raises(ValueError, match="typed name-or-ID placeholder"):
        compose.validate_description("oak_fallback", functions[1]["description"].replace(
            "`<operation-name-or-id>`", "`load`"))
    monkeypatch.setenv("COMPOSE_TEST_KEY", "mock")
    mock_reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"functions": functions})}}]}
    monkeypatch.setattr(compose, "post_completion", lambda *_args, **_kwargs: encoded(mock_reply))
    compose.send(request_dir, approval, tmp_path / "unused.keys")
    with pytest.raises(FileExistsError):
        compose.send(request_dir, approval, tmp_path / "unused.keys")
    assert json.loads((request_dir / "proposal.json").read_bytes())["base_sha256"] == digest(raw)

    checks = tmp_path / "checks.json"
    expected = graph_case["excerpts"][0].copy()
    expected.pop("content")
    checks.write_bytes(encoded([
        {"question_id": "Q001", "function": name, "query": query, "evidence_status": status,
         "evidence": [expected] if status != "missing" else []}
        for name, query, status in (
            ("oak_precedence", "env", "found"),
            ("oak_fallback", "load", "found"),
            ("oak_fallback", "save", "partial"),
            ("oak_fallback", "unlisted", "missing"),
        )
    ]))
    output = tmp_path / "verified"
    outcomes = compose.install(manifest, request_dir / "proposal.json", checks, output)
    assert len(outcomes) == 4
    assert manifest.read_bytes() == raw
    catalog = json.loads((output / "manifest.json").read_bytes())["function_catalog"]
    graph = build_graph(draft, graph_case, [chunk])
    calls = compile_functions(graph, draft, catalog["functions"])

    proposed_descriptions = tmp_path / "descriptions.json"
    revised_description = functions[1]["description"].replace(
        "tracing operation failure and recovery", "tracing a failure branch to the configured recovery"
    )
    proposed_descriptions.write_bytes(encoded({
        functions[0]["name"]: functions[0]["description"],
        functions[1]["name"]: revised_description,
    }))
    variant = tmp_path / "redescribed"
    assert compose.redescribe(output / "manifest.json", proposed_descriptions, variant) == outcomes
    baseline = json.loads((output / "manifest.json").read_bytes())
    revised = json.loads((variant / "manifest.json").read_bytes())
    assert baseline["function_catalog"]["functions"][1]["description"] == functions[1]["description"]
    baseline["function_catalog"]["functions"][1]["description"] = revised_description
    assert revised == baseline
    assert revised["function_catalog"]["description_format"] == compose.DESCRIPTION_FORMAT
    if hybrid_navigation:
        hybrid = tmp_path / "hybrid.json"
        prepare_run(encoded(revised), "oak", hybrid, hybrid_navigation=True)
        inherited = tmp_path / "inherited.json"
        prepare_run(hybrid.read_bytes(), "oak", inherited)
        assert json.loads(inherited.read_bytes())["hybrid_navigation"] is True
        plain = tmp_path / "plain.json"
        prepare_run(hybrid.read_bytes(), "oak", plain, oak_navigation=False)
        plain_data = json.loads(plain.read_bytes())
        assert "hybrid_navigation" not in plain_data and "oak_navigation" not in plain_data
    assert compile_functions(graph, draft, revised["function_catalog"]["functions"])["oak_fallback"]("load") == (
        calls["oak_fallback"]("load")
    )
    assert calls["oak_precedence"]("default")["evidence_status"] == "missing"
    assert calls["oak_precedence"](".") == {"evidence_status": "missing", "matches": [], "truncated": False}
    assert calls["oak_fallback"]("load")["matches"][0]["steps"][1]["condition"] == "default configured"
    assert not calls["oak_fallback"]("save")["matches"][0]["complete"]

    answer["answer"]["citations"][0]["repo_id"] = "oak"
    for name, query in (("oak_precedence", "env"), ("oak_fallback", "load")):
        discovery = [{"kind": "tool_calls", "tool_calls": [{
            "call_id": "discover", "name": "list_entities",
            "arguments": {"entity_type": "Operation", "query": "loaad"},
        }]}] if oak_navigation else []
        model = ScriptedModel([
            *discovery,
            {"kind": "tool_calls", "tool_calls": [
                {"call_id": "1", "name": name, "arguments": {"query": "."}},
            ]},
            {"kind": "tool_calls", "tool_calls": [
                {"call_id": "2", "name": name, "arguments": {"query": query}},
            ]},
            answer,
        ])
        function = {"kind": "composed", "functions": revised["function_catalog"]["functions"]}
        result = run_oak(snapshot, case["question"], model, Limits(content_review_enabled=False),
                         graph, draft, function, oak_navigation=oak_navigation,
                         hybrid_navigation=hybrid_navigation).model_dump()
        assert result["answer_status"] == "answered", result
        assert result["citations"][0]["repo_id"] == "oak"
        tool_descriptions = {tool["name"]: tool["description"] for tool in model.requests[0].available_tools}
        expected_tools = {"oak_precedence", "oak_fallback"}
        if oak_navigation:
            expected_tools.add("list_entities")
        assert tool_descriptions.keys() == expected_tools
        assert tool_descriptions["oak_fallback"].startswith(revised_description)
        assert ('"entity_types":["Setting"' in model.requests[0].instruction) == oak_navigation
        events = [event for event in result["trace"] if event["event"] == "tool_result"]
        if oak_navigation:
            directory = events.pop(0)
            assert directory["ok"] and directory["name"] == "list_entities"
            assert directory["result"]["match_kind"] == "near_spelling"
            expected_entity = {"type": "Operation", "entity_id": "load", "name": "load"}
            if hybrid_navigation:
                expected_entity["has_first_hop"] = True
                assert any(step.get("items") == [expected_entity] for step in compact_trace(result))
            assert directory["result"]["items"] == [expected_entity]
            assert not model.requests[1].evidence
        empty, event = events
        assert empty["ok"] and empty["result"]["evidence_status"] == "missing"
        if hybrid_navigation:
            assert empty["result"]["graph_navigation"]["reason"] == "no_entity_of_required_type_matched"
            assert any(step.get("graph_navigation") == empty["result"]["graph_navigation"]
                       for step in compact_trace(result))
        assert event["ok"] and event["name"] == name
        assert event["result"]["matches"][0]["evidence"][0]["path"] == source
        assert any(item.path == source and item.evidence_id == result["citations"][0]["evidence_id"]
                   for item in model.requests[2 + int(oak_navigation)].evidence)
