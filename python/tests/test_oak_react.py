"""Exercise RepoAgent's normal evidence and answer validation with an isolated tool set."""

from pathlib import Path

import pytest

from repoagent.execution.limits import Limits
from repoagent.models.mock import ScriptedModel
from repoagent.repositories.sources import descriptor


@pytest.mark.parametrize("compound", [False, True])
def test_react_lookup_registers_normal_citation_and_blocks_builtin(sdk_case, monkeypatch, compound):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "oak"))
    from kernel import build_graph
    from react_adapter import run_oak
    from test_oak import DRAFT

    snapshot, _, _, answer = sdk_case
    manifest = descriptor(snapshot)
    span = ["src/OrderService.java", 10, 10]
    case = {"repo": "fixture", "commit": manifest.commit,
            "excerpts": [{"path": span[0], "start_line": 10, "end_line": 10}]}
    graph = build_graph(DRAFT, case, [{
        "repo": "fixture", "commit": manifest.commit,
        "entities": [{"type": "Setting", "properties": {"key": key}, "evidence": [span]}
                     for key in ("env", "default")],
        "relations": [{"type": "overrides", "source_id": "env", "target_id": "default",
                       "condition": "if provided", "evidence": [span]}],
    }])
    answer["answer"]["citations"][0]["repo_id"] = "oak"
    responses = [{"kind": "tool_calls", "tool_calls": [
        {"call_id": "1", "name": "read_file", "arguments": {"path": span[0]}}]}]
    if compound:
        function = {"kind": "configuration_trace"}
        responses.extend([
            {"kind": "tool_calls", "tool_calls": [
                {"call_id": "2", "name": "oak_find", "arguments": {"query": "env"}}]},
            {"kind": "tool_calls", "tool_calls": [
                {"call_id": "3", "name": "oak_trace",
                 "arguments": {"entity_type": "Setting", "entity_id": "env", "hops": 2}}]},
        ])
    else:
        function = {"relation": "overrides", "direction": "out"}
        responses.append({"kind": "tool_calls", "tool_calls": [
            {"call_id": "2", "name": "oak_lookup", "arguments": {"entity_id": "env"}}]})
    model = ScriptedModel([*responses, answer])
    result = run_oak(snapshot, "Find the source of env precedence", model,
                     Limits(content_review_enabled=False), graph, DRAFT, function)
    payload = result.model_dump()
    assert payload["answer_status"] == "answered", payload
    assert payload["citations"][0]["repo_id"] == "oak"
    assert payload["usage"]["tool_calls"] == (3 if compound else 2)
    assert "unknown_tool" in str(payload["trace"])
