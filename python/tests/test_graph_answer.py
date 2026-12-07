"""Offline evidence acceptance through the candidate entry point and the SDK wire."""

import json
from contextlib import closing
from unittest.mock import MagicMock

import pytest
from model_fixtures import model_config, response
from openai.types.chat import ChatCompletion
from test_graph_v3 import PYTHON, commit

from repoagent.execution.limits import Limits
from repoagent.execution.model_session import ModelSession
from repoagent.execution.usage_store import UsageStore
from repoagent.graph_v3.answer import GraphAnswers
from repoagent.graph_v3.cli import main
from repoagent.graph_v3.evidence import project_source
from repoagent.graph_v3.index import build
from repoagent.graph_v3.report import render_report
from repoagent.graph_v3.session import InvestigationSession
from repoagent.graph_v3.source import git, prepare
from repoagent.graph_v3.tools import Investigation
from repoagent.models.base import ModelServiceError
from repoagent.models.chat_completions import ChatCompletionsAdapter
from repoagent.models.chat_payload import compact_schema
from repoagent.models.factory import create_adapter, load_model_credential
from repoagent.models.mock import ScriptedModel
from repoagent.models.transport import require_windows_loopback


@pytest.fixture
def prepared_graph(tmp_path):
    repo, root = tmp_path / "repo", tmp_path / "graph"
    repo.mkdir()
    git(repo, "init", "--quiet")
    version = commit(repo, PYTHON | {"long.txt": "<" + "a" * 20_000 + "终点\n"})
    snapshot = prepare(root, repo, version)
    build(root, snapshot)
    return root, snapshot, version


def tool(call_id, name, **arguments):
    return {
        "kind": "tool_call",
        "tool_call": {
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
        },
    }


def reply(identifier, text="Observed text."):
    return {
        "answer_status": "answered",
        "paragraphs": [{"paragraph_id": "P1", "markdown": text, "evidence_ids": [identifier]}],
    }


def answer(identifier, text="Observed text."):
    return {"kind": "paragraph_answer", "paragraph_answer": reply(identifier, text)}


def read(call_id, path, start, end, **extra):
    return tool(
        call_id,
        "read_lines",
        ranges=[
            {"path": path, "start_line": start, "end_line": end} | extra,
        ],
    )


def test_graph_answer_sources_and_follow_up(prepared_graph):
    root, snapshot, version = prepared_graph
    with closing(Investigation(root, snapshot)) as inv:
        cursor = inv.read_lines([{"path": "long.txt", "start_line": 1, "end_line": 1}])[
            "items"
        ][0]["next_cursor"]
        with closing(InvestigationSession(root, inv, "question")) as session:
            graph = GraphAnswers(session)
            model = ScriptedModel(
                [
                    tool("find", "find_text", text="库存不足"),
                    read("read1", "checkout.py", 5, 7),
                    read("read2", "checkout.py", 6, 8),
                    read("repeat", "checkout.py", 6, 8),
                    read("partial", "long.txt", 1, 1),
                    read("rest", "long.txt", 1, 1, cursor=cursor),
                    answer("E3", "<answer>"),
                    ModelServiceError(code="model_output_truncated"),
                ]
            )
            result = graph.ask("What is the source?", model)
            assert result["execution_status"] == "SUCCEEDED", result
            assert len(model.responses) == 1 and result["usage"]["model_requests"] == 7
            assert [e.evidence_id for e in model.requests[-1].evidence] == [
                "E1",
                "E2",
                "E3",
                "E4",
            ]
            assert not model.requests[
                1
            ].evidence  # Text search provided only navigation.
            assert [
                (e.start_line, e.end_line) for e in model.requests[-1].evidence
            ] == [
                (5, 7),
                (6, 8),
                (1, 1),
                (1, 1),
            ]
            assert result["review"] == {"status": "skipped", "reason": "disabled"}
            citation = result["citations"][0]
            assert citation["commit"] == version and citation["path"] == "long.txt"
            assert citation["start_line"] == citation["end_line"] == 1
            preview = graph.preview(result["turn_id"], 0)
            assert len(preview["text"]) == 16_384 and preview["truncated"]
            assert "终点" not in preview["text"]
            report = render_report(graph, result)
            assert "&lt;answer&gt;" in report and "终点" not in report
            assert "long.txt:1" in report and "截断片段" in report
            assert result["answer"] == "<answer>\n\n## Sources\n- `long.txt` (line 1)"
            assert '<a class="citation" href="#E3">long.txt:1</a>' in report
            manifests = [
                json.loads(r[0])
                for r in session.db.execute(
                    "SELECT manifest FROM qa_request ORDER BY rowid",
                )
            ]
            assert [row["evidence_id"] for row in manifests[-1]] == [
                "E1",
                "E2",
                "E3",
                "E4",
            ]
            assert {row[0] for row in session.db.execute("SELECT stage FROM qa_request")} == {"act"}

        with closing(InvestigationSession(root, inv, "question")) as session:
            graph = GraphAnswers(session)
            assert graph.preview(result["turn_id"], 0) == preview
            failed = graph.ask(
                "Cite what you already saw", ScriptedModel([answer("E3")]),
                Limits(max_model_requests=1),
            )
            assert failed["answer_status"] == "insufficient_evidence" and not failed["citations"]
            model = ScriptedModel(
                [
                    read("partial", "long.txt", 1, 1),
                    answer("E3"),
                    answer("E991"),
                ]
            )
            follow_up = graph.ask("Read the first page again", model)
            assert model.requests[0].session_messages[0]["answer"] == "<answer>"
            assert follow_up["citations"][0]["evidence_id"] == "E3"
            assert follow_up["review"] == {
                "status": "skipped",
                "reason": "disabled",
            }
            assert len(model.requests) == 2
            unlinked = answer("E3")
            unlinked["paragraph_answer"]["paragraphs"].append({"paragraph_id": "P2", "markdown": "Unlinked."})
            invalid = graph.ask(
                "Read and cite both claims",
                ScriptedModel([read("partial", "long.txt", 1, 1), unlinked]),
                Limits(max_model_requests=2),
            )
            assert invalid["citation_validation"] == "partial"
            assert invalid["answer"].startswith("Observed text.\n\n> **Scope notes**\n")
            assert "Unlinked." not in invalid["answer"] and "Omitted 1 additional section(s)" in invalid["answer"]
            assert "## Sources\n- `long.txt` (line 1)" in invalid["answer"]
            assert graph.previous_turns(1)[0]["answer"] == "Observed text.\n\n" + invalid["limitations"][0]


def test_explore_gaps_and_truncated_rows(prepared_graph):
    root, snapshot, _ = prepared_graph
    with closing(Investigation(root, snapshot)) as inv:
        actual = inv.describe() | inv.explore_behavior("submit check")
        _, groups = project_source(inv, "explore_behavior", actual)
        sources = [fragment for _, fragments in groups for fragment in fragments]
        assert sources and any(item.path == "checkout.py" for item in sources)
        lines = PYTHON["checkout.py"].split("\n")
        window = {
            "path": "checkout.py",
            "lines": [
                {"line": 1, "text": lines[0], "truncated": False},
                {"line": 3, "text": lines[2][:4], "truncated": True},
                {"line": 4, "text": lines[3], "truncated": False},
            ],
        }
        _, groups = project_source(
            inv, "explore_behavior", inv.describe() | {"windows": [window]}
        )
        sources = [fragment for _, fragments in groups for fragment in fragments]
        assert [(f.start_line, f.end_line, f.truncated) for f in sources] == [
            (1, 1, False),
            (3, 3, True),
            (4, 4, False),
        ]
        assert sources[1].text == "def "


def test_graph_fixed_source_markdown_and_legacy_turn(prepared_graph):
    root, snapshot, version = prepared_graph
    with closing(Investigation(root, snapshot)) as inv:
        with closing(InvestigationSession(root, inv, "legacy")) as session:
            graph = GraphAnswers(session)
            graph.repository = "https://github.com/example/project"
            result = graph.ask("Find the source", ScriptedModel([read("src", "auth.py", 2, 2), answer("E1")]))
            link = f"https://github.com/example/project/blob/{version}/auth.py#L2"
            assert result["answer"] == f"Observed text.\n\n## Sources\n- `auth.py` (line [2]({link}))"
            assert f'href="{link}"' in render_report(graph, result)
            legacy = dict(result, answer="Historical answer [C1].", contract="graph-answer-v2")
            del legacy["paragraphs"]
            legacy["claims"][0]["claim_id"] = "C1"
            legacy["citations"][0]["claim_ids"] = ["C1"]
            with session.db:
                session.db.execute("UPDATE qa_turn SET result=?", (json.dumps(legacy),))

        with closing(InvestigationSession(root, inv, "legacy")) as session:
            graph = GraphAnswers(session)
            old = graph.turn()
            assert old == legacy and graph.preview(old["turn_id"], 0)["start_line"] == 2
            assert "Historical answer [C1]." in render_report(graph, old)
            assert graph.previous_turns(1)[0]["answer"] == legacy["answer"]


def test_citation_is_unavailable_after_request_trimming(prepared_graph):
    root, snapshot, _ = prepared_graph
    model = ScriptedModel([read("long", "long.txt", 1, 1), answer("E1")])
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "bounded")) as session,
    ):
        result = GraphAnswers(session).ask(
            "Read this line",
            model,
            Limits(max_input_estimate=8000, max_model_requests=2),
        )
        assert session.db.execute("SELECT count(*) FROM qa_evidence").fetchone()[0] == 1
    assert result["answer_status"] == "insufficient_evidence" and not result["citations"]
    assert not model.requests[-1].evidence and not model.requests[-1].available_tools


@pytest.mark.parametrize("needs_source", [False, True])
def test_graph_repairs_only_the_rejected_paragraph(prepared_graph, needs_source):
    root, snapshot, _ = prepared_graph
    first = "## Implementation\n\nThe entry point checks the request. It passes it to the handler."
    middle = "The handler validates the payload. It then creates the order."
    last = "Finally, the caller receives the result."
    draft = answer("E1", first)
    draft_paragraphs = draft["paragraph_answer"]["paragraphs"]
    draft_paragraphs.extend([
        {"paragraph_id": "P2", "markdown": middle, "evidence_ids": ["absent"]},
        {"paragraph_id": "P3", "markdown": last, "evidence_ids": ["E1"]},
    ])
    patch = answer("E1", "Unrequested edit.")
    patch["paragraph_answer"]["paragraphs"].append({
        "paragraph_id": "P2",
        "evidence_ids": ["E2", "E1", "E2"] if needs_source else ["E1"],
        **({"markdown": "The handler validates the payload."} if needs_source else {}),
    })
    responses = [read("first", "auth.py", 2, 2), draft]
    if needs_source:
        responses.append(read("extra", "checkout.py", 5, 7))
    model = ScriptedModel([*responses, patch])
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "repair")) as session,
    ):
        result = GraphAnswers(session).ask(
            "Explain this flow", model, Limits(max_model_requests=len(model.responses))
        )
        feedback = model.requests[2].repair_feedback
        assert feedback["issues"] == [
            {"paragraph": draft_paragraphs[1], "code": "unknown_evidence_id"}
        ]
        rows = session.db.execute(
            "SELECT kind,issues FROM qa_candidate WHERE turn_id=? ORDER BY rowid",
            (result["turn_id"],),
        ).fetchall()
        assert [(row["kind"], json.loads(row["issues"])) for row in rows] == [
            ("initial", {"P2": "unknown_evidence_id"}), ("repair", {}),
        ]
        report = render_report(GraphAnswers(session), result)
    assert result["execution_status"] == "SUCCEEDED", result
    assert result["citation_validation"] == "complete"
    repaired_text = "The handler validates the payload." if needs_source else middle
    expected_sources = (
        "## Sources\n- `auth.py` (line 2)\n- `checkout.py` (lines 5–7)"
        if needs_source
        else "## Sources\n- `auth.py` (line 2)"
    )
    assert result["answer"] == "\n\n".join([first, repaired_text, last, expected_sources])
    assert [p["markdown"] for p in result["paragraphs"]] == [first, repaired_text, last]
    assert report.index(first) < report.index(repaired_text) < report.index(last)
    assert "Unrequested edit." not in report
    if needs_source:
        assert report.index('href="#E2"') < report.index('href="#E1"', report.index(repaired_text))
    assert result["tool_calls"] == (2 if needs_source else 1)
    assert [citation["claim_ids"] for citation in result["citations"]] == (
        [["P1", "P2", "P3"], ["P2"]] if needs_source else [["P1", "P2", "P3"]]
    )
    assert not model.responses and not model.requests[-1].available_tools


@pytest.mark.parametrize("failure", [None, "json_syntax", "schema", "repeated", "budget"])
def test_graph_id_protocol_with_local_provider_responses(prepared_graph, monkeypatch, failure):
    root, snapshot, _ = prepared_graph
    wires = []

    class InlineTransport:
        def run(self, coroutine):
            # The send stub completes synchronously and needs no event loop or socket.
            try:
                coroutine.send(None)
            except StopIteration as done:
                return done.value
            finally:
                coroutine.close()
            raise AssertionError("The provider stub must complete without awaiting I/O")

        def close(self):
            pass

    def begin(adapter):
        adapter._transport = InlineTransport()

    async def send(adapter, payload, timeout, cancelled, on_delta=None):
        wires.append(payload)
        if len(wires) <= 2:
            provider = response(
                calls=[
                    {
                        "id": f"read-{len(wires)}",
                        "type": "function",
                        "function": {
                            "name": "read_lines",
                            "arguments": json.dumps(
                                {
                                    "ranges": [
                                        {
                                            "path": "auth.py",
                                            "start_line": 2,
                                            "end_line": 2,
                                        }
                                    ]
                                }
                            ),
                        },
                    }
                ],
                finish="tool_calls",
            )
        elif (len(wires) == 3 and failure in {"json_syntax", "budget"}) or (
            len(wires) >= 3 and failure == "repeated"
        ):
            provider = response("[C2] malformed draft, never replay this body.")
        elif len(wires) == 3 and failure == "schema":
            provider = response(json.dumps(reply("E1") | {"paragraphs": "not a list"}))
        elif failure is None:
            provider = response('<section id="P1" evidence="E1">\nObserved text.\n</section>')
        else:
            provider = response(json.dumps(reply("E1")))
        completion = provider.json()
        completion["id"] = f"offline-graph-{len(wires)}"
        return ChatCompletion.model_validate(completion)

    monkeypatch.setattr(ChatCompletionsAdapter, "begin_transport", begin)
    monkeypatch.setattr(ChatCompletionsAdapter, "_send", send)
    model = ModelSession(
        ChatCompletionsAdapter(model_config(), api_key="offline-test-key"),
        UsageStore(root / "usage-test.sqlite3"),
    )

    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "wire")) as session,
    ):
        registered = session.registry.schemas()
        fingerprint = session.registry.fingerprint
        result = GraphAnswers(session).ask(
            "What happens on error?", model,
            Limits(max_model_requests=3 if failure in {None, "budget"} else 5, content_review_enabled=True),
        )
        assert session.registry.schemas() == registered
        assert session.registry.fingerprint == fingerprint
    expected_wires = 3 if failure in {None, "budget"} else 5 if failure == "repeated" else 4
    assert len(wires) == expected_wires
    assert [t["function"]["name"] for t in wires[0]["tools"]] == [
        "list_files",
        "find_text",
        "find_definitions",
        "query_relations",
        "read_lines",
        "explore_behavior",
    ]
    with closing(Investigation(root, snapshot)) as inv:
        with closing(InvestigationSession(root, inv, "wire")) as reopened:
            assert reopened.registry.fingerprint == fingerprint
    for projected, registered_tool in zip(wires[0]["tools"], registered, strict=True):
        function = projected["function"]
        assert function == compact_schema(registered_tool | {"description": function["description"]})
        guidance = json.loads(function["description"])
        assert set(guidance) == {"functionality", "use_when"}
        assert all(isinstance(value, str) and value.strip() for value in guidance.values())
    for before, after in zip(wires, wires[1:]):
        assert after["messages"][:len(before["messages"])] == before["messages"]
    # Keep wire template stable (tool_choice="auto") on no-tools synthesis rounds
    # so DeepSeek/provider KV prefix caches are preserved while host_control forbids tools.
    assert wires[-1]["tool_choice"] == "auto"
    assert wires[-1]["tools"] == wires[0]["tools"]
    final_control = json.loads(wires[-1]["messages"][-1]["content"])["host_control"]
    assert final_control["tools_enabled"] is False
    assert final_control["retrieval_stop_reason"] is not None
    tool_message = next(m for m in wires[1]["messages"] if m["role"] == "tool")
    assert tool_message["tool_call_id"] == "read-1"
    assert json.loads(tool_message["content"])["result"]["items"][0]["evidence_ids"] == ["E1"]
    for wire in wires[1:]:
        assert '<section id="P1" evidence="E1">' in wire["messages"][0]["content"]
        assert "response_format" not in wire
        assert '"claims"' not in wire["messages"][0]["content"]
        assert wires[0]["tools"] == wire["tools"]
        context = json.loads(wire["messages"][-1]["content"])["host_control"]
        assert context["citation_policy"]["allowed_source_evidence_ids"] == ["E1"]
        source_events = [
            json.loads(m["content"])["source_event"] for m in wire["messages"]
            if m["role"] == "user" and "source_event" in json.loads(m["content"])
        ]
        assert len(source_events) == 1 and "库存不足" in source_events[0]["text"]
    assert all(
        "content_review" not in json.loads(wire["messages"][1]["content"])
        for wire in wires
    )
    if len(wires) >= 4:
        assert "malformed draft" not in json.dumps(wires[-1]["messages"])
        notice, = json.loads(wires[-1]["messages"][-1]["content"])["host_control"][
            "previous_failure_summary"
        ]
        assert "resubmit" in notice["instruction"].lower() and notice["validation_errors"]
    if failure in {"repeated", "budget"}:
        assert result["execution_status"] == "FAILED"
        assert result["error"] == "invalid_model_response"
        return
    assert result["execution_status"] == "SUCCEEDED", result
    assert (
        result["citations"][0]["start_line"] == result["citations"][0]["end_line"] == 2
    )


def test_live_preflight_loads_selected_credential_locally(prepared_graph, monkeypatch, capsys):
    root, snapshot, _ = prepared_graph
    config = model_config()
    model_file = root / "model.json"
    model_file.write_text(config.model_dump_json(), encoding="utf-8")
    env_file = root / "keys.env"
    key_env = config.key_env
    env_file.write_text(
        f"IGNORED_EXAMPLE=unrelated\n{key_env}='local-test-credential'\n",
        encoding="utf-8-sig",
    )
    monkeypatch.delenv(key_env, raising=False)
    assert load_model_credential(key_env) == ""
    assert create_adapter(config, env_file=env_file).model_id == config.model
    assert load_model_credential(key_env) == ""

    runner = MagicMock()
    monkeypatch.setattr("repoagent.graph_v3.cli.asyncio.Runner", runner)
    monkeypatch.setattr("repoagent.models.transport.require_windows_loopback", lambda: None)
    assert main([
        "--data", str(root), "ask", snapshot, "--model-config", str(model_file),
        "--env-file", str(env_file), "--check",
    ]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["model_requests"] == 0
    assert "local-test-credential" not in output.out + output.err
    assert not (root / "sessions").exists()
    runner.return_value.__enter__.return_value.get_loop.assert_called_once()

    env_file.write_text(f"{key_env}=first\n{key_env}=second\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or duplicate selected credential"):
        create_adapter(config, env_file=env_file)


def test_windows_loopback_fails_before_asyncio(monkeypatch):
    from repoagent.models import transport
    from repoagent.models.base import ModelServiceError

    connector = MagicMock()
    connector.__enter__.return_value.connect.side_effect = PermissionError(10013, "blocked")
    sockets = MagicMock(side_effect=[MagicMock(), connector])
    monkeypatch.setattr(transport.sys, "platform", "win32")
    monkeypatch.setattr(transport.socket, "socket", sockets)
    with pytest.raises(ModelServiceError) as error:
        require_windows_loopback()
    assert error.value.code == "local_loopback_unavailable"


def test_decode_response_json_recovers_invalid_backslash_escapes():
    from repoagent.models.response_json import decode_response_json

    # 1. Valid JSON passes untouched with recovery=None.
    parsed, kind = decode_response_json('{"ok": "line1\\n\\u0041\\\\d"}', recover_controls=True)
    assert parsed == {"ok": "line1\nA\\d"} and kind is None

    # 2. Invalid regex/path backslash escapes inside JSON string are deterministically recovered.
    bad_regex = r'{"markdown": "Regex matches \d+\.\s+\w+ and path C:\users\app\pkg\nnext"}'
    parsed_esc, kind_esc = decode_response_json(bad_regex, recover_controls=True)
    assert kind_esc == "json_string_escapes"
    assert parsed_esc["markdown"] == "Regex matches \\d+\\.\\s+\\w+ and path C:\\users\\app\\pkg\nnext"

    # 3. Raw control characters inside strings still recover cleanly.
    parsed_ctrl, kind_ctrl = decode_response_json('{"markdown": "a\nb"}', recover_controls=True)
    assert parsed_ctrl == {"markdown": "a\nb"} and kind_ctrl == "json_string_control_characters"

    # 4. Truncated JSON or structural syntax errors MUST still raise JSONDecodeError.
    with pytest.raises(json.JSONDecodeError):
        decode_response_json(r'{"markdown": "unterminated \d+', recover_controls=True)
    with pytest.raises(json.JSONDecodeError):
        decode_response_json('{"markdown": "unescaped "quote" here"}', recover_controls=True)

    # 5. Leading markdown heading or wrapped fence around a single valid object recovers cleanly.
    wrapped_heading = '## Answer\n\n{"answer_status": "answered", "paragraphs": [], "limitations": []}'
    parsed_wrap, kind_wrap = decode_response_json(wrapped_heading, recover_controls=True)
    assert kind_wrap == "json_wrapper_text" and parsed_wrap["answer_status"] == "answered"

    wrapped_fence = 'Here is the JSON:\n```json\n{"answer_status": "answered"}\n```\n'
    parsed_fence, kind_fence = decode_response_json(wrapped_fence, recover_controls=True)
    assert kind_fence == "json_wrapper_text" and parsed_fence["answer_status"] == "answered"

    # Multiple top-level objects or trailing prose MUST NOT be guessed/extracted.
    with pytest.raises(json.JSONDecodeError):
        decode_response_json('{"a": 1} extra {"b": 2}', recover_controls=True)
    with pytest.raises(json.JSONDecodeError):
        decode_response_json('## Answer\n\n{"a": 1}\ntrailing prose', recover_controls=True)


def test_graph_no_tools_disobedience_falls_back_to_hard_tool_choice_none(prepared_graph, monkeypatch):
    """If the model ignores tools_enabled=false under prefix-preserving tool_choice='auto', retry once with tool_choice='none'."""
    root, snapshot, _ = prepared_graph
    wires = []

    class InlineTransport:
        def run(self, coroutine):
            try:
                coroutine.send(None)
            except StopIteration as done:
                return done.value
            finally:
                coroutine.close()
            raise AssertionError("stub must complete synchronously")

        def close(self):
            pass

    def begin(adapter):
        adapter._transport = InlineTransport()

    async def send(adapter, payload, timeout, cancelled, on_delta=None):
        wires.append(payload)
        if len(wires) == 1:
            provider = response(
                calls=[
                    {
                        "id": "read-1",
                        "type": "function",
                        "function": {
                            "name": "read_lines",
                            "arguments": json.dumps(
                                {"ranges": [{"path": "auth.py", "start_line": 2, "end_line": 2}]}
                            ),
                        },
                    }
                ],
                finish="tool_calls",
            )
        elif len(wires) == 2:
            # Disobey tools_enabled=false on tool_call_budget_exhausted round
            provider = response(
                calls=[
                    {
                        "id": "read-disobey",
                        "type": "function",
                        "function": {
                            "name": "read_lines",
                            "arguments": json.dumps(
                                {"ranges": [{"path": "auth.py", "start_line": 1, "end_line": 2}]}
                            ),
                        },
                    }
                ],
                finish="tool_calls",
            )
        else:
            provider = response(json.dumps(reply("E1", "## Summary\n\nVerified at `auth.py:2`.")))
        completion = provider.json()
        completion["id"] = f"offline-fallback-{len(wires)}"
        return ChatCompletion.model_validate(completion)

    monkeypatch.setattr(ChatCompletionsAdapter, "begin_transport", begin)
    monkeypatch.setattr(ChatCompletionsAdapter, "_send", send)
    model = ModelSession(
        ChatCompletionsAdapter(model_config(), api_key="offline-test-key"),
        UsageStore(root / "usage-fallback.sqlite3"),
    )
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "fallback")) as session,
    ):
        result = GraphAnswers(session).ask(
            "Check auth.py",
            model,
            Limits(max_tool_calls=1, max_model_requests=4),
        )
    assert result["execution_status"] == "SUCCEEDED", result
    assert len(wires) == 3
    # Round 1 (tools enabled) & Round 2 (tools_enabled=false, prefix-preserving) both use tool_choice="auto"
    assert wires[0]["tool_choice"] == "auto"
    assert wires[1]["tool_choice"] == "auto"
    r2_ctrl = json.loads(wires[1]["messages"][-1]["content"])["host_control"]
    assert r2_ctrl["tools_enabled"] is False
    assert r2_ctrl["retrieval_stop_reason"] == "tool_call_budget_exhausted_answer_now"
    # Round 3 (fallback retry after disobedience) enforces hard tool_choice="none"
    assert wires[2]["tool_choice"] == "none"
    r3_ctrl = json.loads(wires[2]["messages"][-1]["content"])["host_control"]
    assert r3_ctrl["tools_enabled"] is False
    assert r3_ctrl["previous_failure_summary"][0]["validation_errors"] == [
        "tool_call_when_tools_disabled"
    ]
    assert result["citations"][0]["path"] == "auth.py"


def test_graph_structured_markdown_with_code_and_tables_validates(prepared_graph):
    root, snapshot, _ = prepared_graph
    structured = {
        "kind": "paragraph_answer",
        "paragraph_answer": {
            "answer_status": "answered",
            "paragraphs": [
                {
                    "paragraph_id": "P1",
                    "markdown": "Direct summary: `checkout.py:5-7` raises on insufficient stock.",
                    "evidence_ids": ["E1"],
                },
                {
                    "paragraph_id": "P2",
                    "markdown": (
                        "## Branch Comparison\n\n"
                        "| Condition | Behavior | Location |\n"
                        "| --- | --- | --- |\n"
                        "| Stock too low | Raises error | `checkout.py:5-7` |\n\n"
                        "```python\n"
                        "if stock < count:\n"
                        "    raise ValueError('库存不足')\n"
                        "```"
                    ),
                    "evidence_ids": ["E1"],
                },
            ],
            "limitations": [],
        },
    }
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "structured")) as session,
    ):
        graph = GraphAnswers(session)
        result = graph.ask(
            "How does checkout validate stock?",
            ScriptedModel([read("r1", "checkout.py", 5, 7), structured]),
        )
        report = render_report(graph, result)
    assert result["execution_status"] == "SUCCEEDED", result
    assert result["citation_validation"] == "complete"
    assert "## Branch Comparison" in result["answer"]
    assert "| Condition | Behavior | Location |" in result["answer"]
    assert "```python" in result["answer"]
    assert "`checkout.py:5-7`" in result["answer"]
    assert "## Sources\n- `checkout.py` (lines 5–7)" in result["answer"]
    assert "Branch Comparison" in report


def test_limitations_render_as_separate_scope_notes():
    from repoagent.execution.contracts import AnswerParagraph
    from repoagent.graph_v3.answer import (
        INSTRUCTION,
        INSUFFICIENT_SOURCE,
        render_answer_markdown,
    )

    c1 = {"path": "a.py", "start_line": 3, "end_line": 4, "commit": "c" * 40}
    c2 = {"path": "a.py", "start_line": 20, "end_line": 20, "commit": "c" * 40}
    c3 = {"path": "b.py", "start_line": 10, "end_line": 15, "commit": "c" * 40}
    p1 = AnswerParagraph(paragraph_id="P1", markdown="Body one.", evidence_ids=["E1", "E2"])
    p2 = AnswerParagraph(paragraph_id="P2", markdown="Body two.", evidence_ids=["E1", "E3"])
    rendered = render_answer_markdown([p1], {"E1": c1, "E2": c2}, ["Gap one.", "Gap two."], "local")
    assert rendered == (
        "Body one.\n\n"
        "> **Scope notes**\n> - Gap one.\n> - Gap two.\n\n"
        "## Sources\n- `a.py` (lines 3–4, 20)"
    )
    rendered_multi = render_answer_markdown(
        [p1, p2], {"E1": c1, "E2": c2, "E3": c3}, [], "https://github.com/org/repo"
    )
    assert rendered_multi == (
        "Body one.\n\n"
        "Body two.\n\n"
        "## Sources\n"
        f"- `a.py` (lines [3–4](https://github.com/org/repo/blob/{'c'*40}/a.py#L3-L4), "
        f"[20](https://github.com/org/repo/blob/{'c'*40}/a.py#L20))\n"
        f"- `b.py` (lines [10–15](https://github.com/org/repo/blob/{'c'*40}/b.py#L10-L15))"
    )
    # Without paragraphs the limitation itself remains the visible message.
    assert render_answer_markdown([], {}, [INSUFFICIENT_SOURCE], "local") == INSUFFICIENT_SOURCE
    assert "framework conventions" in INSTRUCTION and "## Summary" in INSTRUCTION
    assert "Omit `<limitations>` once core code is verified" in INSTRUCTION
    assert "data only" in INSTRUCTION


def test_decode_response_markup_sections_codeblocks_tables_and_errors():
    from repoagent.models.response_markup import (
        MarkupSyntaxError,
        decode_response_markup,
    )

    # 1. Freeform Markdown with quotes, regex backslashes, tables, and embedded <section> inside code fences.
    raw = (
        '<section id="P1" evidence="E1">\n'
        'Regex `^([\\w{}.,-]+):\\s+"quoted"` works in `pkg/mod.py:12`.\n'
        "</section>\n\n"
        '<section id="P2" evidence="E1, E2">\n'
        "## Example\n\n"
        "```xml\n"
        '<section id="P99" evidence="E99">\n'
        "Literal example tag inside fence must not split!\n"
        "</section>\n"
        "```\n\n"
        "| Key | Value |\n"
        "| --- | --- |\n"
        '| `--flag` | `"default"` |\n'
        "</section>\n\n"
        "<limitations>\n"
        "- No benchmark fixture exists.\n"
        "</limitations>"
    )
    ans, recovery = decode_response_markup(raw)
    assert recovery is None
    assert ans.answer_status == "answered"
    assert [p.paragraph_id for p in ans.paragraphs] == ["P1", "P2"]
    assert ans.paragraphs[0].evidence_ids == ["E1"]
    assert ans.paragraphs[1].evidence_ids == ["E1", "E2"]
    assert '<section id="P99" evidence="E99">' in ans.paragraphs[1].markdown
    assert '| `--flag` | `"default"` |' in ans.paragraphs[1].markdown
    assert ans.limitations == ["No benchmark fixture exists."]

    # 2. Empty/self-closing section, inline tags, self-closing limitations, and horizontal rules.
    repaired, _ = decode_response_markup('<section id="P2" evidence="E1,E3"/>')
    assert repaired.paragraphs[0].paragraph_id == "P2"
    assert repaired.paragraphs[0].markdown is None
    assert repaired.paragraphs[0].evidence_ids == ["E1", "E3"]

    inline_mix, _ = decode_response_markup(
        '<section id="P1" evidence="E1">Inline body.</section>\n'
        "---\n"
        '<section id="P2" evidence="E2">\nTrailing close.</section>\n'
        "<limitations/>\n"
        "<limitations></limitations>\n"
        "<limitations>None</limitations>"
    )
    assert [p.markdown for p in inline_mix.paragraphs] == ["Inline body.", "Trailing close."]
    assert inline_mix.limitations == []

    # 3. Outer markdown fence unwrap and insufficient_evidence block.
    insuff, rec = decode_response_markup(
        "```markdown\n<insufficient_evidence>\n- Feature not found in repo.\n</insufficient_evidence>\n```"
    )
    assert rec == "markup_outer_fence"
    assert insuff.answer_status == "insufficient_evidence"
    assert insuff.paragraphs == []
    assert insuff.limitations == ["Feature not found in repo."]

    # 3b. Trailing unwrapped ## Summary after closed sections recovers cleanly with markup_trailing_summary.
    trailing_sum, sum_rec = decode_response_markup(
        '<section id="P1" evidence="E1">\nCore body.\n</section>\n\n'
        "## Summary\n\nShort recap.\n\n<limitations/>"
    )
    assert sum_rec == "markup_trailing_summary"
    assert [p.paragraph_id for p in trailing_sum.paragraphs] == ["P1", "P2"]
    assert trailing_sum.paragraphs[1].markdown == "## Summary\n\nShort recap."
    assert trailing_sum.paragraphs[1].evidence_ids == []

    # 4. Strict error diagnostics on unclosed tags, missing tags, or leaked prose outside tags.
    with pytest.raises(MarkupSyntaxError, match="unclosed_tag:section"):
        decode_response_markup('<section id="P1" evidence="E1">\nUnclosed body.')
    with pytest.raises(MarkupSyntaxError, match="content_outside_sections"):
        decode_response_markup('Loose text outside\n<section id="P1" evidence="E1">\nBody\n</section>')
    with pytest.raises(MarkupSyntaxError, match="missing_section_tags"):
        decode_response_markup("Just plain markdown with no section tags at all.")


def test_summary_section_inherits_verified_evidence_without_repair():
    from repoagent.execution.contracts import AnswerParagraph, ParagraphAnswer
    from repoagent.graph_v3.answer import GraphAnswerTurn

    cand = ParagraphAnswer(
        answer_status="answered",
        paragraphs=[
            AnswerParagraph(paragraph_id="P1", markdown="Core flow.", evidence_ids=["E1"]),
            AnswerParagraph(paragraph_id="P2", markdown="## Details\nBody.", evidence_ids=["E2"]),
            AnswerParagraph(paragraph_id="P3", markdown="## Summary\nRecap.", evidence_ids=[]),
        ],
        limitations=[],
    )
    updated, issues = GraphAnswerTurn._inherit_summary_evidence(
        cand, {"P3": "missing_paragraph_evidence"}
    )
    assert issues == {}
    assert updated.paragraphs[-1].evidence_ids == ["E1", "E2"]

    # Non-summary missing evidence MUST NOT inherit automatically.
    non_summary = cand.model_copy(
        update={
            "paragraphs": [
                cand.paragraphs[0],
                AnswerParagraph(paragraph_id="P2", markdown="## Extra\nUncited.", evidence_ids=[]),
            ]
        }
    )
    same, kept_issues = GraphAnswerTurn._inherit_summary_evidence(
        non_summary, {"P2": "missing_paragraph_evidence"}
    )
    assert kept_issues == {"P2": "missing_paragraph_evidence"}
    assert same.paragraphs[-1].evidence_ids == []


def test_recovered_answer_matches_question_language():
    from repoagent.execution.contracts import AnswerParagraph, ParagraphAnswer
    from repoagent.graph_v3.answer import (
        INSUFFICIENT_SOURCE,
        INSUFFICIENT_SOURCE_EN,
        GraphAnswerTurn,
    )

    captured = {}

    class StubTurn:
        def __init__(self, question):
            self.query = type("Q", (), {"question": question})()
            self.partial = False

        def publish(self, candidate, _visible):
            captured["limitations"] = candidate.limitations
            captured["status"] = candidate.answer_status
            return candidate

    original = ParagraphAnswer(
        answer_status="answered",
        paragraphs=[
            AnswerParagraph(paragraph_id="P1", markdown="Kept.", evidence_ids=["E1"]),
            AnswerParagraph(paragraph_id="P2", markdown="Dropped.", evidence_ids=[]),
        ],
        limitations=[],
    )
    en_turn = StubTurn("How does routing work?")
    GraphAnswerTurn.recovered_answer(en_turn, original, {"P2": "missing_paragraph_evidence"}, {}, {})
    assert captured["limitations"] == ["Omitted 1 additional section(s) lacking valid source evidence."]

    en_empty = StubTurn("How does routing work?")
    GraphAnswerTurn.recovered_answer(
        en_empty, original, {"P1": "unknown_evidence_id", "P2": "missing_paragraph_evidence"}, {}, {}
    )
    assert captured["limitations"] == [INSUFFICIENT_SOURCE_EN]

    zh_turn = StubTurn("路由是如何工作的？")
    GraphAnswerTurn.recovered_answer(zh_turn, original, {"P2": "missing_paragraph_evidence"}, {}, {})
    assert captured["limitations"] == ["另有 1 段内容因缺少有效源码证据而省略。"]

    zh_empty = StubTurn("路由是如何工作的？")
    GraphAnswerTurn.recovered_answer(
        zh_empty, original, {"P1": "unknown_evidence_id", "P2": "missing_paragraph_evidence"}, {}, {}
    )
    assert captured["limitations"] == [INSUFFICIENT_SOURCE]


def test_invalid_model_tool_arguments_retries_without_polluting_protocol_state(prepared_graph):
    from types import SimpleNamespace

    from repoagent.execution.contracts import ModelCallRecord
    from repoagent.graph_v3.answer import TOOL_ARGS_RETRY_INSTRUCTION
    from repoagent.models.chat_response import decode_chat_completion

    # 1. decode_chat_completion drops protocol_state on malformed or non-object tool arguments.
    cfg = model_config()
    req = SimpleNamespace(
        stage="act",
        available_tools=[{"name": "read_lines"}],
    )
    for bad_args in ('{"path": "broken', "[]"):
        msg = SimpleNamespace(
            content=None,
            reasoning_content="thinking",
            tool_calls=[
                SimpleNamespace(
                    id="c_bad",
                    type="function",
                    function=SimpleNamespace(name="read_lines", arguments=bad_args),
                )
            ],
        )
        completion = SimpleNamespace(
            model="deepseek-flash",
            id="resp-1",
            usage=None,
            choices=[SimpleNamespace(finish_reason="tool_calls", message=msg)],
        )
        with pytest.raises(ModelServiceError) as exc:
            decode_chat_completion(
                completion,
                req,
                ModelCallRecord(provider="deepseek", requested_model="deepseek-flash"),
                cfg,
                native_thinking="default",
            )
        assert exc.value.code == "invalid_model_tool_arguments"
        assert exc.value.protocol_state is None

    # 2. GraphAnswerTurn retries invalid_model_tool_arguments with tools still enabled and recovers cleanly.
    root, snapshot, _ = prepared_graph
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "tool-arg-retry")) as session,
    ):
        answers = GraphAnswers(session)
        model = ScriptedModel(
            [
                ModelServiceError(code="invalid_model_tool_arguments"),
                read("c1", "checkout.py", 1, 5),
                answer("E1", "Recovered cleanly after malformed tool arguments."),
            ]
        )
        out = answers.ask("How does check work?", model)
        assert out["execution_status"] == "SUCCEEDED", out
        assert "Recovered cleanly" in out["answer"]
        assert len(model.requests) == 3
        assert model.requests[0].available_tools and model.requests[1].available_tools
        assert any(
            note.get("instruction") == TOOL_ARGS_RETRY_INSTRUCTION
            for note in model.requests[1].observation_notes
        )


def test_find_definitions_include_source_registers_citable_evidence(prepared_graph):
    root, snapshot, _ = prepared_graph
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "def-inline-evidence")) as session,
    ):
        answers = GraphAnswers(session)
        model = ScriptedModel(
            [
                {
                    "kind": "tool_call",
                    "tool_call": {
                        "call_id": "d1",
                        "name": "find_definitions",
                        "arguments": {"name": "submit", "include_source": True},
                    },
                },
                answer("E1", "Function `submit` validates inventory in `checkout.py`."),
            ]
        )
        out = answers.ask("What does submit do?", model)
        assert out["execution_status"] == "SUCCEEDED", out
        assert out["citation_validation"] == "complete"
        assert len(out["citations"]) == 1
        assert out["citations"][0]["path"] == "checkout.py"
        # Preview works identically to read_lines citations.
        preview = answers.preview(out["turn_id"], 0)
        assert "def submit" in preview["text"]


def test_render_answer_markdown_strips_leaked_evidence_ids_outside_code_fences():
    from repoagent.execution.contracts import AnswerParagraph
    from repoagent.graph_v3.answer import render_answer_markdown

    para = AnswerParagraph(
        paragraph_id="P1",
        markdown=(
            "Default is `'photon'` (`geocoding.py:63`, `E16477`), see (`E16477`, `E16478`), "
            "and uncited session evidence (`http1.py:589-594`, E18141) (`E17798`); keep lint code E501.\n"
            "```python\n"
            "# Keep code blocks untouched: E16477 E18141\n"
            "```"
        ),
        evidence_ids=["E16477", "E16478"],
    )
    citations = {
        "E16477": {"path": "geocoding.py", "start_line": 60, "end_line": 70, "commit": "a" * 40},
        "E16478": {"path": "geocoding.py", "start_line": 120, "end_line": 140, "commit": "a" * 40},
    }
    rendered = render_answer_markdown(
        [para],
        citations,
        [],
        "https://github.com/org/repo",
        known_evidence_ids={"E16477", "E16478", "E18141", "E17798"},
    )
    body = rendered.split("## Sources")[0]
    prose, fence = body.split("```python", 1)
    for leaked in ("E16477", "E16478", "E18141", "E17798"):
        assert leaked not in prose, prose
    assert "E501" in prose
    assert "E16477" in fence and "E18141" in fence
    assert "`geocoding.py:63`" in prose
    assert "`http1.py:589-594`" in prose


def test_answer_polish_pass_applies_refined_answer_and_falls_back_on_error(prepared_graph):
    root, snapshot, _ = prepared_graph
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "polish-ok")) as session,
    ):
        model = ScriptedModel(
            [
                read("r1", "checkout.py", 1, 20),
                answer("E1", "Rough draft mentioning `submit`."),
                answer("E1", "Polished answer explaining `submit` cleanly."),
            ]
        )
        out = GraphAnswers(session).ask(
            "What does submit do?", model, Limits(answer_polish_enabled=True)
        )
        assert out["execution_status"] == "SUCCEEDED"
        assert "Polished answer" in out["answer"]
        assert len(model.requests) == 3
        assert "Rough draft mentioning `submit`." in model.requests[2].repair_feedback["draft"]

    # Fallback: if polish returns invalid citation, publish validated draft cleanly.
    with (
        closing(Investigation(root, snapshot)) as inv,
        closing(InvestigationSession(root, inv, "polish-fallback")) as session,
    ):
        model = ScriptedModel(
            [
                read("r1", "checkout.py", 1, 20),
                answer("E2", "Validated initial draft."),
                answer("E999", "Bad citation in polish."),
            ]
        )
        out = GraphAnswers(session).ask(
            "What does submit do?", model, Limits(answer_polish_enabled=True)
        )
        assert out["execution_status"] == "SUCCEEDED"
        assert "Validated initial draft." in out["answer"]



