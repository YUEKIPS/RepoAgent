import copy
import json
from pathlib import Path

import pytest


def test_refinement_rebuilds_changed_case_without_overwriting_prior_round(sdk_case, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "oak"))
    from benchmark import encoded, write_new
    from model_api import load_profiles
    from prepare import digest, extract_windows, read_json
    from refinement import apply, ready
    from test_oak import DRAFT

    snapshot, query, _, _ = sdk_case
    path, commit = "src/OrderService.java", query.commit
    case = {"question_id":"Q001","repo":"fixture/example","commit":commit,
            "excerpts":extract_windows(snapshot, commit, [(path, 10, 10)])}
    draft = copy.deepcopy(DRAFT)
    for e in draft["design_evidence"]:
        e.update(path=path,start_line=10,end_line=10)
    chunk = {"repo":case["repo"],"commit":commit,
             "entities":[{"type":"Setting","properties":{"key":name},"evidence":[[path,10,10]]}
                         for name in ("env","default")],
             "relations":[{"type":"overrides","source_id":"env","target_id":"default",
                           "condition":"if supplied","evidence":[[path,10,10]]}]}
    request = {"messages":[{"role":"system","content":"test"},
                           {"role":"user","content":json.dumps({"examples":[case]})}]}
    base = {"draft":draft,"draft_request":request,"limits":{},"model_config":{},
            "cases":[{**{k:case[k] for k in ("question_id","repo","commit")},"question":query.question,
                      "snapshot":str(snapshot),"graph_case":case,"chunks":[chunk],
                      "function":{"kind":"configuration_trace"}}]}
    initial = tmp_path / "initial.json"
    write_new(initial, base)
    original = initial.read_bytes()
    proposal = {
        "base_sha256":digest(original),
        "findings":[{"question_id":"Q001","stage":"source","explanation":"One preceding line is absent."}],
        "changes":{"source_additions":[{"question_id":"Q001","path":path,"start_line":9,"end_line":10}],
                   "rebuild":[],"schema":None,"relation_order":["overrides"]},
        "checks":[{"question_id":"Q001","path":path,"start_line":9,"end_line":10,"relation":"overrides"}],
    }
    revision = tmp_path / "candidate"
    invalid = proposal | {"base_sha256":"0"*64}
    profile = load_profiles()["extraction"]
    with pytest.raises(ValueError, match="different round"):
        apply(initial, invalid, revision, profile)
    apply(initial, proposal, revision, profile)
    assert initial.read_bytes() == original
    assert read_json(revision / "revision.json")["rebuild_required"] == ["Q001"]
    request = read_json(revision / "extraction" / "Q001.request.json")
    assert request["stream"] and "max_tokens" not in request
    with pytest.raises(ValueError, match="retrieval regression"):
        ready(revision, {"Q001":[chunk]})
    assert not (revision / "retest.json").exists()
    revised_chunk = copy.deepcopy(chunk)
    revised_chunk["relations"][0]["evidence"] = [[path,9,10]]
    retest = ready(revision, {"Q001":[revised_chunk]})
    assert retest["cases"][0]["chunks"] == [revised_chunk]
    assert retest["cases"][0]["function"]["relation_order"] == ["overrides"]
    assert read_json(revision / "validation.json")["retake_sha256"] == digest(encoded(retest))

    invalid = copy.deepcopy(proposal)
    invalid["changes"]["source_additions"][0]["path"] = "../outside.py"
    with pytest.raises(ValueError, match="outside the text corpus"):
        apply(initial, invalid, tmp_path / "bad", profile)
