"""Freeze the four current construction questions for a paired RepoAgent run."""

import argparse
import json
from pathlib import Path

from benchmark import write_new
from collect_extraction import graph_json
from kernel import build_graph
from model_api import DEFAULT_PROFILES, answer_config_fields, load_profiles
from prepare import child, digest, extract_windows, read_json
from schema import require, validate


def prepare(work, corpora, output, selection, model_config, *, baseline_model_config=None):
    root = work / "schema-retry-plan"
    request, draft = read_json(root / "request.json"), read_json(root / "draft.json")
    validate(draft, request)
    examples = json.loads(request["messages"][1]["content"])["examples"]
    by_id = {row["question_id"]: row for row in examples}
    proposed = {f"Q{row['row']:03}": row for row in selection["construction"]}
    graphs = read_json(work / "construction-graphs.json")["graphs"]
    require({row["question_id"] for row in graphs} == set(by_id) == set(proposed),
            "Graph and question inventory differ")

    cases = []
    for row in graphs:
        qid = row["question_id"]
        case = by_id[qid]
        graph_path = child(work, row["graph"])
        require(digest(graph_path.read_bytes()) == row["graph_sha256"], "Published graph digest changed")
        chunk = read_json(graph_path.with_name(f"{qid}.chunk.json"))
        require(graph_json(build_graph(draft, case, [chunk])) == read_json(graph_path),
                "Construction graph differs from saved extraction")
        snapshot = child(corpora, proposed[qid]["corpus"])
        excerpts = extract_windows(snapshot, case["commit"], proposed[qid]["windows"])
        require(excerpts == case["excerpts"], "Construction source excerpts changed")
        cases.append({
            "question_id": qid, "repo": case["repo"], "commit": case["commit"],
            "question": case["question"], "snapshot": str(snapshot),
            "graph_case": case, "chunks": [chunk], "function": {"kind": "configuration_trace"},
        })
    manifest = {
        "cases": cases, "draft": draft, "draft_request": request, "model_config": model_config,
        "limits": {"max_model_requests": 8, "max_tool_calls": 24,
                   "max_input_estimate": 80000, "max_output_estimate": 32768,
                   "content_review_enabled": False},
    }
    if baseline_model_config is not None:
        manifest["baseline_model_config"] = baseline_model_config
    write_new(output, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("corpora", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    args = parser.parse_args()
    script_root = Path(__file__).resolve().parent
    selection = read_json(args.selection)
    config = read_json(script_root.parents[1] / "config" / "deepseek-model.example.json")
    config.update(account_scope="oak-answer", request_timeout_seconds=180.0)
    configs = answer_config_fields(config, load_profiles(args.api_config))
    manifest = prepare(args.work, args.corpora, args.output, selection, **configs)
    print(f"{2 * len(manifest['cases'])} candidate tasks; sha256={digest(args.output.read_bytes())}")


if __name__ == "__main__":
    main()
