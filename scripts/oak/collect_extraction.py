"""Validate completed extraction responses and write one local graph per case."""

import argparse
import json
from pathlib import Path
import re

from benchmark import encoded, write_new
from kernel import build_graph
from prepare import digest, read_json
from schema import require, validate


def evidence_items(spans):
    return [list(span) for span in sorted(spans)]


def graph_json(graph):
    entities, relations = [], []
    for (kind, identity), facts in sorted(graph["nodes"].items()):
        entities.append({
            "type": kind, "id": identity,
            "facts": [{"property": prop, "value": value, "evidence": evidence_items(spans)}
                      for (prop, value), spans in sorted(facts.items())],
        })
    for (kind, source, target, condition), spans in sorted(
        graph["edges"].items(), key=lambda item: (*item[0][:3], item[0][3] or "")
    ):
        relations.append({
            "type": kind, "source": list(source), "target": list(target),
            "condition": condition, "evidence": evidence_items(spans),
        })
    return {"repo": graph["repo"], "commit": graph["commit"], "entities": entities, "relations": relations}


def collect(plan_dir, schema_request, draft, output):
    plan = read_json(plan_dir / "plan.json")
    require(plan["role"] == "extraction" and plan["schema_sha256"] == digest(encoded(draft)),
            "Extraction plan does not match this schema")
    validate(draft, schema_request)
    expected = json.loads(schema_request["messages"][1]["content"])["examples"]
    by_id = {case["question_id"]: case for case in expected}
    rows = plan["requests"]
    ids = [entry["question_id"] for entry in rows]
    require(len(ids) == len(by_id) == len(set(ids)) == plan["request_count"] and set(ids) == set(by_id),
            "Unexpected extraction case coverage")
    output.mkdir()
    reports = []
    for entry in rows:
        qid = entry["question_id"]
        require(re.fullmatch(r"Q[0-9]+", qid), "Invalid extraction case ID")
        report = {"question_id": qid, "repo": entry["repo"], "commit": entry["commit"]}
        try:
            wire = (plan_dir / f"{qid}.request.json").read_bytes()
            require(digest(wire) == entry["request_sha256"], "Request digest mismatch")
            case = by_id[qid]
            supplied = json.loads(json.loads(wire)["messages"][1]["content"])
            require(supplied["case"] == case, "Request source differs from validated source windows")
            require(supplied["schema"] == {key: draft[key] for key in ("entities", "relations")},
                    "Request used a different extraction schema")
            status = read_json(plan_dir / f"{qid}.status.json")
            require(status["state"] == "received" and status.get("finish_reason") == "stop",
                    "Extraction response is incomplete or unavailable")
            raw = (plan_dir / f"{qid}.response.json").read_bytes()
            require(digest(raw) == status["response_sha256"], "Response digest mismatch")
            result = json.loads(raw)
            chunk = json.loads(result["choices"][0]["message"]["content"])
            require(set(chunk) == {"repo", "commit", "entities", "relations"}, "Unexpected extraction fields")
            output_graph = graph_json(build_graph(draft, case, [chunk]))
            write_new(output / f"{qid}.graph.json", output_graph)
            report.update(status="validated", entities=len(output_graph["entities"]),
                          relations=len(output_graph["relations"]))
        except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
            report.update(status="rejected", reason=str(error))
        reports.append(report)
    summary = {"schema_sha256": plan["schema_sha256"], "cases": reports,
               "validated": sum(r["status"] == "validated" for r in reports)}
    write_new(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_directory", type=Path)
    parser.add_argument("schema_request", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.plan_directory, read_json(args.schema_request),
                             read_json(args.draft), args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
