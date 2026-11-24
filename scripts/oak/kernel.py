"""Merge typed, source-bound graph chunks and run bounded read-only traversals."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from prepare import read_json
from schema import require, validate


TYPES = {"string": str, "integer": int, "boolean": bool}


def build_graph(draft, case, chunks):
    entity_types = {row["name"]: row for row in draft["entities"]}
    relation_types = {row["name"]: row for row in draft["relations"]}
    nodes = {}
    edges = {}

    def evidence(proposed):
        spans = set()
        for path, start, end in proposed:
            require(isinstance(path, str) and type(start) is int and type(end) is int
                    and any(w["path"] == path and w["start_line"] <= start <= end <= w["end_line"]
                            for w in case["excerpts"]), "Graph evidence outside source windows")
            spans.add((path, start, end))
        require(spans, "Graph fact has no source evidence")
        return spans

    for chunk in chunks:
        require(chunk.get("repo") == case["repo"] and chunk.get("commit") == case["commit"],
                "Graph chunk source identity mismatch")
        for item in chunk["entities"]:
            kind = item["type"]
            require(kind in entity_types, f"Unknown entity type: {kind}")
            spec = entity_types[kind]
            allowed = {p["name"]: TYPES[p["type"]] for p in spec["properties"]}
            props = item["properties"]
            for prop, value in props.items():
                require(prop in allowed and type(value) is allowed[prop], f"Invalid property {kind}.{prop}")
            identity = props.get(spec["identity"])
            require(isinstance(identity, str) and identity.strip(), f"Missing key for {kind}")
            current = nodes.setdefault((kind, identity), defaultdict(set))
            spans = evidence(item["evidence"])
            for prop, value in props.items():
                current[prop, value].update(spans)

    for chunk in chunks:
        for item in chunk["relations"]:
            name = item["type"]
            require(name in relation_types, f"Unknown relation type: {name}")
            spec = relation_types[name]
            left, right = (spec["source"], item["source_id"]), (spec["target"], item["target_id"])
            require(left in nodes and right in nodes, f"Unknown endpoint for {name}")
            condition = item["condition"]
            require(condition is None or (spec["conditional"] and isinstance(condition, str) and condition.strip()),
                    f"Invalid condition for {name}")
            key = (name, left, right, condition)
            edges.setdefault(key, set()).update(evidence(item["evidence"]))
    return {"repo": case["repo"], "commit": case["commit"], "nodes": nodes, "edges": edges}


def compile_lookup(graph, draft, spec):
    """Compile a declared single-hop traversal over a validated graph."""
    require(set(spec) == {"relation", "direction"} and spec["direction"] in ("out", "in"),
            "Unknown operations in lookup declaration")
    relation = next((row for row in draft["relations"] if row["name"] == spec["relation"]), None)
    require(relation is not None, "Undeclared relation")
    side = 0 if spec["direction"] == "out" else 1
    index = defaultdict(list)
    for (name, source, target, condition), spans in graph["edges"].items():
        if name != relation["name"]:
            continue
        ends = (source, target)
        index[ends[side][1]].append({
            "source_id": source[1], "target_id": target[1], "condition": condition,
            "applicability": "check_source" if relation["conditional"] else "unconditional",
            "evidence": [
                {"path": path, "start_line": start, "end_line": end}
                for path, start, end in sorted(spans)
            ],
        })

    def lookup(entity_id, limit=20):
        require(isinstance(entity_id, str) and entity_id.strip(), "Expected a string entity key")
        require(type(limit) is int and 1 <= limit <= 100, "Limit must be between 1 and 100")
        rows = sorted(index.get(entity_id, ()),
                      key=lambda row: (row["source_id"], row["target_id"], row["condition"] or ""))
        return {
            "repo": graph["repo"], "commit": graph["commit"], "matches": rows[:limit],
            "truncated": len(rows) > limit, "evidence_status": "found" if rows else "missing",
        }

    return lookup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("case")
    parser.add_argument("relation")
    parser.add_argument("direction", choices=("in", "out"))
    parser.add_argument("entity_id")
    parser.add_argument("chunks", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    request = read_json(args.request)
    draft = read_json(args.draft)
    validate(draft, request)
    cases = json.loads(request["messages"][1]["content"])["examples"]
    case = next((row for row in cases if row["question_id"] == args.case), None)
    require(case is not None, f"Case outside request: {args.case}")
    graph = build_graph(draft, case, [read_json(chunk) for chunk in args.chunks])
    lookup = compile_lookup(graph, draft, {"relation": args.relation, "direction": args.direction})
    print(json.dumps(lookup(args.entity_id, limit=args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
