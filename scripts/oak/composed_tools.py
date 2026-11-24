"""Compile typed graph traversals into reusable OaK tools."""

import re
from collections import defaultdict
from functools import partial

from configuration_tools import configuration_tools
from schema import records, require


def validate_functions(functions, draft):
    entity_types = {item["name"] for item in draft["entities"]}
    relations = {item["name"]: item for item in draft["relations"]}
    names = set()
    reserved_names = {"oak_find", "oak_trace", "oak_lookup"}
    for function in records(functions, {"name", "description", "entity_type", "steps"}, "function"):
        name = function["name"]
        require(isinstance(name, str) and re.fullmatch(r"oak_[a-z][a-z0-9_]{0,59}", name)
                and name not in names | reserved_names, "Invalid or duplicate composed function name")
        names.add(name)
        description = function["description"]
        require(isinstance(description, str) and description.strip(), f"Missing description for {name}")
        entity_type = function["entity_type"]
        require(isinstance(entity_type, str) and entity_type in entity_types,
                f"Unknown entity type for {name}")
        for step in records(function["steps"], {"relation", "direction"}, "traversal step"):
            relation_name, direction = step["relation"], step["direction"]
            require(isinstance(relation_name, str) and relation_name in relations
                    and direction in ("out", "in"), f"Unknown traversal in {name}")
            relation = relations[relation_name]
            start, end = ("source", "target") if direction == "out" else ("target", "source")
            require(entity_type == relation[start], f"Traversal type mismatch in {name}: {relation_name}")
            entity_type = relation[end]


def first_hop_routes(graph, functions):
    by_first_step = defaultdict(list)
    for function in functions:
        first = function["steps"][0]
        by_first_step[(function["entity_type"], first["relation"], first["direction"])].append(function["name"])

    routes = defaultdict(set)
    for relation, source, target, _condition in graph["edges"]:
        routes[source].update(by_first_step.get((source[0], relation, "out"), ()))
        routes[target].update(by_first_step.get((target[0], relation, "in"), ()))
    return {entity: sorted(names) for entity, names in routes.items() if names}


def follow_path(find, trace, nodes, function, query, limit=8, *, first_hops=None):
    exact_key = (function["entity_type"], query)
    if exact_key not in nodes:
        exact_key = (function["entity_type"], query.strip())
    if exact_key in nodes:
        seeds = {"matches": [{"type": exact_key[0], "entity_id": exact_key[1]}], "truncated": False}
    else:
        seeds = find(query, entity_type=function["entity_type"], limit=limit)
    matches = []
    truncated = seeds["truncated"]
    active = [(seed, seed, []) for seed in seeds["matches"]]
    for step in function["steps"]:
        advanced = []
        for seed, current, edges in active:
            result = trace(current["type"], current["entity_id"], relation=step["relation"],
                           direction=step["direction"], limit=limit)
            truncated |= result["truncated"]
            if not result["matches"] and edges:
                matches.append((seed, edges))
            opposite_end = "target" if step["direction"] == "out" else "source"
            for edge in result["matches"]:
                advanced.append((seed, edge[opposite_end], [*edges, edge]))
            if len(advanced) > limit:
                truncated = True
                del advanced[limit:]
        active = advanced
        if not active:
            break
    matches.extend((seed, edges) for seed, _, edges in active)
    # Prefer full paths if the same search also encountered incomplete ones.
    matches.sort(key=lambda match: -len(match[1]))
    truncated |= len(matches) > limit
    output = []
    for seed, edges in matches[:limit]:
        evidence = {}
        for edge in edges:
            for span in edge["evidence"]:
                evidence[(span["path"], span["start_line"], span["end_line"])] = span
        output.append({
            "seed": seed,
            "steps": edges,
            "complete": len(edges) == len(function["steps"]),
            "evidence": list(evidence.values()),
        })
    status = "missing"
    if output:
        status = "found" if all(path["complete"] for path in output) else "partial"
    result = {"matches": output, "truncated": truncated, "evidence_status": status}
    if not output and first_hops is not None:
        candidates = seeds["matches"]
        alternatives = [
            {**seed, "functions_with_first_hop": names}
            for seed in candidates
            if (names := first_hops.get((seed["type"], seed["entity_id"])))
        ]
        result["graph_navigation"] = {
            "reason": "no_first_hop_in_current_graph" if candidates else "no_entity_of_required_type_matched",
            "required_entity_type": function["entity_type"],
            "matched_entity_count": len(candidates),
            "alternatives": alternatives,
        }
    return result


def compile_functions(graph, draft, functions, *, first_hops=None):
    validate_functions(functions, draft)
    find, trace = configuration_tools(graph, draft)
    return {
        function["name"]: partial(follow_path, find, trace, graph["nodes"], function, first_hops=first_hops)
        for function in functions
    }
