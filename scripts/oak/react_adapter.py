"""Isolated RepoAgent entry point for a single local snapshot and an OaK graph."""

from hashlib import sha256
import json

from repoagent.execution.context.builder import ContextBuilder
from repoagent.execution.contracts import ExecutionPolicy, Query, Workspace
from repoagent.execution.runtime import Execution
from repoagent.repositories.sources import descriptor
from repoagent.tools.dispatch import Dispatcher
from repoagent.tools.registry import ToolRegistry, ToolSpec

from composed_tools import compile_functions, first_hop_routes
from configuration_tools import configuration_tools, list_entities_tool
from kernel import compile_lookup
from schema import require


OAK_FIRST_GUIDANCE = (
    "有与当前问题相关的 OaK 查证函数时，优先调用它获取证据。"
    "如果没有合适的 OaK 函数，或返回的证据缺失、不完整或偏离问题，"
    "用 search_code 和 read_file 在当前固定版本中查证并补齐原文。"
)


def ontology_guidance(draft):
    ontology = {
        "entity_types": [entity["name"] for entity in draft["entities"]],
        "relations": [{key: row[key] for key in ("name", "source", "target", "conditional")}
                      for row in draft["relations"]],
    }
    return (
        "以下是当前固定版本图谱的本体。每条关系由 source 类指向 target 类。"
        "不知道符号名时，按需要的类调用 list_entities，可省略 query 分页浏览。"
        "拿到实体 ID 后用组合函数查证。实体目录及近似候选只用于导航，引用以查证返回的源码为准。\n"
        + json.dumps(ontology, ensure_ascii=False, separators=(",", ":"))
    )


def listing_with_route_availability(listing, routes):
    def list_entities(entity_type, query=None, limit=20, cursor=0):
        result = listing(entity_type, query=query, limit=limit, cursor=cursor)
        items = [
            {**entity, "has_first_hop": bool(routes.get((entity["type"], entity["entity_id"])))}
            for entity in result["items"]
        ]
        return {**result, "items": items}

    return list_entities


def run_oak(snapshot, question, model, limits, graph, draft, function, *, policy=None,
            source_tools=False, oak_first=False, oak_navigation=False, hybrid_navigation=False):
    require(not oak_first or source_tools, "OaK-first guidance requires source-assisted OaK")
    manifest = descriptor(snapshot)
    require(manifest.commit == graph["commit"], "Snapshot does not match the OaK graph")
    query = Query(question=question, workspace=Workspace.bind({"oak": manifest}),
                  policy=policy or ExecutionPolicy())
    execution = Execution({"oak": snapshot}, query, model, limits, mode="agent")
    require(not hybrid_navigation or (oak_navigation and function.get("kind") == "composed"),
            "Hybrid navigation requires a composed function catalog and navigation")
    routes = first_hop_routes(graph, function["functions"]) if hybrid_navigation else None
    guidance = []
    if oak_first:
        guidance.append(OAK_FIRST_GUIDANCE)
    if oak_navigation:
        guidance.append(ontology_guidance(draft))
    if guidance:
        execution.context_builder = ContextBuilder(retrieval_guidance="\n\n".join(guidance))

    def read_spans(result):
        spans = {}
        for row in result["matches"]:
            for span in row["evidence"]:
                span_key = (span["path"], span["start_line"], span["end_line"])
                if span_key in spans:
                    continue
                if span["end_line"] - span["start_line"] >= 80 or len(spans) >= 8:
                    result["truncated"] = True
                    continue
                block = execution.tools.read_file(repo_id="oak", **span)
                if (block["truncated"] or block["start_line"] != span["start_line"]
                        or block["end_line"] != span["end_line"]):
                    result["truncated"] = True
                    continue
                spans[span_key] = block
        result["blocks"] = list(spans.values())
        return result

    def register_evidence(result):
        ids = {
            (block["path"], block["start_line"], block["end_line"]): execution.evidence_manager.add(block)
            for block in result["blocks"]
        }
        matches = []
        for row in result["matches"]:
            refs = [span | {"evidence_ids": ids.get((span["path"], span["start_line"], span["end_line"]), [])}
                    for span in row["evidence"]]
            matches.append({**row, "evidence": refs})
        return {key: value for key, value in result.items() if key not in {"blocks", "matches"}} | {"matches": matches}

    signature = json.dumps({"schema": draft, "function": function}, sort_keys=True).encode()
    binding = {"commit": graph["commit"], "config_sha256": sha256(signature).hexdigest()}
    registry = ToolRegistry()
    if source_tools:
        for name in ("search_code", "read_file"):
            registry.register(execution.registry.spec(name))
    if oak_navigation:
        listing = list_entities_tool(graph, draft)
        if routes is not None:
            listing = listing_with_route_availability(listing, routes)
        listing_description = (
            "Browse entities of one ontology type in the current graph. Omit query to list the type, "
            "or filter by a name, ID or keywords. Near-spelling matches are suggestions. "
            "Follow next_cursor with the same type and query. Use the returned entity_id in an OaK "
            "verification tool. Entity listings are for navigation."
        )
        if routes is not None:
            listing_description += " has_first_hop reports whether any registered composed tool can start from this entity in this graph."
        registry.register(ToolSpec(
            "list_entities", listing_description,
            {"type": "object", "properties": {
                "entity_type": {"type": "string", "enum": [row["name"] for row in draft["entities"]]},
                "query": {"type": "string", "minLength": 1, "maxLength": 256},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "cursor": {"type": "integer", "minimum": 0},
             }, "required": ["entity_type"], "additionalProperties": False},
            listing, binding=binding,
        ))
    if function.get("kind") == "composed":
        require(set(function) == {"kind", "functions"}, "Invalid composed tool settings")
        calls = compile_functions(graph, draft, function["functions"], first_hops=routes)
        max_query_length = 256
        if oak_navigation:
            max_query_length = max((len(entity_id) for _, entity_id in graph["nodes"]), default=256)
        query_schema = {
            "type": "object", "properties": {"query": {
                "type": "string", "minLength": 1, "maxLength": max(256, max_query_length),
            }},
            "required": ["query"], "additionalProperties": False,
        }
        for definition in function["functions"]:
            call = calls[definition["name"]]
            registry.register(ToolSpec(
                definition["name"],
                definition["description"] + " Returns graph paths and citable source. "
                "Check conditional steps against the source. Missing evidence is inconclusive.",
                query_schema, lambda query, tool=call: read_spans(tool(query)),
                normalizer=register_evidence, binding=binding,
            ))
    elif function.get("kind") == "configuration_trace":
        require(function.keys() <= {"kind", "relation_order"}, "Invalid configuration trace settings")
        find, trace = configuration_tools(graph, draft, function.get("relation_order", ()))
        entity_type = {"type": "string", "enum": [row["name"] for row in draft["entities"]]}
        registry.register(ToolSpec(
            "oak_find", "Find configuration-related entities by source terms and obtain exact typed IDs.",
            {"type": "object", "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 256},
                "entity_type": entity_type, "limit": {"type": "integer", "minimum": 1, "maximum": 16},
             }, "required": ["query"], "additionalProperties": False},
            find, binding=binding,
        ))
        registry.register(ToolSpec(
            "oak_trace", "Follow a typed configuration entity's relations across up to two hops. "
            "Use exact IDs returned by oak_find. Check preserved conditions against citable source "
            "evidence. A missing edge does not establish that behavior is absent.",
            {"type": "object", "properties": {
                "entity_type": entity_type, "entity_id": {"type": "string", "minLength": 1, "maxLength": 512},
                "hops": {"type": "integer", "minimum": 1, "maximum": 2},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                "relation": {"type": "string", "enum": [row["name"] for row in draft["relations"]]},
             }, "required": ["entity_type", "entity_id"], "additionalProperties": False},
            lambda **args: read_spans(trace(**args)), normalizer=register_evidence, binding=binding,
        ))
    else:
        lookup = compile_lookup(graph, draft, function)
        registry.register(ToolSpec(
            "oak_lookup",
            "Look up a declared relation by its entity key and obtain citable source evidence. "
            f"Relation: {function['relation']}. Direction: {function['direction']}. "
            "Conditional edges require checking the returned source. Missing evidence is inconclusive.",
            {"type": "object", "properties": {"entity_id": {"type": "string", "minLength": 1}},
             "required": ["entity_id"], "additionalProperties": False},
            lambda entity_id: read_spans(lookup(entity_id, limit=4)),
            normalizer=register_evidence, binding=binding,
        ))
    execution.registry = registry.seal()
    execution.dispatcher = Dispatcher(execution.tools, registry)
    execution.tool_pipeline.registry = registry
    execution.trace[0]["registry_fingerprint"] = registry.fingerprint
    # Use the same loop and publication path. This experiment starts directly with its kernel.
    execution.initial_complete = True
    execution.trace.append({"event": "investigation_started", "bootstrap": "oak", "goal": question})
    return execution.run()
