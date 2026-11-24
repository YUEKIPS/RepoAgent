"""Read-only configuration graph navigation shared by all construction cases."""

from collections import defaultdict
from difflib import SequenceMatcher
import re

from schema import require


def words(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def searchable_entities(graph):
    index = {}
    for node, properties in graph["nodes"].items():
        kind, entity_id = node
        index[node] = (
            words(entity_id),
            words(kind + " " + " ".join(str(value) for _, value in properties)),
        )
    return index


def rank_entities(terms, index, entity_type=None):
    ranked = []
    for (kind, entity_id), (identity_terms, property_terms) in index.items():
        if entity_type is not None and kind != entity_type:
            continue
        matches = len(terms & (property_terms | identity_terms))
        if matches:
            ranked.append((-matches, -len(terms & identity_terms), kind, entity_id))
    ranked.sort()
    return [(kind, entity_id) for _, _, kind, entity_id in ranked]


def list_entities_tool(graph, draft):
    """Browse the immutable nodes of a declared type and return exact graph IDs."""
    types = {entity["name"] for entity in draft["entities"]}
    index = searchable_entities(graph)
    by_type = defaultdict(list)
    labels = {}
    for node, properties in graph["nodes"].items():
        kind, entity_id = node
        by_type[kind].append(node)
        names = sorted({
            value.strip() for key, value in properties
            if key.casefold().endswith("name") and isinstance(value, str) and value.strip()
        })
        labels[node] = names[0] if names else re.split(r"[:/#.]", entity_id)[-1] or entity_id
    for entries in by_type.values():
        entries.sort(key=lambda node: (labels[node].casefold(), node[1]))

    def list_entities(entity_type, query=None, limit=20, cursor=0):
        require(entity_type in types, "Unknown entity type")
        require(type(limit) is int and 1 <= limit <= 50 and type(cursor) is int and cursor >= 0,
                "Invalid entity page")
        require(query is None or isinstance(query, str) and 1 <= len(query) <= 256,
                "Invalid entity query")

        if query is None:
            candidates = by_type.get(entity_type, [])
            match_kind = "listed"
        elif (entity_type, query.strip()) in index:
            candidates = [(entity_type, query.strip())]
            match_kind = "exact_id"
        else:
            terms = words(query)
            candidates = rank_entities(terms, index, entity_type)
            match_kind = "keyword"
            if not candidates and len(terms) == 1:
                term = next(iter(terms))
                if len(term) >= 4:
                    approximate = []
                    for node in by_type.get(entity_type, []):
                        tokens = index[node][0] | words(labels[node])
                        similarity = max(
                            (SequenceMatcher(None, term, token, autojunk=False).ratio()
                             for token in tokens if abs(len(term) - len(token)) <= 2),
                            default=0.0,
                        )
                        if similarity >= 0.84:
                            approximate.append((-similarity, node[1], node))
                    candidates = [node for _, _, node in sorted(approximate)]
                    if candidates:
                        match_kind = "near_spelling"

        end = cursor + limit
        return {
            "items": [{"type": kind, "entity_id": entity_id, "name": labels[(kind, entity_id)]}
                      for kind, entity_id in candidates[cursor:end]],
            "match_kind": match_kind if candidates else "missing",
            "total": len(candidates),
            "next_cursor": end if end < len(candidates) else None,
            "truncated": end < len(candidates),
        }

    return list_entities


def configuration_tools(graph, draft, relation_order=()):
    """Compile type discovery and bounded two-hop traversal without model-generated code."""
    type_names = {entity["name"] for entity in draft["entities"]}
    conditional = {relation["name"]: relation["conditional"] for relation in draft["relations"]}
    priority = {name: index for index, name in enumerate(relation_order)}
    require(len(priority) == len(relation_order) and priority.keys() <= conditional.keys(),
            "Invalid relation priority")
    searchable = searchable_entities(graph)
    edges = defaultdict(list)
    for (relation, source, target, condition), spans in sorted(
        graph["edges"].items(), key=lambda e: (priority.get(e[0][0], len(priority)), *e[0][:3], e[0][3] or "")
    ):
        row = {
            "relation": relation, "source": {"type": source[0], "entity_id": source[1]},
            "target": {"type": target[0], "entity_id": target[1]},
            "condition": condition,
            "applicability": "check_source" if conditional[relation] else "unconditional",
            "evidence": [{"path": path, "start_line": start, "end_line": end}
                         for path, start, end in sorted(spans)],
        }
        edges[source].append((target, row))
        if target != source:
            edges[target].append((source, row))

    def find(query, entity_type=None, limit=12):
        require(entity_type is None or entity_type in type_names, "Invalid graph search")
        terms = words(query)
        if not terms:
            return {"matches": [], "truncated": False}
        ranked = rank_entities(terms, searchable, entity_type)
        return {
            "matches": [{"type": kind, "entity_id": entity_id}
                        for kind, entity_id in ranked[:limit]],
            "truncated": len(ranked) > limit,
        }

    def trace(entity_type, entity_id, hops=1, relation=None, limit=8, *, direction="both"):
        seed = (entity_type, entity_id)
        require(direction in ("both", "out", "in"), "Invalid traversal direction")
        endpoint = "source" if direction == "out" else "target"
        if relation is not None:
            require(relation in conditional, "Unknown relation")
        visited = {seed}
        edge_keys = set()
        rows = []
        frontier = [seed]
        for depth in range(1, hops + 1):
            next_frontier = []
            for node in frontier:
                for target, row in edges.get(node, ()):
                    if direction != "both" and node != (row[endpoint]["type"], row[endpoint]["entity_id"]):
                        continue
                    key = id(row)
                    if (relation is None or relation == row["relation"]) and key not in edge_keys:
                        if len(rows) == limit:
                            return {"matches": rows, "truncated": True, "evidence_status": "found"}
                        edge_keys.add(key)
                        rows.append({**row, "distance": depth})
                    if target not in visited:
                        visited.add(target)
                        next_frontier.append(target)
            frontier = next_frontier
        return {"matches": rows, "truncated": False, "evidence_status": "found" if rows else "missing"}

    return find, trace
