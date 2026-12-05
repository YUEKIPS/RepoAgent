"""Retrieve and expand bounded code context for an open behavior question."""

import re
from collections import defaultdict

from .index import fts_expression, json_text, scope_sql
from .source import file_scope
from .syntax import utf8_boundary
from .tools import node_item

ANCHORS = re.compile(r"[\w][\w./:-]*", re.UNICODE)
MAX_BYTES = 28 * 1024
MAX_LINES = 220
MAX_FILES = 6
MAX_RELATED_FILES = 16
WINDOW_EXACT_SPAN = 36
WINDOW_RETRIEVED_SPAN = 38
WINDOW_MAX_STEP_LINES = 38


def lexical(inv, query, scope, limit):
    expression = fts_expression(query)
    if not expression:
        return []
    predicate, values = scope_sql("chunk.path", scope)
    return [
        row[0]
        for row in inv.graph.execute(
            f"""
        SELECT chunk.id FROM chunks_fts JOIN chunk ON chunk.rowid=chunks_fts.rowid
        WHERE chunks_fts MATCH ? AND {predicate}
        ORDER BY bm25(chunks_fts,1.0,4.0,1.0,2.0),chunk.path,chunk.b0 LIMIT ?
        """,
            (expression, *values, limit),
        )
    ]


def anchors(inv, query, keywords, symbols, scope):
    values = inv.nodes(symbols)
    names = sorted(
        {word.strip(".") for word in ANCHORS.findall(query)} | set(keywords)
    )[:60]
    predicate, parameters = scope_sql("path", scope)
    if names:
        slots = ",".join("?" for _ in names)
        result = inv.graph.execute(
            f"""
            SELECT * FROM node WHERE {predicate} AND
              ((kind='file' AND path IN ({slots})) OR
               (kind!='file' AND (name IN ({slots}) OR qualified IN ({slots}))))
            ORDER BY (kind='file') DESC,path,line,col,id LIMIT 24
            """,
            (*parameters, *names, *names, *names),
        )
        values.extend(node_item(row) for row in result)
    return list(
        {
            row["symbol_id"]: row for row in values if file_scope(row["path"], scope)
        }.values()
    )


def selected_chunks(inv, word, vector, limit=16):
    ranks = defaultdict(float)
    for result in (word, vector):
        for rank, item in enumerate(result, start=1):
            ranks[item] += 1 / (60 + rank)
    ordered = sorted(ranks, key=lambda item: -ranks[item])
    ranges, hits = defaultdict(list), []
    for chunk in ordered:
        row = inv.graph.execute(
            "SELECT id,path,line,end_line,b0,b1,symbol FROM chunk WHERE id=?", (chunk,)
        ).fetchone()
        if row is None:
            continue
        left, right = row["b0"], row["b1"]
        if any(
            max(0, min(right, end) - max(left, start))
            >= 0.75 * min(right - left, end - start)
            for start, end in ranges[row["path"]]
        ):
            continue
        ranges[row["path"]].append((left, right))
        hits.append(dict(row))
        if len(hits) == limit:
            break
    return hits


def discover(inv, question, keywords, scope, *, use_vectors=True):
    query_text = " ".join(part for part in [question, *keywords] if part)
    word = lexical(inv, query_text, scope, 40)
    vectors, status = [], "disabled"
    if use_vectors and inv.vector is not None:
        try:
            vectors, status = inv.vector.search(query_text, scope, 40)
        except Exception as error:
            status = f"failed:{type(error).__name__}"
    return selected_chunks(inv, word, vectors), {
        "lexical_hits": len(word),
        "vector_hits": len(vectors),
        "vector_state": status,
    }


def fits(payload):
    return len(json_text(payload).encode()) <= MAX_BYTES - 512


def add_item(payload, group, item):
    payload[group].append(item)
    if fits(payload):
        return True
    payload[group].pop()
    payload["truncated"] = True
    return False


def explore(
    inv, question, keywords, symbol_ids, scope, *, use_vectors=True, expand=True
):
    response = dict(
        status="index_not_ready",
        anchors=[],
        candidates=[],
        definitions=[],
        relations=[],
        windows=[],
        related_files=[],
        retrieval={},
        truncated=False,
        coverage=inv.coverage(),
    )
    if inv.graph is None:
        return response
    exact = anchors(inv, question, keywords, symbol_ids, scope)[:8]
    chunks, response["retrieval"] = discover(
        inv, question, keywords, scope, use_vectors=use_vectors
    )
    response["status"] = "matched" if exact or chunks else "no_match"
    seed = list(
        dict.fromkeys(
            [row["symbol_id"] for row in exact]
            + [row["symbol"] for row in chunks if row["symbol"]]
        )
    )[:10]
    relations, all_ids = [], seed
    if seed and expand:
        out_rels, out_ids, _, _, out_trunc = inv.walk(
            seed,
            ("CALLS", "IMPORTS", "INHERITS"),
            "out",
            2,
            node_limit=64,
            edge_limit=128,
        )
        in_rels, in_ids, _, _, in_trunc = inv.walk(
            seed,
            ("CALLS", "INHERITS"),
            "in",
            1,
            node_limit=32,
            edge_limit=48,
        )
        seen_edges = {}
        for edge in (*out_rels, *in_rels):
            seen_edges.setdefault(edge["id"], edge)
        relations = list(seen_edges.values())
        all_ids = list(dict.fromkeys([*out_ids, *in_ids]))
        response["truncated"] = bool(out_trunc or in_trunc)
    nodes = {
        node["symbol_id"]: node
        for node in inv.nodes(all_ids)
        if file_scope(node["path"], scope)
    }
    seed_set = set(seed)
    windows = [
        (
            row["path"],
            row["start_line"],
            min(row["end_line"], row["start_line"] + WINDOW_EXACT_SPAN),
            "exact",
        )
        for row in exact
    ]
    windows += [
        (
            row["path"],
            row["line"],
            min(row["end_line"], row["line"] + WINDOW_RETRIEVED_SPAN),
            "retrieved",
        )
        for row in chunks
    ]
    for edge in relations:
        if (
            edge["source"] not in nodes
            or edge["target"] not in nodes
            or not file_scope(edge["path"], scope)
        ):
            continue
        windows.append((edge["path"], edge["line"], edge["end_line"], "relationship"))
        basis = edge["binding_basis"]
        if basis and file_scope(basis["path"], scope):
            windows.append((basis["path"], basis["line"], basis["end_line"], "binding"))
        target = nodes[edge["target"]]
        windows.append(
            (
                target["path"],
                target["start_line"],
                min(target["start_line"] + 16, target["end_line"]),
                "related_definition",
            )
        )
        if edge["source"] not in seed_set:
            src_node = nodes[edge["source"]]
            windows.append(
                (
                    src_node["path"],
                    src_node["start_line"],
                    min(src_node["start_line"] + 16, src_node["end_line"]),
                    "caller_or_subclass",
                )
            )
    for node in exact:
        add_item(response, "anchors", node)
    for row in chunks:
        add_item(
            response,
            "candidates",
            dict(
                chunk_id=row["id"],
                path=row["path"],
                start_line=row["line"],
                end_line=row["end_line"],
                symbol_id=row["symbol"],
            ),
        )
    used_lines, used_files = set(), set()
    for path, start, end, why in windows:
        if len(used_lines) >= MAX_LINES:
            response["truncated"] = True
            break
        if path not in used_files and len(used_files) >= MAX_FILES:
            response["truncated"] = True
            continue
        row = inv.file_record(path)
        if row is None or row["state"] != "readable":
            continue
        raw = row["utf8"]
        lines = raw.split(b"\n")
        new_lines = [
            line
            for line in range(start, min(end, len(lines), start + WINDOW_MAX_STEP_LINES) + 1)
            if (path, line) not in used_lines
        ][: MAX_LINES - len(used_lines)]
        if not new_lines:
            continue
        material = []
        for line in new_lines:
            data = lines[line - 1]
            cut = utf8_boundary(data, min(len(data), 1400))
            material.append(
                dict(line=line, text=data[:cut].decode(), truncated=cut < len(data))
            )
        while material:
            item = dict(path=path, reason=why, lines=material)
            if add_item(response, "windows", item):
                used_files.add(path)
                used_lines.update((path, line["line"]) for line in material)
                break
            material = material[:-1]
    related_reasons: dict[str, list[str]] = defaultdict(list)
    related_symbols: dict[str, list[str]] = defaultdict(list)
    for path, _, _, why in windows:
        if path not in used_files and why not in related_reasons[path]:
            related_reasons[path].append(why)
    for node in nodes.values():
        npath = node["path"]
        if npath not in used_files:
            if not related_reasons[npath]:
                related_reasons[npath].append("related_definition")
            if node["name"] not in related_symbols[npath]:
                related_symbols[npath].append(node["name"])
    for rel_path, reasons in list(related_reasons.items())[:MAX_RELATED_FILES]:
        entry = {"path": rel_path, "reasons": reasons[:2]}
        if related_symbols[rel_path]:
            entry["symbols"] = related_symbols[rel_path][:4]
        if not add_item(response, "related_files", entry):
            break
    for symbol_id, node in nodes.items():
        if symbol_id not in {item["symbol_id"] for item in response["anchors"]}:
            add_item(response, "definitions", node)
    available = {
        row["symbol_id"] for row in response["anchors"] + response["definitions"]
    }
    for edge in relations:
        if (
            edge["source"] in available
            and edge["target"] in available
            and file_scope(edge["path"], scope)
        ):
            add_item(response, "relations", edge)
    return response
