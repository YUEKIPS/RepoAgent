"""Retrieve and expand bounded code context for an open behavior question."""

import re
from collections import defaultdict
from itertools import zip_longest

from .index import fts_expression, json_text, scope_sql
from .local_map import build_local_map
from .source import file_scope
from .syntax import utf8_boundary
from .tools import BEHAVIORAL_EDGES, node_item

ANCHORS = re.compile(r"[\w][\w./:-]*", re.UNICODE)
MAX_BYTES = 28 * 1024
FOCUSED_MAX_BYTES = 16 * 1024
MAX_LINES = 220
FOCUSED_MAX_LINES = 140
MAX_FILES = 6
FOCUSED_MAX_FILES = 4
MAX_SAME_BASENAME_FILES = 2
MAX_RELATED_FILES = 16
FOCUSED_MAX_RELATED_FILES = 8
WINDOW_EXACT_SPAN = 36
FOCUSED_WINDOW_EXACT_SPAN = 80
WINDOW_RETRIEVED_SPAN = 38
WINDOW_MAX_STEP_LINES = 38
FOCUSED_WINDOW_MAX_STEP_LINES = 80
WINDOWS_TAIL_RESERVE_BYTES = 4096
FOCUSED_TAIL_RESERVE_BYTES = 3072
OMITTED_RESERVE_BYTES = 512
LOCAL_MAP_RESERVE_BYTES = 640
CORE_RRF_BOOST = 1.15
ANCHOR_QUESTION_MAX_FREQ = 12
ANCHOR_PER_NAME_PASS1 = 2
REL_PER_SEED_KIND_PASS1 = 2
CLASS_SEED_KINDS = frozenset({"class", "struct", "interface", "trait"})
METHOD_CHILD_KINDS = ("method", "function", "constructor")
MAX_CLASS_SEEDS_TO_EXPAND = 4
MAX_METHODS_PER_CLASS_SEED = 3
MAX_WALK_SEEDS = 16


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


def _looks_code_identifier(token):
    return any(ch.isupper() or ch in "_./:-" for ch in token)


def anchors(inv, query, keywords, symbols, scope):
    explicit = [
        row for row in inv.nodes(symbols) if file_scope(row["path"], scope)
    ]
    kw_names = {
        word.strip(".") for word in keywords if isinstance(word, str) and word.strip(".")
    }
    q_names = {
        word.strip(".")
        for word in ANCHORS.findall(query)
        if word.strip(".")
        and (len(word.strip(".")) > 2 or _looks_code_identifier(word.strip(".")))
    } - kw_names
    all_names = (sorted(kw_names) + sorted(q_names))[:80]
    predicate, parameters = scope_sql("path", scope)
    matched = []
    if all_names:
        slots = ",".join("?" for _ in all_names)
        exact_rows = inv.graph.execute(
            f"""
            SELECT * FROM node WHERE {predicate} AND
              ((kind='file' AND path IN ({slots})) OR
               (kind!='file' AND qualified IN ({slots})))
            ORDER BY (kind='file') DESC,path,line,col,id LIMIT 128
            """,
            (*parameters, *all_names, *all_names),
        )
        for row in exact_rows:
            item = node_item(row)
            if file_scope(item["path"], scope):
                matched.append(
                    (
                        0 if row["kind"] == "file" else 1,
                        not inv.is_core_path(item["path"]),
                        0,
                        item["path"],
                        item["start_line"],
                        item["column_bytes"],
                        item["symbol_id"],
                        item,
                    )
                )
        freq = dict(
            inv.graph.execute(
                f"""
                SELECT name, COUNT(*) FROM node WHERE kind!='file' AND {predicate}
                  AND name IN ({slots}) GROUP BY name
                """,
                (*parameters, *all_names),
            )
        )
        eligible = [
            name
            for name in all_names
            if name in freq
            and (
                name in kw_names
                or freq[name] <= ANCHOR_QUESTION_MAX_FREQ
                or _looks_code_identifier(name)
            )
        ]
        if eligible:
            eslots = ",".join("?" for _ in eligible)
            name_rows = inv.graph.execute(
                f"""
                SELECT * FROM node WHERE kind!='file' AND {predicate}
                  AND name IN ({eslots})
                ORDER BY path,line,col,id LIMIT 1000
                """,
                (*parameters, *eligible),
            )
            for row in name_rows:
                item = node_item(row)
                if not file_scope(item["path"], scope):
                    continue
                tier = 2 if row["name"] in kw_names else 3
                matched.append(
                    (
                        tier,
                        not inv.is_core_path(item["path"]),
                        freq.get(row["name"], 1),
                        item["path"],
                        item["start_line"],
                        item["column_bytes"],
                        item["symbol_id"],
                        item,
                    )
                )
    matched.sort(key=lambda entry: entry[:-1])
    seen = {row["symbol_id"] for row in explicit}
    ordered = list(explicit)
    overflow = []
    name_counts = defaultdict(int)
    for entry in matched:
        item = entry[-1]
        sid = item["symbol_id"]
        if sid in seen:
            continue
        seen.add(sid)
        if item["kind"] != "file" and name_counts[item["name"]] >= ANCHOR_PER_NAME_PASS1:
            overflow.append(item)
            continue
        name_counts[item["name"]] += 1
        ordered.append(item)
    ordered.extend(overflow)
    return ordered[:24]


def selected_chunks(inv, word, vector, limit=16):
    ranks = defaultdict(float)
    for result in (word, vector):
        for rank, item in enumerate(result, start=1):
            ranks[item] += 1 / (60 + rank)
    scored = []
    for chunk, rrf in ranks.items():
        row = inv.graph.execute(
            "SELECT id,path,line,end_line,b0,b1,symbol FROM chunk WHERE id=?", (chunk,)
        ).fetchone()
        if row is None:
            continue
        boost = CORE_RRF_BOOST if inv.is_core_path(row["path"]) else 1.0
        scored.append((-(rrf * boost), row["path"], row["b0"], dict(row)))
    scored.sort(key=lambda entry: entry[:3])
    ranges, hits = defaultdict(list), []
    for _, _, _, row in scored:
        left, right = row["b0"], row["b1"]
        if any(
            max(0, min(right, end) - max(left, start))
            >= 0.75 * min(right - left, end - start)
            for start, end in ranges[row["path"]]
        ):
            continue
        ranges[row["path"]].append((left, right))
        hits.append(row)
        if len(hits) == limit:
            break
    return hits


def discover(inv, question, keywords, scope, *, use_vectors=True, limit=16):
    query_text = " ".join(part for part in [question, *keywords] if part)
    word = lexical(inv, query_text, scope, 40)
    vectors, status = [], "disabled"
    if use_vectors and inv.vector is not None:
        try:
            vectors, status = inv.vector.search(query_text, scope, 40)
        except Exception as error:
            status = f"failed:{type(error).__name__}"
    return selected_chunks(inv, word, vectors, limit=limit), {
        "lexical_hits": len(word),
        "vector_hits": len(vectors),
        "vector_state": status,
    }


def fits(payload, reserve=0, *, max_bytes=MAX_BYTES):
    return len(json_text(payload).encode()) <= max_bytes - 512 - reserve


def add_item(payload, group, item, *, reserve=0, max_bytes=MAX_BYTES):
    payload[group].append(item)
    if fits(payload, reserve=reserve, max_bytes=max_bytes):
        return True
    payload[group].pop()
    payload["truncated"] = True
    return False


def _interleave_relations(inv, out_rels, in_rels, nodes, seed_rank):
    default_rank = len(seed_rank)
    has_core = bool(inv.core_roots())

    def rank(edge, *, is_in):
        src_path = nodes.get(edge["source"], {}).get("path", edge["path"])
        dst_path = nodes.get(edge["target"], {}).get("path", edge["path"])
        if has_core:
            both_core = inv.is_core_path(src_path) and inv.is_core_path(dst_path)
            any_core = inv.is_core_path(src_path) or inv.is_core_path(dst_path)
        else:
            both_core = any_core = True
        anchor_seed = edge["target"] if is_in else edge["source"]
        s_rank = seed_rank.get(
            anchor_seed,
            seed_rank.get(
                edge["source"], seed_rank.get(edge["target"], default_rank)
            ),
        )
        kind_rank = (
            0 if edge["kind"] == "CALLS" else (1 if edge["kind"] == "INHERITS" else 2)
        )
        self_loop = edge["source"] == edge["target"]
        cross_file = src_path != dst_path
        return (
            not both_core,
            not any_core,
            edge["kind"] not in BEHAVIORAL_EDGES,
            self_loop,
            s_rank,
            kind_rank,
            not cross_file,
            edge["depth"],
            edge["path"],
            edge["line"],
            edge["id"],
        )

    def diversify(edges, *, is_in):
        sorted_edges = sorted(edges, key=lambda edge: rank(edge, is_in=is_in))
        primary, overflow = [], []
        counts = defaultdict(int)
        seen_pairs = set()
        for edge in sorted_edges:
            anchor_seed = edge["target"] if is_in else edge["source"]
            bucket = (anchor_seed, edge["kind"])
            pair_key = (edge["kind"], edge["source"], edge["target"])
            if counts[bucket] >= REL_PER_SEED_KIND_PASS1 or pair_key in seen_pairs:
                overflow.append(edge)
                continue
            counts[bucket] += 1
            seen_pairs.add(pair_key)
            primary.append(edge)
        return primary + overflow

    ordered_out = diversify(out_rels, is_in=False)
    ordered_in = diversify(in_rels, is_in=True)
    seen = {}
    for pair in zip_longest(ordered_out, ordered_in):
        for edge in pair:
            if edge is not None:
                seen.setdefault(edge["id"], edge)
    return list(seen.values())


def _token_parts(text):
    parts = set()
    for tok in ANCHORS.findall(text):
        low = tok.lower()
        if len(low) > 2:
            parts.add(low)
        for piece in re.split(r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower()):
            if len(piece) > 2:
                parts.add(piece)
    return parts


def _expand_class_seeds(inv, seed, question, keywords, scope):
    """Bridge class-level seeds to key contained methods so method CALLS edges are walked."""
    seed_rank = {sid: idx for idx, sid in enumerate(seed)}
    walk_seed = list(seed)
    seed_nodes = {node["symbol_id"]: node for node in inv.nodes(seed)}
    q_tokens = _token_parts(" ".join([question, *keywords]))
    expanded_classes = 0
    placeholders = ",".join("?" for _ in METHOD_CHILD_KINDS)
    for idx, sid in enumerate(seed):
        if expanded_classes >= MAX_CLASS_SEEDS_TO_EXPAND or len(walk_seed) >= MAX_WALK_SEEDS:
            break
        node = seed_nodes.get(sid)
        if node is None or node["kind"] not in CLASS_SEED_KINDS:
            continue
        expanded_classes += 1
        rows = list(
            inv.graph.execute(
                f"""SELECT id,name,line,end_line FROM node
                WHERE path=? AND parent=? AND kind IN ({placeholders})
                ORDER BY line,col,id""",
                (node["path"], sid, *METHOD_CHILD_KINDS),
            )
        )
        if not rows:
            continue
        scored = []
        for row in rows:
            mid = row["id"]
            if mid in seed_rank:
                continue
            name = row["name"]
            m_tokens = _token_parts(name)
            overlap = len(m_tokens & q_tokens)
            is_dunder = name.startswith("__") and name.endswith("__") and name != "__init__"
            is_private = name.startswith("_") and not name.startswith("__")
            span = max(0, row["end_line"] - row["line"])
            scored.append((overlap == 0, -overlap, is_dunder, is_private, -span, row["line"], mid))
        scored.sort()
        added = 0
        for item in scored:
            if added >= MAX_METHODS_PER_CLASS_SEED or len(walk_seed) >= MAX_WALK_SEEDS:
                break
            mid = item[-1]
            walk_seed.append(mid)
            seed_rank[mid] = idx
            added += 1
    return walk_seed, seed_rank


def _build_follow_up_hint(response):
    if response.get("windows"):
        return "Windows above are registered as citable evidence — include their E# IDs in <section evidence=\"...\"> attributes, not in body prose."
    return None


def explore(
    inv,
    question,
    keywords,
    symbol_ids,
    scope,
    *,
    use_vectors=True,
    expand=True,
    focused=None,
    seen_lines=None,
):
    is_focused = bool(symbol_ids or scope) if focused is None else bool(focused)
    prior_seen = seen_lines or set()
    max_bytes = FOCUSED_MAX_BYTES if is_focused else MAX_BYTES
    max_lines = FOCUSED_MAX_LINES if is_focused else MAX_LINES
    max_files = FOCUSED_MAX_FILES if is_focused else MAX_FILES
    max_related = FOCUSED_MAX_RELATED_FILES if is_focused else MAX_RELATED_FILES
    exact_span = FOCUSED_WINDOW_EXACT_SPAN if is_focused else WINDOW_EXACT_SPAN
    max_step_lines = (
        FOCUSED_WINDOW_MAX_STEP_LINES if is_focused else WINDOW_MAX_STEP_LINES
    )
    tail_reserve = (
        FOCUSED_TAIL_RESERVE_BYTES if is_focused else WINDOWS_TAIL_RESERVE_BYTES
    )
    chunk_limit = 6 if symbol_ids else (10 if is_focused else 16)

    response = dict(
        status="index_not_ready",
        mode="focused" if is_focused else "broad",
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
        inv, question, keywords, scope, use_vectors=use_vectors, limit=chunk_limit
    )
    response["status"] = "matched" if exact or chunks else "no_match"
    seed = list(
        dict.fromkeys(
            [row["symbol_id"] for row in exact]
            + [row["symbol"] for row in chunks if row["symbol"]]
        )
    )[:10]
    walk_seed, seed_rank = _expand_class_seeds(inv, seed, question, keywords, scope)
    out_rels, in_rels, all_ids = [], [], walk_seed
    if walk_seed and expand:
        out_rels, out_ids, _, _, out_trunc = inv.walk(
            walk_seed,
            ("CALLS", "IMPORTS", "INHERITS"),
            "out",
            2,
            node_limit=64,
            edge_limit=128,
        )
        in_rels, in_ids, _, _, in_trunc = inv.walk(
            walk_seed,
            ("CALLS", "INHERITS"),
            "in",
            1,
            node_limit=32,
            edge_limit=48,
        )
        all_ids = list(dict.fromkeys([*out_ids, *in_ids]))
        response["truncated"] = bool(out_trunc or in_trunc)
    nodes = {
        node["symbol_id"]: node
        for node in inv.nodes(all_ids)
        if file_scope(node["path"], scope)
    }
    relations = _interleave_relations(inv, out_rels, in_rels, nodes, seed_rank)
    seed_set = set(walk_seed)
    explicit_set = set(symbol_ids)
    has_core = bool(inv.core_roots())
    primary_exact = [
        row
        for row in exact
        if not has_core
        or inv.is_core_path(row["path"])
        or row["symbol_id"] in explicit_set
    ]
    secondary_exact = [row for row in exact if row not in primary_exact]
    exact_windows = [
        (
            row["path"],
            row["start_line"],
            min(row["end_line"], row["start_line"] + exact_span),
            "exact",
        )
        for row in primary_exact
    ]
    retrieved_windows = [
        (
            row["path"],
            row["line"],
            min(row["end_line"], row["line"] + WINDOW_RETRIEVED_SPAN),
            "retrieved",
        )
        for row in chunks
    ]
    secondary_windows = [
        (
            row["path"],
            row["start_line"],
            min(row["end_line"], row["start_line"] + exact_span),
            "exact",
        )
        for row in secondary_exact
    ]
    relation_windows = []
    for edge in relations:
        if (
            edge["source"] not in nodes
            or edge["target"] not in nodes
            or not file_scope(edge["path"], scope)
        ):
            continue
        relation_windows.append((edge["path"], edge["line"], edge["end_line"], "relationship"))
        basis = edge["binding_basis"]
        if basis and file_scope(basis["path"], scope):
            relation_windows.append((basis["path"], basis["line"], basis["end_line"], "binding"))
        target = nodes[edge["target"]]
        relation_windows.append(
            (
                target["path"],
                target["start_line"],
                min(target["start_line"] + (24 if is_focused else 16), target["end_line"]),
                "related_definition",
            )
        )
        if edge["source"] not in seed_set:
            src_node = nodes[edge["source"]]
            relation_windows.append(
                (
                    src_node["path"],
                    src_node["start_line"],
                    min(src_node["start_line"] + (24 if is_focused else 16), src_node["end_line"]),
                    "caller_or_subclass",
                )
            )
    if symbol_ids:
        windows = exact_windows + relation_windows + retrieved_windows + secondary_windows
    else:
        windows = exact_windows + retrieved_windows + secondary_windows + relation_windows
    for node in exact:
        add_item(response, "anchors", node, max_bytes=max_bytes)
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
            max_bytes=max_bytes,
        )
    explicit_paths = {
        row["path"] for row in exact if row["symbol_id"] in explicit_set
    }
    used_lines, used_files = set(), set()
    basename_counts: dict[str, int] = defaultdict(int)
    for path, start, end, why in windows:
        if len(used_lines) >= max_lines:
            response["truncated"] = True
            break
        if path not in used_files:
            if len(used_files) >= max_files:
                response["truncated"] = True
                continue
            base = path.rsplit("/", 1)[-1].lower()
            if (
                path not in explicit_paths
                and basename_counts[base] >= MAX_SAME_BASENAME_FILES
            ):
                response["truncated"] = True
                continue
        row = inv.file_record(path)
        if row is None or row["state"] != "readable":
            continue
        raw = row["utf8"]
        lines = raw.split(b"\n")
        new_lines = [
            line
            for line in range(start, min(end, len(lines), start + max_step_lines) + 1)
            if (path, line) not in used_lines and (path, line) not in prior_seen
        ][: max_lines - len(used_lines)]
        if not new_lines:
            continue
        material = []
        for line in new_lines:
            data = lines[line - 1]
            cut = utf8_boundary(data, min(len(data), 1400))
            material.append(
                dict(line=line, text=data[:cut].decode(), truncated=cut < len(data))
            )
        item = dict(path=path, reason=why, lines=material)
        if add_item(
            response, "windows", item, reserve=tail_reserve, max_bytes=max_bytes
        ):
            if path not in used_files:
                used_files.add(path)
                basename_counts[path.rsplit("/", 1)[-1].lower()] += 1
            used_lines.update((path, line["line"]) for line in material)
        elif len(material) > 1:
            lo, hi, best = 1, len(material) - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = dict(path=path, reason=why, lines=material[:mid])
                response["windows"].append(cand)
                ok = fits(response, reserve=tail_reserve, max_bytes=max_bytes)
                response["windows"].pop()
                if ok:
                    best = cand
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is not None:
                response["windows"].append(best)
                if path not in used_files:
                    used_files.add(path)
                    basename_counts[path.rsplit("/", 1)[-1].lower()] += 1
                used_lines.update((path, line["line"]) for line in best["lines"])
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
    ordered_related = sorted(
        enumerate(related_reasons.items()),
        key=lambda pair: (not inv.is_core_path(pair[1][0]), pair[0]),
    )
    rel_files_reserve = OMITTED_RESERVE_BYTES + LOCAL_MAP_RESERVE_BYTES
    for _, (rel_path, reasons) in ordered_related[:max_related]:
        entry = {"path": rel_path, "reasons": reasons[:2]}
        if related_symbols[rel_path]:
            entry["symbols"] = related_symbols[rel_path][:4]
        if not add_item(
            response,
            "related_files",
            entry,
            reserve=rel_files_reserve,
            max_bytes=max_bytes,
        ):
            break
    shown_by_path: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for win in response["windows"]:
        lnums = [row["line"] for row in win["lines"]]
        if lnums:
            shown_by_path[win["path"]].append((min(lnums), max(lnums)))
    if prior_seen:
        prior_by_path: dict[str, list[int]] = defaultdict(list)
        for p, ln in prior_seen:
            if p in shown_by_path:
                prior_by_path[p].append(ln)
        for p, lns in prior_by_path.items():
            lns.sort()
            s = e = lns[0]
            for ln in lns[1:]:
                if ln <= e + 1:
                    e = ln
                else:
                    shown_by_path[p].append((s, e))
                    s = e = ln
            shown_by_path[p].append((s, e))
    omitted_map = {}
    for wpath, intervals in shown_by_path.items():
        omitted = inv.omitted_symbols_for_file(
            wpath, intervals, limit=4, max_distance=160
        )
        if omitted:
            omitted_map[wpath] = omitted
    available = {row["symbol_id"] for row in response["anchors"]}
    hit_node_ids = set(available) | {row["symbol"] for row in chunks if row["symbol"]}
    local_map = build_local_map(
        inv,
        shown_by_path,
        hit_node_ids,
        question=question,
        relations=relations,
        max_files=2 if is_focused else 3,
        max_families=2 if is_focused else 3,
    )
    tail_map_reserve = (OMITTED_RESERVE_BYTES if omitted_map else 0) + (
        LOCAL_MAP_RESERVE_BYTES if local_map else 0
    )
    for edge in relations:
        if (
            edge["source"] not in nodes
            or edge["target"] not in nodes
            or not file_scope(edge["path"], scope)
        ):
            continue
        missing_defs = [
            nodes[sid]
            for sid in dict.fromkeys((edge["source"], edge["target"]))
            if sid not in available
        ]
        response["definitions"].extend(missing_defs)
        response["relations"].append(edge)
        rel_reserve = tail_map_reserve if len(response["relations"]) > 4 else 0
        if fits(response, reserve=rel_reserve, max_bytes=max_bytes):
            available.update(node["symbol_id"] for node in missing_defs)
        else:
            response["relations"].pop()
            if missing_defs:
                del response["definitions"][-len(missing_defs) :]
            response["truncated"] = True
    # Named gap markers for unread nearby/in-gap symbols in shown window files.
    if omitted_map:
        response["omitted_symbols"] = {}
        for wpath, omitted in omitted_map.items():
            response["omitted_symbols"][wpath] = omitted
            if not fits(response, max_bytes=max_bytes):
                del response["omitted_symbols"][wpath]
                break
        if not response["omitted_symbols"]:
            del response["omitted_symbols"]
    # Query-scoped local architecture coordinates (unread sibling classes + 1-hop coupled families).
    if local_map:
        lm_out: dict = {}
        response["local_map"] = lm_out
        if local_map.get("file_classes"):
            fc_out: dict[str, list[str]] = {}
            lm_out["file_classes"] = fc_out
            for fpath, classes in local_map["file_classes"].items():
                fc_out[fpath] = classes
                if not fits(response, max_bytes=max_bytes):
                    del fc_out[fpath]
                    break
            if not fc_out:
                del lm_out["file_classes"]
        if local_map.get("coupled_families"):
            cf_out: list[str] = []
            lm_out["coupled_families"] = cf_out
            for fam in local_map["coupled_families"]:
                cf_out.append(fam)
                if not fits(response, max_bytes=max_bytes):
                    cf_out.pop()
                    break
            if not cf_out:
                del lm_out["coupled_families"]
        if not lm_out:
            del response["local_map"]
    hint = _build_follow_up_hint(response)
    if hint:
        response["follow_up_hint"] = hint
        if not fits(response, max_bytes=max_bytes):
            del response["follow_up_hint"]
    remaining_nodes = sorted(
        (node for sid, node in nodes.items() if sid not in available),
        key=lambda node: (
            not inv.is_core_path(node["path"]),
            node["path"],
            node["start_line"],
            node["symbol_id"],
        ),
    )
    for node in remaining_nodes:
        if not add_item(response, "definitions", node, max_bytes=max_bytes):
            break
    return response
