"""Snapshot-scoped implementations of the read-only investigation tools."""

import base64
import fnmatch
import itertools
import json
import re
from collections import deque

from repoagent.snapshots.repository import safe_relative

from .index import index_path, metadata, scope_sql
from .source import digest, open_readonly, source_path
from .syntax import line_map, utf8_boundary
from .vector import VectorSearch

EDGE_TYPES = ("CALLS", "IMPORTS", "INHERITS", "CONTAINS")
BEHAVIORAL_EDGES = frozenset({"CALLS", "INHERITS"})
READ_ITEM_MAX_BYTES = 16 * 1024
READ_BATCH_MAX_BYTES = 36 * 1024
DEF_SOURCE_MAX_ITEMS = 3
DEF_SOURCE_ITEM_MAX_BYTES = 12 * 1024
DEF_SOURCE_TOTAL_MAX_BYTES = 24 * 1024
GAP_SYMBOL_KINDS = (
    "function",
    "method",
    "async_function",
    "async_method",
    "constructor",
    "class",
)
GAP_CALLABLE_KINDS = frozenset(
    {"function", "method", "async_function", "async_method", "constructor"}
)
_REGEX_HINT_RE = re.compile(
    r"(?<!\\)(?:\w\|\w|\.\*|\.\+|\\b|\\w|\\s|\\d|\([^)]*\|[^)]*\))"
)


def _looks_like_regex(text):
    if not _REGEX_HINT_RE.search(text):
        return False
    try:
        re.compile(text)
    except re.error:
        return False
    return True


def top_dir(path):
    return path.split("/", 1)[0] if "/" in path else ""


def common_prefix_depth(left, right):
    left_dirs = left.split("/")[:-1]
    right_dirs = right.split("/")[:-1]
    depth = 0
    for a, b in zip(left_dirs, right_dirs):
        if a != b:
            break
        depth += 1
    return depth


def path_value(path):
    return safe_relative(path, allow_root=True)


def cursor_for(identity, position):
    return base64.urlsafe_b64encode(
        json.dumps([identity, position], separators=(",", ":")).encode()
    ).decode()


def offset_for(cursor, identity):
    if cursor is None:
        return 0
    try:
        key, value = json.loads(
            base64.b64decode(cursor.encode(), altchars=b"-_", validate=True)
        )
        if key == identity and type(value) is int and 0 <= value <= 2**31:
            return value
    except (ValueError, TypeError, UnicodeError):
        pass
    raise ValueError("invalid_cursor")


def page(iterator, limit, cursor, identity):
    start = offset_for(cursor, identity)
    rows = list(itertools.islice(iterator, start, start + limit + 1))
    return rows[:limit], cursor_for(identity, start + limit) if len(
        rows
    ) > limit else None


def node_item(row):
    return dict(
        symbol_id=row["id"],
        name=row["name"],
        qualified_name=row["qualified"],
        kind=row["kind"],
        path=row["path"],
        start_line=row["line"],
        end_line=row["end_line"],
        column_bytes=row["col"],
        start_byte=row["b0"],
        end_byte=row["b1"],
    )


def relation_item(row, depth):
    return dict(
        id=row["id"],
        source=row["src"],
        target=row["dst"],
        kind=row["kind"],
        path=row["path"],
        line=row["line"],
        end_line=row["end_line"],
        column_bytes=row["col"],
        start_byte=row["b0"],
        end_byte=row["b1"],
        depth=depth,
        binding_basis=json.loads(row["via"]) if row["via"] else None,
    )


class Investigation:
    def __init__(self, root, snapshot, *, fixed=False, embedder=None, enriched=False):
        self.snapshot = snapshot
        self.src = open_readonly(source_path(root, snapshot))
        self.source = dict(self.src.execute("SELECT * FROM source").fetchone())
        location, self.index = index_path(root, snapshot, fixed=fixed)
        self.graph = open_readonly(location) if location.is_file() else None
        if self.graph is not None and metadata(self.graph)["index_id"] != self.index:
            self.close()
            raise ValueError("index_identity_mismatch")
        self.vector = (
            VectorSearch(root, self.index, embedder, enriched) if embedder else None
        )
        self._core_roots = None

    def core_roots(self):
        if self._core_roots is not None:
            return self._core_roots
        if self.graph is None:
            self._core_roots = frozenset()
            return self._core_roots
        roots = set()
        for src_path, dst_path in self.graph.execute(
            """SELECT DISTINCT edge.path, node.path FROM edge
            JOIN node ON node.id=edge.dst WHERE edge.kind!='CONTAINS'"""
        ):
            dst_root = top_dir(dst_path)
            if dst_root and top_dir(src_path) != dst_root:
                roots.add(dst_root)
        self._core_roots = frozenset(roots)
        return self._core_roots

    def is_core_path(self, path):
        roots = self.core_roots()
        return bool(roots) and top_dir(path) in roots

    def close(self):
        self.src.close()
        if self.graph is not None:
            self.graph.close()

    def describe(self):
        return dict(
            commit=self.source["commit_id"],
            snapshot_id=self.snapshot,
            index_id=self.index if self.graph else None,
        )

    def file_record(self, path):
        row = self.src.execute(
            """SELECT file.*, payload.utf8 FROM file LEFT JOIN payload USING(blob)
                               WHERE path=?""",
            (path,),
        ).fetchone()
        return row

    def coverage(self, path=None):
        if self.graph is None:
            return "index_not_ready"
        if path is not None:
            row = self.graph.execute(
                "SELECT state FROM coverage WHERE path=?", (path,)
            ).fetchone()
            return row["state"] if row else "not_found"
        counts = self.graph.execute(
            "SELECT state,count(*) FROM coverage GROUP BY state ORDER BY state"
        )
        return dict(counts)

    def nodes(self, ids):
        unique = list(dict.fromkeys(ids))
        if not unique:
            return []
        found = {}
        for i in range(0, len(unique), 500):
            chunk = unique[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            for row in self.graph.execute(
                f"SELECT * FROM node WHERE id IN ({placeholders})", chunk
            ):
                found[row["id"]] = node_item(row)
        return [found[item] for item in unique if item in found]

    def list_files(
        self, path="", pattern=None, language=None, depth=None, limit=30, cursor=None
    ):
        scope = path_value(path)
        predicate, parameters = scope_sql("path", scope)
        rows = self.src.execute(
            f"SELECT path,size,language,state FROM file WHERE {predicate} ORDER BY path",
            parameters,
        )

        def entries():
            for row in rows:
                name = row["path"]
                relative = name[len(scope) :].lstrip("/")
                if (
                    (depth is not None and relative.count("/") > depth)
                    or (pattern and not fnmatch.fnmatchcase(relative or name, pattern))
                    or (language and row["language"] != language.lower())
                ):
                    continue
                yield dict(row) | {"graph_state": self.coverage(name)}

        result, next_cursor = page(
            entries(),
            limit,
            cursor,
            digest(self.snapshot, "file", scope, pattern, language, depth),
        )
        return dict(items=result, next_cursor=next_cursor, path=scope)

    def find_text(
        self,
        text,
        path="",
        language=None,
        regex=False,
        case_sensitive=True,
        output_mode="matches",
        limit=None,
        cursor=None,
    ):
        scope = path_value(path)
        needle = text.encode()
        if not needle:
            raise ValueError("empty_literal")
        if output_mode not in {"matches", "files"}:
            raise ValueError("invalid_output_mode")
        resolved_limit = limit if limit is not None else (50 if output_mode == "files" else 25)
        compiled = None
        if regex or not case_sensitive:
            flags = re.MULTILINE | (0 if case_sensitive else re.IGNORECASE)
            try:
                compiled = re.compile(text if regex else re.escape(text), flags)
            except re.error as exc:
                raise ValueError("invalid_regex") from exc
        predicate, parameters = scope_sql("file.path", scope)
        if language:
            predicate += " AND file.language=?"
            parameters += (language.lower(),)
        coverage = dict(
            self.src.execute(
                f"SELECT state, count(*) FROM file WHERE {predicate} GROUP BY state",
                parameters,
            )
        )
        rows = self.src.execute(
            f"""SELECT file.path,payload.utf8 FROM file JOIN payload USING(blob)
                                  WHERE file.state='readable' AND {predicate} ORDER BY file.path""",
            parameters,
        )

        def iter_file_spans(source):
            if compiled is None:
                pos = source.find(needle)
                while pos >= 0:
                    yield pos, pos + len(needle)
                    pos = source.find(needle, pos + len(needle))
                return
            decoded = source.decode("utf-8", errors="replace")
            byte_pos = 0
            char_pos = 0
            for match in compiled.finditer(decoded):
                m_start, m_end = match.start(), match.end()
                if m_start == m_end:
                    continue
                byte_pos += len(decoded[char_pos:m_start].encode("utf-8"))
                match_bytes = len(decoded[m_start:m_end].encode("utf-8"))
                char_pos = m_end
                start_b = byte_pos
                byte_pos += match_bytes
                yield start_b, byte_pos

        def matches():
            for row in rows:
                source = row["utf8"]
                if output_mode == "files":
                    count = 0
                    first_span = None
                    for span in iter_file_spans(source):
                        if first_span is None:
                            first_span = span
                        count += 1
                    if count == 0:
                        continue
                    pos, _ = first_span
                    get_line = line_map(source)
                    start_line_at = source.rfind(b"\n", 0, pos) + 1
                    preview_start = utf8_boundary(source, max(start_line_at, pos - 40))
                    stop = source.find(b"\n", pos)
                    stop = len(source) if stop < 0 else stop
                    preview_end = utf8_boundary(source, min(stop, pos + 100))
                    yield dict(
                        path=row["path"],
                        match_count=count,
                        first_line=get_line(pos),
                        preview=source[preview_start:preview_end].decode(),
                    )
                    continue
                get_line = None
                for pos, end in iter_file_spans(source):
                    if get_line is None:
                        get_line = line_map(source)
                    start_line_at = source.rfind(b"\n", 0, pos) + 1
                    end_line_at = source.rfind(b"\n", 0, end) + 1
                    preview_start = utf8_boundary(source, max(start_line_at, pos - 80))
                    stop = source.find(b"\n", pos)
                    stop = len(source) if stop < 0 else stop
                    preview_end = utf8_boundary(source, min(stop, pos + 160))
                    yield dict(
                        path=row["path"],
                        line=get_line(pos),
                        end_line=get_line(end),
                        column_bytes=pos - start_line_at,
                        end_column_bytes=end - end_line_at,
                        start_byte=pos,
                        end_byte=end,
                        preview=source[preview_start:preview_end].decode(),
                        preview_truncated=preview_start != start_line_at
                        or preview_end != stop,
                    )

        items, next_cursor = page(
            matches(),
            resolved_limit,
            cursor,
            digest(
                self.snapshot,
                "text",
                text,
                scope,
                language,
                bool(regex),
                bool(case_sensitive),
                output_mode,
            ),
        )
        result = dict(
            items=items,
            next_cursor=next_cursor,
            path=scope,
            output_mode=output_mode,
            coverage=coverage,
        )
        if not regex and cursor is None and not items and _looks_like_regex(text):
            result["hint"] = (
                "No literal match; text looks like a regex pattern—retry with regex=true."
            )
        return result

    def _merge_line_intervals(self, intervals):
        valid = sorted((min(s, e), max(s, e)) for s, e in intervals if s > 0 and e > 0)
        if not valid:
            return []
        merged = [valid[0]]
        for start, end in valid[1:]:
            prev_s, prev_e = merged[-1]
            if start <= prev_e + 1:
                merged[-1] = (prev_s, max(prev_e, end))
            else:
                merged.append((start, end))
        return merged

    def omitted_symbols_for_file(
        self, path, covered_intervals, *, limit=5, max_distance=120, within_range=None
    ):
        """Return compact 'Symbol:start-end' gap markers for unread nearby/in-gap symbols."""
        if self.graph is None:
            return []
        merged = self._merge_line_intervals(covered_intervals)
        if not merged:
            return []
        placeholders = ",".join("?" for _ in GAP_SYMBOL_KINDS)
        rows = list(
            self.graph.execute(
                f"""SELECT name,qualified,kind,line,end_line FROM node
                WHERE path=? AND kind IN ({placeholders})
                  AND line IS NOT NULL AND end_line IS NOT NULL
                ORDER BY line,col,id""",
                (path, *GAP_SYMBOL_KINDS),
            )
        )
        if not rows:
            return []
        span_lo, span_hi = merged[0][0], merged[-1][1]
        candidates = []
        for row in rows:
            sl, el = int(row["line"]), int(row["end_line"])
            kind = row["kind"]
            if within_range is not None:
                wlo, whi = within_range
                if kind not in GAP_CALLABLE_KINDS or sl < wlo or sl > whi:
                    continue
            if any(sl <= ce and cs <= el for cs, ce in merged):
                continue
            if within_range is None:
                in_gap = span_lo < sl and el < span_hi
                min_dist = min(
                    (cs - el if el < cs else sl - ce) for cs, ce in merged
                )
                if not in_gap and min_dist > max_distance:
                    continue
            else:
                in_gap = True
                min_dist = sl - within_range[0]
            name = row["name"]
            qualified = row["qualified"] or name
            if kind in {"method", "async_method", "constructor"} and "." in qualified:
                parts = qualified.rsplit(".", 2)
                label = ".".join(parts[-2:])
            else:
                label = name
            is_priv = name.startswith("_") and not name.startswith("__")
            candidates.append(
                (not in_gap, min_dist, kind == "class", is_priv, sl, f"{label}:{sl}-{el}")
            )
        candidates.sort()
        seen = []
        for item in candidates:
            marker = item[-1]
            if marker not in seen:
                seen.append(marker)
            if len(seen) >= limit:
                break
        return seen

    def _read_span_item(
        self, path, start, end, budget, *, item_cap=READ_ITEM_MAX_BYTES, cursor=None
    ):
        row = self.file_record(path)
        state = row["state"] if row else "not_found"
        if state != "readable":
            return dict(path=path, status=state), 0
        raw = row["utf8"]
        offsets = [
            0,
            *(
                i + 1
                for i, char in enumerate(raw)
                if char == 10 and i + 1 < len(raw)
            ),
        ]
        if start > len(offsets):
            return (
                dict(path=path, status="line_out_of_range", line_count=len(offsets)),
                0,
            )
        left, right = (
            offsets[start - 1],
            offsets[end] if end < len(offsets) else len(raw),
        )
        identity = digest(self.snapshot, path, start, end, "original")
        pos = left + offset_for(cursor, identity)
        if not left <= pos <= right or utf8_boundary(raw, pos) != pos:
            raise ValueError("invalid_read_cursor_offset")
        item_budget = min(budget, item_cap)
        tail = utf8_boundary(raw, min(pos + item_budget, right))
        locations = line_map(raw)
        item = dict(
            path=path,
            status="matched",
            text=raw[pos:tail].decode(),
            start_line=locations(pos),
            end_line=locations(max(pos, tail - 1)),
            start_byte=pos,
            end_byte=tail,
            blob_id=row["blob"],
            encoding=row["encoding"],
            next_cursor=cursor_for(identity, tail - left) if tail < right else None,
        )
        return item, tail - pos

    def _attach_definition_sources(self, items):
        budget = DEF_SOURCE_TOTAL_MAX_BYTES
        for item in items[:DEF_SOURCE_MAX_ITEMS]:
            if budget <= 0:
                break
            path = item["path"]
            def_start, def_end = item["start_line"], item["end_line"]
            src, used = self._read_span_item(
                path,
                def_start,
                def_end,
                budget,
                item_cap=DEF_SOURCE_ITEM_MAX_BYTES,
            )
            budget -= used
            if src.get("status") == "matched" and src.get("text"):
                src["truncated"] = src.get("next_cursor") is not None
                if src["truncated"] and src["end_line"] < def_end:
                    omitted = self.omitted_symbols_for_file(
                        path,
                        [(src["start_line"], src["end_line"])],
                        limit=6,
                        within_range=(src["end_line"] + 1, def_end),
                    )
                    if omitted:
                        src["omitted_symbols"] = omitted
                item["source"] = src
            # Compact static relation summary (<=4 out + <=4 in CALLS/INHERITS)
            sid = item["symbol_id"]
            out_rows = self.edge_rows(sid, "out", ("CALLS", "INHERITS"), 4)
            in_rows = self.edge_rows(sid, "in", ("CALLS", "INHERITS"), 4)
            neighbor_ids = [r["dst"] for r in out_rows] + [r["src"] for r in in_rows]
            neighbors = {n["symbol_id"]: n for n in self.nodes(neighbor_ids)}
            summary = {}
            out_list = []
            for r in out_rows:
                n = neighbors.get(r["dst"])
                if n and n["symbol_id"] != sid:
                    entry = f"{r['kind']}:{n['name']} ({n['path']}:{n['start_line']})"
                    if entry not in out_list:
                        out_list.append(entry)
            in_list = []
            for r in in_rows:
                n = neighbors.get(r["src"])
                if n and n["symbol_id"] != sid:
                    entry = f"{r['kind']}:{n['name']} ({n['path']}:{n['start_line']})"
                    if entry not in in_list:
                        in_list.append(entry)
            if out_list:
                summary["out"] = out_list
            if in_list:
                summary["in"] = in_list
            if summary:
                item["relations_summary"] = summary

    def find_definitions(
        self, name=None, path=None, line=None, limit=25, cursor=None, include_source=False
    ):
        if (
            not name
            and path is None
            or line is not None
            and (path is None or name is not None)
        ):
            raise ValueError("provide_name_path_or_path_and_line")
        scope = path_value(path) if path is not None else ""
        if self.graph is None:
            return dict(items=[], status="index_not_ready")
        if line is not None:
            state = self.coverage(scope)
            rows = list(
                self.graph.execute(
                    """SELECT * FROM node WHERE path=? AND line<=? AND end_line>=?
                                             ORDER BY line,col,id""",
                    (scope, line, line),
                )
            )
            parents = {row["parent"] for row in rows}
            items = [
                node_item(row)
                for row in rows
                if row["id"] not in parents
                and (row["kind"] != "file" or state in {"parsed", "syntax_error"})
            ]
            if include_source and items:
                self._attach_definition_sources(items)
            return dict(
                items=items,
                status="ambiguous"
                if len(items) > 1
                else "matched"
                if items
                else "no_match",
                coverage=state,
            )
        if name:
            predicate, parameters = scope_sql("path", scope)
            rows = list(
                self.graph.execute(
                    f"""SELECT * FROM node WHERE kind!='file' AND {predicate}
                    AND (qualified=? OR name=? OR substr(qualified,-?)=?)
                    ORDER BY (qualified=?) DESC,path,line,col,id""",
                    (*parameters, name, name, len(name) + 1, "." + name, name),
                )
            )
            if self.core_roots():
                rows.sort(
                    key=lambda row: (
                        row["qualified"] != name,
                        not self.is_core_path(row["path"]),
                        row["path"],
                        row["line"],
                        row["col"],
                        row["id"],
                    )
                )
        else:
            rows = self.graph.execute(
                "SELECT * FROM node WHERE path=? AND kind!='file' ORDER BY line,col,id",
                (scope,),
            )
        items, next_cursor = page(
            (node_item(row) for row in rows),
            limit,
            cursor,
            digest(self.index, "definition", name, scope),
        )
        result = dict(
            items=items,
            status="ambiguous"
            if name and (len(items) > 1 or next_cursor)
            else "matched"
            if items
            else "no_match",
            next_cursor=next_cursor,
            coverage=self.coverage(scope) if scope and not name else self.coverage(),
        )
        if include_source:
            if name:
                if items:
                    self._attach_definition_sources(items)
            else:
                result["source_note"] = (
                    "include_source only applies to name or path+line lookups."
                )
        return result

    def edge_rows(self, actor, direction, kinds, limit):
        actor_row = self.graph.execute(
            "SELECT path FROM node WHERE id=?", (actor,)
        ).fetchone()
        actor_path = actor_row["path"] if actor_row else ""
        key = "src" if direction == "out" else "dst"
        placeholders = ",".join("?" for _ in kinds)
        prefetch = max(limit * 16, 1024)
        rows = list(
            self.graph.execute(
                f"""SELECT edge.*,ref.via,dst_node.path AS dst_path FROM edge
                LEFT JOIN ref ON ref.id=edge.ref
                LEFT JOIN node AS dst_node ON dst_node.id=edge.dst
                WHERE edge.{key}=? AND edge.kind IN ({placeholders})
                ORDER BY edge.kind,edge.path,edge.line,edge.col,edge.id
                LIMIT ?""",
                (actor, *kinds, prefetch),
            )
        )

        def rank_key(row):
            other_path = (
                (row["dst_path"] or row["path"])
                if direction == "out"
                else row["path"]
            )
            prox = common_prefix_depth(other_path, actor_path) if actor_path else 0
            same_tree = prox > 0
            core = self.is_core_path(other_path)
            behavioral = row["kind"] in BEHAVIORAL_EDGES
            if direction == "in":
                return (
                    not same_tree,
                    not core,
                    not behavioral,
                    -prox,
                    row["kind"],
                    row["path"],
                    row["line"],
                    row["col"],
                    row["id"],
                )
            return (
                not behavioral,
                not core,
                not same_tree,
                -prox,
                row["kind"],
                row["path"],
                row["line"],
                row["col"],
                row["id"],
            )

        rows.sort(key=rank_key)
        return rows[:limit]

    def walk(
        self,
        origins,
        kinds,
        direction,
        depth,
        *,
        target=None,
        node_limit=64,
        edge_limit=128,
    ):
        unique_origins = list(dict.fromkeys(origins))
        discovered = {symbol: None for symbol in unique_origins}
        edges = {}
        truncated = False
        seen = set()
        if len(unique_origins) > 1 and target is None and depth >= 1:
            queue = deque()
            active = deque()
            for origin in unique_origins:
                seen.add(origin)
                active.append(
                    (
                        origin,
                        iter(self.edge_rows(origin, direction, kinds, edge_limit + 1)),
                    )
                )
            while active:
                actor, it = active.popleft()
                row = next(it, None)
                if row is None:
                    continue
                if len(edges) >= edge_limit and row["id"] not in edges:
                    truncated = True
                    break
                other = row["dst" if direction == "out" else "src"]
                if other not in discovered and len(discovered) >= node_limit:
                    truncated = True
                    active.append((actor, it))
                    continue
                edges.setdefault(row["id"], relation_item(row, 1))
                if other not in discovered:
                    discovered[other] = (actor, row["id"])
                    queue.append((other, 1))
                active.append((actor, it))
        else:
            queue = deque((symbol, 0) for symbol in unique_origins)
        while queue and (target is None or target not in discovered):
            actor, level = queue.popleft()
            if level >= depth:
                continue
            seen.add(actor)
            rows = self.edge_rows(actor, direction, kinds, edge_limit + 1)
            for count, row in enumerate(rows):
                if count == edge_limit or (
                    len(edges) >= edge_limit and row["id"] not in edges
                ):
                    truncated = True
                    break
                other = row["dst" if direction == "out" else "src"]
                if other not in discovered and len(discovered) >= node_limit:
                    truncated = True
                    continue
                edges.setdefault(row["id"], relation_item(row, level + 1))
                if other not in discovered:
                    discovered[other] = (actor, row["id"])
                    queue.append((other, level + 1))
                if target is not None and target in discovered:
                    break
        path = []
        if target is not None:
            endpoint = target
            while discovered.get(endpoint):
                endpoint, edge_id = discovered[endpoint]
                path.append(edges[edge_id])
            path.reverse()
        return list(edges.values()), list(discovered), seen, path, truncated

    def uncertainty(self, visited, direction, kinds, limit=25):
        if not visited:
            return [], False
        ids, labels = ",".join("?" for _ in visited), ",".join("?" for _ in kinds)
        relation = (
            "ref"
            if direction == "out"
            else "ref JOIN uncertain_target ON uncertain_target.ref=ref.id"
        )
        field = "ref.source" if direction == "out" else "uncertain_target.target"
        rows = self.graph.execute(
            f"""SELECT DISTINCT ref.id,ref.source,ref.path,ref.kind,ref.expression,ref.line,
          ref.end_line,ref.col,ref.state,ref.reason,ref.candidates,ref.via FROM {relation}
          WHERE {field} IN ({ids}) AND ref.kind IN ({labels}) AND ref.state!='bound'
          ORDER BY ref.path,ref.line,ref.col,ref.id LIMIT ?""",
            (*sorted(visited), *kinds, limit + 1),
        )
        items = [
            dict(row)
            | {
                "candidates": json.loads(row["candidates"]),
                "via": json.loads(row["via"]) if row["via"] else None,
            }
            for row in rows
        ]
        return items[:limit], len(items) > limit

    def query_relations(
        self, symbol_id, target_id=None, direction="out", kinds=None, max_depth=None
    ):
        if self.graph is None:
            return dict(status="index_not_ready", relations=[])
        requested = [symbol_id] + (
            [target_id] if target_id and target_id != symbol_id else []
        )
        if len(self.nodes(requested)) != len(requested):
            return dict(status="unknown_symbol", relations=[])
        kinds = tuple(kinds or EDGE_TYPES)
        depth = max_depth if max_depth is not None else (3 if target_id else 1)
        edges, visited, walked, path, truncated = self.walk(
            [symbol_id], kinds, direction, depth, target=target_id
        )
        unresolved, extra = self.uncertainty(walked, direction, kinds)
        graph_scope = self.coverage()
        coverage_limited = any(
            state not in {"parsed", "text_only"} for state in graph_scope
        )
        found = bool(path or target_id == symbol_id) if target_id else bool(edges)
        relevant = path if target_id else edges
        used = requested + [
            row[key] for row in relevant for key in ("source", "target")
        ]
        used.extend(row["source"] for row in unresolved)
        used.extend(item for row in unresolved for item in row["candidates"])
        unresolved_total = self.graph.execute(
            f"SELECT count(*) FROM ref WHERE state!='bound' AND kind IN ({','.join('?' for _ in kinds)})",
            kinds,
        ).fetchone()[0]
        return dict(
            status="matched"
            if found
            else "truncated"
            if truncated
            else "partial"
            if coverage_limited or unresolved
            else "no_match",
            relations=relevant,
            definitions=self.nodes(used),
            unresolved=unresolved,
            coverage=graph_scope,
            truncated=truncated or extra,
            direction=direction,
            max_depth=depth,
            visited_nodes=len(visited),
            path_found=found if target_id else None,
            index_unbound_or_ambiguous=unresolved_total,
        )

    def read_lines(self, ranges):
        items, budget = [], READ_BATCH_MAX_BYTES
        covered_by_path: dict[str, list[tuple[int, int]]] = {}
        for request in ranges:
            path = path_value(request["path"])
            start, end = request["start_line"], request["end_line"]
            if start > end:
                raise ValueError("invalid_line_interval")
            item, used = self._read_span_item(
                path,
                start,
                end,
                budget,
                item_cap=READ_ITEM_MAX_BYTES,
                cursor=request.get("cursor"),
            )
            budget -= used
            items.append(item)
            if item.get("status") == "matched" and item.get("text"):
                covered_by_path.setdefault(path, []).append(
                    (item["start_line"], item["end_line"])
                )
        result = dict(items=items)
        omitted_by_path = {}
        for path, intervals in covered_by_path.items():
            omitted = self.omitted_symbols_for_file(path, intervals, limit=5)
            if omitted:
                omitted_by_path[path] = omitted
        if omitted_by_path:
            result["omitted_symbols"] = omitted_by_path
        return result

    def explore_behavior(
        self,
        question,
        keywords=None,
        symbol_ids=None,
        path="",
        *,
        focused=None,
        seen_lines=None,
    ):
        from .explore import explore

        return explore(
            self,
            question,
            keywords or [],
            symbol_ids or [],
            path_value(path),
            focused=focused,
            seen_lines=seen_lines,
        )
