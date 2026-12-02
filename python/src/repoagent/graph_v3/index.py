"""Build and publish versioned SQLite graph and full-text indexes."""

import json
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from repoagent.snapshots.languages import parser_versions

from .bindings import Project
from .source import digest, open_readonly, publish, source_path
from .syntax import FileFacts, extract, line_map, split_ranges

INDEX_RULES = "graph-facts-4/structure-2/fts-1"
SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE coverage (path TEXT PRIMARY KEY, language TEXT, state TEXT, chunks INTEGER);
CREATE TABLE node (id TEXT PRIMARY KEY, path TEXT, name TEXT, qualified TEXT, kind TEXT,
    b0 INTEGER, b1 INTEGER, line INTEGER, end_line INTEGER, col INTEGER, parent TEXT,
    body INTEGER, arity INTEGER);
CREATE INDEX node_name ON node(name,qualified);
CREATE INDEX node_qualified ON node(qualified);
CREATE INDEX node_path ON node(path,line,b0);
CREATE TABLE ref (id TEXT PRIMARY KEY, source TEXT, path TEXT, kind TEXT, expression TEXT,
    line INTEGER,end_line INTEGER,col INTEGER,b0 INTEGER,b1 INTEGER, state TEXT,
    reason TEXT, candidates TEXT, via TEXT);
CREATE INDEX ref_origin ON ref(source,kind,state);
CREATE TABLE uncertain_target (target TEXT, ref TEXT, PRIMARY KEY(target, ref));
CREATE TABLE edge (id TEXT PRIMARY KEY, src TEXT, dst TEXT, kind TEXT, ref TEXT, path TEXT,
    line INTEGER,end_line INTEGER,col INTEGER,b0 INTEGER,b1 INTEGER);
CREATE INDEX edge_src ON edge(src,kind,path,line,col,id);
CREATE INDEX edge_dst ON edge(dst,kind,path,line,col,id);
CREATE TABLE chunk (id TEXT PRIMARY KEY,path TEXT,b0 INTEGER,b1 INTEGER,line INTEGER,end_line INTEGER,
    symbol TEXT, body TEXT);
CREATE INDEX chunk_path ON chunk(path,line,b0);
CREATE VIRTUAL TABLE chunks_fts USING fts5(body, symbol, terms, path, tokenize='unicode61');
"""
TOKEN = re.compile(r"[^\W\d]\w*|\d+", re.UNICODE)
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|_+")
CJK = re.compile(r"[\u3400-\u9fff]+")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def terms(value):
    original = TOKEN.findall(value)
    out = [
        term for word in original for term in CAMEL.split(word) if term and term != word
    ]
    for part in CJK.findall(value):
        if len(part) > 1:
            out.extend(part[i : i + 2] for i in range(len(part) - 1))
    return out


def fts_expression(query):
    tokens = list(
        dict.fromkeys(token.lower() for token in TOKEN.findall(query) + terms(query))
    )[:60]
    return " OR ".join(f'"{token}"' for token in tokens)


def scope_sql(column, scope):
    return (
        (
            f"({column} = ? OR substr({column}, 1, ?) = ?)",
            (scope, len(scope) + 1, scope + "/"),
        )
        if scope
        else ("1", ())
    )


def index_path(root, snapshot, *, fixed=False):
    source_path(root, snapshot)
    identity = digest(
        INDEX_RULES,
        json_text(parser_versions()),
        snapshot,
        "fixed" if fixed else "structure",
    )
    return Path(root) / "indexes" / f"{identity}.sqlite3", identity


def metadata(db):
    return {
        item["key"]: json.loads(item["value"])
        for item in db.execute("SELECT key,value FROM meta")
    }


def source_files(src):
    return src.execute("""SELECT file.*, payload.utf8 FROM file LEFT JOIN payload USING (blob)
                       ORDER BY path""")


def facts_for(row, cache, key, *, fixed):
    language = row["language"]
    data = row["utf8"]
    if row["state"] != "readable":
        return FileFacts(language, row["state"], "", [], [], [], 0), False
    cache_key = digest(key, row["path"], row["blob"], language)
    saved = cache.execute("SELECT facts FROM facts WHERE id=?", (cache_key,)).fetchone()
    if saved:
        facts = FileFacts.restore(json.loads(saved[0]))
    else:
        facts = extract(row["path"], data, language)
        cache.execute(
            "INSERT OR IGNORE INTO facts VALUES(?,?)",
            (cache_key, json_text(facts.serialize())),
        )
    if fixed:
        facts.ranges = split_ranges(data, fixed=True)
    return facts, bool(saved)


def span_values(span):
    return span.line, span.end_line, span.col, span.start, span.end


def save_nodes(db, project):
    db.executemany(
        "INSERT INTO node VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            (
                n.id,
                n.path,
                n.name,
                n.qualified,
                n.kind,
                n.span.start,
                n.span.end,
                n.span.line,
                n.span.end_line,
                n.span.col,
                n.parent,
                n.body,
                n.arity,
            )
            for n in project.nodes.values()
        ),
    )
    db.executemany(
        "INSERT INTO edge VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            (
                digest(n.parent, n.id, "CONTAINS"),
                n.parent,
                n.id,
                "CONTAINS",
                None,
                n.path,
                *span_values(n.span),
            )
            for n in project.nodes.values()
            if n.parent
        ),
    )


def save_relations(db, project):
    counts = dict(bound=0, ambiguous=0, unresolved=0)
    for path, facts in project.files.items():
        for index, ref in enumerate(facts.references):
            source = project.by_local.get((path, ref.owner), project.file_nodes[path])
            binding = project.resolve(path, ref)
            targets = binding.targets
            state = (
                "bound"
                if len(targets) == 1
                else "ambiguous"
                if targets
                else "unresolved"
            )
            counts[state] += 1
            identity = digest(source.id, ref.kind, ref.span.start, index)
            via = None
            if binding.via is not None:
                via = json_text(
                    {
                        "path": path,
                        "line": binding.via.span.line,
                        "end_line": binding.via.span.end_line,
                        "column": binding.via.span.col,
                        "expression": binding.via.target,
                    }
                )
            db.execute(
                "INSERT INTO ref VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    identity,
                    source.id,
                    path,
                    ref.kind,
                    ref.target,
                    *span_values(ref.span),
                    state,
                    binding.reason,
                    json_text([node.id for node in targets]),
                    via,
                ),
            )
            if state == "bound":
                db.execute(
                    "INSERT INTO edge VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        identity,
                        source.id,
                        targets[0].id,
                        ref.kind,
                        identity,
                        path,
                        *span_values(ref.span),
                    ),
                )
            elif state == "ambiguous":
                db.executemany(
                    "INSERT INTO uncertain_target VALUES(?,?)",
                    ((node.id, identity) for node in targets),
                )
    return counts


def save_chunks(db, src, project, version):
    count = 0
    for row in source_files(src):
        path, raw = row["path"], row["utf8"]
        facts = project.files[path]
        db.execute(
            "INSERT INTO coverage VALUES(?,?,?,?)",
            (path, facts.language, facts.state, len(facts.ranges)),
        )
        if not facts.ranges:
            continue
        get_line = line_map(raw)
        nodes = project.by_path[path]
        for start, end in facts.ranges:
            body = raw[start:end].decode()
            options = [
                node
                for node in nodes
                if node.span.start < end and start < node.span.end
            ]
            owner = (
                max(
                    options,
                    key=lambda node: (
                        min(end, node.span.end) - max(start, node.span.start),
                        node.kind not in {"namespace", "module", "class"},
                        -(node.span.end - node.span.start),
                    ),
                )
                if options
                else None
            )
            chunk_id = digest(version, path, start, end)
            cursor = db.execute(
                "INSERT INTO chunk VALUES(?,?,?,?,?,?,?,?)",
                (
                    chunk_id,
                    path,
                    start,
                    end,
                    get_line(start),
                    get_line(end - 1),
                    owner.id if owner else None,
                    body,
                ),
            )
            label = owner.qualified if owner else ""
            db.execute(
                "INSERT INTO chunks_fts(rowid,body,symbol,terms,path) VALUES(?,?,?,?,?)",
                (
                    cursor.lastrowid,
                    body,
                    label,
                    " ".join(terms(f"{body} {label} {path}")),
                    path,
                ),
            )
            count += 1
    return count


def build(root, snapshot, *, fixed=False, progress=lambda *_: None):
    started = time.monotonic()
    target, identity = index_path(root, snapshot, fixed=fixed)
    if target.is_file():
        progress("index_ready", identity)
        return target
    source = source_path(root, snapshot)
    if not source.is_file():
        raise ValueError("source_not_prepared")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, suffix=".building")
    os.close(fd)
    stage = Path(temporary)
    try:
        with (
            closing(open_readonly(source)) as src,
            closing(sqlite3.connect(stage)) as db,
            closing(
                sqlite3.connect(Path(root) / "file-facts.sqlite3", timeout=60)
            ) as cache,
            db,
            cache,
        ):
            db.executescript(SCHEMA)
            cache.execute("PRAGMA journal_mode=WAL")
            cache.execute(
                "CREATE TABLE IF NOT EXISTS facts (id TEXT PRIMARY KEY, facts TEXT)"
            )
            source_meta = dict(src.execute("SELECT * FROM source").fetchone())
            key = digest(
                INDEX_RULES, json_text(parser_versions()), source_meta["decoder"], "lf"
            )
            files, lengths, go_modules = {}, {}, {}
            parses = reused = 0
            progress("extracting", snapshot)
            for row in source_files(src):
                path, raw = row["path"], row["utf8"]
                entry, cached = facts_for(row, cache, key, fixed=fixed)
                files[path] = entry
                lengths[path] = (len(raw or b""), max(1, (raw or b"").count(b"\n") + 1))
                parses += entry.parses if not cached else 0
                reused += bool(cached and entry.parses)
                if raw and (path == "go.mod" or path.endswith("/go.mod")):
                    mod = re.search(rb"(?m)^\s*module\s+[\"']?([^\s\"']+)", raw)
                    if mod:
                        go_modules[path.removesuffix("go.mod").rstrip("/")] = mod[
                            1
                        ].decode()
            cache.commit()
            progress("binding", identity)
            project = Project(identity, files, lengths, go_modules)
            save_nodes(db, project)
            counts = save_relations(db, project)
            count = save_chunks(db, src, project, identity)
            stats = dict(
                source=source_meta,
                index_id=identity,
                rules=INDEX_RULES,
                fixed_window=fixed,
                parses=parses,
                reused=reused,
                chunks=count,
                bindings=counts,
                nodes=len(project.nodes),
                file_count=len(files),
                elapsed_seconds=round(time.monotonic() - started, 6),
            )
            db.executemany(
                "INSERT INTO meta VALUES(?,?)",
                ((key, json_text(value)) for key, value in stats.items()),
            )
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("graph_index_integrity_failed")
        publish(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    progress("index_ready", identity)
    return target
