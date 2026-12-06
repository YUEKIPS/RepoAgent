"""Bind tool calls, observations and resumable investigation state to one version."""

import json
import re
import sqlite3
from pathlib import Path
from time import monotonic
from uuid import uuid4

from repoagent.execution.contracts import ToolCall
from repoagent.tools.dispatch import Dispatcher
from repoagent.tools.registry import ToolRegistry, ToolSpec
from repoagent.tools.store import ToolParameterError

from . import CONTRACT_VERSION
from .index import json_text
from .source import digest
from .tools import EDGE_TYPES

PAGE_FIELDS = {
    "limit": {"type": "integer", "minimum": 1, "maximum": 80},
    "cursor": {"type": "string", "maxLength": 256},
}
PATH = {"type": "string", "maxLength": 1024}
LANGUAGE = {"type": "string", "maxLength": 24}
ID = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
LINE = {"type": "integer", "minimum": 1, "maximum": 2**31}


def object_schema(fields, required=()):
    return dict(
        type="object",
        properties=fields,
        required=list(required),
        additionalProperties=False,
    )


SCHEMAS = {
    "list_files": (
        "List paths by dir, glob, or language with readability and graph coverage.",
        object_schema(
            {
                "path": PATH | {"description": "Start dir"},
                "pattern": PATH | {"description": "Glob"},
                "language": LANGUAGE,
                "depth": {"type": "integer", "minimum": 0, "maximum": 100},
                **PAGE_FIELDS,
            }
        ),
    ),
    "find_text": (
        "Find literal or regex matches (or per-file counts via output_mode=files) in readable files.",
        object_schema(
            {
                "text": {"type": "string", "minLength": 1, "maxLength": 1000, "description": "Literal or regex"},
                "path": PATH | {"description": "Dir/file scope"},
                "language": LANGUAGE,
                "regex": {"type": "boolean", "description": "Regex mode"},
                "case_sensitive": {"type": "boolean", "description": "Default true"},
                "output_mode": {"enum": ["matches", "files"], "description": "matches or files"},
                **PAGE_FIELDS,
            },
            ("text",),
        ),
    ),
    "find_definitions": (
        "Find definitions by name, file outline by path, or enclosing decl by path+line.",
        object_schema(
            {
                "name": {"type": "string", "minLength": 1, "maxLength": 512, "description": "Symbol name (not with line)"},
                "path": PATH | {"description": "File/dir (path-only=outline)"},
                "line": LINE | {"description": "Line (with path, no name)"},
                **PAGE_FIELDS,
            }
        ),
    ),
    "query_relations": (
        "Query static relations from symbol_id by direction, kinds, max_depth, or target_id.",
        object_schema(
            {
                "symbol_id": ID | {"description": "Start symbol_id"},
                "target_id": ID | {"description": "Target ID (shortest path)"},
                "direction": {"enum": ["in", "out"], "description": "out=callees/bases;in=callers/subclasses"},
                "kinds": {
                    "type": "array",
                    "items": {"enum": list(EDGE_TYPES)},
                    "minItems": 1,
                    "maxItems": 4,
                    "uniqueItems": True,
                },
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 3, "description": "1-3 hops"},
            },
            ("symbol_id",),
        ),
    ),
    "read_lines": (
        "Batch-read up to 8 source ranges; use cursor to continue truncated spans.",
        object_schema(
            {
                "ranges": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "description": "Batch ranges (max 8)",
                    "items": object_schema(
                        {
                            "path": PATH,
                            "start_line": LINE,
                            "end_line": LINE,
                            "cursor": PAGE_FIELDS["cursor"],
                        },
                        ("path", "start_line", "end_line"),
                    ),
                }
            },
            ("ranges",),
        ),
    ),
    "explore_behavior": (
        "Retrieve candidate definitions, 2-hop out + 1-hop in relations, cited snippets, and related_files from a behavior question.",
        object_schema(
            {
                "question": {"type": "string", "minLength": 1, "maxLength": 2400, "description": "Behavior question (only required)"},
                "keywords": {
                    "type": "array",
                    "maxItems": 8,
                    "items": {"type": "string", "minLength": 1, "maxLength": 160},
                    "description": "Optional keywords",
                },
                "symbol_ids": {"type": "array", "maxItems": 8, "items": ID, "description": "Optional (omit if unknown)"},
                "path": PATH | {"description": "Optional dir scope"},
            },
            ("question",),
        ),
    ),
}
JOURNAL = """
CREATE TABLE IF NOT EXISTS session (id TEXT PRIMARY KEY, binding TEXT);
CREATE TABLE IF NOT EXISTS event (seq INTEGER PRIMARY KEY, session TEXT, call_id TEXT, name TEXT,
    args TEXT, result TEXT, elapsed REAL, state TEXT, cache_key TEXT, UNIQUE(session,call_id));
CREATE INDEX IF NOT EXISTS event_cached ON event(session,cache_key,state,seq);
CREATE TABLE IF NOT EXISTS qa_evidence (seq INTEGER PRIMARY KEY, session TEXT NOT NULL,
    fragment_key TEXT NOT NULL, fragment TEXT NOT NULL, UNIQUE(session,fragment_key));
CREATE TABLE IF NOT EXISTS qa_turn (seq INTEGER PRIMARY KEY, session TEXT NOT NULL,
    id TEXT NOT NULL, question TEXT NOT NULL, result TEXT, UNIQUE(session,id));
CREATE TABLE IF NOT EXISTS qa_request (session TEXT NOT NULL, turn_id TEXT NOT NULL,
    id TEXT NOT NULL, stage TEXT NOT NULL, manifest TEXT NOT NULL, wire_sha256 TEXT NOT NULL,
    PRIMARY KEY(session,id));
CREATE TABLE IF NOT EXISTS qa_candidate (session TEXT NOT NULL, turn_id TEXT NOT NULL,
    kind TEXT NOT NULL, candidate TEXT NOT NULL, issues TEXT NOT NULL,
    PRIMARY KEY(session,turn_id,kind));
"""


PROMPT_PROFILES = ("v2", "legacy")

LEGACY_SCHEMAS = {
    "list_files": (
        "按目录、路径模式或语言列出文件路径。返回匹配路径、可读状态、图谱覆盖状态与续页位置。",
        object_schema(
            {
                "path": PATH,
                "pattern": PATH,
                "language": LANGUAGE,
                "depth": {"type": "integer", "minimum": 0, "maximum": 100},
                **PAGE_FIELDS,
            }
        ),
    ),
    "find_text": (
        "查找原样文本在可读文件中出现的位置。返回匹配行、字节列、覆盖范围和续页位置。",
        object_schema(
            {
                "text": {"type": "string", "minLength": 1, "maxLength": 1000},
                "path": PATH,
                "language": LANGUAGE,
                **PAGE_FIELDS,
            },
            ("text",),
        ),
    ),
    "find_definitions": (
        "按符号名查定义，按文件列定义，或用文件和行号定位包含该行的最内层声明。返回符号 ID 和定义位置。",
        object_schema(
            {
                "name": {"type": "string", "minLength": 1, "maxLength": 512},
                "path": PATH,
                "line": LINE,
                **PAGE_FIELDS,
            }
        ),
    ),
    "query_relations": (
        "从已知符号按方向和关系类型查静态关系，可指定最大深度或第二个符号 ID。返回关系端点、发生位置和覆盖。",
        object_schema(
            {
                "symbol_id": ID,
                "target_id": ID,
                "direction": {"enum": ["in", "out"]},
                "kinds": {
                    "type": "array",
                    "items": {"enum": list(EDGE_TYPES)},
                    "minItems": 1,
                    "maxItems": 4,
                    "uniqueItems": True,
                },
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 3},
            },
            ("symbol_id",),
        ),
    ),
    "read_lines": (
        "按文件路径与起止行号读取固定版本的原文，支持批量读取。用返回的游标继续读取截断范围。",
        object_schema(
            {
                "ranges": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": object_schema(
                        {
                            "path": PATH,
                            "start_line": LINE,
                            "end_line": LINE,
                            "cursor": PAGE_FIELDS["cursor"],
                        },
                        ("path", "start_line", "end_line"),
                    ),
                }
            },
            ("ranges",),
        ),
    ),
    "explore_behavior": (
        "行为的实现入口或关键链路尚不明确时，从问题找候选入口并返回关联定义、静态关系和原文。",
        object_schema(
            {
                "question": {"type": "string", "minLength": 1, "maxLength": 2400},
                "keywords": {
                    "type": "array",
                    "maxItems": 8,
                    "items": {"type": "string", "minLength": 1, "maxLength": 160},
                },
                "symbol_ids": {"type": "array", "maxItems": 8, "items": ID},
                "path": PATH,
            },
            ("question",),
        ),
    ),
}


def schemas_for(prompt_profile: str = "v2"):
    if prompt_profile not in PROMPT_PROFILES:
        raise ValueError(f"invalid_prompt_profile: {prompt_profile}")
    return LEGACY_SCHEMAS if prompt_profile == "legacy" else SCHEMAS


def registry_for(investigation, *, prompt_profile: str = "v2"):
    registry = ToolRegistry()

    def wrap(handler):
        def invoke(**arguments):
            try:
                result = handler(**arguments)
            except ValueError as error:
                raise ToolParameterError("Invalid investigation arguments") from error
            return investigation.describe() | result

        return invoke

    for name, (description, schema) in schemas_for(prompt_profile).items():
        registry.register(
            ToolSpec(
                name,
                description,
                schema,
                wrap(getattr(investigation, name)),
                binding={"protocol": CONTRACT_VERSION},
            )
        )
    return registry.seal()


class InvestigationSession:
    def __init__(self, root, investigation, session=None, *, prompt_profile: str = "v2"):
        session = session or uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session):
            raise ValueError("invalid_session_id")
        if prompt_profile not in PROMPT_PROFILES:
            raise ValueError(f"invalid_prompt_profile: {prompt_profile}")
        self.id = session
        self.prompt_profile = prompt_profile
        self.registry = registry_for(investigation, prompt_profile=prompt_profile)
        self.dispatcher = Dispatcher(investigation, registry=self.registry)
        self.investigation = investigation
        binding = digest(
            investigation.snapshot, investigation.index, self.registry.fingerprint
        )
        place = Path(root) / "sessions"
        place.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(place / "investigations.sqlite3", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(JOURNAL)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO session VALUES(?,?)", (session, binding)
            )
            present = self.db.execute(
                "SELECT binding FROM session WHERE id=?", (session,)
            ).fetchone()
        if present["binding"] != binding:
            self.close()
            raise ValueError("checkpoint_source_or_tool_contract_mismatch")

    def close(self):
        self.db.close()

    def call(self, name, arguments, call_id=None):
        identifier = call_id or uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", identifier):
            raise ValueError("invalid_call_id")
        call = ToolCall(name=name, arguments=arguments, call_id=identifier)
        arguments_json = json_text(arguments)
        started = monotonic()
        generation = (
            self.investigation.index if self.investigation.graph else "catalog",
            self.investigation.vector.status()
            if self.investigation.vector
            else "disabled",
            str(self.investigation.vector.path.name)
            if self.investigation.vector
            else "",
        )
        key = digest(name, arguments_json, self.registry.fingerprint, *generation)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.db.execute(
                "SELECT * FROM event WHERE session=? AND call_id=?",
                (self.id, identifier),
            ).fetchone()
            if previous and (
                previous["name"] != name or previous["args"] != arguments_json
            ):
                raise ValueError("call_identity_conflict")
            if previous and previous["state"] in {"settled", "reused"}:
                return json.loads(previous["result"])
            cached = self.db.execute(
                """SELECT result FROM event WHERE session=? AND cache_key=?
                AND state IN ('settled','reused') ORDER BY seq DESC LIMIT 1""",
                (self.id, key),
            ).fetchone()
            if cached:
                recovered = json.loads(cached["result"])
                if recovered["ok"] and not str(
                    recovered.get("result", {})
                    .get("retrieval", {})
                    .get("vector_state", "")
                ).startswith("failed"):
                    result = recovered | {"call_id": identifier}
                    self.save_call(
                        identifier, name, arguments_json, result, started, "reused", key
                    )
                    return result
            self.save_call(
                identifier, name, arguments_json, None, started, "inflight", key
            )
        try:
            result = self.dispatcher.execute(call).model_dump(mode="json")
        except KeyboardInterrupt:
            with self.db:
                self.save_call(
                    identifier, name, arguments_json, None, started, "cancelled", key
                )
            raise
        with self.db:
            self.save_call(
                identifier, name, arguments_json, result, started, "settled", key
            )
        return result

    def save_call(self, identifier, name, arguments, result, started, state, key):
        self.db.execute(
            """INSERT INTO event(session,call_id,name,args,result,elapsed,state,cache_key)
            VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(session,call_id) DO UPDATE SET result=excluded.result,
            elapsed=excluded.elapsed,state=excluded.state,cache_key=excluded.cache_key
            WHERE event.state NOT IN ('settled', 'reused')""",
            (
                self.id,
                identifier,
                name,
                arguments,
                json_text(result),
                monotonic() - started,
                state,
                key,
            ),
        )

    def history(self):
        rows = self.db.execute(
            """SELECT call_id,name,args,result,elapsed,state FROM event
                                WHERE session=? ORDER BY seq""",
            (self.id,),
        )
        return [
            dict(row)
            | {"args": json.loads(row["args"]), "result": json.loads(row["result"])}
            for row in rows
        ]
