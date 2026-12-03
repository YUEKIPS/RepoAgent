"""SQLite persistence for procedural memories, AveFact vectors, FTS5, and turn logs."""

import json
import sqlite3
from pathlib import Path

from repoagent.graph_v3.index import fts_expression, json_text, terms

from .models import (
    EntryScope,
    EntryStatus,
    MemoryEntry,
    TurnTrajectory,
    utc_now,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_entry (
    memory_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    repo_key TEXT,
    task_type TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    version INTEGER NOT NULL,
    source_model TEXT NOT NULL,
    payload TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    failures INTEGER NOT NULL DEFAULT 0,
    repairs INTEGER NOT NULL DEFAULT 0,
    avg_tool_calls REAL NOT NULL DEFAULT 0.0,
    avg_total_tokens REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_scope_status
    ON memory_entry(status, scope, repo_key);

CREATE TABLE IF NOT EXISTS memory_fact (
    memory_id TEXT NOT NULL,
    fact_idx INTEGER NOT NULL,
    fact_text TEXT NOT NULL,
    embedder_id TEXT,
    vector BLOB,
    PRIMARY KEY(memory_id, fact_idx)
);
CREATE INDEX IF NOT EXISTS idx_memory_fact_mem ON memory_fact(memory_id);

CREATE TABLE IF NOT EXISTS memory_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_fact_vec_map (
    vec_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    fact_idx INTEGER NOT NULL,
    UNIQUE(memory_id, fact_idx)
);
CREATE INDEX IF NOT EXISTS idx_memory_fact_vec_map_mem
    ON memory_fact_vec_map(memory_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    memory_id UNINDEXED,
    title,
    key_facts,
    script,
    anti_patterns,
    terms,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS memory_revision (
    rev_id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    action TEXT NOT NULL,
    turn_id TEXT,
    reason TEXT NOT NULL,
    before_json TEXT,
    after_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_revision_mem ON memory_revision(memory_id, rev_id);

CREATE TABLE IF NOT EXISTS memory_turn_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    repo_key TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    question TEXT NOT NULL,
    task_type TEXT NOT NULL,
    model_id TEXT NOT NULL,
    memory_mode TEXT NOT NULL,
    memory_scope TEXT NOT NULL,
    memory_top_k INTEGER NOT NULL,
    memory_prompt_bytes INTEGER NOT NULL,
    recalled_json TEXT NOT NULL,
    tool_calls INTEGER NOT NULL,
    model_requests INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cache_hit_input_tokens INTEGER NOT NULL,
    elapsed_seconds REAL NOT NULL,
    execution_status TEXT NOT NULL,
    answer_status TEXT,
    citation_validation TEXT NOT NULL,
    repair_rounds INTEGER NOT NULL,
    format_retries INTEGER NOT NULL,
    judge_json TEXT,
    trajectory_json TEXT NOT NULL,
    update_status TEXT NOT NULL DEFAULT 'pending',
    update_action TEXT,
    update_note TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(session_id, turn_id)
);
CREATE INDEX IF NOT EXISTS idx_turn_log_status ON memory_turn_log(update_status, log_id);
CREATE INDEX IF NOT EXISTS idx_turn_log_session ON memory_turn_log(session_id, log_id);
"""


def default_memory_db_path(root: Path) -> Path:
    return Path(root) / "memory" / "procedural_memory.sqlite3"


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.vec_enabled = False
        try:
            from repoagent.graph_v3.vector import enable_vectors

            enable_vectors(self.db)
            self.vec_enabled = True
        except Exception:
            self.vec_enabled = False

    def _get_meta(self, key: str) -> str | None:
        row = self.db.execute(
            "SELECT value FROM memory_meta WHERE key=?", (key,)
        ).fetchone()
        return str(row["value"]) if row is not None else None

    def _set_meta(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO memory_meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _vec_table_exists(self) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_fact_vec'"
        ).fetchone()
        return row is not None

    def _ensure_vec_table(self, embedder_id: str, dimension: int) -> bool:
        if not self.vec_enabled or not embedder_id or dimension <= 0:
            return False
        cur_embedder = self._get_meta("vec_embedder_id")
        cur_dim = self._get_meta("vec_dimension")
        if (
            self._vec_table_exists()
            and cur_embedder == embedder_id
            and cur_dim == str(dimension)
        ):
            return True
        self.db.execute("DROP TABLE IF EXISTS memory_fact_vec")
        self.db.execute("DELETE FROM memory_fact_vec_map")
        self.db.execute(
            f"CREATE VIRTUAL TABLE memory_fact_vec USING vec0("
            f"embedding float[{int(dimension)}] distance_metric=cosine)"
        )
        self._set_meta("vec_embedder_id", embedder_id)
        self._set_meta("vec_dimension", str(dimension))
        # Backfill all active facts matching this embedder and vector dimension.
        expected_bytes = int(dimension) * 4
        rows = self.db.execute(
            """
            SELECT f.memory_id, f.fact_idx, f.vector
            FROM memory_fact f
            JOIN memory_entry e ON e.memory_id = f.memory_id
            WHERE e.status = 'active' AND f.embedder_id = ? AND f.vector IS NOT NULL
            ORDER BY f.memory_id, f.fact_idx
            """,
            (embedder_id,),
        ).fetchall()
        for row in rows:
            vec = row["vector"]
            if isinstance(vec, (bytes, bytearray)) and len(vec) == expected_bytes:
                cur = self.db.execute(
                    "INSERT INTO memory_fact_vec_map(memory_id, fact_idx) VALUES(?, ?)",
                    (row["memory_id"], row["fact_idx"]),
                )
                self.db.execute(
                    "INSERT INTO memory_fact_vec(rowid, embedding) VALUES(?, ?)",
                    (cur.lastrowid, bytes(vec)),
                )
        return True

    def _delete_vec_rows(self, memory_id: str) -> None:
        if self.vec_enabled and self._vec_table_exists():
            rows = self.db.execute(
                "SELECT vec_rowid FROM memory_fact_vec_map WHERE memory_id=?",
                (memory_id,),
            ).fetchall()
            for row in rows:
                self.db.execute(
                    "DELETE FROM memory_fact_vec WHERE rowid=?", (row["vec_rowid"],)
                )
        self.db.execute(
            "DELETE FROM memory_fact_vec_map WHERE memory_id=?", (memory_id,)
        )

    def _sync_vec_rows(
        self,
        memory_id: str,
        embedder_id: str | None,
        vectors: list[tuple[int, bytes]],
        *,
        is_active: bool,
    ) -> None:
        if not self.vec_enabled:
            return
        self._delete_vec_rows(memory_id)
        if not is_active or not embedder_id or not vectors:
            return
        dim = len(vectors[0][1]) // 4
        if dim <= 0 or len(vectors[0][1]) % 4 != 0:
            return
        if not self._ensure_vec_table(embedder_id, dim):
            return
        expected_bytes = dim * 4
        for fact_idx, vec in vectors:
            if not isinstance(vec, (bytes, bytearray)) or len(vec) != expected_bytes:
                continue
            cur = self.db.execute(
                "INSERT OR REPLACE INTO memory_fact_vec_map(memory_id, fact_idx) VALUES(?, ?)",
                (memory_id, fact_idx),
            )
            self.db.execute(
                "INSERT INTO memory_fact_vec(rowid, embedding) VALUES(?, ?)",
                (cur.lastrowid, bytes(vec)),
            )

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _index_fts(self, entry: MemoryEntry):
        self.db.execute("DELETE FROM memory_fts WHERE memory_id=?", (entry.memory_id,))
        if entry.status != "active":
            return
        facts_text = " ".join(entry.key_facts)
        script_text = " ".join(entry.script)
        anti_text = " ".join(entry.anti_patterns)
        combined = " ".join([entry.title, facts_text, script_text, anti_text])
        token_terms = " ".join(terms(combined))
        self.db.execute(
            "INSERT INTO memory_fts(memory_id,title,key_facts,script,anti_patterns,terms) "
            "VALUES(?,?,?,?,?,?)",
            (entry.memory_id, entry.title, facts_text, script_text, anti_text, token_terms),
        )

    def save_entry(
        self,
        entry: MemoryEntry,
        *,
        fact_vectors: list[bytes] | None = None,
        embedder_id: str | None = None,
    ) -> MemoryEntry:
        payload = entry.model_dump_json()
        with self.db:
            self.db.execute(
                """
                INSERT INTO memory_entry(
                    memory_id,scope,repo_key,task_type,title,status,version,source_model,
                    payload,hits,successes,failures,repairs,avg_tool_calls,avg_total_tokens,
                    created_at,updated_at,last_used_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    scope=excluded.scope,
                    repo_key=excluded.repo_key,
                    task_type=excluded.task_type,
                    title=excluded.title,
                    status=excluded.status,
                    version=excluded.version,
                    source_model=excluded.source_model,
                    payload=excluded.payload,
                    hits=excluded.hits,
                    successes=excluded.successes,
                    failures=excluded.failures,
                    repairs=excluded.repairs,
                    avg_tool_calls=excluded.avg_tool_calls,
                    avg_total_tokens=excluded.avg_total_tokens,
                    updated_at=excluded.updated_at,
                    last_used_at=excluded.last_used_at
                """,
                (
                    entry.memory_id,
                    entry.scope,
                    entry.repo_key,
                    entry.task_type,
                    entry.title,
                    entry.status,
                    entry.version,
                    entry.source_model,
                    payload,
                    entry.stats.hits,
                    entry.stats.successes,
                    entry.stats.failures,
                    entry.stats.repairs,
                    entry.stats.avg_tool_calls,
                    entry.stats.avg_total_tokens,
                    entry.created_at,
                    entry.updated_at,
                    entry.stats.last_used_at,
                ),
            )
            self.db.execute(
                "DELETE FROM memory_fact WHERE memory_id=?", (entry.memory_id,)
            )
            indexed_vecs: list[tuple[int, bytes]] = []
            for idx, fact in enumerate(entry.key_facts):
                vec = (
                    fact_vectors[idx]
                    if fact_vectors is not None and idx < len(fact_vectors)
                    else None
                )
                self.db.execute(
                    "INSERT INTO memory_fact(memory_id,fact_idx,fact_text,embedder_id,vector) "
                    "VALUES(?,?,?,?,?)",
                    (entry.memory_id, idx, fact, embedder_id if vec else None, vec),
                )
                if vec is not None:
                    indexed_vecs.append((idx, vec))
            self._sync_vec_rows(
                entry.memory_id,
                embedder_id,
                indexed_vecs,
                is_active=(entry.status == "active"),
            )
            self._index_fts(entry)
        return entry

    def get_entry(self, memory_id: str) -> MemoryEntry | None:
        row = self.db.execute(
            "SELECT payload FROM memory_entry WHERE memory_id=?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return MemoryEntry.model_validate_json(row["payload"])

    def list_entries(
        self,
        *,
        scope: EntryScope | None = None,
        repo_key: str | None = None,
        status: EntryStatus | None = None,
        include_global_with_repo: bool = False,
    ) -> list[MemoryEntry]:
        clauses = []
        params: list[object] = []
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if include_global_with_repo:
            if repo_key:
                clauses.append("(scope='global' OR (scope='repo' AND repo_key=?))")
                params.append(repo_key)
            else:
                clauses.append("scope='global'")
        else:
            if scope is not None:
                clauses.append("scope=?")
                params.append(scope)
            if repo_key is not None:
                clauses.append("repo_key=?")
                params.append(repo_key)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self.db.execute(
            f"SELECT payload FROM memory_entry{where} ORDER BY updated_at DESC, memory_id",
            params,
        ).fetchall()
        return [MemoryEntry.model_validate_json(row["payload"]) for row in rows]

    def set_status(
        self,
        memory_id: str,
        status: EntryStatus,
        *,
        reason: str = "",
        turn_id: str | None = None,
    ) -> MemoryEntry | None:
        entry = self.get_entry(memory_id)
        if entry is None:
            return None
        before = entry.model_dump(mode="json")
        updated = entry.model_copy(update={"status": status, "updated_at": utc_now()})
        self.save_entry(updated)
        self.record_revision(
            memory_id=memory_id,
            version=updated.version,
            action=status,
            turn_id=turn_id,
            reason=reason or f"status_changed_to_{status}",
            before=before,
            after=updated.model_dump(mode="json"),
        )
        return updated

    def delete_entry(self, memory_id: str, *, reason: str = "manual_delete") -> bool:
        entry = self.get_entry(memory_id)
        if entry is None:
            return False
        before = entry.model_dump(mode="json")
        with self.db:
            self.db.execute("DELETE FROM memory_entry WHERE memory_id=?", (memory_id,))
            self.db.execute("DELETE FROM memory_fact WHERE memory_id=?", (memory_id,))
            self._delete_vec_rows(memory_id)
            self.db.execute("DELETE FROM memory_fts WHERE memory_id=?", (memory_id,))
        self.record_revision(
            memory_id=memory_id,
            version=entry.version,
            action="delete",
            turn_id=None,
            reason=reason,
            before=before,
            after=None,
        )
        return True

    def record_revision(
        self,
        *,
        memory_id: str,
        version: int,
        action: str,
        turn_id: str | None,
        reason: str,
        before: dict | None,
        after: dict | None,
    ):
        with self.db:
            self.db.execute(
                """
                INSERT INTO memory_revision(
                    memory_id,version,action,turn_id,reason,before_json,after_json,created_at
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                (
                    memory_id,
                    version,
                    action,
                    turn_id,
                    reason,
                    json_text(before) if before is not None else None,
                    json_text(after) if after is not None else None,
                    utc_now(),
                ),
            )

    def get_revisions(self, memory_id: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM memory_revision WHERE memory_id=? ORDER BY rev_id",
            (memory_id,),
        ).fetchall()
        return [
            {
                "rev_id": row["rev_id"],
                "memory_id": row["memory_id"],
                "version": row["version"],
                "action": row["action"],
                "turn_id": row["turn_id"],
                "reason": row["reason"],
                "before": json.loads(row["before_json"]) if row["before_json"] else None,
                "after": json.loads(row["after_json"]) if row["after_json"] else None,
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_fact_vectors(
        self, memory_ids: list[str], embedder_id: str
    ) -> dict[str, list[tuple[int, str, bytes | None]]]:
        if not memory_ids:
            return {}
        slots = ",".join("?" for _ in memory_ids)
        rows = self.db.execute(
            f"""
            SELECT memory_id, fact_idx, fact_text, embedder_id, vector
            FROM memory_fact
            WHERE memory_id IN ({slots})
            ORDER BY memory_id, fact_idx
            """,
            memory_ids,
        ).fetchall()
        grouped: dict[str, list[tuple[int, str, bytes | None]]] = {}
        for row in rows:
            vec = row["vector"] if row["embedder_id"] == embedder_id else None
            grouped.setdefault(row["memory_id"], []).append(
                (row["fact_idx"], row["fact_text"], vec)
            )
        return grouped

    def update_fact_vectors(
        self, memory_id: str, embedder_id: str, vectors: list[tuple[int, bytes]]
    ):
        with self.db:
            for fact_idx, vec in vectors:
                self.db.execute(
                    """
                    UPDATE memory_fact SET embedder_id=?, vector=?
                    WHERE memory_id=? AND fact_idx=?
                    """,
                    (embedder_id, vec, memory_id, fact_idx),
                )
            status_row = self.db.execute(
                "SELECT status FROM memory_entry WHERE memory_id=?", (memory_id,)
            ).fetchone()
            is_active = bool(status_row is not None and status_row["status"] == "active")
            all_rows = self.db.execute(
                """
                SELECT fact_idx, vector FROM memory_fact
                WHERE memory_id=? AND embedder_id=? AND vector IS NOT NULL
                ORDER BY fact_idx
                """,
                (memory_id, embedder_id),
            ).fetchall()
            self._sync_vec_rows(
                memory_id,
                embedder_id,
                [(int(r["fact_idx"]), bytes(r["vector"])) for r in all_rows],
                is_active=is_active,
            )

    def vec_search_facts(
        self,
        query_vecs: list[bytes],
        *,
        embedder_id: str,
        candidate_ids: set[str] | None = None,
        per_query_k: int = 48,
    ) -> dict[str, float] | None:
        """Query sqlite-vec vec0 cosine index and aggregate per-entry AveFact similarity."""
        if not self.vec_enabled or not query_vecs or not embedder_id:
            return None
        dim = len(query_vecs[0]) // 4
        if dim <= 0 or len(query_vecs[0]) % 4 != 0:
            return None
        with self.db:
            if not self._ensure_vec_table(embedder_id, dim):
                return None
        count_row = self.db.execute(
            "SELECT COUNT(*) AS cnt FROM memory_fact_vec_map"
        ).fetchone()
        total_indexed = int(count_row["cnt"]) if count_row is not None else 0
        if total_indexed == 0:
            return {}
        k = max(1, min(int(per_query_k), total_indexed))
        per_query_best: list[dict[str, float]] = []
        seen_ids: set[str] = set()
        for qvec in query_vecs:
            rows = self.db.execute(
                """
                SELECT m.memory_id, v.distance
                FROM memory_fact_vec v
                JOIN memory_fact_vec_map m ON m.vec_rowid = v.rowid
                WHERE v.embedding MATCH ? AND k = ?
                """,
                (qvec, k),
            ).fetchall()
            best_for_q: dict[str, float] = {}
            for row in rows:
                mid = str(row["memory_id"])
                if candidate_ids is not None and mid not in candidate_ids:
                    continue
                sim = max(0.0, min(1.0, 1.0 - float(row["distance"])))
                prev = best_for_q.get(mid)
                if prev is None or sim > prev:
                    best_for_q[mid] = sim
                seen_ids.add(mid)
            per_query_best.append(best_for_q)
        return {
            mid: sum(bucket.get(mid, 0.0) for bucket in per_query_best) / len(query_vecs)
            for mid in seen_ids
        }

    def fts_search(self, query: str, *, limit: int = 32) -> dict[str, float]:
        expression = fts_expression(query)
        if not expression:
            return {}
        rows = self.db.execute(
            """
            SELECT memory_id, title, key_facts, script, anti_patterns, terms,
                   bm25(memory_fts, 0.0, 2.0, 4.0, 1.5, 1.0, 1.5) AS rank
            FROM memory_fts
            WHERE memory_fts MATCH ?
            ORDER BY rank, memory_id
            LIMIT ?
            """,
            (expression, limit),
        ).fetchall()
        if not rows:
            return {}
        query_tokens = [
            token.strip('"').lower()
            for token in expression.split(" OR ")
            if token.strip('"')
        ]
        scores = {}
        for idx, row in enumerate(rows):
            raw = float(row["rank"])
            bm25_norm = (-raw) / (1.0 + (-raw)) if raw < 0 else 0.0
            haystack = " ".join(
                str(row[col] or "")
                for col in ("title", "key_facts", "script", "anti_patterns", "terms")
            ).lower()
            coverage = (
                sum(1 for tok in query_tokens if tok in haystack) / len(query_tokens)
                if query_tokens
                else 0.5
            )
            rank_decay = 1.0 / (1.0 + 0.1 * idx)
            # Blend with lexical coverage floor because SQLite FTS5 clamps IDF to 1e-6 on tiny cold-start corpora.
            coverage_floor = min(0.95, (0.2 + 0.75 * coverage) * rank_decay)
            scores[row["memory_id"]] = round(max(bm25_norm, coverage_floor), 4)
        return scores

    def log_turn(
        self,
        trajectory: TurnTrajectory,
        *,
        update_status: str = "pending",
        update_action: str | None = None,
        update_note: str | None = None,
    ) -> int:
        now = utc_now()
        with self.db:
            cursor = self.db.execute(
                """
                INSERT INTO memory_turn_log(
                    session_id,turn_id,repo_key,snapshot_id,commit_sha,question,task_type,
                    model_id,memory_mode,memory_scope,memory_top_k,memory_prompt_bytes,
                    recalled_json,tool_calls,model_requests,input_tokens,output_tokens,
                    cache_hit_input_tokens,elapsed_seconds,execution_status,answer_status,
                    citation_validation,repair_rounds,format_retries,judge_json,
                    trajectory_json,update_status,update_action,update_note,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(session_id, turn_id) DO UPDATE SET
                    judge_json=excluded.judge_json,
                    trajectory_json=excluded.trajectory_json,
                    update_status=excluded.update_status,
                    update_action=excluded.update_action,
                    update_note=excluded.update_note,
                    updated_at=excluded.updated_at
                """,
                (
                    trajectory.session_id,
                    trajectory.turn_id,
                    trajectory.repo_key,
                    trajectory.snapshot_id,
                    trajectory.commit,
                    trajectory.question,
                    trajectory.task_type,
                    trajectory.model_id,
                    trajectory.memory_mode,
                    trajectory.memory_scope,
                    trajectory.memory_top_k,
                    trajectory.memory_prompt_bytes,
                    json_text(trajectory.recalled_memories),
                    trajectory.tool_calls,
                    trajectory.model_requests,
                    trajectory.input_tokens,
                    trajectory.output_tokens,
                    trajectory.cache_hit_input_tokens,
                    trajectory.elapsed_seconds,
                    trajectory.execution_status,
                    trajectory.answer_status,
                    trajectory.citation_validation,
                    trajectory.repair_rounds,
                    trajectory.format_retries,
                    trajectory.judge.model_dump_json() if trajectory.judge else None,
                    trajectory.model_dump_json(),
                    update_status,
                    update_action,
                    update_note,
                    now,
                    now,
                ),
            )
            return int(cursor.lastrowid or 0)

    def mark_turn_updated(
        self,
        session_id: str,
        turn_id: str,
        *,
        update_status: str,
        update_action: str | None = None,
        update_note: str | None = None,
        trajectory: TurnTrajectory | None = None,
    ):
        now = utc_now()
        with self.db:
            if trajectory is not None:
                self.db.execute(
                    """
                    UPDATE memory_turn_log
                    SET judge_json=?, trajectory_json=?, update_status=?, update_action=?,
                        update_note=?, updated_at=?
                    WHERE session_id=? AND turn_id=?
                    """,
                    (
                        trajectory.judge.model_dump_json() if trajectory.judge else None,
                        trajectory.model_dump_json(),
                        update_status,
                        update_action,
                        update_note,
                        now,
                        session_id,
                        turn_id,
                    ),
                )
            else:
                self.db.execute(
                    """
                    UPDATE memory_turn_log
                    SET update_status=?, update_action=?, update_note=?, updated_at=?
                    WHERE session_id=? AND turn_id=?
                    """,
                    (update_status, update_action, update_note, now, session_id, turn_id),
                )

    def list_turn_logs(
        self,
        *,
        session_id: str | None = None,
        turn_id: str | None = None,
        update_status: str | None = None,
        repo_key: str | None = None,
    ) -> list[dict]:
        clauses = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id)
        if turn_id is not None:
            clauses.append("turn_id=?")
            params.append(turn_id)
        if update_status is not None:
            clauses.append("update_status=?")
            params.append(update_status)
        if repo_key is not None:
            clauses.append("repo_key=?")
            params.append(repo_key)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self.db.execute(
            f"SELECT * FROM memory_turn_log{where} ORDER BY log_id", params
        ).fetchall()
        return [dict(row) for row in rows]

    def export_entries(
        self,
        *,
        scope: EntryScope | None = None,
        repo_key: str | None = None,
        status: EntryStatus | None = "active",
    ) -> dict:
        entries = self.list_entries(scope=scope, repo_key=repo_key, status=status)
        return {
            "format": "repoagent-memp-v1",
            "exported_at": utc_now(),
            "count": len(entries),
            "entries": [entry.model_dump(mode="json") for entry in entries],
        }

    def import_entries(self, payload: dict, *, overwrite: bool = False) -> dict:
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("invalid_memory_export_payload")
        imported = skipped = updated = 0
        for item in raw_entries:
            entry = MemoryEntry.model_validate(item)
            existing = self.get_entry(entry.memory_id)
            if existing is not None and not overwrite:
                skipped += 1
                continue
            self.save_entry(entry)
            self.record_revision(
                memory_id=entry.memory_id,
                version=entry.version,
                action="import_overwrite" if existing else "import",
                turn_id=None,
                reason="cli_import",
                before=existing.model_dump(mode="json") if existing else None,
                after=entry.model_dump(mode="json"),
            )
            if existing:
                updated += 1
            else:
                imported += 1
        return {"imported": imported, "updated": updated, "skipped": skipped}

    def aggregate_stats(
        self,
        *,
        session_id: str | None = None,
        repo_key: str | None = None,
    ) -> dict:
        rows = self.list_turn_logs(session_id=session_id, repo_key=repo_key)
        entries = self.list_entries()
        by_group: dict[tuple[str, str, str, int], list[dict]] = {}
        for row in rows:
            key = (
                row["memory_mode"],
                row["memory_scope"],
                row["task_type"],
                int(row["memory_top_k"]),
            )
            by_group.setdefault(key, []).append(row)

        def summarize(items: list[dict]) -> dict:
            total = len(items)
            if not total:
                return {"turns": 0}
            succeeded = sum(1 for r in items if r["execution_status"] == "SUCCEEDED")
            complete = sum(
                1
                for r in items
                if r["execution_status"] == "SUCCEEDED"
                and r["citation_validation"] == "complete"
            )
            repaired = sum(1 for r in items if int(r["repair_rounds"]) > 0)
            avg_tools = sum(int(r["tool_calls"]) for r in items) / total
            avg_requests = sum(int(r["model_requests"]) for r in items) / total
            avg_in = sum(int(r["input_tokens"]) for r in items) / total
            avg_out = sum(int(r["output_tokens"]) for r in items) / total
            total_in = sum(int(r["input_tokens"]) for r in items)
            total_cache = sum(int(r["cache_hit_input_tokens"]) for r in items)
            avg_prompt_bytes = sum(int(r["memory_prompt_bytes"]) for r in items) / total
            avg_elapsed = sum(float(r["elapsed_seconds"]) for r in items) / total
            judges = [json.loads(r["judge_json"]) for r in items if r["judge_json"]]
            judge_summary = None
            if judges:
                judge_summary = {
                    "count": len(judges),
                    "avg_completeness": round(
                        sum(j["completeness"] for j in judges) / len(judges), 3
                    ),
                    "avg_groundedness": round(
                        sum(j["groundedness"] for j in judges) / len(judges), 3
                    ),
                    "avg_efficiency": round(
                        sum(j["efficiency"] for j in judges) / len(judges), 3
                    ),
                    "pass_rate": round(
                        sum(1 for j in judges if j["verdict"] == "pass") / len(judges), 3
                    ),
                }
            return {
                "turns": total,
                "success_rate": round(succeeded / total, 4),
                "complete_citation_rate": round(complete / total, 4),
                "repair_rate": round(repaired / total, 4),
                "avg_tool_calls": round(avg_tools, 3),
                "avg_model_requests": round(avg_requests, 3),
                "avg_input_tokens": round(avg_in, 1),
                "avg_output_tokens": round(avg_out, 1),
                "avg_total_tokens": round(avg_in + avg_out, 1),
                "cache_hit_ratio": round(total_cache / total_in, 4) if total_in else 0.0,
                "avg_memory_prompt_bytes": round(avg_prompt_bytes, 1),
                "avg_elapsed_seconds": round(avg_elapsed, 3),
                "judge": judge_summary,
            }

        groups = [
            {
                "memory_mode": mode,
                "memory_scope": scope,
                "task_type": task_type,
                "memory_top_k": top_k,
                **summarize(items),
            }
            for (mode, scope, task_type, top_k), items in sorted(by_group.items())
        ]
        by_mode: dict[str, list[dict]] = {}
        for row in rows:
            by_mode.setdefault(row["memory_mode"], []).append(row)
        mode_summary = {
            mode: summarize(items) for mode, items in sorted(by_mode.items())
        }
        status_counts: dict[str, int] = {}
        scope_counts: dict[str, int] = {}
        for entry in entries:
            status_counts[entry.status] = status_counts.get(entry.status, 0) + 1
            scope_counts[entry.scope] = scope_counts.get(entry.scope, 0) + 1
        return {
            "memory_bank": {
                "total": len(entries),
                "by_status": status_counts,
                "by_scope": scope_counts,
            },
            "overall": summarize(rows),
            "by_mode": mode_summary,
            "by_group": groups,
        }
