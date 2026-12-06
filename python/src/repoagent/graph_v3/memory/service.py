"""Unified procedural memory service facade for graph_v3 answers and CLI."""

import json
import re
import sqlite3
from pathlib import Path

from .builder import MemoryBuilder
from .desensitize import infer_task_type, normalize_repo_key
from .llm import MemoryLLM
from .models import (
    EntryScope,
    EntryStatus,
    MemoryConfig,
    MemoryScope,
    ToolStepSummary,
    TurnTrajectory,
    UpdateMode,
)
from .retrieve import MemoryRetriever, pack_prompt_entries
from .store import MemoryStore, default_memory_db_path
from .updater import MemoryUpdater


def extract_tool_step_summary(observation) -> ToolStepSummary:
    call = observation.call
    outcome = observation.outcome
    result = outcome.result if isinstance(outcome.result, dict) else {}
    evidence_ids = _collect_evidence_ids(result)
    output_paths = _collect_output_paths(call.name, result)
    output_symbol_ids = _collect_output_symbol_ids(result)
    read_spans = _collect_read_spans(call.name, result)
    hit_count = _infer_hit_count(call.name, result)
    truncated = bool(result.get("truncated", False))
    return ToolStepSummary(
        call_id=call.call_id,
        name=call.name,
        arguments=dict(call.arguments or {}),
        ok=outcome.ok,
        error_code=outcome.error.code if outcome.error else None,
        evidence_ids=evidence_ids,
        output_paths=output_paths,
        output_symbol_ids=output_symbol_ids,
        read_spans=read_spans,
        hit_count=hit_count,
        truncated=truncated,
    )


def _collect_evidence_ids(value) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "evidence_ids" and isinstance(item, list):
                for identifier in item:
                    if isinstance(identifier, str) and identifier not in found:
                        found.append(identifier)
            else:
                for identifier in _collect_evidence_ids(item):
                    if identifier not in found:
                        found.append(identifier)
    elif isinstance(value, list):
        for item in value:
            for identifier in _collect_evidence_ids(item):
                if identifier not in found:
                    found.append(identifier)
    return found


def _collect_output_paths(tool_name: str, result: dict, *, limit: int = 64) -> list[str]:
    found: list[str] = []

    def add(value):
        if isinstance(value, str) and value and value not in found and len(found) < limit:
            found.append(value)

    for bucket_key in ("items", "files", "matches", "definitions", "relations", "windows", "anchors", "candidates"):
        bucket = result.get(bucket_key)
        if isinstance(bucket, list):
            for item in bucket:
                if isinstance(item, dict):
                    add(item.get("path"))
    return found


def _collect_output_symbol_ids(result: dict, *, limit: int = 64) -> list[str]:
    found: list[str] = []

    def add(value):
        if isinstance(value, str) and value and value not in found and len(found) < limit:
            found.append(value)

    for bucket_key in ("items", "definitions", "anchors", "candidates"):
        bucket = result.get(bucket_key)
        if isinstance(bucket, list):
            for item in bucket:
                if isinstance(item, dict):
                    add(item.get("symbol_id"))
    relations = result.get("relations")
    if isinstance(relations, list):
        for rel in relations:
            if isinstance(rel, dict):
                add(rel.get("source"))
                add(rel.get("target"))
    return found


def _collect_read_spans(tool_name: str, result: dict, *, limit: int = 32) -> list[dict]:
    spans: list[dict] = []

    def add(path, sl, el):
        if len(spans) >= limit or not isinstance(path, str) or not path:
            return
        if sl is None or el is None:
            return
        try:
            s_i, e_i = int(sl), int(el)
        except (TypeError, ValueError):
            return
        if s_i > 0 and e_i > 0:
            spans.append({"path": path, "start_line": min(s_i, e_i), "end_line": max(s_i, e_i)})

    if tool_name == "read_lines":
        for item in result.get("items") or []:
            if isinstance(item, dict):
                add(item.get("path"), item.get("start_line"), item.get("end_line"))
    elif tool_name == "find_definitions":
        for item in result.get("items") or []:
            if not isinstance(item, dict):
                continue
            src = item.get("source")
            if isinstance(src, dict) and src.get("status") == "matched":
                add(item.get("path"), src.get("start_line"), src.get("end_line"))
    elif tool_name == "explore_behavior":
        for win in result.get("windows") or []:
            if not isinstance(win, dict):
                continue
            if win.get("start_line") is not None and win.get("end_line") is not None:
                add(win.get("path"), win.get("start_line"), win.get("end_line"))
            else:
                line_nums = [
                    int(row["line"])
                    for row in (win.get("lines") or [])
                    if isinstance(row, dict) and row.get("line") is not None
                ]
                if line_nums:
                    add(win.get("path"), min(line_nums), max(line_nums))
    return spans


def _infer_hit_count(tool_name: str, result: dict) -> int | None:
    if not result:
        return None
    if tool_name in {"list_files", "find_text", "find_definitions", "read_lines"}:
        for key in ("items", "files", "matches", "definitions"):
            if isinstance(result.get(key), list):
                return len(result[key])
    if tool_name == "query_relations" and isinstance(result.get("relations"), list):
        return len(result["relations"])
    if tool_name == "explore_behavior":
        if result.get("status") == "no_match":
            return 0
        return (
            len(result.get("windows") or [])
            + len(result.get("definitions") or [])
            + len(result.get("anchors") or [])
        )
    return None


class ProceduralMemoryService:
    def __init__(
        self,
        db_path: Path,
        *,
        config: MemoryConfig | None = None,
        embedder=None,
        llm: MemoryLLM | None = None,
    ):
        self.db_path = Path(db_path)
        self.config = config or MemoryConfig()
        self.store = MemoryStore(self.db_path)
        self.embedder = embedder
        self.llm = llm
        self.retriever = MemoryRetriever(self.store, embedder=embedder)
        self.builder = MemoryBuilder(self.store, embedder=embedder, llm=llm)
        self.updater = MemoryUpdater(self.store, embedder=embedder, llm=llm)

    @classmethod
    def for_data_root(
        cls,
        root: Path,
        *,
        db_path: Path | None = None,
        config: MemoryConfig | None = None,
        embedder=None,
        llm: MemoryLLM | None = None,
    ) -> "ProceduralMemoryService":
        return cls(
            db_path or default_memory_db_path(root),
            config=config,
            embedder=embedder,
            llm=llm,
        )

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def retrieve_for_turn(
        self, question: str, *, repository: str
    ) -> tuple[list[dict], dict]:
        repo_key = normalize_repo_key(repository)
        recalled, meta = self.retriever.retrieve(
            question,
            repo_key=repo_key,
            config=self.config,
            llm=self.llm,
        )
        prompt_entries, prompt_bytes = pack_prompt_entries(
            recalled,
            mode=self.config.mode,
            max_prompt_bytes=self.config.max_prompt_bytes,
        )
        injected_ids = {item["memory_id"] for item in prompt_entries}
        recalled_records = [
            {
                "memory_id": item.entry.memory_id,
                "scope": item.entry.scope,
                "version": item.entry.version,
                "score": item.score,
                "avefact_score": item.avefact_score,
                "bm25_score": item.bm25_score,
                "rank": item.rank,
                "title": item.entry.title,
            }
            for item in recalled
            if item.entry.memory_id in injected_ids
        ]
        return prompt_entries, {
            "repo_key": repo_key,
            "mode": self.config.mode,
            "scope": self.config.scope,
            "top_k": self.config.top_k,
            "backend": meta["backend"],
            "factors": meta["factors"],
            "task_type": meta["task_type"],
            "candidates": meta["candidates"],
            "recalled": recalled_records,
            "prompt_bytes": prompt_bytes,
        }

    def finish_turn(self, trajectory: TurnTrajectory) -> dict:
        """Persist turn telemetry and optionally run online update (error-isolated)."""
        if self.config.update == "off":
            self.store.log_turn(trajectory, update_status="pending")
            return {
                "update_mode": "off",
                "update_status": "pending",
                "actions": [],
                "pruned": [],
            }
        self.store.log_turn(trajectory, update_status="pending")
        try:
            outcome = self.updater.process_trajectory(trajectory, config=self.config)
            action_label = ",".join(
                str(item.get("action", "none")) for item in outcome["actions"]
            ) or "none"
            self.store.mark_turn_updated(
                trajectory.session_id,
                trajectory.turn_id,
                update_status="processed",
                update_action=action_label,
                update_note="; ".join(outcome.get("reasons") or []),
                trajectory=trajectory,
            )
            return {
                "update_mode": self.config.update,
                "update_status": "processed",
                **outcome,
            }
        except Exception as error:
            note = f"online_update_error:{type(error).__name__}"
            self.store.mark_turn_updated(
                trajectory.session_id,
                trajectory.turn_id,
                update_status="failed",
                update_action="error",
                update_note=note,
            )
            return {
                "update_mode": self.config.update,
                "update_status": "failed",
                "error": note,
                "actions": [],
                "pruned": [],
            }

    def sync_turns(
        self,
        *,
        session_id: str | None = None,
        turn_id: str | None = None,
        update_mode: UpdateMode = "adjustment",
        scope: MemoryScope | None = None,
        use_judge: bool | None = None,
        dry_run: bool = False,
        allow_unanswerable: bool = False,
        include_processed: bool = False,
    ) -> dict:
        rows = self.store.list_turn_logs(
            session_id=session_id,
            turn_id=turn_id,
            update_status=None if include_processed else "pending",
        )
        run_config = self.config.model_copy(
            update={
                "update": update_mode,
                "scope": scope or self.config.scope,
                "use_judge": self.config.use_judge if use_judge is None else use_judge,
            }
        )
        processed = []
        for row in rows:
            trajectory = TurnTrajectory.model_validate_json(row["trajectory_json"])
            outcome = self.updater.process_trajectory(
                trajectory,
                config=run_config,
                dry_run=dry_run,
                allow_unanswerable_build=allow_unanswerable,
            )
            if not dry_run:
                action_label = ",".join(
                    str(item.get("action", "none")) for item in outcome["actions"]
                ) or "none"
                self.store.mark_turn_updated(
                    trajectory.session_id,
                    trajectory.turn_id,
                    update_status="processed",
                    update_action=action_label,
                    update_note="; ".join(outcome.get("reasons") or []),
                    trajectory=trajectory,
                )
            processed.append(
                {
                    "session_id": trajectory.session_id,
                    "turn_id": trajectory.turn_id,
                    "question": trajectory.question,
                    **outcome,
                }
            )
        return {
            "dry_run": dry_run,
            "update_mode": update_mode,
            "scope": run_config.scope,
            "use_judge": run_config.use_judge,
            "processed_count": len(processed),
            "results": processed,
        }

    def backfill_session_turns(
        self,
        session,
        *,
        turn_id: str | None = None,
    ) -> int:
        """Import historical qa_turn records from an active InvestigationSession."""
        repo_key = normalize_repo_key(session.investigation.source["repository"])
        identity = session.investigation.describe()
        return self._backfill_from_connection(
            session.db,
            session_id=session.id,
            turn_id=turn_id,
            default_repo_key=repo_key,
            default_snapshot_id=identity["snapshot_id"],
            default_commit=identity["commit"],
        )

    def backfill_readonly_db(
        self,
        db_path: Path,
        *,
        session_id: str | None = None,
        turn_id: str | None = None,
        repo_key: str | None = None,
    ) -> int:
        """Read-only backfill directly from any original graph_v3 investigations.sqlite3."""
        resolved = Path(db_path).resolve()
        con = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return self._backfill_from_connection(
                con,
                session_id=session_id,
                turn_id=turn_id,
                default_repo_key=normalize_repo_key(repo_key) if repo_key else None,
            )
        finally:
            con.close()

    def _backfill_from_connection(
        self,
        con,
        *,
        session_id: str | None = None,
        turn_id: str | None = None,
        default_repo_key: str | None = None,
        default_snapshot_id: str = "unknown",
        default_commit: str = "unknown",
    ) -> int:
        clauses = ["result IS NOT NULL"]
        params: list[object] = []
        if session_id is not None:
            clauses.append("session=?")
            params.append(session_id)
        if turn_id is not None:
            clauses.append("id=?")
            params.append(turn_id)
        where = " AND ".join(clauses)
        rows = con.execute(
            f"SELECT session, id, question, result FROM qa_turn WHERE {where} ORDER BY seq",
            params,
        ).fetchall()

        imported = 0
        for row in rows:
            sid = row["session"]
            tid = row["id"]
            existing = {
                item["turn_id"]
                for item in self.store.list_turn_logs(session_id=sid, turn_id=tid)
            }
            if tid in existing:
                continue
            result = json.loads(row["result"])
            usage = result.get("usage") or {}
            candidates = con.execute(
                "SELECT kind, issues FROM qa_candidate WHERE session=? AND turn_id=? ORDER BY rowid",
                (sid, tid),
            ).fetchall()
            initial_issues = {}
            repair_rounds = 0
            for cand in candidates:
                if cand["kind"] == "initial":
                    initial_issues = json.loads(cand["issues"])
                elif cand["kind"] == "repair":
                    repair_rounds += 1
            citations = [
                c for c in (result.get("citations") or []) if isinstance(c, dict)
            ]
            cited_ids = [c["evidence_id"] for c in citations if c.get("evidence_id")]
            cited_snippets = _load_cited_snippets(con, sid, citations)
            repo_from_q = _extract_repo_from_question(row["question"])
            resolved_repo_key = (
                normalize_repo_key(repo_from_q)
                if repo_from_q
                else (default_repo_key or "unknown")
            )
            cache_hits = sum(
                int(call.get("cache_hit_input_tokens") or 0)
                for call in (usage.get("service_calls") or [])
                if isinstance(call, dict)
            )
            steps = _backfill_steps_from_events(con, sid, citations=citations)
            trajectory = TurnTrajectory(
                session_id=sid,
                turn_id=tid,
                repo_key=resolved_repo_key,
                snapshot_id=result.get("snapshot_id", default_snapshot_id),
                commit=result.get("commit", default_commit),
                question=row["question"],
                model_id=usage.get("model_id", "unknown"),
                memory_mode="off",
                memory_scope=self.config.scope,
                memory_top_k=0,
                steps=steps,
                execution_status=result.get("execution_status", "FAILED"),
                error=result.get("error"),
                answer_status=result.get("answer_status"),
                citation_validation=result.get("citation_validation", "none"),
                answer_text=result.get("answer", ""),
                cited_evidence_ids=cited_ids,
                cited_snippets=cited_snippets,
                limitations=result.get("limitations") or [],
                repair_rounds=repair_rounds,
                initial_issues=initial_issues,
                tool_calls=int(result.get("tool_calls", len(steps))),
                model_requests=int(usage.get("model_requests", 0)),
                input_tokens=int(usage.get("reported_input_tokens", 0)),
                output_tokens=int(usage.get("reported_output_tokens", 0)),
                cache_hit_input_tokens=cache_hits,
                task_type=infer_task_type(row["question"]),
            )
            self.store.log_turn(trajectory, update_status="pending")
            imported += 1
        return imported

    def inspect_entry(self, memory_id: str) -> dict | None:
        entry = self.store.get_entry(memory_id)
        if entry is None:
            return None
        return {
            "entry": entry.model_dump(mode="json"),
            "revisions": self.store.get_revisions(memory_id),
        }

    def list_entries(
        self,
        *,
        scope: EntryScope | None = None,
        repo_key: str | None = None,
        status: EntryStatus | None = None,
    ) -> list[dict]:
        return [
            entry.model_dump(mode="json")
            for entry in self.store.list_entries(
                scope=scope, repo_key=repo_key, status=status
            )
        ]


_REPO_HEADER_RE = re.compile(r"^Repository:\s*([^\r\n]+)", re.MULTILINE)


def _extract_repo_from_question(question: str) -> str | None:
    match = _REPO_HEADER_RE.search(question or "")
    return match.group(1).strip() if match else None


def _load_cited_snippets(con, session_id: str, citations: list[dict]) -> list[dict]:
    if not citations:
        return []
    wanted = {c["evidence_id"]: c for c in citations if c.get("evidence_id")}
    rows = con.execute(
        "SELECT seq, fragment FROM qa_evidence WHERE session=? ORDER BY seq",
        (session_id,),
    ).fetchall()
    snippets: list[dict] = []
    seen = set()
    for row in rows:
        eid = f"E{row['seq']}"
        if eid not in wanted or eid in seen:
            continue
        seen.add(eid)
        frag = json.loads(row["fragment"])
        snippets.append(
            {
                "evidence_id": eid,
                "path": frag.get("path"),
                "start_line": frag.get("start_line"),
                "end_line": frag.get("end_line"),
                "text": str(frag.get("text", ""))[:1200],
            }
        )
    return snippets


def _match_citations_to_step(tool_name: str, args: dict, inner: dict, citations: list[dict]) -> list[str]:
    if not citations or tool_name not in {"read_lines", "explore_behavior", "find_definitions"}:
        return []
    ranges: list[tuple[str, int, int]] = []
    if tool_name == "read_lines":
        for item in inner.get("items") or []:
            if isinstance(item, dict) and item.get("path"):
                ranges.append(
                    (
                        str(item["path"]),
                        int(item.get("start_line") or 1),
                        int(item.get("end_line") or 10**9),
                    )
                )
        for item in args.get("ranges") or []:
            if isinstance(item, dict) and item.get("path"):
                ranges.append(
                    (
                        str(item["path"]),
                        int(item.get("start_line") or 1),
                        int(item.get("end_line") or 10**9),
                    )
                )
    elif tool_name == "find_definitions":
        for item in inner.get("items") or []:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            src = item.get("source")
            if isinstance(src, dict) and src.get("status") == "matched":
                ranges.append(
                    (
                        str(item["path"]),
                        int(src.get("start_line") or 1),
                        int(src.get("end_line") or 10**9),
                    )
                )
    elif tool_name == "explore_behavior":
        for win in inner.get("windows") or []:
            if not isinstance(win, dict) or not win.get("path"):
                continue
            line_nums = [
                int(row["line"])
                for row in (win.get("lines") or [])
                if isinstance(row, dict) and row.get("line") is not None
            ]
            if line_nums:
                ranges.append((str(win["path"]), min(line_nums), max(line_nums)))
    matched: list[str] = []
    for cite in citations:
        eid = cite.get("evidence_id")
        cpath = cite.get("path")
        cs = int(cite.get("start_line") or 0)
        ce = int(cite.get("end_line") or 0)
        if not eid or not cpath or eid in matched:
            continue
        for rpath, rs, re_line in ranges:
            if rpath == cpath and rs <= ce and cs <= re_line:
                matched.append(eid)
                break
    return matched


def _backfill_steps_from_events(con, session_id: str, *, citations: list[dict] = ()) -> list[ToolStepSummary]:
    rows = con.execute(
        "SELECT call_id, name, args, result FROM event WHERE session=? AND state IN ('settled','reused') ORDER BY seq",
        (session_id,),
    ).fetchall()
    steps = []
    for row in rows:
        args = json.loads(row["args"]) if row["args"] else {}
        res = json.loads(row["result"]) if row["result"] else {}
        ok = bool(res.get("ok", False))
        inner = res.get("result") if isinstance(res.get("result"), dict) else {}
        err = res.get("error") if isinstance(res.get("error"), dict) else {}
        eids = _collect_evidence_ids(inner)
        if not eids and ok and citations:
            eids = _match_citations_to_step(row["name"], args, inner, list(citations))
        steps.append(
            ToolStepSummary(
                call_id=row["call_id"],
                name=row["name"],
                arguments=args,
                ok=ok,
                error_code=err.get("code"),
                evidence_ids=eids,
                output_paths=_collect_output_paths(row["name"], inner),
                output_symbol_ids=_collect_output_symbol_ids(inner),
                read_spans=_collect_read_spans(row["name"], inner),
                hit_count=_infer_hit_count(row["name"], inner),
                truncated=bool(inner.get("truncated", False)),
            )
        )
    return steps
