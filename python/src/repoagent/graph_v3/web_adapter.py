"""Bridge between RepoAgent Web service and the graph_v3 investigation + MemP engine."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from repoagent.execution.contracts import (
    Citation,
    Claim,
    Result,
    Usage,
    origin_fields,
)
from repoagent.execution.limits import Limits
from repoagent.repositories.github import GitHubError
from repoagent.repositories.text import DECODER_VERSION, decode_text
from repoagent.snapshots.languages import language_for
from repoagent.snapshots.repository import verify_snapshot
from repoagent.snapshots.symbols import MAX_FILE_BYTES
from repoagent.tools.store import read_text_block

from .answer import GraphAnswers
from .index import build
from .memory import (
    AdapterMemoryLLM,
    MemoryConfig,
    ProceduralMemoryService,
)
from .session import InvestigationSession
from .source import (
    SOURCE_SCHEMA,
    digest,
    open_readonly,
    prepare,
    publish,
    source_path,
)
from .tools import Investigation
from .vector import LocalE5, build_vectors


@dataclass(frozen=True)
class GraphRepoSource:
    """Immutable graph_v3 snapshot binding registered in the Web repository pool."""

    name: str
    graph_root: Path
    snapshot_id: str
    commit: str
    repository: str
    origin_path: Path | None = None

    def descriptor(self):
        return SimpleNamespace(
            commit=self.commit,
            state="READY",
            source_kind="local_snapshot",
            snapshot_id=self.snapshot_id,
            source=self.repository,
        )


def _prepare_from_legacy_snapshot_dir(graph_root: Path, snapshot_dir: Path) -> tuple[str, str, str]:
    """Convert a legacy snapshot directory (manifest.json + content/) into a graph_v3 source DB."""
    manifest = verify_snapshot(snapshot_dir)
    snapshot_dir = snapshot_dir.resolve()
    files_root = snapshot_dir / "content"
    commit = manifest.commit
    identity = str(snapshot_dir)
    snapshot_id = digest(identity, commit, DECODER_VERSION, "legacy-snapshot")
    target = source_path(graph_root, snapshot_id)
    if target.is_file():
        return snapshot_id, commit, identity

    started = time.monotonic()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".building")
    os.close(fd)
    stage = Path(tmp_name)
    try:
        with closing(sqlite3.connect(stage)) as db, db:
            db.executescript(SOURCE_SCHEMA)
            if files_root.is_dir():
                for file_path in sorted(p for p in files_root.rglob("*") if p.is_file()):
                    rel = file_path.relative_to(files_root).as_posix()
                    raw = file_path.read_bytes()
                    size = len(raw)
                    blob = hashlib.sha256(raw).hexdigest()
                    lang = language_for(rel)
                    encoding = None
                    if size > MAX_FILE_BYTES:
                        state = "too_large"
                    else:
                        try:
                            decoded = decode_text(raw)
                        except GitHubError as error:
                            state = error.code
                        else:
                            state, encoding = "readable", decoded.encoding
                            utf8 = decoded.utf8.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                            db.execute(
                                "INSERT OR IGNORE INTO payload VALUES(?,?,?)",
                                (blob, raw, utf8),
                            )
                    db.execute(
                        "INSERT OR IGNORE INTO file VALUES(?,?,?,?,?,?,?)",
                        (rel, "100644", blob, size, lang, state, encoding),
                    )
            db.execute(
                "INSERT INTO source VALUES(?,?,?,?,?,?)",
                (
                    snapshot_id,
                    identity,
                    commit,
                    DECODER_VERSION,
                    0,
                    round(time.monotonic() - started, 6),
                ),
            )
        publish(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    return snapshot_id, commit, identity


def _ensure_index_and_vectors(
    graph_root: Path,
    snapshot_id: str,
    *,
    model_dir: Path | None = None,
    enriched: bool = False,
) -> None:
    build(graph_root, snapshot_id)
    if model_dir is not None:
        embedder = LocalE5(model_dir)
        build_vectors(graph_root, snapshot_id, embedder, enriched=enriched)


def prepare_graph_source(
    graph_root: Path,
    alias_name: str,
    location: Path | str,
    *,
    ref: str = "HEAD",
    model_dir: Path | None = None,
    enriched: bool = False,
) -> GraphRepoSource:
    """Register a local Git repo, legacy snapshot directory, or remote GitHub repo for graph_v3."""
    graph_root = Path(graph_root).resolve()
    graph_root.mkdir(parents=True, exist_ok=True)

    if isinstance(location, str) and "://" in location:
        snapshot_id = prepare(graph_root, location, ref)
        _ensure_index_and_vectors(graph_root, snapshot_id, model_dir=model_dir, enriched=enriched)
        with closing(open_readonly(source_path(graph_root, snapshot_id))) as db:
            row = db.execute("SELECT repository, commit_id FROM source").fetchone()
        return GraphRepoSource(
            name=alias_name,
            graph_root=graph_root,
            snapshot_id=snapshot_id,
            commit=row["commit_id"],
            repository=row["repository"],
        )

    path = Path(location).resolve()
    if (path / "manifest.json").is_file() and (path / "content").is_dir():
        snapshot_id, commit, identity = _prepare_from_legacy_snapshot_dir(graph_root, path)
    else:
        snapshot_id = prepare(graph_root, path, ref)
        with closing(open_readonly(source_path(graph_root, snapshot_id))) as db:
            row = db.execute("SELECT repository, commit_id FROM source").fetchone()
            commit, identity = row["commit_id"], row["repository"]

    _ensure_index_and_vectors(graph_root, snapshot_id, model_dir=model_dir, enriched=enriched)
    return GraphRepoSource(
        name=alias_name,
        graph_root=graph_root,
        snapshot_id=snapshot_id,
        commit=commit,
        repository=identity,
        origin_path=path,
    )


def ensure_github_graph_snapshot(
    graph_root: Path,
    repo_name: str,
    commit_id: str,
    *,
    model_dir: Path | None = None,
    enriched: bool = False,
) -> str:
    """Materialize a pinned GitHub repository commit into graph_v3 source + index."""
    url = f"https://github.com/{repo_name}"
    snapshot_id = prepare(graph_root, url, commit_id)
    _ensure_index_and_vectors(graph_root, snapshot_id, model_dir=model_dir, enriched=enriched)
    return snapshot_id


def read_graph_citation_source(
    graph_root: Path,
    snapshot_id: str,
    origin_meta: dict,
    *,
    repo_id: str,
    commit: str,
    path: str,
    start_line: int,
    end_line: int,
    column: int = 0,
) -> dict:
    """Read bounded citation text directly from a graph_v3 immutable source database."""
    with closing(Investigation(graph_root, snapshot_id)) as inv:
        row = inv.file_record(path)
        if row is None or row["state"] != "readable":
            raise ValueError("source_file_unavailable")
        text = row["utf8"].decode("utf-8")
    return (
        read_text_block(
            origin_meta | {"commit": commit},
            path,
            text,
            start_line,
            end_line,
            column,
        )
        | {"repo_id": repo_id}
    )


def run_graph_web_turn(
    *,
    task_id: str,
    graph_root: Path,
    snapshot_id: str,
    web_session_id: str,
    query,
    model,
    limits: Limits,
    mode: str = "agent",
    cancelled=lambda: False,
    on_progress=None,
    model_dir: Path | None = None,
    memory_model_dir: Path | None = None,
    memory_embed_config: Path | None = None,
    memory_embed_env_file: Path | None = None,
    enriched: bool = False,
    memory_config: MemoryConfig | None = None,
    memory_db: Path | None = None,
    memory_llm=None,
) -> dict:
    """Execute one Web conversation turn via graph_v3 (with optional MemP)."""
    from .memory import resolve_memory_embedder

    effective_limits = limits
    if mode == "baseline":
        effective_limits = limits.model_copy(update={"max_tool_calls": 0})

    embedder = LocalE5(model_dir) if model_dir is not None else None
    if memory_embed_config is not None:
        memory_embedder = resolve_memory_embedder(
            embed_config=memory_embed_config,
            embed_env_file=memory_embed_env_file,
        )
    elif memory_model_dir is not None:
        memory_embedder = (
            embedder
            if (embedder is not None and model_dir is not None and memory_model_dir.resolve() == model_dir.resolve())
            else resolve_memory_embedder(model_dir=memory_model_dir)
        )
    else:
        memory_embedder = embedder
    graph_session_id = f"web_{web_session_id}"
    member = query.workspace.repositories[0]
    member_origin = origin_fields(member)

    memory_service = None
    if memory_config is not None and (
        memory_config.mode != "off"
        or memory_config.update != "off"
        or memory_db is not None
    ):
        llm = memory_llm
        if llm is None and hasattr(model, "adapter") and hasattr(model.adapter, "complete_json"):
            llm = AdapterMemoryLLM(model.adapter)
        memory_service = ProceduralMemoryService.for_data_root(
            graph_root,
            db_path=memory_db,
            config=memory_config,
            embedder=memory_embedder,
            llm=llm,
        )

    coverage_summary: dict = {}
    try:
        with (
            closing(
                Investigation(
                    graph_root,
                    snapshot_id,
                    embedder=embedder,
                    enriched=enriched,
                )
            ) as inv,
            closing(InvestigationSession(graph_root, inv, graph_session_id)) as session,
        ):
            raw_cov = inv.coverage()
            coverage_summary = raw_cov if isinstance(raw_cov, dict) else {"graph": raw_cov}
            answers = GraphAnswers(session, memory=memory_service)
            raw = answers.ask(
                query.question,
                model,
                effective_limits,
                cancelled=cancelled,
                log_text=query.log_text,
                on_progress=on_progress,
                include_trace=True,
            )
    finally:
        if memory_service is not None:
            memory_service.close()

    # Align citation metadata and workspace identity to the Web result-v3 contract.
    succeeded = raw.get("execution_status") == "SUCCEEDED"
    rebound_citations: list[Citation] = []
    if succeeded:
        for citation in raw.get("citations") or []:
            updated = {
                k: v
                for k, v in citation.items()
                if k not in {"source_kind", "snapshot_id", "source_version_id"}
            }
            updated["repo_id"] = member.repository
            updated["commit"] = member.commit
            updated |= member_origin
            rebound_citations.append(Citation.model_validate(updated))

    claims = [Claim.model_validate(item) for item in (raw.get("claims") or [])] if succeeded else []
    usage_dict = dict(raw.get("usage") or {})
    usage_dict["tool_calls"] = int(raw.get("tool_calls", usage_dict.get("tool_calls", 0)))
    usage = Usage.model_validate(usage_dict)
    exec_status = raw.get("execution_status", "FAILED")
    if exec_status not in {"SUCCEEDED", "FAILED", "BUDGET_EXCEEDED", "CANCELLED"}:
        exec_status = "FAILED"

    published = Result(
        schema_version="result-v3",
        task_id=task_id,
        workspace=query.workspace,
        execution_status=exec_status,
        answer_status=raw.get("answer_status") if succeeded else None,
        answer=raw.get("answer") if succeeded else None,
        claims=claims,
        citations=rebound_citations,
        original_citations=rebound_citations,
        citation_validation=raw.get("citation_validation", "none") if succeeded else "none",
        limitations=list(raw.get("limitations") or []) if succeeded else [],
        notices=[],
        coverage_summary=coverage_summary,
        usage=usage,
        stop_reason="completed" if succeeded else str(raw.get("error") or "failed"),
        trace=list(raw.get("trace") or []),
        engine="graph_v3",
        memory=raw.get("memory"),
    )
    return published.model_dump(mode="json")
