"""Independent CLI for preparing and investigating a fixed repository version."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from repoagent.models.base import ModelServiceError

from .answer import GraphAnswers
from .index import build, metadata
from .memory import (
    AdapterMemoryLLM,
    MemoryConfig,
    ProceduralMemoryService,
    load_training_questions,
    normalize_repo_key,
    resolve_memory_embedder,
    run_training_batch,
)
from .session import InvestigationSession
from .source import open_readonly, prepare
from .tools import Investigation
from .vector import LocalE5, build_vectors


def emit(value, stream=None):
    print(json.dumps(value, ensure_ascii=True, indent=None), file=stream or sys.stdout)


def progress(state, identity):
    emit({"state": state, "identity": identity}, sys.stderr)


def _add_memory_db_arg(target):
    target.add_argument(
        "--memory-db",
        type=Path,
        help="Procedural memory SQLite path (defaults to <data>/memory/procedural_memory.sqlite3)",
    )
    target.add_argument(
        "--memory-model-dir",
        dest="sub_memory_model_dir",
        type=Path,
        default=None,
        help="Local ONNX embedding model directory for MemP vector retrieval only (supports Qwen3-Embedding, BGE, Nomic, E5; does not build repo vectors)",
    )
    target.add_argument(
        "--memory-embed-config",
        dest="sub_memory_embed_config",
        type=Path,
        default=None,
        help="Optional JSON config for an online OpenAI-compatible /v1/embeddings endpoint for MemP",
    )
    target.add_argument(
        "--memory-embed-env-file",
        dest="sub_memory_embed_env_file",
        type=Path,
        default=None,
        help="Optional local credential file for --memory-embed-config",
    )


def _add_memory_model_args(target):
    target.add_argument(
        "--memory-model-config",
        type=Path,
        help="Optional separate model config for MemP build/adjust/judge (strong->weak transfer)",
    )
    target.add_argument(
        "--memory-env-file",
        type=Path,
        help="Credential file for --memory-model-config",
    )


def _add_ask_memory_args(target, *, default_mode="off", default_update="off"):
    target.add_argument(
        "--memory-mode",
        choices=("off", "script", "trajectory", "proceduralization"),
        default=default_mode,
        help="Procedural memory retrieval/prompt mode",
    )
    target.add_argument(
        "--memory-scope",
        choices=("layered", "global", "repo"),
        default="layered",
        help="Procedural memory scope (layered=global+repo, global, repo)",
    )
    target.add_argument(
        "--memory-top-k",
        type=int,
        default=3,
        help="Maximum recalled procedural memories injected before execution",
    )
    target.add_argument(
        "--memory-min-score",
        type=float,
        default=0.18,
        help="Minimum retrieval score threshold for recalled memories",
    )
    target.add_argument(
        "--memory-update",
        choices=("off", "stats", "validation", "adjustment"),
        default=default_update,
        help="Post-turn MemP update behavior",
    )
    target.add_argument(
        "--memory-judge",
        action="store_true",
        help="Enable on-demand LLM-as-a-Judge gate for MemP updates",
    )
    target.add_argument(
        "--memory-llm-keywords",
        action="store_true",
        help="Use memory LLM to extract AveFact query factors",
    )
    target.add_argument(
        "--memory-log",
        action="store_true",
        help="Record turn telemetry into memory_turn_log even when --memory-mode is off",
    )
    _add_memory_model_args(target)
    _add_memory_db_arg(target)


def _add_memory_subparser(commands):
    memory_cmd = commands.add_parser(
        "memory", help="Manage and train graph_v3 procedural memory (MemP)"
    )
    sub = memory_cmd.add_subparsers(dest="memory_action", required=True)

    list_cmd = sub.add_parser("list", help="List procedural memory entries")
    list_cmd.add_argument("--scope", choices=("global", "repo"))
    list_cmd.add_argument("--repo")
    list_cmd.add_argument("--status", choices=("active", "deprecated", "archived"))
    _add_memory_db_arg(list_cmd)

    inspect_cmd = sub.add_parser("inspect", help="Inspect one memory entry and revisions")
    inspect_cmd.add_argument("memory_id")
    _add_memory_db_arg(inspect_cmd)

    retrieve_cmd = sub.add_parser("retrieve", help="Debug AveFact + BM25 memory retrieval")
    retrieve_cmd.add_argument("question")
    retrieve_cmd.add_argument("--repo", default="")
    retrieve_cmd.add_argument(
        "--scope", choices=("layered", "global", "repo"), default="layered"
    )
    retrieve_cmd.add_argument(
        "--mode",
        choices=("script", "trajectory", "proceduralization"),
        default="proceduralization",
    )
    retrieve_cmd.add_argument("--top-k", type=int, default=3)
    retrieve_cmd.add_argument("--min-score", type=float, default=0.18)
    _add_memory_db_arg(retrieve_cmd)

    update_cmd = sub.add_parser(
        "update", help="Process pending turn logs with Validation & Adjustment"
    )
    update_cmd.add_argument(
        "--from-db",
        type=Path,
        help="Optional read-only backfill from an original graph_v3 investigations.sqlite3",
    )
    update_cmd.add_argument("--session")
    update_cmd.add_argument("--turn")
    update_cmd.add_argument(
        "--mode",
        choices=("stats", "validation", "adjustment"),
        default="adjustment",
    )
    update_cmd.add_argument(
        "--scope", choices=("layered", "global", "repo"), default="layered"
    )
    update_cmd.add_argument("--judge", action="store_true")
    update_cmd.add_argument("--allow-unanswerable", action="store_true")
    update_cmd.add_argument("--include-processed", action="store_true")
    update_cmd.add_argument("--dry-run", action="store_true")
    _add_memory_model_args(update_cmd)
    _add_memory_db_arg(update_cmd)

    for action_name, help_text in (
        ("build", "Backfill a session and build procedural memories (Validation)"),
        ("adjust", "Backfill a session and run failure-driven Adjustment"),
    ):
        cmd = sub.add_parser(action_name, help=help_text)
        cmd.add_argument("snapshot")
        cmd.add_argument("--session", required=True)
        cmd.add_argument("--turn")
        cmd.add_argument(
            "--scope", choices=("layered", "global", "repo"), default="layered"
        )
        cmd.add_argument("--judge", action="store_true")
        cmd.add_argument("--allow-unanswerable", action="store_true")
        cmd.add_argument("--include-processed", action="store_true")
        cmd.add_argument("--dry-run", action="store_true")
        _add_memory_model_args(cmd)
        _add_memory_db_arg(cmd)

    train_cmd = sub.add_parser(
        "train", help="Run a JSONL seed question set serially to train MemP"
    )
    train_cmd.add_argument("snapshot")
    train_cmd.add_argument("questions_file", type=Path)
    train_cmd.add_argument("--session", required=True)
    train_mode = train_cmd.add_mutually_exclusive_group(required=True)
    train_mode.add_argument("--model-config", type=Path, help="Configured live model")
    train_mode.add_argument(
        "--script",
        type=Path,
        help="Offline JSON array of per-question response arrays (or flat response array)",
    )
    train_cmd.add_argument("--env-file", type=Path)
    train_cmd.add_argument("--no-resume", action="store_true")
    train_cmd.add_argument(
        "--prompt-profile",
        choices=("v2", "legacy"),
        default="v2",
        help="Prompt and tool-schema profile (v2=upgraded default, legacy=v1.2.0-rc.1 baseline)",
    )
    train_cmd.add_argument(
        "--max-tool-calls",
        type=int,
        default=None,
        help="Optional per-turn tool-call budget cap (defaults to Limits.max_tool_calls=20)",
    )
    train_cmd.add_argument(
        "--reference-evidence",
        type=Path,
        default=None,
        help="Optional training-only Reference Evidence Set JSON for EvidenceBench-assisted MemP gating and reflection",
    )
    _add_ask_memory_args(
        train_cmd, default_mode="proceduralization", default_update="adjustment"
    )

    stats_cmd = sub.add_parser("stats", help="Aggregate MemP evaluation telemetry")
    stats_cmd.add_argument("--session")
    stats_cmd.add_argument("--repo")
    _add_memory_db_arg(stats_cmd)

    prune_cmd = sub.add_parser("prune", help="Deprecate low-effectiveness memories")
    prune_cmd.add_argument("--min-hits", type=int, default=5)
    prune_cmd.add_argument("--max-fail-rate", type=float, default=0.6)
    prune_cmd.add_argument("--dry-run", action="store_true")
    _add_memory_db_arg(prune_cmd)

    delete_cmd = sub.add_parser("delete", help="Delete one memory entry")
    delete_cmd.add_argument("memory_id")
    _add_memory_db_arg(delete_cmd)

    export_cmd = sub.add_parser("export", help="Export procedural memories to JSON")
    export_cmd.add_argument("--output", type=Path)
    export_cmd.add_argument("--scope", choices=("global", "repo"))
    export_cmd.add_argument("--repo")
    export_cmd.add_argument(
        "--status",
        choices=("active", "deprecated", "archived", "all"),
        default="active",
    )
    _add_memory_db_arg(export_cmd)

    import_cmd = sub.add_parser("import", help="Import procedural memories from JSON")
    import_cmd.add_argument("input_file", type=Path)
    import_cmd.add_argument("--overwrite", action="store_true")
    _add_memory_db_arg(import_cmd)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--data", type=Path, default=Path(".repoagent-graph-v3"))
    root.add_argument(
        "--model-dir",
        type=Path,
        help="Directory with the pinned local E5 ONNX and tokenizer files (for repo vectors and MemP fallback)",
    )
    root.add_argument(
        "--memory-model-dir",
        type=Path,
        help="Local ONNX embedding model directory for MemP vector retrieval only (Qwen3-Embedding, BGE, Nomic, E5; skips repo code vectors)",
    )
    root.add_argument(
        "--memory-embed-config",
        type=Path,
        help="Optional JSON config for an online OpenAI-compatible /v1/embeddings endpoint for MemP",
    )
    root.add_argument(
        "--memory-embed-env-file",
        type=Path,
        help="Optional local credential file for --memory-embed-config",
    )
    root.add_argument(
        "--enriched",
        action="store_true",
        help="Use the path and symbol embedding input variant",
    )
    commands = root.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser(
        "prepare", help="Read a fixed local or public GitHub Git version"
    )
    prepare_cmd.add_argument("repository")
    prepare_cmd.add_argument("--ref", default="HEAD")
    for name in (
        "build",
        "status",
        "tools",
        "call",
        "history",
        "replay",
        "ask",
        "citation",
        "report",
    ):
        command = commands.add_parser(name)
        command.add_argument("snapshot")
        if name in {"build", "status"}:
            command.add_argument("--fixed-window", action="store_true")
        if name == "build":
            command.add_argument("--vectors", action="store_true")
        if name in {"call", "replay", "history", "ask", "citation", "report"}:
            command.add_argument(
                "--session", required=name in {"history", "citation", "report"}
            )
        if name == "call":
            command.add_argument("tool")
            command.add_argument("arguments", help="Tool arguments as a JSON object")
            command.add_argument("--call-id")
        if name == "replay":
            command.add_argument(
                "file",
                type=Path,
                help="JSON Lines requests with name, arguments and optional call_id",
            )
        if name == "ask":
            command.add_argument("question", nargs="?")
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--model-config", type=Path, help="Configured live model")
            mode.add_argument(
                "--script", type=Path, help="Offline JSON array of model responses"
            )
            command.add_argument(
                "--env-file", type=Path, help="Local credential file for the selected model"
            )
            command.add_argument(
                "--check",
                action="store_true",
                help="Check the snapshot, model credentials and local event loop without a model request",
            )
            command.add_argument(
                "--prompt-profile",
                choices=("v2", "legacy"),
                default="v2",
                help="Prompt and tool-schema profile (v2=upgraded default, legacy=v1.2.0-rc.1 baseline)",
            )
            command.add_argument(
                "--max-tool-calls",
                type=int,
                default=None,
                help="Optional per-turn tool-call budget cap (defaults to Limits.max_tool_calls=20)",
            )
            command.add_argument(
                "--answer-polish",
                action="store_true",
                help="Run one KV-cached self-review polish pass before publishing the final answer",
            )
            _add_ask_memory_args(command, default_mode="off", default_update="off")
        if name in {"citation", "report"}:
            command.add_argument(
                "--turn", help="Answer turn ID (defaults to the latest turn)"
            )
        if name == "citation":
            command.add_argument("index", type=int, help="Citation index, starts at 1")
        if name == "report":
            command.add_argument("output", type=Path, help="HTML report output path")
    _add_memory_subparser(commands)
    web_cmd = commands.add_parser(
        "web",
        help="Launch the local RepoAgent Web UI backed by graph_v3 (passes remaining args to repoagent.web)",
    )
    web_cmd.add_argument("web_args", nargs=argparse.REMAINDER)
    return root


def configured_adapter_from(model_config: Path, env_file: Path | None, *, require_native_tools=True):
    from repoagent.models.config import resolve_config
    from repoagent.models.factory import create_adapter
    from repoagent.models.transport import require_windows_loopback

    adapter = create_adapter(resolve_config(model_config), env_file=env_file)
    if require_native_tools and adapter.config.output.tools != "native":
        raise ValueError("The graph agent requires native model tools")
    require_windows_loopback()
    return adapter


def configured_adapter(command):
    return configured_adapter_from(command.model_config, command.env_file, require_native_tools=True)


def _build_memory_llm(command, fallback_adapter=None):
    mem_cfg = getattr(command, "memory_model_config", None)
    if mem_cfg is not None:
        mem_env = getattr(command, "memory_env_file", None) or getattr(
            command, "env_file", None
        )
        adapter = configured_adapter_from(mem_cfg, mem_env, require_native_tools=False)
        return AdapterMemoryLLM(adapter)
    if fallback_adapter is not None and hasattr(fallback_adapter, "complete_json"):
        return AdapterMemoryLLM(fallback_adapter)
    return None


def _memory_config_from_ask(command) -> MemoryConfig:
    return MemoryConfig(
        mode=command.memory_mode,
        scope=command.memory_scope,
        top_k=command.memory_top_k,
        min_score=command.memory_min_score,
        update=command.memory_update,
        use_judge=command.memory_judge,
        use_llm_keywords=command.memory_llm_keywords,
    )


def _should_attach_memory(command) -> bool:
    return bool(
        command.memory_mode != "off"
        or command.memory_update != "off"
        or command.memory_log
        or command.memory_db is not None
    )


def _limits_from_command(command):
    max_tools = getattr(command, "max_tool_calls", None)
    polish = bool(getattr(command, "answer_polish", False)) or (
        os.environ.get("REPOAGENT_ANSWER_POLISH") == "1"
    )
    if max_tools is None and not polish:
        return None
    from repoagent.execution.limits import Limits

    kwargs = {"answer_polish_enabled": polish}
    if max_tools is not None:
        kwargs["max_tool_calls"] = max_tools
        kwargs["max_model_requests"] = max(20, max_tools)
    return Limits(**kwargs)


def answer_command(command, session, root, adapter, embedder=None):
    memory_service = None
    if command.command == "ask" and _should_attach_memory(command):
        mem_config = _memory_config_from_ask(command)
        mem_llm = _build_memory_llm(command, fallback_adapter=adapter)
        memory_service = ProceduralMemoryService.for_data_root(
            root,
            db_path=command.memory_db,
            config=mem_config,
            embedder=embedder,
            llm=mem_llm,
        )
    try:
        answers = GraphAnswers(session, memory=memory_service)
        if command.command == "ask":
            if command.script:
                from repoagent.models.mock import ScriptedModel

                responses = json.loads(command.script.read_text(encoding="utf-8-sig"))
                if not isinstance(responses, list):
                    raise ValueError("invalid_model_script")
                model = ScriptedModel(responses)
            else:
                from repoagent.execution.model_session import ModelSession
                from repoagent.execution.usage_store import UsageStore

                model = ModelSession(
                    adapter, UsageStore(root / "sessions" / "qa-usage.sqlite3")
                )
            result = answers.ask(
                command.question, model, limits=_limits_from_command(command)
            )
            emit(result)
            return {"SUCCEEDED": 0, "CANCELLED": 130}.get(result["execution_status"], 2)
        result = answers.turn(command.turn)
        if command.command == "citation":
            emit(answers.preview(result["turn_id"], command.index - 1))
        else:
            from .report import render_report

            report = render_report(answers, result)
            with command.output.open("x", encoding="utf-8") as output:
                output.write(report)
            emit({"turn_id": result["turn_id"], "report": str(command.output.resolve())})
        return 0
    finally:
        if memory_service is not None:
            memory_service.close()


def memory_command(command, root, embedder=None, memory_embedder=None):
    effective_mem_embedder = memory_embedder if memory_embedder is not None else embedder
    action = command.memory_action
    if action == "train":
        return _memory_train_command(
            command, root, embedder=embedder, memory_embedder=effective_mem_embedder
        )

    mem_llm = _build_memory_llm(command)
    config = MemoryConfig(
        mode=getattr(command, "mode", "proceduralization")
        if action == "retrieve"
        else "proceduralization",
        scope=getattr(command, "scope", "layered") or "layered",
        top_k=getattr(command, "top_k", 3),
        min_score=getattr(command, "min_score", 0.18),
        prune_min_hits=getattr(command, "min_hits", 5),
        prune_max_fail_rate=getattr(command, "max_fail_rate", 0.6),
    )
    with ProceduralMemoryService.for_data_root(
        root,
        db_path=getattr(command, "memory_db", None),
        config=config,
        embedder=effective_mem_embedder,
        llm=mem_llm,
    ) as service:
        if action == "list":
            repo_key = normalize_repo_key(command.repo) if command.repo else None
            entries = service.list_entries(
                scope=command.scope, repo_key=repo_key, status=command.status
            )
            emit({"count": len(entries), "entries": entries})
            return 0
        if action == "inspect":
            detail = service.inspect_entry(command.memory_id)
            if detail is None:
                raise ValueError(f"unknown_memory_id:{command.memory_id}")
            emit(detail)
            return 0
        if action == "retrieve":
            entries, meta = service.retrieve_for_turn(
                command.question, repository=command.repo or ""
            )
            emit(meta | {"prompt_entries": entries})
            return 0
        if action == "update":
            backfilled = 0
            if command.from_db is not None:
                backfilled = service.backfill_readonly_db(
                    command.from_db, session_id=command.session, turn_id=command.turn
                )
            result = service.sync_turns(
                session_id=command.session,
                turn_id=command.turn,
                update_mode=command.mode,
                scope=command.scope,
                use_judge=command.judge,
                dry_run=command.dry_run,
                allow_unanswerable=command.allow_unanswerable,
                include_processed=command.include_processed,
            )
            if command.from_db is not None:
                result["backfilled_turns"] = backfilled
            emit(result)
            return 0
        if action in {"build", "adjust"}:
            with closing(
                Investigation(
                    root, command.snapshot, embedder=embedder, enriched=command.enriched
                )
            ) as inv:
                with closing(InvestigationSession(root, inv, command.session)) as session:
                    backfilled = service.backfill_session_turns(
                        session, turn_id=command.turn
                    )
            mode = "validation" if action == "build" else "adjustment"
            result = service.sync_turns(
                session_id=command.session,
                turn_id=command.turn,
                update_mode=mode,
                scope=command.scope,
                use_judge=command.judge,
                dry_run=command.dry_run,
                allow_unanswerable=getattr(command, "allow_unanswerable", False),
                include_processed=command.include_processed,
            )
            emit(result | {"backfilled_turns": backfilled})
            return 0
        if action == "stats":
            repo_key = normalize_repo_key(command.repo) if command.repo else None
            emit(
                service.store.aggregate_stats(
                    session_id=command.session, repo_key=repo_key
                )
            )
            return 0
        if action == "prune":
            pruned = service.updater.prune_all(config, dry_run=command.dry_run)
            emit({"dry_run": command.dry_run, "pruned_count": len(pruned), "pruned": pruned})
            return 0
        if action == "delete":
            deleted = service.store.delete_entry(command.memory_id)
            if not deleted:
                raise ValueError(f"unknown_memory_id:{command.memory_id}")
            emit({"deleted": True, "memory_id": command.memory_id})
            return 0
        if action == "export":
            repo_key = normalize_repo_key(command.repo) if command.repo else None
            status = None if command.status == "all" else command.status
            exported = service.store.export_entries(
                scope=command.scope, repo_key=repo_key, status=status
            )
            if command.output is not None:
                command.output.parent.mkdir(parents=True, exist_ok=True)
                command.output.write_text(
                    json.dumps(exported, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                emit(
                    {
                        "output": str(command.output.resolve()),
                        "count": exported["count"],
                    }
                )
            else:
                emit(exported)
            return 0
        if action == "import":
            payload = json.loads(command.input_file.read_text(encoding="utf-8-sig"))
            summary = service.store.import_entries(payload, overwrite=command.overwrite)
            emit(summary)
            return 0
    raise ValueError(f"unsupported_memory_action:{action}")


def _memory_train_command(command, root, embedder=None, memory_embedder=None):
    effective_mem_embedder = memory_embedder if memory_embedder is not None else embedder
    questions = load_training_questions(command.questions_file)
    adapter = configured_adapter(command) if command.model_config else None
    mem_llm = _build_memory_llm(command, fallback_adapter=adapter)
    mem_config = _memory_config_from_ask(command)

    script_batches = None
    if command.script:
        raw_script = json.loads(command.script.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_script, list):
            raise ValueError("invalid_model_script")
        if raw_script and all(isinstance(item, list) for item in raw_script):
            script_batches = raw_script
        else:
            script_batches = [raw_script]

    def model_factory(idx, _item):
        if script_batches is not None:
            from repoagent.models.mock import ScriptedModel

            chosen = script_batches[idx] if idx < len(script_batches) else script_batches[-1]
            return ScriptedModel(chosen)
        from repoagent.execution.model_session import ModelSession
        from repoagent.execution.usage_store import UsageStore

        return ModelSession(
            adapter, UsageStore(root / "sessions" / "qa-usage.sqlite3")
        )

    with (
        closing(
            Investigation(
                root, command.snapshot, embedder=embedder, enriched=command.enriched
            )
        ) as inv,
        closing(
            InvestigationSession(
                root,
                inv,
                command.session,
                prompt_profile=getattr(command, "prompt_profile", "v2"),
            )
        ) as session,
        ProceduralMemoryService.for_data_root(
            root,
            db_path=command.memory_db,
            config=mem_config,
            embedder=effective_mem_embedder,
            llm=mem_llm,
        ) as service,
    ):
        answers = GraphAnswers(session, memory=service)
        reference_evidence = None
        if getattr(command, "reference_evidence", None):
            from .memory.evidence_eval import load_reference_evidence

            reference_evidence = load_reference_evidence(command.reference_evidence)
        summary = run_training_batch(
            answers,
            questions,
            model_factory,
            limits=_limits_from_command(command),
            resume=not command.no_resume,
            reference_evidence=reference_evidence,
            on_progress=lambda event: emit(event, sys.stderr),
        )
        emit(summary)
    return 0


def main(argv=None):
    argument_parser = parser()
    command = argument_parser.parse_args(argv)
    if command.command == "web":
        from repoagent.web.__main__ import main as web_main

        web_args = list(command.web_args)
        if web_args and web_args[0] == "--":
            web_args = web_args[1:]
        return web_main(web_args)
    if command.command == "ask":
        if command.script and (command.env_file or command.check):
            argument_parser.error("--env-file and --check require --model-config")
        if not command.check and (not command.question or not command.question.strip()):
            argument_parser.error("ask requires a question unless --check is selected")
    root = command.data.resolve()
    try:
        resolved_model_dir = command.model_dir
        if resolved_model_dir is None:
            env_model_dir = os.environ.get("REPOAGENT_MODEL_DIR", "").strip()
            if env_model_dir:
                resolved_model_dir = Path(env_model_dir)
        model = LocalE5(resolved_model_dir) if resolved_model_dir else None

        resolved_mem_model_dir = getattr(command, "sub_memory_model_dir", None) or command.memory_model_dir
        if resolved_mem_model_dir is None:
            env_mem_dir = os.environ.get("REPOAGENT_MEMORY_MODEL_DIR", "").strip()
            if env_mem_dir:
                resolved_mem_model_dir = Path(env_mem_dir)
        resolved_embed_cfg = (
            getattr(command, "sub_memory_embed_config", None)
            or command.memory_embed_config
        )
        if resolved_embed_cfg is None:
            env_embed_cfg = os.environ.get("REPOAGENT_MEMORY_EMBED_CONFIG", "").strip()
            if env_embed_cfg:
                resolved_embed_cfg = Path(env_embed_cfg)
        resolved_embed_env = (
            getattr(command, "sub_memory_embed_env_file", None)
            or command.memory_embed_env_file
            or getattr(command, "env_file", None)
        )
        if resolved_embed_cfg is not None:
            memory_model = resolve_memory_embedder(
                embed_config=resolved_embed_cfg,
                embed_env_file=resolved_embed_env,
            )
        elif resolved_mem_model_dir is not None:
            memory_model = (
                model
                if (
                    model is not None
                    and resolved_model_dir is not None
                    and resolved_mem_model_dir.resolve() == resolved_model_dir.resolve()
                )
                else resolve_memory_embedder(model_dir=resolved_mem_model_dir)
            )
        else:
            memory_model = model

        if command.command == "memory":
            return memory_command(
                command, root, embedder=model, memory_embedder=memory_model
            )
        adapter = (
            configured_adapter(command)
            if command.command == "ask" and command.model_config
            else None
        )
        if command.command == "ask" and command.check:
            with asyncio.Runner() as runner:
                runner.get_loop()
            with closing(Investigation(root, command.snapshot)) as inv:
                emit(
                    inv.describe()
                    | {
                        "state": "local_preflight_passed",
                        "model": adapter.model_id,
                        "model_requests": 0,
                    }
                )
            return 0
        if command.command == "prepare":
            snapshot = prepare(root, command.repository, command.ref, progress=progress)
            with closing(Investigation(root, snapshot)) as inv:
                emit(inv.describe() | {"source": inv.source, "state": "catalog_ready"})
            return 0
        if command.command == "build":
            if command.vectors and model is None:
                raise ValueError("--vectors requires --model-dir")
            location = build(
                root, command.snapshot, fixed=command.fixed_window, progress=progress
            )
            with closing(open_readonly(location)) as db:
                result = metadata(db)
            if command.vectors:
                vec = build_vectors(
                    root, location, model, enriched=command.enriched, progress=progress
                )
                with closing(open_readonly(vec)) as db:
                    result["vectors"] = metadata(db)
            emit(result)
            return 0
        with closing(
            Investigation(
                root,
                command.snapshot,
                fixed=getattr(command, "fixed_window", False),
                embedder=model,
                enriched=command.enriched,
            )
        ) as inv:
            if command.command == "status":
                states = dict(
                    inv.src.execute("SELECT state, count(*) FROM file GROUP BY state")
                )
                graph = metadata(inv.graph) if inv.graph else None
                emit(
                    inv.describe()
                    | {
                        "source": inv.source,
                        "files": states,
                        "graph": graph,
                        "graph_coverage": inv.coverage(),
                        "vector_state": inv.vector.status()
                        if inv.vector
                        else "disabled",
                    }
                )
                return 0
            with closing(
                InvestigationSession(
                    root,
                    inv,
                    getattr(command, "session", None),
                    prompt_profile=getattr(command, "prompt_profile", "v2"),
                )
            ) as session:
                if command.command == "tools":
                    emit(
                        {
                            "tools": session.registry.schemas(),
                            "fingerprint": session.registry.fingerprint,
                        }
                    )
                    return 0
                if command.command == "history":
                    emit({"session_id": session.id, "events": session.history()})
                    return 0
                if command.command == "call":
                    result = session.call(
                        command.tool, json.loads(command.arguments), command.call_id
                    )
                    emit({"session_id": session.id, **result})
                    return 0 if result["ok"] else 2
                if command.command in {"ask", "citation", "report"}:
                    return answer_command(
                        command, session, root, adapter, embedder=memory_model
                    )
                ok = True
                with command.file.open(encoding="utf-8-sig") as replay:
                    for line in replay:
                        if not line.strip():
                            continue
                        request = json.loads(line)
                        result = session.call(
                            request["name"],
                            request.get("arguments", {}),
                            request.get("call_id"),
                        )
                        emit({"session_id": session.id, **result})
                        ok = ok and result["ok"]
                return 0 if ok else 2
    except KeyboardInterrupt:
        emit({"error": "cancelled"}, sys.stderr)
        return 130
    except ModelServiceError as error:
        emit({"error": error.code, "message": str(error)}, sys.stderr)
        return 2
    except Exception as error:
        emit({"error": type(error).__name__, "message": str(error)}, sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
